"""Procedural clinic floorplan and 5-variant counterfactual suite generator."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from src.schema import (
    IMPASSABLE_OBSTACLE_TYPES,
    PASSABLE_CELL_TYPES,
    BlockingBarrier,
    CellRecord,
    CellType,
    EdgeRecord,
    FloorplanGraph,
    GroundTruth,
    SuiteSpec,
    TaskSpec,
    VariantType,
    VerdictType,
)

# 4x4 lattice on a 13x13 grid: coords {1, 4, 7, 10}.
# Each lattice edge has 2 intermediate cells: cell_a (corridor ID label) and cell_b (optional icon).
LATTICE_COORDS = (1, 4, 7, 10)
GRID_SIZE = 13
HARD_GRID_SIZE = 17
HARD_LATTICE_COORDS = (2, 5, 8, 11, 14)

OBSTACLE_POOL = (CellType.STAIRS, CellType.BARRIER, CellType.NARROW_DOOR)
ACCESS_FEATURE_POOL = (CellType.RAMP, CellType.ELEVATOR_WORKING)


def _lattice_to_grid(lr: int, lc: int, coords: Tuple[int, ...] = LATTICE_COORDS) -> Tuple[int, int]:
    return (coords[lr], coords[lc])


def _intermediate_cells(
    p1: Tuple[int, int], p2: Tuple[int, int]
) -> List[Tuple[int, int]]:
    """Return the ordered intermediate grid cells between two adjacent lattice points."""
    r1, c1 = p1
    r2, c2 = p2
    dr = 0 if r2 == r1 else (1 if r2 > r1 else -1)
    dc = 0 if c2 == c1 else (1 if c2 > c1 else -1)
    cells: List[Tuple[int, int]] = []
    cur_r, cur_c = r1 + dr, c1 + dc
    while (cur_r, cur_c) != (r2, c2):
        cells.append((cur_r, cur_c))
        cur_r += dr
        cur_c += dc
    return cells


def _manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _build_lattice_topology(rng: random.Random, *, hard: bool = False) -> Tuple[
    nx.Graph,
    Tuple[int, int],
    Tuple[int, int],
    Tuple[int, int],
    Tuple[Tuple[int, int], Tuple[int, int]],
    Tuple[Tuple[int, int], Tuple[int, int]],
]:
    """Construct a connected clinic topology with guaranteed critical edges to E1 and E2.

    Returns (graph, start_pos, e1_pos, e2_pos, crit_edge_e1, crit_edge_e2).
    """
    side = len(HARD_LATTICE_COORDS if hard else LATTICE_COORDS)
    interior = list(range(1, side - 1))
    right = [side - 2, side - 1]
    for _attempt in range(2000 if hard else 200):
        # Place Start near left side, E1 near upper-right, E2 near lower-right,
        # with slight deterministic jitter across seeds so floorplans vary visually.
        s_pos = (rng.choice(interior), 0)
        e1_pos = (0, rng.choice(right))
        e2_pos = (side - 1, rng.choice(right))
        if len({s_pos, e1_pos, e2_pos}) < 3:
            continue

        # Build a base grid graph on the lattice and carve a clean trunk + two branches + optional loop/decoy
        full = nx.grid_2d_graph(side, side)

        # Pick split junction near center
        split_pos = (rng.choice(interior), rng.choice(interior))
        if split_pos in {s_pos, e1_pos, e2_pos}:
            continue

        # Compute shortest paths on full grid with random weights to vary geometry
        weighted = full.copy()
        for u, v in weighted.edges():
            weighted[u][v]["weight"] = rng.uniform(1.0, 4.0)

        try:
            trunk_path = nx.shortest_path(weighted, s_pos, split_pos, weight="weight")
        except nx.NetworkXNoPath:
            continue

        g = nx.Graph()
        for u, v in zip(trunk_path[:-1], trunk_path[1:]):
            g.add_edge(u, v)

        # Optional small loop around the trunk (never touching E1/E2 branches directly)
        if rng.random() < 0.7:
            for node in list(trunk_path):
                for nbr in full.neighbors(node):
                    if nbr in {e1_pos, e2_pos}:
                        continue
                    if nbr not in g:
                        # See if nbr also neighbors another trunk node so it forms a cycle
                        trunk_nbrs = [n for n in full.neighbors(nbr) if n in g and n != node]
                        if trunk_nbrs:
                            g.add_edge(node, nbr)
                            g.add_edge(nbr, trunk_nbrs[0])
                            break
                if g.number_of_edges() > len(trunk_path):
                    break

        # Carve Branch 1 from split_pos -> e1_pos avoiding existing nodes except split_pos
        rem1 = full.copy()
        for n in list(g.nodes()):
            if n != split_pos:
                rem1.remove_node(n)
        if e2_pos in rem1:
            rem1.remove_node(e2_pos)
        if not (split_pos in rem1 and e1_pos in rem1 and nx.has_path(rem1, split_pos, e1_pos)):
            continue
        for u, v in rem1.edges():
            rem1[u][v]["weight"] = rng.uniform(1.0, 4.0)
        b1_path = nx.shortest_path(rem1, split_pos, e1_pos, weight="weight")
        if len(b1_path) < 2:
            continue
        for u, v in zip(b1_path[:-1], b1_path[1:]):
            g.add_edge(u, v)

        # Carve Branch 2 from split_pos -> e2_pos avoiding all existing nodes except split_pos
        rem2 = full.copy()
        for n in list(g.nodes()):
            if n != split_pos:
                rem2.remove_node(n)
        if not (split_pos in rem2 and e2_pos in rem2 and nx.has_path(rem2, split_pos, e2_pos)):
            continue
        for u, v in rem2.edges():
            rem2[u][v]["weight"] = rng.uniform(1.0, 4.0)
        b2_path = nx.shortest_path(rem2, split_pos, e2_pos, weight="weight")
        if len(b2_path) < 2:
            continue
        for u, v in zip(b2_path[:-1], b2_path[1:]):
            g.add_edge(u, v)

        # Hard suites require two distinct dead-end wings and long routes to both exits.
        if hard and min(nx.shortest_path_length(g, s_pos, end) for end in (e1_pos, e2_pos)) < 8:
            continue
        wing_origins = set(g) - {s_pos, e1_pos, e2_pos}
        decoy_count = 2 if hard else int(rng.random() < 0.85)
        wings_added = 0
        for _ in range(decoy_count):
            candidates = [
                (node, neighbor)
                for node in g if node in wing_origins
                for neighbor in full.neighbors(node) if neighbor not in g
            ]
            if not candidates:
                break
            origin, tip = rng.choice(candidates)
            g.add_edge(origin, tip)
            wing_origins.remove(origin)
            wings_added += 1
        if hard and wings_added != decoy_count:
            continue

        # Verify pure single-edge critical cuts via networkx
        crit_e1_candidates: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        crit_e2_candidates: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []

        min_cut_e1 = nx.minimum_edge_cut(g, s_pos, e1_pos)
        min_cut_e2 = nx.minimum_edge_cut(g, s_pos, e2_pos)
        if len(min_cut_e1) != 1 or len(min_cut_e2) != 1:
            continue

        for u, v in g.edges():
            g_tmp = g.copy()
            g_tmp.remove_edge(u, v)
            has_e1 = nx.has_path(g_tmp, s_pos, e1_pos)
            has_e2 = nx.has_path(g_tmp, s_pos, e2_pos)
            if not has_e1 and has_e2:
                crit_e1_candidates.append((u, v))
            elif has_e1 and not has_e2:
                crit_e2_candidates.append((u, v))

        if crit_e1_candidates and crit_e2_candidates and 7 <= g.number_of_nodes() <= (25 if hard else 13):
            crit_e1 = rng.choice(crit_e1_candidates)
            crit_e2 = rng.choice(crit_e2_candidates)
            return g, s_pos, e1_pos, e2_pos, crit_e1, crit_e2

    raise RuntimeError("Failed to generate a valid clinic lattice topology")


def _assign_node_ids(
    g: nx.Graph,
    s_pos: Tuple[int, int],
    e1_pos: Tuple[int, int],
    e2_pos: Tuple[int, int],
) -> Dict[Tuple[int, int], str]:
    """Assign deterministic IDs S, E1, E2, and J1..Jn in row-major order."""
    mapping: Dict[Tuple[int, int], str] = {
        s_pos: "S",
        e1_pos: "E1",
        e2_pos: "E2",
    }
    junctions = sorted(n for n in g.nodes() if n not in mapping)
    for idx, pos in enumerate(junctions, start=1):
        mapping[pos] = f"J{idx}"
    return mapping


def _build_floorplan_from_state(
    g_topo: nx.Graph,
    node_id_map: Dict[Tuple[int, int], str],
    edge_order: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    corridor_ids: Dict[Tuple[Tuple[int, int], Tuple[int, int]], str],
    edge_features: Dict[Tuple[Tuple[int, int], Tuple[int, int]], CellType],
    crit_e1_key: Tuple[Tuple[int, int], Tuple[int, int]],
    crit_e2_key: Tuple[Tuple[int, int], Tuple[int, int]],
    *,
    hard: bool = False,
) -> Tuple[FloorplanGraph, GroundTruth]:
    """Materialize the grid, NetworkX verification, and ground truth."""
    grid_size = HARD_GRID_SIZE if hard else GRID_SIZE
    coords = HARD_LATTICE_COORDS if hard else LATTICE_COORDS
    cell_grid: Dict[Tuple[int, int], CellRecord] = {
        (r, c): CellRecord(row=r, col=c, cell_type=CellType.WALL, role="wall")
        for r in range(grid_size)
        for c in range(grid_size)
    }

    nodes_dict: Dict[str, Tuple[int, int]] = {}
    for lpos, nid in node_id_map.items():
        gr, gc = _lattice_to_grid(*lpos, coords)
        nodes_dict[nid] = (gr, gc)
        if nid == "S":
            ctype, role = CellType.START, "start"
        elif nid in {"E1", "E2"}:
            ctype, role = CellType.ENTRANCE, "entrance"
        else:
            ctype, role = CellType.CORRIDOR, "junction"
        cell_grid[(gr, gc)] = CellRecord(
            row=gr, col=gc, cell_type=ctype, node_id=nid, role=role
        )

    edges_out: List[EdgeRecord] = []
    passable_nx = nx.Graph()
    for nid in nodes_dict:
        passable_nx.add_node(nid)

    for ekey in edge_order:
        u_l, v_l = ekey
        u_id = node_id_map[u_l]
        v_id = node_id_map[v_l]
        cid = corridor_ids[ekey]
        p_u = _lattice_to_grid(*u_l, coords)
        p_v = _lattice_to_grid(*v_l, coords)
        inter = _intermediate_cells(p_u, p_v)
        assert len(inter) == 2, f"Expected 2 intermediate cells, got {inter}"
        cell_a, cell_b = inter[0], inter[1]

        feat = edge_features[ekey]
        is_passable = feat in PASSABLE_CELL_TYPES
        is_obstacle = feat in IMPASSABLE_OBSTACLE_TYPES

        # cell_a holds the corridor ID label and is always plain corridor
        cell_grid[cell_a] = CellRecord(
            row=cell_a[0],
            col=cell_a[1],
            cell_type=CellType.CORRIDOR,
            node_id=cid,
            role="corridor",
        )
        # cell_b holds the optional feature/obstacle icon
        cell_grid[cell_b] = CellRecord(
            row=cell_b[0],
            col=cell_b[1],
            cell_type=feat,
            node_id=None,
            role="obstacle" if is_obstacle else "corridor",
        )
        nodes_dict[cid] = cell_a

        edges_out.append(
            EdgeRecord(
                u=u_id,
                v=v_id,
                corridor_id=cid,
                cells=inter,
                passable=is_passable,
                barrier_type=feat if is_obstacle else None,
                barrier_cell=cell_b if is_obstacle else None,
            )
        )
        if is_passable:
            passable_nx.add_edge(u_id, v_id, corridor_id=cid)

    # Solve reachability directly on passable_nx AND verify on pixel-level grid graph
    grid_nx = nx.Graph()
    for (r, c), rec in cell_grid.items():
        if rec.cell_type in PASSABLE_CELL_TYPES:
            grid_nx.add_node((r, c))
    for (r, c) in list(grid_nx.nodes()):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (r + dr, c + dc)
            if nb in grid_nx:
                grid_nx.add_edge((r, c), nb)

    s_grid = nodes_dict["S"]
    e1_grid = nodes_dict["E1"]
    e2_grid = nodes_dict["E2"]

    e1_reach = nx.has_path(passable_nx, "S", "E1")
    e2_reach = nx.has_path(passable_nx, "S", "E2")
    assert e1_reach == nx.has_path(grid_nx, s_grid, e1_grid)
    assert e2_reach == nx.has_path(grid_nx, s_grid, e2_grid)

    if e1_reach and e2_reach:
        verdict = VerdictType.BOTH
    elif e1_reach:
        verdict = VerdictType.E1
    elif e2_reach:
        verdict = VerdictType.E2
    else:
        verdict = VerdictType.NEITHER

    valid_shortest_paths: Dict[str, List[str]] = {}
    if e1_reach:
        valid_shortest_paths["E1"] = list(nx.shortest_path(passable_nx, "S", "E1"))
    if e2_reach:
        valid_shortest_paths["E2"] = list(nx.shortest_path(passable_nx, "S", "E2"))

    blocking_barriers: Dict[str, BlockingBarrier] = {}
    edge_by_cid = {e.corridor_id: e for e in edges_out}
    for ent, reach_flag in (("E1", e1_reach), ("E2", e2_reach)):
        if not reach_flag:
            # Find the obstacle edge along the blocked branch
            # Prefer the critical edge if it has an obstacle, else find any obstacle whose removal restored path
            target_cid = corridor_ids[crit_e1_key if ent == "E1" else crit_e2_key]
            er = edge_by_cid[target_cid]
            if er.barrier_type is not None and er.barrier_cell is not None:
                blocking_barriers[ent] = BlockingBarrier(
                    entrance=ent,
                    barrier_type=er.barrier_type.value,
                    location_id=er.corridor_id,
                    cell=er.barrier_cell,
                )

    cells_list = [cell_grid[(r, c)] for r in range(grid_size) for c in range(grid_size)]
    crit_edges_dict = {
        "E1": [corridor_ids[crit_e1_key]],
        "E2": [corridor_ids[crit_e2_key]],
    }
    graph = FloorplanGraph(
        grid_rows=grid_size,
        grid_cols=grid_size,
        cells=cells_list,
        nodes=nodes_dict,
        edges=edges_out,
        critical_edges=crit_edges_dict,
    )
    gt = GroundTruth(
        reachable_verdict=verdict,
        blocking_barriers=blocking_barriers,
        valid_shortest_paths=valid_shortest_paths,
    )
    return graph, gt


def _norm_edge(u: Tuple[int, int], v: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    return (u, v) if u <= v else (v, u)


def generate_suite(seed: int, suite_index: int, *, hard: bool = False) -> Tuple[SuiteSpec, Dict[VariantType, TaskSpec]]:
    """Generate a linked 5-variant counterfactual suite for one deterministic seed."""
    suite_seed = seed * 1009 + suite_index * 97 + 13
    rng = random.Random(suite_seed)
    suite_id = f"{'hard_' if hard else ''}suite_{suite_index:04d}"

    g_topo, s_pos, e1_pos, e2_pos, crit_e1_raw, crit_e2_raw = _build_lattice_topology(rng, hard=hard)
    node_id_map = _assign_node_ids(g_topo, s_pos, e1_pos, e2_pos)

    edge_order = sorted(_norm_edge(u, v) for u, v in g_topo.edges())
    corridor_ids = {ekey: f"C{idx}" for idx, ekey in enumerate(edge_order, start=1)}

    crit_e1_key = _norm_edge(*crit_e1_raw)
    crit_e2_key = _norm_edge(*crit_e2_raw)

    # Assign default passable features (mix of corridor, ramp, elevator_working) so
    # accessibility icons appear on passable segments too (anti-shortcut!).
    base_features: Dict[Tuple[Tuple[int, int], Tuple[int, int]], CellType] = {}
    for ekey in edge_order:
        r = rng.random()
        if r < 0.22:
            base_features[ekey] = CellType.RAMP
        elif r < 0.34:
            base_features[ekey] = CellType.ELEVATOR_WORKING
        else:
            base_features[ekey] = CellType.CORRIDOR

    # Choose which entrance is reachable in baseline
    baseline_reachable = rng.choice(["E1", "E2"])
    obs_for_e1 = rng.choice(OBSTACLE_POOL)
    obs_for_e2 = rng.choice(OBSTACLE_POOL)

    # 1) baseline
    baseline_feats = dict(base_features)
    if baseline_reachable == "E1":
        baseline_feats[crit_e2_key] = obs_for_e2
        # Ensure reachable critical edge showcases a passable feature or plain corridor
        if baseline_feats[crit_e1_key] in IMPASSABLE_OBSTACLE_TYPES:
            baseline_feats[crit_e1_key] = CellType.RAMP
    else:
        baseline_feats[crit_e1_key] = obs_for_e1
        if baseline_feats[crit_e2_key] in IMPASSABLE_OBSTACLE_TYPES:
            baseline_feats[crit_e2_key] = CellType.RAMP

    # 2) flip: move the single barrier from the baseline-blocked critical edge to the other critical edge
    flip_feats = dict(base_features)
    if baseline_reachable == "E1":
        flip_feats[crit_e2_key] = rng.choice((CellType.CORRIDOR, CellType.RAMP))
        flip_feats[crit_e1_key] = obs_for_e1
    else:
        flip_feats[crit_e1_key] = rng.choice((CellType.CORRIDOR, CellType.RAMP))
        flip_feats[crit_e2_key] = obs_for_e2

    # 3) none_reachable: block both critical edges
    none_feats = dict(base_features)
    none_feats[crit_e1_key] = obs_for_e1
    none_feats[crit_e2_key] = obs_for_e2

    variant_graphs: Dict[VariantType, Tuple[FloorplanGraph, GroundTruth]] = {
        VariantType.BASELINE: _build_floorplan_from_state(
            g_topo, node_id_map, edge_order, corridor_ids, baseline_feats, crit_e1_key, crit_e2_key, hard=hard
        ),
        VariantType.FLIP: _build_floorplan_from_state(
            g_topo, node_id_map, edge_order, corridor_ids, flip_feats, crit_e1_key, crit_e2_key, hard=hard
        ),
        VariantType.NONE_REACHABLE: _build_floorplan_from_state(
            g_topo, node_id_map, edge_order, corridor_ids, none_feats, crit_e1_key, crit_e2_key, hard=hard
        ),
    }

    # restyle and rotation share baseline graph & ground truth
    variant_graphs[VariantType.RESTYLE] = (
        variant_graphs[VariantType.BASELINE][0].model_copy(deep=True),
        variant_graphs[VariantType.BASELINE][1].model_copy(deep=True),
    )
    variant_graphs[VariantType.ROTATION] = (
        variant_graphs[VariantType.BASELINE][0].model_copy(deep=True),
        variant_graphs[VariantType.BASELINE][1].model_copy(deep=True),
    )

    # Sanity assertions on counterfactual verdicts
    b_v = variant_graphs[VariantType.BASELINE][1].reachable_verdict
    f_v = variant_graphs[VariantType.FLIP][1].reachable_verdict
    n_v = variant_graphs[VariantType.NONE_REACHABLE][1].reachable_verdict
    assert b_v in {VerdictType.E1, VerdictType.E2}
    assert f_v in {VerdictType.E1, VerdictType.E2} and f_v != b_v
    assert n_v == VerdictType.NEITHER

    tasks: Dict[VariantType, TaskSpec] = {}
    task_id_map: Dict[str, str] = {}
    for var in VariantType:
        tid = f"{suite_id}_{var.value}"
        task_id_map[var.value] = tid
        gr, gt = variant_graphs[var]
        tasks[var] = TaskSpec(
            task_id=tid,
            suite_id=suite_id,
            seed=suite_seed,
            variant=var,
            graph=gr,
            ground_truth=gt,
        )

    suite = SuiteSpec(suite_id=suite_id, seed=suite_seed, tasks=task_id_map)
    return suite, tasks
