import json

import networkx as nx

from src.challenges import _grade, _graph, _layout, _routes, _verdict


def task_for(mechanic, index):
    graph = _graph(_layout(mechanic, index))
    routes = _routes(graph, mechanic == "reception")
    return graph, {
        "id": f"{mechanic}_{index}", "mechanic": mechanic,
        "reference_routes": routes, "verdict": _verdict(routes),
        "edges": list(graph.edges),
    }


def reply(task, walk):
    return _grade(task, json.dumps({"verdict": task["verdict"], "route": walk}))


def test_only_working_elevator_connects_floors():
    graph, task = task_for("floors", 0)
    assert graph.has_edge("EL1G", "EL1U")
    assert not graph.has_edge("EL2G", "EL2U")
    assert not graph.has_edge("ST1G", "ST1U")
    route = task["reference_routes"]["E1"]
    assert reply(task, route)["walk_valid"]
    wrong_shaft = [node if node != "EL1U" else "EL2U" for node in route]
    assert not reply(task, wrong_shaft)["walk_valid"]


def test_clearance_filters_width_and_slope_including_boundary_values():
    # E1 has a wide door but 1:8 ramp, while E2 meets both limits exactly.
    _, task = task_for("clearance", 1)
    assert task["verdict"] == "E2"
    assert reply(task, task["reference_routes"]["E2"])["walk_valid"]
    # E1 has an 80 cm door and E2 has a 1:10 ramp.
    assert task_for("clearance", 2)[1]["verdict"] == "Neither"


def test_cyclic_route_must_check_in_even_when_a_shorter_walk_exists():
    graph, task = task_for("reception", 0)
    assert len(nx.cycle_basis(graph)) == 2
    shortest = nx.shortest_path(graph, "S", "E1")
    assert "R1" not in shortest
    assert not reply(task, shortest)["walk_valid"]
    assert reply(task, task["reference_routes"]["E1"])["walk_valid"]


def test_clearance_graph_is_recovered_from_the_rendered_numeric_tags(tmp_path):
    from src.challenges import Tile, _decode, _render

    panels = _layout("clearance", 1)
    path = tmp_path / "map.png"
    _render(panels, "clearance", path)
    assert _verdict(_routes(_graph(_decode(path, 1)), False)) == "E2"
    panel = panels[0]
    position, door = next((pos, tile) for pos, tile in panel.items() if tile.tag == "85CM")
    panel[position] = Tile(door.id, door.kind, "84CM")
    _render(panels, "clearance", path)
    assert _verdict(_routes(_graph(_decode(path, 1)), False)) == "Neither"
