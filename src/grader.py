"""3-level anti-shortcut grader with robust JSON/regex parsing and ID normalization."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from src.schema import (
    GradeResult,
    ParsedModelOutput,
    TaskSpec,
    VerdictType,
)

VALID_VERDICTS = {"E1", "E2", "Both", "Neither"}


def normalize_id(raw: Any) -> str:
    """Normalize node/corridor identifiers like 'j3', 'junction 3', 'J-3' -> 'J3'."""
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    low = re.sub(r"[\s_\-]+", "", s.lower())
    if low in {"s", "start"}:
        return "S"
    m_e = re.fullmatch(r"(?:e|entrance)(\d+)", low)
    if m_e:
        return f"E{m_e.group(1)}"
    m_j = re.fullmatch(r"(?:j|junction)(\d+)", low)
    if m_j:
        return f"J{m_j.group(1)}"
    m_c = re.fullmatch(r"(?:c|corridor|seg|segment)(\d+)", low)
    if m_c:
        return f"C{m_c.group(1)}"
    return s.upper()


def normalize_verdict(raw: Any) -> Optional[str]:
    """Normalize verdict string into E1 | E2 | Both | Neither."""
    if raw is None:
        return None
    low = re.sub(r"[\s_\-]+", "", str(raw).strip().lower())
    mapping = {
        "e1": "E1",
        "entrance1": "E1",
        "onlye1": "E1",
        "e2": "E2",
        "entrance2": "E2",
        "onlye2": "E2",
        "both": "Both",
        "e1ande2": "Both",
        "neither": "Neither",
        "none": "Neither",
        "nonereachable": "Neither",
        "blocked": "Neither",
    }
    return mapping.get(low)


def normalize_barrier_type(raw: Any) -> str:
    """Normalize barrier type name."""
    if raw is None:
        return ""
    low = re.sub(r"[\s\-]+", "_", str(raw).strip().lower())
    aliases = {
        "stair": "stairs",
        "stairs": "stairs",
        "staircase": "stairs",
        "barrier": "barrier",
        "barricade": "barrier",
        "blocked": "barrier",
        "narrow_door": "narrow_door",
        "narrowdoor": "narrow_door",
        "door": "narrow_door",
    }
    return aliases.get(low, low)


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return cleaned


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = text[start : end + 1]
    # Remove trailing commas before } or ]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def parse_model_response(raw_response: str) -> ParsedModelOutput:
    """Parse VLM output using strict JSON first, then fence/JSON cleanup, then regex."""
    if not raw_response or not raw_response.strip():
        return ParsedModelOutput(parse_mode="unparseable")

    text = raw_response.strip()

    # 1. Strict JSON
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "verdict" in obj:
            norm_v = normalize_verdict(obj.get("verdict"))
            if norm_v in VALID_VERDICTS:
                route_raw = obj.get("route") or []
                route = [normalize_id(x) for x in route_raw] if isinstance(route_raw, list) else []
                bb = obj.get("blocking_barrier")
                return ParsedModelOutput(
                    verdict=norm_v,
                    blocking_barrier=bb if isinstance(bb, dict) else None,
                    route=[r for r in route if r],
                    parse_mode="strict_json",
                )
    except json.JSONDecodeError:
        pass

    # 2. Code-fence / relaxed JSON extraction
    unfenced = _strip_code_fences(text)
    obj = _extract_json_object(unfenced)
    if obj is not None and "verdict" in obj:
        norm_v = normalize_verdict(obj.get("verdict"))
        if norm_v in VALID_VERDICTS:
            route_raw = obj.get("route") or []
            if isinstance(route_raw, str):
                route_raw = re.split(r"[,\s\->]+", route_raw)
            route = [normalize_id(x) for x in route_raw] if isinstance(route_raw, list) else []
            bb = obj.get("blocking_barrier")
            return ParsedModelOutput(
                verdict=norm_v,
                blocking_barrier=bb if isinstance(bb, dict) else None,
                route=[r for r in route if r],
                parse_mode="regex_fallback",
            )

    # 3. Regex fallback on mangled text
    v_match = re.search(
        r'"?verdict"?\s*[:=]\s*"?(E1|E2|Both|Neither|None)"?',
        unfenced,
        flags=re.IGNORECASE,
    )
    if v_match:
        norm_v = normalize_verdict(v_match.group(1))
        if norm_v in VALID_VERDICTS:
            r_match = re.search(r'"?route"?\s*[:=]\s*\[([^\]]*)\]', unfenced, flags=re.IGNORECASE)
            route: List[str] = []
            if r_match:
                items = re.findall(r'["\']?([A-Za-z0-9_\-\s]+?)["\']?(?:,|$)', r_match.group(1))
                route = [normalize_id(x) for x in items if x.strip()]
            bb: Optional[Dict[str, Any]] = None
            bt_m = re.search(
                r'"?barrier_type"?\s*[:=]\s*"?([A-Za-z_ ]+)"?', unfenced, flags=re.IGNORECASE
            )
            loc_m = re.search(
                r'"?location_id"?\s*[:=]\s*"?([A-Za-z0-9_\-]+)"?', unfenced, flags=re.IGNORECASE
            )
            if bt_m or loc_m:
                bb = {
                    "barrier_type": bt_m.group(1).strip() if bt_m else "",
                    "location_id": normalize_id(loc_m.group(1)) if loc_m else "",
                }
            return ParsedModelOutput(
                verdict=norm_v,
                blocking_barrier=bb,
                route=[r for r in route if r],
                parse_mode="regex_fallback",
            )

    return ParsedModelOutput(parse_mode="unparseable")


def _build_passable_graph(task: TaskSpec) -> Tuple[nx.Graph, Dict[Tuple[str, str], str]]:
    """Build junction-level passable graph and (u,v)->corridor_id lookup."""
    g = nx.Graph()
    for nid in task.graph.nodes:
        if not nid.startswith("C"):
            g.add_node(nid)
    edge_cid: Dict[Tuple[str, str], str] = {}
    for er in task.graph.edges:
        if er.passable:
            g.add_edge(er.u, er.v, corridor_id=er.corridor_id)
            edge_cid[(er.u, er.v)] = er.corridor_id
            edge_cid[(er.v, er.u)] = er.corridor_id
    return g, edge_cid


def _strip_optional_corridor_ids(
    route: List[str], edge_cid: Dict[Tuple[str, str], str]
) -> Tuple[List[str], bool]:
    """Allow routes with pure junction IDs OR interleaved matching C* corridor IDs."""
    if not route:
        return [], True
    if not any(tok.startswith("C") for tok in route):
        return route, True
    nodes_only: List[str] = []
    i = 0
    while i < len(route):
        tok = route[i]
        if tok.startswith("C"):
            # Must sit between two nodes whose edge is tok
            if not nodes_only or i + 1 >= len(route):
                return route, False
            prev_n = nodes_only[-1]
            next_n = route[i + 1]
            if edge_cid.get((prev_n, next_n)) != tok:
                return route, False
        else:
            nodes_only.append(tok)
        i += 1
    return nodes_only, True


def score_route(
    route: List[str],
    task: TaskSpec,
) -> Tuple[bool, bool]:
    """Compute (route_strict_valid, route_lenient_valid) directly on ground-truth graph."""
    verdict = task.ground_truth.reachable_verdict
    if verdict == VerdictType.NEITHER:
        ok = len(route) == 0
        return ok, ok

    if not route:
        return False, False

    passable_nx, edge_cid = _build_passable_graph(task)
    nodes_route, cid_ok = _strip_optional_corridor_ids(route, edge_cid)
    if not cid_ok or len(nodes_route) < 2:
        return False, False

    target_entrances = (
        {"E1", "E2"} if verdict == VerdictType.BOTH else {verdict.value}
    )
    if nodes_route[0] != "S" or nodes_route[-1] not in target_entrances:
        return False, False

    bad_steps = 0
    for u, v in zip(nodes_route[:-1], nodes_route[1:]):
        if passable_nx.has_edge(u, v):
            continue
        # Lenient check: allow skipping at most 1 intermediate junction (2-hop passable walk)
        if u in passable_nx and v in passable_nx:
            try:
                dist = nx.shortest_path_length(passable_nx, u, v)
                if dist == 2:
                    bad_steps += 1
                    continue
            except nx.NetworkXNoPath:
                pass
        return False, False

    strict_valid = bad_steps == 0
    lenient_valid = bad_steps <= 1
    return strict_valid, lenient_valid


def score_barrier_details(
    pred_bb: Optional[Dict[str, Any]],
    task: TaskSpec,
) -> Tuple[bool, bool, bool]:
    """Return full accuracy, type accuracy, and missing-location status."""
    gt_bbs = task.ground_truth.blocking_barriers
    if not gt_bbs:
        correct = not pred_bb
        return correct, correct, False
    if not pred_bb:
        return False, False, False

    if "barrier_type" in pred_bb or "location_id" in pred_bb:
        predictions = {next(iter(gt_bbs)): pred_bb} if len(gt_bbs) == 1 else {}
    else:
        predictions = {normalize_id(key): value for key, value in pred_bb.items() if isinstance(value, dict)}

    full_correct = type_correct = True
    location_missing = False
    for entrance, expected in gt_bbs.items():
        prediction = predictions.get(entrance, {})
        correct_type = normalize_barrier_type(prediction.get("barrier_type")) == expected.barrier_type
        location = prediction.get("location_id")
        type_correct &= correct_type
        full_correct &= correct_type and normalize_id(location) == expected.location_id
        location_missing |= correct_type and location is None
    return full_correct, type_correct, location_missing


def score_blocking_barrier(pred_bb: Optional[Dict[str, Any]], task: TaskSpec) -> bool:
    """Check whether the predicted types and locations match."""
    return score_barrier_details(pred_bb, task)[0]


def grade_response(
    task: TaskSpec,
    raw_response: str,
    model_name: str,
    phrasing_id: str = "default",
    repeat_idx: int = 0,
) -> GradeResult:
    """Grade a single VLM response against ground truth with 3-level checks."""
    gt = task.ground_truth
    expected_verdict = gt.reachable_verdict.value
    expected_route: List[str] = []
    if expected_verdict in gt.valid_shortest_paths:
        expected_route = list(gt.valid_shortest_paths[expected_verdict])

    parsed = parse_model_response(raw_response)
    if parsed.parse_mode == "unparseable" or parsed.verdict is None:
        return GradeResult(
            task_id=task.task_id,
            suite_id=task.suite_id,
            variant=task.variant,
            model_name=model_name,
            phrasing_id=phrasing_id,
            repeat_idx=repeat_idx,
            unparseable=True,
            expected_verdict=expected_verdict,
            expected_route=expected_route,
            raw_response=raw_response,
            error_reason="unparseable_response",
        )

    verdict_correct = parsed.verdict == expected_verdict
    bb_correct, bb_type_correct, bb_location_missing = score_barrier_details(parsed.blocking_barrier, task)
    route_ids, extra_tokens = [], []
    for token in parsed.route:
        target = route_ids if re.fullmatch(r"(?:S|[EJC]\d+)", token) else extra_tokens
        target.append(token)
    route_strict, route_lenient = score_route(route_ids, task)
    format_compliant = not extra_tokens

    false_reachability = (
        gt.reachable_verdict == VerdictType.NEITHER
        and (parsed.verdict != "Neither" or len(parsed.route) > 0)
    )
    right_answer_wrong_route = verdict_correct and (not route_strict)

    return GradeResult(
        task_id=task.task_id,
        suite_id=task.suite_id,
        variant=task.variant,
        model_name=model_name,
        phrasing_id=phrasing_id,
        repeat_idx=repeat_idx,
        unparseable=False,
        verdict_correct=verdict_correct,
        blocking_barrier_correct=bb_correct,
        blocking_barrier_type_correct=bb_type_correct,
        barrier_location_missing=bb_location_missing,
        route_format_compliant=format_compliant,
        route_extra_tokens=extra_tokens,
        route_walk_valid_strict=route_strict,
        route_walk_valid_lenient=route_lenient,
        route_strict_valid=format_compliant and route_strict,
        route_lenient_valid=format_compliant and route_lenient,
        right_answer_wrong_route=right_answer_wrong_route,
        false_reachability=false_reachability,
        predicted_verdict=parsed.verdict,
        predicted_route=parsed.route,
        predicted_blocking_barrier=parsed.blocking_barrier,
        expected_verdict=expected_verdict,
        expected_route=expected_route,
        raw_response=raw_response,
    )
