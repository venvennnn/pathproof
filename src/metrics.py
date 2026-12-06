"""6-metric diagnostic scorecard and Gauge R&R repeatability computation."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from src.schema import GaugeRRStats, GradeResult, ModelMetrics, VariantType


def _strict_pass(r: GradeResult) -> bool:
    return (
        not r.unparseable
        and r.verdict_correct
        and r.blocking_barrier_correct
        and r.route_strict_valid
    )


def compute_gauge_rr(results: List[GradeResult]) -> Optional[GaugeRRStats]:
    """Compute within-prompt repeatability and across-phrasing invariance from multi-run results."""
    by_task_phrasing: Dict[tuple[str, str], List[GradeResult]] = defaultdict(list)
    by_task: Dict[str, List[GradeResult]] = defaultdict(list)

    for r in results:
        by_task_phrasing[(r.task_id, r.phrasing_id)].append(r)
        by_task[r.task_id].append(r)

    multi_repeat_groups = [g for g in by_task_phrasing.values() if len(g) >= 2]
    multi_phrasing_tasks = [
        tid for tid, grp in by_task.items() if len({x.phrasing_id for x in grp}) >= 2
    ]

    if not multi_repeat_groups and not multi_phrasing_tasks:
        return None

    within_scores: List[float] = []
    route_scores: List[float] = []
    for grp in multi_repeat_groups:
        verdicts = [x.predicted_verdict or "__UNPARSEABLE__" for x in grp]
        most_common_v = Counter(verdicts).most_common(1)[0][1]
        within_scores.append(most_common_v / len(verdicts))

        routes = [tuple(x.predicted_route) for x in grp]
        most_common_r = Counter(routes).most_common(1)[0][1]
        route_scores.append(most_common_r / len(routes))

    phrasing_agreements: List[float] = []
    for tid in multi_phrasing_tasks:
        grp = by_task[tid]
        per_phrasing: Dict[str, str] = {}
        by_p: Dict[str, List[str]] = defaultdict(list)
        for x in grp:
            by_p[x.phrasing_id].append(x.predicted_verdict or "__UNPARSEABLE__")
        for pid, vs in by_p.items():
            per_phrasing[pid] = Counter(vs).most_common(1)[0][0]
        mode_vals = list(per_phrasing.values())
        if len(mode_vals) >= 2:
            agree = Counter(mode_vals).most_common(1)[0][1] / len(mode_vals)
            phrasing_agreements.append(agree)

    max_repeats = max((len(g) for g in multi_repeat_groups), default=1)
    num_phrasings = max((len({x.phrasing_id for x in grp}) for grp in by_task.values()), default=1)

    return GaugeRRStats(
        num_tasks=len(multi_phrasing_tasks) or len({tid for tid, _ in by_task_phrasing.keys()}),
        num_repeats=max_repeats,
        num_phrasings=num_phrasings,
        within_prompt_consistency=round(
            sum(within_scores) / len(within_scores) if within_scores else 1.0, 4
        ),
        phrasing_invariance=round(
            sum(phrasing_agreements) / len(phrasing_agreements) if phrasing_agreements else 1.0, 4
        ),
        route_consistency=round(
            sum(route_scores) / len(route_scores) if route_scores else 1.0, 4
        ),
    )


def compute_model_metrics(model_name: str, all_results: List[GradeResult]) -> ModelMetrics:
    """Compute the 6-metric diagnostic scorecard (+ Gauge R&R) for a model."""
    # Primary evaluation slice: default phrasing, repeat 0 (one record per task)
    primary = [
        r for r in all_results if r.phrasing_id == "default" and r.repeat_idx == 0
    ]
    if not primary:
        # Fallback: first record per task_id
        seen: Dict[str, GradeResult] = {}
        for r in all_results:
            if r.task_id not in seen:
                seen[r.task_id] = r
        primary = list(seen.values())

    n = len(primary)
    if n == 0:
        return ModelMetrics(
            model_name=model_name,
            total_tasks=0,
            total_suites=0,
            raw_verdict_accuracy=0.0,
            strict_suite_pass_rate=0.0,
            counterfactual_flip_rate=0.0,
            style_invariance=0.0,
            rotation_invariance=0.0,
            style_rotation_invariance=0.0,
            false_reachability_rate=0.0,
            right_answer_wrong_route_rate=0.0,
            unparseable_rate=0.0,
            route_strict_accuracy=0.0,
            route_lenient_accuracy=0.0,
            blocking_barrier_accuracy=0.0,
        )

    suites: Dict[str, Dict[VariantType, GradeResult]] = defaultdict(dict)
    for r in primary:
        suites[r.suite_id][r.variant] = r

    # 1. Raw Verdict Accuracy
    raw_verdict_acc = sum(1 for r in primary if r.verdict_correct) / n

    # 2. Strict Suite-Pass Rate (all 5 variants strictly solved)
    full_suites = [s for s in suites.values() if len(s) == 5]
    strict_suite_pass = (
        sum(1 for s in full_suites if all(_strict_pass(v) for v in s.values())) / len(full_suites)
        if full_suites
        else 0.0
    )

    # 3. Counterfactual Flip Rate (baseline -> flip)
    base_passed_suites = [
        s for s in suites.values()
        if VariantType.BASELINE in s and _strict_pass(s[VariantType.BASELINE])
    ]
    flip_rate = (
        sum(
            1
            for s in base_passed_suites
            if VariantType.FLIP in s and _strict_pass(s[VariantType.FLIP])
        )
        / len(base_passed_suites)
        if base_passed_suites
        else 0.0
    )

    # 4. Style & Rotation Invariance (baseline -> restyle / rotation)
    style_inv = (
        sum(
            1
            for s in base_passed_suites
            if VariantType.RESTYLE in s and _strict_pass(s[VariantType.RESTYLE])
        )
        / len(base_passed_suites)
        if base_passed_suites
        else 0.0
    )
    rot_inv = (
        sum(
            1
            for s in base_passed_suites
            if VariantType.ROTATION in s and _strict_pass(s[VariantType.ROTATION])
        )
        / len(base_passed_suites)
        if base_passed_suites
        else 0.0
    )
    style_rot_inv = (
        sum(
            1
            for s in base_passed_suites
            if VariantType.RESTYLE in s
            and VariantType.ROTATION in s
            and _strict_pass(s[VariantType.RESTYLE])
            and _strict_pass(s[VariantType.ROTATION])
        )
        / len(base_passed_suites)
        if base_passed_suites
        else 0.0
    )

    # 5. False-Reachability Rate (hallucinating a route on none_reachable)
    none_tasks = [r for r in primary if r.variant == VariantType.NONE_REACHABLE]
    false_reach_rate = (
        sum(1 for r in none_tasks if r.false_reachability) / len(none_tasks)
        if none_tasks
        else 0.0
    )

    # 6. Right-Answer-Wrong-Route Rate & auxiliary metrics
    rawr_rate = sum(1 for r in primary if r.right_answer_wrong_route) / n
    unparse_rate = sum(1 for r in primary if r.unparseable) / n
    route_strict_acc = sum(1 for r in primary if r.route_strict_valid) / n
    route_lenient_acc = sum(1 for r in primary if r.route_lenient_valid) / n
    bb_acc = sum(1 for r in primary if r.blocking_barrier_correct) / n

    gauge_rr = compute_gauge_rr(all_results)

    return ModelMetrics(
        model_name=model_name,
        total_tasks=n,
        total_suites=len(suites),
        raw_verdict_accuracy=round(raw_verdict_acc, 4),
        strict_suite_pass_rate=round(strict_suite_pass, 4),
        counterfactual_flip_rate=round(flip_rate, 4),
        style_invariance=round(style_inv, 4),
        rotation_invariance=round(rot_inv, 4),
        style_rotation_invariance=round(style_rot_inv, 4),
        false_reachability_rate=round(false_reach_rate, 4),
        right_answer_wrong_route_rate=round(rawr_rate, 4),
        unparseable_rate=round(unparse_rate, 4),
        route_strict_accuracy=round(route_strict_acc, 4),
        route_lenient_accuracy=round(route_lenient_acc, 4),
        blocking_barrier_accuracy=round(bb_acc, 4),
        gauge_rr=gauge_rr,
    )


def save_metrics_report(
    metrics_by_model: Dict[str, ModelMetrics], output_path: Path
) -> None:
    """Save metrics.json with deterministic key ordering."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "models": {
            k: v.model_dump(mode="json") for k, v in sorted(metrics_by_model.items())
        }
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
