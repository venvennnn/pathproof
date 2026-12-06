"""Diagnostic scorecard and Gauge R&R repeatability computation."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.schema import GaugeRRStats, GradeResult, ModelMetrics, Rate, VariantType


def _strict_pass(r: GradeResult) -> bool:
    return (
        not r.unparseable
        and r.verdict_correct
        and r.blocking_barrier_correct
        and r.route_strict_valid
    )


def _rate(outcomes: Iterable[bool]) -> Rate:
    results = list(outcomes)
    return Rate(numerator=sum(results), denominator=len(results))


def _agreement_rate(groups: Iterable[list]) -> Rate:
    sizes = [(Counter(group).most_common(1)[0][1], len(group)) for group in groups]
    return Rate(numerator=sum(matches for matches, _ in sizes), denominator=sum(size for _, size in sizes))


def compute_gauge_rr(results: List[GradeResult]) -> Optional[GaugeRRStats]:
    """Measure agreement with the modal response across repeats and phrasings."""
    by_task: Dict[str, Dict[str, List[GradeResult]]] = defaultdict(lambda: defaultdict(list))
    for result in results:
        by_task[result.task_id][result.phrasing_id].append(result)

    repeat_groups = []
    phrasing_modes = []
    measured_tasks = 0
    for phrases in by_task.values():
        repeats = [group for group in phrases.values() if len(group) > 1]
        repeat_groups.extend(repeats)
        if len(phrases) > 1:
            phrasing_modes.append([
                Counter(result.predicted_verdict for result in group).most_common(1)[0][0]
                for group in phrases.values()
            ])
        measured_tasks += bool(repeats or len(phrases) > 1)
    if not measured_tasks:
        return None

    return GaugeRRStats(
        num_tasks=measured_tasks,
        num_repeats=max(map(len, repeat_groups), default=1),
        num_phrasings=max(map(len, by_task.values()), default=1),
        within_prompt_consistency=_agreement_rate(
            [result.predicted_verdict for result in group] for group in repeat_groups
        ),
        phrasing_invariance=_agreement_rate(phrasing_modes),
        route_consistency=_agreement_rate(
            [tuple(result.predicted_route) for result in group] for group in repeat_groups
        ),
    )


def compute_model_metrics(model_name: str, all_results: List[GradeResult]) -> ModelMetrics:
    """Compute rates on default phrasing, repeat zero, falling back to one result per task."""
    first_results: Dict[str, GradeResult] = {}
    for result in all_results:
        first_results.setdefault(result.task_id, result)
    primary = [
        result for result in all_results if result.phrasing_id == "default" and result.repeat_idx == 0
    ] or list(first_results.values())
    parsed = [result for result in primary if not result.unparseable]
    suites: Dict[str, Dict[VariantType, GradeResult]] = defaultdict(dict)
    for result in primary:
        suites[result.suite_id][result.variant] = result
    passed_baselines = [
        suite for suite in suites.values()
        if VariantType.BASELINE in suite and _strict_pass(suite[VariantType.BASELINE])
    ]

    def conditional_pass(*variants: VariantType) -> Rate:
        return _rate(
            all(variant in suite and _strict_pass(suite[variant]) for variant in variants)
            for suite in passed_baselines
        )

    def verdict_pair(variant: VariantType) -> Rate:
        pairs = [
            (suite[VariantType.BASELINE], suite[variant])
            for suite in suites.values()
            if VariantType.BASELINE in suite and variant in suite
            and not suite[VariantType.BASELINE].unparseable and not suite[variant].unparseable
        ]
        return _rate(
            (baseline.predicted_verdict != candidate.predicted_verdict)
            == (baseline.expected_verdict != candidate.expected_verdict)
            for baseline, candidate in pairs
        )

    return ModelMetrics(
        model_name=model_name,
        total_tasks=len(primary),
        total_suites=len(suites),
        raw_verdict_accuracy=_rate(r.verdict_correct for r in primary),
        strict_suite_pass_rate=_rate(
            all(_strict_pass(r) for r in suite.values()) for suite in suites.values() if len(suite) == len(VariantType)
        ),
        flip_variant_pass_given_baseline_pass=conditional_pass(VariantType.FLIP),
        style_variant_pass_given_baseline_pass=conditional_pass(VariantType.RESTYLE),
        rotation_variant_pass_given_baseline_pass=conditional_pass(VariantType.ROTATION),
        style_rotation_variant_pass_given_baseline_pass=conditional_pass(VariantType.RESTYLE, VariantType.ROTATION),
        verdict_flip_rate=verdict_pair(VariantType.FLIP),
        verdict_style_invariance=verdict_pair(VariantType.RESTYLE),
        verdict_rotation_invariance=verdict_pair(VariantType.ROTATION),
        false_reachability_rate=_rate(
            r.false_reachability for r in primary if r.variant == VariantType.NONE_REACHABLE
        ),
        right_answer_wrong_route_rate=_rate(r.right_answer_wrong_route for r in primary),
        unparseable_rate=_rate(r.unparseable for r in primary),
        route_strict_accuracy=_rate(r.route_strict_valid for r in primary),
        route_lenient_accuracy=_rate(r.route_lenient_valid for r in primary),
        route_walk_strict_accuracy=_rate(r.route_walk_valid_strict for r in primary),
        route_walk_lenient_accuracy=_rate(r.route_walk_valid_lenient for r in primary),
        route_format_violation_rate=_rate(not r.route_format_compliant for r in parsed),
        blocking_barrier_type_accuracy=_rate(r.blocking_barrier_type_correct for r in primary),
        blocking_barrier_accuracy=_rate(r.blocking_barrier_correct for r in primary),
        barrier_location_missing_count=sum(r.barrier_location_missing for r in primary),
        gauge_rr=compute_gauge_rr(all_results),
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
