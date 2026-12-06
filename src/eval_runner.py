"""Evaluation runner supporting live API calls, --from-cache offline grading, and Gauge R&R."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

from src.adapters import PROMPT_PHRASINGS, VisionAdapter, build_adapter
from src.grader import grade_response
from src.metrics import compute_model_metrics, save_metrics_report
from src.schema import (
    CachedModelRun,
    GradeResult,
    ModelMetrics,
    TaskSpec,
    VariantType,
)


def load_tasks_from_dir(tasks_dir: Path) -> List[TaskSpec]:
    """Load all TaskSpec JSON files from output/tasks/ deterministically."""
    tasks: List[TaskSpec] = []
    for p in sorted(tasks_dir.glob("*.json")):
        tasks.append(TaskSpec.model_validate_json(p.read_text(encoding="utf-8")))
    return tasks


def _cache_filename(task_id: str, phrasing_id: str, repeat_idx: int) -> str:
    if phrasing_id == "default" and repeat_idx == 0:
        return f"{task_id}.json"
    return f"{task_id}__{phrasing_id}__r{repeat_idx}.json"


def _make_correct_json(task: TaskSpec) -> str:
    gt = task.ground_truth
    verdict = gt.reachable_verdict.value
    route = gt.valid_shortest_paths.get(verdict, [])
    if not gt.blocking_barriers:
        bb_obj = None
    else:
        bb_obj = {
            ent: {"barrier_type": b.barrier_type, "location_id": b.location_id}
            for ent, b in sorted(gt.blocking_barriers.items())
        }
    return json.dumps(
        {"verdict": verdict, "blocking_barrier": bb_obj, "route": route},
        sort_keys=True,
    )


def ensure_demo_baseline_cache(
    tasks: List[TaskSpec],
    cache_dir: Path,
    model_name: str = "demo_baseline",
    gauge_subset_size: int = 20,
) -> Path:
    """Create a deterministic synthetic/mock cached run under runs/demo_baseline/.

    Demonstrates realistic VLM behaviors (including right-answer-wrong-route,
    false-reachability hallucination, rotation slip, and unparseable output) so
    `make reproduce` runs end-to-end with zero API keys.
    """
    model_dir = cache_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(2026)

    for idx, task in enumerate(tasks):
        gt = task.ground_truth
        verdict = gt.reachable_verdict.value
        route = list(gt.valid_shortest_paths.get(verdict, []))
        bb_obj = (
            {
                ent: {"barrier_type": b.barrier_type, "location_id": b.location_id}
                for ent, b in sorted(gt.blocking_barriers.items())
            }
            if gt.blocking_barriers
            else None
        )

        # Deterministic diagnostic failure modes for realistic demo scorecard
        suite_num = idx // 5
        raw_resp: str
        if suite_num == 5 and task.variant == VariantType.ROTATION:
            # 1 unparseable response
            raw_resp = "I cannot determine the exact path because the map appears rotated."
        elif task.variant == VariantType.NONE_REACHABLE and (suite_num % 3 == 2):
            # False reachability hallucination on 1/3 of none_reachable tasks
            raw_resp = json.dumps(
                {
                    "verdict": "E1",
                    "blocking_barrier": None,
                    "route": ["S", "J1", "E1"],
                }
            )
        elif task.variant == VariantType.FLIP and (suite_num % 3 == 1):
            # Counterfactual flip failure (sticks to baseline entrance)
            wrong_v = "E2" if verdict == "E1" else "E1"
            raw_resp = json.dumps(
                {
                    "verdict": wrong_v,
                    "blocking_barrier": bb_obj,
                    "route": ["S", "J1", wrong_v],
                }
            )
        elif task.variant == VariantType.RESTYLE and (suite_num == 2):
            # Style invariance drop on 1 suite
            wrong_v = "E2" if verdict == "E1" else "E1"
            raw_resp = json.dumps(
                {
                    "verdict": wrong_v,
                    "blocking_barrier": bb_obj,
                    "route": ["S", "J1", wrong_v],
                }
            )
        elif task.variant == VariantType.BASELINE and (suite_num == 3) and len(route) >= 3:
            # Right-answer-wrong-route on 1 baseline (skips/hallucinates intermediate junction)
            bad_route = [route[0], "J99", route[-1]]
            raw_resp = json.dumps(
                {
                    "verdict": verdict,
                    "blocking_barrier": bb_obj,
                    "route": bad_route,
                }
            )
        elif task.variant == VariantType.ROTATION and (suite_num % 2 == 1):
            # Wrapped markdown JSON with sloppy casing/hyphens (tests robust parser + normalizer)
            norm_route = [x.lower().replace("j", "junction ") for x in route]
            raw_resp = f"```json\n{json.dumps({'verdict': verdict.lower(), 'blocking_barrier': bb_obj, 'route': norm_route})}\n```"
        else:
            raw_resp = _make_correct_json(task)

        rec = CachedModelRun(
            task_id=task.task_id,
            suite_id=task.suite_id,
            variant=task.variant.value,
            model_name=model_name,
            phrasing_id="default",
            repeat_idx=0,
            prompt=PROMPT_PHRASINGS["default"],
            raw_response=raw_resp,
            latency_ms=42.0,
            metadata={"synthetic_demo": True},
        )
        out_file = model_dir / _cache_filename(task.task_id, "default", 0)
        out_file.write_text(
            json.dumps(rec.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    # Gauge R&R subset: 3 repeats x 2 phrasings on up to gauge_subset_size tasks
    gauge_tasks = tasks[: min(gauge_subset_size, len(tasks))]
    for t_idx, task in enumerate(gauge_tasks):
        for phrasing_id, prompt_txt in PROMPT_PHRASINGS.items():
            for rep in range(3):
                if phrasing_id == "default" and rep == 0:
                    continue
                if rep == 2 and phrasing_id == "alt_concise" and (t_idx % 7 == 0):
                    # Mild phrasing/repeat jitter on 1/7th of subset
                    wrong_v = "E2" if task.ground_truth.reachable_verdict.value == "E1" else "E1"
                    raw_r = json.dumps({"verdict": wrong_v, "blocking_barrier": None, "route": ["S", wrong_v]})
                else:
                    raw_r = _make_correct_json(task)
                rec = CachedModelRun(
                    task_id=task.task_id,
                    suite_id=task.suite_id,
                    variant=task.variant.value,
                    model_name=model_name,
                    phrasing_id=phrasing_id,
                    repeat_idx=rep,
                    prompt=prompt_txt,
                    raw_response=raw_r,
                    latency_ms=40.0 + rng.uniform(0.0, 5.0),
                    metadata={"synthetic_demo": True, "gauge_rr": True},
                )
                out_file = model_dir / _cache_filename(task.task_id, phrasing_id, rep)
                out_file.write_text(
                    json.dumps(rec.model_dump(mode="json"), indent=2, sort_keys=True),
                    encoding="utf-8",
                )

    return model_dir


def run_evaluation(
    tasks_dir: Path,
    runs_dir: Path,
    output_dir: Path,
    from_cache: bool = True,
    adapter_type: str = "openai",
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key_env: Optional[str] = None,
    gauge_rr: bool = False,
    gauge_subset_size: int = 20,
) -> Dict[str, ModelMetrics]:
    """Run live or cached VLM evaluation, grade all responses, and export metrics.json."""
    tasks = load_tasks_from_dir(tasks_dir)
    task_map: Dict[str, TaskSpec] = {t.task_id: t for t in tasks}

    if not from_cache:
        if not model_name:
            raise ValueError("--model is required for live evaluation")
        adapter: VisionAdapter = build_adapter(
            adapter_type=adapter_type,
            model_name=model_name,
            base_url=base_url,
            api_key_env=api_key_env,
        )
        model_cache = runs_dir / model_name.replace("/", "_")
        model_cache.mkdir(parents=True, exist_ok=True)

        for task in tasks:
            assert task.image_path is not None
            img_path = Path(task.image_path)
            if not img_path.exists():
                img_path = tasks_dir.parent / task.image_path
            raw_resp, latency_ms = adapter.predict(img_path, PROMPT_PHRASINGS["default"])
            rec = CachedModelRun(
                task_id=task.task_id,
                suite_id=task.suite_id,
                variant=task.variant.value,
                model_name=model_name,
                phrasing_id="default",
                repeat_idx=0,
                prompt=PROMPT_PHRASINGS["default"],
                raw_response=raw_resp,
                latency_ms=round(latency_ms, 2),
            )
            (model_cache / _cache_filename(task.task_id, "default", 0)).write_text(
                json.dumps(rec.model_dump(mode="json"), indent=2, sort_keys=True),
                encoding="utf-8",
            )

        if gauge_rr:
            for task in tasks[: min(gauge_subset_size, len(tasks))]:
                assert task.image_path is not None
                img_path = Path(task.image_path)
                if not img_path.exists():
                    img_path = tasks_dir.parent / task.image_path
                for phrasing_id, prompt_txt in PROMPT_PHRASINGS.items():
                    for rep in range(3):
                        if phrasing_id == "default" and rep == 0:
                            continue
                        raw_resp, latency_ms = adapter.predict(img_path, prompt_txt)
                        rec = CachedModelRun(
                            task_id=task.task_id,
                            suite_id=task.suite_id,
                            variant=task.variant.value,
                            model_name=model_name,
                            phrasing_id=phrasing_id,
                            repeat_idx=rep,
                            prompt=prompt_txt,
                            raw_response=raw_resp,
                            latency_ms=round(latency_ms, 2),
                        )
                        (model_cache / _cache_filename(task.task_id, phrasing_id, rep)).write_text(
                            json.dumps(rec.model_dump(mode="json"), indent=2, sort_keys=True),
                            encoding="utf-8",
                        )

    # Ensure demo_baseline cache exists if runs_dir has no cached runs yet
    if not runs_dir.exists() or not any(p.is_dir() for p in runs_dir.iterdir()):
        ensure_demo_baseline_cache(tasks, runs_dir, model_name="demo_baseline")

    # Grade all model cache directories (or specific model_name if provided)
    model_dirs = sorted(p for p in runs_dir.iterdir() if p.is_dir())
    if model_name and not from_cache:
        target_slug = model_name.replace("/", "_")
        model_dirs = [p for p in model_dirs if p.name == target_slug]
    elif model_name and from_cache:
        target_slug = model_name.replace("/", "_")
        matched = [p for p in model_dirs if p.name == target_slug]
        if matched:
            model_dirs = matched

    metrics_by_model: Dict[str, ModelMetrics] = {}
    all_grades_by_model: Dict[str, List[dict]] = {}

    for mdir in model_dirs:
        m_name = mdir.name
        grades: List[GradeResult] = []
        for rfile in sorted(mdir.glob("*.json")):
            cached = CachedModelRun.model_validate_json(rfile.read_text(encoding="utf-8"))
            task = task_map.get(cached.task_id)
            if task is None:
                continue
            gr = grade_response(
                task=task,
                raw_response=cached.raw_response,
                model_name=m_name,
                phrasing_id=cached.phrasing_id,
                repeat_idx=cached.repeat_idx,
            )
            grades.append(gr)

        metrics_by_model[m_name] = compute_model_metrics(m_name, grades)
        all_grades_by_model[m_name] = [g.model_dump(mode="json") for g in grades]

    save_metrics_report(metrics_by_model, output_dir / "metrics.json")
    (output_dir / "grades.json").write_text(
        json.dumps(all_grades_by_model, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return metrics_by_model
