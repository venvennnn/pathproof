"""PathProof CLI: generate, verify, mutate-test, eval, report, check-determinism."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import click

from src.challenges import challenge
from src.eval_runner import load_tasks_from_dir, run_evaluation
from src.generator import generate_suite
from src.legibility_gate import check_task_legibility, save_rejection_log
from src.manifest import build_manifest, record_dataset_check, verify_determinism
from src.pixel_verify import VerificationError, verify_task_from_pixels
from src.renderer import render_task_png
from src.report_gen import generate_html_report
from src.schema import Manifest, RejectionRecord, SuiteSpec, TaskSpec, VariantType
from tests.test_mutations import run_mutation_suite


def _has_tesseract() -> bool:
    if shutil.which("tesseract") is not None:
        return True
    return Path("C:/Program Files/Tesseract-OCR/tesseract.exe").exists()


def _generate_dataset(seed: int, num_suites: int, output_dir: Path, tier: str = "standard") -> None:
    """Core deterministic dataset generator used by both `generate` and `check-determinism`."""
    images_dir = output_dir / "images"
    tasks_dir = output_dir / "tasks"
    images_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous generated artifacts in output_dir for clean determinism
    for sub in (images_dir, tasks_dir):
        for old in sub.iterdir():
            if old.is_file():
                old.unlink()

    accepted_suites: List[SuiteSpec] = []
    accepted_tasks: List[TaskSpec] = []
    rejections: List[RejectionRecord] = []

    attempt_offset = 0
    while len(accepted_suites) < num_suites:
        suite_idx = len(accepted_suites)
        candidate_seed = seed + attempt_offset * 17
        suite, tasks_dict = generate_suite(seed=candidate_seed, suite_index=suite_idx, hard=tier == "hard")
        attempt_offset += 1

        # Render and run legibility gate on all 5 variants in the candidate suite
        rendered_variants: Dict[VariantType, TaskSpec] = {}
        suite_ok = True
        for var, task in tasks_dict.items():
            rel_img = Path("images") / f"{task.task_id}.png"
            abs_img = output_dir / rel_img
            rt = render_task_png(task, abs_img)
            # Store deterministic relative image_path inside TaskSpec
            rt.image_path = rel_img.as_posix()

            ok, reasons, details = check_task_legibility(rt, abs_img)
            if not ok:
                suite_ok = False
                rejections.append(
                    RejectionRecord(
                        suite_id=suite.suite_id,
                        variant=var.value,
                        seed=task.seed,
                        reasons=reasons,
                        details=details,
                    )
                )
            rendered_variants[var] = rt

        if not suite_ok:
            for rt in rendered_variants.values():
                if rt.image_path:
                    (output_dir / rt.image_path).unlink(missing_ok=True)
            continue

        accepted_suites.append(suite)
        for var in VariantType:
            rt = rendered_variants[var]
            accepted_tasks.append(rt)
            (tasks_dir / f"{rt.task_id}.json").write_text(
                json.dumps(rt.model_dump(mode="json"), indent=2, sort_keys=True),
                encoding="utf-8",
            )

    # Persist consolidated suites.json, ground_truth.json, rejection_log.json, manifest.json
    (output_dir / "suites.json").write_text(
        json.dumps(
            {"suites": [s.model_dump(mode="json") for s in accepted_suites]},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    gt_consolidated = {
        t.task_id: t.ground_truth.model_dump(mode="json") for t in accepted_tasks
    }
    (output_dir / "ground_truth.json").write_text(
        json.dumps(gt_consolidated, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    save_rejection_log(rejections, output_dir / "rejection_log.json")
    build_manifest(output_dir, seed=seed, num_suites=num_suites, tier=tier)


@click.group()
def cli() -> None:
    """PathProof: Deterministic Spatial-Constraint Visual Task Factory."""


@cli.command()
@click.option("--seed", type=int, default=42, show_default=True, help="Master deterministic seed.")
@click.option("--num-suites", type=click.IntRange(min=1), help="Defaults to 6 for Standard and 5 for Hard.")
@click.option("--tier", type=click.Choice(["standard", "hard"]), default="standard", show_default=True)
@click.option("--output-dir", type=Path, help="Defaults to output for Standard and output-hard for Hard.")
def generate(seed: int, num_suites: Optional[int], tier: str, output_dir: Optional[Path]) -> None:
    """Generate linked 5-variant floorplan suites, PNGs, legibility log, and manifest."""
    num_suites = num_suites if num_suites is not None else (5 if tier == "hard" else 6)
    output_dir = output_dir or Path("output-hard" if tier == "hard" else "output")
    _generate_dataset(seed=seed, num_suites=num_suites, output_dir=output_dir, tier=tier)
    click.echo(f"Generated {num_suites} suites ({num_suites * 5} tasks) into {output_dir}/")


@cli.command()
@click.option("--output-dir", type=Path, default=Path("output"), show_default=True)
@click.option(
    "--ocr/--no-ocr",
    default=None,
    help="Force Tesseract OCR on/off (default: auto-detect tesseract binary).",
)
def verify(output_dir: Path, ocr: Optional[bool]) -> None:
    """Verify every generated PNG via pixel read-back + Tesseract OCR + networkx re-solve."""
    (output_dir / "pixel_ocr_check.json").unlink(missing_ok=True)
    tasks = load_tasks_from_dir(output_dir / "tasks")
    if not tasks:
        raise click.ClickException(f"No tasks found under {output_dir / 'tasks'}")

    run_ocr = _has_tesseract() if ocr is None else ocr
    if ocr is True and not _has_tesseract():
        raise click.ClickException("--ocr requested, but tesseract binary was not found.")

    failures: List[str] = []
    for task in tasks:
        assert task.image_path is not None
        img_path = output_dir / task.image_path
        try:
            verify_task_from_pixels(task, image_path=img_path, run_ocr=run_ocr)
        except VerificationError as exc:
            failures.append(str(exc))

    if failures:
        for f in failures:
            click.echo(f"FAIL: {f}", err=True)
        sys.exit(1)

    if run_ocr:
        record_dataset_check(output_dir, "pixel_ocr_check", tasks_verified=len(tasks))
    ocr_note = "with Tesseract OCR" if run_ocr else "with pixel read-back only"
    click.echo(f"Verified {len(tasks)}/{len(tasks)} tasks {ocr_note}.")


@cli.command("mutate-test")
@click.option("--output-dir", type=Path, default=Path("output"), show_default=True)
def mutate_test(output_dir: Path) -> None:
    """Run spec and PNG rendering mutation tests and assert 100% catch rate."""
    with tempfile.TemporaryDirectory() as tmp:
        results = run_mutation_suite(Path(tmp))

    click.echo(f"\n{'Mutation':<34} {'Variant':<16} {'Caught':<8}")
    click.echo("-" * 62)
    for r in results:
        click.echo(f"{r['mutation']:<34} {r['variant']:<16} {str(r['caught']):<8}")

    caught = sum(1 for r in results if r["caught"])
    total = len(results)
    click.echo(f"\nMutation Catch Rate: {caught}/{total} ({caught / total * 100:.1f}%)")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "mutation_summary.json").write_text(
        json.dumps(
            {"total": total, "caught": caught, "catch_rate": caught / total, "mutations": results},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    if caught != total:
        sys.exit(1)


@cli.command("eval")
@click.option("--output-dir", type=Path, default=Path("output"), show_default=True)
@click.option("--runs-dir", type=Path, default=Path("runs"), show_default=True)
@click.option("--from-cache/--live", default=True, show_default=True)
@click.option("--adapter", type=str, default="openai", show_default=True)
@click.option("--model", type=str, default=None)
@click.option("--base-url", type=str, default=None)
@click.option("--api-key-env", type=str, default=None)
@click.option("--gauge-rr/--no-gauge-rr", default=False, show_default=True)
@click.option("--gauge-subset", type=int, default=20, show_default=True)
@click.option("--limit", type=click.IntRange(min=1), help="Run a live smoke test on the first N tasks.")
@click.option("--workers", type=click.IntRange(min=1), default=1, show_default=True, help="Concurrent tasks in live evaluation.")
def eval_cmd(
    output_dir: Path,
    runs_dir: Path,
    from_cache: bool,
    adapter: str,
    model: Optional[str],
    base_url: Optional[str],
    api_key_env: Optional[str],
    gauge_rr: bool,
    gauge_subset: int,
    limit: Optional[int],
    workers: int,
) -> None:
    """Evaluate VLM responses (cached or live) with 3-level anti-shortcut grader."""
    if limit is not None and from_cache:
        raise click.UsageError("--limit requires --live.")
    if workers != 1 and from_cache:
        raise click.UsageError("--workers requires --live.")
    metrics_by_model = run_evaluation(
        tasks_dir=output_dir / "tasks",
        runs_dir=runs_dir,
        output_dir=output_dir,
        from_cache=from_cache,
        adapter_type=adapter,
        model_name=model,
        base_url=base_url,
        api_key_env=api_key_env,
        gauge_rr=gauge_rr,
        gauge_subset_size=gauge_subset,
        task_limit=limit,
        workers=workers,
    )
    for m_name, m in sorted(metrics_by_model.items()):
        click.echo(
            f"[{m_name}] {m.total_tasks} tasks, {m.total_suites} suites | "
            f"verdict={m.raw_verdict_accuracy.numerator}/{m.raw_verdict_accuracy.denominator} "
            f"strict_walk={m.route_walk_strict_accuracy.numerator}/{m.route_walk_strict_accuracy.denominator} "
            f"format_violations={m.route_format_violation_rate.numerator}/{m.route_format_violation_rate.denominator} "
            f"strict_suite_pass={m.strict_suite_pass_rate.numerator}/{m.strict_suite_pass_rate.denominator}"
        )


@cli.command()
@click.option("--output-dir", type=Path, default=Path("output"), show_default=True)
@click.option("--tracing-dir", type=Path, help="Include scores and an image from this tracing dataset.")
def report(output_dir: Path, tracing_dir: Optional[Path]) -> None:
    """Generate static HTML diagnostic report with green vs red route overlays."""
    if tracing_dir is None and output_dir == Path("output"):
        tracing_dir = Path("output-tracing")
    out = generate_html_report(output_dir, tracing_dir=tracing_dir)
    click.echo(f"Generated static HTML report: {out}")


@cli.command("check-determinism")
@click.option("--output-dir", type=Path, default=Path("output"), show_default=True)
def check_determinism(output_dir: Path) -> None:
    """Regenerate into a temp directory and assert every SHA-256 hash matches manifest.json."""
    manifest_path = output_dir / "manifest.json"
    (output_dir / "determinism_check.json").unlink(missing_ok=True)
    if not manifest_path.exists():
        raise click.ClickException(f"Missing manifest: {manifest_path}")
    manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = Path(tmp) / "output"
        _generate_dataset(seed=manifest.seed, num_suites=manifest.num_suites, output_dir=tmp_out, tier=manifest.tier)
        ok, mismatches = verify_determinism(manifest_path, tmp_out)
        current_ok, current_mismatches = verify_determinism(manifest_path, output_dir)
        pixels_ok, pixel_mismatches = verify_determinism(manifest_path, tmp_out, compare_pixels=True)
        current_pixels_ok, current_pixel_mismatches = verify_determinism(
            manifest_path, output_dir, compare_pixels=True
        )

    png_count = sum(entry.pixel_sha256 is not None for entry in manifest.files)
    if pixels_ok and current_pixels_ok:
        click.echo(f"Pixel determinism check PASSED: {png_count}/{png_count} PNGs match decoded RGB hashes.")
    if not all((ok, current_ok, pixels_ok, current_pixels_ok)):
        for m in dict.fromkeys(mismatches + current_mismatches + pixel_mismatches + current_pixel_mismatches):
            click.echo(f"DETERMINISM MISMATCH: {m}", err=True)
        sys.exit(1)

    record_dataset_check(
        output_dir, "determinism_check", files_verified=len(manifest.files), pngs_verified=png_count
    )
    click.echo(
        f"Determinism check PASSED: {len(manifest.files)}/{len(manifest.files)} files match SHA-256 manifest."
    )


cli.add_command(challenge)

if __name__ == "__main__":
    cli()
