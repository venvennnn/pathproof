"""Mutation test suite proving 100% catch rate on spec and PNG rendering mutations."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import pytest
from PIL import Image

from src.generator import generate_suite
from src.legibility_gate import check_task_legibility
from src.pixel_verify import VerificationError, verify_task_from_pixels
from src.renderer import PALETTES, render_task_png
from src.schema import CellType, TaskSpec, VariantType, VerdictType


def _tesseract_available() -> bool:
    if shutil.which("tesseract") is not None:
        return True
    return Path("C:/Program Files/Tesseract-OCR/tesseract.exe").exists()


def _make_clean_suite(tmp_path: Path, seed: int = 77) -> Dict[VariantType, TaskSpec]:
    _suite, tasks = generate_suite(seed=seed, suite_index=0)
    rendered: Dict[VariantType, TaskSpec] = {}
    for var, task in tasks.items():
        png_path = tmp_path / f"{task.task_id}.png"
        rendered[var] = render_task_png(task, png_path)
    return rendered


# --- Spec mutations ---


def mutate_corrupt_verdict(task: TaskSpec, png_path: Path) -> Tuple[TaskSpec, Path]:
    """Spec mutation 1: Corrupt reachable_verdict in ground_truth."""
    mut = task.model_copy(deep=True)
    cur = mut.ground_truth.reachable_verdict
    mut.ground_truth.reachable_verdict = (
        VerdictType.E2 if cur == VerdictType.E1 else VerdictType.E1
    )
    return mut, png_path


def mutate_swap_blocking_barriers(task: TaskSpec, png_path: Path) -> Tuple[TaskSpec, Path]:
    """Spec mutation 2: Swap blocking_barriers entries without updating graph/PNG."""
    mut = task.model_copy(deep=True)
    bbs = mut.ground_truth.blocking_barriers
    if "E1" in bbs and "E2" in bbs:
        b1 = bbs["E1"].model_copy(deep=True)
        b2 = bbs["E2"].model_copy(deep=True)
        b1.entrance = "E2"
        b2.entrance = "E1"
        mut.ground_truth.blocking_barriers = {"E1": b2, "E2": b1}
    else:
        only_key = next(iter(bbs.keys()))
        other_key = "E2" if only_key == "E1" else "E1"
        b = bbs[only_key].model_copy(deep=True)
        b.entrance = other_key
        mut.ground_truth.blocking_barriers = {other_key: b}
    return mut, png_path


def mutate_move_barrier_in_graph_only(task: TaskSpec, png_path: Path) -> Tuple[TaskSpec, Path]:
    """Spec mutation 3: Move a barrier in graph.json without updating ground_truth.json or PNG."""
    mut = task.model_copy(deep=True)
    # Find the blocked edge and swap its barrier cell to a plain corridor in graph only
    for er in mut.graph.edges:
        if not er.passable and er.barrier_cell is not None:
            bcell = tuple(er.barrier_cell)
            for c in mut.graph.cells:
                if (c.row, c.col) == bcell:
                    c.cell_type = CellType.CORRIDOR
                    c.role = "corridor"
            er.passable = True
            er.barrier_type = None
            er.barrier_cell = None
            break
    return mut, png_path


# --- PNG rendering mutations ---


def mutate_paint_barrier_in_png(task: TaskSpec, png_path: Path) -> Tuple[TaskSpec, Path]:
    """PNG mutation 1: Paint a barrier block onto a passable shortest-path cell in PNG only."""
    mut_png = png_path.with_name(f"{png_path.stem}_mut_barrier.png")
    img = Image.open(png_path).convert("RGB")
    pal = PALETTES[task.render_meta.style]  # type: ignore[union-attr]

    # Pick a passable non-labeled cell (cell_b of a passable edge on shortest path)
    target_rc = None
    for er in task.graph.edges:
        if er.passable:
            target_rc = tuple(er.cells[1])
            break
    assert target_rc is not None
    pm = task.render_meta.grid_to_pixel[f"{target_rc[0]},{target_rc[1]}"]  # type: ignore[union-attr]
    x0, y0, x1, y1 = pm.bbox
    for x in range(x0 + 10, x1 - 10):
        for y in range(y0 + 10, y1 - 10):
            img.putpixel((x, y), pal["barrier"])
    img.save(mut_png)
    return task, mut_png


def mutate_delete_ramp_in_png(task: TaskSpec, png_path: Path) -> Tuple[TaskSpec, Path]:
    """PNG mutation 2: Overwrite a ramp icon with plain corridor pixels in PNG only."""
    mut_png = png_path.with_name(f"{png_path.stem}_mut_del_ramp.png")
    img = Image.open(png_path).convert("RGB")
    pal = PALETTES[task.render_meta.style]  # type: ignore[union-attr]

    ramp_rc = None
    for c in task.graph.cells:
        if c.cell_type == CellType.RAMP:
            ramp_rc = (c.row, c.col)
            break
    assert ramp_rc is not None, "Expected a RAMP cell in baseline task"
    pm = task.render_meta.grid_to_pixel[f"{ramp_rc[0]},{ramp_rc[1]}"]  # type: ignore[union-attr]
    x0, y0, x1, y1 = pm.bbox
    for x in range(x0 + 2, x1 - 2):
        for y in range(y0 + 2, y1 - 2):
            img.putpixel((x, y), pal["corridor"])
    img.save(mut_png)
    return task, mut_png


def mutate_duplicate_junction_label_in_png(
    task: TaskSpec, png_path: Path
) -> Tuple[TaskSpec, Path]:
    """PNG mutation 3: Copy J1 label pixels over J2's cell in PNG only."""
    mut_png = png_path.with_name(f"{png_path.stem}_mut_dup_label.png")
    img = Image.open(png_path).convert("RGB")
    rm = task.render_meta
    assert rm is not None

    j1_rc = tuple(task.graph.nodes["J1"])
    j2_rc = tuple(task.graph.nodes["J2"])
    b1 = rm.grid_to_pixel[f"{j1_rc[0]},{j1_rc[1]}"].bbox
    b2 = rm.grid_to_pixel[f"{j2_rc[0]},{j2_rc[1]}"].bbox
    crop1 = img.crop((b1[0] + 4, b1[1] + 4, b1[2] - 4, b1[3] - 4))
    img.paste(crop1, (b2[0] + 4, b2[1] + 4))
    img.save(mut_png)
    return task, mut_png


def mutate_shift_grid_alignment_in_png(
    task: TaskSpec, png_path: Path
) -> Tuple[TaskSpec, Path]:
    """PNG mutation 4: Shift the rendered PNG by (8, 6) pixels."""
    mut_png = png_path.with_name(f"{png_path.stem}_mut_shift.png")
    img = Image.open(png_path).convert("RGB")
    pal = PALETTES[task.render_meta.style]  # type: ignore[union-attr]
    shifted = Image.new("RGB", img.size, pal["canvas_bg"])
    shifted.paste(img, (8, 6))
    shifted.save(mut_png)
    return task, mut_png


MUTATIONS: List[Tuple[str, VariantType, Callable[[TaskSpec, Path], Tuple[TaskSpec, Path]]]] = [
    ("spec_corrupt_verdict", VariantType.BASELINE, mutate_corrupt_verdict),
    ("spec_swap_blocking_barriers", VariantType.NONE_REACHABLE, mutate_swap_blocking_barriers),
    ("spec_move_barrier_graph_only", VariantType.BASELINE, mutate_move_barrier_in_graph_only),
    ("png_paint_barrier_only", VariantType.BASELINE, mutate_paint_barrier_in_png),
    ("png_delete_ramp_icon_only", VariantType.BASELINE, mutate_delete_ramp_in_png),
    ("png_duplicate_junction_label", VariantType.BASELINE, mutate_duplicate_junction_label_in_png),
    ("png_shift_grid_alignment", VariantType.BASELINE, mutate_shift_grid_alignment_in_png),
]


def run_mutation_suite(tmp_path: Path, run_ocr: bool | None = None) -> List[Dict[str, object]]:
    """Execute all spec and PNG mutations and return structured results."""
    if run_ocr is None:
        run_ocr = _tesseract_available()
    tasks = _make_clean_suite(tmp_path, seed=77)
    results: List[Dict[str, object]] = []
    for name, var, mut_fn in MUTATIONS:
        task = tasks[var]
        png_path = Path(task.image_path)  # type: ignore[arg-type]
        mut_task, mut_png = mut_fn(task, png_path)
        caught = False
        reason = ""
        try:
            verify_task_from_pixels(mut_task, image_path=mut_png, run_ocr=run_ocr)
        except VerificationError as exc:
            caught = True
            reason = str(exc)
        results.append({"mutation": name, "variant": var.value, "caught": caught, "reason": reason})
    return results


def test_valid_tasks_have_zero_false_failures(tmp_path: Path) -> None:
    """Confirm valid suites pass both legibility gate and pixel verifier with zero false failures."""
    run_ocr = _tesseract_available()
    for seed_idx in range(3):
        _, tasks = generate_suite(seed=42, suite_index=seed_idx)
        for var, task in tasks.items():
            png_path = tmp_path / f"{task.task_id}.png"
            rt = render_task_png(task, png_path)
            ok, reasons, _ = check_task_legibility(rt, png_path)
            assert ok, f"Legibility failed for {rt.task_id}: {reasons}"
            res = verify_task_from_pixels(rt, png_path, run_ocr=run_ocr)
            assert res["cells_verified"] == 169


def test_mutation_catch_rate_is_100_percent(tmp_path: Path) -> None:
    """Assert 100% catch rate across all spec and PNG rendering mutations."""
    results = run_mutation_suite(tmp_path)
    print("\nMutation Test Summary:")
    print(f"{'Mutation':<34} {'Variant':<16} {'Caught':<8}")
    print("-" * 64)
    for r in results:
        print(f"{r['mutation']:<34} {r['variant']:<16} {str(r['caught']):<8}")
    uncaught = [r for r in results if not r["caught"]]
    assert not uncaught, f"Uncaught mutations: {uncaught}"
