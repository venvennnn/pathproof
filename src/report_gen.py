"""Static zero-CDN HTML diagnostic report generator with route overlays."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from src.legibility_gate import check_task_legibility
from src.manifest import sha256_file, sha256_pixels, verify_determinism
from src.schema import GradeResult, Manifest, TaskSpec, VariantType


def _reproducibility_strip(output_dir: Path, tasks: List[TaskSpec]) -> str:
    manifest_path = output_dir / "manifest.json"
    seed = "Unavailable"
    tier_badge = ""
    suites = len({task.suite_id for task in tasks})
    ocr_status = determinism_status = pixel_status = "Unverified"
    if manifest_path.is_file():
        manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        seed = str(manifest.seed)
        if manifest.tier == "hard":
            tier_badge = "<span><b>Difficulty:</b> Hard (17 × 17)</span>"
        files_match, _ = verify_determinism(manifest_path, output_dir)
        pixels_match = files_match or verify_determinism(manifest_path, output_dir, compare_pixels=True)[0]
        digest = sha256_file(manifest_path)
        for check in ("pixel_ocr_check", "determinism_check"):
            path = output_dir / f"{check}.json"
            if not path.is_file():
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("manifest_sha256") != digest:
                continue
            if check == "pixel_ocr_check":
                count = len(tasks)
                if pixels_match and count and record.get("tasks_verified") == count:
                    ocr_status = f"100% Pass ({count}/{count})"
            else:
                count = len(manifest.files)
                if files_match and count and record.get("files_verified") == count:
                    determinism_status = f"Verified ({count}/{count} files)"
                png_count = sum(entry.pixel_sha256 is not None for entry in manifest.files)
                if pixels_match and png_count and record.get("pngs_verified") == png_count:
                    pixel_status = f"Verified ({png_count}/{png_count} PNGs)"
    return (
        f'<div class="repro-strip">{tier_badge}<span><b>Master Seed:</b> {seed}</span>'
        f'<span><b>Total Suites:</b> {suites}</span>'
        f'<span><b>Pixel + OCR Verification:</b> {ocr_status}</span>'
        f'<span><b>File SHA-256 Determinism:</b> {determinism_status}</span>'
        f'<span><b>Pixel SHA-256 Determinism:</b> {pixel_status}</span></div>'
    )


def _legibility_probe_rows(tasks: List[TaskSpec], output_dir: Path) -> str:
    """Run the production gate against two injected label-metadata defects."""
    task = next((task for task in tasks if task.render_meta and task.image_path
                 and len(task.render_meta.label_boxes) >= 2), None)
    if task is None or not check_task_legibility(task, output_dir / task.image_path)[0]:
        return ""
    first, second = list(task.render_meta.label_boxes)[:2]
    overlap = task.model_copy(deep=True)
    overlap.render_meta.label_boxes[second].bbox = overlap.render_meta.label_boxes[first].bbox
    contrast = task.model_copy(deep=True)
    label = contrast.render_meta.label_boxes[first]
    label.fg_rgb = label.bg_rgb

    rows = []
    for title, sample, prefix in (
        ("Overlapping label boxes", overlap, "label_overlap:"),
        ("Low label contrast (1:1)", contrast, "low_label_contrast:"),
    ):
        accepted, reasons, _ = check_task_legibility(sample, output_dir / task.image_path)
        signal = next((reason for reason in reasons if reason.startswith(prefix)), None)
        status = "Rejected" if not accepted and signal else "Check failed"
        rows.append(f"<tr><td>{title}</td><td>{status}</td><td><code>{html.escape(signal or '—')}</code></td></tr>")
    return "".join(rows)


def _node_pixel_center(task: TaskSpec, node_id: str) -> Optional[Tuple[int, int]]:
    if task.render_meta is None:
        return None
    rc = task.graph.nodes.get(node_id)
    if rc is None:
        return None
    pm = task.render_meta.grid_to_pixel.get(f"{rc[0]},{rc[1]}")
    return pm.center if pm is not None else None


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    fill: Tuple[int, int, int],
    width: int = 4,
    dash: int = 10,
    gap: int = 6,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dist = max(1.0, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        sx, sy = int(x1 + ux * pos), int(y1 + uy * pos)
        ex, ey = int(x1 + ux * end), int(y1 + uy * end)
        draw.line([(sx, sy), (ex, ey)], fill=fill, width=width)
        pos += dash + gap


def render_overlay_base64(
    task: TaskSpec,
    image_path: Path,
    grade: Optional[GradeResult] = None,
) -> str:
    """Overlay verified shortest route (green) and VLM predicted route (red) onto task PNG."""
    with Image.open(image_path) as im:
        base = im.convert("RGBA")

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # 1. Verified shortest path (green, slight -5px offset so red remains distinguishable)
    gt = task.ground_truth
    verdict = gt.reachable_verdict.value
    gt_route = gt.valid_shortest_paths.get(verdict, [])
    edge_cells: Dict[Tuple[str, str], List[Tuple[int, int]]] = {}
    for er in task.graph.edges:
        edge_cells[(er.u, er.v)] = [tuple(c) for c in er.cells]
        edge_cells[(er.v, er.u)] = [tuple(c) for c in reversed(er.cells)]

    if len(gt_route) >= 2 and task.render_meta is not None:
        pts: List[Tuple[int, int]] = []
        for idx, nid in enumerate(gt_route):
            c_pt = _node_pixel_center(task, nid)
            if c_pt is not None:
                pts.append((c_pt[0] - 5, c_pt[1] - 5))
            if idx + 1 < len(gt_route):
                inter = edge_cells.get((nid, gt_route[idx + 1]), [])
                for irc in inter:
                    pm = task.render_meta.grid_to_pixel.get(f"{irc[0]},{irc[1]}")
                    if pm is not None:
                        pts.append((pm.center[0] - 5, pm.center[1] - 5))
        if len(pts) >= 2:
            draw.line(pts, fill=(22, 163, 74, 225), width=6)
            for px, py in pts:
                draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(22, 163, 74, 240))

    # 2. VLM predicted route (red dashed, +5px offset)
    if grade is not None and grade.predicted_route:
        vlm_pts: List[Tuple[int, int]] = []
        missing_ids: List[str] = []
        for nid in grade.predicted_route:
            if nid in grade.route_extra_tokens:
                continue
            c_pt = _node_pixel_center(task, nid)
            if c_pt is not None:
                vlm_pts.append((c_pt[0] + 5, c_pt[1] + 5))
            else:
                missing_ids.append(nid)
        for p1, p2 in zip(vlm_pts[:-1], vlm_pts[1:]):
            _draw_dashed_line(draw, p1, p2, fill=(220, 38, 38, 235), width=5)
        for px, py in vlm_pts:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(220, 38, 38, 240))
        if missing_ids:
            draw.rectangle([20, 52, 340, 80], fill=(220, 38, 38, 230))
            draw.text((28, 59), f"Unknown IDs: {','.join(missing_ids)}", fill=(255, 255, 255, 255))

    # Keep the verified label pixels legible wherever route strokes cross a label.
    if task.render_meta is not None:
        for label in task.render_meta.label_boxes.values():
            overlay.paste((0, 0, 0, 0), label.bbox)
    combined = Image.alpha_composite(base, overlay).convert("RGB")
    combined.thumbnail((640, 720), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    combined.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


SCORECARD_RATES = (
    ("Verdict accuracy", "raw_verdict_accuracy"),
    ("Strict walk validity", "route_walk_strict_accuracy"),
    ("Lenient walk validity", "route_walk_lenient_accuracy"),
    ("Strict format + walk accuracy", "route_strict_accuracy"),
    ("Strict format + lenient walk accuracy", "route_lenient_accuracy"),
    ("Route format violation rate", "route_format_violation_rate"),
    ("Barrier type accuracy", "blocking_barrier_type_accuracy"),
    ("Full barrier accuracy", "blocking_barrier_accuracy"),
    ("Verdict flip rate", "verdict_flip_rate"),
    ("Verdict invariance under restyling", "verdict_style_invariance"),
    ("Verdict invariance under rotation", "verdict_rotation_invariance"),
    ("False reachability", "false_reachability_rate"),
    ("Unparseable", "unparseable_rate"),
    ("Correct verdict with invalid walk", "right_answer_wrong_route_rate"),
    ("Strict suite pass rate", "strict_suite_pass_rate"),
    ("Flip variant pass given baseline pass", "flip_variant_pass_given_baseline_pass"),
    ("Style variant pass given baseline pass", "style_variant_pass_given_baseline_pass"),
    ("Rotation variant pass given baseline pass", "rotation_variant_pass_given_baseline_pass"),
    ("Style and rotation variant pass given baseline pass", "style_rotation_variant_pass_given_baseline_pass"),
)


def _format_rate(rate: Dict[str, Any]) -> str:
    numerator, denominator = rate["numerator"], rate["denominator"]
    fraction = f"({numerator}/{denominator})"
    return f"{numerator / denominator:.1%} {fraction}" if denominator else f"Undefined {fraction}"


def _render_scorecard(metrics: Dict[str, Any]) -> str:
    if not metrics:
        return '<p class="muted">No evaluation results found.</p>'
    columns = "".join(
        f"<th>{html.escape(name)}{' (synthetic)' if name == 'demo_baseline' else ''}</th>"
        for name in metrics
    )
    rows = ["<tr><th>Scope</th>" + "".join(
        f"<td>{m['total_tasks']} tasks, {m['total_suites']} suites</td>" for m in metrics.values()
    ) + "</tr>"]
    for label, key in SCORECARD_RATES:
        cells = []
        for model in metrics.values():
            cell = _format_rate(model[key])
            if key == "blocking_barrier_accuracy":
                cell += f"<br>{model['barrier_location_missing_count']} tasks with missing location"
            cells.append(f"<td>{cell}</td>")
        rows.append(f"<tr><th>{label}</th>{''.join(cells)}</tr>")
    return f"<table><thead><tr><th>Metric</th>{columns}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _render_findings(metrics: Dict[str, Any]) -> str:
    if not metrics:
        return "<p>No real-model runs were available.</p>"
    findings = []
    if len(metrics) >= 2 and all(
        (m[key]["value"] or 0) >= 0.95
        for m in metrics.values() for key in ("raw_verdict_accuracy", "route_walk_strict_accuracy")
    ):
        findings.append("<p>The current difficulty tier is saturated for these models on verdict accuracy "
                        "and strict walk validity.</p>")
        sources = []
        if any(m["route_format_violation_rate"]["numerator"] for m in metrics.values()):
            sources.append("route format violations")
        if any(m["barrier_location_missing_count"] for m in metrics.values()):
            sources.append("incomplete barrier attribution")
        if sources:
            findings.append(f"<p>Remaining strict-score failures include {' and '.join(sources)}.</p>")
    findings.append("<ul>")
    for name, model in metrics.items():
        full = model["blocking_barrier_accuracy"]
        other = full["denominator"] - full["numerator"] - model["barrier_location_missing_count"]
        findings.append(
            f"<li><strong>{html.escape(name)}</strong> scored "
            f"{_format_rate(model['raw_verdict_accuracy'])} on verdicts and "
            f"{_format_rate(model['route_walk_strict_accuracy'])} on strict walks. "
            f"Route format violations were {_format_rate(model['route_format_violation_rate'])}. "
            f"Barrier locations were missing on {model['barrier_location_missing_count']} tasks "
            f"with a correct barrier type, with {other} other full-attribution misses.</li>"
        )
    findings.append("</ul>")
    return "".join(findings)


def _render_serpentine(tracing_dir: Path | None) -> str:
    if tracing_dir is None or not (tracing_dir / "tasks.json").is_file():
        return ""
    tasks = {
        task["id"]: task
        for task in json.loads((tracing_dir / "tasks.json").read_text(encoding="utf-8"))
        if task["mechanic"] == "serpentine"
    }
    if not tasks:
        return ""
    keys = ("verdict_correct", "checkpoint_correct", "strict_pass")
    rows = []
    for path in sorted((tracing_dir / "results").glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        grades = [g for g in result["grades"] if g["mechanic"] == "serpentine"]
        metrics = result["metrics"].get("serpentine", {})
        if (
            len(grades) != len(tasks)
            or {g["id"] for g in grades} != tasks.keys()
            or metrics.get("tasks") != len(tasks)
        ):
            continue
        cells = "".join(
            f"<td>{metrics[key]}/{len(tasks)} ({metrics[key] / len(tasks):.1%})</td>"
            for key in keys
        )
        rows.append(f"<tr><th scope='row'>{html.escape(result['model'])}</th>{cells}</tr>")
    if not rows:
        return '<h2 id="serpentine">Serpentine tracing</h2><p>No complete scores for this task set.</p>'

    example = tasks.get("serpentine_00")
    figure = ""
    if example:
        image_path = tracing_dir / example["image"]
        if sha256_pixels(image_path) != example["pixel_sha256"]:
            raise ValueError("The serpentine report example differs from the verified image")
        image = base64.b64encode(image_path.read_bytes()).decode("ascii")
        dots = html.escape(" → ".join(example["expected_checkpoints"]))
        exit_name = html.escape(example["expected_exit"])
        figure = (
            f"<figure class='serpentine-example'><img src='data:image/png;base64,{image}' "
            "alt='serpentine_00, unlabeled corridors with checkpoint dots'/>"
            f"<figcaption><code>serpentine_00</code> &middot; Verified exit <b>{exit_name}</b> "
            f"&middot; Checkpoints <b>{dots}</b></figcaption></figure>"
        )
    return (
        '<h2 id="serpentine">Serpentine tracing</h2>'
        f"<p>{len(tasks)} maps with 12 hairpins and no intermediate route labels. A strict pass requires "
        "the correct exit and exact checkpoint order in the requested format.</p>"
        "<table><thead><tr><th>Model</th><th>Correct exit</th><th>Exact checkpoint order</th>"
        f"<th>Strict passes</th></tr></thead><tbody>{''.join(rows)}</tbody></table>{figure}"
    )


def _render_additional_benchmarks(tracing_dir: Path | None) -> str:
    """Summarize bundled companion results using each benchmark's own scoring."""
    if tracing_dir is None:
        return ""
    root = tracing_dir.parent
    sections = []
    hard_metrics = root / "output-hard" / "metrics.json"
    if hard_metrics.is_file():
        models = json.loads(hard_metrics.read_text(encoding="utf-8")).get("models", {})
        sections.append(
            '<h2 id="hard">Hard tier</h2>'
            '<p>17 × 17 maps with decoy corridors and longer routes. The scoring rules match Standard.</p>'
            + _render_scorecard(models)
        )

    families = (
        ("output-challenges", "constraint-challenges", "Constraint challenges", (
            ("floors", "Split floors"), ("clearance", "Numeric clearance"), ("reception", "Reception check-in"),
        )),
        ("output-advanced", "advanced-challenges", "Advanced challenges", (
            ("temporal", "Three-frame schedules"), ("weighted", "Weighted shortest path"),
            ("overpass", "Non-connecting overpass"), ("kiosk", "Kiosk notice override"),
        )),
        (tracing_dir.name, "wayfinding", "Colored wayfinding", (("wayfinding", "Colored line tracing"),)),
    )
    for directory, anchor, title, mechanics in families:
        dataset = root / directory
        task_path = dataset / "tasks.json"
        if not task_path.is_file():
            continue
        tasks = json.loads(task_path.read_text(encoding="utf-8"))
        expected = {kind: {t["id"] for t in tasks if t["mechanic"] == kind} for kind, _ in mechanics}
        rows = []
        for path in sorted((dataset / "results").glob("*.json")):
            result = json.loads(path.read_text(encoding="utf-8"))
            for kind, label in mechanics:
                grades = [g for g in result["grades"] if g["mechanic"] == kind]
                metrics = result["metrics"].get(kind, {})
                n = len(expected[kind])
                if not n or len(grades) != n or {g["id"] for g in grades} != expected[kind] or metrics.get("tasks") != n:
                    continue
                keys = ("verdict_correct", "walk_valid", "strict_pass")
                cells = "".join(f"<td>{metrics[key]}/{n}</td>" for key in keys)
                if kind == "wayfinding":
                    cells += "".join(
                        f"<td>{metrics[key]}/{metrics['line_count']}</td>"
                        for key in ("line_exits_correct", "line_barriers_correct")
                    )
                rows.append(f"<tr><th scope='row'>{label}</th><td>{html.escape(result['model'])}</td>{cells}</tr>")
        if not rows:
            continue
        labels = (
            ("Maps with all destinations correct", "Maps with all barrier states correct", "Strict passes",
             "Individual line destinations", "Individual line barrier states")
            if anchor == "wayfinding" else ("Correct verdicts", "Valid routes", "Strict passes")
        )
        headers = "".join(f"<th>{label}</th>" for label in labels)
        sections.append(
            f'<h2 id="{anchor}">{title}</h2>'
            f"<table><thead><tr><th>Mechanic</th><th>Model</th>{headers}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
    if not sections:
        return ""
    return (
        '<h2 id="benchmark-coverage">Companion benchmark scorecards</h2>'
        '<p>Each dataset is reported with its own denominator. Challenge strict passes require the correct '
        'verdict, a valid route (optimal for weighted tasks), and compliant response format. '
        'These challenge scores do not include Standard’s barrier-attribution requirement.</p>'
        + "".join(sections)
    )


def generate_html_report(
    output_dir: Path,
    max_suites_in_inspector: int = 4,
    tracing_dir: Path | None = None,
) -> Path:
    """Build static minimalist HTML report at output/report.html with zero CDN dependencies."""
    metrics_data: Dict[str, Any] = {}
    metrics_file = output_dir / "metrics.json"
    if metrics_file.exists():
        metrics_data = json.loads(metrics_file.read_text(encoding="utf-8")).get("models", {})

    grades_data: Dict[str, List[Dict[str, Any]]] = {}
    grades_file = output_dir / "grades.json"
    if grades_file.exists():
        grades_data = json.loads(grades_file.read_text(encoding="utf-8"))

    rejection_data: Dict[str, Any] = {"total_rejected": 0, "rejections": []}
    rej_file = output_dir / "rejection_log.json"
    if rej_file.exists():
        rejection_data = json.loads(rej_file.read_text(encoding="utf-8"))

    mutation_data: List[Dict[str, Any]] = []
    mut_file = output_dir / "mutation_summary.json"
    if mut_file.exists():
        mutation_data = json.loads(mut_file.read_text(encoding="utf-8")).get("mutations", [])

    tasks_dir = output_dir / "tasks"
    tasks: List[TaskSpec] = [
        TaskSpec.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(tasks_dir.glob("*.json"))
    ]
    reproducibility_strip = _reproducibility_strip(output_dir, tasks)
    probe_rows = _legibility_probe_rows(tasks, output_dir)

    # Pick primary model for suite inspector overlays
    primary_model = sorted(metrics_data.keys())[0] if metrics_data else None
    grades_by_model = {
        model: {
            grade.task_id: grade
            for row in rows
            if (grade := GradeResult.model_validate(row)).phrasing_id == "default"
            and grade.repeat_idx == 0
        }
        for model, rows in grades_data.items()
    }

    # Group tasks by suite_id
    suites_map: Dict[str, Dict[VariantType, TaskSpec]] = {}
    for t in tasks:
        suites_map.setdefault(t.suite_id, {})[t.variant] = t

    # Build HTML fragments
    real_metrics = {name: m for name, m in sorted(metrics_data.items()) if name != "demo_baseline"}
    scorecard = _render_scorecard(dict(sorted(metrics_data.items())))
    findings = _render_findings(real_metrics)
    gauge_items = [
        f"<li>{html.escape(name)}: within-prompt {_format_rate(gauge['within_prompt_consistency'])}, "
        f"phrasing {_format_rate(gauge['phrasing_invariance'])}, route {_format_rate(gauge['route_consistency'])}</li>"
        for name, model in real_metrics.items() if (gauge := model.get("gauge_rr"))
    ]
    gauge_text = f"<ul>{''.join(gauge_items)}</ul>" if gauge_items else "<p>Not run on real models.</p>"

    mutation_rows = []
    for mr in mutation_data:
        badge = '<span class="badge pass">CAUGHT</span>' if mr.get("caught") else '<span class="badge fail">MISSED</span>'
        mutation_rows.append(
            f"<tr><td><code>{html.escape(str(mr.get('mutation')))}</code></td>"
            f"<td>{html.escape(str(mr.get('variant')))}</td>"
            f"<td>{badge}</td>"
            f"<td class='muted'>{html.escape(str(mr.get('reason', ''))[:110])}</td></tr>"
        )
    caught_count = sum(1 for mr in mutation_data if mr.get("caught"))
    mut_rate = (caught_count / len(mutation_data) * 100.0) if mutation_data else 0.0

    rej_items = rejection_data.get("rejections", [])
    rej_rows = "".join(
        f"<tr><td>{html.escape(str(r.get('suite_id')))}</td>"
        f"<td>{html.escape(str(r.get('variant')))}</td>"
        f"<td><code>{html.escape(', '.join(r.get('reasons', [])))}</code></td></tr>"
        for r in rej_items[:20]
    ) or "<tr><td colspan='3' class='muted'>0 candidates rejected (all passed IoU=0, contrast &ge; 4.5, corridor &ge; 48px).</td></tr>"

    suite_cards_html: List[str] = []
    variant_order = [
        VariantType.BASELINE,
        VariantType.FLIP,
        VariantType.NONE_REACHABLE,
        VariantType.RESTYLE,
        VariantType.ROTATION,
    ]
    inspector_entries = [
        (suite_id, primary_model, None)
        for suite_id in sorted(suites_map)[:max_suites_in_inspector]
    ]
    real_grades = [
        grade for model in sorted(real_metrics) for grade in grades_by_model.get(model, {}).values()
        if not grade.unparseable and grade.suite_id in suites_map
    ]
    featured_grade = next((grade for grade in real_grades if not grade.route_walk_valid_strict), None)
    feature_note = ""
    if real_grades and featured_grade is None:
        feature_note = "<p>No invalid walks were found among parsed real-model responses.</p>"
        featured_grade = next((grade for grade in real_grades if not grade.route_format_compliant), None)
    if featured_grade:
        inspector_entries.insert(0, (featured_grade.suite_id, featured_grade.model_name, featured_grade.task_id))

    for suite_id, model, featured in inspector_entries:
        grade_lookup = grades_by_model.get(model, {})
        vmap = suites_map[suite_id]
        cols_html: List[str] = []
        for var in variant_order:
            t = vmap.get(var)
            if t is None or t.image_path is None:
                continue
            img_p = Path(t.image_path)
            if not img_p.exists():
                img_p = output_dir / t.image_path
            gr = grade_lookup.get(t.task_id)
            b64 = render_overlay_base64(t, img_p, gr)
            gt_v = t.ground_truth.reachable_verdict.value
            gt_r = " -> ".join(t.ground_truth.valid_shortest_paths.get(gt_v, [])) or "[]"
            if gr is None:
                status_html = "<span class='badge muted'>No eval</span>"
                pred_txt = "-"
            elif gr.unparseable:
                status_html = "<span class='badge fail'>UNPARSEABLE</span>"
                pred_txt = "Unparseable"
            elif gr.verdict_correct and gr.route_strict_valid and gr.blocking_barrier_correct:
                status_html = "<span class='badge pass'>STRICT PASS</span>"
                pred_txt = f"{gr.predicted_verdict} | {' -> '.join(gr.predicted_route) or '[]'}"
            elif gr.right_answer_wrong_route:
                status_html = "<span class='badge warn'>RIGHT ANSWER / WRONG ROUTE</span>"
                pred_txt = f"{gr.predicted_verdict} | {' -> '.join(gr.predicted_route) or '[]'}"
            elif gr.route_walk_valid_strict and not gr.route_format_compliant:
                status_html = "<span class='badge warn'>FORMAT VIOLATION (walk valid)</span>"
                pred_txt = f"{gr.predicted_verdict} | {' -> '.join(gr.predicted_route) or '[]'}"
            else:
                status_html = "<span class='badge fail'>FAIL</span>"
                pred_txt = f"{gr.predicted_verdict} | {' -> '.join(gr.predicted_route) or '[]'}"

            anchor = " id='featured-route-example'" if t.task_id == featured else ""
            cols_html.append(
                f"<div class='variant-card'{anchor}>"
                f"<div class='variant-title'>{var.value} {status_html}</div>"
                f"<img src='data:image/png;base64,{b64}' alt='{html.escape(t.task_id)}'/>"
                f"<div class='meta'><b>GT:</b> {html.escape(gt_v)} | <code>{html.escape(gt_r)}</code></div>"
                f"<div class='meta'><b>VLM:</b> <code>{html.escape(pred_txt)}</code></div>"
                f"</div>"
            )
        model_label = f" &mdash; {html.escape(model)}" if model else ""
        highlight = "Featured example &middot; " if featured else ""
        suite_cards_html.append(
            f"<div class='suite-box'>"
            f"<h3>{highlight}Suite <code>{html.escape(suite_id)}</code>{model_label}</h3>"
            f"<div class='variant-grid'>{''.join(cols_html)}</div>"
            f"</div>"
        )

    report_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>PathProof Diagnostic Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #ffffff; color: #0f172a; margin: 0; padding: 32px 40px; line-height: 1.5; }}
  h1, h2, h3 {{ margin-top: 0; color: #0f172a; }}
  h1 {{ font-size: 26px; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px; margin-bottom: 20px; }}
  h2 {{ font-size: 19px; margin-top: 32px; margin-bottom: 12px; border-left: 4px solid #0f172a; padding-left: 10px; }}
  .subtitle {{ color: #475569; margin-top: -12px; margin-bottom: 24px; font-size: 14px; }}
  .repro-strip {{ display: flex; flex-wrap: wrap; gap: 8px 20px; padding: 10px 14px; border: 1px solid #cbd5e1; border-radius: 8px; background: #f8fafc; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f8fafc; font-weight: 600; color: #334155; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
  .muted {{ color: #64748b; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .pass {{ background: #dcfce7; color: #166534; }}
  .fail {{ background: #fee2e2; color: #991b1b; }}
  .warn {{ background: #fef3c7; color: #92400e; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
  .suite-box {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px; margin-bottom: 24px; background: #fcfcfd; }}
  .variant-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; }}
  .variant-card {{ border: 1px solid #e2e8f0; border-radius: 6px; padding: 8px; background: #ffffff; }}
  .variant-title {{ font-size: 12px; font-weight: 700; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 4px; }}
  .variant-card img {{ width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 4px; }}
  .serpentine-example {{ margin: 0; }}
  .serpentine-example img {{ display: block; max-width: 100%; height: auto; }}
  .serpentine-example figcaption {{ margin-top: 6px; }}
  .meta {{ font-size: 11px; margin-top: 5px; word-break: break-word; }}
  .legend-bar {{ display: flex; gap: 18px; font-size: 13px; margin-bottom: 14px; padding: 8px 12px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; }}
  .dot-green {{ display: inline-block; width: 12px; height: 12px; background: #16a34a; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  .dot-red {{ display: inline-block; width: 12px; height: 12px; background: #dc2626; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  @media (max-width: 1200px) {{ .variant-grid {{ grid-template-columns: repeat(2, 1fr); }} .two-col {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
  <h1>PathProof &mdash; Deterministic Spatial-Constraint Visual Benchmark Report</h1>
  <p class="subtitle">Zero-annotation clinic wheelchair routing benchmark &bull; 3-level anti-shortcut grading &bull; Offline reproducible</p>
  {reproducibility_strip}

  <h2>1. Model Diagnostic Scorecard — Standard</h2>
  {scorecard}
  <h3>Gauge R&amp;R</h3>
  {gauge_text}
  <h3>Findings</h3>
  {findings}
  {_render_serpentine(tracing_dir)}
  {_render_additional_benchmarks(tracing_dir)}

  <div class="two-col">
    <div>
      <h2>2. Verifier Soundness: Mutation Tests ({caught_count}/{len(mutation_data)} = {mut_rate:.0f}% Catch Rate)</h2>
      <table>
        <thead><tr><th>Mutation</th><th>Target Variant</th><th>Status</th><th>Verifier Signal</th></tr></thead>
        <tbody>
          {''.join(mutation_rows) or '<tr><td colspan="4" class="muted">Run mutate-test to populate mutation table.</td></tr>'}
        </tbody>
      </table>
    </div>
    <div>
      <h2>3. Automated Legibility Gate ({rejection_data.get('total_rejected', 0)} real candidate variants rejected)</h2>
      <table>
        <thead><tr><th>Suite</th><th>Variant</th><th>Rejection Reasons</th></tr></thead>
        <tbody>{rej_rows}</tbody>
      </table>
      <p class="muted">Synthetic label-metadata checks on a passing task</p>
      <table>
        <thead><tr><th>Injected defect</th><th>Gate result</th><th>Gate signal</th></tr></thead>
        <tbody>{probe_rows or '<tr><td colspan="3">No passing task available for the checks.</td></tr>'}</tbody>
      </table>
    </div>
  </div>

  <h2>4. Suite Inspector</h2>
  {feature_note}
  <div class="legend-bar">
    <span><span class="dot-green"></span><strong>Verified Ground-Truth Route (Green)</strong></span>
    <span><span class="dot-red"></span><strong>VLM Traced Route (Red Dashed)</strong></span>
  </div>
  {''.join(suite_cards_html)}
</body>
</html>
"""
    out_path = output_dir / "report.html"
    out_path.write_text(report_html, encoding="utf-8")
    return out_path
