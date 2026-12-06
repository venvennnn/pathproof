"""Static zero-CDN HTML diagnostic report generator with route overlays."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from src.schema import GradeResult, TaskSpec, VariantType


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
            draw.text((28, 59), f"Hallucinated IDs: {','.join(missing_ids)}", fill=(255, 255, 255, 255))

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    # Downscale slightly for compact fast HTML embedding while preserving crisp detail
    combined.thumbnail((420, 480), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    combined.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_html_report(
    output_dir: Path,
    max_suites_in_inspector: int = 4,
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

    # Pick primary model for suite inspector overlays
    primary_model = sorted(metrics_data.keys())[0] if metrics_data else None
    grade_lookup: Dict[str, GradeResult] = {}
    if primary_model and primary_model in grades_data:
        for gd in grades_data[primary_model]:
            gr = GradeResult.model_validate(gd)
            if gr.phrasing_id == "default" and gr.repeat_idx == 0:
                grade_lookup[gr.task_id] = gr

    # Group tasks by suite_id
    suites_map: Dict[str, Dict[VariantType, TaskSpec]] = {}
    for t in tasks:
        suites_map.setdefault(t.suite_id, {})[t.variant] = t

    # Build HTML fragments
    scorecard_rows = []
    for m_name, m in sorted(metrics_data.items()):
        grr = m.get("gauge_rr") or {}
        grr_txt = (
            f"{grr.get('within_prompt_consistency', 0.0)*100:.1f}% / "
            f"{grr.get('phrasing_invariance', 0.0)*100:.1f}%"
            if grr
            else "N/A"
        )
        scorecard_rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(m_name)}</strong></td>"
            f"<td>{m['total_tasks']} ({m['total_suites']} suites)</td>"
            f"<td>{m['raw_verdict_accuracy']*100:.1f}%</td>"
            f"<td>{m['strict_suite_pass_rate']*100:.1f}%</td>"
            f"<td>{m['counterfactual_flip_rate']*100:.1f}%</td>"
            f"<td>{m['style_invariance']*100:.1f}% / {m['rotation_invariance']*100:.1f}%</td>"
            f"<td>{m['false_reachability_rate']*100:.1f}%</td>"
            f"<td>{m['right_answer_wrong_route_rate']*100:.1f}%</td>"
            f"<td>{m['unparseable_rate']*100:.1f}%</td>"
            f"<td>{grr_txt}</td>"
            f"</tr>"
        )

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
    for suite_id in sorted(suites_map.keys())[:max_suites_in_inspector]:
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
                status_html = "<span class='badge warn'>RIGHT VERDICT / WRONG ROUTE</span>"
                pred_txt = f"{gr.predicted_verdict} | {' -> '.join(gr.predicted_route) or '[]'}"
            else:
                status_html = "<span class='badge fail'>FAIL</span>"
                pred_txt = f"{gr.predicted_verdict} | {' -> '.join(gr.predicted_route) or '[]'}"

            cols_html.append(
                f"<div class='variant-card'>"
                f"<div class='variant-title'>{var.value} {status_html}</div>"
                f"<img src='data:image/png;base64,{b64}' alt='{html.escape(t.task_id)}'/>"
                f"<div class='meta'><b>GT:</b> {html.escape(gt_v)} | <code>{html.escape(gt_r)}</code></div>"
                f"<div class='meta'><b>VLM:</b> <code>{html.escape(pred_txt)}</code></div>"
                f"</div>"
            )
        suite_cards_html.append(
            f"<div class='suite-box'>"
            f"<h3>Suite <code>{html.escape(suite_id)}</code> (Seed {next(iter(vmap.values())).seed})</h3>"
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
  .meta {{ font-size: 11px; margin-top: 5px; word-break: break-word; }}
  .legend-bar {{ display: flex; gap: 18px; font-size: 13px; margin-bottom: 14px; padding: 8px 12px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; }}
  .dot-green {{ display: inline-block; width: 12px; height: 12px; background: #16a34a; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  .dot-red {{ display: inline-block; width: 12px; height: 12px; background: #dc2626; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  @media (max-width: 1200px) {{ .variant-grid {{ grid-template-columns: repeat(2, 1fr); }} .two-col {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
  <h1>PathProof &mdash; Deterministic Spatial-Constraint Visual Benchmark Report</h1>
  <p class="subtitle">Zero-annotation clinic wheelchair routing benchmark &bull; Pixel-verified + OCR-checked &bull; 3-level anti-shortcut grading &bull; Offline reproducible</p>

  <h2>1. Model Diagnostic Scorecard &amp; Gauge R&amp;R</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th>Scope</th>
        <th>Raw Verdict Acc</th>
        <th>Strict Suite-Pass</th>
        <th>Counterfactual Flip</th>
        <th>Style / Rot Invariance</th>
        <th>False-Reachability</th>
        <th>Right-Ans Wrong-Route</th>
        <th>Unparseable</th>
        <th>Gauge R&amp;R (Within / Phrasing)</th>
      </tr>
    </thead>
    <tbody>
      {''.join(scorecard_rows) or '<tr><td colspan="10" class="muted">No evaluation results found.</td></tr>'}
    </tbody>
  </table>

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
      <h2>3. Automated Legibility Gate (Rejected: {rejection_data.get('total_rejected', 0)})</h2>
      <table>
        <thead><tr><th>Suite</th><th>Variant</th><th>Rejection Reasons</th></tr></thead>
        <tbody>{rej_rows}</tbody>
      </table>
    </div>
  </div>

  <h2>4. Suite Inspector (Showing {min(len(suites_map), max_suites_in_inspector)} of {len(suites_map)} Suites &mdash; Model: {html.escape(primary_model or 'N/A')})</h2>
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
