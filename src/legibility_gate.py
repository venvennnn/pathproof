"""Automated legibility gate for rendered floorplan candidates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from src.renderer import PALETTES, relative_luminance_255, wcag_contrast_ratio
from src.schema import CellType, RejectionRecord, TaskSpec

MIN_CORRIDOR_WIDTH_PX = 48
MIN_LABEL_CONTRAST = 4.5
MIN_ICON_CONTRAST = 2.0
MIN_LUMINANCE_SEPARATION = 15.0


def bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union of two (x0, y0, x1, y1) bounding boxes."""
    ix0 = max(b1[0], b2[0])
    iy0 = max(b1[1], b2[1])
    ix1 = min(b1[2], b2[2])
    iy1 = min(b1[3], b2[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    area1 = float(max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1]))
    area2 = float(max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1]))
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def bbox_contained(inner: Tuple[int, int, int, int], outer: Tuple[int, int, int, int]) -> bool:
    """Return True if inner box lies strictly within outer box."""
    return (
        inner[0] >= outer[0]
        and inner[1] >= outer[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
    )


def _measure_corridor_span_px(
    img: Image.Image, task: TaskSpec, target_rgb: Tuple[int, int, int]
) -> int:
    """Measure contiguous corridor pixel width across a sample plain corridor cell."""
    assert task.render_meta is not None
    for pm in task.render_meta.grid_to_pixel.values():
        if pm.cell_type == CellType.CORRIDOR and pm.node_id is None:
            x0, y0, x1, y1 = pm.bbox
            cy = pm.center[1]
            span = 0
            for x in range(x0 + 1, x1 - 1):
                px = img.getpixel((x, cy))
                if all(abs(px[i] - target_rgb[i]) <= 6 for i in range(3)):
                    span += 1
            return span
    # Fallback to labeled corridor cell outer row (top padding inside cell)
    for pm in task.render_meta.grid_to_pixel.values():
        if pm.cell_type == CellType.CORRIDOR:
            x0, y0, x1, y1 = pm.bbox
            probe_y = y0 + 5
            span = 0
            for x in range(x0 + 1, x1 - 1):
                px = img.getpixel((x, probe_y))
                if all(abs(px[i] - target_rgb[i]) <= 6 for i in range(3)):
                    span += 1
            return span
    return task.render_meta.corridor_width_px


def check_task_legibility(
    task: TaskSpec, image_path: Optional[Path] = None
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Run automated legibility checks on a rendered TaskSpec.

    Checks:
      1. Zero bounding-box overlap (IoU == 0) across all visible IDs and icons.
      2. Each label fits inside its parent grid cell without clipping.
      3. Corridor pixel width >= MIN_CORRIDOR_WIDTH_PX.
      4. WCAG contrast ratio for labels (>= 4.5) and icons (>= 2.0), plus
         lightness separation across cell types in the active palette.
    """
    reasons: List[str] = []
    details: Dict[str, Any] = {}

    if task.render_meta is None:
        return False, ["missing_render_meta"], details

    rm = task.render_meta
    labels = list(rm.label_boxes.values())
    icons = list(rm.icon_boxes)

    # 1. Label-label IoU == 0
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            iou = bbox_iou(labels[i].bbox, labels[j].bbox)
            if iou > 0.0:
                reasons.append(f"label_overlap:{labels[i].node_id}:{labels[j].node_id}")
                details["label_overlap_iou"] = iou

    # 2. Label-icon IoU == 0
    for lb in labels:
        for ib in icons:
            iou = bbox_iou(lb.bbox, ib.bbox)
            if iou > 0.0:
                reasons.append(f"label_icon_overlap:{lb.node_id}:{ib.kind}")
                details["label_icon_overlap_iou"] = iou

    # 3. Icon-icon IoU == 0
    for i in range(len(icons)):
        for j in range(i + 1, len(icons)):
            iou = bbox_iou(icons[i].bbox, icons[j].bbox)
            if iou > 0.0:
                reasons.append(f"icon_overlap:{icons[i].cell}:{icons[j].cell}")

    # 4. Label containment inside its grid cell
    node_to_cell = {
        pm.node_id: pm for pm in rm.grid_to_pixel.values() if pm.node_id is not None
    }
    for lb in labels:
        pm = node_to_cell.get(lb.node_id)
        if pm is None or not bbox_contained(lb.bbox, pm.bbox):
            reasons.append(f"label_out_of_cell:{lb.node_id}")

    # 5. Corridor pixel width check
    if rm.corridor_width_px < MIN_CORRIDOR_WIDTH_PX:
        reasons.append(f"corridor_too_narrow_meta:{rm.corridor_width_px}")

    pal = PALETTES[rm.style]
    resolved_img = image_path or (Path(task.image_path) if task.image_path else None)
    if resolved_img is not None and resolved_img.exists():
        with Image.open(resolved_img) as im:
            rgb_im = im.convert("RGB")
            measured_w = _measure_corridor_span_px(rgb_im, task, pal["corridor"])
            details["measured_corridor_width_px"] = measured_w
            if measured_w < MIN_CORRIDOR_WIDTH_PX - 4:
                reasons.append(f"corridor_too_narrow_pixels:{measured_w}")

    # 6. Contrast ratio checks
    min_lbl_cr = 999.0
    for lb in labels:
        cr = wcag_contrast_ratio(lb.fg_rgb, lb.bg_rgb)
        min_lbl_cr = min(min_lbl_cr, cr)
        if cr < MIN_LABEL_CONTRAST:
            reasons.append(f"low_label_contrast:{lb.node_id}:{cr:.2f}")
    details["min_label_contrast"] = round(min_lbl_cr, 3)

    min_icon_cr = 999.0
    for ib in icons:
        cr = wcag_contrast_ratio(ib.fg_rgb, ib.bg_rgb)
        min_icon_cr = min(min_icon_cr, cr)
        if cr < MIN_ICON_CONTRAST:
            reasons.append(f"low_icon_contrast:{ib.kind}:{cr:.2f}")
    if icons:
        details["min_icon_contrast"] = round(min_icon_cr, 3)

    # 7. Lightness separation across distinct cell/icon types
    key_classes = ("wall", "corridor", "ramp", "elevator_working", "narrow_door", "barrier", "stairs")
    lums = sorted((relative_luminance_255(pal[k]), k) for k in key_classes)
    min_lum_gap = min(lums[i + 1][0] - lums[i][0] for i in range(len(lums) - 1))
    details["min_luminance_gap"] = round(min_lum_gap, 2)
    if min_lum_gap < MIN_LUMINANCE_SEPARATION:
        reasons.append(f"low_luminance_separation:{min_lum_gap:.2f}")

    return len(reasons) == 0, reasons, details


def save_rejection_log(records: List[RejectionRecord], output_path: Path) -> None:
    """Persist rejection log JSON with deterministic sorted keys."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_rejected": len(records),
        "rejections": [r.model_dump(mode="json") for r in records],
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
