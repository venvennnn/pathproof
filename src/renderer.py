"""Deterministic PNG renderer for PathProof floorplan tasks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from src.schema import (
    CellRecord,
    CellType,
    IconBox,
    LabelBox,
    PixelCellMapping,
    RenderMetadata,
    TaskSpec,
    VariantType,
    VisualStyle,
)

CELL_SIZE = 64
MARGIN = 24
HEADER_HEIGHT = 48
LEGEND_HEIGHT = 116


# Lightness-separated palettes (Y = 0.299R + 0.587G + 0.114B).
# Every cell class in a style is separated by >= 21 luminance units.
PALETTES: Dict[VisualStyle, Dict[str, Tuple[int, int, int]]] = {
    VisualStyle.WAYFINDING: {
        "canvas_bg": (248, 250, 252),
        "header_text": (15, 23, 42),
        "sub_text": (71, 85, 105),
        "grid_line": (148, 163, 184),
        "wall": (184, 194, 206),        # Y ~ 192
        "wall_accent": (164, 175, 190),
        "corridor": (255, 255, 255),    # Y = 255
        "start": (224, 242, 254),       # Y ~ 238
        "start_border": (2, 132, 199),
        "entrance": (187, 247, 208),    # Y ~ 225
        "entrance_border": (21, 128, 61),
        "ramp": (34, 197, 94),          # Y ~ 137
        "elevator_working": (37, 99, 235),  # Y ~ 96
        "narrow_door": (245, 158, 11),  # Y ~ 167
        "barrier": (185, 28, 28),       # Y ~ 75
        "stairs": (30, 41, 59),         # Y ~ 40
        "label_fg": (15, 23, 42),
        "icon_detail": (255, 255, 255),
        "legend_bg": (241, 245, 249),
        "legend_border": (203, 213, 225),
    },
    VisualStyle.CAD: {
        "canvas_bg": (15, 23, 42),
        "header_text": (248, 250, 252),
        "sub_text": (148, 163, 184),
        "grid_line": (96, 165, 250),
        "wall": (14, 22, 40),           # Y ~ 22
        "wall_accent": (28, 44, 78),
        "corridor": (38, 64, 106),      # Y ~ 61
        "start": (30, 82, 148),         # Y ~ 74
        "start_border": (56, 189, 248),
        "entrance": (20, 96, 118),      # Y ~ 76
        "entrance_border": (74, 222, 128),
        "ramp": (16, 185, 129),         # Y ~ 128
        "elevator_working": (224, 242, 254),  # Y ~ 238
        "narrow_door": (250, 204, 21),  # Y ~ 197
        "barrier": (220, 38, 38),       # Y ~ 92
        "stairs": (244, 114, 182),      # Y ~ 161
        "label_fg": (255, 255, 255),
        "icon_detail": (15, 23, 42),
        "legend_bg": (20, 32, 58),
        "legend_border": (59, 130, 246),
    },
}


def relative_luminance_255(rgb: Tuple[int, int, int]) -> float:
    """Compute perceived luminance Y in [0, 255]."""
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def wcag_contrast_ratio(rgb1: Tuple[int, int, int], rgb2: Tuple[int, int, int]) -> float:
    """Compute WCAG 2.1 contrast ratio between two sRGB colors."""

    def _lin(c: int) -> float:
        v = c / 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    def _lum(rgb: Tuple[int, int, int]) -> float:
        return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])

    l1 = _lum(rgb1)
    l2 = _lum(rgb2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _load_font(size: int, *, monospace: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp deterministic bold sans-serif font."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
    ]
    if monospace:
        candidates[:0] = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            "C:/Windows/Fonts/consolab.ttf",
        ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def rotate_grid_coord(
    row: int, col: int, grid_rows: int, grid_cols: int, rotation_deg: int
) -> Tuple[int, int]:
    """Map logical (row, col) to display (row, col) under clockwise rotation."""
    if rotation_deg == 0:
        return (row, col)
    if rotation_deg == 90:
        return (col, grid_rows - 1 - row)
    if rotation_deg == 180:
        return (grid_rows - 1 - row, grid_cols - 1 - col)
    if rotation_deg == 270:
        return (grid_cols - 1 - col, row)
    raise ValueError(f"Unsupported rotation_deg: {rotation_deg}")


def _draw_filled_icon(
    draw: ImageDraw.ImageDraw,
    cell_type: CellType,
    bbox: Tuple[int, int, int, int],
    center: Tuple[int, int],
    pal: Dict[str, Tuple[int, int, int]],
) -> IconBox:
    """Draw a filled, high-contrast, pixel-verifiable symbol inside the cell."""
    x0, y0, x1, y1 = bbox
    cx, cy = center
    pad = 10
    ix0, iy0, ix1, iy1 = x0 + pad, y0 + pad, x1 - pad, y1 - pad
    fg = pal[cell_type.value]
    bg = pal["corridor"]
    detail = pal["icon_detail"]

    # Solid outer symbol body (guarantees filled symbol even in CAD mode)
    draw.rectangle([ix0, iy0, ix1, iy1], fill=fg, outline=pal["grid_line"], width=2)

    # Distinct architectural details in the outer border ring while leaving
    # the central 14x14 px core (cx-7..cx+7, cy-7..cy+7) pure fg color for pixel read-back.
    if cell_type == CellType.RAMP:
        # Ramp diagonal slope bars in top-left & bottom-right corners
        draw.polygon([(ix0 + 3, iy1 - 3), (ix1 - 3, iy0 + 3), (ix1 - 3, iy0 + 9), (ix0 + 9, iy1 - 3)], fill=detail)
        draw.line([(ix0 + 4, iy0 + 4), (ix0 + 13, iy0 + 4)], fill=detail, width=2)
        draw.line([(ix1 - 13, iy1 - 4), (ix1 - 4, iy1 - 4)], fill=detail, width=2)
        # Re-seal center 14x14 patch in exact fg color
        draw.rectangle([cx - 7, cy - 7, cx + 7, cy + 7], fill=fg)
    elif cell_type == CellType.ELEVATOR_WORKING:
        # Elevator up/down chevrons along top/bottom rim + inner frame
        draw.rectangle([ix0 + 3, iy0 + 3, ix1 - 3, iy1 - 3], outline=detail, width=2)
        draw.polygon([(cx, iy0 + 5), (cx - 6, iy0 + 11), (cx + 6, iy0 + 11)], fill=detail)
        draw.polygon([(cx, iy1 - 5), (cx - 6, iy1 - 11), (cx + 6, iy1 - 11)], fill=detail)
        draw.rectangle([cx - 7, cy - 7, cx + 7, cy + 7], fill=fg)
    elif cell_type == CellType.STAIRS:
        # Stepped stair risers along top-left and bottom-right
        for step in range(4):
            sx = ix0 + 3 + step * 5
            sy = iy1 - 3 - step * 5
            draw.rectangle([sx, sy - 4, sx + 5, sy], fill=detail)
        draw.rectangle([cx - 7, cy - 7, cx + 7, cy + 7], fill=fg)
    elif cell_type == CellType.BARRIER:
        # Red/white barricade frame with corner X notches (center core stays pure fg)
        draw.rectangle([ix0 + 3, iy0 + 3, ix1 - 3, iy1 - 3], outline=detail, width=2)
        draw.line([(ix0 + 3, iy0 + 3), (cx - 8, cy - 8)], fill=detail, width=3)
        draw.line([(ix1 - 3, iy0 + 3), (cx + 8, cy - 8)], fill=detail, width=3)
        draw.line([(ix0 + 3, iy1 - 3), (cx - 8, cy + 8)], fill=detail, width=3)
        draw.line([(ix1 - 3, iy1 - 3), (cx + 8, cy + 8)], fill=detail, width=3)
        draw.rectangle([cx - 7, cy - 7, cx + 7, cy + 7], fill=fg)
    elif cell_type == CellType.NARROW_DOOR:
        # Door jamb pinch blocks on left & right walls
        draw.rectangle([ix0 + 2, iy0 + 3, ix0 + 9, iy1 - 3], fill=detail)
        draw.rectangle([ix1 - 9, iy0 + 3, ix1 - 2, iy1 - 3], fill=detail)
        draw.rectangle([cx - 7, cy - 7, cx + 7, cy + 7], fill=fg)

    return IconBox(
        kind=cell_type.value,
        cell=(0, 0),  # caller fills grid (r, c)
        bbox=(ix0, iy0, ix1, iy1),
        fg_rgb=fg,
        bg_rgb=bg,
    )


def _draw_legend(
    draw: ImageDraw.ImageDraw,
    width: int,
    legend_y0: int,
    pal: Dict[str, Tuple[int, int, int]],
    style: VisualStyle,
    font_sm: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    """Draw a crisp bottom legend explaining passable vs impassable symbols."""
    draw.rectangle(
        [MARGIN, legend_y0, width - MARGIN, legend_y0 + LEGEND_HEIGHT - 12],
        fill=pal["legend_bg"],
        outline=pal["legend_border"],
        width=2,
    )
    items = [
        ("Start", pal["start"], "PASS"),
        ("Entrance", pal["entrance"], "PASS"),
        ("Corridor", pal["corridor"], "PASS"),
        ("Ramp", pal["ramp"], "PASS"),
        ("Elevator", pal["elevator_working"], "PASS"),
        ("Stairs", pal["stairs"], "BLOCKED"),
        ("Barrier", pal["barrier"], "BLOCKED"),
        ("Narrow Door", pal["narrow_door"], "BLOCKED"),
        ("Wall", pal["wall"], "BLOCKED"),
    ]
    col_w = (width - 2 * MARGIN - 24) // 3
    for idx, (label, color, status) in enumerate(items):
        row_i = idx // 3
        col_i = idx % 3
        lx = MARGIN + 14 + col_i * col_w
        ly = legend_y0 + 12 + row_i * 30
        draw.rectangle([lx, ly, lx + 20, ly + 20], fill=color, outline=pal["grid_line"], width=1)
        txt = f"{label} ({status})"
        draw.text((lx + 28, ly + 2), txt, fill=pal["header_text"], font=font_sm)


def render_task_png(
    task: TaskSpec,
    output_path: Path,
    style_override: Optional[VisualStyle] = None,
    rotation_override: Optional[int] = None,
) -> TaskSpec:
    """Render a TaskSpec deterministically to PNG with byte-identical metadata stripping."""
    if style_override is not None:
        style = style_override
    elif task.variant == VariantType.RESTYLE:
        style = VisualStyle.CAD
    else:
        style = VisualStyle.WAYFINDING

    if rotation_override is not None:
        rotation_deg = rotation_override
    elif task.variant == VariantType.ROTATION:
        rotation_deg = 90 if (task.seed % 2 == 0) else 180
    else:
        rotation_deg = 0

    pal = PALETTES[style]
    rows = task.graph.grid_rows
    cols = task.graph.grid_cols

    disp_rows = cols if rotation_deg in (90, 270) else rows
    disp_cols = rows if rotation_deg in (90, 270) else cols

    grid_w = disp_cols * CELL_SIZE
    grid_h = disp_rows * CELL_SIZE
    img_w = grid_w + 2 * MARGIN
    img_h = HEADER_HEIGHT + grid_h + LEGEND_HEIGHT + MARGIN

    img = Image.new("RGB", (img_w, img_h), pal["canvas_bg"])
    draw = ImageDraw.Draw(img)

    font_title = _load_font(20)
    # Fixed-width digits keep longer IDs distinct in the denser Hard maps.
    font_id = _load_font(18, monospace=True) if task.suite_id.startswith("hard_") else _load_font(20)
    font_legend = _load_font(14)

    # Title header
    title = f"CLINIC ACCESS MAP | {task.suite_id.upper()} | {task.variant.value.upper()} ({style.value.upper()})"
    if rotation_deg:
        title += f" | ROT {rotation_deg}deg"
    draw.text((MARGIN, 14), title, fill=pal["header_text"], font=font_title)

    grid_x0 = MARGIN
    grid_y0 = HEADER_HEIGHT

    grid_to_pixel: Dict[str, PixelCellMapping] = {}
    label_boxes: Dict[str, LabelBox] = {}
    icon_boxes: List[IconBox] = []

    cell_map: Dict[Tuple[int, int], CellRecord] = {
        (c.row, c.col): c for c in task.graph.cells
    }

    # Pass 1: Draw all cell fills and walls/corridors
    for r in range(rows):
        for c in range(cols):
            rec = cell_map[(r, c)]
            dr, dc = rotate_grid_coord(r, c, rows, cols, rotation_deg)
            x0 = grid_x0 + dc * CELL_SIZE
            y0 = grid_y0 + dr * CELL_SIZE
            x1 = x0 + CELL_SIZE
            y1 = y0 + CELL_SIZE
            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2

            if rec.cell_type == CellType.WALL:
                draw.rectangle([x0, y0, x1, y1], fill=pal["wall"], outline=pal["wall_accent"], width=1)
                if style == VisualStyle.CAD:
                    # CAD room blueprint diagonal hatch line
                    draw.line([(x0 + 4, y1 - 4), (x1 - 4, y0 + 4)], fill=pal["wall_accent"], width=1)
            elif rec.cell_type == CellType.START:
                draw.rectangle([x0, y0, x1, y1], fill=pal["start"], outline=pal["start_border"], width=3)
            elif rec.cell_type == CellType.ENTRANCE:
                draw.rectangle([x0, y0, x1, y1], fill=pal["entrance"], outline=pal["entrance_border"], width=3)
            else:
                draw.rectangle([x0, y0, x1, y1], fill=pal["corridor"], outline=pal["grid_line"], width=1)

            grid_to_pixel[f"{r},{c}"] = PixelCellMapping(
                row=r,
                col=c,
                bbox=(x0, y0, x1, y1),
                center=(cx, cy),
                cell_type=rec.cell_type,
                node_id=rec.node_id,
            )

    # Pass 2: Draw filled icons for passable features & impassable barriers
    for r in range(rows):
        for c in range(cols):
            rec = cell_map[(r, c)]
            if rec.cell_type in (
                CellType.RAMP,
                CellType.ELEVATOR_WORKING,
                CellType.STAIRS,
                CellType.BARRIER,
                CellType.NARROW_DOOR,
            ):
                pm = grid_to_pixel[f"{r},{c}"]
                ibox = _draw_filled_icon(draw, rec.cell_type, pm.bbox, pm.center, pal)
                ibox.cell = (r, c)
                icon_boxes.append(ibox)

    # Pass 3: Draw upright visible text IDs (S, E1, E2, J1..Jn, C1..Cm)
    for r in range(rows):
        for c in range(cols):
            rec = cell_map[(r, c)]
            if rec.node_id is None:
                continue
            pm = grid_to_pixel[f"{r},{c}"]
            cx, cy = pm.center
            txt = rec.node_id

            if rec.cell_type == CellType.START:
                bg_rgb = pal["start"]
            elif rec.cell_type == CellType.ENTRANCE:
                bg_rgb = pal["entrance"]
            else:
                bg_rgb = pal["corridor"]

            fg_rgb = pal["label_fg"]
            tb = draw.textbbox((cx, cy), txt, font=font_id, anchor="mm")
            # Record padded text box for legibility gate & OCR
            lb = (int(tb[0]) - 2, int(tb[1]) - 2, int(tb[2]) + 2, int(tb[3]) + 2)
            draw.text((cx, cy), txt, fill=fg_rgb, font=font_id, anchor="mm")

            label_boxes[txt] = LabelBox(
                node_id=txt,
                text=txt,
                bbox=lb,
                center=(cx, cy),
                bg_rgb=bg_rgb,
                fg_rgb=fg_rgb,
            )

    # Pass 4: Outer border around grid + legend
    draw.rectangle(
        [grid_x0, grid_y0, grid_x0 + grid_w, grid_y0 + grid_h],
        outline=pal["grid_line"],
        width=2,
    )
    _draw_legend(draw, img_w, grid_y0 + grid_h + 12, pal, style, font_legend)

    # Save byte-identically without timestamps or metadata chunks
    output_path.parent.mkdir(parents=True, exist_ok=True)
    empty_pnginfo = PngImagePlugin.PngInfo()
    img.save(output_path, format="PNG", pnginfo=empty_pnginfo)

    render_meta = RenderMetadata(
        style=style,
        rotation_deg=rotation_deg,
        image_width=img_w,
        image_height=img_h,
        cell_size=CELL_SIZE,
        margin=MARGIN,
        legend_height=LEGEND_HEIGHT,
        corridor_width_px=CELL_SIZE,
        grid_to_pixel=grid_to_pixel,
        label_boxes=label_boxes,
        icon_boxes=icon_boxes,
    )

    updated = task.model_copy(deep=True)
    updated.render_meta = render_meta
    updated.image_path = str(output_path)
    return updated
