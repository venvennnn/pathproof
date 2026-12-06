"""Pixel read-back + Tesseract OCR verifier for PathProof tasks."""

from __future__ import annotations

import os
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import pytesseract
from PIL import Image, ImageOps

from src.renderer import PALETTES
from src.schema import (
    IMPASSABLE_OBSTACLE_TYPES,
    PASSABLE_CELL_TYPES,
    CellType,
    TaskSpec,
    VerdictType,
)

# Ensure pytesseract finds Tesseract on Windows if installed in the standard directory
if shutil.which("tesseract") is None:
    _win_tess = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")
    if _win_tess.exists():
        pytesseract.pytesseract.tesseract_cmd = str(_win_tess)


class VerificationError(AssertionError):
    """Raised when pixel read-back, graph re-solve, or OCR verification fails."""


def _rgb_dist(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5


def _closest_class(
    rgb: Tuple[int, int, int],
    palette_map: Dict[CellType, Tuple[int, int, int]],
    max_dist: float = 28.0,
) -> Optional[CellType]:
    best_type: Optional[CellType] = None
    best_dist = 1e9
    for ctype, ref_rgb in palette_map.items():
        d = _rgb_dist(rgb, ref_rgb)
        if d < best_dist:
            best_dist = d
            best_type = ctype
    return best_type if best_dist <= max_dist else None


def _ocr_read_label(
    img: Image.Image,
    label_bbox: Tuple[int, int, int, int],
    dark_bg: bool,
) -> str:
    """Read a single line of text from the rendered label pixels."""
    crop = img.crop(label_bbox).convert("L")
    if dark_bg:
        crop = ImageOps.invert(crop)
    # Preserve antialiased strokes while normalizing the background across styles.
    crop = ImageOps.autocontrast(crop)
    crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.BICUBIC)
    crop = ImageOps.expand(crop, border=16, fill=255)
    return _ocr_label_pixels(crop.size, crop.tobytes())


@lru_cache(maxsize=512)
def _ocr_label_pixels(size: Tuple[int, int], pixels: bytes) -> str:
    """Reuse OCR only for identical preprocessed pixels across linked variants."""
    raw = pytesseract.image_to_string(
        Image.frombytes("L", size, pixels),
        config="--psm 7 -c tessedit_char_whitelist=0123456789JCES",
    )
    return "".join(ch for ch in raw.strip() if ch.isalnum())


def verify_task_from_pixels(
    task: TaskSpec,
    image_path: Optional[Path] = None,
    run_ocr: bool = True,
) -> Dict[str, object]:
    """Verify rendered PNG against graph.json and ground_truth.json via pixel read-back + OCR.

    Raises VerificationError on any mismatch.
    """
    if task.render_meta is None:
        raise VerificationError(f"{task.task_id}: missing render_meta")

    rm = task.render_meta
    resolved_path = image_path or (Path(task.image_path) if task.image_path else None)
    if resolved_path is None or not resolved_path.exists():
        raise VerificationError(f"{task.task_id}: missing PNG file at {resolved_path}")

    with Image.open(resolved_path) as im:
        img = im.convert("RGB")

    if img.size != (rm.image_width, rm.image_height):
        raise VerificationError(
            f"{task.task_id}: image dimensions {img.size} != expected {(rm.image_width, rm.image_height)}"
        )

    pal = PALETTES[rm.style]
    icon_palette: Dict[CellType, Tuple[int, int, int]] = {
        CellType.RAMP: pal["ramp"],
        CellType.ELEVATOR_WORKING: pal["elevator_working"],
        CellType.STAIRS: pal["stairs"],
        CellType.BARRIER: pal["barrier"],
        CellType.NARROW_DOOR: pal["narrow_door"],
    }
    base_palette: Dict[CellType, Tuple[int, int, int]] = {
        CellType.WALL: pal["wall"],
        CellType.CORRIDOR: pal["corridor"],
        CellType.START: pal["start"],
        CellType.ENTRANCE: pal["entrance"],
    }

    # 1. Verify grid alignment via border-line probes & reconstruct every cell from pixels
    rebuilt_cells: Dict[Tuple[int, int], CellType] = {}
    expected_cells: Dict[Tuple[int, int], CellType] = {
        (c.row, c.col): c.cell_type for c in task.graph.cells
    }

    border_hits = 0
    border_total = 0

    for key, pm in rm.grid_to_pixel.items():
        r, c = pm.row, pm.col
        x0, y0, x1, y1 = pm.bbox
        cx, cy = pm.center

        # Check top & left grid border pixels on corridor/icon cells to catch pixel shifts
        exp_type = expected_cells[(r, c)]
        if exp_type != CellType.WALL:
            border_total += 2
            top_px = img.getpixel((cx, y0))
            left_px = img.getpixel((x0, cy))
            valid_borders = (
                pal["grid_line"],
                pal["start_border"],
                pal["entrance_border"],
            )
            if any(_rgb_dist(top_px, b) <= 22.0 for b in valid_borders):
                border_hits += 1
            if any(_rgb_dist(left_px, b) <= 22.0 for b in valid_borders):
                border_hits += 1

        # Sample center 5-point cross for filled icons
        center_pts = [(cx, cy), (cx - 4, cy), (cx + 4, cy), (cx, cy - 4), (cx, cy + 4)]
        icon_votes: Dict[CellType, int] = {}
        for pt in center_pts:
            cls = _closest_class(img.getpixel(pt), icon_palette, max_dist=25.0)
            if cls is not None:
                icon_votes[cls] = icon_votes.get(cls, 0) + 1

        classified: Optional[CellType] = None
        if icon_votes:
            best_icon, count = max(icon_votes.items(), key=lambda kv: kv[1])
            if count >= 4:
                classified = best_icon

        if classified is None:
            # Sample 4 inner-corner background probes (outside centered text & CAD diagonal hatch)
            corner_pts = [
                (x0 + 5, y0 + 5),
                (x1 - 5, y0 + 5),
                (x0 + 5, y1 - 5),
                (x1 - 5, y1 - 5),
            ]
            # For CAD wall cells, avoid (x1-5, y0+5) and (x0+5, y1-5) where diagonal hatch sits
            if exp_type == CellType.WALL:
                corner_pts = [(x0 + 5, y0 + 5), (x1 - 5, y1 - 5)]

            bg_votes: Dict[CellType, int] = {}
            for pt in corner_pts:
                cls = _closest_class(img.getpixel(pt), base_palette, max_dist=26.0)
                if cls is not None:
                    bg_votes[cls] = bg_votes.get(cls, 0) + 1
            if bg_votes:
                classified = max(bg_votes.items(), key=lambda kv: kv[1])[0]

        if classified is None:
            raise VerificationError(
                f"{task.task_id}: failed to classify cell ({r},{c}) from PNG pixels"
            )

        rebuilt_cells[(r, c)] = classified

    if border_total > 0 and (border_hits / border_total) < 0.90:
        raise VerificationError(
            f"{task.task_id}: grid alignment check failed ({border_hits}/{border_total} border hits)"
        )

    # Assert pixel-reconstructed cells match graph.json cells
    for rc, exp_type in expected_cells.items():
        got_type = rebuilt_cells[rc]
        if got_type != exp_type:
            raise VerificationError(
                f"{task.task_id}: pixel mismatch at cell {rc}: PNG={got_type.value} vs spec={exp_type.value}"
            )

    # 2. Rebuild networkx graph purely from pixel-classified passable cells
    rebuilt_nx = nx.Graph()
    for rc, ctype in rebuilt_cells.items():
        if ctype in PASSABLE_CELL_TYPES:
            rebuilt_nx.add_node(rc)
    for (r, c) in list(rebuilt_nx.nodes()):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (r + dr, c + dc)
            if nb in rebuilt_nx:
                rebuilt_nx.add_edge((r, c), nb)

    # Locate S, E1, E2 coordinates
    s_rc = tuple(task.graph.nodes["S"])
    e1_rc = tuple(task.graph.nodes["E1"])
    e2_rc = tuple(task.graph.nodes["E2"])

    if rebuilt_cells.get(s_rc) != CellType.START:
        raise VerificationError(f"{task.task_id}: S cell at {s_rc} is not START in PNG")
    if rebuilt_cells.get(e1_rc) != CellType.ENTRANCE or rebuilt_cells.get(e2_rc) != CellType.ENTRANCE:
        raise VerificationError(f"{task.task_id}: E1/E2 cells are not ENTRANCE in PNG")

    e1_reach = nx.has_path(rebuilt_nx, s_rc, e1_rc)
    e2_reach = nx.has_path(rebuilt_nx, s_rc, e2_rc)

    if e1_reach and e2_reach:
        rebuilt_verdict = VerdictType.BOTH
    elif e1_reach:
        rebuilt_verdict = VerdictType.E1
    elif e2_reach:
        rebuilt_verdict = VerdictType.E2
    else:
        rebuilt_verdict = VerdictType.NEITHER

    if rebuilt_verdict != task.ground_truth.reachable_verdict:
        raise VerificationError(
            f"{task.task_id}: verdict mismatch: rebuilt={rebuilt_verdict.value} "
            f"vs ground_truth={task.ground_truth.reachable_verdict.value}"
        )

    # 3. Verify valid_shortest_paths against rebuilt graph
    edge_lookup: Dict[Tuple[str, str], List[Tuple[int, int]]] = {}
    for er in task.graph.edges:
        edge_lookup[(er.u, er.v)] = [tuple(p) for p in er.cells]
        edge_lookup[(er.v, er.u)] = [tuple(p) for p in reversed(er.cells)]

    # Build junction-level graph from rebuilt_cells
    junction_nx = nx.Graph()
    for er in task.graph.edges:
        cells_passable = all(
            rebuilt_cells[tuple(c)] in PASSABLE_CELL_TYPES for c in er.cells
        )
        if cells_passable:
            junction_nx.add_edge(er.u, er.v)

    for ent, reach_flag in (("E1", e1_reach), ("E2", e2_reach)):
        if reach_flag:
            if ent not in task.ground_truth.valid_shortest_paths:
                raise VerificationError(f"{task.task_id}: missing valid_shortest_paths[{ent}]")
            gt_path = task.ground_truth.valid_shortest_paths[ent]
            if not gt_path or gt_path[0] != "S" or gt_path[-1] != ent:
                raise VerificationError(f"{task.task_id}: invalid endpoints in gt path {gt_path}")
            for u, v in zip(gt_path[:-1], gt_path[1:]):
                if not junction_nx.has_edge(u, v):
                    raise VerificationError(
                        f"{task.task_id}: gt path edge ({u},{v}) is blocked/missing in rebuilt graph"
                    )
            expected_len = nx.shortest_path_length(junction_nx, "S", ent) + 1
            if len(gt_path) != expected_len:
                raise VerificationError(
                    f"{task.task_id}: gt path length {len(gt_path)} != shortest {expected_len}"
                )
        else:
            if ent in task.ground_truth.valid_shortest_paths:
                raise VerificationError(
                    f"{task.task_id}: unreachable {ent} should not have valid_shortest_paths"
                )

    # 4. Verify blocking_barriers accurately identify the obstacle unblocking each blocked entrance
    for ent, reach_flag in (("E1", e1_reach), ("E2", e2_reach)):
        if not reach_flag:
            bb = task.ground_truth.blocking_barriers.get(ent)
            if bb is None:
                raise VerificationError(f"{task.task_id}: missing blocking_barriers[{ent}]")
            bcell = tuple(bb.cell)
            px_type = rebuilt_cells.get(bcell)
            if px_type is None or px_type.value != bb.barrier_type:
                raise VerificationError(
                    f"{task.task_id}: blocking_barrier[{ent}] type {bb.barrier_type} != PNG {px_type}"
                )
            if px_type not in IMPASSABLE_OBSTACLE_TYPES:
                raise VerificationError(
                    f"{task.task_id}: blocking_barrier[{ent}] cell {bcell} is not an obstacle"
                )
            # Confirm location_id matches edge containing bcell
            matched_edges = [e for e in task.graph.edges if e.corridor_id == bb.location_id and bcell in [tuple(x) for x in e.cells]]
            if not matched_edges:
                raise VerificationError(
                    f"{task.task_id}: blocking_barrier[{ent}] location_id={bb.location_id} does not match cell {bcell}"
                )
            # Confirm removing this single barrier in rebuilt_nx unblocks ent
            test_nx = rebuilt_nx.copy()
            test_nx.add_node(bcell)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = (bcell[0] + dr, bcell[1] + dc)
                if nb in test_nx:
                    test_nx.add_edge(bcell, nb)
            ent_rc = e1_rc if ent == "E1" else e2_rc
            if not nx.has_path(test_nx, s_rc, ent_rc):
                raise VerificationError(
                    f"{task.task_id}: removing blocking_barrier[{ent}] at {bcell} did not unblock {ent}"
                )

    # 5. Label crop uniqueness & Tesseract OCR read-back on all visible IDs
    node_to_pm = {pm.node_id: pm for pm in rm.grid_to_pixel.values() if pm.node_id is not None}
    seen_crop_hashes: Dict[bytes, str] = {}
    for nid in sorted(rm.label_boxes.keys()):
        pm = node_to_pm.get(nid)
        if pm is None:
            raise VerificationError(f"{task.task_id}: missing cell mapping for label {nid}")
        x0, y0, x1, y1 = pm.bbox
        lx0, ly0, lx1, ly1 = rm.label_boxes[nid].bbox
        if run_ocr and not (x0 <= lx0 < lx1 <= x1 and y0 <= ly0 < ly1 <= y1):
            raise VerificationError(f"{task.task_id}: OCR label box for {nid} is outside its cell")
        crop_bytes = img.crop((x0 + 6, y0 + 6, x1 - 6, y1 - 6)).tobytes()
        if crop_bytes in seen_crop_hashes:
            raise VerificationError(
                f"{task.task_id}: duplicate rendered label pixels for {nid} and {seen_crop_hashes[crop_bytes]}"
            )
        seen_crop_hashes[crop_bytes] = nid

    ocr_results: Dict[str, str] = {}
    if run_ocr:
        dark_bg = rm.style.value == "cad"
        seen_texts: Dict[str, str] = {}
        for nid, lb in rm.label_boxes.items():
            ocr_txt = _ocr_read_label(img, lb.bbox, dark_bg=dark_bg)
            ocr_results[nid] = ocr_txt
            if ocr_txt != lb.text:
                raise VerificationError(
                    f"{task.task_id}: OCR mismatch for {nid}: read '{ocr_txt}' != expected '{lb.text}'"
                )
            if ocr_txt in seen_texts:
                raise VerificationError(
                    f"{task.task_id}: duplicate OCR label '{ocr_txt}' at {nid} and {seen_texts[ocr_txt]}"
                )
            seen_texts[ocr_txt] = nid

    return {
        "task_id": task.task_id,
        "verdict": rebuilt_verdict.value,
        "cells_verified": len(rebuilt_cells),
        "ocr_labels_verified": len(ocr_results),
    }
