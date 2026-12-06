"""Unlabeled, raster-verified corridor and colored-line tracing tasks."""

from __future__ import annotations

from collections import deque
import random
import re

from PIL import Image, ImageColor, ImageDraw

from src.advanced_challenges import _canvas, _leg, _text
from src.grader import _extract_json_object

TYPES = ("serpentine", "wayfinding")
FLOOR = "#FFF3D6"
WALL = "#263448"
DOTS = {
    "red": "#C02A35", "blue": "#245CE2", "green": "#087744",
    "purple": "#781FA5", "orange": "#C65C05", "teal": "#00879A",
}
STRANDS = {
    "red": "#AA2C45", "blue": "#2362AC", "green": "#247451",
    "teal": "#237D83", "purple": "#68469C", "orange": "#B95121", "pink": "#A83179",
}
BARRIER = "#241B29"


def _rgb(value: str) -> tuple[int, int, int]:
    return ImageColor.getrgb(value)


def _pixel_walk(image: Image.Image, start: tuple[int, int], exits: dict[tuple[int, int], str]):
    """Recover the unique exit and ordered checkpoints from accessible raster pixels."""
    pixels = image.load()
    checkpoint_colors = {_rgb(color): name for name, color in DOTS.items()}
    passable = {_rgb(FLOOR), *checkpoint_colors}
    w, h = image.size
    if pixels[start] not in passable:
        raise ValueError("The start marker does not enter a walkable corridor")
    pending = deque([start])
    parent = {start: None}
    while pending:
        x, y = pending.popleft()
        for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            a, b = neighbor
            if 0 <= a < w and 0 <= b < h and neighbor not in parent and pixels[neighbor] in passable:
                parent[neighbor] = (x, y)
                pending.append(neighbor)
    reached = [point for point in exits if point in parent]
    if len(reached) != 1:
        raise ValueError(f"Corridor raster connects to {len(reached)} exits")
    last = point = reached[0]
    trail = []
    while point is not None:
        name = checkpoint_colors.get(pixels[point])
        if name and (not trail or name != trail[-1]):
            trail.append(name)
        point = parent[point]
    return exits[last], list(reversed(trail))


def _serpentine(index: int):
    rng = random.Random(8624 + index)
    image, draw = _canvas(1280, 876, "Clinic corridor tracing")
    chosen = rng.randrange(5)
    exit_names = [f"E{i}" for i in range(1, 6)]
    rng.shuffle(exit_names)
    lane_paths: list[list[tuple[int, int]]] = []
    markers: list[list[tuple[int, int, str]]] = []
    exits = {}
    for lane in range(5):
        offset = (lane - 2) * 9
        path = [(108, 103 + offset)]
        for row in range(12):
            turn_x = (1118 if row % 2 == 0 else 111) - offset
            y = 103 + row * 53 + (-1 if row % 2 else 1) * offset
            next_y = 103 + (row + 1) * 53 - (-1 if row % 2 else 1) * offset
            path.extend(((turn_x, y), (turn_x, next_y)))
        end_y = 103 + 12 * 53 + offset
        fan_y = 739 + (lane - 2) * 31
        path.extend(((1155, end_y), (1194, fan_y), (1213, fan_y)))
        lane_paths.append(path)
        exits[path[-1]] = exit_names[lane]
        rows = sorted(rng.sample(range(1, 12), 5))
        names = rng.sample(list(DOTS), 5)
        markers.append([
            (rng.randrange(290, 970), 103 + row * 53 + (-1 if row % 2 else 1) * offset, name)
            for row, name in zip(rows, names)
        ])
    for path in lane_paths:
        draw.line(path, fill=WALL, width=11, joint="curve")
    for path in lane_paths:
        draw.line(path, fill=FLOOR, width=5, joint="curve")
    for lane, points in enumerate(markers):
        for x, y, name in points:
            draw.ellipse((x - 4, y - 2, x + 4, y + 2), fill=DOTS[name])
        end_x, end_y = lane_paths[lane][-1]
        _text(draw, (end_x + 13, end_y), exit_names[lane], 20, anchor="lm")
    start = lane_paths[chosen][0]
    _text(draw, (start[0] - 11, start[1]), "S", 24, anchor="rm")
    # Keep the checkpoint legend outside the walkable raster.
    for n, (name, color) in enumerate(DOTS.items()):
        x = 47 + 155 * n
        draw.ellipse((x, 835, x + 13, 848), fill=color)
        _text(draw, (x + 20, 842), name, 17, anchor="lm")
    exit_id, checkpoints = _pixel_walk(image, start, exits)
    if exit_id != exit_names[chosen] or checkpoints != [name for _, _, name in markers[chosen]]:
        raise ValueError(f"Verified trace {(exit_id, checkpoints)!r} differs from design {(exit_names[chosen], markers[chosen])!r}")
    return image, {
        "prompt": (
            "Follow the single unobstructed corridor from S to its exit. Do not cross walls or switch into "
            "neighboring corridors. List only the colored checkpoint dots encountered on that corridor, in order. "
            'Return JSON only as {"exit":"E1","checkpoints":["red","blue"]} using the actual exit and color order.'
        ),
        "expected_exit": exit_id, "expected_checkpoints": checkpoints, "hairpins": 12,
    }


def _wayfinding(index: int):
    rng = random.Random(9125 + index)
    image, draw = _canvas(1400, 506, "Hospital wayfinding lines")
    colors = list(STRANDS)
    rng.shuffle(colors)
    order = colors.copy()
    y_at = lambda slot: 136 + 37 * slot
    tight_y = lambda slot: 247 + 4 * slot
    paths = {
        color: [(85, y_at(slot)), (140, y_at(slot)), (225, tight_y(slot)),
                (525, tight_y(slot)), (596, y_at(slot))]
        for slot, color in enumerate(order)
    }
    gaps = {color: [] for color in order}
    previous = -1
    for stage in range(18):
        left = 596 + stage * 31
        slot = rng.choice([slot for slot in range(6) if slot != previous])
        previous = slot
        swapped = {order[slot], order[slot + 1]}
        order[slot], order[slot + 1] = order[slot + 1], order[slot]
        for lane, color in enumerate(order):
            paths[color].append((left + 31, y_at(lane)))
            if color in swapped:
                gaps[color].append((left + 10, left + 21))

    barriers = rng.sample(colors, 2 + index % 2)
    end_labels = [f"E{n}" for n in range(1, 8)]
    rng.shuffle(end_labels)
    for lane, color in enumerate(order):
        paths[color].append((1313, y_at(lane)))
    for color, points in paths.items():
        draw.line(points, fill=STRANDS[color], width=3)
    for lane, color in enumerate(colors):
        _text(draw, (75, y_at(lane)), color, 16, anchor="rm")
    mapping = {}
    for lane, color in enumerate(order):
        y = y_at(lane)
        _text(draw, (1325, y), end_labels[lane], 22, anchor="lm")
        if color in barriers:
            draw.rectangle((1221, y - 5, 1233, y + 5), fill="#F5F8FB")
            draw.line((1223, y - 5, 1231, y + 5), fill=BARRIER, width=3)
            draw.line((1223, y + 5, 1231, y - 5), fill=BARRIER, width=3)
            gaps[color].append((1221, 1233))
        mapping[y] = end_labels[lane]
    _leg(draw, 506, "Follow each color through intersections. A dark X across a line is a barrier. Exits are labeled at the right.")
    observed = _verify_strands(image, paths, gaps, mapping)
    if {color for color, route in observed.items() if route["blocked"]} != set(barriers):
        raise ValueError("Rendered wayfinding barriers differ from their design")
    return image, {
        "prompt": (
            "Trace all seven colored wayfinding lines from the named left ends to the labeled exits. "
            "Stay on the same color at crossings. A dark X interrupts that line; still report where it "
            "would end and whether it is blocked. Return JSON only, keyed by color "
            "(red, blue, green, teal, purple, orange, pink). Each value must be "
            '{"exit":"E1","blocked":false} with the actual exit and a JSON boolean.'
        ),
        "expected_lines": observed, "crossings": 18, "parallel_bundle_px": 300,
    }


def _verify_strands(image, paths, gaps, exit_labels):
    """Sample every strand column, allowing occlusion only at crossing or barrier windows."""
    pixels = image.load()
    recovered = {}
    for name, points in paths.items():
        rgb = _rgb(STRANDS[name])
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            for x in range(x0, x1):
                y = round(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
                if any(lo <= x <= hi for lo, hi in gaps[name]):
                    continue
                if not any(pixels[x, y + delta] == rgb for delta in (-1, 0, 1)):
                    raise ValueError(f"{name} strand is interrupted outside a crossing at ({x}, {y})")
        column = points[-1][0] - 2
        endpoints = [y for y in exit_labels if pixels[column, y] == rgb]
        if len(endpoints) != 1:
            raise ValueError(f"{name} strand does not end uniquely")
        end_y = endpoints[0]
        blocked = pixels[1227, end_y] != rgb
        if blocked and pixels[1227, end_y] != _rgb(BARRIER):
            raise ValueError(f"{name} strand has an unexpected barrier marker")
        recovered[name] = {"exit": exit_labels[end_y], "blocked": blocked}
    return recovered


def build_map(mechanic: str, index: int):
    return {"serpentine": _serpentine, "wayfinding": _wayfinding}[mechanic](index)


def grade(task: dict, response: str) -> dict:
    answer = _extract_json_object(response) or {}
    common = {"id": task["id"], "mechanic": task["mechanic"]}
    if task["mechanic"] == "serpentine":
        exit_id = answer.get("exit")
        colors = answer.get("checkpoints")
        exit_id = exit_id.strip().upper() if isinstance(exit_id, str) else ""
        route = [color.strip().lower() for color in colors if isinstance(color, str)] if isinstance(colors, list) else []
        compliant = (
            bool(re.fullmatch(r"E[1-5]", exit_id)) and isinstance(colors, list)
            and len(colors) == len(route) and all(color in DOTS for color in route)
        )
        checkpoints = route == task["expected_checkpoints"]
        return {
            **common, "predicted_exit": exit_id, "predicted_checkpoints": route,
            "verdict_correct": exit_id == task["expected_exit"],
            "checkpoint_correct": checkpoints, "walk_valid": checkpoints,
            "format_compliant": compliant,
        }
    expected = task["expected_lines"]
    routes = {str(name).strip().lower(): value for name, value in answer.items()}
    valid = len(answer) == len(expected) and set(routes) == set(expected)
    exits_correct = barriers_correct = 0
    for name, reference in expected.items():
        entry = routes.get(name, {})
        if not isinstance(entry, dict):
            entry = {}
        exit_id = entry.get("exit")
        exit_id = exit_id.strip().upper() if isinstance(exit_id, str) else ""
        blocked = entry.get("blocked")
        valid &= bool(re.fullmatch(r"E[1-7]", exit_id)) and type(blocked) is bool
        exits_correct += exit_id == reference["exit"]
        barriers_correct += blocked is reference["blocked"]
    return {
        **common, "predicted_lines": routes, "verdict_correct": exits_correct == len(expected),
        "barrier_correct": barriers_correct == len(expected), "walk_valid": barriers_correct == len(expected),
        "line_exits_correct": exits_correct, "line_barriers_correct": barriers_correct,
        "line_count": len(expected), "format_compliant": valid,
    }
