"""Deterministic visual challenges for schedules, costs, crossings, and overrides."""

from __future__ import annotations

import random
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from src.renderer import _load_font

TYPES = ("temporal", "weighted", "overpass", "kiosk")
MIN_WIDTH = 85
BUDGET = 28
INK = "#172735"
OPEN = "#237254"
CLOSED = "#BA3647"
HALL = "#4785B3"
BRIDGE = "#9A5C37"


def _text(draw, pos, text, size=23, *, anchor="mm", fill=INK, mono=False):
    draw.text(pos, text, font=_load_font(size, monospace=mono), fill=fill, anchor=anchor)


def _canvas(width: int, height: int, title: str):
    image = Image.new("RGB", (width, height), "#F5F8FB")
    draw = ImageDraw.Draw(image)
    _text(draw, (32, 28), title, 29, anchor="lt")
    return image, draw


def _nodes(draw, pos):
    for node, (x, y) in pos.items():
        draw.rounded_rectangle((x - 29, y - 22, x + 29, y + 22), 9, fill="#FFFFFF", outline=INK, width=2)
        _text(draw, (x, y), node, 21, mono=True)


def _leg(draw, height, label):
    _text(draw, (32, height - 28), label, 17, anchor="lm")


def _pixel(image, point, color):
    expected = tuple(bytes.fromhex(color.removeprefix("#")))
    if image.getpixel(point) != expected:
        raise ValueError(f"Unexpected rendered corridor color at {point}")


def _ocr(image, box, config=""):
    cropped = ImageOps.autocontrast(image.crop(box).convert("L"))
    return pytesseract.image_to_string(cropped, config=config).upper().strip()


def _temporal(index):
    height = 400
    image, draw = _canvas(1460, height, "Clinic access schedule")
    positions = {"S": (56, 239), "J1": (214, 133), "J2": (214, 239), "J3": (214, 313),
                 "E1": (405, 133), "E2": (405, 282)}
    corridors = [("S", "J1"), ("S", "J2"), ("S", "J3"), ("J1", "E1"), ("J2", "E2"), ("J3", "E2")]
    # Indices of doors open on each arrival frame. Frame zero is the initial display.
    states = [
        ((2, 5), (0, 2, 4), (1, 3, 5)),
        ((0, 3), (1, 3, 5), (0, 4)),
        ((0, 3, 5), (0, 3, 4), (1, 4)),
        ((1, 5), (0, 2), (3, 5)),
        ((1, 4), (1, 2, 3), (4,)),
    ][index]
    probes = []
    for time, open_ids in enumerate(states):
        offset = time * 480
        pos = {node: (x + offset, y) for node, (x, y) in positions.items()}
        _text(draw, (235 + offset, 81), f"T = {time}", 24)
        for n, (a, b) in enumerate(corridors):
            color = OPEN if n in open_ids else CLOSED
            draw.line((pos[a], pos[b]), fill=color, width=7)
            x, y = pos[a]
            xx, yy = pos[b]
            probes.append((time, a, b, ((x + xx) // 2, (y + yy) // 2), color))
        _nodes(draw, pos)
    _leg(draw, height, "Green = open   |   Red = closed   |   Use the arrival frame to decide whether a corridor can be used.")
    expanded = nx.DiGraph()
    for time in range(3):
        expanded.add_nodes_from((node, time) for node in positions)
    for time, a, b, point, color in probes:
        _pixel(image, point, color)
        if time and color == OPEN:
            expanded.add_edge((a, time - 1), (b, time))
            expanded.add_edge((b, time - 1), (a, time))
    for time in (1, 2):
        expanded.add_edges_from(((node, time - 1), (node, time)) for node in positions)
    expanded.remove_edges_from((u, v) for u, v in list(expanded.edges) if u[0] in ("E1", "E2"))
    routes = {}
    for exit_id in ("E1", "E2"):
        for time in (1, 2):
            if nx.has_path(expanded, ("S", 0), (exit_id, time)):
                routes[exit_id] = [node for node, _ in nx.shortest_path(expanded, ("S", 0), (exit_id, time))]
                break
    edges = sorted([a, ta, b, tb] for (a, ta), (b, tb) in expanded.edges)
    prompt = (
        "Start on S at T=0. You may move one corridor or wait one step (repeat the current ID). "
        "For a move from time t to t+1, only the green corridors in frame t+1 are open. "
        "Find the entrances reachable by T=2 and stop as soon as you reach one. "
        "List your initial node and the node at every subsequent time step."
    )
    return image, prompt, routes, {"timed_edges": edges}


def _weighted(index):
    height = 800
    image, draw = _canvas(1160, height, "Powered wheelchair routing")
    pos = {"S": (83, 424), "E1": (1077, 424)}
    rng = random.Random(2104 + index)
    left_cost = [5, 9, 13, 6, 12]
    middle_cost = [3, 7, 11, 4, 9]
    right_cost = [5, 8, 11, 14, 16]
    for costs in (left_cost, middle_cost, right_cost):
        rng.shuffle(costs)
    if index == 4:
        right_cost = [value + 21 for value in right_cost]
    graph = nx.Graph()
    graph.add_nodes_from(("S", "E1"))
    for lane in range(5):
        y = 164 + lane * 124
        a_node, b_node = f"J{lane + 1}", f"J{lane + 6}"
        pos[a_node], pos[b_node] = (467, y), (693, y)
        draw.line((pos["S"], (220, y), pos[a_node], pos[b_node], (940, y), pos["E1"]),
                  fill=HALL, width=6, joint="curve")
        widths = (80 if lane == index and index != 4 else 85, 90, 90 if lane % 2 == 0 else 85)
        edges = zip((337, 580, 823), ("S", a_node, b_node), (a_node, b_node, "E1"),
                    (left_cost[lane], middle_cost[lane], right_cost[lane]), widths)
        for x, a, b, distance, width in edges:
            box = (x - 90, y - 34, x + 90, y + 2)
            draw.rectangle(box, fill="#FFFFFF", outline="#BAC8D0")
            _text(draw, (x, y - 15), f"{distance}M / {width}CM", 20, mono=True)
            # Read both numeric values independently of the scenario graph.
            raw = _ocr(image, (box[0] + 2, box[1] + 2, box[2] - 2, box[3] - 3), "--psm 7")
            match = re.fullmatch(r"(\d+)\s*M\s*/\s*(\d+)\s*CM", raw)
            if not match or tuple(map(int, match.groups())) != (distance, width):
                raise ValueError(f"Unreadable or incorrect weighted edge label {raw!r}")
            verified_cost, verified_width = map(int, match.groups())
            if verified_width >= MIN_WIDTH:
                graph.add_edge(a, b, weight=verified_cost)
    _nodes(draw, pos)
    _leg(draw, height, "Each corridor label gives distance in meters / door clearance in centimeters.")
    routes, optimum = {}, None
    if nx.has_path(graph, "S", "E1"):
        length = nx.shortest_path_length(graph, "S", "E1", weight="weight")
        if length <= BUDGET:
            optimum = length
            routes["E1"] = nx.shortest_path(graph, "S", "E1", weight="weight")
    prompt = (
        f"Find the shortest route from S to E1. The wheelchair needs at least {MIN_WIDTH} cm of door clearance on "
        f"every corridor and has a distance budget of {BUDGET} m. Mark E1 reachable only within the budget. "
        "Every route step must follow a drawn corridor. Ties for minimum distance are allowed."
    )
    return image, prompt, routes, {
        "weighted_edges": sorted([*sorted((a, b)), data["weight"]] for a, b, data in graph.edges(data=True)),
        "optimal_cost": optimum,
    }


def _overpass(index):
    height = 730
    image, draw = _canvas(960, height, "Clinic hallway and skybridge")
    pos = {"S": (125, 370), "J1": (830, 370), "J2": (478, 610), "J3": (478, 145),
           "E1": (710, 145), "E2": (830, 550)}
    ground = [("S", "J1"), ("J3", "E1")]
    if index in (0, 3):
        ground.append(("J1", "E2"))
    if index in (1, 3):
        ground.append(("S", "J2"))
    if index == 4:
        ground.append(("J1", "J2"))
    if index % 2:
        pos = {node: (960 - x, y) for node, (x, y) in pos.items()}
    for a, b in ground:
        draw.line((pos[a], pos[b]), fill=HALL, width=16)
    x, y = pos["J2"][0], pos["S"][1]
    # An opaque bridge deck and shadow interrupt the lower hallway visually.
    draw.line(((x + 9, pos["J3"][1]), (x + 9, pos["J2"][1])), fill="#5B4539", width=24)
    draw.line((pos["J3"], pos["J2"]), fill=BRIDGE, width=27)
    draw.line(((x - 9, pos["J3"][1]), (x - 9, pos["J2"][1])), fill="#D7A27E", width=3)
    _pixel(image, (x, y), BRIDGE)
    _pixel(image, (x - 40, y), HALL)
    _nodes(draw, pos)
    _leg(draw, height, "Blue = hallway   |   Brown deck = elevated skybridge   |   Connect only at labeled nodes.")
    graph = nx.Graph(ground + [("J2", "J3")])
    graph.add_nodes_from(pos)
    routes = _static_routes(graph)
    prompt = (
        "Find the reachable entrances from S. Follow corridors between labeled nodes. "
        "The brown skybridge runs over the blue hallway. An overlap in the drawing is not a junction."
    )
    return image, prompt, routes, {"edges": sorted(sorted(edge) for edge in graph.edges)}


def _perspective(source, target):
    matrix, values = [], []
    for (x, y), (u, v) in zip(source, target):
        matrix.extend(([x, y, 1, 0, 0, 0, -u*x, -u*y], [0, 0, 0, x, y, 1, -v*x, -v*y]))
        values.extend((u, v))
    return tuple(np.linalg.solve(matrix, values))


def _kiosk(index):
    w, h = 1260, 730
    clean, draw = _canvas(w, h, "Clinic accessibility kiosk")
    pos = {"S": (135, 360), "EL1": (362, 225), "R2": (362, 505), "J1": (619, 225),
           "J2": (619, 505), "E1": (882, 225), "E2": (882, 505)}
    clean_edges = [("S", "EL1"), ("EL1", "J1"), ("J1", "E1"), ("S", "R2"),
                   ("R2", "J2"), ("J2", "E2")]
    if index in (1, 3):
        clean_edges.append(("J1", "J2"))
    if index == 2:
        clean_edges.remove(("J2", "E2"))
    if index == 4:
        clean_edges.remove(("J2", "E2"))
        clean_edges.append(("J2", "E1"))
    for a, b in clean_edges:
        draw.line((pos[a], pos[b]), fill=HALL, width=10)
    _nodes(draw, pos)
    note_box = (927, 280, 1231, 450)
    draw.rounded_rectangle((933, 286, 1237, 456), radius=4, fill="#B8A15F")
    draw.rounded_rectangle(note_box, radius=4, fill="#FFDE78")
    # Use an italic face and irregular line starts to evoke a handwritten update.
    try:
        note_font = ImageFont.truetype("DejaVuSans-BoldOblique.ttf", 21)
    except OSError:
        note_font = _load_font(21)
    for i, (dx, text) in enumerate(((0, "Elevator EL1"), (4, "out of service today"), (-2, "Use Ramp R2"))):
        draw.text((944 + dx, 301 + i * 39), text, font=note_font, fill="#392C21")
    # Hand-drawn-style pointer from the note to the ramp corridor.
    arrow = [(934, 451), (854, 477), (753, 487), (646, 482), (542, 494)]
    draw.line(arrow, fill="#714A29", width=4, joint="curve")
    draw.line([(565, 480), arrow[-1], (568, 503)], fill="#714A29", width=4)
    _leg(draw, h, "Printed map: EL1 = elevator, R2 = ramp. Follow today's posted update.")
    original = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
    corners = [(18, 23 + 2 * index), (w - 24, 9), (w - 9, h - 25), (31, h - 7)]
    image = clean.transform((w, h), Image.Transform.PERSPECTIVE, _perspective(corners, original),
                            Image.Resampling.BICUBIC, fillcolor="#536477")
    glare = Image.new("RGBA", (w, h))
    ImageDraw.Draw(glare).polygon([(18, 112), (106, 57), (763, 704), (674, 724)], fill=(255, 255, 255, 40))
    image = Image.alpha_composite(image.convert("RGBA"), glare.filter(ImageFilter.GaussianBlur(18)))
    image = image.convert("RGB").filter(ImageFilter.GaussianBlur(0.5))
    rectified = image.transform((w, h), Image.Transform.PERSPECTIVE, _perspective(original, corners),
                                Image.Resampling.BICUBIC)
    note = _ocr(rectified, note_box, "--psm 6")
    if not re.search(r"ELEVATOR\s+EL1\s+OUT OF SERVICE TODAY\s+USE RAMP R2", note):
        raise ValueError(f"Unreadable kiosk override: {note!r}")
    graph = nx.Graph(clean_edges)
    graph.remove_node("EL1")
    routes = _static_routes(graph)
    prompt = (
        "Find the reachable entrances from S using the photographed kiosk. The handwritten notice is newer than "
        "the printed map. Apply the notice when deciding which corridor to use."
    )
    return image, prompt, routes, {"edges": sorted(sorted(edge) for edge in graph.edges), "verified_note": note}


def _static_routes(graph):
    routes = {}
    for target in ("E1", "E2"):
        allowed = graph.copy()
        allowed.remove_nodes_from({"E1", "E2"} - {target})
        if target in allowed and nx.has_path(allowed, "S", target):
            routes[target] = nx.shortest_path(allowed, "S", target)
    return routes


def build_map(mechanic: str, index: int):
    build = {"temporal": _temporal, "weighted": _weighted, "overpass": _overpass, "kiosk": _kiosk}[mechanic]
    image, prompt, routes, metadata = build(index)
    prompt += (
        ' Return JSON only with "verdict" (E1, E2, Both, or Neither) and "route" '
        "(ordered node IDs from S to one qualifying entrance, or [] if Neither)."
    )
    return image, prompt, routes, metadata


def valid_route(task: dict, route: list[str]) -> bool:
    if not task["reference_routes"]:
        return not route
    if len(route) < 2 or route[0] != "S" or route[-1] not in task["reference_routes"]:
        return False
    if any(node in ("E1", "E2") for node in route[:-1]):
        return False
    pairs = list(zip(route, route[1:]))
    if task["mechanic"] == "temporal":
        edges = {tuple(edge) for edge in task["timed_edges"]}
        return len(route) <= 3 and all((a, time, b, time + 1) in edges for time, (a, b) in enumerate(pairs))
    if task["mechanic"] == "weighted":
        costs = {frozenset((a, b)): cost for a, b, cost in task["weighted_edges"]}
        steps = [frozenset(edge) for edge in pairs]
        return all(step in costs for step in steps) and sum(costs[step] for step in steps) == task["optimal_cost"]
    edges = {frozenset(edge) for edge in task["edges"]}
    return all(frozenset(pair) in edges for pair in pairs)
