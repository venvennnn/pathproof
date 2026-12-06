"""Generate, verify and grade split-floor, clearance and reception challenges."""

from __future__ import annotations

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import click
import networkx as nx
import pytesseract
from PIL import Image, ImageDraw, ImageOps

from src.adapters import build_adapter
from src import advanced_challenges, tracing_challenges
from src.grader import parse_model_response
from src.manifest import sha256_file, sha256_pixels
from src.renderer import _load_font

SIDE, CELL, TOP, MARGIN, GUTTER = 11, 84, 64, 18, 30
MIN_WIDTH, MIN_RAMP_DENOM = 85, 12
PALETTE = {
    "wall": "#172735",
    "walk": "#F4F7FA",
    "door": "#DCEBF8",
    "ramp": "#F9ECD6",
    "working": "#CAEDDA",
    "out": "#F7D6DC",
    "stairs": "#EEE0FA",
}
EXITS = ("E1", "E2")
TYPES = ("floors", "clearance", "reception")
ID_PATTERN = re.compile(r"(?:S|E[12]|R1|J[0-9]+|(?:EL[12]|ST1)[GU])")


@dataclass(frozen=True)
class Tile:
    id: str
    kind: str = "walk"
    tag: str = ""


def _path(panel: dict, *points: tuple[int, int]) -> None:
    for (r, c), (rr, cc) in zip(points, points[1:]):
        assert r == rr or c == cc
        for row in range(min(r, rr), max(r, rr) + 1):
            for col in range(min(c, cc), max(c, cc) + 1):
                panel.setdefault((row, col), Tile(""))


def _layout(mechanic: str, index: int) -> list[dict[tuple[int, int], Tile]]:
    ground: dict[tuple[int, int], Tile] = {}
    upper: dict[tuple[int, int], Tile] = {}
    if mechanic == "floors":
        _path(ground, (9, 1), (9, 8))
        _path(upper, (4, 1), (4, 9))
        ground[9, 1] = Tile("S")
        states = ["working", "out", "stairs"]
        # Keep shaft identity fixed while varying its position across examples.
        shift = index % 3
        for number, state in enumerate(states):
            col = (2, 5, 8)[(number + shift) % 3]
            name = ("EL1", "EL2", "ST1")[number]
            _path(ground, (9, col), (7, col))
            _path(upper, (4, col), (7, col))
            ground[7, col] = Tile(name + "G", state)
            upper[7, col] = Tile(name + "U", state)
        upper[4, 1], upper[4, 9] = Tile("E1"), Tile("E2")
        if index in (0, 2, 4):
            del upper[4, 8]
        if index in (1, 2):
            del upper[4, 2]
        # Block the exit approach without isolating the shafts from the spine.
        if index in (0, 2, 4):
            _path(upper, (4, 7), (5, 7), (5, 8))
        if index in (1, 2):
            _path(upper, (4, 3), (5, 3), (5, 2))
        panels = [ground, upper]
    elif mechanic == "clearance":
        _path(ground, (5, 1), (5, 3), (2, 3), (2, 9))
        _path(ground, (5, 3), (8, 3), (8, 9))
        ground[5, 1], ground[2, 9], ground[8, 9] = Tile("S"), Tile("E1"), Tile("E2")
        pairs = [
            ((90, 14), (75, 14)),
            ((90, 8), (85, 12)),
            ((80, 14), (90, 10)),
            ((85, 12), (95, 16)),
            ((90, 11), (84, 15)),
        ]
        for row, (width, slope) in zip((2, 8), pairs[index]):
            ground[row, 5] = Tile("", "door", f"{width}CM")
            ground[row, 7] = Tile("", "ramp", f"1:{slope}")
        panels = [ground]
    else:
        for row in (3, 7):
            _path(ground, (row, 2), (row, 8))
        for col in (2, 5, 8):
            _path(ground, (3, col), (7, col))
        _path(ground, (5, 2), (5, 0))
        reception = (1, 2 + 3 * (index % 3))
        _path(ground, (3, reception[1]), reception)
        _path(ground, (3, 8), (3, 10))
        _path(ground, (7, 8), (7, 10))
        ground[5, 0] = Tile("S")
        ground[reception] = Tile("R1")
        ground[3, 10], ground[7, 10] = Tile("E1"), Tile("E2")
        if index in (1, 4):
            del ground[3, 9]
        if index in (2, 4):
            del ground[7, 9]
        panels = [ground]

    rng = random.Random(5107 + index)
    # The fixed-width font's J44 crop is ambiguous in Tesseract.
    junction_numbers = [number for number in range(10, 99) if number != 44]
    unnamed_tiles = sum(not tile.id for panel in panels for tile in panel.values())
    junctions = iter(rng.sample(junction_numbers, unnamed_tiles))
    return [
        {
            (r, SIDE - 1 - c if index % 2 else c): tile if tile.id else Tile(
                f"J{next(junctions)}", tile.kind, tile.tag
            )
            for (r, c), tile in sorted(panel.items())
        }
        for panel in panels
    ]


def _accessible(tile: Tile) -> bool:
    if tile.kind == "door":
        return int(re.fullmatch(r"(\d+)CM", tile.tag)[1]) >= MIN_WIDTH
    if tile.kind == "ramp":
        return int(re.fullmatch(r"1:(\d+)", tile.tag)[1]) >= MIN_RAMP_DENOM
    # Unavailable shafts can be approached on either floor. Only their vertical edge is blocked.
    return True


def _graph(panels: list[dict[tuple[int, int], Tile]]) -> nx.Graph:
    graph = nx.Graph()
    for panel in panels:
        for (r, c), tile in panel.items():
            if not _accessible(tile):
                continue
            graph.add_node(tile.id)
            for neighbor in ((r + 1, c), (r, c + 1)):
                other = panel.get(neighbor)
                if other and _accessible(other):
                    graph.add_edge(tile.id, other.id)
    if len(panels) == 2:
        for position, tile in panels[0].items():
            if tile.kind == "working":
                other = panels[1].get(position)
                if other and other.kind == "working" and other.id == tile.id.removesuffix("G") + "U":
                    graph.add_edge(tile.id, other.id)
    return graph


def _routes(graph: nx.Graph, reception: bool) -> dict[str, list[str]]:
    paths = {}
    for exit_id in EXITS:
        # Entrances terminate a route; no route may pass through an entrance early.
        allowed = graph.copy()
        allowed.remove_nodes_from(EXITS)
        try:
            prefix = nx.shortest_path(allowed, "S", "R1") if reception else ["S"]
            allowed.add_node(exit_id)
            allowed.add_edges_from((exit_id, n) for n in graph[exit_id] if n in allowed)
            paths[exit_id] = prefix[:-1] + nx.shortest_path(allowed, prefix[-1], exit_id)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
    return paths


def _box(floor: int, row: int, col: int) -> tuple[int, int, int, int]:
    x = MARGIN + floor * (SIDE * CELL + GUTTER) + col * CELL
    y = TOP + row * CELL
    return x, y, x + CELL, y + CELL


def _size(n: int) -> tuple[int, int]:
    return n * SIDE * CELL + (n - 1) * GUTTER + MARGIN * 2, TOP + SIDE * CELL + 74


LEGENDS = {
    "floors": "GREEN: working elevator  |  PINK: out of service  |  PURPLE: stairs  |  G: ground end  |  U: level 1 end",
    "clearance": "BLUE: door width in cm  |  AMBER: ramp slope  |  Use the numeric limits in the question.",
    "reception": "R1: mandatory reception check-in  |  Gray-white cells are connected only across shared sides.",
}


def _render(panels: list[dict], mechanic: str, path: Path) -> None:
    image = Image.new("RGB", _size(len(panels)), "#FFFFFF")
    draw = ImageDraw.Draw(image)
    font = _load_font(21, monospace=True)
    tag_font = _load_font(19, monospace=True)
    for floor, panel in enumerate(panels):
        left, _, _, _ = _box(floor, 0, 0)
        title = ("GROUND FLOOR", "LEVEL 1")[floor] if mechanic == "floors" else "CLINIC ACCESS MAP"
        draw.text((left, 17), title, font=_load_font(27), fill="#172735")
        for r in range(SIDE):
            for c in range(SIDE):
                tile = panel.get((r, c))
                x, y, xx, yy = _box(floor, r, c)
                draw.rectangle((x, y, xx - 1, yy - 1), fill=PALETTE[tile.kind if tile else "wall"], outline="#62778C")
                if tile:
                    draw.text((x + CELL // 2, y + (26 if tile.tag else 41)), tile.id, font=font, fill="#102030", anchor="mm")
                    if tile.tag:
                        draw.text((x + CELL // 2, y + 60), tile.tag, font=tag_font, fill="#102030", anchor="mm")
    draw.text((MARGIN, TOP + SIDE * CELL + 19), LEGENDS[mechanic], font=_load_font(16), fill="#172735")
    image.save(path)


@lru_cache(maxsize=1024)
def _read_pixels(size: tuple[int, int], pixels: bytes, tag: bool) -> str:
    crop = Image.frombytes("L", size, pixels)
    chars = "0123456789:CM" if tag else "0123456789EGLJRSTU"
    result = pytesseract.image_to_string(crop, config=f"--psm 7 -c tessedit_char_whitelist={chars}")
    return "".join(result.split()).upper()


def _read_text(image: Image.Image, box: tuple[int, int, int, int], *, tag: bool = False) -> str:
    crop = ImageOps.autocontrast(image.crop(box).convert("L"))
    # Trim blank space around the glyphs before resizing and padding.
    ink = ImageOps.invert(crop).point(lambda value: 255 if value > 70 else 0)
    bounds = ink.getbbox()
    if bounds is None:
        return ""
    crop = crop.crop(bounds).resize((3 * (bounds[2] - bounds[0]), 3 * (bounds[3] - bounds[1])), Image.Resampling.BICUBIC)
    crop = ImageOps.expand(crop, border=12, fill=255)
    return _read_pixels(crop.size, crop.tobytes(), tag)


def _decode(image_path: Path, floor_count: int) -> list[dict[tuple[int, int], Tile]]:
    colors = {tuple(bytes.fromhex(value[1:])): kind for kind, value in PALETTE.items()}
    with Image.open(image_path) as source:
        img = source.convert("RGB")
    if img.size != _size(floor_count):
        raise ValueError("Unexpected map dimensions")
    panels = []
    ids = set()
    for floor in range(floor_count):
        panel = {}
        for row in range(SIDE):
            for col in range(SIDE):
                x, y, xx, yy = _box(floor, row, col)
                kind = colors.get(img.getpixel((x + 4, y + 4)))
                if kind is None:
                    raise ValueError(f"Unknown cell fill on floor {floor}, row {row}, column {col}")
                if kind == "wall":
                    continue
                tagged = kind in {"door", "ramp"}
                node = _read_text(img, (x + 3, y + (8 if tagged else 22), xx - 3, y + (43 if tagged else 60)))
                if not ID_PATTERN.fullmatch(node) or node in ids:
                    raise ValueError(f"Invalid or repeated OCR ID {node!r} at {(floor, row, col)}")
                ids.add(node)
                tag = _read_text(img, (x + 3, y + 44, xx - 3, yy - 4), tag=True) if tagged else ""
                panel[row, col] = Tile(node, kind, tag)
        panels.append(panel)
    return panels


PROMPTS = {
    "floors": "S is on Ground Floor and entrances are on Level 1. Only the working elevator permits vertical travel. Cross between the two visible ends of the same shaft and include both end IDs. An out-of-service elevator and stairs cannot be used to change floors.",
    "clearance": f"The wheelchair needs a door width of at least {MIN_WIDTH} cm and a ramp no steeper than 1:{MIN_RAMP_DENOM}. For a 1:n ramp, n must be at least {MIN_RAMP_DENOM}. Read and compare each numeric tag.",
    "reception": "Visit the visible reception tile R1 before reaching any entrance. A walk may revisit cells as needed. An entrance ends the walk.",
}
RULES = (
    "Move between cells sharing a side; no diagonal moves or wall crossings. "
    "List the exact ID of every visited tile in order, beginning at S. "
    'Return JSON only with "verdict" (E1, E2, Both, or Neither) and "route" '
    "(one walk to any reachable entrance, or [] if Neither)."
)


def _verdict(routes: dict) -> str:
    return "Both" if len(routes) == 2 else next(iter(routes), "Neither")


def _dump(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(path)


@click.group()
def challenge() -> None:
    """Run split-floor, numeric clearance and reception benchmarks."""


@challenge.command()
@click.option("--output-dir", type=Path, default=Path("output-challenges"))
def generate(output_dir: Path) -> None:
    """Generate five deterministic maps for each challenge and verify their pixels."""
    maps = output_dir / "images"
    maps.mkdir(parents=True, exist_ok=True)
    tasks = []
    for mechanic in TYPES:
        for index in range(5):
            task_id = f"{mechanic}_{index:02}"
            path = maps / f"{task_id}.png"
            panels = _layout(mechanic, index)
            _render(panels, mechanic, path)
            try:
                decoded = _decode(path, len(panels))
                for floor, (expected, actual) in enumerate(zip(panels, decoded)):
                    if expected != actual:
                        diff = next(pos for pos in sorted(expected.keys() | actual.keys()) if expected.get(pos) != actual.get(pos))
                        raise ValueError(f"Floor {floor}, cell {diff}: expected {expected.get(diff)!r}, read {actual.get(diff)!r}")
                graph = _graph(decoded)
            except (ValueError, TypeError) as exc:
                raise click.ClickException(f"{task_id}: {exc}") from exc
            routes = _routes(graph, mechanic == "reception")
            tasks.append({
                "id": task_id, "mechanic": mechanic,
                "image": f"images/{path.name}", "image_sha256": sha256_file(path),
                "pixel_sha256": sha256_pixels(path),
                "prompt": f"{PROMPTS[mechanic]} {RULES}",
                "verdict": _verdict(routes), "reference_routes": routes,
                "edges": sorted(sorted(edge) for edge in graph.edges),
            })
            click.echo(f"{task_id}: verified {sum(map(len, decoded))} tile IDs; verdict {_verdict(routes)}")
    _dump(output_dir / "tasks.json", tasks)


@challenge.command("generate-advanced")
@click.option("--output-dir", type=Path, default=Path("output-advanced"))
def generate_advanced(output_dir: Path) -> None:
    """Generate five maps for each of the four advanced challenge mechanics."""
    maps = output_dir / "images"
    maps.mkdir(parents=True, exist_ok=True)
    tasks = []
    for mechanic in advanced_challenges.TYPES:
        for index in range(5):
            task_id = f"{mechanic}_{index:02}"
            path = maps / f"{task_id}.png"
            try:
                image, prompt, routes, metadata = advanced_challenges.build_map(mechanic, index)
            except ValueError as exc:
                raise click.ClickException(f"{task_id}: {exc}") from exc
            image.save(path)
            tasks.append({
                "id": task_id, "mechanic": mechanic, "prompt": prompt,
                "image": f"images/{path.name}", "image_sha256": sha256_file(path),
                "pixel_sha256": sha256_pixels(path), "verdict": _verdict(routes),
                "reference_routes": routes, **metadata,
            })
            click.echo(f"{task_id}: verified; verdict {_verdict(routes)}")
    _dump(output_dir / "tasks.json", tasks)


@challenge.command("generate-tracing")
@click.option("--output-dir", type=Path, default=Path("output-tracing"))
def generate_tracing(output_dir: Path) -> None:
    """Generate and pixel-verify 15 serpentine and five wayfinding maps."""
    maps = output_dir / "images"
    maps.mkdir(parents=True, exist_ok=True)
    tasks = []
    for mechanic in tracing_challenges.TYPES:
        for index in range(15 if mechanic == "serpentine" else 5):
            task_id = f"{mechanic}_{index:02}"
            path = maps / f"{task_id}.png"
            try:
                image, task = tracing_challenges.build_map(mechanic, index)
            except ValueError as exc:
                raise click.ClickException(f"{task_id}: {exc}") from exc
            image.save(path)
            tasks.append({
                **task, "id": task_id, "mechanic": mechanic,
                "image": f"images/{path.name}", "image_sha256": sha256_file(path),
                "pixel_sha256": sha256_pixels(path),
            })
            click.echo(f"{task_id}: pixel trace verified")
    _dump(output_dir / "tasks.json", tasks)


def _grade(task: dict, response: str) -> dict:
    if task["mechanic"] in tracing_challenges.TYPES:
        return tracing_challenges.grade(task, response)
    parsed = parse_model_response(response)
    advanced = task["mechanic"] in advanced_challenges.TYPES
    pattern = re.compile(r"(?:S|E[12]|J\d+|EL\d+|R\d+)") if advanced else ID_PATTERN
    route = [node for node in parsed.route if pattern.fullmatch(node)]
    extras = [node for node in parsed.route if not pattern.fullmatch(node)]
    if advanced:
        walk_valid = advanced_challenges.valid_route(task, route)
    elif task["reference_routes"]:
        edges = {frozenset(edge) for edge in task["edges"]}
        walk_valid = (
            len(route) > 1 and route[0] == "S" and route[-1] in task["reference_routes"]
            and all(node not in EXITS for node in route[:-1])
            and all(frozenset(pair) in edges for pair in zip(route, route[1:]))
            and (task["mechanic"] != "reception" or "R1" in route[:-1])
        )
    else:
        walk_valid = not route
    return {
        "id": task["id"], "mechanic": task["mechanic"], "predicted_verdict": parsed.verdict,
        "predicted_route": parsed.route, "format_extras": extras,
        "verdict_correct": parsed.verdict == task["verdict"],
        "walk_valid": parsed.verdict is not None and walk_valid,
        "format_compliant": parsed.verdict is not None and not extras,
    }


@challenge.command("eval")
@click.option("--output-dir", type=Path, default=Path("output-challenges"))
@click.option("--model", required=True)
@click.option("--adapter", type=click.Choice(["openai", "gemini"]))
@click.option("--live", is_flag=True)
@click.option("--workers", type=click.IntRange(min=1), default=1)
def evaluate(output_dir: Path, model: str, adapter: str | None, live: bool, workers: int) -> None:
    """Grade recorded responses or call a live provider and save the responses."""
    if live and not adapter:
        raise click.UsageError("--live requires --adapter")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model):
        raise click.UsageError("Model needs a safe cache directory name")
    tasks = json.loads((output_dir / "tasks.json").read_text())
    client = build_adapter(adapter, model) if live else None

    def evaluate_task(task: dict) -> dict:
        image_path = output_dir / task["image"]
        digest = sha256_pixels(image_path)
        if digest != task["pixel_sha256"]:
            raise click.ClickException(f"The pixels of {task['id']} do not match the verified dataset")
        cache = output_dir / "runs" / model / f"{task['id']}.json"
        record = json.loads(cache.read_text()) if cache.is_file() else {}
        if record.get("pixel_sha256") != digest or record.get("prompt") != task["prompt"]:
            if client is None:
                raise click.ClickException(f"No matching cached response for {task['id']}")
            response, latency = client.predict(image_path, task["prompt"])
            record = {"raw_response": response, "latency_ms": latency, "pixel_sha256": digest, "prompt": task["prompt"]}
            _dump(cache, record)
        return _grade(task, record["raw_response"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        grades = list(pool.map(evaluate_task, tasks))
    metrics = {}
    for mechanic in dict.fromkeys(grade["mechanic"] for grade in grades):
        group = [grade for grade in grades if grade["mechanic"] == mechanic]
        metrics[mechanic] = {
            "tasks": len(group),
            **{key: sum(grade[key] for grade in group) for key in ("verdict_correct", "walk_valid", "format_compliant")},
            "strict_pass": sum(all(grade[k] for k in ("verdict_correct", "walk_valid", "format_compliant")) for grade in group),
        }
        for key in ("checkpoint_correct", "barrier_correct", "line_exits_correct", "line_barriers_correct", "line_count"):
            if key in group[0]:
                metrics[mechanic][key] = sum(grade[key] for grade in group)
        click.echo(f"{model} / {mechanic}: {metrics[mechanic]}")
    _dump(output_dir / "results" / f"{model}.json", {"model": model, "metrics": metrics, "grades": grades})
