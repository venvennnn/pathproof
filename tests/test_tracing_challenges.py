import json

import pytest
from PIL import Image, ImageDraw

from src.tracing_challenges import DOTS, FLOOR, _pixel_walk, build_map, grade


def test_raster_trace_tracks_checkpoint_order_and_rejects_joined_corridors():
    image = Image.new("RGB", (30, 15), "black")
    draw = ImageDraw.Draw(image)
    draw.line(((2, 4), (27, 4)), fill=FLOOR)
    draw.line(((2, 10), (27, 10)), fill=FLOOR)
    draw.point((10, 4), fill=DOTS["blue"])
    draw.point((18, 4), fill=DOTS["red"])
    exits = {(27, 4): "E1", (27, 10): "E2"}
    assert _pixel_walk(image, (2, 4), exits) == ("E1", ["blue", "red"])
    draw.line(((12, 4), (12, 10)), fill=FLOOR)
    with pytest.raises(ValueError, match="2 exits"):
        _pixel_walk(image, (2, 4), exits)


def test_serpentine_grades_correct_exit_separately_from_checkpoint_order():
    _, task = build_map("serpentine", 0)
    task |= {"id": "serpentine_00", "mechanic": "serpentine"}
    response = {"exit": task["expected_exit"], "checkpoints": task["expected_checkpoints"][::-1]}
    graded = grade(task, json.dumps(response))
    assert graded["verdict_correct"] and graded["format_compliant"]
    assert not graded["checkpoint_correct"]


def test_wayfinding_counts_wrong_exits_and_barriers_independently():
    _, task = build_map("wayfinding", 0)
    task |= {"id": "wayfinding_00", "mechanic": "wayfinding"}
    response = {name: value.copy() for name, value in task["expected_lines"].items()}
    red = response["red"]
    red["exit"] = "E2" if red["exit"] == "E1" else "E1"
    response["blue"]["blocked"] = not response["blue"]["blocked"]
    graded = grade(task, json.dumps(response))
    assert graded["format_compliant"]
    assert graded["line_exits_correct"] == graded["line_barriers_correct"] == 6
