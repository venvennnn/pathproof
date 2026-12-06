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


def test_report_embeds_example_and_excludes_incomplete_tracing_scores(tmp_path):
    import base64

    from src.manifest import sha256_pixels
    from src.report_gen import _render_serpentine

    image = Image.new("RGB", (3, 2), "white")
    sample = tmp_path / "serpentine_00.png"
    image.save(sample)
    tasks = [{
        "id": f"serpentine_{index:02}", "mechanic": "serpentine", "image": sample.name,
        "pixel_sha256": sha256_pixels(sample), "expected_exit": "E2",
        "expected_checkpoints": ["blue", "orange"],
    } for index in range(2)]
    (tmp_path / "tasks.json").write_text(json.dumps(tasks))
    results = tmp_path / "results"
    results.mkdir()

    def score(name, n):
        (results / f"{name}.json").write_text(json.dumps({
            "model": name,
            "metrics": {"serpentine": {
                "tasks": n, "verdict_correct": n, "checkpoint_correct": 1, "strict_pass": 1,
            }},
            "grades": tasks[:n],
        }))

    score("partial-model", 1)
    score("complete-model", 2)
    rendered = _render_serpentine(tmp_path)
    assert "partial-model" not in rendered
    assert "complete-model" in rendered and "1/2 (50.0%)" in rendered
    assert base64.b64encode(sample.read_bytes()).decode() in rendered
