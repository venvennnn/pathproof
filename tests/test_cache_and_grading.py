import json

from PIL import Image

from src.generator import generate_suite
from src.grader import grade_response
from src.manifest import sha256_file, sha256_pixels
from src.schema import VariantType


def test_pixel_hash_ignores_png_compression(tmp_path):
    image = Image.new("RGB", (64, 48), (42, 110, 160))
    first, second = tmp_path / "fast.png", tmp_path / "small.png"
    image.save(first, compress_level=1)
    image.save(second, compress_level=9)
    assert sha256_file(first) != sha256_file(second)
    assert sha256_pixels(first) == sha256_pixels(second)
    image.putpixel((0, 0), (0, 0, 0))
    image.save(second)
    assert sha256_pixels(first) != sha256_pixels(second)


def test_extra_route_token_preserves_walk_validity():
    _, tasks = generate_suite(seed=42, suite_index=0)
    task = tasks[VariantType.BASELINE]
    verdict = task.ground_truth.reachable_verdict.value
    route = task.ground_truth.valid_shortest_paths[verdict].copy()
    route.insert(2, "RAMP")
    grade = grade_response(task, json.dumps({"verdict": verdict, "route": route}), "test")
    assert grade.route_walk_valid_strict and grade.route_walk_valid_lenient
    assert not grade.route_format_compliant
    assert grade.route_extra_tokens == ["RAMP"]
    assert not grade.route_strict_valid and not grade.right_answer_wrong_route


def test_correct_barrier_type_with_null_location_is_incomplete():
    _, tasks = generate_suite(seed=42, suite_index=0)
    task = tasks[VariantType.BASELINE]
    barrier = next(iter(task.ground_truth.blocking_barriers.values()))
    answer = {
        "verdict": task.ground_truth.reachable_verdict.value,
        "blocking_barrier": {"barrier_type": barrier.barrier_type, "location_id": None},
    }
    grade = grade_response(task, json.dumps(answer), "test")
    assert grade.blocking_barrier_type_correct
    assert grade.barrier_location_missing
    assert not grade.blocking_barrier_correct
