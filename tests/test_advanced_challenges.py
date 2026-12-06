from src.advanced_challenges import build_map, valid_route


def task_for(mechanic, index):
    _, _, routes, metadata = build_map(mechanic, index)
    return {"mechanic": mechanic, "reference_routes": routes, **metadata}


def test_temporal_walk_uses_arrival_frame_instead_of_initial_frame():
    task = task_for("temporal", 0)
    assert valid_route(task, ["S", "J1", "E1"])
    assert valid_route(task, ["S", "J3", "E2"])
    assert not valid_route(task, ["S", "J2", "E2"])
    assert not valid_route(task, ["S", "S", "J1", "E1"])


def test_weighted_walk_must_be_optimal_and_respect_clearance():
    task = task_for("weighted", 0)
    assert task["optimal_cost"] == 26
    assert valid_route(task, ["S", "J3", "J8", "E1"])
    assert not valid_route(task, ["S", "J5", "J10", "E1"])  # 28 m is feasible but slower.
    assert not valid_route(task, ["S", "J1", "J6", "E1"])   # 80 cm clearance.
    assert not task_for("weighted", 4)["reference_routes"]


def test_overpass_crossing_is_not_a_transfer_point():
    task = task_for("overpass", 1)
    assert valid_route(task, ["S", "J2", "J3", "E1"])
    assert not valid_route(task, ["S", "J3", "E1"])


def test_rendered_kiosk_notice_disables_the_printed_elevator_route():
    task = task_for("kiosk", 1)
    assert "OUT OF SERVICE" in task["verified_note"]
    assert valid_route(task, ["S", "R2", "J2", "J1", "E1"])
    assert not valid_route(task, ["S", "EL1", "J1", "E1"])
