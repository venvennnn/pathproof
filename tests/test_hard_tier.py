from src.generator import generate_suite
from src.schema import VariantType


def test_hard_tier_has_long_routes_and_distinct_decoy_wings():
    suite, tasks = generate_suite(42, 0, hard=True)
    assert suite.suite_id.startswith("hard_")
    assert set(tasks) == set(VariantType)
    for task in tasks.values():
        graph = task.graph
        assert (graph.grid_rows, graph.grid_cols) == (17, 17)
        degree = dict.fromkeys(graph.nodes, 0)
        for edge in graph.edges:
            degree[edge.u] += 1
            degree[edge.v] += 1
        assert sum(count == 1 for node, count in degree.items() if node.startswith("J")) >= 2
        for route in task.ground_truth.valid_shortest_paths.values():
            assert len(route) >= 9

    assert tasks[VariantType.BASELINE].ground_truth.reachable_verdict != tasks[VariantType.FLIP].ground_truth.reachable_verdict
    assert tasks[VariantType.NONE_REACHABLE].ground_truth.reachable_verdict.value == "Neither"
