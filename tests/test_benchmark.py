import unittest

from road_pathfinder.benchmark import format_report, run_benchmark
from road_pathfinder.graph_loader import generate_synthetic_city


class TestBenchmark(unittest.TestCase):
    def test_benchmark_runs_and_verifies_optimality(self) -> None:
        graph = generate_synthetic_city(rows=12, cols=12, seed=42)
        report = run_benchmark(graph, trials=10, weight_mode="distance", seed=7)

        self.assertEqual(report.trials_completed, 10)
        self.assertTrue(report.all_costs_optimal)
        self.assertEqual(len(report.summaries), 3)

        by_name = {s.algorithm: s for s in report.summaries}
        self.assertGreater(by_name["A*"].node_reduction_pct, 0.0)
        self.assertGreater(by_name["Bidirectional A*"].node_reduction_pct, 0.0)

        formatted = format_report(report)
        self.assertIn("Bidirectional A*", formatted)


if __name__ == "__main__":
    unittest.main()
