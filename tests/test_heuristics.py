import unittest

from road_pathfinder.graph_loader import generate_synthetic_city
from road_pathfinder.heuristics import haversine_distance_m, make_heuristic


class TestHeuristics(unittest.TestCase):
    def test_haversine_zero_for_same_point(self) -> None:
        self.assertAlmostEqual(haversine_distance_m(12.97, 77.59, 12.97, 77.59), 0.0, places=6)

    def test_haversine_known_approx_distance(self) -> None:
        # ~1 degree of latitude is roughly 111.19 km
        dist = haversine_distance_m(0.0, 0.0, 1.0, 0.0)
        self.assertGreater(dist, 110_000.0)
        self.assertLess(dist, 112_500.0)

    def test_heuristics_admissible_on_synthetic_city(self) -> None:
        graph = generate_synthetic_city(rows=8, cols=8, seed=7)
        target = 63
        h_dist = make_heuristic(graph, target, weight_mode="distance")
        h_time = make_heuristic(graph, target, weight_mode="time")

        self.assertEqual(h_dist(target), 0.0)
        self.assertEqual(h_time(target), 0.0)
        # Triangle inequality / admissibility check across every edge
        for u, edges in graph.adj.items():
            for edge in edges:
                v = edge.target
                self.assertLessEqual(h_dist(u), edge.distance_m + h_dist(v) + 1e-9)
                self.assertLessEqual(h_time(u), edge.travel_time_s + h_time(v) + 1e-9)


if __name__ == "__main__":
    unittest.main()
