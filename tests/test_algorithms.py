import itertools
import math
import random
import unittest

from road_pathfinder.algorithms import astar, bidirectional_astar, dijkstra
from road_pathfinder.graph_loader import generate_synthetic_city
from road_pathfinder.models import Node, RoadGraph, WeightMode


def _path_cost(graph: RoadGraph, path: list[int], mode: WeightMode) -> float:
    total = 0.0
    for u, v in itertools.pairwise(path):
        candidates = [e.weight(mode) for e in graph.adj[u] if e.target == v]
        if not candidates:
            raise AssertionError(f"Missing directed edge {u} -> {v} in reconstructed path")
        total += min(candidates)
    return total


class TestAlgorithms(unittest.TestCase):
    def test_source_equals_target(self) -> None:
        graph = generate_synthetic_city(rows=4, cols=4)
        for fn in (dijkstra, astar, bidirectional_astar):
            res = fn(graph, 5, 5)
            self.assertTrue(res.found)
            self.assertEqual(res.path, [5])
            self.assertEqual(res.total_cost, 0.0)

    def test_respects_one_way_directed_edges(self) -> None:
        nodes = [
            Node(0, 12.900, 77.600),
            Node(1, 12.901, 77.600),
            Node(2, 12.902, 77.600),
        ]
        # Strictly one-way: 0 -> 1 -> 2
        graph = RoadGraph.from_edges(
            name="OneWay",
            nodes=nodes,
            directed_edges=[
                (0, 1, 120.0, 10.0),
                (1, 2, 120.0, 10.0),
            ],
        )
        for fn in (dijkstra, astar, bidirectional_astar):
            fwd = fn(graph, 0, 2)
            self.assertTrue(fwd.found)
            self.assertEqual(fwd.path, [0, 1, 2])
            self.assertAlmostEqual(fwd.total_cost, 240.0)

            rev = fn(graph, 2, 0)
            self.assertFalse(rev.found)
            self.assertEqual(rev.path, [])
            self.assertTrue(math.isinf(rev.total_cost))

    def test_parallel_multigraph_edges_distance_vs_time(self) -> None:
        nodes = [
            Node(0, 12.900, 77.600),
            Node(1, 12.910, 77.600),
        ]
        # Edge A: shorter distance (1200m) but slow congestion (120s)
        # Edge B: longer bypass (1800m) but fast expressway (60s)
        graph = RoadGraph.from_edges(
            name="ParallelRoads",
            nodes=nodes,
            directed_edges=[
                (0, 1, 1200.0, 120.0),
                (0, 1, 1800.0, 60.0),
            ],
        )
        for fn in (dijkstra, astar, bidirectional_astar):
            dist_res = fn(graph, 0, 1, "distance")
            time_res = fn(graph, 0, 1, "time")
            self.assertAlmostEqual(dist_res.total_cost, 1200.0)
            self.assertAlmostEqual(time_res.total_cost, 60.0)

    def test_all_algorithms_match_optimal_cost_on_random_city_routes(self) -> None:
        graph = generate_synthetic_city(rows=18, cols=18, seed=123)
        rng = random.Random(99)
        node_ids = list(graph.nodes.keys())

        dijk_nodes = 0
        astar_nodes = 0
        bidir_nodes = 0

        for mode in ("distance", "time"):
            for _ in range(20):
                src, dst = rng.sample(node_ids, 2)
                r_dijk = dijkstra(graph, src, dst, mode)
                r_astar = astar(graph, src, dst, mode)
                r_bidir = bidirectional_astar(graph, src, dst, mode)

                self.assertEqual(r_dijk.found, r_astar.found)
                self.assertEqual(r_dijk.found, r_bidir.found)

                if r_dijk.found:
                    for res in (r_dijk, r_astar, r_bidir):
                        self.assertEqual(res.path[0], src)
                        self.assertEqual(res.path[-1], dst)
                        self.assertAlmostEqual(
                            res.total_cost,
                            _path_cost(graph, res.path, mode),
                            places=6,
                        )
                    self.assertAlmostEqual(r_astar.total_cost, r_dijk.total_cost, places=6)
                    self.assertAlmostEqual(r_bidir.total_cost, r_dijk.total_cost, places=6)

                    dijk_nodes += r_dijk.nodes_explored
                    astar_nodes += r_astar.nodes_explored
                    bidir_nodes += r_bidir.nodes_explored

        self.assertLess(astar_nodes, dijk_nodes)
        self.assertLess(bidir_nodes, dijk_nodes)

    def test_memory_tracking_reports_positive_usage(self) -> None:
        graph = generate_synthetic_city(rows=10, cols=10, seed=5)
        for fn in (dijkstra, astar, bidirectional_astar):
            res = fn(graph, 0, 99, "distance", track_memory=True)
            self.assertTrue(res.found)
            self.assertGreater(res.peak_memory_kb, 0.0)


if __name__ == "__main__":
    unittest.main()
