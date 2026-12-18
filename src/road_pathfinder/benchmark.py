"""Multi-trial benchmarking suite and CLI for pathfinding algorithms."""

from __future__ import annotations

import argparse
import math
import random
import statistics
from collections.abc import Callable
from dataclasses import dataclass

from road_pathfinder.algorithms import astar, bidirectional_astar, dijkstra
from road_pathfinder.graph_loader import generate_synthetic_city, load_osmnx_city
from road_pathfinder.models import PathResult, RoadGraph, WeightMode

AlgorithmFn = Callable[[RoadGraph, int, int, WeightMode, bool], PathResult]


@dataclass(frozen=True, slots=True)
class AlgorithmSummary:
    algorithm: str
    trials: int
    avg_runtime_ms: float
    median_runtime_ms: float
    avg_nodes_explored: float
    avg_peak_frontier: float
    avg_memory_kb: float
    node_reduction_pct: float
    speedup_vs_dijkstra: float


@dataclass(slots=True)
class BenchmarkReport:
    graph_name: str
    node_count: int
    edge_count: int
    weight_mode: WeightMode
    trials_completed: int
    summaries: list[AlgorithmSummary]
    all_costs_optimal: bool


def sample_connected_pairs(
    graph: RoadGraph,
    trials: int,
    seed: int = 42,
) -> list[tuple[int, int]]:
    """Sample distinct (source, target) pairs that have a valid directed path."""
    rng = random.Random(seed)
    node_ids = list(graph.nodes.keys())
    if len(node_ids) < 2:
        raise ValueError("Graph must contain at least 2 nodes")

    pairs: list[tuple[int, int]] = []
    attempts = 0
    max_attempts = max(trials * 10, 50)

    while len(pairs) < trials and attempts < max_attempts:
        attempts += 1
        src, dst = rng.sample(node_ids, 2)
        probe = astar(graph, src, dst)
        if probe.found and len(probe.path) >= 4:
            pairs.append((src, dst))

    return pairs


def run_benchmark(
    graph: RoadGraph,
    trials: int = 25,
    weight_mode: WeightMode = "distance",
    seed: int = 42,
    track_memory: bool = False,
) -> BenchmarkReport:
    """Benchmark Dijkstra, A*, and Bidirectional A* across randomized route pairs."""
    pairs = sample_connected_pairs(graph, trials=trials, seed=seed)
    if not pairs:
        raise RuntimeError("Could not find connected source/target pairs in graph")

    runners: list[tuple[str, AlgorithmFn]] = [
        ("Dijkstra", dijkstra),
        ("A*", astar),
        ("Bidirectional A*", bidirectional_astar),
    ]
    results_by_algo: dict[str, list[PathResult]] = {name: [] for name, _ in runners}
    all_optimal = True

    for src, dst in pairs:
        baseline_cost = math.inf
        for name, fn in runners:
            res = fn(graph, src, dst, weight_mode, track_memory)
            results_by_algo[name].append(res)
            if name == "Dijkstra":
                baseline_cost = res.total_cost
            elif not res.found or abs(res.total_cost - baseline_cost) > 1e-5:
                all_optimal = False

    dijk_runs = results_by_algo["Dijkstra"]
    dijk_avg_nodes = statistics.mean(r.nodes_explored for r in dijk_runs)
    dijk_avg_ms = statistics.mean(r.runtime_ms for r in dijk_runs)

    summaries: list[AlgorithmSummary] = []
    for name, _ in runners:
        runs = results_by_algo[name]
        avg_ms = statistics.mean(r.runtime_ms for r in runs)
        med_ms = statistics.median(r.runtime_ms for r in runs)
        avg_nodes = statistics.mean(r.nodes_explored for r in runs)
        avg_frontier = statistics.mean(r.peak_frontier_size for r in runs)
        avg_mem = statistics.mean(r.peak_memory_kb for r in runs)
        node_red = (1.0 - avg_nodes / dijk_avg_nodes) * 100.0 if dijk_avg_nodes > 0 else 0.0
        speedup = dijk_avg_ms / avg_ms if avg_ms > 0 else 1.0

        summaries.append(
            AlgorithmSummary(
                algorithm=name,
                trials=len(runs),
                avg_runtime_ms=avg_ms,
                median_runtime_ms=med_ms,
                avg_nodes_explored=avg_nodes,
                avg_peak_frontier=avg_frontier,
                avg_memory_kb=avg_mem,
                node_reduction_pct=node_red,
                speedup_vs_dijkstra=speedup,
            )
        )

    return BenchmarkReport(
        graph_name=graph.name,
        node_count=len(graph.nodes),
        edge_count=graph.edge_count,
        weight_mode=weight_mode,
        trials_completed=len(pairs),
        summaries=summaries,
        all_costs_optimal=all_optimal,
    )


def format_report(report: BenchmarkReport) -> str:
    lines = [
        (
            f"Benchmark: {report.graph_name} "
            f"({report.node_count} nodes, {report.edge_count} edges, mode={report.weight_mode})"
        ),
        f"Trials: {report.trials_completed} | All optimal: {report.all_costs_optimal}",
        "-" * 88,
        (
            f"{'Algorithm':<18} {'Avg ms':>9} {'Med ms':>9} {'Avg Nodes':>11} "
            f"{'Frontier':>10} {'Saved %':>9} {'Speedup':>9}"
        ),
        "-" * 88,
    ]
    for s in report.summaries:
        lines.append(
            f"{s.algorithm:<18} {s.avg_runtime_ms:>9.3f} {s.median_runtime_ms:>9.3f} "
            f"{s.avg_nodes_explored:>11.1f} {s.avg_peak_frontier:>10.1f} "
            f"{s.node_reduction_pct:>8.1f}% {s.speedup_vs_dijkstra:>8.2f}x"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Dijkstra, A*, and Bidirectional A* on road networks."
    )
    parser.add_argument("--city", default="Synthetic Midtown", help="Synthetic city label")
    parser.add_argument("--grid-size", type=int, default=24, help="Synthetic grid N x N")
    parser.add_argument("--osm-place", default=None, help="OpenStreetMap place name via osmnx")
    parser.add_argument("--trials", type=int, default=25, help="Number of random route trials")
    parser.add_argument("--mode", choices=["distance", "time"], default="distance")
    parser.add_argument("--memory", action="store_true", help="Measure peak traced memory")
    args = parser.parse_args()

    if args.osm_place:
        graph = load_osmnx_city(args.osm_place)
    else:
        graph = generate_synthetic_city(name=args.city, rows=args.grid_size, cols=args.grid_size)

    report = run_benchmark(
        graph,
        trials=args.trials,
        weight_mode=args.mode,
        track_memory=args.memory,
    )
    print(format_report(report))


if __name__ == "__main__":
    main()
