"""From-scratch priority-queue implementations of Dijkstra, A*, and Bidirectional A*."""

from __future__ import annotations

import heapq
import math
import time
import tracemalloc
from typing import Callable

from road_pathfinder.heuristics import make_heuristic
from road_pathfinder.models import Edge, PathResult, RoadGraph, WeightMode


def _validate_endpoints(graph: RoadGraph, source: int, target: int) -> None:
    if source not in graph.nodes:
        raise KeyError(f"Source node {source} not found in graph")
    if target not in graph.nodes:
        raise KeyError(f"Target node {target} not found in graph")


def _reconstruct_path(parent: dict[int, int], target: int) -> list[int]:
    path: list[int] = [target]
    curr = target
    while curr in parent:
        curr = parent[curr]
        path.append(curr)
    path.reverse()
    return path


def _reconstruct_bidirectional_path(
    parent_f: dict[int, int],
    parent_b: dict[int, int],
    meeting_node: int,
) -> list[int]:
    left = _reconstruct_path(parent_f, meeting_node)
    right: list[int] = []
    curr = meeting_node
    while curr in parent_b:
        curr = parent_b[curr]
        right.append(curr)
    return left + right


def _unidirectional_search(
    graph: RoadGraph,
    source: int,
    target: int,
    weight_mode: WeightMode,
    heuristic: Callable[[int], float] | None,
    algorithm_name: str,
    track_memory: bool,
) -> PathResult:
    _validate_endpoints(graph, source, target)

    if source == target:
        return PathResult(
            algorithm=algorithm_name,
            found=True,
            path=[source],
            total_cost=0.0,
            nodes_explored=1,
            peak_frontier_size=1,
            visited_order=[source],
            forward_visited=[source],
        )

    if track_memory:
        tracemalloc.start()
    start_ns = time.perf_counter_ns()

    g_score: dict[int, float] = {source: 0.0}
    parent: dict[int, int] = {}
    settled: set[int] = set()
    visited_order: list[int] = []

    h0 = heuristic(source) if heuristic is not None else 0.0
    counter = 0
    heap: list[tuple[float, int, int]] = [(h0, counter, source)]
    peak_frontier = 1

    found = False
    adj = graph.adj
    use_time = weight_mode == "time"

    while heap:
        if len(heap) > peak_frontier:
            peak_frontier = len(heap)

        _, _, u = heapq.heappop(heap)
        if u in settled:
            continue
        settled.add(u)
        visited_order.append(u)

        if u == target:
            found = True
            break

        g_u = g_score[u]
        for edge in adj.get(u, ()):
            v = edge.target
            if v in settled:
                continue
            w = edge.travel_time_s if use_time else edge.distance_m
            cand = g_u + w
            if cand < g_score.get(v, math.inf):
                g_score[v] = cand
                parent[v] = u
                counter += 1
                f_v = cand + (heuristic(v) if heuristic is not None else 0.0)
                heapq.heappush(heap, (f_v, counter, v))

    runtime_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    peak_mem_kb = 0.0
    if track_memory:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_kb = peak_bytes / 1024.0

    if not found:
        return PathResult(
            algorithm=algorithm_name,
            found=False,
            nodes_explored=len(visited_order),
            peak_frontier_size=peak_frontier,
            runtime_ms=runtime_ms,
            peak_memory_kb=peak_mem_kb,
            visited_order=visited_order,
            forward_visited=visited_order,
        )

    return PathResult(
        algorithm=algorithm_name,
        found=True,
        path=_reconstruct_path(parent, target),
        total_cost=g_score[target],
        nodes_explored=len(visited_order),
        peak_frontier_size=peak_frontier,
        runtime_ms=runtime_ms,
        peak_memory_kb=peak_mem_kb,
        visited_order=visited_order,
        forward_visited=visited_order,
    )


def dijkstra(
    graph: RoadGraph,
    source: int,
    target: int,
    weight_mode: WeightMode = "distance",
    track_memory: bool = False,
) -> PathResult:
    """Compute shortest path using Dijkstra's algorithm."""
    return _unidirectional_search(
        graph=graph,
        source=source,
        target=target,
        weight_mode=weight_mode,
        heuristic=None,
        algorithm_name="Dijkstra",
        track_memory=track_memory,
    )


def astar(
    graph: RoadGraph,
    source: int,
    target: int,
    weight_mode: WeightMode = "distance",
    track_memory: bool = False,
) -> PathResult:
    """Compute shortest path using A* with an admissible Haversine heuristic."""
    heuristic = make_heuristic(graph, target, weight_mode)
    return _unidirectional_search(
        graph=graph,
        source=source,
        target=target,
        weight_mode=weight_mode,
        heuristic=heuristic,
        algorithm_name="A*",
        track_memory=track_memory,
    )


def bidirectional_astar(
    graph: RoadGraph,
    source: int,
    target: int,
    weight_mode: WeightMode = "distance",
    track_memory: bool = False,
) -> PathResult:
    """Compute optimal shortest path on a directed graph via Bidirectional A*.

    Uses the symmetric consistent potential p_f(u) = (h(u, target) - h(source, u)) / 2
    with p_b(u) = -p_f(u) over reversed backward edges. Because reduced edge costs are
    non-negative and identical in both directions, stopping when
    top_f + top_b >= best_cost guarantees exact optimality.
    """
    _validate_endpoints(graph, source, target)

    if source == target:
        return PathResult(
            algorithm="Bidirectional A*",
            found=True,
            path=[source],
            total_cost=0.0,
            nodes_explored=1,
            peak_frontier_size=1,
            visited_order=[source],
            forward_visited=[source],
        )

    h_to_target = make_heuristic(graph, target, weight_mode)
    h_from_source = make_heuristic(graph, source, weight_mode)
    potential_cache: dict[int, float] = {}

    def potential_f(u: int) -> float:
        val = potential_cache.get(u)
        if val is None:
            val = 0.5 * (h_to_target(u) - h_from_source(u))
            potential_cache[u] = val
        return val

    if track_memory:
        tracemalloc.start()
    start_ns = time.perf_counter_ns()

    g_f: dict[int, float] = {source: 0.0}
    g_b: dict[int, float] = {target: 0.0}
    parent_f: dict[int, int] = {}
    parent_b: dict[int, int] = {}
    settled_f: set[int] = set()
    settled_b: set[int] = set()

    visited_order: list[int] = []
    forward_visited: list[int] = []
    backward_visited: list[int] = []

    counter = 0
    heap_f: list[tuple[float, int, int]] = [(potential_f(source), counter, source)]
    counter += 1
    heap_b: list[tuple[float, int, int]] = [(-potential_f(target), counter, target)]
    peak_frontier = 2

    best_cost = math.inf
    meeting_node: int | None = None
    use_time = weight_mode == "time"

    def expand_step(
        heap: list[tuple[float, int, int]],
        adj_map: dict[int, list[Edge]],
        g_own: dict[int, float],
        g_other: dict[int, float],
        parent_own: dict[int, int],
        settled_own: set[int],
        dir_visited: list[int],
        pot_sign: float,
    ) -> None:
        nonlocal counter, best_cost, meeting_node
        _, _, u = heapq.heappop(heap)
        if u in settled_own:
            return
        settled_own.add(u)
        visited_order.append(u)
        dir_visited.append(u)

        g_u = g_own[u]
        if u in g_other and g_u + g_other[u] < best_cost:
            best_cost = g_u + g_other[u]
            meeting_node = u

        for edge in adj_map.get(u, ()):
            v = edge.target
            if v in settled_own:
                continue
            w = edge.travel_time_s if use_time else edge.distance_m
            cand = g_u + w
            if cand < g_own.get(v, math.inf):
                g_own[v] = cand
                parent_own[v] = u
                counter += 1
                heapq.heappush(heap, (cand + pot_sign * potential_f(v), counter, v))
                if v in g_other and cand + g_other[v] < best_cost:
                    best_cost = cand + g_other[v]
                    meeting_node = v

    while heap_f and heap_b:
        while heap_f and heap_f[0][2] in settled_f:
            heapq.heappop(heap_f)
        while heap_b and heap_b[0][2] in settled_b:
            heapq.heappop(heap_b)

        if not heap_f or not heap_b:
            break

        frontier_now = len(heap_f) + len(heap_b)
        if frontier_now > peak_frontier:
            peak_frontier = frontier_now

        if heap_f[0][0] + heap_b[0][0] >= best_cost:
            break

        if len(heap_f) <= len(heap_b):
            expand_step(
                heap_f, graph.adj, g_f, g_b, parent_f, settled_f, forward_visited, 1.0
            )
        else:
            expand_step(
                heap_b, graph.rev_adj, g_b, g_f, parent_b, settled_b, backward_visited, -1.0
            )

    runtime_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    peak_mem_kb = 0.0
    if track_memory:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_kb = peak_bytes / 1024.0

    if meeting_node is None:
        return PathResult(
            algorithm="Bidirectional A*",
            found=False,
            nodes_explored=len(visited_order),
            peak_frontier_size=peak_frontier,
            runtime_ms=runtime_ms,
            peak_memory_kb=peak_mem_kb,
            visited_order=visited_order,
            forward_visited=forward_visited,
            backward_visited=backward_visited,
        )

    return PathResult(
        algorithm="Bidirectional A*",
        found=True,
        path=_reconstruct_bidirectional_path(parent_f, parent_b, meeting_node),
        total_cost=best_cost,
        nodes_explored=len(visited_order),
        peak_frontier_size=peak_frontier,
        runtime_ms=runtime_ms,
        peak_memory_kb=peak_mem_kb,
        visited_order=visited_order,
        forward_visited=forward_visited,
        backward_visited=backward_visited,
    )
