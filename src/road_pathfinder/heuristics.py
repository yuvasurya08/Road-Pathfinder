"""Admissible spatial and temporal heuristics for road network search."""

from __future__ import annotations

import math
from collections.abc import Callable

from road_pathfinder.models import RoadGraph, WeightMode

EARTH_RADIUS_M = 6_371_000.0


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi * 0.5) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda * 0.5) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_M * c


def make_heuristic(
    graph: RoadGraph,
    target: int,
    weight_mode: WeightMode = "distance",
) -> Callable[[int], float]:
    """Return an admissible and consistent heuristic function h(u) -> cost to target.

    For distance mode, great-circle Haversine distance is a lower bound on any road path.
    For time mode, dividing Haversine distance by the graph's maximum edge speed preserves
    admissibility and the triangle inequality.
    """
    if target not in graph.nodes:
        raise KeyError(f"Target node {target} not in graph")
    if weight_mode not in ("distance", "time"):
        raise ValueError(f"Unsupported weight mode: {weight_mode!r}")

    target_node = graph.nodes[target]
    t_lat, t_lon = target_node.lat, target_node.lon
    scale = 1.0 if weight_mode == "distance" else (1.0 / graph.max_speed_mps)
    nodes = graph.nodes
    cache: dict[int, float] = {}

    def heuristic(node_id: int) -> float:
        cached = cache.get(node_id)
        if cached is not None:
            return cached
        node = nodes[node_id]
        val = haversine_distance_m(node.lat, node.lon, t_lat, t_lon) * scale
        cache[node_id] = val
        return val

    return heuristic
