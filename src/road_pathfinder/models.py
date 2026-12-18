"""Core data models for directed road networks and search results."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

WeightMode = Literal["distance", "time"]


@dataclass(frozen=True, slots=True)
class Node:
    """Geographic intersection node in a road network."""

    id: int
    lat: float
    lon: float


@dataclass(frozen=True, slots=True)
class Edge:
    """Directed road segment connecting to a target node."""

    target: int
    distance_m: float
    travel_time_s: float

    def weight(self, mode: WeightMode) -> float:
        if mode == "distance":
            return self.distance_m
        if mode == "time":
            return self.travel_time_s
        raise ValueError(f"Unsupported weight mode: {mode!r}")


@dataclass(slots=True)
class RoadGraph:
    """Directed road graph with forward and reversed adjacency lists."""

    name: str
    nodes: dict[int, Node]
    adj: dict[int, list[Edge]]
    rev_adj: dict[int, list[Edge]]
    max_speed_mps: float = 35.0
    edge_count: int = 0

    @classmethod
    def from_edges(
        cls,
        name: str,
        nodes: Iterable[Node],
        directed_edges: Iterable[tuple[int, int, float, float]],
    ) -> RoadGraph:
        """Build a RoadGraph from nodes and (u, v, distance_m, travel_time_s) tuples."""
        node_map: dict[int, Node] = {n.id: n for n in nodes}
        adj: dict[int, list[Edge]] = {nid: [] for nid in node_map}
        rev_adj: dict[int, list[Edge]] = {nid: [] for nid in node_map}

        max_speed = 1.0
        count = 0
        for u, v, distance_m, travel_time_s in directed_edges:
            if distance_m < 0 or travel_time_s < 0:
                raise ValueError("Road edge weights must be non-negative")
            if u not in node_map or v not in node_map:
                raise KeyError(f"Edge ({u}, {v}) references unknown node")
            adj[u].append(Edge(target=v, distance_m=distance_m, travel_time_s=travel_time_s))
            rev_adj[v].append(Edge(target=u, distance_m=distance_m, travel_time_s=travel_time_s))
            if travel_time_s > 0:
                max_speed = max(max_speed, distance_m / travel_time_s)
            count += 1

        return cls(
            name=name,
            nodes=node_map,
            adj=adj,
            rev_adj=rev_adj,
            max_speed_mps=max_speed,
            edge_count=count,
        )


@dataclass(slots=True)
class PathResult:
    """Output and performance telemetry from a pathfinding run."""

    algorithm: str
    found: bool
    path: list[int] = field(default_factory=list)
    total_cost: float = math.inf
    nodes_explored: int = 0
    peak_frontier_size: int = 0
    runtime_ms: float = 0.0
    peak_memory_kb: float = 0.0
    visited_order: list[int] = field(default_factory=list)
    forward_visited: list[int] = field(default_factory=list)
    backward_visited: list[int] = field(default_factory=list)
