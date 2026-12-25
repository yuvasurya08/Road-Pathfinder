"""Road graph loaders for offline synthetic cities and cached OpenStreetMap networks."""

from __future__ import annotations

import math
import random
import re
from pathlib import Path

from road_pathfinder.heuristics import haversine_distance_m
from road_pathfinder.models import Node, RoadGraph

DEFAULT_CACHE_DIR = Path("data/graphs")


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _parse_numeric(value: object, default: float) -> float:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) and parsed > 0 else default


def generate_synthetic_city(
    name: str = "Synthetic Midtown",
    rows: int = 24,
    cols: int = 24,
    center_lat: float = 12.9352,
    center_lon: float = 77.6245,
    block_spacing_m: float = 180.0,
    seed: int = 42,
) -> RoadGraph:
    """Generate a realistic directed urban road network with WGS84 coordinates.

    Includes two-way streets, alternating one-way avenues, diagonal arterials with
    higher speed limits, and slight coordinate jitter while preserving Haversine
    admissibility (every edge's distance >= great-circle distance).
    """
    if rows < 2 or cols < 2:
        raise ValueError("Synthetic city grid must be at least 2x2")

    rng = random.Random(seed)
    meters_per_deg_lat = 111_320.0
    meters_per_deg_lon = 111_320.0 * math.cos(math.radians(center_lat))

    nodes: list[Node] = []
    node_lookup: dict[tuple[int, int], Node] = {}

    half_r = (rows - 1) / 2.0
    half_c = (cols - 1) / 2.0

    for r in range(rows):
        for c in range(cols):
            nid = r * cols + c
            y_m = (r - half_r) * block_spacing_m + rng.uniform(-18.0, 18.0)
            x_m = (c - half_c) * block_spacing_m + rng.uniform(-18.0, 18.0)
            lat = center_lat + y_m / meters_per_deg_lat
            lon = center_lon + x_m / meters_per_deg_lon
            node = Node(id=nid, lat=lat, lon=lon)
            nodes.append(node)
            node_lookup[(r, c)] = node

    directed_edges: list[tuple[int, int, float, float]] = []

    def add_road(u_node: Node, v_node: Node, speed_mps: float, two_way: bool) -> None:
        base_dist = haversine_distance_m(u_node.lat, u_node.lon, v_node.lat, v_node.lon)
        dist_uv = base_dist * rng.uniform(1.01, 1.12)
        directed_edges.append((u_node.id, v_node.id, dist_uv, dist_uv / speed_mps))
        if two_way:
            dist_vu = base_dist * rng.uniform(1.01, 1.12)
            directed_edges.append((v_node.id, u_node.id, dist_vu, dist_vu / speed_mps))

    for r in range(rows):
        is_arterial_row = r % 5 == 0
        for c in range(cols):
            is_arterial_col = c % 5 == 0
            u = node_lookup[(r, c)]

            # Horizontal street (r, c) <-> (r, c + 1)
            if c + 1 < cols:
                v = node_lookup[(r, c + 1)]
                speed = 16.5 if is_arterial_row else rng.uniform(8.0, 11.5)
                if is_arterial_row or rng.random() > 0.25:
                    add_road(u, v, speed, two_way=True)
                else:
                    # Alternating one-way side street
                    if r % 2 == 0:
                        add_road(u, v, speed, two_way=False)
                    else:
                        add_road(v, u, speed, two_way=False)

            # Vertical street (r, c) <-> (r + 1, c)
            if r + 1 < rows:
                v = node_lookup[(r + 1, c)]
                speed = 16.5 if is_arterial_col else rng.uniform(8.0, 11.5)
                if is_arterial_col or rng.random() > 0.25:
                    add_road(u, v, speed, two_way=True)
                else:
                    if c % 2 == 0:
                        add_road(u, v, speed, two_way=False)
                    else:
                        add_road(v, u, speed, two_way=False)

            # Diagonal arterial boulevards for non-grid shortcuts
            if r + 1 < rows and c + 1 < cols and (r == c or r + c == rows - 1):
                add_road(u, node_lookup[(r + 1, c + 1)], 19.5, two_way=True)

    return RoadGraph.from_edges(name=name, nodes=nodes, directed_edges=directed_edges)


def load_osmnx_city(
    place_name: str,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    fallback_radius_m: float = 2000.0,
) -> RoadGraph:
    """Download (or load from GraphML cache) a drivable OpenStreetMap city road graph."""
    clean_place = place_name.strip()
    if not clean_place:
        raise ValueError("Place name cannot be empty.")

    try:
        import osmnx as ox
    except ImportError as exc:
        raise ImportError(
            "osmnx is required to fetch live OpenStreetMap cities. "
            "Install dependencies via `pip install -e .`."
        ) from exc

    cache_path = Path(cache_dir) / f"{_slugify(clean_place)}.graphml"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        nx_graph = ox.load_graphml(cache_path)
    else:
        try:
            nx_graph = ox.graph_from_place(clean_place, network_type="drive", simplify=True)
        except TypeError:
            # Neighborhoods and landmarks often geocode to a Point rather than a Polygon.
            nx_graph = ox.graph_from_address(
                clean_place,
                dist=fallback_radius_m,
                network_type="drive",
                simplify=True,
            )
        nx_graph = ox.add_edge_speeds(nx_graph)
        nx_graph = ox.add_edge_travel_times(nx_graph)
        ox.save_graphml(nx_graph, cache_path)

    nodes: list[Node] = []
    for nid, data in nx_graph.nodes(data=True):
        nodes.append(Node(id=int(nid), lat=float(data["y"]), lon=float(data["x"])))

    if not nodes:
        raise ValueError(f"No drivable road nodes found for '{clean_place}'.")

    node_by_id = {n.id: n for n in nodes}
    directed_edges: list[tuple[int, int, float, float]] = []

    for u_raw, v_raw, data in nx_graph.edges(data=True):
        u_id, v_id = int(u_raw), int(v_raw)
        u_node, v_node = node_by_id[u_id], node_by_id[v_id]
        straight_m = haversine_distance_m(u_node.lat, u_node.lon, v_node.lat, v_node.lon)
        length_m = max(_parse_numeric(data.get("length"), straight_m), straight_m)
        travel_time_s = _parse_numeric(data.get("travel_time"), length_m / 11.1)
        directed_edges.append((u_id, v_id, length_m, travel_time_s))

    return RoadGraph.from_edges(name=clean_place, nodes=nodes, directed_edges=directed_edges)
