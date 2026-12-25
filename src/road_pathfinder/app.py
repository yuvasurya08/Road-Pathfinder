"""Interactive Streamlit + PyDeck + Plotly Road Network Pathfinding Visualizer."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from road_pathfinder.algorithms import astar, bidirectional_astar, dijkstra
from road_pathfinder.benchmark import run_benchmark, sample_connected_pairs
from road_pathfinder.graph_loader import generate_synthetic_city, load_osmnx_city
from road_pathfinder.models import PathResult, RoadGraph, WeightMode

st.set_page_config(page_title="Road Pathfinding & Benchmark Visualizer", layout="wide")


@st.cache_resource
def get_synthetic_graph(label: str, size: int) -> RoadGraph:
    return generate_synthetic_city(name=label, rows=size, cols=size)


@st.cache_resource
def get_osm_graph(place: str) -> RoadGraph:
    return load_osmnx_city(place)


def _edge_segments_df(graph: RoadGraph, max_edges: int = 12_000) -> pd.DataFrame:
    rows = []
    for u, edges in graph.adj.items():
        u_node = graph.nodes[u]
        for edge in edges:
            v_node = graph.nodes[edge.target]
            rows.append(
                {
                    "path": [[u_node.lon, u_node.lat], [v_node.lon, v_node.lat]],
                }
            )
            if len(rows) >= max_edges:
                return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def _pick_distant_pair(graph: RoadGraph, seed: int) -> tuple[int, int]:
    ids = sorted(graph.nodes.keys())
    if len(ids) < 2:
        return ids[0], ids[0]
    if seed == 0:
        if astar(graph, ids[0], ids[-1]).found:
            return ids[0], ids[-1]
        pairs = sample_connected_pairs(graph, trials=1, seed=42)
        return pairs[0] if pairs else (ids[0], ids[-1])
    pairs = sample_connected_pairs(graph, trials=1, seed=seed)
    if pairs:
        return pairs[0]
    rng = random.Random(seed)
    src, dst = rng.sample(ids, 2)
    return src, dst


def _render_map(
    graph: RoadGraph,
    base_edges: pd.DataFrame,
    result: PathResult,
    source: int,
    target: int,
    progress_pct: int,
) -> pdk.Deck:
    layers: list[pdk.Layer] = [
        pdk.Layer(
            "PathLayer",
            data=base_edges,
            get_path="path",
            get_color=[110, 120, 135, 90],
            width_min_pixels=1,
        )
    ]

    fwd_limit = max(1, int(len(result.forward_visited) * (progress_pct / 100.0)))
    bwd_limit = max(0, int(len(result.backward_visited) * (progress_pct / 100.0)))

    fwd_pts = [
        {"lon": graph.nodes[nid].lon, "lat": graph.nodes[nid].lat}
        for nid in result.forward_visited[:fwd_limit]
    ]
    if fwd_pts:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=pd.DataFrame(fwd_pts),
                get_position="[lon, lat]",
                get_color=[56, 189, 248, 175],
                get_radius=18,
                radius_min_pixels=2,
            )
        )

    if bwd_limit > 0:
        bwd_pts = [
            {"lon": graph.nodes[nid].lon, "lat": graph.nodes[nid].lat}
            for nid in result.backward_visited[:bwd_limit]
        ]
        if bwd_pts:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=pd.DataFrame(bwd_pts),
                    get_position="[lon, lat]",
                    get_color=[249, 115, 22, 185],
                    get_radius=18,
                    radius_min_pixels=2,
                )
            )

    if result.found and progress_pct == 100 and len(result.path) >= 2:
        route_coords = [[graph.nodes[nid].lon, graph.nodes[nid].lat] for nid in result.path]
        layers.append(
            pdk.Layer(
                "PathLayer",
                data=pd.DataFrame([{"path": route_coords}]),
                get_path="path",
                get_color=[16, 185, 129, 255],
                width_min_pixels=4,
            )
        )

    endpoints = pd.DataFrame(
        [
            {
                "lon": graph.nodes[source].lon,
                "lat": graph.nodes[source].lat,
                "color": [34, 197, 94],
            },
            {
                "lon": graph.nodes[target].lon,
                "lat": graph.nodes[target].lat,
                "color": [239, 68, 68],
            },
        ]
    )
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=endpoints,
            get_position="[lon, lat]",
            get_color="color",
            get_radius=38,
            radius_min_pixels=6,
        )
    )

    center_lat = (graph.nodes[source].lat + graph.nodes[target].lat) / 2.0
    center_lon = (graph.nodes[source].lon + graph.nodes[target].lon) / 2.0

    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=center_lat,
            longitude=center_lon,
            zoom=13,
            pitch=0,
        ),
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
    )


def main() -> None:
    st.title("Road Network Pathfinding & Benchmark Visualizer")
    st.caption(
        "Side-by-side comparison of **Dijkstra**, **A\\***, and **Bidirectional A\\*** "
        "using from-scratch `heapq` priority queues and admissible Haversine heuristics."
    )

    with st.sidebar:
        st.header("Road Network")
        source_choice = st.selectbox(
            "Map Source",
            [
                "Synthetic Midtown (24x24 Offline)",
                "Synthetic Downtown (36x36 Offline)",
                "Live OpenStreetMap (OSMnx)",
            ],
        )

        if source_choice == "Synthetic Midtown (24x24 Offline)":
            graph = get_synthetic_graph("Synthetic Midtown", 24)
        elif source_choice == "Synthetic Downtown (36x36 Offline)":
            graph = get_synthetic_graph("Synthetic Downtown", 36)
        else:
            place = st.text_input("OSM Place Name", value="Koramangala, Bengaluru, India")
            try:
                with st.spinner("Loading road graph (cached locally after first download)..."):
                    graph = get_osm_graph(place)
            except (ImportError, OSError, TypeError, ValueError, RuntimeError) as exc:
                st.error(f"Could not load '{place}': {exc}")
                st.stop()

        weight_mode: WeightMode = st.radio(
            "Optimization Objective",
            options=["distance", "time"],
            format_func=lambda m: (
                "Shortest Distance (m)" if m == "distance" else "Fastest Time (s)"
            ),
        )

        st.header("Route Selection")
        node_ids = sorted(graph.nodes.keys())
        if (
            "active_graph" not in st.session_state
            or st.session_state["active_graph"] != graph.name
        ):
            st.session_state["active_graph"] = graph.name
            st.session_state["route_seed"] = 0
            init_src, init_dst = _pick_distant_pair(graph, 0)
            st.session_state["source_node"] = init_src
            st.session_state["target_node"] = init_dst

        if st.button("Randomize Route"):
            st.session_state["route_seed"] = st.session_state.get("route_seed", 0) + 1
            rand_src, rand_dst = _pick_distant_pair(graph, st.session_state["route_seed"])
            st.session_state["source_node"] = rand_src
            st.session_state["target_node"] = rand_dst

        source = st.selectbox("Source Node", node_ids, key="source_node")
        target = st.selectbox("Target Node", node_ids, key="target_node")

        progress_pct = st.slider("Frontier Expansion Step (%)", 5, 100, 100, step=5)
        track_mem = st.checkbox("Trace Python Memory (adds slight runtime overhead)", value=False)

    res_dijk = dijkstra(graph, source, target, weight_mode, track_memory=track_mem)
    res_astar = astar(graph, source, target, weight_mode, track_memory=track_mem)
    res_bidir = bidirectional_astar(graph, source, target, weight_mode, track_memory=track_mem)
    results = [res_dijk, res_astar, res_bidir]

    # Top KPI summary
    st.subheader(
        f"Single-Route Telemetry ({graph.name}: {len(graph.nodes)} nodes, "
        f"{graph.edge_count} edges)"
    )
    cols = st.columns(3)
    for col, res in zip(cols, results):
        saved_pct = (
            (1.0 - res.nodes_explored / res_dijk.nodes_explored) * 100.0
            if res_dijk.nodes_explored > 0
            else 0.0
        )
        delta_text = None if res.algorithm == "Dijkstra" else f"{-saved_pct:.1f}% vs Dijkstra"
        unit = "m" if weight_mode == "distance" else "s"
        cost_str = f"{res.total_cost:,.1f} {unit}" if res.found else "Unreachable"
        with col:
            st.markdown(f"#### {res.algorithm}")
            st.metric("Nodes Explored", f"{res.nodes_explored:,}", delta=delta_text)
            st.metric("Runtime", f"{res.runtime_ms:.2f} ms")
            st.caption(
                f"Optimal Cost: **{cost_str}** · Peak Frontier: **{res.peak_frontier_size:,}**"
            )

    # Side-by-side map views
    base_edges = _edge_segments_df(graph)
    map_tabs = st.tabs(
        ["Side-by-Side Maps", "Metrics Charts", "Multi-Trial Statistical Benchmark"]
    )

    with map_tabs[0]:
        mcols = st.columns(3)
        for mcol, res in zip(mcols, results):
            with mcol:
                st.caption(
                    f"**{res.algorithm}** (Blue = Forward, Orange = Backward, Green = Optimal)"
                )
                st.pydeck_chart(
                    _render_map(graph, base_edges, res, source, target, progress_pct)
                )

    with map_tabs[1]:
        chart_df = pd.DataFrame(
            [
                {
                    "Algorithm": r.algorithm,
                    "Nodes Explored": r.nodes_explored,
                    "Runtime (ms)": round(r.runtime_ms, 3),
                    "Peak Frontier": r.peak_frontier_size,
                }
                for r in results
            ]
        )
        c1, c2 = st.columns(2)
        with c1:
            fig_nodes = px.bar(
                chart_df,
                x="Algorithm",
                y="Nodes Explored",
                color="Algorithm",
                title="Search Space Explored",
            )
            st.plotly_chart(fig_nodes, width="stretch")
        with c2:
            fig_time = px.bar(
                chart_df,
                x="Algorithm",
                y="Runtime (ms)",
                color="Algorithm",
                title="Execution Time (ms)",
            )
            st.plotly_chart(fig_time, width="stretch")

    with map_tabs[2]:
        trials = st.slider("Number of Randomized Trials", 5, 50, 20)
        if st.button("Run Statistical Benchmark"):
            with st.spinner("Running benchmark trials and verifying cost optimality..."):
                report = run_benchmark(
                    graph,
                    trials=trials,
                    weight_mode=weight_mode,
                    track_memory=track_mem,
                )
            summary_df = pd.DataFrame(
                [
                    {
                        "Algorithm": s.algorithm,
                        "Avg Runtime (ms)": round(s.avg_runtime_ms, 3),
                        "Median Runtime (ms)": round(s.median_runtime_ms, 3),
                        "Avg Nodes Explored": round(s.avg_nodes_explored, 1),
                        "Avg Peak Frontier": round(s.avg_peak_frontier, 1),
                        "Nodes Saved vs Dijkstra (%)": round(s.node_reduction_pct, 1),
                        "Speedup": f"{s.speedup_vs_dijkstra:.2f}x",
                    }
                    for s in report.summaries
                ]
            )
            st.success(
                f"Completed {report.trials_completed} connected routes · "
                f"All paths exact optimal: **{report.all_costs_optimal}**"
            )
            st.dataframe(summary_df, width="stretch")


if __name__ == "__main__":
    main()
