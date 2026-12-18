# Real-Time Road Network Pathfinding & Benchmark Visualizer

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://yuvasurya08-road-pathfinder-srcroad-pathfinderapp-spvlvq.streamlit.app/)
[![CI](https://github.com/yuvasurya08/Road-Pathfinder/actions/workflows/ci.yml/badge.svg)](https://github.com/yuvasurya08/Road-Pathfinder/actions/workflows/ci.yml)

**Live Demo:** https://yuvasurya08-road-pathfinder-srcroad-pathfinderapp-spvlvq.streamlit.app/

An M.Sc. Computer Science portfolio project that implements **Dijkstra's Algorithm**, **A\* Search**, and **Bidirectional A\*** from scratch using binary min-heaps (`heapq`), executes them on real OpenStreetMap city road networks (or offline synthetic city grids), and visualizes frontier expansion and performance benchmarks interactively in **Streamlit**.

## Key Features

- **From-Scratch Algorithms (`heapq`):** Custom implementations of Dijkstra, A\*, and Bidirectional A\* over directed multigraphs (supporting one-way streets and parallel roads), verified against an independent reference oracle.
- **Mathematically Optimal Bidirectional A\*:** Uses a consistent average potential function $p_f(v) = \frac{h(v, t) - h(s, v)}{2}$ and reversed backward edges (`G_rev`) with a rigorous $\text{top}_f + \text{top}_b \ge \mu$ termination criterion so optimality is guaranteed on directed road graphs.
- **Admissible Spatial & Temporal Heuristics:**
  - **Distance mode:** Haversine great-circle distance (meters).
  - **Travel-time mode:** $\text{haversine}(u, t) / v_{\max}$, preserving admissibility when edge weights represent seconds.
- **Offline + Live OSMnx Support:** Ships with a deterministic synthetic city road-network generator (arterial avenues, diagonal boulevards, one-way streets) for instant offline demos/CI, plus `.graphml` caching for real cities via `osmnx`.
- **Interactive Visualizer & Benchmark Suite:** Side-by-side map layers (PyDeck), frontier animation slider, and statistical benchmarking (`runtime_ms`, `nodes_explored`, `peak_frontier_size`, `peak_memory_kb`, `path_cost`).

## Project Structure

```text
road-pathfinder/
├── .github/workflows/ci.yml        # Automated ruff + pytest CI
├── src/road_pathfinder/
│   ├── models.py                   # Node, Edge, RoadGraph, PathResult dataclasses
│   ├── heuristics.py               # Haversine distance & time-based heuristics
│   ├── algorithms.py               # Dijkstra, A*, Bidirectional A*
│   ├── graph_loader.py             # Synthetic city generator & OSMnx cache loader
│   ├── benchmark.py                # Multi-pair benchmark runner & CLI
│   └── app.py                      # Streamlit + PyDeck + Plotly visualizer
├── tests/
│   ├── test_heuristics.py
│   ├── test_algorithms.py
│   └── test_benchmark.py
├── pyproject.toml
└── README.md
```

## Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

# 2. Install package with dev dependencies
pip install -e ".[dev]"

# 3. Run unit tests
pytest -v

# 4. Run CLI benchmark (offline synthetic city or live OSMnx city)
pathfinder-bench --city "Synthetic Midtown" --trials 30
# Or with OpenStreetMap (requires network):
# pathfinder-bench --osm-place "Koramangala, Bengaluru, India" --trials 20

# 5. Launch the interactive Streamlit visualizer
streamlit run src/road_pathfinder/app.py
```

## Algorithm Comparison Summary

| Algorithm | Heuristic | Optimality | Typical Frontier Reduction |
| --- | --- | --- | --- |
| **Dijkstra** | $h(u) = 0$ | Exact | Baseline ($1\times$) |
| **A\*** | Haversine / $v_{\max}$ | Exact (admissible & consistent) | ~40%–75% fewer nodes |
| **Bidirectional A\*** | Consistent potential $p_f(u) = \frac{h(u,t)-h(s,u)}{2}$ | Exact on directed graphs | ~60%–85% fewer nodes |
