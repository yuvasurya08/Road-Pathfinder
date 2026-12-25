import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx

from road_pathfinder.graph_loader import _parse_numeric, load_osmnx_city

try:
    from streamlit.testing.v1 import AppTest

    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "road_pathfinder" / "app.py")


class TestGraphLoaderHelpers(unittest.TestCase):
    def test_parse_numeric_handles_lists_strings_and_invalid_values(self) -> None:
        self.assertEqual(_parse_numeric([123.5, 99.0], 10.0), 123.5)
        self.assertEqual(_parse_numeric("42.0", 10.0), 42.0)
        self.assertEqual(_parse_numeric(-5.0, 10.0), 10.0)
        self.assertEqual(_parse_numeric(None, 10.0), 10.0)
        self.assertEqual(_parse_numeric("bad", 10.0), 10.0)

    def test_load_osmnx_city_falls_back_to_address_on_polygon_type_error(self) -> None:
        sample_nx = nx.MultiDiGraph()
        sample_nx.add_node(101, y=12.9352, x=77.6245)
        sample_nx.add_node(102, y=12.9362, x=77.6255)
        sample_nx.add_edge(101, 102, length=160.0, travel_time=12.0)

        fake_ox = SimpleNamespace(
            graph_from_place=lambda *args, **kwargs: (_ for _ in ()).throw(
                TypeError("No polygon found")
            ),
            graph_from_address=lambda *args, **kwargs: sample_nx,
            add_edge_speeds=lambda g: g,
            add_edge_travel_times=lambda g: g,
            save_graphml=lambda g, p: Path(p).write_text("cached", encoding="utf-8"),
            load_graphml=lambda p: sample_nx,
        )

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.dict("sys.modules", {"osmnx": fake_ox}),
        ):
            graph = load_osmnx_city("Koramangala, Bengaluru, India", cache_dir=tmpdir)
            self.assertEqual(len(graph.nodes), 2)
            self.assertEqual(graph.edge_count, 1)

    def test_load_osmnx_city_rejects_empty_place(self) -> None:
        with self.assertRaises(ValueError):
            load_osmnx_city("   ")


@unittest.skipUnless(HAS_STREAMLIT, "streamlit is required for UI integration tests")
class TestStreamlitApp(unittest.TestCase):
    def test_app_flows_without_exceptions(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        self.assertEqual(len(at.exception), 0)

        # Click "Randomize Route"
        at.sidebar.button[0].click().run()
        self.assertEqual(len(at.exception), 0)

        # Switch Optimization Objective to "time"
        at.sidebar.radio[0].set_value("time").run()
        self.assertEqual(len(at.exception), 0)

        # Switch Map Source to 36x36 synthetic city
        at.sidebar.selectbox[0].set_value("Synthetic Downtown (36x36 Offline)").run()
        self.assertEqual(len(at.exception), 0)

        # Click "Run Statistical Benchmark"
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertGreater(len(at.success), 0)


if __name__ == "__main__":
    unittest.main()
