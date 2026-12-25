import unittest
from pathlib import Path

from road_pathfinder.graph_loader import _parse_numeric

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
