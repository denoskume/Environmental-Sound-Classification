"""Exercise all seven views using Streamlit's application test harness."""
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

ENTRYPOINT = Path(__file__).resolve().parents[2] / "streamlit_app.py"
PAGES = ["overview", "dataset", "live classification", "classification", "prompts", "analytics", "benchmark"]


@pytest.mark.parametrize("view", PAGES)
def test_dashboard_views(view):
    app = AppTest.from_file(ENTRYPOINT, default_timeout=30)
    app.query_params["view"] = view
    app.run()
    assert not app.exception
    assert len(app.sidebar.button) == 7


def test_navigation():
    app = AppTest.from_file(ENTRYPOINT, default_timeout=30).run()
    app.sidebar.button(key="esc_nav_classification").click().run()
    assert not app.exception
    assert app.title[0].value == "Classification"


def test_navigation_revision():
    app = AppTest.from_file(ENTRYPOINT, default_timeout=30).run()
    initial = app.session_state["esc_scroll_revision"]
    app.run()
    assert app.session_state["esc_scroll_revision"] == initial
    app.sidebar.button(key="esc_nav_analytics").click().run()
    assert app.session_state["esc_scroll_revision"] == initial + 1
    assert app.title[0].value == "Analytics"
    app.sidebar.button(key="esc_nav_analytics").click().run()
    assert app.session_state["esc_scroll_revision"] == initial + 2
    app.run()
    assert app.session_state["esc_scroll_revision"] == initial + 2
