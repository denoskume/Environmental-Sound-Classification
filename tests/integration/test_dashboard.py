"""Exercise all seven views using Streamlit's application test harness."""
from pathlib import Path
import json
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


def test_classification_prompt_ranking():
    app = AppTest.from_file(ENTRYPOINT, default_timeout=30)
    app.query_params["view"] = "classification"
    app.run()
    assert not app.exception
    figures = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    titles = [figure["layout"].get("title", {}).get("text") for figure in figures]
    assert "Top-10 predictions" in titles
    assert "Gain relative to class-only prompt" in titles
    assert not any("top1_accuracy_percent" in d.value.columns for d in app.dataframe)

    from app import charts
    from app.components import read_tables

    figure = charts.gains(read_tables()["prompts"])
    bars = figure.data[0]
    assert bars.orientation == "h"
    assert len(bars.y) == 10
    assert bars.y[-1] == "Audio Recording"
    assert float(bars.x[-1]) == pytest.approx(8.10)
    assert float(bars.x[0]) == pytest.approx(-1.20)
    assert float(bars.x[list(bars.y).index("Class Only (Baseline)")]) == pytest.approx(0)
