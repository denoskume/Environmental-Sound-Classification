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
    from app.components import read_clip_prompt_predictions
    app = AppTest.from_file(ENTRYPOINT, default_timeout=30)
    app.query_params["view"] = "classification"
    app.run()
    assert not app.exception
    figures = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    titles = [figure["layout"].get("title", {}).get("text") for figure in figures]
    assert "Top-10 predictions" in titles
    if read_clip_prompt_predictions() is not None:
        assert "Prompt gain — selected audio" in titles
        first = next(f for f in figures if f["layout"]["title"]["text"] == "Prompt gain — selected audio")
        app.selectbox(key="classification_class").select("dog").run()
        assert not app.exception
        figures = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
        second = next(f for f in figures if f["layout"]["title"]["text"] == "Prompt gain — selected audio")
        assert first["data"] != second["data"]
    else:
        assert any("Per-recording prompt results" in info.value for info in app.info)


def test_clip_prompt_gain_values():
    import pandas as pd
    from app import charts
    from esc.classification.prompts import PROMPT_TEMPLATES
    keys = list(PROMPT_TEMPLATES)
    data = pd.DataFrame({"strategy": keys, "top1_similarity": [.4, .45, .35, .41, .5, .42, .43, .44, .36, .46],
                         "predicted_class": ["dog"] * 10, "correct": [True] * 10})
    figure = charts.clip_prompt_gains(data)
    bars = figure.data[0]
    assert bars.orientation == "h"
    assert len(bars.y) == 10
    assert bars.y[-1] == "Audio Recording"
    assert float(bars.x[-1]) == pytest.approx(.10)
    assert float(bars.x[list(bars.y).index("Class Only (Baseline)")]) == pytest.approx(0)
    changed = data.copy()
    changed.loc[changed.strategy.eq("audio_recording"), "top1_similarity"] = .3
    assert list(charts.clip_prompt_gains(changed).data[0].y) != list(bars.y)
