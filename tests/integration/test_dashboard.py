"""Exercise all seven views using Streamlit's application test harness."""
from pathlib import Path
import json
import pytest
from streamlit.testing.v1 import AppTest

ENTRYPOINT = Path(__file__).resolve().parents[2] / "streamlit_app.py"
PAGES = ["overview", "dataset", "live classification", "classification", "prompts", "analytics", "benchmark"]


@pytest.mark.parametrize("view", PAGES)
def test_dashboard_views(view):
    """Load the requested route directly and check all seven navigation controls."""
    app = AppTest.from_file(ENTRYPOINT, default_timeout=30)
    app.query_params["view"] = view
    app.run()
    assert not app.exception
    assert len(app.sidebar.button) == 7


def test_navigation():
    """Confirm that the classification button opens the intended view."""
    app = AppTest.from_file(ENTRYPOINT, default_timeout=30).run()
    app.sidebar.button(key="esc_nav_classification").click().run()
    assert not app.exception
    assert app.title[0].value == "Classification"


def test_navigation_revision():
    """Advance the scroll marker only when the user requests navigation."""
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
    """Compare selected clips against all ten recorded prompt predictions."""
    from app.components import read_clip_prompt_predictions

    data = read_clip_prompt_predictions()
    assert data is not None, "Published prompt predictions are required"
    assert len(data) == 20000
    assert data.groupby("filename").strategy.nunique().eq(10).all()
    assert not data.duplicated(["filename", "strategy"]).any()

    app = AppTest.from_file(ENTRYPOINT, default_timeout=30)
    app.query_params["view"] = "classification"
    app.run()

    def figures():
        """Read the chart payloads rendered by the test application."""
        assert not app.exception
        return {fig["layout"]["title"]["text"]: fig
                for chart in app.get("plotly_chart")
                if (fig := json.loads(chart.proto.spec))["layout"].get("title", {}).get("text")}

    def check_clip(filename):
        """Compare the visible ranking and gain chart with the selected recording."""
        plots = figures()
        assert "Top-10 predictions" in plots
        gain = plots["Prompt gain — selected audio"]["data"][0]
        expected = data[data.filename.eq(filename)].sort_values(["top1_similarity", "strategy"])
        baseline = expected.loc[expected.strategy.eq("class_only"), "top1_similarity"].iloc[0]
        assert gain["text"] == [f"{v-baseline:+.3f}" for v in expected.top1_similarity]
        return plots["Top-10 predictions"]["data"], gain["text"]

    app.selectbox(key="classification_class").select("dog").run()
    first_file = app.selectbox(key="classification_file").value
    first = check_clip(first_file)

    app.selectbox(key="classification_class").select("vacuum_cleaner").run()
    app.selectbox(key="classification_file").select("1-100210-A-36.wav").run()
    second = check_clip("1-100210-A-36.wav")
    app.selectbox(key="classification_file").select("1-100210-B-36.wav").run()
    third = check_clip("1-100210-B-36.wav")
    assert first[0] != second[0] and first[1] != second[1]
    assert second[0] != third[0] and second[1] != third[1]
    assert not any("top1_accuracy_percent" in d.value.columns for d in app.dataframe)


def test_clip_prompt_gain_values():
    """Check baseline centering and reranking when similarities change."""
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


def test_clip_prompt_predictions_download_fallback(monkeypatch, tmp_path):
    """Verify recovery of the complete prompt matrix when the local file is absent."""
    from io import BytesIO
    from app import components
    import urllib.request

    payload = (components.TABLES / "clip_prompt_predictions.csv").read_bytes()
    components.read_clip_prompt_predictions.clear()
    monkeypatch.setattr(components, "TABLES", tmp_path)
    calls = []

    def download(url, timeout):
        """Serve the recorded prediction payload and track the requested address."""
        calls.append(url)
        return BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", download)
    try:
        data = components.read_clip_prompt_predictions()
        assert len(data) == 20000
        assert calls == [components.CLIP_PROMPT_URL]
        assert data.groupby("filename").strategy.nunique().eq(10).all()
    finally:
        components.read_clip_prompt_predictions.clear()
