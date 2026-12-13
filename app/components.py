"""Shared dashboard components and recorded data access."""
from html import escape
from pathlib import Path
import json

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reference" / "tables"
RUN_REVIEW = ROOT / "reference" / "validation" / "cached_run.json"


@st.cache_data(show_spinner=False)
def read_tables():
    """Load the recorded evaluation tables without model inference."""
    names = {
        "prompts": "prompt_accuracy_results",
        "predictions": "predictions_best_prompt",
        "classes": "classwise_accuracy",
        "topk": "topk_accuracy",
        "audioset": "audioset_all50_metadata_vs_esc50_accuracy",
        "correlation": "audioset_all50_correlation_summary",
        "preview": "esc50_metadata_preview",
    }
    return {key: pd.read_csv(TABLES / f"{name}.csv") for key, name in names.items()}


def read_review():
    """Read the measured cached-run comparison metadata."""
    return json.loads(RUN_REVIEW.read_text(encoding="utf-8"))


def cards(items):
    """Render a compact set of key metrics with consistent styling."""
    body = "".join(
        '<div class="esc-kpi"><div class="esc-kpi-label">' + escape(str(label))
        + '</div><div class="esc-kpi-value">' + escape(str(value))
        + '</div><small>' + escape(str(note)) + '</small></div>'
        for label, value, note in items
    )
    st.html('<div class="esc-kpi-grid">' + body + '</div>')


def page_title(title):
    """Display the current dashboard heading."""
    st.title(title)


def table(df, *, height=340, key=None):
    """Render a scrollable scientific table."""
    st.dataframe(df, hide_index=True, width="stretch", height=height, key=key)


def download_table(df, name, key):
    """Offer the displayed measurements as CSV."""
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name=name, mime="text/csv", key=key)


def fmt_label(value):
    """Convert a sound identifier to a readable class name."""
    return str(value).replace("_", " ").title()


def audio_sample(filename, key):
    """Render audio playback and signal review with dataset attribution."""
    from app.audio import render_clip
    render_clip(filename, key)
    st.caption("Audio source: [ESC-50](https://github.com/karoldvl/ESC-50) · "
               "[Recording attribution](https://github.com/karoldvl/ESC-50/blob/master/meta/esc50.csv).")


@st.cache_data(show_spinner=False)
def read_audio_projection() -> tuple[pd.DataFrame, list[float]]:
    """Load the computed CLAP projection and its explained-variance metadata."""
    data = pd.read_csv(TABLES / "esc50_audio_pca.csv")
    report = json.loads((ROOT / "reference/validation/audio_pca.json").read_text(encoding="utf-8"))
    return data, report["explained_variance_ratio"]


@st.cache_data(show_spinner=False)
def read_clip_prompt_predictions() -> pd.DataFrame | None:
    """Load verified per-recording results from the cached full benchmark."""
    path = TABLES / "clip_prompt_predictions.csv"
    if not path.is_file():
        return None
    return pd.read_csv(path)
