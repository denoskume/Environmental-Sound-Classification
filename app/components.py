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
    return json.loads(RUN_REVIEW.read_text(encoding="utf-8"))


def cards(items):
    body = "".join(
        '<div class="esc-kpi"><div class="esc-kpi-label">' + escape(str(label))
        + '</div><div class="esc-kpi-value">' + escape(str(value))
        + '</div><small>' + escape(str(note)) + '</small></div>'
        for label, value, note in items
    )
    st.html('<div class="esc-kpi-grid">' + body + '</div>')


def page_title(title):
    st.title(title)


def table(df, *, height=340, key=None):
    st.dataframe(df, hide_index=True, width="stretch", height=height, key=key)


def download_table(df, name, key):
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name=name, mime="text/csv", key=key)


def fmt_label(value):
    return str(value).replace("_", " ").title()


def audio_sample(filename, key):
    # The audio is requested only when explicitly selected; no model is loaded.
    if Path(filename).name != filename or not filename.endswith(".wav"):
        raise ValueError("Invalid ESC-50 filename")
    local = ROOT / "data" / "raw" / "ESC-50-master" / "audio" / filename
    if local.is_file():
        st.audio(str(local), format="audio/wav")
    elif st.checkbox("Load audio sample", key=key):
        st.audio("https://raw.githubusercontent.com/karoldvl/ESC-50/master/audio/" + filename,
                 format="audio/wav")
    st.caption("Audio source: [ESC-50](https://github.com/karoldvl/ESC-50) · "
               "[Recording attribution](https://github.com/karoldvl/ESC-50/blob/master/meta/esc50.csv).")
