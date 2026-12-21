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
    """Load the recorded evaluation tables without model inference.

    Returns
    -------
    dict
        Recorded DataFrames keyed by dashboard table identifier.
    """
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
    """Read the measured cached-run comparison metadata.

    Returns
    -------
    dict
        Parsed evidence from the cached inference run.
    """
    return json.loads(RUN_REVIEW.read_text(encoding="utf-8"))


def cards(items):
    """Render a compact set of key metrics with consistent styling.

    Parameters
    ----------
    items : sequence
        Ordered metric labels, values and supporting text.
    """
    body = "".join(
        '<div class="esc-kpi"><div class="esc-kpi-label">' + escape(str(label))
        + '</div><div class="esc-kpi-value">' + escape(str(value))
        + '</div><small>' + escape(str(note)) + '</small></div>'
        for label, value, note in items
    )
    st.html('<div class="esc-kpi-grid">' + body + '</div>')


def page_title(title):
    """Display the current dashboard heading.

    Parameters
    ----------
    title : str
        Heading shown above the content.
    """
    st.title(title)


def table(df, *, height=340, key=None):
    """Render a scrollable scientific table.

    Parameters
    ----------
    df : DataFrame
        Measurements to display or serialize.
    height : int
        Display height in pixels.
    key : str
        Unique Streamlit widget identifier.
    """
    st.dataframe(df, hide_index=True, width="stretch", height=height, key=key)


def download_table(df, name, key):
    """Offer the displayed measurements as CSV.

    Parameters
    ----------
    df : DataFrame
        Measurements to display or serialize.
    name : str
        Table identifier used for labels and downloads.
    key : str
        Unique Streamlit widget identifier.
    """
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name=name, mime="text/csv", key=key)


def fmt_label(value):
    """Convert a sound identifier to a readable class name.

    Parameters
    ----------
    value : object
        Value to format for display.

    Returns
    -------
    str
        Readable class name with spaces in place of underscores.
    """
    return str(value).replace("_", " ").title()


def audio_sample(filename, key):
    """Render audio playback and signal review with dataset attribution.

    Parameters
    ----------
    filename : str
        ESC-50 WAV basename without a directory prefix.
    key : str
        Unique Streamlit widget identifier.
    """
    from app.audio import render_clip
    render_clip(filename, key)
    st.caption("Audio source: [ESC-50](https://github.com/karoldvl/ESC-50) · "
               "[Recording attribution](https://github.com/karoldvl/ESC-50/blob/master/meta/esc50.csv).")


@st.cache_data(show_spinner=False)
def read_audio_projection() -> tuple[pd.DataFrame, list[float]]:
    """Load the computed CLAP projection and its explained-variance metadata.

    Returns
    -------
    tuple
        Two-dimensional projection table and explained variance fractions.
    """
    data = pd.read_csv(TABLES / "esc50_audio_pca.csv")
    report = json.loads((ROOT / "reference/validation/audio_pca.json").read_text(encoding="utf-8"))
    return data, report["explained_variance_ratio"]


CLIP_PROMPT_SHA256 = "0f9e79b4a0fbfac87ab411f5ce882e30641ed996c40be10a6e51269327c54021"
CLIP_PROMPT_URL = (
    "https://raw.githubusercontent.com/denoskume/Environmental-Sound-Classification/"
    "3c044d2557cd7a6600b27e48d1a8f88ff4b73e6f/reference/tables/clip_prompt_predictions.csv"
)


@st.cache_data(show_spinner=False, ttl=3600)
def read_clip_prompt_predictions() -> pd.DataFrame:
    """Load the published scores, recovering the exact verified file if absent
    locally.

    Returns
    -------
    DataFrame
        Verified clip-by-strategy prediction matrix with 20,000 rows.

    Raises
    ------
    ValueError
        The checksum or the filename and strategy coverage check fails.
    """
    from hashlib import sha256
    from io import BytesIO
    from urllib.request import urlopen
    from esc.classification.prompts import PROMPT_TEMPLATES

    path = TABLES / "clip_prompt_predictions.csv"
    payload = path.read_bytes() if path.is_file() else b""
    if sha256(payload).hexdigest() != CLIP_PROMPT_SHA256:
        # A deployment may load the application code before the data commit.
        # Pin the source commit and verify its bytes rather than cache a missing result.
        with urlopen(CLIP_PROMPT_URL, timeout=20) as response:
            payload = response.read(2_000_001)
    if sha256(payload).hexdigest() != CLIP_PROMPT_SHA256:
        raise ValueError("Published prompt prediction checksum mismatch.")
    data = pd.read_csv(BytesIO(payload))
    if (len(data) != 20000 or data.filename.nunique() != 2000
            or set(data.strategy) != set(PROMPT_TEMPLATES)
            or data.duplicated(["filename", "strategy"]).any()
            or not data.groupby("filename").strategy.nunique().eq(10).all()):
        raise ValueError("Incomplete per-recording prompt results.")
    return data
