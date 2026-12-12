"""Classification: clip-level labels, cosine scores and ranked prediction review."""

import pandas as pd
import streamlit as st
from app import charts
from app.components import audio_sample, cards, fmt_label, page_title, table


def render(t: dict) -> None:
    """Render the classification view using recorded evaluation data."""
    page_title("Classification")
    p = t["predictions"]
    with st.container(border=True, key="esc_panel_selection"):
        left, right = st.columns(2)
        with left:
            category = st.selectbox("True sound class", sorted(p.true_class.unique()),
                                    format_func=fmt_label, key="classification_class")
        subset = p[p.true_class.eq(category)]
        outcome = st.radio("Prediction outcome", ["All", "Correct", "Incorrect"], horizontal=True)
        if outcome != "All":
            subset = subset[subset.correct.eq(outcome == "Correct")]
        if subset.empty:
            st.info("No clips match this selection.")
            return
        with right:
            filename = st.selectbox("Audio file", subset.filename.tolist(),
                                    key="classification_file")
        row = subset.loc[subset.filename.eq(filename)].iloc[0]
        audio_sample(filename, "classification_audio")
        st.caption("Predictions recorded with the best-performing prompt.")
    cards([("True class", fmt_label(row.true_class), "ESC-50 label"),
           ("Predicted class", fmt_label(row.predicted_class), "Top-1"),
           ("Similarity", f"{row.top1_similarity:.4f}", "Cosine similarity"),
           ("Outcome", "Correct" if row.correct else "Incorrect", "Top-1 match")])
    with st.container(key="esc_pair_classification"):
        left, right = st.columns(2)
        with left:
            charts.show(charts.ranked(row), "classification_ranked")
        with right:
            st.subheader("Ranked predictions")
            df = pd.DataFrame({"Rank": range(1, 11),
                               "Sound class": [fmt_label(row[f"top{i}_class"]) for i in range(1, 11)],
                               "Similarity": [float(row[f"top{i}_similarity"]) for i in range(1, 11)]})
            table(df.round(6), height=390, key="classification_table")
            st.caption("Similarity scores are not calibrated probabilities.")
