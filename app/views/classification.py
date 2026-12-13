"""Classification: clip-level labels, cosine scores and ranked prediction review."""

import streamlit as st
from app import charts
from app.components import audio_sample, cards, fmt_label, page_title
from esc.classification.prompts import STRATEGY_DISPLAY_NAMES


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
            st.subheader("Top-10 prompt strategies")
            prompts = t["prompts"]
            baseline = float(prompts.loc[prompts.strategy.eq("class_only"), "top1_accuracy"].iloc[0])
            ranked = prompts.sort_values("rank").head(10)
            df = ranked[["rank", "strategy", "top1_accuracy_percent", "template"]].copy()
            df["strategy"] = df.strategy.map(STRATEGY_DISPLAY_NAMES)
            df["gain"] = ((ranked.top1_accuracy - baseline) * 100).round(2)
            df["top1_accuracy_percent"] = df.top1_accuracy_percent.round(2)
            df = df[["rank", "strategy", "top1_accuracy_percent", "gain", "template"]]
            st.dataframe(
                df, hide_index=True, width="stretch", height=390, key="classification_prompt_ranking",
                column_config={
                    "rank": st.column_config.NumberColumn("Rank", width="small", format="%d"),
                    "strategy": st.column_config.TextColumn("Prompt strategy", width="medium"),
                    "top1_accuracy_percent": st.column_config.NumberColumn("Top-1 (%)", width="small", format="%.2f"),
                    "gain": st.column_config.NumberColumn("Gain (pp)", width="small", format="%.2f"),
                    "template": st.column_config.TextColumn("Template", width="large"),
                },
            )
            st.caption("Prompt accuracy and gain vs class-only baseline are measured on all 2,000 ESC-50 clips. "
                       "The left chart ranks classes for the selected clip.")
