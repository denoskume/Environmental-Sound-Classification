"""Prompts: comparison of text templates and measured gains over the baseline."""

import streamlit as st
from app import charts
from app.components import cards, download_table, page_title, table
from esc.classification.prompts import STRATEGY_DISPLAY_NAMES


def render(t: dict) -> None:
    """Render the prompts view using recorded evaluation data.

    Parameters
    ----------
    t : dict
        Recorded ESC evaluation tables available to the view.
    """
    page_title("Prompts")
    p = t["prompts"]
    best, worst = p.iloc[0], p.iloc[-1]
    baseline = p.loc[p.strategy.eq("class_only"), "top1_accuracy"].iloc[0]
    cards([("Strategies", len(p), "Text templates"),
           ("Best accuracy", f"{best.top1_accuracy:.2%}", STRATEGY_DISPLAY_NAMES[best.strategy]),
           ("Lowest accuracy", f"{worst.top1_accuracy:.2%}", STRATEGY_DISPLAY_NAMES[worst.strategy]),
           ("Baseline", f"{baseline:.2%}", "Class name only")])
    with st.container(key="esc_pair_prompts"):
        left, right = st.columns(2)
        with left:
            charts.show(charts.prompts(p), "prompts_chart")
        with right:
            charts.show(charts.gains(p), "prompts_gain")
    with st.container(border=True, key="esc_panel_prompt_table"):
        st.subheader("Prompt benchmark")
        df = p[["rank", "strategy", "template", "top1_accuracy_percent"]].copy()
        df["strategy"] = df.strategy.map(STRATEGY_DISPLAY_NAMES)
        df["top1_accuracy_percent"] = df.top1_accuracy_percent.round(2)
        table(df.rename(columns={"rank":"Rank","strategy":"Strategy","template":"Template",
                                 "top1_accuracy_percent":"Accuracy (%)"}), height=390, key="prompts_table")
        download_table(p, "prompt_accuracy_results.csv", "prompts_download")
