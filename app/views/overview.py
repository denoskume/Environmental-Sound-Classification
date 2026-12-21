"""Overview: global accuracy, prompt performance and ranked recognition."""

import streamlit as st
from app import charts
from app.components import cards, page_title


def render(t: dict) -> None:
    """Render the overview view using recorded evaluation data.

    Parameters
    ----------
    t : dict
        Recorded ESC evaluation tables available to the view.
    """
    page_title("Overview")
    p, topk = t["prompts"], t["topk"]
    best = p.iloc[0].top1_accuracy
    baseline = p.loc[p.strategy.eq("class_only"), "top1_accuracy"].iloc[0]
    cards([("Top-1 accuracy", f"{best:.2%}", "Best prompt"),
           ("Top-5 accuracy", f"{topk.iloc[4].Accuracy:.2%}", "Ranked predictions"),
           ("Baseline", f"{baseline:.2%}", "Class-only prompt"),
           ("Accuracy gain", f"{(best-baseline)*100:+.2f} pts", "Best vs baseline")])
    with st.container(key="esc_pair_overview"):
        left, right = st.columns(2, gap="medium")
        with left:
            charts.show(charts.prompts(p), "overview_prompts")
        with right:
            charts.show(charts.topk(topk), "overview_topk")
    with st.container(border=True, key="esc_panel_summary"):
        st.subheader("Study summary")
        a, b, c = st.columns(3)
        a.metric("Audio clips", f"{len(t['predictions']):,}")
        b.metric("Classes", t["predictions"].true_class.nunique())
        c.metric("Prompt strategies", len(p))
        st.markdown("**Best prompt:** `" + p.iloc[0].template + "`")
        st.caption("Zero-shot evaluation with a pretrained CLAP model on ESC-50.")
