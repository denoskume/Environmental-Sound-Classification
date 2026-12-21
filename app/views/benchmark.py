"""Benchmark: execution timings and numerical agreement between evaluation runs."""

import streamlit as st
from app import charts
from app.components import cards, page_title, read_review, table


def render(t: dict) -> None:
    """Render the benchmark view using recorded evaluation data.

    Parameters
    ----------
    t : dict
        Recorded ESC evaluation tables available to the view.
    """
    page_title("Benchmark")
    p = t["prompts"]
    review = read_review()
    timing = review["cached_benchmark"]
    cards([("Recorded runtime", f"{p.total_runtime_seconds.sum()/3600:.2f} h", "Ten prompt evaluations"),
           ("Cached runtime", f"{timing['benchmark_seconds']/60:.2f} min", "Separate CPU run"),
           ("Cached audio encodings", f"{timing['audio_encodings']:,}", "One per clip"),
           ("Top-1 agreement", f"{review['top1_labels_match']:,}/{review['samples']:,}", "Recorded vs cached")])
    with st.container(key="esc_pair_benchmark"):
        left, right = st.columns(2)
        with left:
            charts.show(charts.runtime(p), "benchmark_runtime")
        with right:
            charts.show(charts.timing_breakdown(timing), "benchmark_breakdown")
    with st.container(border=True, key="esc_panel_runtime"):
        st.caption("Recorded per-prompt runtime includes audio encoding and matching. "
                   "The cached run uses a different execution environment; the two times are not a controlled speedup measurement.")
    with st.container(border=True, key="esc_panel_validation"):
        st.subheader("Cached inference validation")
        st.markdown(f"All ten prompt accuracies and all Top-k accuracy values match. "
                    f"Complete Top-10 rankings match for **{review['top10_rankings_match']:,}/{review['samples']:,}** clips.")
        st.caption(f"Maximum absolute similarity difference: {review['maximum_similarity_difference']:.3e}. "
                   "The strict 1e-6 threshold was exceeded; the cache remains optional.")
        st.link_button("Full inference run", review["full_run_url"])
    with st.container(border=True, key="esc_panel_timing"):
        st.subheader("Recorded prompt timings")
        table(p[["strategy", "total_runtime_seconds", "runtime_per_audio_seconds"]].round(4),
              key="benchmark_table")
