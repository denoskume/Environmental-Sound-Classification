"""Analytics: class performance, confusion patterns and AudioSet correlations."""

import streamlit as st
from app import charts
from esc.evaluation.diagnostics import (annotate, grouped_accuracy, error_pairs,
                                        class_metrics, rank_distribution, margin_curve)
from app.components import cards, download_table, page_title, table


def render(t: dict) -> None:
    """Render the analytics view using recorded evaluation data.

    Parameters
    ----------
    t : dict
        Recorded ESC evaluation tables available to the view.
    """
    page_title("Analytics")
    p, cls, a, corr = t["predictions"], t["classes"], t["audioset"], t["correlation"]
    p = annotate(p)
    metrics = class_metrics(p)
    cards([("Correct predictions", f"{int(p.correct.sum()):,}", "Best prompt"),
           ("Incorrect predictions", int((~p.correct).sum()), "Top-1 errors"),
           ("Macro F1", f"{metrics.f1.mean():.2%}", "50 equally weighted classes"),
           ("Lowest class accuracy", f"{cls.accuracy.min():.2%}", cls.iloc[0].true_class)])
    with st.container(key="esc_pair_analytics"):
        left, right = st.columns(2)
        with left:
            charts.show(charts.classes(cls.head(10), "Lowest-performing classes"), "analytics_low")
        with right:
            charts.show(charts.precision_recall(metrics), "analytics_precision_recall")
    with st.container(key="esc_pair_groups"):
        left, right = st.columns(2)
        with left:
            charts.show(charts.group_bars(grouped_accuracy(p, "family"), "family", "Accuracy by sound family"), "analytics_families")
        with right:
            charts.show(charts.group_bars(grouped_accuracy(p, "fold").sort_values("fold"), "fold", "Accuracy by dataset fold"), "analytics_folds")
    with st.container(key="esc_pair_errors"):
        left, right = st.columns(2)
        with left:
            charts.show(charts.errors(error_pairs(p)), "analytics_errors")
        with right:
            charts.show(charts.pr_metrics(metrics), "analytics_f1")
    with st.container(key="esc_pair_ranks"):
        left, right = st.columns(2)
        with left:
            charts.show(charts.ranks(rank_distribution(p)), "analytics_ranks")
        with right:
            charts.show(charts.selective(margin_curve(p)), "analytics_coverage_curve")
    st.caption("Coverage analysis is descriptive: thresholds are evaluated on the same ESC-50 predictions.")
    with st.container(border=True, key="esc_panel_confusion"):
        errors_only = st.checkbox("Show errors only", value=True, key="analytics_errors_only")
        charts.show(charts.confusion(p, errors_only=errors_only), "analytics_confusion")
    with st.container(border=True, key="esc_panel_margins"):
        charts.show(charts.margins(p), "analytics_margin")
    with st.container(key="esc_pair_correlation"):
        left, right = st.columns(2)
        with left:
            charts.show(charts.correlation(a, "AudioSet Quality (%)", "AudioSet quality (%)",
                                            corr.iloc[0]["Pearson r"]), "analytics_quality")
        with right:
            charts.show(charts.correlation(a, "log10_AudioSet_Videos", "log10(AudioSet videos)",
                                            corr.iloc[1]["Pearson r"]), "analytics_coverage")
    with st.container(border=True, key="esc_panel_analytics_tables"):
        st.subheader("Correlation results")
        table(corr.round(4), height=150, key="analytics_corr")
        st.caption("Exploratory class-level correlations; neither association is significant at the 5% level.")
        with st.expander("Error pairs and rank distribution"):
            pairs = error_pairs(p)
            table(pairs, height=340, key="analytics_errors_table")
            download_table(pairs, "error_pairs.csv", "analytics_error_download")
            ranks = rank_distribution(p)
            table(ranks, height=300, key="analytics_ranks_table")
            download_table(ranks, "rank_distribution.csv", "analytics_rank_download")
        with st.expander("Class-wise results"):
            table(metrics.round(4), height=420, key="analytics_class_table")
            download_table(metrics, "class_metrics.csv", "analytics_download")
