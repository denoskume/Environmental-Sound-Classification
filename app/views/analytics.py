import streamlit as st
from app import charts
from app.components import cards, download_table, page_title, table


def render(t):
    page_title("Analytics")
    p, cls, a, corr = t["predictions"], t["classes"], t["audioset"], t["correlation"]
    cards([("Correct predictions", f"{int(p.correct.sum()):,}", "Best prompt"),
           ("Incorrect predictions", int((~p.correct).sum()), "Top-1 errors"),
           ("Perfect classes", int(cls.accuracy.eq(1).sum()), "100% accuracy"),
           ("Lowest class accuracy", f"{cls.accuracy.min():.2%}", cls.iloc[0].true_class)])
    with st.container(key="esc_pair_analytics"):
        left, right = st.columns(2)
        with left:
            charts.show(charts.classes(cls.head(10), "Lowest-performing classes"), "analytics_low")
        with right:
            charts.show(charts.classes(cls.tail(10), "Highest-performing classes"), "analytics_high")
    with st.container(border=True, key="esc_panel_confusion"):
        charts.show(charts.confusion(p), "analytics_confusion")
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
        with st.expander("Class-wise results"):
            table(cls.round(4), height=420, key="analytics_class_table")
            download_table(cls, "classwise_accuracy.csv", "analytics_download")
