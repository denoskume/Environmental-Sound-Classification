import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from app import charts
from app.components import audio_sample, cards, fmt_label, page_title, table


def render(t):
    page_title("Dataset")
    p = t["predictions"]
    counts = p.groupby("true_class").size().rename("samples").reset_index()
    cards([("Audio clips", f"{len(p):,}", "ESC-50"),
           ("Sound classes", len(counts), "Environmental sounds"),
           ("Clips per class", int(counts.samples.min()), "Balanced classes"),
           ("Clip duration", "5 s", "ESC-50 dataset")])
    with st.container(border=True, key="esc_panel_distribution"):
        fig = go.Figure(go.Bar(x=counts.true_class.map(fmt_label), y=counts.samples,
                               marker_color=charts.BLUE))
        fig.update_xaxes(tickangle=-60, tickfont=dict(size=10))
        charts.show(charts.style(fig, "Class distribution", "Sound class", "Audio clips", 460),
                    "dataset_distribution")
    with st.container(border=True, key="esc_panel_samples"):
        st.subheader("Audio sample explorer")
        category = st.selectbox("Sound class", sorted(p.true_class.unique()),
                                format_func=fmt_label, key="dataset_class")
        subset = p[p.true_class.eq(category)]
        filename = st.selectbox("Audio file", subset.filename.tolist(), key="dataset_file")
        audio_sample(filename, "dataset_audio")
        table(subset[["filename", "true_class"]], height=260, key="dataset_samples")
    with st.container(border=True, key="esc_panel_metadata"):
        st.subheader("Dataset metadata")
        table(t["preview"], height=260, key="dataset_metadata")
