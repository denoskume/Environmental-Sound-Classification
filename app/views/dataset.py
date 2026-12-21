"""Dataset: sound inventory, metadata and interactive signal inspection."""

import streamlit as st
from app import charts
from esc.evaluation.diagnostics import annotate, grouped_accuracy
from app.components import audio_sample, cards, fmt_label, page_title, table, read_audio_projection


def render(t: dict) -> None:
    """Render the dataset view using recorded evaluation data.

    Parameters
    ----------
    t : dict
        Recorded ESC evaluation tables available to the view.
    """
    page_title("Dataset")
    p = annotate(t["predictions"])
    counts = p.groupby("true_class").size().rename("samples").reset_index()
    cards([("Audio clips", f"{len(p):,}", "ESC-50"),
           ("Sound classes", len(counts), "Environmental sounds"),
           ("Clips per class", int(counts.samples.min()), "Balanced classes"),
           ("Clip duration", "5 s", "ESC-50 dataset")])
    with st.container(key="esc_pair_distribution"):
        left, right = st.columns(2)
        with left:
            charts.show(charts.counts(grouped_accuracy(p, "family"), "family", "Clips by sound family"),
                        "dataset_families")
        with right:
            projection, variance = read_audio_projection()
            charts.show(charts.audio_pca(projection, variance), "dataset_pca")
    st.caption("PCA: two principal components of 2,000 L2-normalized CLAP audio embeddings. "
               "Colors represent sound families; axes show explained variance. "
               "The projection is descriptive, not a measure of classification accuracy.")
    with st.container(border=True, key="esc_panel_samples"):
        st.subheader("Audio sample explorer")
        category = st.selectbox("Sound class", sorted(p.true_class.unique()),
                                format_func=fmt_label, key="dataset_class")
        subset = p[p.true_class.eq(category)]
        filename = st.selectbox("Audio file", subset.filename.tolist(), key="dataset_file")
        audio_sample(filename, "dataset_audio")
        table(subset[["filename", "true_class", "family", "fold", "target"]], height=260, key="dataset_samples")
    with st.container(border=True, key="esc_panel_metadata"):
        st.subheader("Dataset metadata")
        table(t["preview"], height=260, key="dataset_metadata")
