"""Live classification: configure and execute CLAP on selected recordings."""
import logging
from hashlib import sha256
from threading import Lock
from time import perf_counter

import streamlit as st
import pandas as pd
import plotly.express as px

from app.audio import load_clip, render_payload
from app.components import page_title, fmt_label, table, download_table
from app import charts
from esc.classification.live import classify_audio, validate_audio, MAX_CLIPS
from esc.classification.prompts import PROMPT_TEMPLATES, STRATEGY_DISPLAY_NAMES


@st.cache_resource(show_spinner=False)
def model_resource():
    """Load one shared model per server and serialize model access."""
    from esc.models.clap import load_model, resolve_checkpoint
    model, device = load_model(resolve_checkpoint())
    return model, device, Lock()


def render(t: dict) -> None:
    """Run real inference only after explicit user action."""
    page_title("Live Classification")
    st.caption("On-demand CLAP inference · 50 candidate classes · WAV audio")
    predictions = t["predictions"]
    classes = sorted(predictions.true_class.unique())
    source = st.selectbox("Data source", ["ESC-50 dataset", "Upload WAV recordings"], key="live_source")
    labels = {}
    files = []
    uploads = []
    if source == "ESC-50 dataset":
        category = st.selectbox("Sound class", ["All classes"] + classes, format_func=fmt_label, key="live_class")
        choices = predictions.filename.tolist() if category == "All classes" else predictions.loc[predictions.true_class.eq(category), "filename"].tolist()
        files = st.multiselect("Audio recordings", choices, default=choices[:1],
                               max_selections=MAX_CLIPS, key="live_clips")
        labels = dict(zip(predictions.filename, predictions.true_class))
    else:
        uploads = st.file_uploader("WAV recordings (up to 20, 30 seconds each)",
                                   type=["wav"], accept_multiple_files=True, key="live_upload")
    strategies = st.multiselect("Prompt strategies", list(PROMPT_TEMPLATES),
                                default=list(PROMPT_TEMPLATES),
                                format_func=lambda key: STRATEGY_DISPLAY_NAMES[key],
                                key="live_prompts")
    st.dataframe(pd.DataFrame([{"Strategy": STRATEGY_DISPLAY_NAMES[key], "Template": PROMPT_TEMPLATES[key]}
                               for key in strategies]), hide_index=True, width="stretch")
    signature = (source, tuple(files), tuple((u.name, sha256(u.getvalue()).hexdigest()) for u in uploads),
                 tuple(strategies))
    if st.session_state.get("live_signature") != signature:
        st.session_state.pop("live_result", None)
        st.session_state.pop("live_audio", None)
    if st.button("Run classification", type="primary", key="live_run",
                 disabled=not strategies or not (files or uploads)):
        st.session_state.pop("live_result", None)
        st.session_state.pop("live_audio", None)
        try:
            with st.status("Preparing live inference", expanded=True) as status:
                start = perf_counter()
                if len(files or uploads) > MAX_CLIPS:
                    raise ValueError("At most 20 recordings per execution.")
                clips = [(name, load_clip(name)) for name in files] if files else [(u.name, u.getvalue()) for u in uploads]
                for _, payload in clips:
                    validate_audio(payload)
                st.write("Loading pretrained CLAP model (first execution downloads weights).")
                model, device, lock = model_resource()
                bar = st.progress(0.0, text="Classifying recordings")
                with lock:
                    result = classify_audio(model, device, clips, classes, strategies,
                                            lambda done, total: bar.progress(done/total, text=f"{done}/{total} recordings"))
                if files:
                    result["true_class"] = result.filename.map(labels)
                st.session_state["live_result"] = result
                st.session_state["live_audio"] = clips
                st.session_state["live_elapsed"] = perf_counter() - start
                st.session_state["live_signature"] = signature
                status.update(label="Classification complete", state="complete", expanded=False)
        except Exception as error:
            logging.getLogger(__name__).exception("Live classification failed")
            st.error(f"Classification could not complete: {error}")
    result = st.session_state.get("live_result")
    if result is None:
        st.info("Select recordings and prompts, then run classification.")
        return
    top = result[result["rank"].eq(1)].copy()
    top["Strategy"] = top.strategy.map(STRATEGY_DISPLAY_NAMES)
    st.metric("Execution time (including model preparation)", f'{st.session_state["live_elapsed"]:.2f} s')
    clip_id = st.selectbox("Review recording", sorted(result.clip_id.unique()),
                           format_func=lambda i: st.session_state["live_audio"][int(i)][0], key="live_review_clip")
    render_payload(st.session_state["live_audio"][int(clip_id)][1], "live_audio")
    selected = top[top.clip_id.eq(clip_id)]
    if "true_class" in selected:
        st.caption("Reference label: " + fmt_label(selected.true_class.iloc[0]))
    st.subheader("Prompt comparison")
    table(selected[["Strategy", "predicted_class", "similarity"]].round(6), height=380)
    strategy = st.selectbox("Inspect ranked predictions", strategies,
                            format_func=lambda key: STRATEGY_DISPLAY_NAMES[key], key="live_review_prompt")
    ranked = result[result.clip_id.eq(clip_id) & result.strategy.eq(strategy)]
    fig = px.bar(ranked, x="similarity", y="predicted_class", orientation="h")
    fig.update_yaxes(autorange="reversed")
    charts.show(charts.style(fig, "Top-10 live predictions", "Cosine similarity", "Sound class"), "live_ranked")
    st.caption("Cosine similarities are not calibrated probabilities. Predictions are restricted to the ESC-50 label set.")
    if "true_class" in top:
        st.subheader("Selected recordings: accuracy by prompt")
        accuracy = top.assign(correct=top.predicted_class.eq(top.true_class)).groupby("Strategy").correct.agg(["count", "mean"]).reset_index()
        table(accuracy.rename(columns={"count": "Clips", "mean": "Accuracy"}))
    download_table(result, "live_predictions.csv", "live_download")
