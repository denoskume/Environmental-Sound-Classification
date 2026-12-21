"""Interactive inference workspace for new audio, candidate labels and text prompts."""
import logging
from hashlib import sha256
from threading import Lock
from time import perf_counter

import pandas as pd
import streamlit as st

from app import charts
from app.audio import render_payload
from app.components import cards, download_table, page_title, table
from esc.classification.live import (
    classify_audio, validate_audio, parse_classes, parse_templates, MAX_CLIPS,
)
from esc.classification.prompts import PROMPT_TEMPLATES, STRATEGY_DISPLAY_NAMES


@st.cache_resource(show_spinner=False)
def model_resource():
    """Load one shared CLAP model and serialize model access.

    Returns
    -------
    tuple
        Shared model, execution device and lock guarding concurrent inference.
    """
    from esc.models.clap import load_model, resolve_checkpoint
    model, device = load_model(resolve_checkpoint())
    return model, device, Lock()


def render(t: dict) -> None:
    """Configure a new zero-shot experiment and inspect prompt sensitivity.

    Parameters
    ----------
    t : dict
        Recorded ESC evaluation tables available to the view.
    """
    page_title("Live Classification")
    st.caption("Inference workspace · New audio · Flexible candidate labels · Prompt sensitivity")
    with st.container(border=True, key="esc_panel_live_input"):
        st.subheader("Audio input")
        source = st.radio("Source", ["Upload WAV", "Microphone"], horizontal=True, key="live_source")
        if source == "Microphone":
            recording = st.audio_input("Record a sound (up to 10 seconds)", sample_rate=16000, key="live_mic")
            uploads = [recording] if recording is not None else []
        else:
            uploads = st.file_uploader("WAV recordings", type=["wav"], accept_multiple_files=True, key="live_upload")
        st.caption("Up to 20 files, 10 seconds and 8 MiB per recording. Microphone input is a recorded clip, not continuous streaming.")
        clips = [(u.name, u.getvalue()) for u in uploads]
        if clips:
            try:
                durations = [validate_audio(payload) for _, payload in clips]
                if len(clips) > MAX_CLIPS:
                    raise ValueError("At most 20 recordings per execution.")
                st.caption(f"{len(clips)} recording(s) · {sum(durations):.2f} seconds total")
            except (ValueError, OSError, EOFError) as error:
                st.error(str(error))
                clips = []
    preview_index = 0
    if clips:
        st.subheader("Audio preview")
        if st.session_state.get("live_preview_clip", 0) not in range(len(clips)):
            st.session_state["live_preview_clip"] = 0
        if len(clips) > 1:
            preview_index = st.selectbox("Review recording", list(range(len(clips))),
                                         format_func=lambda i: clips[i][0], key="live_preview_clip")
        try:
            render_payload(clips[preview_index][1], "live_audio_preview", playback=source != "Microphone")
        except (ValueError, OSError, EOFError):
            st.caption("Signal preview requires at least 1,024 samples. Classification is still available for valid recordings.")
    with st.container(border=True, key="esc_panel_live_configuration"):
        st.subheader("Experiment configuration")
        left, right = st.columns(2)
        classes, templates = [], {}
        with left:
            mode = st.radio("Candidate classes", ["ESC-50 labels", "Custom labels"], key="live_class_mode")
            if mode == "Custom labels":
                raw_classes = st.text_area("One class per line", "dog barking\nrain\ncar engine\nkeyboard typing", key="live_custom_classes", height=140)
                try:
                    classes = parse_classes(raw_classes)
                except ValueError as error:
                    st.error(str(error))
            else:
                classes = sorted(t["predictions"].true_class.unique())
            st.caption(f"{len(classes)} candidate classes")
        with right:
            strategies = st.multiselect("Predefined prompts", list(PROMPT_TEMPLATES),
                                        default=["class_only", "audio_recording"],
                                        format_func=lambda key: STRATEGY_DISPLAY_NAMES[key], key="live_prompts")
            raw_templates = st.text_area("Custom prompts (optional)", placeholder="a nearby recording of {}",
                                         help="One template per line, exactly one {} placeholder; up to five.",
                                         key="live_custom_prompts", height=100)
            try:
                templates = {key: PROMPT_TEMPLATES[key] for key in strategies}
                templates.update(parse_templates(raw_templates))
            except ValueError as error:
                st.error(str(error))
                templates = {}
        names = {key: STRATEGY_DISPLAY_NAMES.get(key, key.replace("_", " ").title()) for key in templates}
        if templates and classes:
            with st.expander("Preview formatted prompts"):
                st.dataframe(pd.DataFrame([{"Strategy": names[key], "Example": template.format(classes[0].replace("_", " "))}
                                           for key, template in templates.items()]), hide_index=True, width="stretch")
    signature = (source, tuple((name, sha256(payload).hexdigest()) for name, payload in clips),
                 tuple(classes), tuple(templates.items()))
    if st.session_state.get("live_signature") != signature:
        st.session_state.pop("live_result", None)
        st.session_state.pop("live_audio", None)
    if st.button("Run classification", type="primary", key="live_run",
                 disabled=not (clips and classes and templates)):
        st.session_state.pop("live_result", None)
        st.session_state.pop("live_audio", None)
        try:
            with st.status("Preparing live inference", expanded=True) as status:
                start = perf_counter()
                st.write("Loading pretrained CLAP model.")
                model, device, lock = model_resource()
                bar = st.progress(0.0, text="Encoding prompts and audio")
                with lock:
                    result = classify_audio(model, device, clips, classes, list(templates),
                                            lambda done, total: bar.progress(done/total, text=f"{done}/{total} recordings"),
                                            templates=templates, top_k=len(classes))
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
        return
    render_results(result, names, preview_index)


def render_results(result: pd.DataFrame, names: dict, clip_id: int) -> None:
    """Compare prompt-dependent labels, margins and similarities for newly recorded
    audio.

    Parameters
    ----------
    result : DataFrame
        Live predictions across clips, prompt strategies and ranks.
    names : dict
        Display names keyed by strategy identifier.
    clip_id : int
        Recording identifier selecting the rows to compare.
    """
    st.subheader("Inference results")
    audio = st.session_state["live_audio"]
    top = result[result["rank"].eq(1)].copy()
    top["Strategy"] = top.strategy.map(names)
    cards([("Recordings", result.clip_id.nunique(), "New inputs"),
           ("Candidate classes", result.predicted_class.nunique(), "Compared labels"),
           ("Prompts", result.strategy.nunique(), "Selected templates"),
           ("Elapsed time", f'{st.session_state["live_elapsed"]:.2f} s', "Including model preparation")])
    selected = result[result.clip_id.eq(clip_id)].copy()
    matrix, margin, winners = charts.live_sensitivity(selected, names)
    counts = winners.predicted_class.value_counts()
    agreement = int(counts.max())
    st.caption(f"Top-label agreement: {agreement}/{len(winners)} prompts select the same leading class. Agreement is not accuracy.")
    st.subheader("Prompt sensitivity")
    table(winners[["Prompt ID", "Strategy", "predicted_class", "similarity", "Margin"]]
          .rename(columns={"predicted_class": "Prediction", "similarity": "Cosine similarity"})
          .round(6), height=min(420, 42 + 36*len(winners)), key="live_comparison")
    with st.container(key="esc_pair_live_sensitivity"):
        left, right = st.columns(2)
        with left:
            charts.show(matrix, "live_heat")
        with right:
            charts.show(margin, "live_margin")
    st.caption("The heatmap shows the ten strongest candidate classes at most, using a symmetric cosine scale around zero. Prompt IDs match the comparison table. Full labels and scores are available on hover and in the CSV.")
    st.caption("Similarity and margin are not calibrated confidence.")
    if len(audio) > 1:
        st.subheader("Batch predictions")
        table(top[["filename", "Strategy", "predicted_class", "similarity"]].round(6))
    download_table(result, "live_predictions.csv", "live_download")
