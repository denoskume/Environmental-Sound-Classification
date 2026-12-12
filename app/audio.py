"""Waveform and spectrogram from the selected ESC-50 WAV file."""
from pathlib import Path
import urllib.request

import numpy as np
from esc.data.audio_signal import signal_data
import plotly.graph_objects as go
import streamlit as st

from app.components import ROOT
from app import charts

MAX_BYTES = 4 * 1024 * 1024


@st.cache_data(show_spinner=False, max_entries=12, ttl=3600)
def load_clip(filename: str) -> bytes:
    """Read a selected WAV locally or retrieve it from ESC-50 with a bounded response size."""
    if Path(filename).name != filename or not filename.endswith(".wav"):
        raise ValueError("Invalid audio filename")
    path = ROOT / "data/raw/ESC-50-master/audio" / filename
    if path.is_file():
        payload = path.read_bytes()
    else:
        with urllib.request.urlopen(
            "https://raw.githubusercontent.com/karoldvl/ESC-50/master/audio/" + filename,
            timeout=15
        ) as response:
            payload = response.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise ValueError("Audio exceeds sample size limit")
    return payload


def render_clip(filename: str, key: str) -> None:
    """Render the requested recording, waveform envelope and power spectrogram for review."""
    if not st.checkbox("Listen and inspect signal", key=key):
        return
    try:
        payload = load_clip(filename)
        render_payload(payload, key)
    except (OSError, ValueError, EOFError) as exc:
        st.warning(f"Audio unavailable: {exc}")
        return


def render_payload(payload: bytes, key: str) -> None:
    """Display actual waveform and spectral density for a WAV payload."""
    rate, signal, f, t, db = signal_data(payload)
    st.audio(payload, format="audio/wav")
    st.caption(f"{len(signal)/rate:.2f} s · {rate:,} Hz · "
               f"{len(signal):,} mono analysis samples")
    # Plot min/max envelopes rather than discarding short transients.
    step = max(1, len(signal)//1800)
    starts = np.arange(0, len(signal), step)
    low = np.minimum.reduceat(signal, starts)
    high = np.maximum.reduceat(signal, starts)
    wave = go.Figure()
    wave.add_trace(go.Scatter(x=starts/rate, y=low, mode="lines",
                              line=dict(color=charts.BLUE, width=.7), showlegend=False))
    wave.add_trace(go.Scatter(x=starts/rate, y=high, mode="lines", fill="tonexty",
                              line=dict(color=charts.BLUE, width=.7), showlegend=False))
    spec = go.Figure(go.Heatmap(x=t, y=f, z=db, colorscale="Viridis",
                                zmin=max(-150, float(db.max())-80), zmax=float(db.max()),
                                colorbar=dict(title="dB/Hz"),
                                hovertemplate="%{x:.2f} s · %{y:.0f} Hz<br>%{z:.1f} dB/Hz<extra></extra>"))
    with st.container(key=f"esc_pair_{key}_signal"):
        left, right = st.columns(2)
        with left:
            charts.show(charts.style(wave, "Waveform", "Time (s)", "Amplitude"), key+"_wave")
        with right:
            charts.show(charts.style(spec, "Power spectrogram", "Time (s)", "Frequency (Hz)"), key+"_spec")
    st.caption("Hann window · 1,024 samples · 75% overlap · power spectral density · 80 dB display range (subject to numerical floor).")
