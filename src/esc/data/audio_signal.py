"""Waveform decoding and time-frequency analysis.

Problem
-------
Inspect acoustic structure beyond the predicted label and similarity score.

Approach
--------
Scale PCM samples to floating point, average channels for mono review and
estimate power spectral density using a Hann window.

Workflow
--------
Decode WAV bytes, validate samples, compute a spectrogram with 1,024 samples
and 75% overlap, convert power to decibels. These arrays are used for review,
not as CLAP inputs.
"""
from io import BytesIO

import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram


def signal_data(payload: bytes) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode a recording and calculate its power spectrogram.

    Parameters
    ----------
    payload : bytes
        WAV file contents.

    Returns
    -------
    rate : int
        Sampling frequency in Hz.
    signal : ndarray
        Mono floating-point waveform.
    f : ndarray
        Frequency bins in Hz.
    t : ndarray
        Spectrogram time bins in seconds.
    db : ndarray
        Power spectral density in decibels per Hz.

    Raises
    ------
    ValueError
        If the rate or samples are invalid, or the clip is shorter than one window.
    """
    rate, signal = wavfile.read(BytesIO(payload))
    # Convert integer PCM before averaging to preserve signed amplitude.
    if signal.dtype.kind in "iu":
        info = np.iinfo(signal.dtype)
        if signal.dtype.kind == "u":
            signal = (signal.astype(float) - (info.max + 1) / 2) / ((info.max + 1) / 2)
        else:
            signal = signal.astype(float) / max(abs(info.min), info.max)
    else:
        signal = signal.astype(float)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if rate <= 0 or len(signal) < 1024 or not np.isfinite(signal).all():
        raise ValueError("Invalid audio samples")
    f, t, power = spectrogram(signal, fs=rate, window="hann",
                               nperseg=1024, noverlap=768, scaling="density")
    # Floor zero power to avoid negative infinity in the display.
    db = 10 * np.log10(np.maximum(power, 1e-15))
    return rate, signal, f, t, db

