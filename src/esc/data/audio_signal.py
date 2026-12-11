"""Signal decoding and time-frequency analysis of WAV recordings."""
from io import BytesIO

import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram


def signal_data(payload):
    rate, signal = wavfile.read(BytesIO(payload))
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
    db = 10 * np.log10(np.maximum(power, 1e-15))
    return rate, signal, f, t, db

