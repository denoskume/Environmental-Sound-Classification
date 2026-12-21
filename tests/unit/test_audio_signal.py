"""Check signal decoding and spectral measurements with synthetic audio."""
from io import BytesIO
import numpy as np
from scipy.io import wavfile
from esc.data.audio_signal import signal_data


def test_spectrogram_of_known_tone():
    """Recover the dominant frequency of a generated tone."""
    rate = 16000
    t = np.arange(rate) / rate
    audio = (12000 * np.sin(2 * np.pi * 1000 * t)).astype(np.int16)
    payload = BytesIO()
    wavfile.write(payload, rate, audio)
    fs, signal, f, times, db = signal_data(payload.getvalue())
    assert fs == rate and len(signal) == rate
    assert np.isfinite(db).all()
    assert abs(f[db.mean(axis=1).argmax()] - 1000) < 20


def test_short_recording_rejected():
    """Reject input too short for the analysis window."""
    import pytest
    payload = BytesIO()
    wavfile.write(payload, 16000, np.zeros(200, dtype=np.int16))
    with pytest.raises(ValueError):
        signal_data(payload.getvalue())
