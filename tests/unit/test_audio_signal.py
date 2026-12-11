from io import BytesIO
import numpy as np
from scipy.io import wavfile
from app.audio import signal_data


def test_spectrogram_of_known_tone():
    rate = 16000
    t = np.arange(rate) / rate
    audio = (12000 * np.sin(2 * np.pi * 1000 * t)).astype(np.int16)
    payload = BytesIO()
    wavfile.write(payload, rate, audio)
    fs, signal, f, times, db = signal_data(payload.getvalue())
    assert fs == rate and len(signal) == rate
    assert np.isfinite(db).all()
    assert abs(f[db.mean(axis=1).argmax()] - 1000) < 20
