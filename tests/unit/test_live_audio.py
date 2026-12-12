"""Check input validation without downloading CLAP."""
from io import BytesIO
import numpy as np
import pytest
from scipy.io import wavfile
from esc.classification.live import validate_audio


def test_valid_wav():
    stream = BytesIO()
    wavfile.write(stream, 16000, np.zeros(16000, dtype=np.int16))
    assert validate_audio(stream.getvalue()) == 1


def test_invalid_wav():
    with pytest.raises(ValueError):
        validate_audio(b"not an audio file")
