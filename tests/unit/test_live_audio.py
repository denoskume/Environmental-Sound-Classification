"""Check input validation without downloading CLAP."""
from io import BytesIO
import numpy as np
import pytest
from scipy.io import wavfile
from esc.classification.live import validate_audio


def test_valid_wav():
    """Check the duration of a supported WAV recording."""
    stream = BytesIO()
    wavfile.write(stream, 16000, np.zeros(16000, dtype=np.int16))
    assert validate_audio(stream.getvalue()) == 1


def test_invalid_wav():
    """Reject audio that violates the upload limits."""
    with pytest.raises(ValueError):
        validate_audio(b"not an audio file")


from esc.classification.live import parse_classes, parse_templates


def test_custom_classes():
    """Preserve candidate order and trim surrounding whitespace."""
    assert parse_classes("dog barking\nrain\ncar engine") == ["dog barking", "rain", "car engine"]


@pytest.mark.parametrize("text", ["dog", "Dog\ndog", "door_knock\ndoor knock"])
def test_invalid_classes(text):
    """Reject candidate lists that fail the label constraints."""
    with pytest.raises(ValueError):
        parse_classes(text)


def test_custom_prompts():
    """Keep valid custom prompt templates in input order."""
    assert parse_templates("a sound of {}\n{} nearby") == {"custom_1": "a sound of {}", "custom_2": "{} nearby"}


@pytest.mark.parametrize("text", ["no placeholder", "{name}", "{} {}", "{foo} {}", "{}\n{}"])
def test_invalid_prompts(text):
    """Reject invalid or ambiguous insertion points in custom templates."""
    with pytest.raises(ValueError):
        parse_templates(text)
