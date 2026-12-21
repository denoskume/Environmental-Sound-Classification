"""Prompt templates and display labels.

Problem
-------
Wording changes the text representation and may affect sound recognition.

Approach
--------
Compare ten fixed templates, including a class-only baseline, while retaining
the same sound labels.

Workflow
--------
Use strategy identifiers for computation and display names for reports.
"""
PROMPT_TEMPLATES = {
    "class_only": "{}",
    "a_class": "a {}",
    "sound_of": "the sound of {}",
    "sound_of_a": "the sound of a {}",
    "audio_recording": "an audio recording of {}",
    "recording_sound": "a recording of the sound of {}",
    "sound_clip": "a sound clip of {}",
    "this_is_sound": "this is the sound of {}",
    "environmental_sound": "an environmental sound of {}",
    "heard_sound": "the sound of {} can be heard",
}

STRATEGY_DISPLAY_NAMES = {
    "class_only": "Class Only (Baseline)",
    "a_class": "A Class",
    "sound_of": "Sound Of",
    "sound_of_a": "Sound Of A",
    "audio_recording": "Audio Recording",
    "recording_sound": "Recording Sound",
    "sound_clip": "Sound Clip",
    "this_is_sound": "This Is Sound",
    "environmental_sound": "Environmental Sound",
    "heard_sound": "Heard Sound",
}
