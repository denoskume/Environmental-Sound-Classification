"""Workspace paths and evaluation conventions.

Problem
-------
Use one set of paths and ranking settings throughout the pipeline.

Approach
--------
Resolve directories relative to the installed source tree, and identify the
dataset source and evaluation tables explicitly.

Workflow
--------
Expose shared paths and the fixed Top-10 ranking depth.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
ESC50_URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"
AUDIOSET_METADATA = ROOT / "data" / "metadata" / "audioset_mapping.csv"
REFERENCE_DIR = ROOT / "reference" / "tables"
TOP_K = 10
