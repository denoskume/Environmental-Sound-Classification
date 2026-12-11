"""Project paths and fixed evaluation settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
ESC50_URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"
AUDIOSET_METADATA = ROOT / "data" / "metadata" / "audioset_mapping.csv"
REFERENCE_DIR = ROOT / "reference" / "tables"
TOP_K = 10
