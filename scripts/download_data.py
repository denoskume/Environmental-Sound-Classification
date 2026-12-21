"""Locate the ESC-50 dataset for inference.

Usage
-----
    python scripts/download_data.py

Inputs
------
Network access is required on a first download. Run from the repository root
with the package installed.

Workflow
--------
Use the configured raw data directory. Reuse an existing dataset or retrieve
and extract the upstream archive when needed.

Outputs
-------
Print the dataset root accepted by the --dataset option of run_pipeline.py.
"""
from esc.config import DATA_DIR
from esc.data.download import download_dataset

def main() -> None:
    """Resolve the configured data directory and print the available dataset root."""
    print(download_dataset(DATA_DIR))


if __name__ == "__main__":
    main()
