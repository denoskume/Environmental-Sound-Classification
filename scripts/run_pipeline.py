"""Run ESC-50 inference or rebuild the recorded report.

Usage
-----
    python scripts/run_pipeline.py --recorded --output-dir report-preview

Inputs
------
For inference, --dataset selects the ESC-50 root and --checkpoint selects
local weights. Omitted paths use the configured download logic. Caching and
recorded mode cannot be combined.

Workflow
--------
The default mode compares prompts using the pretrained encoder. Use --cached
to reuse each recording within one inference run. Use --recorded to rebuild
the report from saved predictions without loading the model.

Outputs
-------
The pipeline writes tables, figures and run metadata under its output root.
Use a fresh --output-dir for an independent run.
"""
import argparse
from pathlib import Path
from esc.pipeline import run


def main() -> None:
    """Pass the chosen inference or reporting mode to the project pipeline.

    Notes
    -----
    The default mode compares prompts using the pretrained encoder. Use --cached
    to reuse each recording within one inference run. Use --recorded to rebuild
    the report from saved predictions without loading the model.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        epilog="Example: python scripts/run_pipeline.py --recorded --output-dir report-preview",
    )
    parser.add_argument("--recorded", action="store_true", help="Rebuild reports without model inference")
    parser.add_argument("--cached", action="store_true", help="Reuse audio embeddings within this run")
    parser.add_argument("--dataset", type=Path, help="Local ESC-50 root. Omit to locate or download the dataset.")
    parser.add_argument("--checkpoint", type=Path, help="Local CLAP weights. Omit to use the published checkpoint.")
    parser.add_argument("--output-dir", type=Path, help="Directory for this run and its reports.")
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
