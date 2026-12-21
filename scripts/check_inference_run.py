"""Audit every strategy from a complete CLAP run.

Usage
-----
    python scripts/check_inference_run.py --run FULL_RUN

Inputs
------
Supply --run with a full inference directory or its tables directory. A
report rebuilt from the best prompt alone is insufficient.

Workflow
--------
Validate the clip inventory and rankings against the reference labels.
Recompute each accuracy and check the selected prompt and cumulative
retrieval scores.

Outputs
-------
Print the audited strategy and prediction counts as JSON. Inconsistent
inventories or metrics stop the check.
"""
import argparse
import json
from pathlib import Path
from esc.evaluation.verification import audit_full_run

def main() -> None:
    """Print the full prompt audit after every strategy passes validation.

    Notes
    -----
    Print the audited strategy and prediction counts as JSON. Inconsistent
    inventories or metrics stop the check.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        epilog="Example: python scripts/check_inference_run.py --run FULL_RUN",
    )
    parser.add_argument("--run", type=Path, required=True, help="Full inference directory with prediction tables.")
    args = parser.parse_args()
    print(json.dumps(audit_full_run(args.run), indent=2))


if __name__ == "__main__":
    main()
