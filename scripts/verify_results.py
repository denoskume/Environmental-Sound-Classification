"""Verify the reference tables or compare a fresh ESC run.

Usage
-----
    python scripts/verify_results.py

Inputs
------
The recorded mode reads the bundled tables and AudioSet mapping. A
comparison also requires a completed inference run.

Workflow
--------
With no arguments, recalculate the recorded metrics. With --run, compare
prompt accuracies, Top-10 labels and similarity differences against the
saved evidence.

Outputs
-------
Print JSON to standard output. A failed comparison exits with status 1.
"""
import argparse
import json
from pathlib import Path
from esc.evaluation.verification import verify, compare_run

def main() -> None:
    """Select the reference check or compare predictions from the requested run.

    Raises
    ------
    SystemExit
        A supplied run fails an accuracy, ranking or score comparison.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        epilog="Example: python scripts/verify_results.py",
    )
    parser.add_argument("--run", type=Path, help="Full inference directory with prediction tables.")
    args = parser.parse_args()
    result = compare_run(args.run) if args.run else verify()
    print(json.dumps(result, indent=2))
    if args.run and not (result["prompt_accuracies_match"]
                         and result["top10_rankings_match"] == result["samples"]
                         and result["similarities_within_tolerance"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
