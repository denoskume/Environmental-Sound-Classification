"""Verify recorded data or compare a new inference run."""
import argparse
import json
from pathlib import Path
from esc.evaluation.verification import verify, compare_run

def main() -> None:
    """Verify reference tables or report numerical differences for a run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    result = compare_run(args.run) if args.run else verify()
    print(json.dumps(result, indent=2))
    if args.run and not (result["prompt_accuracies_match"]
                         and result["top10_rankings_match"] == result["samples"]
                         and result["similarities_within_tolerance"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
