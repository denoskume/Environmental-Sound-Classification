"""Check every saved prediction from a complete CLAP evaluation."""
import argparse
import json
from pathlib import Path
from esc.evaluation.verification import audit_full_run

def main() -> None:
    """Audit the ten complete prediction files and print the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_full_run(args.run), indent=2))


if __name__ == "__main__":
    main()
