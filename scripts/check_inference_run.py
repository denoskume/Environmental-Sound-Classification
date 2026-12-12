"""Check every saved prediction from a complete CLAP evaluation."""
import argparse
import json
from pathlib import Path
from esc.evaluation.verification import audit_full_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_full_run(args.run), indent=2))
