"""CLI for ESC inference and recorded-results reporting."""
import argparse
from pathlib import Path
from esc.pipeline import run


def main() -> None:
    """Parse execution options and start the independent Python pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorded", action="store_true", help="Rebuild reports without model inference")
    parser.add_argument("--cached", action="store_true", help="Reuse audio embeddings within this run")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
