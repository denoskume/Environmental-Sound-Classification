# Validation

Install the dependencies and the local package. Run `python scripts/verify_results.py` and `python -m pytest -q`. This checks the recorded prediction evidence and rebuilds the statistical analysis without model downloads. It does not rerun CLAP.

For inference, run `python scripts/run_pipeline.py` and compare the resulting tables against `reference/tables/`. Provide a specific checkpoint with `--checkpoint` when available. Run times and floating-point values may vary with hardware and library versions.
