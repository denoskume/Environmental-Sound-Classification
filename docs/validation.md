# Validation

Install the dependencies and the local package. Run `python scripts/verify_results.py` and `python -m pytest -q`. This checks the recorded prediction evidence and rebuilds the statistical analysis without model downloads. It does not rerun CLAP.

For inference, run `python scripts/run_pipeline.py` and compare the resulting tables against `reference/tables/`. Provide a specific checkpoint with `--checkpoint` when available. Run times and floating-point values may vary with hardware and library versions.

## Model validation

The model smoke check evaluates five ESC-50 files using the published non-fusion checkpoint [630k-audioset-best.pt](https://huggingface.co/lukewys/laion_clap/blob/main/630k-audioset-best.pt). It checks valid ranked predictions and records discrepancies against the notebook. The checkpoint digest is verified before use, and dependency versions and file hashes are recorded. The selected dependency versions are a candidate reproducible inference environment, not a reconstruction of the unrecorded notebook environment.

For a complete inference run, compare the ten prompt accuracies and the saved best strategy's 2,000 ranked predictions using `python scripts/verify_results.py --run PATH_TO_RUN`. Runtime is not an equivalence criterion. The comparison reports exact rank agreement and similarity differences (absolute tolerance 1e-6). The smoke check is not full-dataset validation.

## Cache validation

The model check compares cached and uncached rankings and similarity scores for all ten strategies on the same five audio clips. The full cached inference workflow measures all 2,000 files and compares the ten accuracies and recorded best-prompt rankings against the reference. A successful smoke check is not sufficient evidence of full-dataset equivalence.
