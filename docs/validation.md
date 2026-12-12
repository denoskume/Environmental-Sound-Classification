# Validation

Install the dependencies and the local package. Run `python scripts/verify_results.py` and `python -m pytest -q`. This checks the recorded prediction evidence and rebuilds the statistical analysis without model downloads. It does not rerun CLAP.

For inference, run `python scripts/run_pipeline.py` and compare the resulting tables against `reference/tables/`. Provide a specific checkpoint with `--checkpoint` when available. Run times and floating-point values may vary with hardware and library versions.

## Model validation

The model smoke check evaluates five ESC-50 files using the published non-fusion checkpoint [630k-audioset-best.pt](https://huggingface.co/lukewys/laion_clap/blob/main/630k-audioset-best.pt). It checks valid ranked predictions and records discrepancies against the reference predictions. The checkpoint digest is verified before use, and dependency versions and file hashes are recorded. Inference uses the dependency versions specified in requirements.txt.

For a complete inference run, compare the ten prompt accuracies and the saved best strategy's 2,000 ranked predictions using `python scripts/verify_results.py --run PATH_TO_RUN`. Runtime is not an equivalence criterion. The comparison reports exact rank agreement and similarity differences (absolute tolerance 1e-6). The smoke check is not full-dataset validation.

## Cache validation

The model check compares cached and uncached rankings and similarity scores for all ten strategies on the same five audio clips. The full cached inference workflow measures all 2,000 files and compares the ten accuracies and recorded best-prompt rankings against the reference. A successful smoke check is not sufficient evidence of full-dataset equivalence.

## Full cached inference — 11 December 2026

[Run 48870092016](https://github.com/denoskume/Environmental-Sound-Classification/actions/runs/48870092016) processed all 2,000 files. All ten prompt accuracies and all 2,000 top-1 labels matched the recorded experiment. 1,999 of 2,000 complete top-10 rankings matched. The maximum absolute similarity difference was 1.6689300537109375e-6, exceeding the fixed 1e-6 tolerance. The strict comparison therefore failed. The five-clip cache comparison in [run 48870092037](https://github.com/denoskume/Environmental-Sound-Classification/actions/runs/48870092037) passed with zero score differences for all ten strategies. The recorded results remain unchanged; the cache remains optional. The cause of the full-run discrepancy has not yet been established.

The report review workflow downloads the full-run artifact and exports the affected filenames, ranks, scores, metric differences and timing metadata without running inference again or relaxing the threshold.

The report review identified a swap between engine and clock_alarm at ranks 9 and 10 for 1-81001-A-30.wav. All ten Top-k accuracy values are unchanged. Forty-seven similarity cells exceed 1e-6. The cached benchmark took 239.810911085 s including 206.199792288 s for audio embeddings in the recorded CPU environment. This is not a controlled speed comparison against the uncached benchmark. See reference/validation/cached_run.json for the measured summary.

For a complete saved inference run, `python scripts/check_inference_run.py --run PATH_TO_RUN` checks all ten prediction files, class inventories, cosine scores, ranks, margins, reported accuracy and reference Top-k metrics. The strict comparison remains separate and retains its 1e-6 tolerance.

The full cached inference workflow can be run manually from GitHub Actions. It audits all 20,000 prediction records before running the strict numerical comparison.
