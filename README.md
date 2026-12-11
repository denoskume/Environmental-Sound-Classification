# Environmental Sound Classification (ESC)

<div align="center">

**Audio Signal Processing · Machine Learning · Zero-Shot Learning · Prompt Engineering**

</div>

Zero-shot classification of environmental sounds using CLAP audio-text embeddings and ten prompt strategies on ESC-50.

| Audio clips | Classes | Top-1 accuracy | Baseline | Gain |
|---:|---:|---:|---:|---:|
| 2,000 | 50 | 91.15% | 83.05% | +8.10 pts |

## Installation

Python 3.12.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Activate the virtual environment before installing dependencies.

## Usage

```bash
python scripts/verify_results.py
python scripts/run_pipeline.py --recorded
python -m pytest -q
```

To download ESC-50 and run all ten inference strategies:

```bash
python scripts/run_pipeline.py
```

An optional cached mode reuses audio embeddings across the ten strategies:

```bash
python scripts/run_pipeline.py --cached
```

Compare a completed inference run against the recorded benchmark with `python scripts/verify_results.py --run PATH_TO_RUN`.

The recorded tables and figures remain in `outputs/`; new runs are written to separate directories under `outputs/runs/`. The `--recorded` mode regenerates reports without loading CLAP.

## Reporting

Each run generates standardized charts in its own `charts/` directory: prompt performance, top-k accuracy, class-wise accuracy, confusion matrix, similarity margins and AudioSet correlations. Recorded figures remain in `outputs/figures/`.

## Streamlit application

The dashboard provides six views: Overview, Dataset, Classification, Prompts, Analytics and Benchmark. It uses recorded predictions and evaluation tables without loading the CLAP checkpoint. Audio samples can be selected and played from ESC-50.

```bash
python -m streamlit run streamlit_app.py
```

## Documentation

[Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) · [Validation](docs/validation.md) · [Dataset](data/README.md)

[Project portfolio](https://denoskume.github.io/portfolio/#/projects/clap-zero-shot)
