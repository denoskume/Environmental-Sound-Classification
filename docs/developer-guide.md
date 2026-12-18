# Developer guide

## Technology Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  &nbsp;
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  &nbsp;
  <img src="https://img.shields.io/badge/librosa-444444" alt="librosa">
  &nbsp;
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy">
  &nbsp;
  <img src="https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white" alt="Pandas">
  &nbsp;
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  &nbsp;
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
</p>

CLAP provides pretrained audio-text embeddings through PyTorch. Additional dependencies (torchaudio, torchvision, SciPy, Matplotlib and Plotly) are documented in [requirements.txt](../requirements.txt).

## Project Structure

```text
Environmental-Sound-Classification/
├── app/                 # Streamlit views and shared visualization
├── data/                # Dataset download and AudioSet metadata
├── docs/                # Architecture, methodology and validation
├── outputs/             # Figures and experimental tables
├── reference/           # Recorded evaluation tables and validation
├── scripts/             # Dataset, pipeline and verification commands
├── src/esc/
│   ├── data/
│   ├── models/
│   ├── classification/
│   ├── evaluation/
│   ├── reporting/
│   ├── config.py
│   └── pipeline.py
├── tests/
├── .github/workflows/
├── .streamlit/
├── pyproject.toml
├── requirements.txt
└── streamlit_app.py
```

[Architecture details](architecture.md)

## Validation

| Comparison | Result |
|---|---:|
| Prompt accuracies matching the recorded results | 10/10 |
| Top-k accuracy metrics matching | 10/10 |
| Top-1 predictions matching | 2,000/2,000 |
| Complete Top-10 rankings matching | 1,999/2,000 |
| Maximum absolute similarity difference | 1.669 × 10⁻⁶ |

The cached CPU benchmark processed all 2,000 clips and ten prompt strategies in **239.81 s**. It preserves all recorded accuracy metrics. One clip has a swap at ranks 9 and 10; the strict numerical comparison at a tolerance of 10⁻⁶ did not pass. The uncached mode remains available as the default. The cached and uncached runtime measurements use different execution environments.

[Validation protocol and diagnostic results](validation.md) · [Cached run summary](../reference/validation/cached_run.json)

Run the automated software tests:

```bash
python -m pytest -q
```

[Regression tests — GitHub Actions](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml).

## Reproducibility

The [dataset metadata](../data/metadata/), [recorded results](../reference/tables/) and [experimental outputs](../outputs/) are included. Follow [Installation](getting-started.md#installation), [Usage](getting-started.md#usage) and [Validation](#validation) to reproduce and verify the results.

## Detailed technical documentation

- [Architecture](architecture.md)
- [Validation protocol](validation.md)
- [Scientific methodology](methodology.md)

## Maintaining the documentation site

Edit the Markdown pages in `docs/`. With Pandoc 3.x installed, regenerate the static HTML from the repository root:

```bash
python docs/tools/build_site.py
```

The generated pages and shared stylesheet live in `docs/`. Commit them together with the Markdown changes. The site requires no JavaScript framework or runtime service; it can be served directly by GitHub Pages from the `main` branch, `/docs` folder.
