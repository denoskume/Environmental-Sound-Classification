# Environmental Sound Classification (ESC)

<div align="center">

### **Audio Signal Processing · Machine Learning · Zero-Shot Learning · Prompt Engineering**

Environmental sound classification using pretrained contrastive audio-text embeddings.

**Keywords:** Environmental sound classification · CLAP · Audio embeddings · Cosine similarity · Zero-shot learning · Prompt engineering · AudioSet · ESC-50

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Regression tests](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml) [![PyTorch](https://img.shields.io/badge/PyTorch-CLAP-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://environmental-sound-classification-esc.streamlit.app/)

</div>

<br>

## Table of Contents

- **Project at a glance:** [Project Highlights](#project-highlights) · [Application Demo](#application-demo) · [Streamlit Application](#streamlit-application) · [Overview](#overview) · [Objective](#objective)
- **Technical approach:** [Technical Challenges](#technical-challenges) · [Technology Stack](#technology-stack) · [Dataset](#dataset) · [Methodology](#methodology)
- **Results and implementation:** [Results](#results) · [Project Structure](#project-structure) · [Installation](#installation) · [Usage](#usage)
- **Verification and perspective:** [Validation](#validation) · [Reproducibility](#reproducibility) · [Limitations and Future Work](#limitations-and-future-work) · [References](#references) · [Project Credits](#project-credits)

## Project Highlights

| Top-1 accuracy | Top-5 accuracy | Audio clips | Classes |
|:---:|:---:|:---:|:---:|
| **91.15%** | **99.00%** | **2,000** | **50** |

Recorded results for the best of ten prompt strategies evaluated on ESC-50. The best prompt improves Top-1 accuracy by 8.10 percentage points over the class-only baseline of 83.05%. See [Results](#results) and [Limitations and Future Work](#limitations-and-future-work) for the evaluation scope.

## Application Demo <a href="https://github.com/denoskume/Environmental-Sound-Classification/releases/download/demo-video/demo.mp4" title="Download MP4"><img align="right" src="docs/images/download-demo.svg" alt="Download MP4" width="16" height="16"></a>

<div align="center">
  <a href="outputs/video/demo.mp4">
    <img src="outputs/video/demo.gif" alt="Animated preview of the Environmental Sound Classification application" width="900">
  </a>
</div>

## Streamlit Application

The Streamlit application presents figures, tables and audio-level results through seven views:

| View | What to explore |
|---|---|
| [Overview](https://environmental-sound-classification-esc.streamlit.app/?view=overview) | Key metrics, prompt performance and Top-k accuracy |
| [Dataset](https://environmental-sound-classification-esc.streamlit.app/?view=dataset) | Sound-family distribution, PCA of 2,000 CLAP audio embeddings, audio player, waveform and spectrogram |
| [Live Classification](https://environmental-sound-classification-esc.streamlit.app/?view=live%20classification) | Inference workspace for new WAV uploads or microphone clips; custom candidate classes, predefined/custom prompts and sensitivity analysis |
| [Classification](https://environmental-sound-classification-esc.streamlit.app/?view=classification) | Top-10 predictions, per-recording prompt similarity gains, audio signal analysis and correct/incorrect filters |
| [Prompts](https://environmental-sound-classification-esc.streamlit.app/?view=prompts) | Prompt accuracy and gain over the baseline |
| [Analytics](https://environmental-sound-classification-esc.streamlit.app/?view=analytics) | Precision–recall, F1, error pairs, rank distribution, coverage, confusion matrix and AudioSet correlations |
| [Benchmark](https://environmental-sound-classification-esc.streamlit.app/?view=benchmark) | Execution timings, time breakdown and prediction agreement |

Live Classification supports new WAV uploads and microphone recordings, predefined or custom candidate classes, and prompt sensitivity analysis. The recorded views present the ESC-50 evaluation; the full benchmark is available through the command-line pipeline.

**[Open the live Streamlit application](https://environmental-sound-classification-esc.streamlit.app/)**

## Overview

Environmental sounds vary across classes, acoustic conditions and recording contexts. Zero-shot classification with pretrained contrastive audio-text embeddings compares recordings against natural-language class descriptions without training a task-specific classifier. The wording of these descriptions can affect classification performance.

## Objective

Evaluate ten text-prompt strategies using CLAP on ESC-50, analyse Top-k and class-level recognition performance, and investigate the relationship between classification accuracy and AudioSet metadata. Compare recorded and cached inference results to assess reproducibility and computational performance.

## Technical Challenges

| Challenge | Approach |
|---|---|
| Sensitivity to prompt wording | Evaluate ten templates on identical audio clips and class labels |
| Uneven classification performance across sound classes | Examine class-wise accuracy, ranked predictions and the similarity margin |
| Repeated audio encoding across prompt strategies | Reuse normalized audio embeddings within one evaluation run |
| Mapping ESC-50 classes to AudioSet categories | Maintain a class-level mapping and compare Pearson and Spearman correlations |
| Reproducibility across execution environments | Verify checkpoint hashes, dependency versions, ranked predictions and numerical differences |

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

CLAP provides pretrained audio-text embeddings through PyTorch. Additional dependencies (torchaudio, torchvision, SciPy, Matplotlib and Plotly) are documented in [requirements.txt](requirements.txt).

## Dataset

[ESC-50](https://github.com/karoldvl/ESC-50) contains environmental audio recordings distributed evenly across 50 classes.

| Property | Value |
|---|---|
| Number of audio clips | 2,000 |
| Clip duration | 5 seconds |
| Number of classes | 50 |
| Clips per class | 40 |
| Sound families | 5 |
| Clips per family | 400 |
| Prompt strategies evaluated | 10 |

The five sound families include animals, natural soundscapes, human non-speech sounds, domestic sounds, and exterior/urban sounds.

The audio files are downloaded on demand. The class list, metadata preview and recorded predictions are available in [reference/tables/](reference/tables/). Audio attribution and the manually mapped AudioSet metadata are described in [data/README.md](data/README.md).

The dataset view includes a two-component PCA of the normalized CLAP embeddings for all 2,000 recordings, fitted without class labels. See the [projection coordinates](reference/tables/esc50_audio_pca.csv) and [provenance report](reference/validation/audio_pca.json). Regenerate with `python scripts/build_audio_pca.py`.

## Methodology

1. Download ESC-50 and validate its metadata and audio inventory.
2. Generate ten text-prompt strategies for the 50 class labels.
3. Compute audio and text embeddings using CLAP with fusion disabled.
4. L2-normalize the embeddings and calculate cosine similarity.
5. Rank the ten most similar classes and evaluate each prompt strategy.
6. Analyse Top-k performance, class-wise accuracy and AudioSet correlations.

<div align="center">
  <img src="docs/images/classification-pipeline.svg" alt="ESC recorded evaluation and live CLAP inference workflows" width="740">
</div>

The optional cached mode reuses audio embeddings across the ten prompts. The mathematical operations used for classification are unchanged. Recorded predictions can also regenerate reports without CLAP inference. Live Classification uses the same pretrained audio-text matching principle on new recordings, without reference labels or accuracy claims.

[Detailed methodology](docs/methodology.md)

## Results

### Overall Classification Performance

Results of the best-performing prompt on the 2,000 ESC-50 recordings.

The model correctly classifies 1,823 recordings at rank one.

### Prompt Strategy Evaluation

| Strategy | Template | Top-1 accuracy |
|---|---|---:|
| Audio Recording | `an audio recording of {}` | **91.15%** |
| Sound Clip | `a sound clip of {}` | 87.60% |
| Recording Sound | `a recording of the sound of {}` | 87.55% |
| A Class | `a {}` | 87.00% |
| Heard Sound | `the sound of {} can be heard` | 85.10% |
| Sound Of A | `the sound of a {}` | 84.90% |
| Sound Of | `the sound of {}` | 83.75% |
| This Is Sound | `this is the sound of {}` | 83.10% |
| Class Only (Baseline) | `{}` | 83.05% |
| Environmental Sound | `an environmental sound of {}` | 81.85% |

<div align="center">
  <img src="docs/images/esc-prompt-strategy-results.png" alt="Streamlit Prompts view: measured Top-1 accuracy and gain relative to the class-only prompt" width="900">
</div>

Captured directly from the Streamlit Prompts view using the recorded ESC-50 experiment. The best prompt improves Top-1 accuracy by **8.10 percentage points** over the class-only baseline.

[Detailed prompt results](reference/tables/prompt_accuracy_results.csv).

### Class-Level Performance

Nineteen classes achieve 100% Top-1 accuracy. The three most difficult classes are:

| Class | Top-1 accuracy |
|---|---:|
| Insects | 12.50% |
| Footsteps | 57.50% |
| Wind | 57.50% |

Explore class-level accuracy, sound-family performance, ranked predictions and classification errors in the Streamlit dashboard.

[Class-wise results](reference/tables/classwise_accuracy.csv) · [Prediction data](reference/tables/predictions_best_prompt.csv).

### AudioSet Correlation Analysis

| Variable | Pearson r | p-value | Spearman rho |
|---|---:|---:|---:|
| AudioSet quality (%) | 0.081 | 0.576 | 0.107 |
| log10(AudioSet videos) | −0.181 | 0.210 | −0.066 |

Neither association is statistically significant at the 5% level. The analysis uses manually mapped AudioSet categories.

[Detailed correlation results](reference/tables/audioset_all50_correlation_summary.csv).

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

[Architecture details](docs/architecture.md)

## Installation

### Prerequisites

- Python 3.12 (tested runtime)
- Git (optional when downloading the ZIP archive)

### Clone the Repository

```bash
git clone https://github.com/denoskume/Environmental-Sound-Classification.git
cd Environmental-Sound-Classification
```

Alternatively, download and extract the repository ZIP archive.

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

Linux installs the CPU builds of PyTorch, torchaudio and torchvision by default, matching the Streamlit deployment and the automated inference checks. The audio encoder dependencies are pinned to the validated environment. For CPU-only inference, install the matching PyTorch CPU wheels before installing the remaining dependencies.

See [requirements.txt](requirements.txt) for the complete dependency list.

## Usage

### Verify Results and Regenerate Reports

```bash
python scripts/verify_results.py
python scripts/run_pipeline.py --recorded
```

### Full Model Inference

```bash
python scripts/run_pipeline.py
```

### Optional Embedding Cache

```bash
python scripts/run_pipeline.py --cached
```

### Launch the Application

```bash
python -m streamlit run streamlit_app.py
```

The pipeline downloads the dataset if necessary. New runs are written to separate directories under `outputs/runs/`, including per-class precision, recall and F1, error pairs, family and fold accuracy, rank distributions and margin-coverage tables. Each inference run records the checkpoint hash, dependency versions and timing measurements. The Python pipeline generates the evaluation tables and figures directly.

## Validation

| Comparison | Result |
|---|---:|
| Prompt accuracies matching the recorded results | 10/10 |
| Top-k accuracy metrics matching | 10/10 |
| Top-1 predictions matching | 2,000/2,000 |
| Complete Top-10 rankings matching | 1,999/2,000 |
| Maximum absolute similarity difference | 1.669 × 10⁻⁶ |

The cached CPU benchmark processed all 2,000 clips and ten prompt strategies in **239.81 s**. It preserves all recorded accuracy metrics. One clip has a swap at ranks 9 and 10; the strict numerical comparison at a tolerance of 10⁻⁶ did not pass. The uncached mode remains available as the default. The cached and uncached runtime measurements use different execution environments.

[Validation protocol and diagnostic results](docs/validation.md) · [Cached run summary](reference/validation/cached_run.json)

Run the automated software tests:

```bash
python -m pytest -q
```

[Regression tests — GitHub Actions](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml).

## Reproducibility

The [dataset metadata](data/metadata/), [recorded results](reference/tables/) and [experimental outputs](outputs/) are included. Follow [Installation](#installation), [Usage](#usage) and [Validation](#validation) to reproduce and verify the results.

## Limitations and Future Work

- **Prompt selection:** The same ESC-50 dataset is used to compare prompts and report the best result. A separate evaluation dataset would help assess generalisation.
- **Dataset diversity:** ESC-50 contains 50 predefined classes and short audio clips. Additional datasets and longer recordings could extend the evaluation.
- **Classification:** Similarity scores are not calibrated probabilities. Open-set rejection and recordings containing multiple simultaneous sounds require further investigation.
- **AudioSet mapping:** Some categories have broader meanings than their corresponding ESC-50 labels; the correlations remain exploratory.

## References

1. Piczak, K. J. (2015). [ESC: Dataset for Environmental Sound Classification](https://doi.org/10.1145/2733373.2806390). *ACM Multimedia*. — Environmental sound evaluation dataset.
2. Wu, Y., et al. (2023). [Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](https://arxiv.org/abs/2211.06687). *ICASSP*. — Contrastive audio-text learning and CLAP.
3. Gemmeke, J. F., et al. (2017). [Audio Set: An ontology and human-labeled dataset for audio events](https://doi.org/10.1109/ICASSP.2017.7952261). *ICASSP*. — Audio event ontology and dataset.

## Project Credits

**Author:** Denos Kume · [Project portfolio](https://denoskume.github.io/portfolio/#/projects/clap-zero-shot)
