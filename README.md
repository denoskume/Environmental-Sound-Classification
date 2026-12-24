
# Environmental Sound Classification (ESC)

**Audio Classification · Zero-Shot Learning · Prompt Engineering**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Tests](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml) [![PyTorch](https://img.shields.io/badge/PyTorch-CLAP-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://environmental-sound-classification-esc.streamlit.app/)

Zero-shot environmental sound classification with **CLAP on ESC-50**, comparing ten text-prompt strategies on 2,000 recordings.

**[Interactive Application](https://environmental-sound-classification-esc.streamlit.app/)** · **[Methodology](https://github.com/denoskume/Environmental-Sound-Classification/blob/main/docs/methodology.md)** · **[Code Organization](src/esc/)** · **[Results](docs/results.md)** · **[Figures](docs/figures.md)**

---

## Project at a Glance

| Baseline Top-1 | Best Top-1 | Additional correct clips | Evaluation |
|:---:|:---:|:---:|:---:|
| **83.05%** | **91.15%** | **162** | **2,000 ESC-50 clips** |

Changing the text template from a class name alone (`{}`) to `an audio recording of {}` increased Top-1 accuracy by **8.10 percentage points**. The audio, class labels and pretrained CLAP model remained unchanged.

![Top-1 accuracy for ten ESC-50 prompts and gains over the class-only baseline, from 83.05% to 91.15% for Audio Recording](docs/images/esc-prompt-strategy-results.png)

The best prompt was selected and evaluated using the same recordings. This is an ESC-50 benchmark result, not an independent estimate for unseen audio.

## Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Experimental Protocol](#experimental-protocol)
- [Results](#results)
- [Interactive Application](#interactive-application)
- [Technologies and Project Structure](#technologies-and-project-structure)
- [Installation and Usage](#installation-and-usage)
- [Reproducibility](#reproducibility)
- [Limitations and Future Work](#limitations-and-future-work)
- [References and Project Team](#references-and-project-team)

---

## Overview

A sound can be represented by a class name such as *wind* or by a phrase such as *an audio recording of wind*. CLAP encodes these descriptions into different text embeddings, which can change the similarity ranking even when the audio is identical.

This project investigates **the effect of prompt wording on zero-shot environmental sound classification**. I compared ten prompt strategies under fixed audio and model conditions, then examined class-level errors and made the results accessible through a Streamlit application.

The main questions are:

1. Which wording achieves the highest Top-1 accuracy on ESC-50?
2. Which sound classes remain difficult to recognize?
3. How can the recorded results and new audio predictions be explored interactively?

No classifier is fitted on ESC-50. Classification uses similarities between pretrained audio and text embeddings.

## Dataset

The [ESC-50 dataset](https://github.com/karolpiczak/ESC-50) contains **2,000 five-second recordings** across **50 balanced classes**, with 40 clips per class. Its five broad categories are:

- Animals
- Natural soundscapes and water sounds
- Human non-speech sounds
- Interior and domestic sounds
- Exterior and urban noises

The repository includes saved predictions and benchmark tables. Full inference downloads audio when required.

## Methodology

### 1. Data preparation

The pipeline validates the ESC-50 metadata and audio inventory, then associates each clip with its reference class.

### 2. Prompt construction

Each strategy inserts the same 50 class names into a different template. For example:

| Template | Example for the class `wind` |
|---|---|
| `{}` | `wind` |
| `an audio recording of {}` | `an audio recording of wind` |
| `a sound clip of {}` | `a sound clip of wind` |

Ten strategies are evaluated with identical class labels and recordings.

### 3. CLAP embeddings and classification

A pretrained LAION-CLAP model encodes audio and text, with fusion disabled. Both embeddings are normalized to unit length. For audio embedding $\mathbf{a}_i$ and class-text embedding $\mathbf{t}_c$:

$$s(i,c)=\mathbf{a}_i^{\top}\mathbf{t}_c.$$

The dot product is cosine similarity after normalization. Each clip is ranked against 50 candidate classes, and the ten highest-scoring classes are retained. Audio embeddings can be reused because only the text changes between prompt strategies.

### 4. Visualization

PCA projects audio embeddings into two dimensions for visualization. It does not influence classification or class ranking.

## Experimental Protocol

The comparison holds constant:

- The **2,000 audio recordings** and reference labels.
- The **50 ESC-50 classes**.
- The pretrained CLAP weights.
- Embedding normalization and cosine-similarity ranking.

Only the text-prompt strategy changes.

### Evaluation metric

Top-k accuracy measures whether the reference class is among the first $k$ ranked predictions:

$$\mathrm{Top\text{-}k}=\frac{100}{N}\sum_{i=1}^{N}\mathbf{1}\{y_i\in R_{i,k}\}.$$

Here $N=2{,}000$, $y_i$ is the reference class and $R_{i,k}$ is the set of the first $k$ ranked classes. Class-wise accuracy is calculated over the 40 recordings in each class.

## Results

[All ten prompts](reference/tables/prompt_accuracy_results.csv) · [Sound families](docs/figures.md#sound-families) · [Classification errors](docs/figures.md#classification-errors)

### Prompt comparison

| Prompt template | Correct clips | Top-1 | Change vs. baseline |
|---|---:|---:|---:|
| `{}` | 1,661 | 83.05% | — |
| **`an audio recording of {}`** | **1,823** | **91.15%** | **+8.10 pp** |
| `a sound clip of {}` | 1,752 | 87.60% | +4.55 pp |
| `an environmental sound of {}` | 1,637 | 81.85% | −1.20 pp |

These four examples are drawn from the **ten evaluated strategies**. The best-performing template produced **162 more correct predictions** than the class-name baseline. The environmental-sound wording performed below the baseline, showing that additional context does not always help.

### Class-level results

With the best-performing template:

| Observation | Result |
|---|---:|
| Classes with perfect accuracy | 19 at 40/40 |
| Insects | 5/40 |
| Footsteps | 23/40 |
| Wind | 23/40 |

The class-level results reveal differences hidden by overall accuracy. One additional correct prediction changes a class's accuracy by **2.5 percentage points**, because each class contains 40 clips.

### Interpretation

Prompt wording has a measurable effect under fixed audio and model conditions. The **91.15%** result is the highest observed Top-1 accuracy among the tested strategies, but the template was chosen using the same recordings on which it was evaluated.

## Interactive Application

The [Streamlit application](https://environmental-sound-classification-esc.streamlit.app/) presents the recorded benchmark, class-level errors and predictions for newly supplied audio. Live predictions are displayed as ranked classes; without reference labels, the application does not assign accuracy to individual uploads.

## Technologies and Project Structure

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Audio and text embeddings | PyTorch, LAION-CLAP |
| Numerical analysis | NumPy, pandas |
| PCA visualization | scikit-learn |
| Interactive application | Streamlit, Plotly |

```text
Environmental-Sound-Classification/
├── .github/workflows/
├── .streamlit/
├── app/
├── data/
├── docs/
├── outputs/
├── reference/
├── scripts/
├── src/esc/
├── tests/
├── .gitignore
├── README.md
├── pyproject.toml
├── requirements.txt
└── streamlit_app.py
```

The `src/esc/` package contains the reusable data, model, classification, evaluation and reporting components. `scripts/` contains execution and verification entry points; `streamlit_app.py` launches the application.

## Installation and Usage

**Requirements:** Python 3.12 and Git. Run commands from the repository root.

```bash
git clone https://github.com/denoskume/Environmental-Sound-Classification.git
cd Environmental-Sound-Classification
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### Recorded results

Verify the saved benchmark and rebuild the reporting outputs without downloading model weights:

```bash
python scripts/verify_results.py
python scripts/run_pipeline.py --recorded
```

### Fresh inference

The first run may download the ESC-50 audio and CLAP checkpoint.

```bash
# Full inference
python scripts/run_pipeline.py

# Reuse audio embeddings within the run
python scripts/run_pipeline.py --cached
```

Generated reports are written under `outputs/runs/`.

### Local application

```bash
python -m streamlit run streamlit_app.py
```

## Reproducibility

The repository includes saved clip-level predictions, benchmark tables, experiment scripts and result verification. The recorded-results workflow allows the reporting stage to be checked before running fresh model inference.

The dataset, labels, model and prompt strategies are held fixed for the comparison. Since prompt selection and scoring share the same recordings, the result should be interpreted as an exploratory benchmark rather than a held-out generalization score.

## Limitations and Future Work

### Limitations

- Prompt selection and evaluation use the same 2,000 ESC-50 recordings.
- Performance on an independent audio dataset has not been evaluated.
- Each class has only 40 clips, so its accuracy changes in 2.5-point increments.
- Uploaded recordings have no ground-truth labels, so live predictions cannot be assigned a verified accuracy score.

### Future work

- Select a prompt using four ESC-50 folds and evaluate on the remaining fold.
- Rotate the held-out fold and report the mean and spread of five scores.
- Examine top-ranked alternatives for difficult classes, particularly insects.
- Evaluate the selected prompt on independent environmental audio.

## References and Project Team

### References

1. [ESC-50 dataset](https://github.com/karolpiczak/ESC-50).
2. [LAION-CLAP](https://github.com/LAION-AI/CLAP).
3. [Project documentation](docs/).

### Project team

**Students:** [Denos Kume](https://github.com/denoskume) and [Venkatesh Muthukrishnan](https://www.linkedin.com/in/venkatesh-muthukrishnan-b56084304)  
**Academic supervisors:** [Prof. Sébastien Bourguignon](https://www.linkedin.com/in/sebastien-bourguignon-9461512b2) and [Modan Tailleur](https://linkedin.com/in/modan-tailleur-724b7a10b)  
**Programme:** MSc Control and Robotics, Data Science, Signal and Image Processing pathway, Centrale Nantes
