# Environmental Sound Classification (ESC)

**Audio Classification · Zero-Shot Learning · Prompt Evaluation**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Tests](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml) [![PyTorch](https://img.shields.io/badge/PyTorch-CLAP-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://environmental-sound-classification-esc.streamlit.app/)

Zero-shot environmental sound classification with **CLAP on ESC-50**, comparing ten text-prompt strategies on the same 2,000 recordings.

**[Interactive Application](https://environmental-sound-classification-esc.streamlit.app/)** · **[Methodology](docs/)** · **[Results](reference/tables/)** · **[Reproduction Guide](docs/)**

---

## Project at a Glance

| Baseline Top-1 | Best Top-1 | Additional correct predictions | Evaluation |
|:---:|:---:|:---:|:---:|
| **83.05%** | **91.15%** | **162** | **2,000 ESC-50 clips** |

Changing the text template from a class name alone (`{}`) to `an audio recording of {}` increased Top-1 accuracy by **8.10 percentage points**. Audio clips, reference labels, and CLAP model weights were held fixed across the comparison.

**Important:** The ten strategies were compared and the best one was selected on these same recordings. The 91.15% score is therefore an in-dataset result, not an independently validated estimate for unseen recordings.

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
- [References and Author](#references-and-author)

---

## Overview

A recording of wind can be compared with the word *wind* or with a description such as *an audio recording of wind*. Although the recording does not change, CLAP encodes these descriptions into different text embeddings. That difference can change which class receives the highest similarity score.

This project investigates **how prompt wording affects zero-shot classification** of environmental sounds. I evaluated ten ways of describing the same 50 classes while keeping the audio, class labels, and pretrained model fixed.

The work focuses on three questions:

1. How does prompt wording affect Top-1 classification accuracy?
2. Which classes benefit from the best-performing prompt, and which remain difficult?
3. How can the recorded results and new audio predictions be explored interactively?

No classifier is trained on ESC-50. The experiment evaluates the alignment between pretrained audio and text embeddings.

## Dataset

[ESC-50](https://github.com/karolpiczak/ESC-50) contains **2,000 five-second environmental audio clips** divided into **50 balanced classes**, with **40 clips per class**.

The classes belong to five broad categories:

- Animals
- Natural soundscapes and water sounds
- Human non-speech sounds
- Interior and domestic sounds
- Exterior and urban noises

The repository stores recorded predictions and benchmark tables. Full inference can download the audio when required. The dataset documentation covers the class distribution and embedding visualization.

## Methodology

### 1. Prepare the audio and labels

The pipeline validates the ESC-50 metadata and the available audio inventory, then associates each recording with its reference class.

### 2. Construct the text prompts

Each of the ten strategies inserts a class name into a template. For example:

- `{}` → `wind`
- `an audio recording of {}` → `an audio recording of wind`
- `a sound clip of {}` → `a sound clip of wind`

Each strategy produces **50 candidate descriptions**, one per ESC-50 class. The same class list is used for every strategy.

### 3. Encode audio and text with CLAP

The experiment uses a pretrained **LAION-CLAP** model through PyTorch, with fusion disabled. Audio and text embeddings are normalized to unit length.

For normalized audio embedding $\mathbf{a}_i$ and text embedding $\mathbf{t}_c$, their similarity is

$$s(i,c)=\mathbf{a}_i^\top\mathbf{t}_c.$$

Because the embeddings are normalized, the dot product is cosine similarity. Each recording is ranked against the 50 candidate descriptions, and the ten highest-scoring classes are retained.

Audio embeddings can be reused across strategies because only the text changes. No additional classifier is fitted.

### 4. Evaluate and visualize

The pipeline compares prompt strategies using Top-k accuracy and class-level results. PCA projects audio embeddings into two dimensions for visualization only; it does not affect classification or ranking.

## Experimental Protocol

All ten prompt strategies use:

- The same **2,000 ESC-50 recordings** and reference labels.
- The same pretrained CLAP model and weights.
- The same 50 candidate classes.
- The same embedding normalization and similarity-based ranking procedure.

Only the wording of the class descriptions changes.

### Evaluation metric

Top-k accuracy measures whether the reference class appears among the first $k$ ranked predictions:

$$\mathrm{Top\text{-}k}=\frac{100}{N}\sum_{i=1}^{N}\mathbf{1}\{y_i\in R_{i,k}\}.$$

Here $N=2{,}000$, $y_i$ is the reference label, and $R_{i,k}$ contains the first $k$ predicted classes. **Top-1** measures the first choice. Class-wise accuracy uses the **40 recordings** belonging to each class.

## Results

### Prompt comparison

| Prompt template | Correct clips | Top-1 accuracy | Change vs. baseline |
|---|---:|---:|---:|
| `{}` | 1,661 | 83.05% | — |
| **`an audio recording of {}`** | **1,823** | **91.15%** | **+8.10 pp** |
| `a sound clip of {}` | 1,752 | 87.60% | +4.55 pp |
| `an environmental sound of {}` | 1,637 | 81.85% | −1.20 pp |

The full experiment compares **ten strategies**. These four examples illustrate that adding words is not automatically beneficial: `an environmental sound of {}` performed below the class-name baseline, whereas `an audio recording of {}` produced the highest observed Top-1 accuracy.

The difference between the baseline and the best template is **162 additional correct predictions** across the same 2,000 clips.

### Class-level results

With the best-performing template:

| Observation | Result |
|---|---:|
| Classes with perfect accuracy | 19 classes at 40/40 |
| Insects | 5/40 |
| Footsteps | 23/40 |
| Wind | 23/40 |

Overall accuracy hides substantial variation between classes. Insects, footsteps, and wind are therefore useful starting points for error analysis. Each additional correct prediction changes a class's accuracy by **2.5 percentage points**, since each class has 40 recordings.

### Interpretation

The experiment demonstrates that **prompt wording is an important experimental variable** in zero-shot audio classification. The gain is attributable to changing the text descriptions under fixed audio and model conditions. It does not imply that the selected prompt will achieve the same accuracy on recordings outside ESC-50.

## Interactive Application

The [Streamlit application](https://environmental-sound-classification-esc.streamlit.app/) provides an interface to explore the recorded benchmark, class-level errors, and predictions for new audio recordings.

Live audio predictions have no reference labels, so the application presents ranked classes rather than claiming an accuracy score for an individual uploaded recording.

## Technologies and Project Structure

| Technology | Role |
|---|---|
| Python 3.12 | Experiment and application code |
| PyTorch, LAION-CLAP | Audio and text embeddings |
| NumPy, pandas | Similarity ranking and evaluation tables |
| scikit-learn | PCA visualization |
| Streamlit, Plotly | Interactive results and audio classification |

The current top-level repository structure is:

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

The reusable package in `src/esc/` covers data handling, model loading, classification, evaluation, and reporting. Scripts provide experiment and verification entry points; the application is launched through `streamlit_app.py`.

## Installation and Usage

**Requirements:** Python 3.12 and Git. Run the commands from the repository root.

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

### Work with recorded results

To check the recorded results and rebuild reporting outputs without downloading model weights:

```bash
python scripts/verify_results.py
python scripts/run_pipeline.py --recorded
```

### Run fresh inference

The first full run may download the ESC-50 audio and the pretrained model checkpoint.

```bash
# Full inference
python scripts/run_pipeline.py

# Reuse audio embeddings within the run
python scripts/run_pipeline.py --cached
```

Generated reports are written under `outputs/runs/`. Compare the resulting prompt rankings and class-level metrics with the recorded benchmark.

### Launch the dashboard

```bash
python -m streamlit run streamlit_app.py
```

## Reproducibility

The repository includes recorded clip-level predictions, benchmark tables, scripts for rebuilding reports, and result verification. Running the recorded-results workflow is a practical first check before downloading audio or model weights.

The experimental comparison is reproducible in principle because the dataset, class labels, model, and prompt strategies are fixed. The selected template was nevertheless evaluated on the same data used to choose it; this limits how its score should be interpreted.

## Limitations and Future Work

### Limitations

- Prompt selection and evaluation use the **same 2,000 recordings**.
- The experiment does not measure performance on an independent audio dataset.
- Each class contains only 40 clips, so class-level percentages change in 2.5-point increments.
- The live application can rank classes for new audio but cannot assign ground-truth accuracy to an unlabeled recording.

### Future work

- Select prompts using four ESC-50 folds and evaluate on the remaining fold.
- Rotate the held-out fold and report the mean and spread of five scores.
- Inspect the highest-ranked alternatives for difficult classes, especially insects.
- Compare the selected prompt on independent environmental audio.

## References and Author

### References

1. [ESC-50 dataset](https://github.com/karolpiczak/ESC-50).
2. [LAION-CLAP](https://github.com/LAION-AI/CLAP).
3. [Project documentation](docs/).

### Author

**[Denos Kume](https://github.com/denoskume)**  
MSc Control and Robotics, Data Science, Signal and Image Processing pathway  
Centrale Nantes, France
