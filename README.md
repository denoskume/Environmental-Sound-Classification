# Environmental Sound Classification (ESC)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Regression tests](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml) [![PyTorch](https://img.shields.io/badge/PyTorch-CLAP-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://environmental-sound-classification-esc.streamlit.app/)

[Live application](https://environmental-sound-classification-esc.streamlit.app/) · [Methodology](docs/approach.md) · [Results](docs/results.md) · [Reproduction steps](docs/getting-started.md)

---

## 1. Project Overview

How much can a few words change the way a model classifies sound? This project compares ten ways to describe the same 50 environmental sounds to a pretrained CLAP model. The recordings, class labels and model weights stay fixed.

> **Key result**  
> Replacing the class name alone with `an audio recording of {}` raised Top-1 accuracy from **83.05% to 91.15%**. That is a net gain of **162 correct predictions** across 2,000 clips. The same clips were used to select and score the winning template.

![Top-1 accuracy for ten prompt strategies and gains over class names alone](docs/images/esc-prompt-strategy-results.png)

## 2. Problem Statement

A recording of wind can be compared with the word “wind” or with a phrase such as “an audio recording of wind”. CLAP represents these descriptions as different points in its embedding space. Changing the description can change which class ranks first, even when the audio is identical.

**Research question** — Which wording gives the highest Top-1 accuracy on ESC-50, and which sounds remain difficult to identify?

## 3. Objectives

- Establish a baseline using the class names alone.
- Compare ten prompt strategies under the same conditions.
- Inspect errors by class and let users try new recordings in the application.

## 4. Technologies Used

| Tool | Role |
|---|---|
| Python 3.12, PyTorch, LAION-CLAP | Encode audio clips and text descriptions |
| NumPy, pandas | Rank predictions and summarize errors |
| scikit-learn | Project audio embeddings into two dimensions with PCA |
| Streamlit, Plotly | Explore the recorded benchmark and classify new audio |

## 5. Dataset

[ESC-50](https://github.com/karoldvl/ESC-50) contains **2,000 five-second clips** in **50 balanced classes**. Each class contributes 40 clips. The five families cover animals, natural soundscapes, human non-speech sounds, domestic sounds and urban environments.

The [dataset notes](docs/dataset.md) describe the class distribution and PCA visualization. The repository includes saved predictions. Full inference downloads the audio if needed.

## 6. Project Structure

| Location | Responsibility |
|---|---|
| [src/esc/](src/esc/) | Data handling, model loading, classification, evaluation and reporting |
| [scripts/](scripts/) | Run experiments, rebuild reports and verify results |
| [reference/tables/](reference/tables/) | Recorded predictions and benchmark tables |
| [streamlit_app.py](streamlit_app.py) | Launch the interactive application |
| [docs/](docs/) | Dataset, methodology, results and reproducibility guides |

## 7. Methodology

![Recorded evaluation and live classification workflows](docs/images/classification-pipeline.svg)

1. Validate the ESC-50 metadata and audio inventory.
2. Insert each class name into each template to build 50 candidate descriptions per strategy.
3. Encode audio and text with pretrained CLAP, with fusion disabled. No classifier is fitted on ESC-50.
4. Normalize both embeddings to unit length. Their dot product then gives cosine similarity.
5. Rank the 50 candidates for each recording and retain the ten highest scores.

The [pipeline](src/esc/pipeline.py) can reuse audio embeddings because only the text changes between strategies. PCA is used for visualization and has no role in ranking the labels.

## 8. Experiments and Evaluation

Each strategy produces one ranking per clip. Top-k accuracy measures how often the reference class appears among the first k predictions.

$$
\mathrm{Top\text{-}k}=\frac{100}{N}\sum_{i=1}^{N}\mathbf{1}\{y_i\in R_{i,k}\}
$$

Here, $N$ is the number of clips, $y_i$ is the reference label and $R_{i,k}$ contains the first $k$ ranked classes. Top-1 measures the first choice. Class-wise accuracy uses only the 40 clips belonging to each class.

## 9. Results and Discussion

| Template | Correct clips | Top-1 | Change vs. baseline |
|---|---:|---:|---:|
| `{}` | 1,661 | 83.05% | — |
| `an audio recording of {}` | 1,823 | **91.15%** | +8.10 pp |
| `a sound clip of {}` | 1,752 | 87.60% | +4.55 pp |
| `an environmental sound of {}` | 1,637 | 81.85% | −1.20 pp |

The most explicit reference to environmental sound scored below the baseline. Adding context helped only for some phrasings. The [full comparison](reference/tables/prompt_accuracy_results.csv) covers all ten strategies.

With the winning prompt, **19 classes** scored 40/40. Insects scored **5/40**, while footsteps and wind each scored **23/40**. These differences make the [class-wise results](reference/tables/classwise_accuracy.csv) useful for deciding which errors to inspect first.

## 10. Installation

Use Python 3.12. From a terminal, clone the repository and create an isolated environment.

```bash
git clone https://github.com/denoskume/Environmental-Sound-Classification.git
cd Environmental-Sound-Classification
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then install the [dependencies](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

## 11. Usage

Run commands from the repository root. Start with the recorded results to check the reporting workflow without downloading model weights.

```bash
python scripts/verify_results.py
python scripts/run_pipeline.py --recorded
```

For fresh predictions, run **one** of the following commands. The first run may download ESC-50 and the model checkpoint.

| Mode | Command |
|---|---|
| Full inference | `python scripts/run_pipeline.py` |
| Reuse audio embeddings within the run | `python scripts/run_pipeline.py --cached` |
| Launch the dashboard | `python -m streamlit run streamlit_app.py` |

Look under `outputs/runs/` for generated reports. Compare the prompt rankings and class-level scores with the [recorded results](docs/results.md). See the [execution guide](docs/getting-started.md) for environment details.

## 12. Challenges and Limitations

- Prompt selection and evaluation share the same recordings. The winning score may overestimate performance on new audio.
- Each class has 40 examples. One additional correct prediction changes its accuracy by 2.5 percentage points.
- Live recordings have no reference labels. The application displays predictions without assigning an accuracy score to them.

## 13. Future Improvements

Select the template on four ESC-50 folds and score it on the remaining fold. Rotate the held-out fold and report the mean and spread of the five scores. Inspect the highest-ranked alternatives for misclassified insect sounds.

## 14. Key Learnings

Prompt wording is an experimental variable. Keeping the audio fixed makes its effect measurable, while class-level counts reveal errors hidden by overall accuracy.

## 15. References

- [ESC-50 dataset and attribution](https://github.com/karoldvl/ESC-50)
- [CLAP model and pretraining study](https://arxiv.org/abs/2211.06687)
- [References and credits](docs/references.md)

## 16. Author

### Denos Kume

**MSc Control and Robotics**  
Data Science, Signal and Image Processing  
École Centrale de Nantes, France

[GitHub](https://github.com/denoskume) · [LinkedIn](https://www.linkedin.com/in/denoskume)

### License

The [MIT License](LICENSE) covers the original code by Denos Kume. It excludes other contributors’ work and third-party material. ESC-50 recordings, AudioSet metadata and model weights retain their own terms. See the [dataset notes](data/README.md).
