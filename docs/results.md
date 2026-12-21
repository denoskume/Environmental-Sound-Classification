# Results

[Project overview](../README.md) · [Figures](figures.md) · [All result tables](../reference/tables/)

## Best prompt · 2,000 ESC-50 recordings

| Top-1 accuracy | Top-5 accuracy | Correct Top-1 predictions | Gain over class names alone |
|---:|---:|---:|---:|
| 91.15% | 99.00% | 1,823 / 2,000 | +8.10 pp |

[Top-k scores](../reference/tables/topk_accuracy.csv)

## Prompt comparison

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
  <img src="images/esc-prompt-strategy-results.png" alt="Streamlit Prompts view: measured Top-1 accuracy and gain relative to the class-only prompt" width="900">
</div>

[Detailed prompt results](../reference/tables/prompt_accuracy_results.csv)

## Class accuracy · 40 clips per class

**19 of 50 classes** scored 40/40.

| Lowest-scoring classes | Top-1 accuracy |
|---|---:|
| Insects | 12.50% |
| Footsteps | 57.50% |
| Wind | 57.50% |

[Class-wise results](../reference/tables/classwise_accuracy.csv) · [Prediction data](../reference/tables/predictions_best_prompt.csv)

## AudioSet correlations

| Variable | Pearson r | Pearson p-value | Spearman rho | Spearman p-value |
|---|---:|---:|---:|
| AudioSet quality (%) | 0.081 | 0.576 | 0.107 | 0.458 |
| log10(AudioSet videos) | −0.181 | 0.210 | −0.066 | 0.647 |

[Detailed correlation results](../reference/tables/audioset_all50_correlation_summary.csv)
