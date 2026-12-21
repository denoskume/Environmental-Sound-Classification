# Results

[Project overview](../README.md) · [Figures](figures.md) · [All result tables](../reference/tables/)

## Overall Classification Performance

Results of the best-performing prompt on the 2,000 ESC-50 recordings.

The model correctly classifies 1,823 recordings at rank one.

## Prompt Strategy Evaluation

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

Captured directly from the Streamlit Prompts view using the recorded ESC-50 experiment. The best prompt improves Top-1 accuracy by **8.10 percentage points** over the class-only baseline.

[Detailed prompt results](../reference/tables/prompt_accuracy_results.csv).

## Class-Level Performance

Nineteen classes achieve 100% Top-1 accuracy. The three most difficult classes are:

| Class | Top-1 accuracy |
|---|---:|
| Insects | 12.50% |
| Footsteps | 57.50% |
| Wind | 57.50% |

Explore class-level accuracy, sound-family performance, ranked predictions and classification errors in the Streamlit dashboard.

[Class-wise results](../reference/tables/classwise_accuracy.csv) · [Prediction data](../reference/tables/predictions_best_prompt.csv).

## AudioSet Correlation Analysis

| Variable | Pearson r | p-value | Spearman rho |
|---|---:|---:|---:|
| AudioSet quality (%) | 0.081 | 0.576 | 0.107 |
| log10(AudioSet videos) | −0.181 | 0.210 | −0.066 |

Neither association is statistically significant at the 5% level. The analysis uses manually mapped AudioSet categories.

[Detailed correlation results](../reference/tables/audioset_all50_correlation_summary.csv).

## Limitations and Future Work

- **Prompt selection:** The same ESC-50 dataset is used to compare prompts and report the best result. A separate evaluation dataset would help assess generalisation.
- **Dataset diversity:** ESC-50 contains 50 predefined classes and short audio clips. Additional datasets and longer recordings could extend the evaluation.
- **Classification:** Similarity scores are not calibrated probabilities. Open-set rejection and recordings containing multiple simultaneous sounds require further investigation.
- **AudioSet mapping:** Some categories have broader meanings than their corresponding ESC-50 labels; the correlations remain exploratory.
