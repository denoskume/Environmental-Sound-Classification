# Environmental Sound Classification · Figures

[Project overview](../README.md) · [Results](results.md) · [All figures](../outputs/figures/) · [Data tables](../reference/tables/)

[Prompt comparison](#prompt-comparison) · [Sound families](#sound-families) · [Classification errors](#classification-errors) · [Workflow](#workflow)

## Prompt comparison

![Top-1 accuracy for all ten prompt templates on ESC-50](../outputs/figures/prompt_performance.svg)

The best template, `an audio recording of {}`, ranks the correct class first for 1,823 of 2,000 clips. The class name alone scores 1,661. The same recordings were used to select and evaluate the template.

[All ten scores](../reference/tables/prompt_accuracy_results.csv) · [Gains over baseline](images/esc-prompt-strategy-results.png) · [Top-k accuracy](../reference/tables/topk_accuracy.csv)

## Sound families

![Top-1 accuracy across five families of 400 recordings each](../outputs/figures/family_accuracy.svg)

Each family contains 400 recordings. With the best prompt, accuracy ranges from 86.25% for animals to 94.00% for domestic sounds.

[Class-level scores](../reference/tables/classwise_accuracy.csv)

## Classification errors

![Most frequent true and predicted class pairs among 177 incorrect predictions](../outputs/figures/error_pairs.svg)

Read each pair from the reference label to the predicted label. The model classified 17 insect recordings as cows and 13 footstep recordings as knocks on a wooden door.

[Inspect the 2,000 predictions](../reference/tables/predictions_best_prompt.csv)

## Workflow

![Audio and text encoding for the recorded evaluation and live classification](images/classification-pipeline.svg)

[Methodology](methodology.md) · [Interactive application](https://environmental-sound-classification-esc.streamlit.app/)
