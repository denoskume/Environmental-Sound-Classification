# Environmental Sound Classification (ESC)

A zero-shot environmental sound classification pipeline using pretrained CLAP audio-text embeddings to evaluate ten prompt strategies on the ESC-50 dataset.

## Overview

Environmental sounds vary across classes, acoustic conditions and recording contexts. Zero-shot classification with pretrained contrastive audio-text embeddings compares recordings against natural-language class descriptions without training a task-specific classifier. The wording of these descriptions can affect classification performance.

## Objective

Evaluate ten text-prompt strategies using CLAP on ESC-50, analyse Top-k and class-level recognition performance, and investigate the relationship between classification accuracy and AudioSet metadata. Compare recorded and cached inference results to assess reproducibility and computational performance.

## Project Highlights

| Top-1 accuracy | Top-5 accuracy | Audio clips | Classes |
|:---:|:---:|:---:|:---:|
| **91.15%** | **99.00%** | **2,000** | **50** |

Recorded results for the best of ten prompt strategies evaluated on ESC-50. The best prompt improves Top-1 accuracy by 8.10 percentage points over the class-only baseline of 83.05%. See [Results](results.md#results) and [Limitations and Future Work](results.md#limitations-and-future-work) for the evaluation scope.

## Documentation

- [Getting started](getting-started.md)
- [Dataset](dataset.md)
- [Methodology](approach.md)
- [Results](results.md)
- [Developer guide](developer-guide.md)
- [Demo](demo.md)
- [References](references.md)

