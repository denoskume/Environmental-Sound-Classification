# Methodology

## Technical Challenges

| Challenge | Approach |
|---|---|
| Sensitivity to prompt wording | Evaluate ten templates on identical audio clips and class labels |
| Uneven classification performance across sound classes | Examine class-wise accuracy, ranked predictions and the similarity margin |
| Repeated audio encoding across prompt strategies | Reuse normalized audio embeddings within one evaluation run |
| Mapping ESC-50 classes to AudioSet categories | Maintain a class-level mapping and compare Pearson and Spearman correlations |
| Reproducibility across execution environments | Verify checkpoint hashes, dependency versions, ranked predictions and numerical differences |

## Methodology

1. Download ESC-50 and validate its metadata and audio inventory.
2. Generate ten text-prompt strategies for the 50 class labels.
3. Compute audio and text embeddings using CLAP with fusion disabled.
4. L2-normalize the embeddings and calculate cosine similarity.
5. Rank the ten most similar classes and evaluate each prompt strategy.
6. Analyse Top-k performance, class-wise accuracy and AudioSet correlations.

<div align="center">
  <img src="images/classification-pipeline.svg" alt="ESC recorded evaluation and live CLAP inference workflows" width="740">
</div>

The optional cached mode reuses audio embeddings across the ten prompts. The mathematical operations used for classification are unchanged. Recorded predictions can also regenerate reports without CLAP inference. Live Classification uses the same pretrained audio-text matching principle on new recordings, without reference labels or accuracy claims.

[Detailed methodology](methodology.md)
