# Methodology

ESC-50 contains 2,000 clips from 50 classes. Ten text templates are applied to the sorted class labels. The CLAP model is loaded with fusion disabled using the published non-fusion default checkpoint, with an explicit SHA-256 check in new runs. Audio and text embeddings are L2-normalized; their dot product gives cosine similarity. The top ten classes are ranked for each clip.

The highest-scoring prompt is selected on the same ESC-50 dataset used to measure performance. Its saved predictions support per-class and Top-k analysis. Pearson and Spearman correlations compare the class-level accuracy with manually recorded AudioSet quality and log10 video counts.

The first refactor preserves one audio encoding per sample and prompt strategy. Caching or batching is a separate change. The precise historical checkpoint, dependency versions and dataset revision were not recorded. Full inference equivalence must be measured before changing the implementation.

## Embedding reuse

The optional cached mode encodes each audio file once per run and reuses the normalized embedding for each prompt strategy. Both modes use the same dot product and top-k operation on individual audio embeddings. The cache is scoped to the current model and dataset in memory. The default uncached mode remains available for comparison. Shared audio encoding time is reported separately from per-prompt matching time; total benchmark time includes both.
