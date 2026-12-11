# Methodology

ESC-50 contains 2,000 clips from 50 classes. Ten text templates are applied to the sorted class labels. The CLAP model is loaded with fusion disabled using the published non-fusion default checkpoint, with an explicit SHA-256 check in new runs. Audio and text embeddings are L2-normalized; their dot product gives cosine similarity. The top ten classes are ranked for each clip.

The highest-scoring prompt is selected on the same ESC-50 dataset used to measure performance. Its saved predictions support per-class and Top-k analysis. Pearson and Spearman correlations compare the class-level accuracy with manually recorded AudioSet quality and log10 video counts.

The checkpoint hash and dependency versions are recorded for model inference. The notebook does not specify the exact checkpoint digest or dataset revision.

## Embedding reuse

The optional cached mode encodes each audio file once per run and reuses the normalized embedding for each prompt strategy. Both modes use the same dot product and top-k operation on individual audio embeddings. The cache is scoped to the current model and dataset in memory. The default uncached mode remains available for comparison. Shared audio encoding time is reported separately from per-prompt matching time; total benchmark time includes both.

## Diagnostic analysis

ESC-50 filename targets and fold identifiers identify the five sound families and five dataset folds. Precision, recall, F1, confusion pairs, true-class rank and margin-based coverage are calculated directly from the 2,000 ranked predictions. The waveform and power spectrogram use the selected WAV recording, with a Hann window of 1,024 samples and 75% overlap.
