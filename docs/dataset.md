# Dataset

[ESC-50](https://github.com/karoldvl/ESC-50) contains environmental audio recordings distributed evenly across 50 classes.

| Property | Value |
|---|---|
| Number of audio clips | 2,000 |
| Clip duration | 5 seconds |
| Number of classes | 50 |
| Clips per class | 40 |
| Sound families | 5 |
| Clips per family | 400 |
| Prompt strategies evaluated | 10 |

The five sound families include animals, natural soundscapes, human non-speech sounds, domestic sounds, and exterior/urban sounds.

The audio files are downloaded on demand. The class list, metadata preview and recorded predictions are available in [reference/tables/](../reference/tables/). Audio attribution and the manually mapped AudioSet metadata are described in [data/README.md](../data/README.md).

The dataset view includes a two-component PCA of the normalized CLAP embeddings for all 2,000 recordings, fitted without class labels. See the [projection coordinates](../reference/tables/esc50_audio_pca.csv) and [provenance report](../reference/validation/audio_pca.json). Regenerate with `python scripts/build_audio_pca.py`.
