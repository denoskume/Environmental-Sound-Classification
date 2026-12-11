"""Run-local embeddings: no reuse across models, datasets or executions."""
from time import perf_counter

from tqdm import tqdm

from esc.classification.embeddings import get_audio_embedding


def build_audio_cache(model, meta, device, audio_dir):
    if meta.empty or not meta.filename.is_unique:
        raise ValueError("Cache requires unique, nonempty audio filenames")
    start = perf_counter()
    cache = {
        filename: get_audio_embedding(model, audio_dir / filename, device)
        for filename in tqdm(meta.filename, desc="Audio embeddings")
    }
    return cache, perf_counter() - start
