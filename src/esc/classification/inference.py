"""Per-prompt inference, preserving the notebook evaluation order."""
import time
import pandas as pd
from tqdm import tqdm
from esc.classification.embeddings import get_text_embeddings, get_audio_embedding


def evaluate_template(model, meta, classes, template, strategy_name, device, audio_dir, top_k=10, audio_cache=None):
    """
    Evaluate one prompt strategy on ESC-50.

    For each audio sample, this function stores:
    - predicted Top-1 class
    - correctness
    - Top-1 and Top-2 similarity scores
    - confidence margin
    - Top-k ranked classes and similarity scores up to k=10
    """

    import torch

    if not 2 <= top_k <= len(classes):
        raise ValueError('top_k must be between 2 and the number of classes')
    _, text_embed = get_text_embeddings(model, classes, template, device)

    records = []
    start_time = time.time()
    top_k = min(top_k, len(classes))

    for _, row in tqdm(meta.iterrows(), total=len(meta), desc=strategy_name):
        audio_path = audio_dir / row["filename"]
        true_class = row["category"]

        audio_embed = (get_audio_embedding(model, audio_path, device)
                       if audio_cache is None else audio_cache[row['filename']])
        similarity = (audio_embed @ text_embed.T).squeeze(0)

        top_values, top_indices = torch.topk(similarity, k=top_k)
        top_classes = [classes[idx.item()] for idx in top_indices]

        pred_class = top_classes[0]

        record = {
            "filename": row["filename"],
            "true_class": true_class,
            "predicted_class": pred_class,
            "correct": pred_class == true_class,
            "top1_similarity": top_values[0].item(),
            "top2_similarity": top_values[1].item(),
            "margin": top_values[0].item() - top_values[1].item(),
        }

        for rank in range(top_k):
            record[f"top{rank + 1}_class"] = top_classes[rank]
            record[f"top{rank + 1}_similarity"] = top_values[rank].item()

        records.append(record)

    elapsed = time.time() - start_time
    predictions_df = pd.DataFrame(records)
    accuracy = predictions_df["correct"].mean()

    return {
        "strategy": strategy_name,
        "template": template,
        "top1_accuracy": accuracy,
        "total_runtime_seconds": elapsed,
        "runtime_per_audio_seconds": elapsed / len(meta),
        "predictions": predictions_df,
    }
