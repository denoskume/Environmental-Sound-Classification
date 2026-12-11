"""Audio and text embeddings with L2 normalization."""
def clean_class_name(class_name):
    """Convert ESC-50 class labels into natural text."""
    return class_name.replace("_", " ")


def normalize(x):
    """L2-normalize embeddings. Dot product then equals cosine similarity."""
    return x / x.norm(dim=-1, keepdim=True)


def get_text_embeddings(model, classes, template, device):
    """Generate text prompts and compute CLAP text embeddings."""
    prompts = [template.format(clean_class_name(c)) for c in classes]

    import torch

    with torch.no_grad():
        text_embed = model.get_text_embedding(prompts, use_tensor=True)

    text_embed = normalize(text_embed.to(device))
    return prompts, text_embed


def get_audio_embedding(model, audio_path, device):
    """Compute CLAP audio embedding for one audio file."""
    import torch

    with torch.no_grad():
        audio_embed = model.get_audio_embedding_from_filelist(
            x=[str(audio_path)],
            use_tensor=True
        )

    audio_embed = normalize(audio_embed.to(device))
    return audio_embed
