"""Load the notebook's CLAP model configuration."""
def load_model(checkpoint=None):
    import laion_clap
    import torch

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = laion_clap.CLAP_Module(enable_fusion=False)
    if checkpoint is None:
        model.load_ckpt()
    else:
        model.load_ckpt(ckpt=str(checkpoint))
    model = model.to(device)
    model.eval()
    return model, device
