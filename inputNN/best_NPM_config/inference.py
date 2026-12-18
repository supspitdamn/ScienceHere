from pathlib import Path

import torch

from .config import MLP_CONFIGS, MODEL_DIR
from .models import MLP, MLP_NORM, NPM


def _load_stage(name, model_dir):
    folder, widths = MLP_CONFIGS[name]
    path = model_dir / folder / "MLPconfig.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Файл весов отсутствует: {path}")

    weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
    if name == "delta":
        model = MLP_NORM(*widths)
        # The original normalized MLP used the class name MLP.
        weights = {
            key.replace("_MLP__layers.", "_MLP_NORM__layers.", 1)
            if key.startswith("_MLP__layers.") else key: value
            for key, value in weights.items()
        }
    else:
        model = MLP(*widths)
    model.load_state_dict(weights)
    return model


def load_cascade(model_dir=MODEL_DIR, device="cpu"):
    """Load the pretrained cascade. Its outputs are vx, vy and omega."""
    directory = Path(model_dir)
    model = NPM(
        _load_stage("velocity", directory),
        _load_stage("current", directory),
        _load_stage("slippage", directory),
        _load_stage("delta", directory),
    )
    return model.to(device).eval()
