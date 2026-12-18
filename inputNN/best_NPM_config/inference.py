from copy import deepcopy

import torch

from .config import MLP_CONFIGS, MODEL_DIR, checkpoint_path, recurrent_config
from .models import MLP, MLP_NORM, NPM, ROBLSTM


def load_model(name, model_dir=MODEL_DIR, device="cpu"):
    """Load a ready-to-use model. Cascade returns delta, slip, current, velocity."""
    if name == "cascade":
        return NPM(load_mlp_stages(model_dir, device)).eval()

    path = checkpoint_path(name, model_dir)
    if not path.is_file():
        raise FileNotFoundError(f"Файл весов отсутствует: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if name in MLP_CONFIGS:
        architecture = MLP_NORM if name == "delta" else MLP
        model = architecture(*MLP_CONFIGS[name][3])
        weights = checkpoint["model"]
        if name == "delta":
            # The original normalized MLP used the class name MLP.
            weights = {
                key.replace("_MLP__layers.", "_MLP_NORM__layers.", 1)
                if key.startswith("_MLP__layers.") else key: value
                for key, value in weights.items()
            }
    else:
        config = recurrent_config(name, model_dir)
        params = config["hyperparameters"]
        model = ROBLSTM(
            len(config["input_features"]), params["hidden_dim"],
            len(config["target_columns"]), params["num_layers"], params["dropout"],
        )
        weights = checkpoint

    model.load_state_dict(weights)
    return model.to(device).eval()


def load_mlp_stages(model_dir=MODEL_DIR, device="cpu"):
    velocity = load_model("velocity", model_dir, device)
    return (
        [velocity, deepcopy(velocity), deepcopy(velocity)],
        load_model("current", model_dir, device),
        load_model("slippage", model_dir, device),
        load_model("delta", model_dir, device),
    )
