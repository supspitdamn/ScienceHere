import json
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent
SURFACES = ("type_brown", "type_gray", "type_green", "type_table")
COMMANDS = ("m1setvel", "m2setvel", "m3setvel")
VELOCITIES = ("m1vel", "m2vel", "m3vel")
CURRENTS = ("m1cur", "m2cur", "m3cur")
SLIPS = ("w1slip", "w2slip", "w3slip")
DELTAS = ("vx", "vy", "omega")
MLP_CONFIGS = {
    "velocity": (
        "SETVEL_TO_VEL/MLP_11_5-32-32-32-32-32-1_Adam_0.0001735565808786231_MSELoss_Batch_32",
        ("msetvel",) + SURFACES, ("mvel",), (5, 32, 32, 32, 32, 32, 1),
    ),
    "current": (
        "VEL_TO_CUR/MLP_34_7-64-64-64-64-3_Adam_0.0006238342122664613_MSELoss_Batch_64",
        VELOCITIES + SURFACES, CURRENTS, (7, 64, 64, 64, 64, 3),
    ),
    "slippage": (
        "CUR+VEL+SURF_TO_SLIPPAGE/MLP_31_10-64-64-64-3_Adam_0.0009816432611570356_MSELoss_Batch_64",
        CURRENTS + VELOCITIES + SURFACES, SLIPS, (10, 64, 64, 64, 3),
    ),
    "delta": (
        "VEL+SLIP+SURF_TO_DELTA/MLP_17_10-128-128-128-3_Adam_0.0019297113996488578_LogCoshLoss_Batch_128",
        VELOCITIES + SLIPS + SURFACES, DELTAS, (10, 128, 128, 128, 3),
    ),
}
RNN_FOLDERS = {"x": "X", "y": "Y", "phi": "Phi"}
MODEL_NAMES = ("cascade", *MLP_CONFIGS, *RNN_FOLDERS)


def recurrent_config(name, model_dir=MODEL_DIR):
    with (Path(model_dir) / RNN_FOLDERS[name] / "best_model_params.json").open(encoding="utf-8") as file:
        return json.load(file)


def model_io(name, model_dir=MODEL_DIR):
    """Return input columns, output columns, and the window size."""
    if name == "cascade":
        return COMMANDS + SURFACES, VELOCITIES + CURRENTS + SLIPS + DELTAS, 1
    if name in MLP_CONFIGS:
        _, inputs, outputs, _ = MLP_CONFIGS[name]
        return inputs, outputs, 1
    config = recurrent_config(name, model_dir)
    return config["input_features"], config["target_columns"], config["hyperparameters"]["sequence_length"]


def checkpoint_path(name, model_dir=MODEL_DIR):
    if name in MLP_CONFIGS:
        return Path(model_dir) / MLP_CONFIGS[name][0] / "MLPconfig.pth"
    return Path(model_dir) / RNN_FOLDERS[name] / "best_RNN_config.pth"
