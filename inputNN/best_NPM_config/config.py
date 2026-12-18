from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent
SURFACES = ("type_brown", "type_gray", "type_green", "type_table")
COMMANDS = ("m1setvel", "m2setvel", "m3setvel")
INPUT_COLUMNS = COMMANDS + SURFACES
DELTAS = ("vx", "vy", "omega")
MLP_CONFIGS = {
    "velocity": (
        "SETVEL_TO_VEL/MLP_11_5-32-32-32-32-32-1_Adam_0.0001735565808786231_MSELoss_Batch_32",
        (5, 32, 32, 32, 32, 32, 1),
    ),
    "current": (
        "VEL_TO_CUR/MLP_34_7-64-64-64-64-3_Adam_0.0006238342122664613_MSELoss_Batch_64",
        (7, 64, 64, 64, 64, 3),
    ),
    "slippage": (
        "CUR+VEL+SURF_TO_SLIPPAGE/MLP_31_10-64-64-64-3_Adam_0.0009816432611570356_MSELoss_Batch_64",
        (10, 64, 64, 64, 3),
    ),
    "delta": (
        "VEL+SLIP+SURF_TO_DELTA/MLP_17_10-128-128-128-3_Adam_0.0019297113996488578_LogCoshLoss_Batch_128",
        (10, 128, 128, 128, 3),
    ),
}
