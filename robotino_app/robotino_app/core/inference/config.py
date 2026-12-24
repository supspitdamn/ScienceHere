from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent.parent.parent.parent / "models"

if not MODEL_DIR.exists():
    raise ValueError(f"Папка не существует. Доступа к весам модели нет по пути:\n{MODEL_DIR}")

SURFACES = ("type_brown", "type_gray", "type_green", "type_table")
COMMANDS = ("m1setvel", "m2setvel", "m3setvel")
INPUT_COLUMNS = COMMANDS + SURFACES
DELTAS = ("vx", "vy", "omega")
MLP_CONFIGS = {
    "velocity": (
        "stage_1",
        (5, 32, 32, 32, 32, 32, 1),
    ),
    "current": (
        "stage_2",
        (7, 64, 64, 64, 64, 3),
    ),
    "slippage": (
        "stage_3",
        (10, 64, 64, 64, 3),
    ),
    "delta": (
        "stage_4",
        (10, 128, 128, 128, 3),
    ),
}
