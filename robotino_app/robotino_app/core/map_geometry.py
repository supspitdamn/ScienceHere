from math import sin, cos, pi, radians, floor, isfinite
from pathlib import Path
import yaml

MAP_CONFIG = Path(__file__).resolve().parents[2] / "config" / "map.yaml"

class OutOfBoundError(ValueError):

    """Центр Robotino покинул пределы карты"""

def surface_at(config : dict, x : float, y : float):

    if not (isfinite(x) and isfinite(y)):

        raise ValueError(f"Положение ({x}, {y}) некорректно")

    map_config = config["map"]
    x_min, x_max = map_config["bounds"]["x"]
    y_min, y_max = map_config["bounds"]["y"]
    cell_size = map_config["cell_size"]
    cells = map_config["cells"]

    if not (x_min <= x <= x_max and y_min <= y <= y_max):

        raise OutOfBoundError(f"Robotino покинул пределы полигона в точке ({x}, {y})")

    column = min(floor((x - x_min) / cell_size), len(cells[0]) - 1)
    row_from_bottom = min(floor((y - y_min) / cell_size), len(cells) - 1)
    row = len(cells) - 1 - row_from_bottom

    return cells[row][column]

if __name__ == "__main__":

    with MAP_CONFIG.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    print(surface_at(config, 0.0, 0.0))
