import numpy as np
from pathlib import Path

from robotino_app.core.config import load_config


config_path = Path(__file__).resolve().parent.parent.parent /"config"/"robotino.yaml"

def build_kinematics_matrix():

    try:

        robotino = load_config(config_path)

    except FileNotFoundError:

        raise RuntimeError(f"Ошибка чтения конфигурации Robotino. Проверь путь конфига. Сейчас: \n{config_path}")

    angles = [None] * 3

    for i, wheel in enumerate(robotino["wheels"]):
        angle = wheel["angle"]

        if not isinstance(angle, (int, float)):
            raise ValueError(
                "Ошибка в конфигурации Robotino. Угол не число"
            )

        angles[i] = angle

    if len(angles) != 3:
        raise ValueError(
            "Ошибка в конфигурации Robotino. Должно быть три колеса"
        )

    L = robotino["wheelbase_radius"]
    R = robotino["wheel_radius"]

    if not isinstance(L, (int, float)):
        raise ValueError(
            "Расстояние от центра платформы до колеса не число"
        )

    if not isinstance(R, (int, float)):
        raise ValueError("Радиус колеса не число")

    if L <= 0:
        raise ValueError(
            "Расстояние от центра платформы до колеса должно быть больше нуля"
        )

    if R <= 0:
        raise ValueError("Радиус колеса должен быть больше нуля")

    mtr = np.array(
    [
        [-np.sin(np.deg2rad(angles[0])), np.cos(np.deg2rad(angles[0])), L],
        [-np.sin(np.deg2rad(angles[1])), np.cos(np.deg2rad(angles[1])), L],
        [-np.sin(np.deg2rad(angles[2])), np.cos(np.deg2rad(angles[2])), L]
    ],
    dtype=float,) / R

    return 25 * mtr

KINEMATIC_MATRIX = build_kinematics_matrix()

def convert2wheels(vx: float, vy: float, w: float) -> np.ndarray:
    """Пересчитать скорости платформы в скорости колёс\n
       ------
       **vx - м/c**\n
       **vy - м/c**\n
       **w - рад/с**\n
       ------
       **np.ndarray[i] - рад/c**\n
    """
    if not isinstance(vx, (int, float, np.number)):
        raise ValueError("Скорость по оси X не является числом")

    if not isinstance(vy, (int, float, np.number)):
        raise ValueError("Скорость по оси Y не является числом")

    if not isinstance(w, (int, float, np.number)):
        raise ValueError("Вращение робота W не является числом")

    velocity = np.array([vx, vy, w], dtype=float)

    msetvels = KINEMATIC_MATRIX @ velocity

    return msetvels


if __name__ == "__main__":

    print(KINEMATIC_MATRIX)
    print(convert2wheels(0.1, 0.0, 0.0))
