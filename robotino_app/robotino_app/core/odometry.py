from math import sin, cos, radians

def calculate_position(x : float, y : float, vx : float, vy : float, dt : float, yaw : float = 0.0) -> list[float]:

    return (
        x + vx * dt,
        y + vy * dt
    )
