from math import atan2, degrees, hypot, isfinite


def build_segments(start: tuple[float, float], waypoints: list[tuple[float, float]], velocity: float) -> list[tuple[float, float, float]]:
    """Вернуть список отрезков в формате (угол, время, скорость)."""
    if not isfinite(velocity) or velocity <= 0.0:
        raise ValueError("Скорость должна быть положительной")

    points = [start, *waypoints]
    if any(not (isfinite(x) and isfinite(y)) for x, y in points):
        raise ValueError("Координаты маршрута должны быть конечными числами")

    segments = []
    for (x_start, y_start), (x_end, y_end) in zip(points, points[1:]):
        dx = x_end - x_start
        dy = y_end - y_start
        distance = hypot(dx, dy)

        if distance <= 1e-9:
            continue

        direction_deg = degrees(atan2(dy, dx))
        duration = distance / velocity
        segments.append((direction_deg, duration, velocity))

    return segments
