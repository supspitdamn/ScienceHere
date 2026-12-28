from math import cos, radians, sin

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor, QPainterPath, QPen
from PyQt5.QtWidgets import QGraphicsEllipseItem, QGraphicsPathItem


class TrajectoryItem(QGraphicsPathItem):
    def __init__(self):
        super().__init__()

        color = QColor("#174EA6")

        pen = QPen(color)
        pen.setWidth(2)
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setCosmetic(True)

        self.setPen(pen)
        self.setZValue(5)

        self._marker_radius = 0.08
        self._marker_brush = QBrush(color)
        self._waypoint_markers = []

    def set_route(
        self,
        start: tuple[float, float],
        waypoints: list[tuple[float, float]],
    ):
        path = QPainterPath()

        if waypoints:
            x_start, y_start = start
            path.moveTo(x_start, -y_start)

            for x, y in waypoints:
                path.lineTo(x, -y)

        self.setPath(path)
        self._update_markers(waypoints)

    def _update_markers(self, waypoints: list[tuple[float, float]]):
        radius = self._marker_radius

        while len(self._waypoint_markers) < len(waypoints):
            marker = QGraphicsEllipseItem(
                -radius, -radius, 2 * radius, 2 * radius, self
            )
            marker.setBrush(self._marker_brush)
            marker.setPen(QPen(Qt.PenStyle.NoPen))
            self._waypoint_markers.append(marker)

        for marker, (x, y) in zip(self._waypoint_markers, waypoints):
            marker.setPos(x, -y)
            marker.show()

        for marker in self._waypoint_markers[len(waypoints):]:
            marker.hide()

    def set_plan(
        self,
        speed: float,
        duration: float,
        angle_deg: float,
        start: tuple[float, float] = (0.0, 0.0),
    ):
        
        x_start, y_start = start
        distance = speed * duration
        angle = radians(angle_deg)

        finish = (
            x_start + distance * cos(angle),
            y_start + distance * sin(angle),
        )
        self.set_route(start, [finish])
