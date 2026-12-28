from math import cos, degrees, radians, sin

from PyQt5.QtGui import QBrush, QColor, QPen
from PyQt5.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItemGroup,
    QGraphicsLineItem,
)


class RobotinoImg(QGraphicsItemGroup):
    def __init__(self, config: dict):
        super().__init__()

        robotino_cfg = config["robotino"]
        self._diameter = robotino_cfg["body"]["diameter"]
        self._height = robotino_cfg["body"]["height"]
        self._wheelbase_radius = robotino_cfg["wheelbase_radius"]
        self._wheels = robotino_cfg["wheels"]
        self._wheel_radius = robotino_cfg["wheel_radius"]

        radius = self._diameter / 2

        pen = QPen(QColor("#202428"))
        pen.setCosmetic(True)

        body = QGraphicsEllipseItem(
            -radius, -radius, self._diameter, self._diameter
        )
        body.setPen(pen)
        body.setBrush(QBrush(QColor("#3498DB")))
        self.addToGroup(body)

        heading = QGraphicsLineItem(0, 0, radius * 1.3, 0)
        heading.setPen(pen)
        self.addToGroup(heading)

        self._wheel_items = []
        self._wheel_brush = QBrush(QColor("#444B52"))
        self._selected_wheel_brush = QBrush(QColor("#FFB000"))
        wheel_diameter = 2 * self._wheel_radius

        for wheel in self._wheels:
            angle = radians(wheel["angle"])
            cx = self._wheelbase_radius * cos(angle)
            cy = -self._wheelbase_radius * sin(angle)

            wheel_item = QGraphicsEllipseItem(
                cx - self._wheel_radius,
                cy - self._wheel_radius,
                wheel_diameter,
                wheel_diameter,
            )
            wheel_item.setPen(pen)
            wheel_item.setBrush(self._wheel_brush)
            self.addToGroup(wheel_item)
            self._wheel_items.append(wheel_item)

        self.setZValue(10)

    def set_pose(self, x: float, y: float, yaw: float = 0.0):
        self.setPos(x, -y)
        self.setRotation(-degrees(yaw))

    def highlight_wheel(self, selected_index: int):
        for index, wheel_item in enumerate(self._wheel_items):
            brush = (
                self._selected_wheel_brush
                if index == selected_index
                else self._wheel_brush
            )
            wheel_item.setBrush(brush)
