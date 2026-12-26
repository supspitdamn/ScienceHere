from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QPen, QBrush
from PyQt5.QtWidgets import QGraphicsLineItem, QGraphicsEllipseItem
from math import radians, sin, cos, pi

class TrajectoryItem(QGraphicsLineItem):

    def __init__(self):

        super().__init__()

        self._color = QColor("#174EA6")
        self._pen = QPen(self._color)
        self._pen.setWidth(2)
        self._pen.setStyle(Qt.PenStyle.DashLine)
        self._pen.setCosmetic(True)
        self.setPen(self._pen)
        self.setZValue(5)

        self._end_point_radius = 0.08
        self._end_point = QGraphicsEllipseItem(-self._end_point_radius,
                                               -self._end_point_radius,
                                               2 * self._end_point_radius,
                                               2 * self._end_point_radius,
                                               self)

        self._end_point.setBrush(QBrush(self._color))
        self._end_point.setPen(QPen(Qt.NoPen))
        self._end_point.hide()


    def set_plan(self, speed: float, duration: float, angle_deg: float, start: tuple[float, float] = (0.0, 0.0)):
        x_start, y_start = start
        distance = speed * duration
        angle = radians(angle_deg)

        x_end = x_start + distance * cos(angle)
        y_end = y_start + distance * sin(angle)

        self.setLine(x_start, -y_start, x_end, -y_end)
        self._end_point.setPos(x_end, -y_end)
        self._end_point.show()
