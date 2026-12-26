from PyQt5.QtGui import QColor, QPainterPath, QPen
from PyQt5.QtWidgets import QGraphicsPathItem

class RobotinoPathItem(QGraphicsPathItem):

    def __init__(self):

        super().__init__()

        pen = QPen(QColor("#C2410C"))
        pen.setWidth(2)
        pen.setCosmetic(True)
        self.setPen(pen)
        self.setZValue(6)

        self.clear()

    def append_position(self, x: float, y: float):

        position = (x, y)
        if position == self._last_position:
            return

        if self._last_position is None:
            self._path.moveTo(x, -y)
        else:
            self._path.lineTo(x, -y)

        self._last_position = position
        self.setPath(self._path)

    def clear(self) -> None:

        self._path = QPainterPath()
        self._last_position = None
        self.setPath(self._path)
