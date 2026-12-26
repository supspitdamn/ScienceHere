from PyQt5.QtCore import QRectF, Qt
from PyQt5.QtGui import QBrush, QColor, QPen
from PyQt5.QtWidgets import QGraphicsScene, QGraphicsView, QGraphicsItem
from pathlib import Path

MAP_CONFIG = Path(__file__).resolve().parent.parent.parent / "config" / "map.yaml"

if not MAP_CONFIG.exists():

    raise RuntimeError(f"Конфигурация карты не найдена по пути: {MAP_CONFIG}")

class MapView(QGraphicsView):
    SURFACE_COLORS = {
        1: "#A86F45",  # BROWN
        2: "#A8ADB4",  # GRAY
        3: "#79A66A",  # GREEN
        4: "#E5CF9A",  # TABLE
    }

    def __init__(self, config, parent=None):

        super().__init__(parent)

        self._zoom = 1.0
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

        map_config = config["map"]
        x_min, x_max = map_config["bounds"]["x"]
        y_min, y_max = map_config["bounds"]["y"]
        cell_size = map_config["cell_size"]

        # Ось Y сцены Qt направлена вниз.
        field = QRectF(x_min, -y_max, x_max - x_min, y_max - y_min)

        scene = QGraphicsScene(self)
        self.setScene(scene)

        margin = cell_size / 3
        scene.setSceneRect(field.adjusted(-margin, -margin, margin, margin))

        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        cell_pen = QPen(QColor("#5C6065"))
        cell_pen.setCosmetic(True)

        for row, surfaces in enumerate(map_config["cells"]):
            for col, surface_id in enumerate(surfaces):
                x = field.left() + col * cell_size
                y = field.top() + row * cell_size
                brush = QBrush(QColor(self.SURFACE_COLORS[surface_id]))
                scene.addRect(x, y, cell_size, cell_size, cell_pen, brush)

        outline = QPen(QColor("#202428"))
        outline.setCosmetic(True)
        outline.setWidth(2)
        scene.addRect(field, outline)

        radius = cell_size * 0.05
        origin_brush = QBrush(QColor("#202428"))
        scene.addEllipse(
            -radius, -radius, 2 * radius, 2 * radius, outline, origin_brush
        )

        axis_color = QColor("#252A30")

        axis_pen = QPen(axis_color)
        axis_pen.setWidth(2)
        axis_pen.setCosmetic(True)

        x_tip = x_max
        y_tip = -y_max  # Верхняя граница в координатах сцены Qt.
        arrow_length = cell_size * 0.13
        arrow_half_width = cell_size * 0.06

        axis_segments = [
            (x_min, 0, x_tip, 0),                         # Ось X
            (0, -y_min, 0, y_tip),                        # Ось Y
            (x_tip, 0, x_tip - arrow_length, arrow_half_width),
            (x_tip, 0, x_tip - arrow_length, -arrow_half_width),
            (0, y_tip, arrow_half_width, y_tip + arrow_length),
            (0, y_tip, -arrow_half_width, y_tip + arrow_length),
        ]

        for x1, y1, x2, y2 in axis_segments:
            line = scene.addLine(x1, y1, x2, y2, axis_pen)
            line.setZValue(1)

        offset = cell_size * 0.08
        for text, x, y in (
            ("+X", x_tip - arrow_length, offset),
            ("+Y", offset, y_tip),
            ("(0, 0)", offset, offset),
        ):
            label = scene.addSimpleText(text)
            label.setBrush(QBrush(axis_color))
            label.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            label.setPos(x, y)
            label.setZValue(1)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        self.scale(self._zoom, self._zoom)

    def wheelEvent(self, event):

        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return

        factor = 1.15 ** (delta / 120)
        new_zoom = max(1.0, min(8.0, self._zoom * factor))
        scale_factor = new_zoom / self._zoom

        self.scale(scale_factor, scale_factor)
        self._zoom = new_zoom
        event.accept()
