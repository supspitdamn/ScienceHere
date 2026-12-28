from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)


class RouteEditor(QWidget):
    waypoints_changed = pyqtSignal()

    def __init__(self, map_config: dict, parent=None):
        super().__init__(parent)

        bounds = map_config["map"]["bounds"]
        self._x_bounds = bounds["x"]
        self._y_bounds = bounds["y"]

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["X, м", "Y, м"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)

        self.add_button = QPushButton("Добавить точку")
        self.remove_button = QPushButton("Удалить выбранные")
        self.remove_button.setEnabled(False)

        self.add_button.clicked.connect(lambda: self.add_waypoint())
        self.remove_button.clicked.connect(self.remove_selected_waypoints)
        self.table.itemSelectionChanged.connect(self._update_remove_button)

        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addLayout(buttons)

    def _make_coordinate_input(
        self, value: float, minimum: float, maximum: float
    ) -> QDoubleSpinBox:
        field = QDoubleSpinBox()
        field.setDecimals(3)
        field.setRange(minimum, maximum)
        field.setSingleStep(0.1)
        field.setValue(value)
        return field

    def add_waypoint(self, x: float = 0.0, y: float = 0.0):
        row = self.table.rowCount()
        self.table.insertRow(row)

        x_field = self._make_coordinate_input(x, *self._x_bounds)
        y_field = self._make_coordinate_input(y, *self._y_bounds)

        self.table.setCellWidget(row, 0, x_field)
        self.table.setCellWidget(row, 1, y_field)

        x_field.valueChanged.connect(lambda _value: self.waypoints_changed.emit())
        y_field.valueChanged.connect(lambda _value: self.waypoints_changed.emit())

        self.table.selectRow(row)
        self.waypoints_changed.emit()

    def remove_selected_waypoints(self):
        rows = sorted(
            {index.row() for index in self.table.selectionModel().selectedRows()},
            reverse=True,
        )

        for row in rows:
            self.table.removeRow(row)

        if rows:
            self.waypoints_changed.emit()

    def _update_remove_button(self):
        has_selection = bool(self.table.selectionModel().selectedRows())
        self.remove_button.setEnabled(has_selection)

    def get_waypoints(self) -> list[tuple[float, float]]:
        points = []

        for row in range(self.table.rowCount()):
            x_field = self.table.cellWidget(row, 0)
            y_field = self.table.cellWidget(row, 1)
            points.append((x_field.value(), y_field.value()))

        return points

    def clear(self):
        self.table.setRowCount(0)
        self.waypoints_changed.emit()
