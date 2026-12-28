from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QWidget,
)

from .csv_export import export_motor_samples
from .interaction import (
    ExportCSVButton,
    HideRobotinoButton,
    PauseButton,
    ResetButton,
    SelectSpeed,
    StartButton,
)
from .map import MapView
from .path import RobotinoPathItem
from .plots.motor_plots import MotorPlotsWidget
from .robotino import RobotinoImg
from .route_editor import RouteEditor
from .trajectory import TrajectoryItem


class MainWindow(QMainWindow):
    route_requested = pyqtSignal(float, object)
    resume_requested = pyqtSignal()
    reset_requested = pyqtSignal()
    pause_requested = pyqtSignal()

    def __init__(self, map_config: dict, robotino_config: dict):
        super().__init__()

        self._resume_pending = False
        self.setWindowTitle("Robotino")
        self.resize(900, 600)

        self.map_view = MapView(map_config)
        self.robotino = RobotinoImg(robotino_config)
        self.trajectory = TrajectoryItem()
        self.robotino_path = RobotinoPathItem()
        self.motor_plots = MotorPlotsWidget()

        scene = self.map_view.scene()
        scene.addItem(self.robotino)
        scene.addItem(self.trajectory)
        scene.addItem(self.robotino_path)
        self.update_robotino_position(0.0, 0.0)

        selector = self.motor_plots.motor_selector
        selector.currentIndexChanged.connect(self.robotino.highlight_wheel)
        self.robotino.highlight_wheel(selector.currentIndex())

        self.speed = SelectSpeed()
        self.route_editor = RouteEditor(map_config)
        self.route_editor.waypoints_changed.connect(self.update_route_preview)

        self.start_button = StartButton()
        self.pause_button = PauseButton()
        self.reset_button = ResetButton()
        self.hide_robotino_button = HideRobotinoButton()
        self.save_csv_button = ExportCSVButton()

        self.start_button.clicked.connect(self.on_start_clicked)
        self.pause_button.clicked.connect(self.on_pause_clicked)
        self.reset_button.clicked.connect(self.on_reset_clicked)
        self.hide_robotino_button.clicked.connect(self.on_hide_robotino_clicked)
        self.save_csv_button.clicked.connect(self.on_save_csv_clicked)

        self.pause_button.setEnabled(False)
        self.hide_robotino_button.setText("Скрыть Robotino")
        self.save_csv_button.setText("Сохранить CSV")

        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.pause_button)
        buttons.addWidget(self.reset_button)

        panel = QWidget()
        form = QFormLayout(panel)
        form.addRow("Скорость", self.speed)
        form.addRow(QLabel("Точки маршрута"))
        form.addRow(self.route_editor)
        form.addRow(buttons)
        form.addRow(self.hide_robotino_button)
        form.addRow(self.save_csv_button)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(self.map_view, 1)
        layout.addWidget(panel)
        layout.addWidget(self.motor_plots, 1)
        self.setCentralWidget(central)

    def on_start_clicked(self):
        if self._resume_pending:
            self._resume_pending = False
            self.motor_plots.resume()
            self.resume_requested.emit()
            self.pause_button.setEnabled(True)
            return

        points = self.route_editor.get_waypoints()
        speed = self.speed.value()

        if not points or speed <= 0.0:
            QMessageBox.information(
                self, "Маршрут", "Добавь точки и задай скорость больше нуля."
            )
            return

        # Перед запуском строим план от текущего центра Robotino.
        self.update_route_preview()
        self.route_requested.emit(speed, points)
        self.pause_button.setEnabled(True)

    def on_pause_clicked(self):
        self._resume_pending = True
        self.motor_plots.pause()
        self.pause_requested.emit()
        self.pause_button.setEnabled(False)

    def on_reset_clicked(self):
        # Очищаем маршрут и след, запрашиваем сброс позиции, затем чистим графики.
        self._resume_pending = False
        self.route_editor.clear()
        self.robotino_path.clear()
        self.reset_requested.emit()
        self.pause_button.setEnabled(False)
        self.motor_plots.clear()

    def on_hide_robotino_clicked(self):
        visible = not self.robotino.isVisible()
        self.robotino.setVisible(visible)
        self.hide_robotino_button.setText(
            "Скрыть Robotino" if visible else "Показать Robotino"
        )

    def on_save_csv_clicked(self):
        samples = self.motor_plots.get_samples()
        if not samples:
            QMessageBox.information(
                self, "Сохранить CSV", "Пока нет данных заезда."
            )
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить историю заезда",
            "robotino_run.csv",
            "CSV (*.csv)",
        )
        if not filename:
            return

        if not filename.lower().endswith(".csv"):
            filename += ".csv"

        try:
            export_motor_samples(filename, samples)
        except OSError as error:
            QMessageBox.warning(self, "Не удалось сохранить CSV", str(error))

    def update_robotino_position(self, x: float, y: float):
        self._robotino_position = (x, y)
        self.robotino.set_pose(x, y, 0.0)
        self.robotino_path.append_position(x, y)

    def update_motor_plots(self, msg):
        self.motor_plots.append_state(msg)

    def update_route_preview(self):
        self.trajectory.set_route(
            start=self._robotino_position,
            waypoints=self.route_editor.get_waypoints(),
        )
