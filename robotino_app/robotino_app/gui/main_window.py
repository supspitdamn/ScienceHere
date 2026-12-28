from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QMainWindow, QWidget

from .interaction import (
    HideRobotinoButton,
    PauseButton,
    ResetButton,
    SelectAngle,
    SelectDuration,
    SelectSpeed,
    StartButton,
)
from .map import MapView
from .path import RobotinoPathItem
from .robotino import RobotinoImg
from .trajectory import TrajectoryItem

from .plots.motor_plots import MotorPlotsWidget


class MainWindow(QMainWindow):
    start_requested = pyqtSignal(str, float, float, float)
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

        scene = self.map_view.scene()
        scene.addItem(self.robotino)
        scene.addItem(self.trajectory)
        scene.addItem(self.robotino_path)

        self.update_robotino_position(0.0, 0.0)
        self.trajectory.hide()

        self.speed = SelectSpeed()
        self.duration = SelectDuration()
        self.angle = SelectAngle()

        angle_value = QLabel(f"{self.angle.value()}°")
        self.angle.valueChanged.connect(
            lambda value: angle_value.setText(f"{value}°")
        )

        angle_row = QHBoxLayout()
        angle_row.addWidget(self.angle, 1)
        angle_row.addWidget(angle_value)

        self.start_button = StartButton()
        self.pause_button = PauseButton()
        self.reset_button = ResetButton()
        self.hide_robotino_button = HideRobotinoButton()

        self.start_button.clicked.connect(self.on_start_clicked)
        self.pause_button.clicked.connect(self.on_pause_clicked)
        self.reset_button.clicked.connect(self.on_reset_clicked)
        self.hide_robotino_button.clicked.connect(self.on_hide_robotino_clicked)

        self.pause_button.setEnabled(False)
        self.hide_robotino_button.setText("Скрыть Robotino")

        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.pause_button)
        buttons.addWidget(self.reset_button)

        panel = QWidget()
        form = QFormLayout(panel)
        form.addRow("Скорость", self.speed)
        form.addRow("Время", self.duration)
        form.addRow("Угол", angle_row)
        form.addRow(buttons)
        form.addRow(self.hide_robotino_button)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(self.map_view, 1)
        layout.addWidget(panel)
        self.setCentralWidget(central)

        self.motor_plots = MotorPlotsWidget()
        layout.addWidget(self.motor_plots, 1)

    def on_start_clicked(self):

        duration = self.duration.value()
        speed = self.speed.value()
        angle = float(self.angle.value())

        if not self._resume_pending:
            self.trajectory.set_plan(
                speed, duration, angle, start=self._robotino_position
            )
            self.trajectory.show()

        self._resume_pending = False
        self.start_requested.emit("Линия", duration, speed, angle)
        self.pause_button.setEnabled(True)

    def on_pause_clicked(self):

        self._resume_pending = True
        self.pause_requested.emit()
        self.pause_button.setEnabled(False)

    def on_reset_clicked(self):

        # Сначала скрываем траекторию и очищаем след, затем запрашиваем
        # сброс позиции, отключаем кнопку пауза и очищаем графики.
        self._resume_pending = False
        self.trajectory.hide()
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

    def update_robotino_position(self, x: float, y: float):

        self._robotino_position = (x, y)
        self.robotino.set_pose(x, y, 0.0)
        self.robotino_path.append_position(x, y)

    def update_motor_plots(self, msg):

        self.speed_plots.append_state(msg)
        self.current_plots.append_state(msg)
