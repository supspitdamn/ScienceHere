from PyQt5.QtGui import QBrush, QPen, QColor
from PyQt5.QtWidgets import QPushButton, QSlider, QDoubleSpinBox, QFormLayout
from PyQt5.QtCore import Qt

class StartButton(QPushButton):

    def __init__(self, parent=None):

        super().__init__("Старт", parent)

class PauseButton(QPushButton):

    def __init__(self, parent=None):

        super().__init__("Пауза", parent)

class ResetButton(QPushButton):

    def __init__(self, parent=None):

        super().__init__("Сброс", parent)

class HideRobotinoButton(QPushButton):

    def __init__(self, parent=None):

        super().__init__("Спрятать Robotino", parent)

class ExportCSVButton(QPushButton):

    def __init__(self, parent=None):

        super().__init__("Экспорт .csv", parent)

class SelectAngle(QSlider):

    def __init__(self, parent=None):

        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(-180, 180)
        self.setSingleStep(1)
        self.setValue(0)

class SelectSpeed(QDoubleSpinBox):

    def __init__(self, parent=None):

        super().__init__(parent)
        self.setDecimals(2)
        self.setRange(0.0, 1.0)
        self.setSingleStep(0.05)
        self.setSuffix(" м/с")
        self.setValue(0.5)


class SelectDuration(QDoubleSpinBox):

    def __init__(self, parent=None):

        super().__init__(parent)
        self.setDecimals(1)
        self.setRange(0.0, 60.0)
        self.setSingleStep(0.5)
        self.setSuffix(" с")
        self.setValue(3.0)
