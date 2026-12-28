import pyqtgraph as pg

class MotorSpeedPlot(pg.PlotWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent)

        self.setBackground("w")
        self.setTitle("Скорость колеса", color="#333333")
        self.setLabel("bottom", "Время (с)", color="#333333")
        self.setLabel("left", "Скорость", color="#333333")
        self.showGrid(x=True, y=True, alpha=0.25)
        self.addLegend(labelTextColor="#333333")

        for axis_name in ("left", "bottom"):
            axis = self.getAxis(axis_name)
            axis.enableAutoSIPrefix(False)
            axis.setPen("#333333")
            axis.setTextPen("#333333")

        self._setpoint_curve = self.plot(
            name="Заданная",
            pen=pg.mkPen("#4E79A7", width=2, dash=[4, 3]),
        )
        self._predicted_curve = self.plot(
            name="Прогноз",
            pen=pg.mkPen("#E15759", width=2),
        )

    def set_data(self, times, setpoints, predictions):
        self._setpoint_curve.setData(times, setpoints)
        self._predicted_curve.setData(times, predictions)

    def clear(self):
        self.set_data([], [], [])
