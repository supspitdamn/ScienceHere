import pyqtgraph as pg


class MotorSlippagePlot(pg.PlotWidget):

    def __init__(self, parent=None):

        super().__init__(parent=parent)

        self.setBackground("w")
        self.setTitle("Прогноз проскальзывания колеса", color="#333333")
        self.setLabel("bottom", "Время (с)", color="#333333")
        self.setLabel("left", "Проскальзывание", color="#333333")
        self.showGrid(x=True, y=True, alpha=0.25)

        for axis_name in ("left", "bottom"):
            axis = self.getAxis(axis_name)
            axis.enableAutoSIPrefix(False)
            axis.setPen("#333333")
            axis.setTextPen("#333333")

        self._curve = self.plot(pen=pg.mkPen("#59A14F", width=2))

    def set_data(self, times, slips):

        self._curve.setData(times, slips)
