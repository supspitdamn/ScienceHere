from PyQt5.QtWidgets import QComboBox, QVBoxLayout, QWidget

from .currents_plot import MotorCurrentPlot
from .slippage_plot import MotorSlippagePlot
from .velocities_plot import MotorSpeedPlot


class MotorPlotsWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self._paused = False
        self._elapsed_offset = 0.0
        self._start_ns = None
        self._last_stamp_ns = None
        self._samples = []

        self.motor_selector = QComboBox()
        self.motor_selector.addItems(["Колесо m1", "Колесо m2", "Колесо m3"])

        self.speed_plot = MotorSpeedPlot()
        self.current_plot = MotorCurrentPlot()
        self.slip_plot = MotorSlippagePlot()

        layout = QVBoxLayout(self)
        layout.addWidget(self.motor_selector)
        layout.addWidget(self.speed_plot)
        layout.addWidget(self.current_plot)
        layout.addWidget(self.slip_plot)

        # Новые графики добавляй в layout здесь.
        # Их данные обновляй в refresh_plots(), а очищай в clear().

        self.motor_selector.currentIndexChanged.connect(self.refresh_plots)

    def append_state(self, msg):
        if self._paused:
            return

        stamp = msg.header.stamp
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec

        if stamp_ns <= 0:
            return

        if self._last_stamp_ns is not None and stamp_ns <= self._last_stamp_ns:
            return

        setpoints = tuple(msg.set_velocity)
        speeds = tuple(msg.velocity)
        currents = tuple(msg.current)
        slips = tuple(msg.slippage)

        if any(len(values) != 3 for values in (setpoints, speeds, currents, slips)):
            return

        self._last_stamp_ns = stamp_ns
        moving = any(abs(value) > 1e-9 for value in setpoints)

        if not moving:
            if self._start_ns is not None:
                # Сохраняем время последней точки движения.
                self._elapsed_offset = self._samples[-1][0]
                self._start_ns = None
            return

        if self._start_ns is None:
            self._start_ns = stamp_ns

        elapsed = (
            self._elapsed_offset
            + (stamp_ns - self._start_ns) / 1_000_000_000
        )

        # Храним данные всех колёс независимо от выбора в списке.
        self._samples.append((elapsed, setpoints, speeds, currents, slips))
        self.refresh_plots()

    def pause(self):
        self._paused = True

    def resume(self):
        if not self._paused:
            return

        if self._samples:
            self._elapsed_offset = self._samples[-1][0]

        self._start_ns = None
        self._paused = False

    def refresh_plots(self, _index=None):
        if not self._samples:
            return

        motor = self.motor_selector.currentIndex()

        # На экране последние 30 секунд движения.
        # Полная история хранится в буфере до сброса.
        cutoff = self._samples[-1][0] - 30.0
        start = len(self._samples) - 1
        while start > 0 and self._samples[start - 1][0] >= cutoff:
            start -= 1

        times, setpoints, speeds, currents, slips = zip(*self._samples[start:])
        times = list(times)

        self.speed_plot.set_data(
            times,
            [values[motor] for values in setpoints],
            [values[motor] for values in speeds],
        )
        self.current_plot.set_data(times, [values[motor] for values in currents])
        self.slip_plot.set_data(times, [values[motor] for values in slips])

        # Здесь передавай новым графикам время и данные выбранного колеса.
        
    def get_samples(self):
        return tuple(self._samples)

    def clear(self):
        self._paused = False
        self._elapsed_offset = 0.0
        self._start_ns = None
        self._last_stamp_ns = None
        self._samples.clear()

        self.speed_plot.set_data([], [])
        self.current_plot.set_data([], [])
        self.slip_plot.set_data([], [])
