from robotino_app.core.trajectory.base import Trajectory
import numpy as np

class Line2D(Trajectory):

    def __init__(self, C : float, dir : float, name : str = "2Д-линия"):

        try:
            self._vx = C * np.cos(np.deg2rad(dir))
            self._vy = C * np.sin(np.deg2rad(dir))
            self.name = name
        except ValueError as e:
            self._vx = 0
            self._vy = 0
            self.name = "None"
            print(f"Ошибка в определении параметров траектории Line2D")

    def get_commands(self, t : float)->np.ndarray:
        
        return np.array([self._vx, self._vy, 0])
