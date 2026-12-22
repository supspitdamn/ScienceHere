from abc import ABC, abstractmethod
import numpy as np
class Trajectory(ABC):

    def __init__(self):

        self.name = "Траектория"

    @abstractmethod
    def get_commands(self, t : float)->np.ndarray:
        """
        Для заданной траектории на момент **t, c** получить\n
        команды для топика **/cmd_vel**:\n
        ------
        **vx - м/c**\n
        **vy - м/c**\n
        **w - м/с**\n
        """
        pass
