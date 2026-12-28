import sys
from pathlib import Path

import rclpy
import yaml
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from rclpy.executors import SingleThreadedExecutor

from robotino_app.gui.main_window import MainWindow
from robotino_app.nodes.app_node import AppNode


def app_init() -> int:

    app = QApplication(sys.argv)
    config_dir = Path(__file__).resolve().parents[2] / "config"

    with (config_dir / "map.yaml").open(encoding="utf-8") as file:
        map_config = yaml.safe_load(file)

    with (config_dir / "robotino.yaml").open(encoding="utf-8") as file:
        robotino_config = yaml.safe_load(file)

    rclpy.init()
    executor = SingleThreadedExecutor()
    node = None
    timer = QTimer()

    try:
        node = AppNode(map_config)
        executor.add_node(node)

        window = MainWindow(map_config, robotino_config)

        window.route_requested.connect(node.start_route)
        window.resume_requested.connect(node.resume_route)
        window.pause_requested.connect(node.pause_run)
        window.reset_requested.connect(node.reset_position)

        node.on_position_changed = window.update_robotino_position
        node.on_state_received = window.update_motor_plots
        
        def spin_ros():

            if not rclpy.ok():
                timer.stop()
                app.quit()
                return

            executor.spin_once(timeout_sec=0.0)

        timer.timeout.connect(spin_ros)
        timer.start(10)

        window.show()
        return app.exec_()

    finally:
        timer.stop()
        executor.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(app_init())
