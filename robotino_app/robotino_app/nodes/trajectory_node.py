from robotino_app.core.trajectory.line2d import Line2D
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import Twist
import rclpy

class TrajectoryPlannerNode(Node):

    def __init__(self, duration : float, C : float, dir : float):

        super().__init__("trajectory_planner")
        self.publisher = self.create_publisher(Twist,
                                               "/cmd_vel",
                                               10)

        self.get_logger().info("Запущена нода планировщика\nНикого не слушаем и публикуем в /cmd_vel")

        self._duration = duration
        self._start_time = self.get_clock().now()
        self._C = C
        self._direction = dir

        self._trajectory = Line2D(C = self._C,
                                  dir = self._direction)

        self.timer = self.create_timer(1 / 32.05, self.timer_callback)

    def timer_callback(self):

        elapsed_seconds = (
            self.get_clock().now() - self._start_time
        ).nanoseconds * 1e-9

        commands = None
        msg = Twist()

        if elapsed_seconds < self._duration:

            commands = self._trajectory.get_commands(elapsed_seconds)

        else:

           commands = (0.0, 0.0, 0.0)

        msg.linear.x = commands[0]
        msg.linear.y = commands[1]
        msg.angular.z = commands[2]

        self.publisher.publish(msg)

def main():
    trajectoryPlanner = None
    try:

        rclpy.init()

        trajectoryPlanner = TrajectoryPlannerNode(5.0, 0.1, 90)

        rclpy.spin(trajectoryPlanner)

    except KeyboardInterrupt:

        print("Остановка ноды траектории")

    finally:

        if trajectoryPlanner is not None:
            trajectoryPlanner.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()
