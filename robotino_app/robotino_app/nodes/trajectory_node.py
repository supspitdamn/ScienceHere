import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node

from robotino_msgs.msg import TrajectoryParams

from robotino_app.core.trajectory.line2d import Line2D


class TrajectoryPlannerNode(Node):

    def __init__(self):
        super().__init__("trajectory_planner")
        self._stop_timer = None

        self._publisher = self.create_publisher(Twist, "/cmd_vel", 10)
        self._subscription = self.create_subscription(
            TrajectoryParams,
            "/robotino_msgs/trajectory_params",
            self.trajectory_params_callback,
            10,
        )

        self.get_logger().info("Планировщик готов")

    def trajectory_params_callback(self, msg: TrajectoryParams) -> None:

        self.get_logger().info(f"Длительность: {msg.duration}; Скорость : {msg.velocity}; Угол : {msg.direction_deg}")
        self._cancel_stop_timer()

        if msg.duration <= 0.0:
            self._publisher.publish(Twist())
            return

        trajectory = Line2D(C=msg.velocity, dir=msg.direction_deg)
        vx, vy, omega = trajectory.get_commands(0.0)

        command = Twist()
        command.linear.x = float(vx)
        command.linear.y = float(vy)
        command.angular.z = float(omega)
        self._publisher.publish(command)

        self._stop_timer = self.create_timer(msg.duration, self._stop_run)

    def _cancel_stop_timer(self) -> None:
        if self._stop_timer is not None:
            self._stop_timer.cancel()
            self.destroy_timer(self._stop_timer)
            self._stop_timer = None

    def _stop_run(self) -> None:
        self._cancel_stop_timer()
        self._publisher.publish(Twist())

def main() -> None:
    rclpy.init()
    node = TrajectoryPlannerNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
