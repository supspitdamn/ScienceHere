from collections import deque
from math import isfinite

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node

from robotino_msgs.msg import TrajectoryParams, TrajectoryRoute
from robotino_app.core.trajectory.line2d import Line2D


class TrajectoryPlannerNode(Node):
    def __init__(self):
        super().__init__("trajectory_planner")

        self._segments = deque()
        self._active_segment = None
        self._deadline_ns = None
        self._stop_timer = None
        self._paused = False

        self._publisher = self.create_publisher(Twist, "/cmd_vel", 10)

        self._route_subscription = self.create_subscription(
            TrajectoryRoute,
            "/robotino_msgs/trajectory_route",
            self.trajectory_route_callback,
            10,
        )
        self._params_subscription = self.create_subscription(
            TrajectoryParams,
            "/robotino_msgs/trajectory_params",
            self.trajectory_params_callback,
            10,
        )

        self.get_logger().info("Планировщик готов")

    def trajectory_route_callback(self, msg: TrajectoryRoute):
        self._load_route(msg.segments)

    def trajectory_params_callback(self, msg: TrajectoryParams):
        if msg.name == "pause":
            self._pause_run()
        elif msg.name == "resume":
            self._resume_run()
        elif msg.name == "reset" or msg.duration <= 0.0:
            self._stop_run()
        else:
            # Одиночная прямая остаётся маршрутом из одного отрезка.
            self._load_route([msg])

    def _load_route(self, segments):
        queue = deque()

        for segment in segments:
            duration = segment.duration
            velocity = segment.velocity
            angle = segment.direction_deg

            if not all(isfinite(value) for value in (duration, velocity, angle)):
                self.get_logger().warning("Отрезок содержит некорректные числа")
                return

            if duration <= 0.0:
                self.get_logger().warning("Длительность отрезка должна быть больше нуля")
                return

            queue.append((duration, velocity, angle))

        self._cancel_stop_timer()
        self._segments = queue
        self._active_segment = None
        self._deadline_ns = None
        self._paused = False
        self._start_next_segment()

    def _start_next_segment(self):
        self._cancel_stop_timer()
        self._active_segment = None
        self._deadline_ns = None

        if not self._segments:
            self._publisher.publish(Twist())
            self.get_logger().info("Маршрут завершён")
            return

        duration, velocity, angle = self._segments.popleft()
        line = Line2D(C=velocity, dir=angle)
        vx, vy, omega = line.get_commands(0.0)

        command = Twist()
        command.linear.x = float(vx)
        command.linear.y = float(vy)
        command.angular.z = float(omega)

        self._active_segment = (duration, velocity, angle)
        self._deadline_ns = (
            self.get_clock().now().nanoseconds + round(duration * 1e9)
        )
        self._stop_timer = self.create_timer(duration, self._start_next_segment)
        self._publisher.publish(command)

        self.get_logger().info(
            f"Отрезок: {duration:.3f} с, {velocity:.3f} м/с, {angle:.1f}°"
        )

    def _pause_run(self):
        if self._active_segment is None:
            return

        _, velocity, angle = self._active_segment
        remaining = (
            self._deadline_ns - self.get_clock().now().nanoseconds
        ) / 1e9

        if remaining > 0.0:
            self._segments.appendleft((remaining, velocity, angle))

        self._cancel_stop_timer()
        self._active_segment = None
        self._deadline_ns = None
        self._paused = True
        self._publisher.publish(Twist())

    def _resume_run(self):
        if self._paused:
            self._paused = False
            self._start_next_segment()

    def _stop_run(self):
        self._cancel_stop_timer()
        self._segments.clear()
        self._active_segment = None
        self._deadline_ns = None
        self._paused = False
        self._publisher.publish(Twist())

    def _cancel_stop_timer(self):
        if self._stop_timer is not None:
            self._stop_timer.cancel()
            self.destroy_timer(self._stop_timer)
            self._stop_timer = None


def main():
    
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
