from rclpy.node import Node

from robotino_msgs.msg import RobotinoState, Surface, TrajectoryParams, TrajectoryRoute

from robotino_app.core.map_geometry import OutOfBoundError, surface_at
from robotino_app.core.odometry import calculate_position
from robotino_app.core.trajectory.polyline import build_segments


class AppNode(Node):
    def __init__(self, map_config: dict):
        super().__init__("app")

        self._map_config = map_config
        self._run_active = False
        self._x = 0.0
        self._y = 0.0
        self._previous_state = None

        self.on_state_received = None
        self.on_position_changed = None

        self._trajectory_publisher = self.create_publisher(
            TrajectoryParams,
            "/robotino_msgs/trajectory_params",
            10,
        )

        self._route_publisher = self.create_publisher(
            TrajectoryRoute,
            "/robotino_msgs/trajectory_route",
            10,
        )

        self._surface_publisher = self.create_publisher(
            Surface,
            "/robotino_msgs/surface",
            10,
        )

        self._states_subscriber = self.create_subscription(
            RobotinoState,
            "/robotino_msgs/states",
            self.state_change_callback,
            10,
        )

        self.get_logger().info("Нода приложения запущена")

    def start_route(self, velocity: float, waypoints: list[tuple[float, float]]):
        try:
            segments = build_segments((self._x, self._y), waypoints, velocity)
            surface_id = surface_at(self._map_config, self._x, self._y)
        except ValueError as error:
            self.get_logger().warning(str(error))
            return

        if not segments:
            self.get_logger().warning("Маршрут не содержит отрезков")
            return

        route = TrajectoryRoute()
        stamp = self.get_clock().now().to_msg()
        frame_id = self._map_config["map"]["frame_id"]

        for index, (angle, duration, speed) in enumerate(segments, start=1):
            segment = TrajectoryParams()
            segment.header.stamp = stamp
            segment.header.frame_id = frame_id
            segment.name = f"line_{index}"
            segment.duration = duration
            segment.velocity = speed
            segment.direction_deg = angle
            route.segments.append(segment)

        self._previous_state = None
        self._run_active = True
        self._publish_surface(surface_id)
        self._route_publisher.publish(route)

        self.get_logger().info(f"Опубликован маршрут: {len(segments)} отрезков")

    def pause_run(self):
        self._run_active = False
        self._previous_state = None
        self.publish_trajectory("pause", 0.0, 0.0, 0.0)

    def resume_route(self):
        self._previous_state = None
        self._run_active = True
        self.publish_trajectory("resume", 0.0, 0.0, 0.0)

    def reset_position(self):
        self.publish_trajectory("reset", 0.0, 0.0, 0.0)

        self._run_active = False
        self._previous_state = None
        self._x = 0.0
        self._y = 0.0

        self._publish_surface(surface_at(self._map_config, self._x, self._y))

        if self.on_position_changed is not None:
            self.on_position_changed(self._x, self._y)

    def publish_trajectory(
        self, name: str, duration: float, velocity: float, direction_deg: float
    ):
        msg = TrajectoryParams()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._map_config["map"]["frame_id"]
        msg.name = name
        msg.duration = duration
        msg.velocity = velocity
        msg.direction_deg = direction_deg

        self._trajectory_publisher.publish(msg)

    def _publish_surface(self, surface_id: int):
        msg = Surface()
        msg.value = surface_id
        self._surface_publisher.publish(msg)

    def state_change_callback(self, msg: RobotinoState):
        if self.on_state_received is not None:
            self.on_state_received(msg)

        if not self._run_active:
            return

        stamp = msg.header.stamp
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if stamp_ns <= 0:
            return

        if self._previous_state is not None:
            previous_stamp_ns, vx, vy = self._previous_state
            dt = (stamp_ns - previous_stamp_ns) / 1_000_000_000

            if dt <= 0.0:
                return

            self._x, self._y = calculate_position(
                self._x, self._y, vx, vy, dt
            )

        self._previous_state = (stamp_ns, msg.delta_x, msg.delta_y)

        try:
            surface_id = surface_at(self._map_config, self._x, self._y)
        except OutOfBoundError as error:
            self.get_logger().error(str(error))
            return

        self._publish_surface(surface_id)

        if self.on_position_changed is not None:
            self.on_position_changed(self._x, self._y)
