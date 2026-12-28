from rclpy.node import Node

from robotino_msgs.msg import RobotinoState, Surface, TrajectoryParams

from robotino_app.core.map_geometry import OutOfBoundError, surface_at
from robotino_app.core.odometry import calculate_position


class AppNode(Node):

    def __init__(self, map_config: dict):

        self._on_state_received = None
        self._paused_plan = None
        self._current_plan = None
        self._run_started_at = None

        super().__init__("app")

        self._map_config = map_config
        self._run_active = False
        self._x = 0.0
        self._y = 0.0
        self._previous_state = None

        self.on_position_changed = None

        self._trajectory_publisher = self.create_publisher(
            TrajectoryParams,
            "/robotino_msgs/trajectory_params",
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

    def start_run(self, name: str, duration: float, velocity: float, direction_deg: float):

        if self._paused_plan is not None:

            name, duration, velocity, direction_deg = self._paused_plan
            self._paused_plan = None

        if duration <= 0.0:

            return

        self._current_plan = (name, duration, velocity, direction_deg)
        self._run_started_at = self.get_clock().now()
        self._previous_state = None
        self._run_active = True
        self.publish_trajectory(name, duration, velocity, direction_deg)


    def pause_run(self):

        if self._current_plan is None or self._run_started_at is None:

            return

        name, duration, velocity, direction_deg = self._current_plan
        elapsed = (self.get_clock().now() - self._run_started_at).nanoseconds * 1e-9
        remaining = max(0.0, duration - elapsed)

        self._paused_plan = (
            (name, remaining, velocity, direction_deg) if remaining > 0.0 else None
        )
        self._current_plan = None
        self._run_started_at = None
        self._run_active = False
        self._previous_state = None
        self.publish_trajectory("pause", 0.0, 0.0, 0.0)

    def reset_position(self):

        self.publish_trajectory(
            name="reset",
            duration=0.0,
            velocity=0.0,
            direction_deg=0.0,
        )

        self._paused_plan = None
        self._current_plan = None
        self._run_started_at = None
        self._previous_state = None
        self._run_active = False
        self._run_active = False
        self._previous_state = None
        self._x = 0.0
        self._y = 0.0

        surface_msg = Surface()
        surface_msg.value = surface_at(self._map_config, self._x, self._y)
        self._surface_publisher.publish(surface_msg)

        if self.on_position_changed is not None:
            self.on_position_changed(self._x, self._y)

    def publish_trajectory(self, name: str, duration: float, velocity: float, direction_deg: float):

        msg = TrajectoryParams()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._map_config["map"]["frame_id"]
        msg.name = name
        msg.duration = duration
        msg.velocity = velocity
        msg.direction_deg = direction_deg

        self._trajectory_publisher.publish(msg)

    def state_change_callback(self, msg: RobotinoState) -> None:

        if self.on_state_received is not None:
            self.on_state_received(msg)

        if not self._run_active:
            return

        ns_per_second = 1_000_000_000
        stamp = msg.header.stamp
        stamp_ns = stamp.sec * ns_per_second + stamp.nanosec

        previous_state = self._previous_state
        if previous_state is not None:

            previous_stamp_ns, vx, vy = previous_state
            dt = (stamp_ns - previous_stamp_ns) / ns_per_second

            self.get_logger().info(
                f"dt={dt:.9f} "
                f"delta_x={vx:.9f} delta_y={vy:.9f} "
                f"position=({self._x:.9f}, {self._y:.9f})"
            )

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

        surface_msg = Surface()
        surface_msg.value = surface_id
        self._surface_publisher.publish(surface_msg)

        if self.on_position_changed is not None:

            self.on_position_changed(self._x, self._y)
