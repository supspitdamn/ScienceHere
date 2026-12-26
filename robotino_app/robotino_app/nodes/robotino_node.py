from robotino_app.core.inference.predictor import predict_states
from rclpy.node import Node
import rclpy
from robotino_msgs.msg import RobotinoState, Surface, WheelSetpoints
import numpy as np

class Robotino(Node):

    def __init__(self):

        super().__init__("robotino")

        self.vel_cmd_subscriber = self.create_subscription(WheelSetpoints,
                                                      "/robotino_msgs/setvels",
                                                      self.renew_speeds,
                                                      10)

        self.surf_cmd_subscriber = self.create_subscription(Surface,
                                                       '/robotino_msgs/surface',
                                                       self.renew_surface,
                                                       10
                                                       )

        self.states_publisher = self.create_publisher(RobotinoState,
                                                 "/robotino_msgs/states",
                                                 10)

        self.get_logger().info("Запускаем Robotino. Слушаем /robotino_msgs/surface и /robotino_msgs/setvels, пишем в /robotino_msgs/states")

        self._speed_cmd = [0, 0, 0]
        self._surface_cmd = None

    def renew_speeds(self, msg : WheelSetpoints):

        self._speed_cmd = msg.set_velocity.tolist()
        self.process_query()

    def renew_surface(self, msg : Surface):

        self._surface_cmd = msg.value if msg.value else 1
        self.process_query()

    def process_query(self)->None:

        msg = RobotinoState()

        self.get_logger().info("Robotino движется!")

        if not any(self._speed_cmd) or self._surface_cmd is None:

            msg.set_velocity = [0.0, 0.0, 0.0]
            msg.velocity = [0.0, 0.0, 0.0]
            msg.current = [0.0, 0.0, 0.0]
            msg.slippage = [0.0, 0.0, 0.0]
            msg.delta_x = 0.0
            msg.delta_y = 0.0
            msg.delta_yaw = 0.0

            self.states_publisher.publish(msg)
            return

        cmd = self._speed_cmd + [self._surface_cmd]

        states = predict_states(*cmd)

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.set_velocity = self._speed_cmd
        msg.velocity = states[0:3].tolist()
        msg.current = states[3:6].tolist()
        msg.slippage = states[6:9].tolist()
        msg.delta_x = float(states[9])
        msg.delta_y = float(states[10])
        msg.delta_yaw = float(states[11])
        self.get_logger().info(
            f"вход модели={cmd}, выход vx/vy/omega={states[9:12].tolist()}"
        )
        self.states_publisher.publish(msg)

def main():

    rclpy.init()
    node = Robotino()
    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        print("Остановка Robotino")

    finally:

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()

if __name__ == "__main__":

    main()
