from robotino_app.core.kinematics import convert2wheels
import rclpy
from rclpy.node import Node
from robotino_msgs.msg import WheelSetpoints
from geometry_msgs.msg import Twist

class KinematicsNode(Node):

    def __init__(self):

        super().__init__("kinematics_node")

        self.setvel_publisher = self.create_publisher(
            WheelSetpoints,
            "/robotino_msgs/setvels",
            10
        )

        self.cmd_vel_listener = self.create_subscription(
            Twist,
            "/cmd_vel",
            self.cmd_vel_callback,
            10
        )

        self.get_logger().info(
            "Нода кинематики активирована.\n" \
            "Слушаем /cmd_vel пишем в /robotino_msgs/setvels"
        )

        self._info_counter = 1

    def cmd_vel_callback(self, command : Twist):
        """
        Формируем ответ в топик /robotino_msgs/setvels\n
        на основе информации из топика /cmd_vel
        """
        try:

            setvels = convert2wheels(
                float(command.linear.x),
                float(command.linear.y),
                float(command.angular.z)
            )

        except ValueError as e:

            self.get_logger().error(str(e))
            return

        message = WheelSetpoints()

        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "base_link"
        try:
            message.set_velocity = [
                float(setvels[0]),
                float(setvels[1]),
                float(setvels[2])
            ]
            self.setvel_publisher.publish(message)
            
            if self._info_counter < 32:
                self._info_counter += 1
            else:
                self.get_logger().info(f"\n \
                                        m1setvel: {setvels[0]}\n \
                                        m2setvel: {setvels[1]}\n \
                                        m3setvel: {setvels[2]}\n")
                self._info_counter = 1

        except ValueError as e:

            self.get_logger().error(str(e))
            return




def main():

    rclpy.init()

    node = KinematicsNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        print("Остановка ноды кинематики")

    finally:

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()

if __name__ == "__main__":

    main()
