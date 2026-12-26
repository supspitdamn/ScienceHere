from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package="robotino_app", executable="kinematics_node", output="screen"),
        Node(package="robotino_app", executable="trajectory_node", output="screen"),
        Node(package="robotino_app", executable="robotino_node", output="screen"),
        Node(package="robotino_app", executable="app_node", output="screen"),
    ])
