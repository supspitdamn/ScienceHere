from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node


def generate_launch_description():
    app = Node(
        package="robotino_app",
        executable="app_node",
        output="screen",
    )

    shutdown_on_app_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=app,
            on_exit=[
                EmitEvent(event=Shutdown(reason="Приложение Robotino закрыто"))
            ],
        )
    )

    return LaunchDescription([
        shutdown_on_app_exit,
        Node(package="robotino_app", executable="trajectory_node", output="screen"),
        Node(package="robotino_app", executable="kinematics_node", output="screen"),
        Node(package="robotino_app", executable="robotino_node", output="screen"),
        app,
    ])
