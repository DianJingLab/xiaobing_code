"""Offline model inspection: no hardware driver or command publisher."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("a7_o6_description"))
    description = (share / "urdf/a7_o6_full.urdf").read_text()
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="true"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             namespace="a7_model", parameters=[{"robot_description": description}],
             remappings=[("/tf", "tf"), ("/tf_static", "tf_static")]),
        Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui",
             namespace="a7_model", condition=IfCondition(LaunchConfiguration("gui")),
             parameters=[{"robot_description": description, "use_mimic_tags": True}]),
        Node(package="rviz2", executable="rviz2", namespace="a7_model",
             condition=IfCondition(LaunchConfiguration("rviz")),
             arguments=["-d", str(share / "rviz/full_robot.rviz")],
             remappings=[("/tf", "tf"), ("/tf_static", "tf_static")]),
    ])
