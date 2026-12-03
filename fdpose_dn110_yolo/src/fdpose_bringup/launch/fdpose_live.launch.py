"""Launch the FoundationPose live pose app: D415 or Gemini, desktop or headless."""

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution


DEFAULT_ROOT = os.environ.get("FDPOSE_ROOT", str(Path.home() / "robot_stack/sources/fdpose_dn110"))
DEFAULT_PYTHON = os.environ.get(
    "FDPOSE_PYTHON", str(Path.home() / "robot_stack/envs/fdpose-spark/bin/python"))


def generate_launch_description():
    root = LaunchConfiguration("project_root")
    entry = PathJoinSubstitution([root, "src", "fdpose_perception", "fdpose_perception", "live_pose.py"])
    flags = ["--camera", LaunchConfiguration("camera"),
             "--camera-namespace", LaunchConfiguration("camera_namespace"),
             "--serial", LaunchConfiguration("serial"),
             "--mesh", LaunchConfiguration("mesh"),
             "--geometry", LaunchConfiguration("geometry"),
             "--detector", "yolo", "--mask-backend", "sam2", "--mesh-units", "m",
             "--weights", PathJoinSubstitution([root, "weights", "pipe_yolo", "models", "best_fp16.engine"]),
             "--class-id", "4", "--orientation-mode", "axis-stable",
             "--output", LaunchConfiguration("output"),
             "--ros-pose-topic", LaunchConfiguration("pose_topic"),
             "--frames", LaunchConfiguration("frames")]
    return LaunchDescription([
        DeclareLaunchArgument("project_root", default_value=DEFAULT_ROOT),
        DeclareLaunchArgument("python", default_value=DEFAULT_PYTHON),
        DeclareLaunchArgument("camera_namespace", default_value="/gemini"),
        DeclareLaunchArgument("serial"),
        DeclareLaunchArgument("mesh", default_value="config/mesh/DN110_U031_detail_foundationpose_m.ply"),
        DeclareLaunchArgument("geometry", default_value="config/geometry/dn110_center_m.json"),
        DeclareLaunchArgument("output"),
        DeclareLaunchArgument("pose_topic", default_value="/fdpose_dn110/pose"),
        DeclareLaunchArgument("frames", default_value="60"),
        DeclareLaunchArgument("camera", default_value="orbbec-ros"),
        ExecuteProcess(cmd=[LaunchConfiguration("python"), "-u", entry] + flags,
                       cwd=root,
                       additional_env={"FDPOSE_ROOT": root, "PYTHONNOUSERSITE": "1"},
                       output="screen"),
    ])
