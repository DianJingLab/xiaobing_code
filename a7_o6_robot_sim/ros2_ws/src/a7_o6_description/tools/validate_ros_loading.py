"""Load the installed description and exercise GUI sliders in a local test domain."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import time

os.environ["ROS_DOMAIN_ID"] = "88"
os.environ["ROS_LOCALHOST_ONLY"] = "1"
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["ROS_LOG_DIR"] = "/tmp/a7_o6_description_ros_validation"

import rclpy
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from python_qt_binding.QtWidgets import QApplication
from joint_state_publisher.joint_state_publisher import JointStatePublisher
from joint_state_publisher_gui.joint_state_publisher_gui import JointStatePublisherGui


package = Path(__file__).resolve().parents[1]
log_path = Path("/tmp/a7_o6_description_ros_loading.log")
with log_path.open("w") as log:
    launch = subprocess.Popen(["ros2", "launch", "a7_o6_description", "display.launch.py", "gui:=false", "rviz:=false"],
                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rclpy.init(args=["--ros-args", "-r", "__ns:=/a7_model"])
    app = QApplication([])
    jsp = JointStatePublisher(str(package / "urdf/a7_o6_full.urdf"))
    gui = JointStatePublisherGui("Offline A7 full model validation", jsp)
    observer = rclpy.create_node("description_validation")
    states = []
    descriptions = []
    frames = {}
    observer.create_subscription(JointState, "joint_states", states.append, 10)
    observer.create_subscription(String, "robot_description", descriptions.append,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def receive_tf(message):
        for transform in message.transforms:
            frames[transform.child_frame_id] = transform

    observer.create_subscription(TFMessage, "tf", receive_tf, 100)
    observer.create_subscription(TFMessage, "tf_static", receive_tf,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def spin_until(predicate, seconds=10):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            assert launch.poll() is None, log_path.read_text()
            app.processEvents()
            rclpy.spin_once(jsp, timeout_sec=.01)
            rclpy.spin_once(observer, timeout_sec=.01)
            if predicate():
                return
        raise AssertionError(f"ROS loading timeout; states={len(states)}, descriptions={len(descriptions)}, tf_frames={len(frames)}; {log_path.read_text()}")

    try:
        spin_until(lambda: bool(states and descriptions) and len(frames) == 77)
        assert len(gui.joint_map) == 26
        assert len(jsp.free_joints) == 26 and len(jsp.dependent_joints) == 10
        for index, item in enumerate(gui.joint_map.values()):
            item["slider"].setValue(round(item["slider"].maximum() * (.2 + .01*(index % 10))))
        expected = {name: info["joint"]["position"] for name, info in gui.joint_map.items()}

        def changed():
            current = dict(zip(states[-1].name, states[-1].position))
            return len(current) == 36 and all(abs(current.get(name, 1e6)-value) < 1e-9 for name, value in expected.items())

        spin_until(changed)
        current = dict(zip(states[-1].name, states[-1].position))
        for name, relation in jsp.dependent_joints.items():
            assert abs(current[name] - (current[relation["parent"]]*relation["factor"]+relation["offset"])) < 1e-9
        camera_frames = sorted(name for name in frames if name.startswith("camera_"))
        assert len(camera_frames) == 33
        assert frames["camera_head_mount"].header.frame_id == "base_base_link"
        assert frames["camera_left_wrist_mount"].header.frame_id == "arm_left_L7_Link"
        assert frames["camera_right_wrist_mount"].header.frame_id == "arm_right_R7_Link"
        report = {"passed": True, "ros_distribution": "jazzy", "domain_id": 88,
                  "namespace": "/a7_model", "gui_sliders": len(gui.joint_map),
                  "published_joint_positions": len(current), "mimic_relations_checked": 10,
                  "tf_frames": len(frames), "camera_frames": len(camera_frames),
                  "all_independent_sliders_exercised": True,
                  "description_topic_loaded": bool(descriptions), "hardware_nodes_started": False}
        (package / "validation/ros_loading.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        gui.running = False
        gui.close()
        jsp.destroy_node()
        observer.destroy_node()
        rclpy.shutdown()
        os.killpg(launch.pid, signal.SIGINT)
        try:
            launch.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(launch.pid, signal.SIGTERM)
            launch.wait(timeout=5)
