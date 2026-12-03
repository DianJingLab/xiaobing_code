"""Validate packaged structure and full-robot FK against the source MJCF offline."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_description import PACKAGE, DEFAULT_ASSETS


def vector(element, key, default):
    return np.fromstring(element.get(key, default), sep=" ")


def rpy_matrix(rpy):
    roll, pitch, yaw = rpy
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def signature(element):
    return element.tag, element.attrib, [signature(child) for child in element]


def forward(robot, positions):
    poses = {"world": np.eye(4)}
    pending = list(robot.findall("joint"))
    while pending:
        remaining = []
        for joint in pending:
            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")
            if parent not in poses:
                remaining.append(joint)
                continue
            origin = joint.find("origin")
            transform = np.eye(4)
            if origin is not None:
                transform[:3, :3] = rpy_matrix(vector(origin, "rpy", "0 0 0"))
                transform[:3, 3] = vector(origin, "xyz", "0 0 0")
            if joint.get("type") != "fixed":
                axis = vector(joint.find("axis"), "xyz", "1 0 0")
                axis /= np.linalg.norm(axis)
                x, y, z = axis
                skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
                angle = positions[joint.get("name")]
                rotation = np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew@skew)
                transform[:3, :3] = transform[:3, :3] @ rotation
            poses[child] = poses[parent] @ transform
        if len(remaining) == len(pending):
            raise AssertionError("Disconnected/cyclic robot tree")
        pending = remaining
    return poses


def full_reference(assets):
    original = ET.parse(assets / "source/workstation.xml").getroot()
    info = json.loads((assets / "source_info.json").read_text())
    for mesh in original.findall("./asset/mesh"):
        mesh.set("file", str(assets / info["meshes"][mesh.get("name")]["file"]))
    camera_scene = ET.parse(assets / "a7_left_cameras.xml").getroot()
    for role in ("head", "left_wrist", "right_wrist"):
        mount = camera_scene.find(f".//body[@name='camera_{role}_mount']")
        parent = next(body for body in camera_scene.findall(".//body") if mount in list(body))
        target = original.find(f".//body[@name='{parent.get('name')}']")
        target.append(copy.deepcopy(mount))
    return mujoco.MjModel.from_xml_string(ET.tostring(original, encoding="unicode"))


def validate(package, assets):
    robot = ET.parse(package / "urdf/a7_o6_full.urdf").getroot()
    vendor = ET.parse(package / "provenance/vendor_a7_o6.urdf").getroot()
    links = {link.get("name"): link for link in robot.findall("link")}
    joints = {joint.get("name"): joint for joint in robot.findall("joint")}
    assert len(links) == len(robot.findall("link")), "Duplicate links"
    assert len(joints) == len(robot.findall("joint")), "Duplicate joints"
    assert len(joints) == len(links) - 1, "Expected one tree"
    children = [joint.find("child").get("link") for joint in joints.values()]
    assert len(children) == len(set(children)), "Multiple parents"
    assert set(links) - set(children) == {"world"}
    for joint in vendor.findall("joint"):
        assert signature(joints[joint.get("name")]) == signature(joint), joint.get("name")
    for source in vendor.findall("link"):
        copied = copy.deepcopy(links[source.get("name")])
        for before, after in zip(source.findall(".//mesh"), copied.findall(".//mesh"), strict=True):
            before.set("filename", after.get("filename"))
        assert signature(source) == signature(copied), source.get("name")
    inventory = json.loads((package / "provenance/source_info.json").read_text())["meshes"]
    meshes = robot.findall(".//mesh")
    for mesh in meshes:
        uri = mesh.get("filename")
        assert uri.startswith("package://a7_o6_description/")
        path = package / uri.removeprefix("package://a7_o6_description/")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == inventory[path.name]["sha256"]
    movable = {name: joint for name, joint in joints.items() if joint.get("type") != "fixed"}
    mimic = {name: joint for name, joint in movable.items() if joint.find("mimic") is not None}
    independent = {name: joint for name, joint in movable.items() if name not in mimic}
    assert len(movable) == 36 and len(mimic) == 10 and len(independent) == 26
    for side in ("left", "right"):
        assert sum(name.startswith(f"arm_{side}_") for name in independent) == 7
        assert sum(name.startswith(f"hand_{side}_") for name in independent) == 6
    for link in links.values():
        inertia = link.find("inertial")
        if inertia is None:
            continue
        assert float(inertia.find("mass").get("value")) > 0
        i = inertia.find("inertia").attrib
        tensor = np.array([[float(i["ixx"]), float(i["ixy"]), float(i["ixz"])],
                           [float(i["ixy"]), float(i["iyy"]), float(i["iyz"])],
                           [float(i["ixz"]), float(i["iyz"]), float(i["izz"])]])
        assert np.linalg.eigvalsh(tensor).min() > 0, link.get("name")
    model = full_reference(assets)
    assert model.nq == 36 and model.nu == 26
    data = mujoco.MjData(model)
    rng = np.random.default_rng(20261201)
    max_position_error = max_rotation_error = 0.
    for sample in range(41):
        positions = {}
        for name, joint in independent.items():
            limit = joint.find("limit")
            lower, upper = float(limit.get("lower")), float(limit.get("upper"))
            positions[name] = 0. if sample == 0 else rng.uniform(lower, upper)
        for name, joint in mimic.items():
            relation = joint.find("mimic")
            positions[name] = positions[relation.get("joint")] * float(relation.get("multiplier", "1")) + float(relation.get("offset", "0"))
            limit = joint.find("limit")
            assert float(limit.get("lower"))-1e-9 <= positions[name] <= float(limit.get("upper"))+1e-9
        for name, angle in positions.items():
            data.qpos[model.jnt_qposadr[model.joint(name).id]] = angle
        mujoco.mj_forward(model, data)
        poses = forward(robot, positions)
        assert set(poses) == set(links)
        for name, pose in poses.items():
            if name.endswith("_image_frame"):
                camera = model.camera(name.removesuffix("_image_frame")).id
                expected_position = data.cam_xpos[camera]
                expected_rotation = data.cam_xmat[camera].reshape(3, 3) @ np.diag([1., -1., -1.])
            else:
                body = model.body(name).id
                expected_position = data.xpos[body]
                expected_rotation = data.xmat[body].reshape(3, 3)
            max_position_error = max(max_position_error, float(np.linalg.norm(pose[:3, 3]-expected_position)))
            max_rotation_error = max(max_rotation_error, float(np.max(np.abs(pose[:3, :3]-expected_rotation))))
    assert max_position_error < 1e-7, max_position_error
    assert max_rotation_error < 1e-7, max_rotation_error
    checked = subprocess.run(["/opt/ros/jazzy/bin/check_urdf", str(package / "urdf/a7_o6_full.urdf")], capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr
    validation = package / "validation"
    validation.mkdir(exist_ok=True)
    (validation / "check_urdf.txt").write_text(checked.stdout + checked.stderr)
    report = {"passed": True, "urdf_sha256": hashlib.sha256((package / "urdf/a7_o6_full.urdf").read_bytes()).hexdigest(),
              "links": len(links), "joints": len(joints), "revolute_joints": len(movable),
              "independent_joints": len(independent), "mimic_joints": len(mimic),
              "mesh_references": len(meshes), "unique_mesh_files": len(inventory),
              "fk_configurations": 41, "maximum_fk_position_error_m": max_position_error,
              "maximum_fk_rotation_matrix_error": max_rotation_error,
              "vendor_joints_inertials_geometry_preserved": True,
              "camera_roles": ["head", "left_wrist", "right_wrist"],
              "scope": "Offline structure, source asset equality and all-frame forward kinematics. No hardware commands or physical calibration."}
    (validation / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=PACKAGE)
    parser.add_argument("--simulation-assets", type=Path, default=DEFAULT_ASSETS)
    args = parser.parse_args()
    validate(args.package.resolve(), args.simulation_assets.resolve())
