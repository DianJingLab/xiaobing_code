"""Package the vendor whole robot and the verified camera frame chains as URDF.

This is an offline asset generator. It has no ROS nodes or hardware interfaces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


PACKAGE = Path(__file__).resolve().parents[1]
WORKSPACE = PACKAGE.parents[2]
DEFAULT_SOURCE = WORKSPACE / "robot_stack/sources/linker-sim-assets/src/linker_robot_assets/assets/workstations/a7_o6_dc/workstation.urdf"
DEFAULT_ASSETS = WORKSPACE / "rl/a7_reach/assets"
ROLES = ("head", "left_wrist", "right_wrist")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numbers(values):
    return " ".join(f"{v:.16g}" for v in values)


def quaternion_rpy(quaternion):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    rotation = matrix.reshape(3, 3)
    pitch = np.arctan2(-rotation[2, 0], np.hypot(rotation[0, 0], rotation[1, 0]))
    if np.hypot(rotation[0, 0], rotation[1, 0]) < 1e-10:
        return np.arctan2(-rotation[1, 2], rotation[1, 1]), pitch, 0.
    return np.arctan2(rotation[2, 1], rotation[2, 2]), pitch, np.arctan2(rotation[1, 0], rotation[0, 0])


def add_fixed(robot, parent, child, position, quaternion):
    ET.SubElement(robot, "link", name=child)
    joint = ET.SubElement(robot, "joint", name=child + "_joint", type="fixed")
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    ET.SubElement(joint, "origin", xyz=numbers(position), rpy=numbers(quaternion_rpy(quaternion)))


def build(source, assets, output):
    source, assets, output = source.resolve(), assets.resolve(), output.resolve()
    provenance = output / "provenance"
    for directory in (output / "urdf", output / "meshes", output / "config", provenance):
        directory.mkdir(parents=True, exist_ok=True)
    info = json.loads((assets / "source_info.json").read_text())
    manifest = source.parent / "manifest.yaml"
    # The URDF must be the counterpart of the MJCF used by the existing training scenes.
    if digest(source.parent / "workstation.xml") != info["source_xml_sha256"]:
        raise ValueError("URDF source is not paired with the training MJCF revision")
    robot = ET.parse(source).getroot()
    robot.set("name", "a7_o6_full")
    robot.insert(0, ET.Comment(" Whole A7 robot: both arms, both O6 hands, and three fixed cameras. Generated offline; no control plugin. "))
    inventory = {}
    for mesh in robot.findall(".//mesh"):
        original = mesh.attrib["filename"]
        path = (source.parent / original).resolve(strict=True)
        sha256 = digest(path)
        name = sha256[:16] + path.suffix.lower()
        target = output / "meshes" / name
        if not target.exists() or digest(target) != sha256:
            shutil.copy2(path, target)
        mesh.set("filename", "package://a7_o6_description/meshes/" + name)
        inventory[name] = {"sha256": sha256, "source": original}

    # Compile only the already verified camera scene to resolve MJCF Euler conventions.
    # Copy its massless camera frames, not its frozen-arm kinematic structure.
    scene = assets / "a7_left_cameras.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    config = json.loads((assets.parent / "camera_mounts.json").read_text())
    for role in ROLES:
        anchor = config[role]["embedded_geometry"]
        for path, expected in ((assets / anchor["parent_mesh_file"], anchor["parent_mesh_sha256"]),
                               (assets / anchor["anchor_file"], anchor["anchor_sha256"])):
            if digest(path) != expected:
                raise ValueError(f"Changed camera anchor: {path}")
        mount_id = model.body(f"camera_{role}_mount").id
        if not np.allclose(model.body_pos[mount_id], config[role]["xyz_m"], atol=1e-11, rtol=0):
            raise ValueError(f"Scene and camera mount settings differ: {role}")
        if abs(np.dot(model.body_quat[mount_id], config[role]["quat_wxyz"])) < 1 - 1e-11:
            raise ValueError(f"Scene and camera mount rotation differ: {role}")
    links = {link.attrib["name"] for link in robot.findall("link")}
    camera_frames = []
    for index in range(1, model.nbody):
        name = model.body(index).name
        if not name.startswith("camera_"):
            continue
        parent = model.body(int(model.body_parentid[index])).name
        if parent not in links or name in links:
            raise ValueError(f"Disconnected or duplicate camera frame: {name}")
        add_fixed(robot, parent, name, model.body_pos[index], model.body_quat[index])
        links.add(name)
        camera_frames.append(name)
    # Retain the render-only 8 mm optical offsets as separate frames. Hardware
    # nominal optical frames above remain at their vendor-defined origins.
    streams = {}
    for index in range(model.ncam):
        name = model.camera(index).name
        parent = model.body(int(model.cam_bodyid[index])).name
        optical = np.empty(4)
        mujoco.mju_mulQuat(optical, model.cam_quat[index], np.array([0., 1., 0., 0.]))
        child = name + "_image_frame"
        add_fixed(robot, parent, child, model.cam_pos[index], optical)
        streams[name] = child
    ET.indent(robot, space="  ")
    target = output / "urdf/a7_o6_full.urdf"
    ET.ElementTree(robot).write(target, encoding="utf-8", xml_declaration=True)
    shutil.copy2(source, provenance / "vendor_a7_o6.urdf")
    shutil.copy2(manifest, provenance / "vendor_manifest.yaml")
    shutil.copy2(source.parent / "recipe.yaml", provenance / "vendor_recipe.yaml")
    shutil.copy2(assets.parent / "camera_mounts.json", output / "config/camera_mounts.json")
    report = {
        "source_commit": info["source_commit"], "source_urdf_sha256": digest(source),
        "source_mjcf_sha256": info["source_xml_sha256"], "camera_scene_sha256": digest(scene),
        "output_urdf_sha256": digest(target), "meshes": inventory,
        "camera_frames": camera_frames, "simulation_image_frames": streams,
        "changes": "Retain every vendor joint, mimic relation, inertial, visual and collision; vendor meshes locally; add fixed camera frames matching corrected eye/wrist CAD mounts. Camera shells/mass are already in assembly meshes/inertials, so not added again.",
    }
    (provenance / "source_info.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Generated {target}; {len(inventory)} packaged meshes; {len(camera_frames)} camera frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-urdf", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--simulation-assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--output", type=Path, default=PACKAGE)
    args = parser.parse_args()
    build(args.source_urdf, args.simulation_assets, args.output)
