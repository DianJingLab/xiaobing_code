"""Align optical frames with cameras already present in the A7 CAD assembly."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SOURCES = ASSETS / "camera_sources"


def numbers(values):
    return " ".join(f"{v:.12g}" for v in values)


def import_sources(description, head_component, roles):
    SOURCES.mkdir(parents=True, exist_ok=True)
    files = {
        "gemini2.urdf.xacro": description / "urdf/gemini2.urdf.xacro",
        "gemini2_base.STL": description / "meshes/gemini2/base_link.STL",
        "head_component.mjcf": head_component / "component.mjcf",
        "head_provenance.json": head_component / "provenance.json",
        "gemini335l.stl": head_component / "meshes/gemini335l.stl",
        "gemini335l_collision.stl": head_component / "meshes/collision/part_000.stl",
        "camera_roles.json": roles,
    }
    for dest, source in files.items():
        shutil.copy2(source, SOURCES / dest)


def add_head(mount, prefix):
    source = ET.parse(SOURCES / "head_component.mjcf").getroot()
    camera = copy.deepcopy(source.find("./worldbody/body"))
    # The torso mesh and its inertial already contain the eye camera. Add only
    # virtual frames; another shell or payload would duplicate the CAD assembly.
    for parent in list(camera.iter()):
        for child in list(parent):
            if child.tag in ("geom", "inertial"):
                parent.remove(child)
    for element in camera.iter():
        if "name" in element.attrib:
            element.set("name", prefix + element.attrib["name"])
    mount.append(camera)
    return camera, prefix + "rgb_optical", prefix + "depth_optical"


def add_wrist(mount, prefix):
    source = ET.parse(SOURCES / "gemini2.urdf.xacro").getroot()
    # Both L7/R7 meshes already contain the connector, its camera seat, and the
    # camera casing. Their source inertials are assembly inertials.
    camera = ET.SubElement(mount, "body", name=prefix + "camera_link")
    # Copy the nominal fixed frame chain, not the duplicate CAD visuals/masses
    # embedded in every frame in the upstream xacro.
    bodies = {"camera_link": camera}
    pending = list(source.findall("joint"))
    while pending:
        remaining = []
        for joint in pending:
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent not in bodies:
                remaining.append(joint)
                continue
            pose = joint.find("origin")
            body = ET.SubElement(bodies[parent], "body", name=prefix + child,
                                 pos=pose.get("xyz", "0 0 0"), euler=pose.get("rpy", "0 0 0"))
            bodies[child] = body
            ET.SubElement(body, "site", name=prefix + child, size="0.001", rgba="0 0.7 1 1")
        if len(remaining) == len(pending):
            raise ValueError("Gemini 2 frame chain is disconnected")
        pending = remaining
    return camera, prefix + "camera_color_optical_frame", prefix + "camera_left_ir_optical_frame"


def assemble():
    config = json.loads((ROOT / "camera_mounts.json").read_text())
    if config.get("geometry_mode") != "embedded_source_geometry":
        raise ValueError("Camera geometry must use the existing eye and connector assembly")
    roles = json.loads((SOURCES / "camera_roles.json").read_text())["roles"]
    result = {"pose_status": config["pose_status"], "optics_status": config["optics_status"],
              "geometry_mode": config["geometry_mode"], "additional_mass_kg": 0.,
              "cameras": {}, "sources_sha256": {}}
    for role in ("head", "left_wrist", "right_wrist"):
        if config[role]["serial"] != roles[role]:
            raise ValueError(f"Camera serial does not match confirmed physical role: {role}")
    for path in sorted(SOURCES.iterdir()):
        if path.is_file():
            result["sources_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for side in ("left", "right"):
        robot = ET.parse(ASSETS / f"a7_{side}.xml").getroot()
        for role in ("head", "left_wrist", "right_wrist"):
            cfg, prefix = config[role], f"camera_{role}_"
            parent = robot.find(f".//body[@name='{cfg['parent']}']")
            if parent is None:
                raise ValueError(f"Unknown mounting body: {cfg['parent']}")
            anchor = cfg["embedded_geometry"]
            for path, digest in ((ASSETS / anchor["parent_mesh_file"], anchor["parent_mesh_sha256"]),
                                 (ASSETS / anchor["anchor_file"], anchor["anchor_sha256"])):
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Camera anchor/source mesh changed; realign before using: {path}")
            mount = ET.SubElement(parent, "body", name=prefix + "mount", pos=numbers(cfg["xyz_m"]),
                                  quat=numbers(cfg["quat_wxyz"]))
            build = add_head if role == "head" else add_wrist
            camera, rgb, depth = build(mount, prefix)
            for channel, optical in (("rgb", rgb), ("depth", depth)):
                optical_body = camera.find(f".//body[@name='{optical}']")
                if optical_body is None:
                    raise ValueError(f"Missing optical frame: {optical}")
                # ROS optical: +Z forward, +Y down. MuJoCo: -Z forward, +Y up.
                ET.SubElement(optical_body, "camera", name=prefix + channel,
                              pos=f"0 0 {config['optical_render_offset_m']}", quat="0 1 0 0",
                              fovy=str(cfg["fovy_deg"]))
            result["cameras"][role] = {**cfg, "camera_body": camera.get("name"),
                                      "rgb_optical_body": rgb, "depth_optical_body": depth,
                                      "rgb_camera": prefix + "rgb", "depth_camera": prefix + "depth",
                                      "render_forward_offset_m": config["optical_render_offset_m"]}
        visual = robot.find("visual")
        if visual is None:
            visual = ET.SubElement(robot, "visual")
        ET.SubElement(visual, "global", offwidth="960", offheight="720")
        robot.set("model", f"a7_{side}_with_head_and_wrist_cameras")
        ET.indent(robot, space="  ")
        ET.ElementTree(robot).write(ASSETS / f"a7_{side}_cameras.xml", encoding="utf-8", xml_declaration=True)
    (ASSETS / "camera_assembly.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Aligned 6 optical views with the existing eye/wrist CAD cameras; no duplicate shells, brackets or mass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--description", type=Path, help="Import upstream orbbec_description once")
    parser.add_argument("--head-component", type=Path)
    parser.add_argument("--roles", type=Path)
    args = parser.parse_args()
    if args.description is not None:
        if args.head_component is None or args.roles is None:
            parser.error("Source import also needs --head-component and --roles")
        import_sources(args.description, args.head_component, args.roles)
    assemble()
