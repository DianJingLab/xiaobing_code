"""Build a simulation-only, full A7/O6 scene with the user's detailed DN110 STL."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import struct
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent
REACH = ROOT.parent / "a7_reach"
DEFAULT_STL = ROOT.parents[1] / "DN110_U031_近似模型/细节版/DN110_U031_detail_mm.stl"
SECTORS = 32
TABLE_TOP = .75
PIPE_POSITION = [.49, .24, TABLE_TOP + .0505 + .001]
# Exact section from DN110_U031_近似模型/generate_model.py; millimetres before
# applying that generator's measured 120 mm diameter and 101 mm height scales.
REFERENCE_PROFILE = [(60.5,-62),(61.5,-61),(61.5,-55),(62,-54),(62,-51),(60.5,-50),(60.5,-47),(61.5,-46),(61.5,-43),(59.5,-42),(59.5,42),(61.5,43),(61.5,46),(60.5,47),(60.5,50),(62,51),(62,54),(61.5,55),(61.5,61),(60.5,62),(55.2,62),(55,60),(55,5),(52.5,3),(52.5,-3),(55,-5),(55,-60),(55.2,-62)]


def numbers(values):
    return " ".join(f"{value:.12g}" for value in values)


def read_stl(path):
    with path.open("rb") as stream:
        stream.seek(80)
        count = struct.unpack("<I", stream.read(4))[0]
        record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
        data = np.fromfile(stream, dtype=record, count=count)
    if path.stat().st_size != 84 + 50*count or len(data) != count:
        raise ValueError("Expected a complete binary STL")
    triangles = data["vertices"].astype(np.float64) * .001
    if not np.isfinite(triangles).all():
        raise ValueError("Non-finite STL vertex")
    return triangles


def mass_properties(triangles, mass):
    a, b, c = triangles.transpose(1, 0, 2)
    volumes = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    volume = volumes.sum()
    if volume <= 0:
        raise ValueError("STL must have positive signed volume")
    sums = a+b+c
    centre = (volumes[:, None]*sums).sum(axis=0) / (4*volume)
    second = np.zeros((3, 3))
    for vectors in (a, b, c, sums):
        second += np.einsum("i,ij,ik->jk", volumes/20, vectors, vectors)
    second *= mass / volume
    inertia = np.trace(second)*np.eye(3)-second - mass*(np.dot(centre, centre)*np.eye(3)-np.outer(centre, centre))
    if np.linalg.eigvalsh(inertia).min() <= 0:
        raise ValueError("Invalid computed mesh inertia")
    return float(volume), centre, inertia


def prepare(stl, mass=.25):
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Pipe mass must be positive")
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True, parents=True)
    (assets / "robot_meshes").mkdir(exist_ok=True)
    stl = stl.resolve(strict=True)
    triangles = read_stl(stl)
    lower, upper = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    if not np.allclose(upper-lower, [.12, .12, .101], atol=.0001):
        raise ValueError(f"Unexpected pipe dimensions: {upper-lower}")
    volume, centre, inertia = mass_properties(triangles, mass)
    if stl != (assets / "DN110_U031_detail_mm.stl").resolve():
        shutil.copy2(stl, assets / "DN110_U031_detail_mm.stl")
    # MuJoCo's binary STL decoder caps triangle count at 200,000. Re-encode
    # every source triangle as OBJ, without decimation, and convert mm to m once.
    vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3) + 1
    visual_path = assets / "DN110_U031_detail_visual_m.obj"
    with visual_path.open("w") as stream:
        stream.write("# Exact triangles from detailed STL; units metres; no decimation\n")
        np.savetxt(stream, vertices, fmt="v %.12g %.12g %.12g")
        np.savetxt(stream, faces, fmt="f %d %d %d")
    robot = ET.parse(REACH / "assets/source/workstation.xml").getroot()
    info = json.loads((REACH / "assets/source_info.json").read_text())
    robot.set("model", "a7_o6_dn110_tabletop_grasp")
    for mesh in robot.findall("./asset/mesh"):
        entry = info["meshes"][mesh.get("name")]
        origin = REACH / "assets" / entry['file']
        target = assets / "robot_meshes" / origin.name
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != entry['sha256']:
            shutil.copy2(origin, target)
        mesh.set("file", "robot_meshes/" + origin.name)
    option = robot.find("option")
    option.set("timestep", "0.002")
    option.set("integrator", "implicitfast")
    option.set("gravity", "0 0 -9.81")
    option.set("iterations", "80")
    option.set("cone", "elliptic")
    # These are explicit simulation assumptions, not measured O6 actuator ratings.
    for joint in robot.findall(".//joint"):
        if joint.get("class", "").endswith("hand_linkerhand_o6_joint"):
            joint.set("damping", "0.04")
            joint.set("armature", "0.0001")
    for actuator in robot.findall("./actuator/motor"):
        if actuator.get("joint", "").startswith("hand_"):
            actuator.set("ctrlrange", "-0.8 0.8")
    for coupling in robot.findall("./equality/joint"):
        # The upstream direct stiffness (-1e7/-63000) is unsuitable for this
        # 2 ms contact-control loop with movable fingers. Keep each coupling
        # polynomial, using a 10 ms critically damped constraint response.
        coupling.set("solref", "0.01 1")
        coupling.set("solimp", "0.95 0.99 0.001")
    for geom in robot.findall(".//geom"):
        if geom.get("class", "").endswith("_collision") and "hand_" in geom.get("class", ""):
            geom.set("friction", "1.0 0.005 0.0001")
            geom.set("condim", "4")
    camera_scene = ET.parse(REACH / "assets/a7_left_cameras.xml").getroot()
    for role in ("head", "left_wrist", "right_wrist"):
        mount = camera_scene.find(f".//body[@name='camera_{role}_mount']")
        parent = next(body for body in camera_scene.findall(".//body") if mount in list(body))
        robot.find(f".//body[@name='{parent.get('name')}']").append(copy.deepcopy(mount))
    palm = robot.find(".//body[@name='hand_left_lh_hand_base_link']")
    ET.SubElement(palm, "site", name="left_grasp_center", pos="0.01 0 0.10", size="0.004", rgba="0.1 0.8 0.3 0.7", group="4")
    asset = robot.find("asset")
    ET.SubElement(asset, "mesh", name="dn110_detail_visual", file="DN110_U031_detail_visual_m.obj",
                  scale="1 1 1", maxhullvert="64")
    world = robot.find("worldbody")
    ET.SubElement(world, "light", name="key_light", pos="1 -1 3", dir="-0.2 0.2 -1", directional="true", diffuse="0.8 0.8 0.8")
    ET.SubElement(world, "light", name="fill_light", pos="-1 2 2.5", dir="0.4 -0.3 -1", diffuse="0.45 0.45 0.45")
    ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 0.05", rgba="0.18 0.20 0.24 1", friction="0.7 0.005 0.0001")
    table = ET.SubElement(world, "body", name="table")
    ET.SubElement(table, "geom", name="table_top", type="box", pos="0.50 0 0.725", size="0.34 0.50 0.025",
                  rgba="0.48 0.30 0.16 1", friction="0.65 0.005 0.0001", condim="4")
    for index, (x, y) in enumerate(((.20, -.46), (.20, .46), (.80, -.46), (.80, .46))):
        ET.SubElement(table, "geom", name=f"table_leg_{index}", type="box", pos=numbers([x, y, .35]),
                      size="0.025 0.025 0.35", rgba="0.22 0.24 0.27 1")
    pipe = ET.SubElement(world, "body", name="dn110_pipe", pos=numbers(PIPE_POSITION))
    ET.SubElement(pipe, "freejoint", name="dn110_free_joint")
    tensor = [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]
    ET.SubElement(pipe, "inertial", mass=str(mass), pos=numbers(centre), fullinertia=numbers(tensor))
    ET.SubElement(pipe, "geom", name="dn110_visual", type="mesh", mesh="dn110_detail_visual",
                  contype="0", conaffinity="0", group="2", rgba="0.89 0.90 0.87 1")
    ET.SubElement(pipe, "site", name="pipe_rim_target", pos="-0.055 0 0.043", size="0.004", rgba="1 0.3 0.1 0.7", group="4")
    # Convex angular sectors retain the hollow bore; one convex hull of the STL
    # would seal the hole. Axial bands retain collar/central-stop differences.
    profile = [(r*120/124, z*101/124) for r, z in REFERENCE_PROFILE]
    outer = np.asarray(profile[:20], dtype=float)*.001
    inner = np.asarray(profile[20:][::-1], dtype=float)*.001
    bands = np.array([-.0505, -.0342, -.0041, .0041, .0342, .0505])
    collision_count = 0
    for band, (z0, z1) in enumerate(zip(bands[:-1], bands[1:])):
        z = np.unique(np.r_[z0, z1, outer[(outer[:, 1] > z0) & (outer[:, 1] < z1), 1], inner[(inner[:, 1] > z0) & (inner[:, 1] < z1), 1]])
        ro = np.interp(z, outer[:, 1], outer[:, 0])
        ri = np.interp(z, inner[:, 1], inner[:, 0])
        for sector in range(SECTORS):
            vertices = []
            for angle in (2*np.pi*sector/SECTORS, 2*np.pi*(sector+1)/SECTORS):
                for radii in (ri, ro):
                    vertices.extend(np.column_stack((radii*np.cos(angle), radii*np.sin(angle), z)))
            name = f"dn110_collision_{band:02d}_{sector:02d}"
            ET.SubElement(asset, "mesh", name=name, vertex=numbers(np.asarray(vertices).ravel()), maxhullvert="64")
            ET.SubElement(pipe, "geom", name=name, type="mesh", mesh=name, group="3",
                          friction="1.0 0.005 0.0001", condim="4", solref="0.008 1", solimp="0.95 0.99 0.001",
                          rgba="0.1 0.8 0.9 0.3")
            collision_count += 1
    visual = ET.SubElement(robot, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    ET.indent(robot, space="  ")
    ET.ElementTree(robot).write(assets / "a7_o6_dn110.xml", encoding="utf-8", xml_declaration=True)
    report = {
        "source_stl": str(stl), "source_sha256": hashlib.sha256(stl.read_bytes()).hexdigest(),
        "stl_scale": [.001, .001, .001], "triangles": len(triangles),
        "visual_mesh": visual_path.name, "visual_sha256": hashlib.sha256(visual_path.read_bytes()).hexdigest(),
        "visual_conversion": "All STL triangles re-encoded as metre-unit OBJ, no decimation; avoids MuJoCo STL decoder's 200000-face limit.",
        "bounds_m": [lower.tolist(), upper.tolist()], "stl_volume_m3": volume,
        "assumed_mass_kg": mass, "center_of_mass_m": centre.tolist(), "inertia_kg_m2": inertia.tolist(),
        "table_top_z_m": TABLE_TOP, "pipe_initial_position_m": PIPE_POSITION,
        "pipe_orientation": "upright, local Z points up", "collision_sectors": SECTORS,
        "collision_axial_bands": bands.tolist(), "collision_geoms": collision_count,
        "collision_approximation": "Convex sectors of five annular profile bands. Bore retained; text, fine ribs and collar grooves omitted from contact geometry.",
        "robot_source_commit": info["source_commit"], "robot_independent_joints": 26,
        "robot_mimic_joints": 10, "cameras": ["head Gemini 335L", "left wrist Gemini 2", "right wrist Gemini 2"],
        "assumptions": "Specified pipe mass, friction, hand joint damping/armature, 0.8 Nm hand torque bounds and 10 ms mimic constraint response are tunable simulation assumptions, not hardware measurements.",
    }
    (assets / "scene_info.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps({key: report[key] for key in ("triangles", "bounds_m", "assumed_mass_kg", "collision_geoms")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stl", type=Path, default=DEFAULT_STL if DEFAULT_STL.is_file() else ROOT / "assets/DN110_U031_detail_mm.stl")
    parser.add_argument("--mass-kg", type=float, default=.25)
    args = parser.parse_args()
    prepare(args.stl, args.mass_kg)
