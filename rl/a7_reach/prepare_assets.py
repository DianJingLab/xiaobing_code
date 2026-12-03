"""Vendor the referenced meshes and derive two seven-DOF position-control scenes."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent


def prepare(source: Path) -> None:
    source = source.resolve(strict=True)
    original = ET.parse(source).getroot()
    assets = ROOT / "assets"
    mesh_dir = assets / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    inventory = {}
    for mesh in original.findall("./asset/mesh"):
        path = (source.parent / mesh.attrib["file"]).resolve(strict=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        filename = digest[:16] + path.suffix.lower()
        shutil.copy2(path, mesh_dir / filename)
        inventory[mesh.attrib["name"]] = {
            "source": mesh.attrib["file"], "sha256": digest,
            "file": "meshes/" + filename,
        }
        mesh.set("file", "meshes/" + filename)

    for side, letter in (("left", "L"), ("right", "R")):
        robot = copy.deepcopy(original)
        selected = {f"arm_{side}_{letter}{i}_Joint" for i in range(1, 8)}
        # Remove DOFs rather than resetting qpos every step. Attached hand mass
        # is retained; the opposite arm and all finger joints are welded at zero.
        for body in robot.findall(".//body"):
            for joint in list(body.findall("joint")):
                if joint.get("name") not in selected:
                    body.remove(joint)
        for section in ("equality", "keyframe"):
            for element in robot.findall(section):
                robot.remove(element)
        actuators = robot.find("actuator")
        if actuators is None:
            raise ValueError("Source has no actuators")
        for actuator in list(actuators):
            if actuator.get("joint") not in selected:
                actuators.remove(actuator)
        if {a.get("joint") for a in actuators} != selected:
            raise ValueError("Expected seven source arm motors")
        robot.set("model", f"a7_{side}_position_demo")
        option = robot.find("option")
        if option is None:
            option = ET.SubElement(robot, "option")
        option.set("timestep", "0.002")
        option.set("integrator", "implicitfast")
        option.set("gravity", "0 0 -9.81")
        # Keep source collision geometry and installation-seam exclusions.
        world = robot.find("worldbody")
        ET.SubElement(world, "geom", name="demo_floor", type="plane",
                      size="3 3 0.05", rgba="0.18 0.20 0.24 1")
        ET.SubElement(world, "light", name="demo_light", pos="1 -2 4",
                      dir="-0.3 0.5 -1", directional="true")
        ET.indent(robot, space="  ")
        ET.ElementTree(robot).write(assets / f"a7_{side}.xml", encoding="utf-8",
                                    xml_declaration=True)

    provenance = assets / "source"
    provenance.mkdir(exist_ok=True)
    for filename in ("manifest.yaml", "recipe.yaml", "workstation.xml"):
        shutil.copy2(source.parent / filename, provenance / filename)
    commit = subprocess.run(["git", "-C", str(source.parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False)
    info = {
        "source_model": f"linker-sim-assets/workstations/{source.parent.name}/{source.name}",
        "source_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "source_xml_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "derived_models": ["a7_left.xml", "a7_right.xml"],
        "changes": "Only selected arm has DOFs; fingers and opposite arm welded at zero. "
                   "Source motor torque limits retained; 2 ms implicitfast; added floor/light.",
        "meshes": inventory,
    }
    (assets / "source_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Prepared both arms; {len(set(x['file'] for x in inventory.values()))} unique meshes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Path to a source workstation.xml (for example a7_o6_dc/workstation.xml)")
    prepare(parser.parse_args().source)
