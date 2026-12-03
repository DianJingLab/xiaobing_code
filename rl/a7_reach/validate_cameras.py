"""Check CAD alignment, rigid camera mounts and unobstructed optical center rays."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from position_control import PositionArm

ROOT = Path(__file__).resolve().parent


def relative_pose(data, body, parent):
    rotation = data.body(parent).xmat.reshape(3, 3)
    return (rotation.T @ (data.body(body).xpos - data.body(parent).xpos),
            rotation.T @ data.body(body).xmat.reshape(3, 3))


def validate(side):
    baseline, arm = PositionArm(side), PositionArm(side, cameras=True)
    model, data = arm.model, arm.data
    assembly = json.loads((ROOT / "assets/camera_assembly.json").read_text())
    cameras = assembly["cameras"]
    added_mass = float(model.body_mass.sum() - baseline.model.body_mass.sum())
    checks = {
        "seven_joints_and_motors_unchanged": arm.joint_names == baseline.joint_names and model.nu == 7,
        "six_render_cameras": model.ncam == 6,
        "no_duplicate_geometry_or_mass": model.ngeom == baseline.model.ngeom and abs(added_mass) < 1e-9,
        "mounted_at_existing_cad_casings": True,
        "rigid_mounts_follow_parents": True,
        "mujoco_view_axes_match_ros_optical": True,
        "central_view_rays_clear_of_housing": True,
        "no_contacts_in_sampled_poses": True,
    }
    original_pose = {role: relative_pose(data, x["camera_body"], x["parent"])
                     for role, x in cameras.items()}
    original_position = {role: data.body(x["camera_body"]).xpos.copy() for role, x in cameras.items()}
    pose_error, rotation_error, world_movement = 0., 0., {role: 0. for role in cameras}
    # Check the port positions and axes against the extracted casing vertices.
    # The casing files are alignment evidence, never extra simulation geoms.
    for role, cfg in cameras.items():
        embedded = cfg["embedded_geometry"]
        parent = model.body(cfg["parent"]).id
        mesh = model.mesh(embedded["parent_mesh"]).id
        had_source_mesh = bool(np.any((model.geom_bodyid == parent) & (model.geom_dataid == mesh)
                                     & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)))
        stl = (ROOT / "assets" / embedded["anchor_file"]).read_bytes()
        facets = np.frombuffer(stl, offset=84, dtype=np.dtype([
            ("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]))
        camera_origin, rotation = original_pose[role]
        vertices = (facets["vertices"].reshape(-1, 3) - camera_origin) @ rotation
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        if (not had_source_mesh or not np.allclose(upper - lower, embedded["source_camera_extents_m"], atol=.001)
                or np.any(lower > .002) or np.any(upper < -.002)):
            checks["mounted_at_existing_cad_casings"] = False
    ray_groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    hit_geom = np.empty(1, dtype=np.int32)
    nearest_center_ray_hits = {}
    samples = [np.zeros(7)]
    for i in range(7):
        for sign in (-1, 1):
            q = np.zeros(7)
            q[i] = sign * np.deg2rad(5)
            samples.append(q)
    for q in samples:
        data.qpos[arm.q_indices] = q
        mujoco.mj_forward(model, data)
        if data.ncon:
            checks["no_contacts_in_sampled_poses"] = False
        for role, cfg in cameras.items():
            translation, rotation = relative_pose(data, cfg["camera_body"], cfg["parent"])
            pose_error = max(pose_error, float(np.max(np.abs(translation - original_pose[role][0]))))
            rotation_error = max(rotation_error, float(np.max(np.abs(rotation - original_pose[role][1]))))
            world_movement[role] = max(world_movement[role], float(np.linalg.norm(
                data.body(cfg["camera_body"]).xpos - original_position[role])))
            for channel in ("rgb", "depth"):
                camid = model.camera(cfg[channel + "_camera"]).id
                optical = data.body(cfg[channel + "_optical_body"]).xmat.reshape(3, 3)
                actual = data.cam_xmat[camid].reshape(3, 3)
                if not np.allclose(actual, optical @ np.diag([1., -1., -1.]), atol=1e-10):
                    checks["mujoco_view_axes_match_ros_optical"] = False
                distance = mujoco.mj_ray(model, data, data.cam_xpos[camid], -actual[:, 2],
                                         ray_groups, True, -1, hit_geom)
                if distance >= 0:
                    view_name = cfg[channel + "_camera"]
                    nearest_center_ray_hits[view_name] = min(
                        nearest_center_ray_hits.get(view_name, float("inf")), float(distance))
                    if distance < .03:
                        checks["central_view_rays_clear_of_housing"] = False
    checks["rigid_mounts_follow_parents"] = pose_error < 1e-10 and rotation_error < 1e-10
    active, inactive = f"{side}_wrist", f"{'right' if side == 'left' else 'left'}_wrist"
    checks["active_wrist_moves_head_and_opposite_wrist_stay_fixed"] = (
        world_movement[active] > .001 and world_movement["head"] < 1e-10 and world_movement[inactive] < 1e-10)
    return {
        "passed": all(checks.values()), "checks": checks, "side": side,
        "added_mass_kg": added_mass, "sampled_configurations": len(samples),
        "nearest_center_ray_hits_m": nearest_center_ray_hits,
        "max_mount_translation_error_m": pose_error, "max_mount_rotation_matrix_error": rotation_error,
        "world_movement_m": world_movement,
        "scope": "Zero and signed 5-degree configurations; no full-workspace or measured extrinsic validation.",
    }


def render(output):
    from matplotlib import pyplot as plt
    arm = PositionArm(cameras=True)
    model, data = arm.model, arm.data
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.025, 0., 1.02]
    camera.distance, camera.azimuth, camera.elevation = 1.75, 160, -12
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    with mujoco.Renderer(model, width=640, height=480) as renderer:
        views = [("Assembly (existing CAD mounts)", camera),
                 ("Head: Gemini 335L", "camera_head_rgb"),
                 ("Left wrist: Gemini 2", "camera_left_wrist_rgb"),
                 ("Right wrist: Gemini 2", "camera_right_wrist_rgb")]
        for ax, (title, view) in zip(axes.flat, views):
            renderer.update_scene(data, view, scene_option=options)
            pixels = renderer.render()
            if np.std(pixels) < 1:
                raise RuntimeError(f"Rendered view is blank: {title}")
            ax.imshow(pixels)
            ax.set_title(title)
            ax.axis("off")
            if isinstance(view, mujoco.MjvCamera):
                plt.imsave(output / "assembly.png", pixels)
            else:
                plt.imsave(output / (view + ".png"), pixels)
        # Inspecting the sensor view matters: frame checks alone do not prove
        # that a camera is outside its own opaque housing.
    fig.tight_layout()
    fig.savefig(output / "camera_views.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    mounts = [("Head · eye recess", "head", 180, 0.40),
              ("Left · hand connector", "left_wrist", 275, 0.35),
              ("Right · hand connector", "right_wrist", 85, 0.35)]
    with mujoco.Renderer(model, width=640, height=480) as renderer:
        for ax, (title, role, azimuth, distance) in zip(axes, mounts):
            camid = model.camera(f"camera_{role}_rgb").id
            port = data.cam_xpos[camid]
            forward = -data.cam_xmat[camid].reshape(3, 3)[:, 2]
            camera.lookat[:] = port
            camera.distance, camera.azimuth, camera.elevation = distance, azimuth, -8
            renderer.update_scene(data, camera, scene_option=options)
            # Draw an optical-axis marker in the preview only.
            scene = renderer.scene
            marker = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(marker, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3),
                                np.zeros(3), np.eye(3).ravel(), np.array([.15, .85, 1., 1.]))
            mujoco.mjv_connector(marker, mujoco.mjtGeom.mjGEOM_ARROW, .002, port,
                                 port + .045 * forward)
            scene.ngeom += 1
            ax.imshow(renderer.render())
            ax.set_title(title)
            ax.axis("off")
    fig.savefig(output / "camera_mount_closeups.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/camera_validation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reports = [validate(side) for side in ("left", "right")]
    result = {"passed": all(r["passed"] for r in reports), "arms": reports}
    (args.output / "assembly_report.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.render:
        render(args.output)
    print(json.dumps({"passed": result["passed"], "arms": [
        {key: report[key] for key in ("side", "passed", "checks", "added_mass_kg", "nearest_center_ray_hits_m")}
        for report in reports]}, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
