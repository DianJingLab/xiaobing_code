"""Check exact visual conversion, full robot hold, free object support and bore."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from simulation import PipeSimulation

ROOT = Path(__file__).resolve().parent


def render(sim, output):
    from PIL import Image
    options = mujoco.MjvOption()
    options.geomgroup[3] = False
    options.geomgroup[4] = False
    options.sitegroup[:] = False
    camera = mujoco.MjvCamera()
    sim.model.vis.headlight.ambient[:] = .4
    sim.model.vis.headlight.diffuse[:] = .7
    views = [('scene_overview', [.28, .02, .8], 2.5, 150., -22.),
             ('pipe_closeup', sim.pipe_position, .34, -65., -30.)]
    with mujoco.Renderer(sim.model, width=1000, height=800) as renderer:
        for name, target, distance, azimuth, elevation in views:
            options.geomgroup[1] = name != 'pipe_closeup'
            camera.lookat[:] = target
            camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
            renderer.update_scene(sim.data, camera, scene_option=options)
            Image.fromarray(renderer.render()).save(output / (name+'.png'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    output = ROOT / 'validation'
    output.mkdir(exist_ok=True)
    metadata = json.loads((ROOT / 'assets/scene_info.json').read_text())
    sim = PipeSimulation()
    assert hashlib.sha256((ROOT/'assets/DN110_U031_detail_mm.stl').read_bytes()).hexdigest() == metadata['source_sha256']
    assert sim.model.mesh_facenum[sim.model.mesh('dn110_detail_visual').id] == metadata['triangles']
    initial_xy = sim.pipe_position[:2].copy()
    max_arm_error = 0.
    forbidden = False
    for step in range(10000):
        sim.step()
        if step > 1000:
            max_arm_error = max(max_arm_error, float(np.max(np.abs(sim.q-sim.target))))
        if step % 10 == 0:
            forbidden |= sim.contacts()['forbidden_contact']
    drift = float(np.linalg.norm(sim.pipe_position[:2]-initial_xy))
    gap = float(sim.pipe_position[2]-.0505-.75)
    tilt = float(np.rad2deg(np.arccos(np.clip(sim.data.xmat[sim.pipe_id].reshape(3, 3)[2, 2], -1, 1))))
    force = np.zeros(6)
    support = 0.
    for index, contact in enumerate(sim.data.contact):
        bodies = {int(sim.model.geom_bodyid[gid]) for gid in (contact.geom1, contact.geom2)}
        if bodies == {sim.pipe_id, sim.model.body('table').id}:
            mujoco.mj_contactForce(sim.model, sim.data, index, force)
            support += force[0]
    # Vertical rays through the bore must hit the tabletop, not a convex cap.
    ray_hits = []
    mask = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
    for offset in ([0., 0.], [.04, 0.], [0., .04], [-.04, 0.], [0., -.04], [.055, 0.]):
        point = np.r_[sim.pipe_position[:2]+offset, 1.1]
        geom = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(sim.model, sim.data, point, np.array([0., 0., -1.]), mask, True, -1, geom)
        name = sim.model.geom(int(geom[0])).name
        ray_hits.append({'offset_xy_m': offset, 'geom': name, 'distance_m': float(distance)})
    assert all(row['geom'] == 'table_top' for row in ray_hits[:-1]), ray_hits
    assert ray_hits[-1]['geom'].startswith('dn110_collision_'), ray_hits
    assert drift < .001 and abs(gap) < .0005 and tilt < .5
    assert not forbidden and max_arm_error < np.deg2rad(.3)
    assert abs(support-metadata['assumed_mass_kg']*9.81) < .03
    if args.render:
        render(sim, output)
    # Demonstrate a real, gravity-driven fall and new landing, rather than a
    # static mesh at a visually plausible pose. State edit occurs only at reset.
    sim.reset()
    sim.data.qpos[sim.pipe_q+2] += .08
    mujoco.mj_forward(sim.model, sim.data)
    highest = float(sim.pipe_position[2])
    for _ in range(1500):
        sim.step()
    assert highest-sim.pipe_position[2] > .075 and sim.contacts()['table_contact']
    report = {'passed': True, 'robot_independent_joints': 26, 'robot_mimic_joints': 10,
              'total_qpos': sim.model.nq, 'actuators': sim.model.nu, 'camera_views': sim.model.ncam,
              'pipe_visual_triangles': metadata['triangles'], 'pipe_collision_geoms': metadata['collision_geoms'],
              'hold_test_seconds': 20, 'pipe_xy_drift_m': drift, 'pipe_table_gap_m': gap,
              'pipe_tilt_deg': tilt, 'max_settled_joint_error_deg': float(np.rad2deg(max_arm_error)),
              'table_support_force_n': float(support), 'bore_rays': ray_hits,
              'free_fall_and_landing_passed': True, 'mujoco_warning_count': int(sim.data.warning.number.sum()),
              'training_status': 'Environment validated; no successful trained grasp policy claimed.'}
    (output/'scene_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
