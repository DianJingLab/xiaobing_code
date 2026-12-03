"""Open the full scene; optional simulation-only left hand controls/policy replay."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import threading
import time

import mujoco
import numpy as np

from simulation import PipeSimulation


@contextmanager
def passive_viewer(model, data, key_callback):
    import mujoco.viewer
    before = set(threading.enumerate())
    viewer = mujoco.viewer.launch_passive(model, data, key_callback=key_callback)
    threads = set(threading.enumerate())-before
    try:
        yield viewer
    finally:
        viewer.close()
        for thread in threads:
            thread.join(timeout=5.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, help='Replay a trained grasp PPO; default holds robot still')
    parser.add_argument('--seconds', type=float, default=0., help='0 keeps the viewer open')
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument('--v3', action='store_true', help='Use V3; without a checkpoint replay its reference lift')
    versions.add_argument('--v4', action='store_true', help='Use V4 contact feedback, with an optional PPO checkpoint')
    parser.add_argument('--scenario', choices=('nominal', 'slippery', 'heavy', 'position', 'combined'),
                        default='nominal', help='Test scenario for V4 replay')
    args = parser.parse_args()
    policy = None
    if args.v4:
        from grasp_v4 import PipeGraspV4, scenario
        env = PipeGraspV4()
    elif args.v3:
        from grasp_v3 import PipeGraspV3
        env = PipeGraspV3()
    else:
        from grasp_env import A7PipeGrasp
        env = A7PipeGrasp()
    sim = env.sim
    replay_seed = 58000 if args.v4 else 50000

    def reset():
        nonlocal replay_seed
        seed = replay_seed
        replay_seed += 1
        options = scenario(seed, args.scenario) if args.v4 else None
        return env.reset(seed=seed, options=options)

    obs, _ = reset()
    if args.policy:
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.utils import check_for_correct_spaces
        torch.set_num_threads(1)
        policy = PPO.load(args.policy, device='cpu')
        check_for_correct_spaces(env, policy.observation_space, policy.action_space)
    controls = {'reset': False, 'close': False}

    def key(code):
        if code == ord('R'):
            controls['reset'] = True
        elif code == ord('C'):
            controls['close'] = True
        elif code == ord('O'):
            controls['close'] = False

    replay = policy is not None or args.v3 or args.v4
    print('Simulation only. R: reset episode.' if replay else
          'Simulation only. R: reset; C: close left O6; O: open left O6.', flush=True)
    with passive_viewer(sim.model, sim.data, key) as viewer:
        viewer.cam.lookat[:] = [.28, .02, .8]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.5, 150., -22.
        viewer.opt.geomgroup[3] = False
        viewer.opt.geomgroup[4] = False
        viewer.opt.sitegroup[:] = False
        started = time.monotonic()
        while viewer.is_running() and (args.seconds <= 0 or time.monotonic()-started < args.seconds):
            tick = time.monotonic()
            if controls['reset']:
                if env:
                    obs, _ = reset()
                else:
                    sim.reset()
                controls['reset'] = False
            if replay:
                action = policy.predict(obs, deterministic=True)[0] if policy is not None else np.zeros(5)
                obs, _, done, timeout, info = env.step(action)
                if done or timeout:
                    print(info, flush=True)
                    obs, _ = reset()
            else:
                target = sim.target.copy()
                closed = np.array([.65, .35, .9, .9, .9, .9]) if controls['close'] else np.zeros(6)
                target[sim.left_hand] += np.clip(closed-target[sim.left_hand], -.02, .02)
                sim.set_target(target)
                for _ in range(10):
                    sim.step()
            viewer.sync()
            time.sleep(max(0., (.04 if replay else .02)-(time.monotonic()-tick)))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
