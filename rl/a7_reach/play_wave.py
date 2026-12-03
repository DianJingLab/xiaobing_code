"""Replay the learned wrist wave in MuJoCo, or export an actual simulation GIF."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import threading
import time

import mujoco
from stable_baselines3 import PPO
from stable_baselines3.common.utils import check_for_correct_spaces
import torch

from wave_env import A7Wave, STEP_SECONDS

ROOT = Path(__file__).resolve().parent


@contextmanager
def passive_viewer(model, data):
    import mujoco.viewer as mj_viewer

    previous = set(threading.enumerate())
    handle = mj_viewer.launch_passive(model, data)
    render_threads = set(threading.enumerate()) - previous
    try:
        yield handle
    finally:
        handle.close()
        # launch_passive owns a daemon render thread. Let it release its GL
        # context before Python tears down the model and process on Linux.
        for thread in render_threads:
            thread.join(timeout=5.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, default=ROOT / 'policies/o6_left_wave/best_model.zip')
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--gif', type=Path)
    parser.add_argument('--episodes', type=int, default=1, help='0 loops until the viewer closes')
    parser.add_argument('--seed', type=int, default=50000)
    args = parser.parse_args()
    if args.episodes < 0 or (args.episodes == 0 and not args.viewer):
        parser.error('Infinite playback requires --viewer')
    if args.gif and args.episodes != 1:
        parser.error('--gif requires exactly one episode')
    if not args.policy.is_file():
        parser.error(f'Checkpoint not found: {args.policy}')
    torch.set_num_threads(1)
    env = A7Wave(cameras=True)
    policy = PPO.load(args.policy, device='cpu')
    check_for_correct_spaces(env, policy.observation_space, policy.action_space)
    renderer = None
    frames = []
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    if args.gif:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
        renderer = mujoco.Renderer(env.model, width=640, height=600)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0., .1, 1.02]
    camera.distance, camera.azimuth, camera.elevation = 1.9, 0., -8.
    obs, _ = env.reset(seed=args.seed)
    if args.viewer:
        context = passive_viewer(env.model, env.data)
    else:
        context = nullcontext(None)
    all_success = True
    try:
        with context as viewer:
            if viewer is not None:
                viewer.cam.lookat[:] = camera.lookat
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.9, 0., -8.
                viewer.opt.geomgroup[3] = 0
            episode = 0
            while args.episodes == 0 or episode < args.episodes:
                if episode:
                    obs, _ = env.reset()
                started = time.monotonic()
                while True:
                    if viewer is not None and not viewer.is_running():
                        return 0
                    obs, _, done, timeout, info = env.step(policy.predict(obs, deterministic=True)[0])
                    if renderer is not None and (env.count % 2 == 0 or done or timeout):
                        renderer.update_scene(env.data, camera=camera, scene_option=options)
                        frame = Image.fromarray(renderer.render())
                        label = f"{info['phase'].upper()} | PPO wrist wave | {env.count * STEP_SECONDS:.1f} s"
                        ImageDraw.Draw(frame).text((15, 15), label, font=font, fill='white',
                                                  stroke_width=1, stroke_fill='black')
                        frames.append(frame)
                    if viewer is not None:
                        viewer.sync()
                        time.sleep(max(0., started + env.count * STEP_SECONDS - time.monotonic()))
                    if done or timeout:
                        all_success &= info['is_success']
                        print(f"Wave {episode + 1}: {'success' if info['is_success'] else 'failed'}, "
                              f"{info['cycles_completed']}/3 cycles, RMSE {info['wave_rmse_deg']:.3f} deg, "
                              f"contact={info['contact']}", flush=True)
                        break
                episode += 1
                if viewer is not None:
                    pause_end = time.monotonic() + 1.
                    while time.monotonic() < pause_end and viewer.is_running():
                        env.arm.command_step(env.arm.target)
                        viewer.sync()
                        time.sleep(.01)
        if args.gif:
            args.gif.parent.mkdir(parents=True, exist_ok=True)
            frames[0].save(args.gif, save_all=True, append_images=frames[1:], duration=80, loop=0)
            print(f'Wrote {args.gif}', flush=True)
        return 0 if all_success else 1
    finally:
        if renderer is not None:
            renderer.close()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
