"""Train PPO on one elbow joint; validate and test on separate reset seeds."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import gymnasium
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import stable_baselines3
import torch

from simple_joint_env import (A7SimpleJoint, ACTION_STEP_DEG, GOAL_DEG, HOLD_STEPS,
                              JOINT, MAX_STEPS, SPEED_TOLERANCE_DEG_S, STEP_SECONDS,
                              TOLERANCE_DEG)

ROOT = Path(__file__).resolve().parent


def evaluate(env, predict, count=100, seed=50_000):
    trials = []
    for i in range(count):
        obs, info = env.reset(seed=seed + i)
        initial = info['angle_deg']
        peak_other = 0.
        total = 0.
        while True:
            obs, reward, done, timeout, info = env.step(predict(obs))
            peak_other = max(peak_other, info['other_error_deg'])
            total += reward
            if done or timeout:
                trials.append({'seed': seed + i, 'initial_angle_deg': initial, **info,
                               'seconds': env.count * STEP_SECONDS, 'reward': total,
                               'peak_other_error_deg': peak_other})
                break
    return {'episodes': count, 'successes': sum(x['is_success'] for x in trials),
            'contacts': sum(x['contact'] for x in trials),
            'mean_final_error_deg': float(np.mean([x['error_deg'] for x in trials])),
            'p95_final_error_deg': float(np.percentile([x['error_deg'] for x in trials], 95)),
            'max_other_error_deg': max(x['peak_other_error_deg'] for x in trials),
            'mean_seconds': float(np.mean([x['seconds'] for x in trials])), 'trials': trials}


class Validate(BaseCallback):
    def __init__(self, output, interval):
        super().__init__()
        self.output, self.interval, self.next_eval = output, interval, interval
        self.env = A7SimpleJoint()
        self.best = (-1, -np.inf)

    def _on_step(self):
        if self.num_timesteps < self.next_eval:
            return True
        stats = evaluate(self.env, lambda obs: self.model.predict(obs, deterministic=True)[0], 24, 30_000)
        stats.pop('trials')
        with (self.output / 'learning.jsonl').open('a') as stream:
            stream.write(json.dumps({'steps': self.num_timesteps, **stats}) + '\n')
        print(f"Validation {self.num_timesteps:,}: {stats['successes']}/24, "
              f"error {stats['mean_final_error_deg']:.3f} deg", flush=True)
        score = (stats['successes'], -stats['mean_final_error_deg'])
        if score > self.best:
            self.best = score
            self.model.save(self.output / 'best_model')
            (self.output / 'best_steps.txt').write_text(f'{self.num_timesteps}\n')
        self.next_eval += self.interval
        return True


def save_plot(output, policy):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    env = A7SimpleJoint()
    obs, _ = env.reset(seed=50_000)
    times, angles = [0.], [np.rad2deg(env.arm.q[JOINT])]
    while True:
        obs, _, done, timeout, _ = env.step(policy.predict(obs, deterministic=True)[0])
        times.append(env.count * STEP_SECONDS)
        angles.append(np.rad2deg(env.arm.q[JOINT]))
        if done or timeout:
            break
    rows = [json.loads(line) for line in (output / 'learning.jsonl').read_text().splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    axes[0].plot([x['steps'] for x in rows], [100 * x['successes'] / x['episodes'] for x in rows], 'o-')
    axes[0].set(xlabel='Training steps', ylabel='Validation success (%)', ylim=(-5, 105))
    axes[1].axhspan(GOAL_DEG - TOLERANCE_DEG, GOAL_DEG + TOLERANCE_DEG, alpha=.15, color='green')
    axes[1].axhline(GOAL_DEG, color='gray', linestyle='--', label='5 deg goal')
    axes[1].plot(times, angles, label='PPO elbow')
    axes[1].set(xlabel='Simulation time (s)', ylabel='Left elbow angle (deg)')
    axes[1].legend()
    fig.savefig(output / 'learning_curve.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=102_400)
    parser.add_argument('--envs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/ppo_simple_joint')
    args = parser.parse_args()
    if args.steps < 1 or args.envs < 1:
        parser.error('--steps and --envs must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    check_env(A7SimpleJoint(), warn=True)
    env = make_vec_env(A7SimpleJoint, n_envs=args.envs, seed=args.seed,
                       vec_env_cls=SubprocVecEnv if args.envs > 1 else None,
                       vec_env_kwargs={'start_method': 'fork'} if args.envs > 1 else None,
                       monitor_dir=str(args.output / 'monitor'))
    callback = Validate(args.output, min(8192, args.steps))
    started = time.monotonic()
    try:
        model = PPO('MlpPolicy', env, seed=args.seed, device='cpu', n_steps=256, batch_size=256,
                    gamma=.98, gae_lambda=.95, learning_rate=3e-4, ent_coef=.001,
                    policy_kwargs={'net_arch': [64, 64], 'log_std_init': -.75}, verbose=0)
        model.learn(total_timesteps=args.steps, callback=callback)
        model.save(args.output / 'final_model')
    finally:
        env.close()
    elapsed = time.monotonic() - started
    policy = PPO.load(args.output / 'best_model.zip', device='cpu')
    test_env = A7SimpleJoint()
    random = np.random.default_rng(50_000)
    report = {'task': 'simple_joint', 'algorithm': 'PPO', 'joint': test_env.arm.joint_names[JOINT],
              'goal_deg': GOAL_DEG, 'tolerance_deg': TOLERANCE_DEG,
              'speed_tolerance_deg_s': SPEED_TOLERANCE_DEG_S,
              'hold_seconds': HOLD_STEPS * STEP_SECONDS, 'max_seconds': MAX_STEPS * STEP_SECONDS,
              'action_step_deg': ACTION_STEP_DEG, 'control_seconds': STEP_SECONDS,
              'reset_angle_range_deg': [-3, 1], 'reset_speed_range_deg_s': [-2, 2],
              'training_seed': args.seed, 'training_steps': model.num_timesteps,
              'best_checkpoint_steps': int((args.output / 'best_steps.txt').read_text()),
              'training_wall_seconds': elapsed, 'validation_seed_start': 30_000, 'test_seed_start': 50_000,
              'versions': {'mujoco': mujoco.__version__, 'sb3': stable_baselines3.__version__,
                           'gymnasium': gymnasium.__version__, 'torch': torch.__version__},
              'scene_sha256': hashlib.sha256((ROOT / 'assets/a7_left.xml').read_bytes()).hexdigest()}
    report['ppo'] = evaluate(test_env, lambda obs: policy.predict(obs, deterministic=True)[0])
    report['random'] = evaluate(test_env, lambda _: random.uniform(-1., 1., 1))
    report['hold_initial'] = evaluate(test_env, lambda _: np.zeros(1))
    (args.output / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
    save_plot(args.output, policy)
    for name in ('ppo', 'random', 'hold_initial'):
        value = report[name]
        print(f"{name}: {value['successes']}/{value['episodes']}, "
              f"error {value['mean_final_error_deg']:.3f} deg, contacts {value['contacts']}")


if __name__ == '__main__':
    main()
