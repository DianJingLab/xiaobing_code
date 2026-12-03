"""Train/evaluate the PPO wrist controller used by the hybrid waving task."""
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

from wave_env import (A7Wave, AMPLITUDE_DEG, MAX_STEPS, PERIOD_SECONDS, POSE_DEG,
                      RMSE_LIMIT_DEG, STEP_SECONDS, WRIST)

ROOT = Path(__file__).resolve().parent


def evaluate(env, predict, count=100, seed=50_000):
    trials = []
    for i in range(count):
        obs, _ = env.reset(seed=seed + i)
        while True:
            obs, _, done, timeout, info = env.step(predict(obs))
            if done or timeout:
                trials.append({'seed': seed + i, **info,
                               'minima_deg': env.minima.tolist(), 'maxima_deg': env.maxima.tolist()})
                break
    return {'episodes': count, 'successes': sum(x['is_success'] for x in trials),
            'contacts': sum(x['contact'] for x in trials),
            'mean_wave_rmse_deg': float(np.mean([x['wave_rmse_deg'] for x in trials])),
            'max_wave_rmse_deg': max(x['wave_rmse_deg'] for x in trials),
            'mean_cycles_completed': float(np.mean([x['cycles_completed'] for x in trials])),
            'max_other_error_deg': max(x['other_peak_error_deg'] for x in trials), 'trials': trials}


class Validate(BaseCallback):
    def __init__(self, output, interval):
        super().__init__()
        self.output, self.interval, self.next_eval = output, interval, interval
        self.env = A7Wave()
        self.best = (-1, -np.inf)

    def _on_step(self):
        if self.num_timesteps < self.next_eval:
            return True
        stats = evaluate(self.env, lambda obs: self.model.predict(obs, deterministic=True)[0], 12, 30_000)
        stats.pop('trials')
        with (self.output / 'learning.jsonl').open('a') as stream:
            stream.write(json.dumps({'steps': self.num_timesteps, **stats}) + '\n')
        print(f"Validation {self.num_timesteps:,}: {stats['successes']}/12, "
              f"wave RMSE {stats['mean_wave_rmse_deg']:.3f} deg, "
              f"cycles {stats['mean_cycles_completed']:.1f}/3", flush=True)
        score = (stats['successes'], -stats['mean_wave_rmse_deg'])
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
    env = A7Wave()
    obs, _ = env.reset(seed=50_000)
    rows = []
    while True:
        obs, _, done, timeout, info = env.step(policy.predict(obs, deterministic=True)[0])
        rows.append((env.count * STEP_SECONDS, info['target_angle_deg'], info['angle_deg']))
        if done or timeout:
            break
    data = np.array(rows)
    np.savetxt(output / 'example_trajectory.csv', data, delimiter=',',
               header='time_s,target_wrist_deg,actual_wrist_deg', comments='')
    learning = [json.loads(x) for x in (output / 'learning.jsonl').read_text().splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), constrained_layout=True)
    axes[0].plot([x['steps'] for x in learning], [x['mean_wave_rmse_deg'] for x in learning], 'o-')
    axes[0].axhline(RMSE_LIMIT_DEG, linestyle='--', color='gray', label='Pass threshold')
    axes[0].set(xlabel='Training steps', ylabel='Validation wave RMSE (deg)')
    axes[0].legend()
    axes[1].plot(data[:, 0], data[:, 1], '--', label='Reference')
    axes[1].plot(data[:, 0], data[:, 2], label='PPO + scripted lift/lower')
    axes[1].axvspan(2.4, 8.4, alpha=.1, color='green')
    axes[1].set(xlabel='Time (s)', ylabel='Left wrist L6 angle (deg)')
    axes[1].legend()
    fig.savefig(output / 'learning_curve.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=204_800)
    parser.add_argument('--envs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/ppo_wave')
    args = parser.parse_args()
    if args.steps < 1 or args.envs < 1:
        parser.error('--steps and --envs must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    check_env(A7Wave(), warn=True)
    env = make_vec_env(A7Wave, n_envs=args.envs, seed=args.seed,
                       vec_env_cls=SubprocVecEnv if args.envs > 1 else None,
                       vec_env_kwargs={'start_method': 'fork'} if args.envs > 1 else None,
                       monitor_dir=str(args.output / 'monitor'))
    callback = Validate(args.output, min(32_768, args.steps))
    start = time.monotonic()
    try:
        model = PPO('MlpPolicy', env, seed=args.seed, device='cpu', n_steps=256, batch_size=256,
                    gamma=.98, gae_lambda=.95, learning_rate=3e-4, ent_coef=.001,
                    policy_kwargs={'net_arch': [64, 64], 'log_std_init': -.75}, verbose=0)
        model.learn(total_timesteps=args.steps, callback=callback)
        model.save(args.output / 'final_model')
    finally:
        env.close()
    elapsed = time.monotonic() - start
    policy = PPO.load(args.output / 'best_model.zip', device='cpu')
    test_env = A7Wave()
    rng = np.random.default_rng(50_000)
    report = {'task': 'wave', 'control': 'scripted arm lift/lower + PPO wrist offset',
              'policy_joint': test_env.arm.joint_names[WRIST], 'pose_deg': POSE_DEG.tolist(),
              'amplitude_deg': AMPLITUDE_DEG, 'period_seconds': PERIOD_SECONDS, 'wave_cycles': 3,
              'wave_rmse_limit_deg': RMSE_LIMIT_DEG, 'episode_seconds': MAX_STEPS * STEP_SECONDS,
              'initial_wrist_offset_range_deg': [-.5, .5], 'initial_wrist_speed_range_deg_s': [-2, 2],
              'training_seed': args.seed, 'training_steps': model.num_timesteps,
              'best_checkpoint_steps': int((args.output / 'best_steps.txt').read_text()),
              'training_wall_seconds': elapsed, 'validation_seed_start': 30_000, 'test_seed_start': 50_000,
              'versions': {'mujoco': mujoco.__version__, 'sb3': stable_baselines3.__version__,
                           'gymnasium': gymnasium.__version__, 'torch': torch.__version__},
              'scene_sha256': hashlib.sha256((ROOT / 'assets/a7_left.xml').read_bytes()).hexdigest()}
    report['ppo'] = evaluate(test_env, lambda obs: policy.predict(obs, deterministic=True)[0])
    report['zero_offset_action'] = evaluate(test_env, lambda _: np.zeros(1))
    report['random'] = evaluate(test_env, lambda _: rng.uniform(-1., 1., 1))
    (args.output / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
    save_plot(args.output, policy)
    for name in ('ppo', 'zero_offset_action', 'random'):
        stats = report[name]
        print(f"{name}: {stats['successes']}/{stats['episodes']}, "
              f"wave RMSE {stats['mean_wave_rmse_deg']:.3f} deg, contacts {stats['contacts']}")


if __name__ == '__main__':
    main()
