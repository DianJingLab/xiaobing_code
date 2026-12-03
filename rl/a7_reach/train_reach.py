"""Train, checkpoint and evaluate a PPO policy for the A7 left palm reach task."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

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

from reach_env import ACTION_SCALE, A7Reach, HOLD_STEPS, STEP_SECONDS, TOLERANCE_M

ROOT = Path(__file__).resolve().parent


def evaluate(env, predict, count, seed):
    episodes = []
    for i in range(count):
        obs, info = env.reset(seed=seed + i)
        initial = info['distance_m']
        total = 0.
        best = initial
        while True:
            obs, reward, terminated, truncated, info = env.step(predict(obs))
            total += reward
            best = min(best, info['distance_m'])
            if terminated or truncated:
                episodes.append({'seed': seed + i, 'initial_m': initial, 'final_m': info['distance_m'],
                                 'best_m': best, 'seconds': env.count * STEP_SECONDS,
                                 'success': info['is_success'], 'contact': info['contact'],
                                 'reward': total, 'goal_m': env.target.tolist()})
                break
    return {'episodes': count, 'successes': sum(x['success'] for x in episodes),
            'success_rate': float(np.mean([x['success'] for x in episodes])),
            'contacts': sum(x['contact'] for x in episodes),
            'mean_final_m': float(np.mean([x['final_m'] for x in episodes])),
            'median_final_m': float(np.median([x['final_m'] for x in episodes])),
            'p95_final_m': float(np.percentile([x['final_m'] for x in episodes], 95)),
            'mean_reward': float(np.mean([x['reward'] for x in episodes])), 'trials': episodes}


def ik_action(env):
    jac = np.empty((3, env.model.nv))
    mujoco.mj_jacBody(env.model, env.data, jac, None, env.palm_id)
    desired = env.target - env.palm
    delta = jac.T @ np.linalg.solve(jac @ jac.T + .0025 * np.eye(3), desired * .35)
    return np.clip((env.arm.q + delta - env.arm.target) / ACTION_SCALE, -1., 1.)


class EvaluateCheckpoints(BaseCallback):
    def __init__(self, output, interval):
        super().__init__()
        self.output = output
        self.interval = interval
        self.next_eval = interval
        self.env = A7Reach()
        self.best = (-1, -np.inf)

    def _on_step(self):
        if self.num_timesteps < self.next_eval:
            return True
        metrics = evaluate(self.env, lambda obs: self.model.predict(obs, deterministic=True)[0], 24, 30_000)
        metrics.pop('trials')
        with (self.output / 'learning.jsonl').open('a') as stream:
            stream.write(json.dumps({'steps': self.num_timesteps, **metrics}) + '\n')
        print(f"Validation {self.num_timesteps:,} steps: {metrics['successes']}/24, "
              f"mean error {1000 * metrics['mean_final_m']:.1f} mm", flush=True)
        score = (metrics['successes'], -metrics['mean_final_m'])
        if score > self.best:
            self.best = score
            self.model.save(self.output / 'best_model')
            (self.output / 'best_steps.txt').write_text(f'{self.num_timesteps}\n')
        self.next_eval += self.interval
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=204_800)
    parser.add_argument('--envs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs' / 'ppo_o6_left')
    args = parser.parse_args()
    if args.steps < 1 or args.envs < 1:
        parser.error('--steps and --envs must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    check_env(A7Reach(), warn=True)
    env = make_vec_env(A7Reach, n_envs=args.envs, seed=args.seed,
                       vec_env_cls=SubprocVecEnv if args.envs > 1 else None,
                       vec_env_kwargs={'start_method': 'fork'} if args.envs > 1 else None,
                       monitor_dir=str(args.output / 'monitor'))
    interval = min(16_384, args.steps)
    callback = EvaluateCheckpoints(args.output, interval)
    try:
        model = PPO('MlpPolicy', env, seed=args.seed, device='cpu', n_steps=256,
                    batch_size=256, gamma=.985, gae_lambda=.95, learning_rate=3e-4,
                    ent_coef=.003, policy_kwargs={'net_arch': [128, 128], 'log_std_init': -.75}, verbose=1)
        model.learn(total_timesteps=args.steps, callback=callback, log_interval=4)
        model.save(args.output / 'final_model')
    finally:
        env.close()
    best = PPO.load(args.output / 'best_model.zip', device='cpu')
    test_env = A7Reach()
    seed, count = 50_000, 100
    random = np.random.default_rng(seed)
    report = {'algorithm': 'PPO', 'training_seed': args.seed, 'training_steps': model.num_timesteps,
              'best_checkpoint_steps': int((args.output / 'best_steps.txt').read_text()),
              'test_seed_start': seed, 'tolerance_m': TOLERANCE_M,
              'hold_steps': HOLD_STEPS, 'control_seconds': STEP_SECONDS,
              'versions': {'mujoco': mujoco.__version__, 'sb3': stable_baselines3.__version__,
                           'gymnasium': gymnasium.__version__, 'torch': torch.__version__},
              'scene_sha256': hashlib.sha256((ROOT / 'assets/a7_left.xml').read_bytes()).hexdigest()}
    report['ppo'] = evaluate(test_env, lambda obs: best.predict(obs, deterministic=True)[0], count, seed)
    report['random'] = evaluate(test_env, lambda _: random.uniform(-1, 1, 7), count, seed)
    report['ik'] = evaluate(test_env, lambda _: ik_action(test_env), count, seed)
    (args.output / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
    for name in ('ppo', 'random', 'ik'):
        value = report[name]
        print(f"{name}: {value['successes']}/{count}, error {value['mean_final_m']*1000:.1f} mm, "
              f"contact episodes {value['contacts']}")


if __name__ == '__main__':
    main()
