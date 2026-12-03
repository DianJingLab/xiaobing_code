"""Train from scratch in simulation on a small residual around the DN110 lift."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from grasp_v3 import ENV_VERSION, GAMMA, PipeGraspV3

ROOT = Path(__file__).resolve().parent


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(path)


def save_model(policy, path):
    temporary = path.with_suffix('.tmp.zip')
    policy.save(temporary)
    temporary.replace(path)


def evaluate(env, predict, episodes, seed):
    trials = []
    for index in range(episodes):
        obs, _ = env.reset(seed=seed+index)
        total = peak_lift = peak_force = max_clear_lift = 0.
        while True:
            obs, reward, done, timeout, info = env.step(predict(obs))
            total += reward
            peak_lift = max(peak_lift, info['lift_m'])
            peak_force = max(peak_force, info['table_force_n'])
            if not info['table_contact'] and info['tilt_deg'] < 30:
                max_clear_lift = max(max_clear_lift, info['lift_m'])
            if done or timeout:
                trials.append({'seed': seed+index, 'reward': float(total), 'steps': env.count,
                               'peak_lift_m': peak_lift, 'peak_stable_airborne_lift_m': max_clear_lift,
                               'peak_sampled_table_force_n': peak_force, **info})
                break
    successes = [t for t in trials if t['is_success']]
    return {'episodes': episodes, 'successes': len(successes),
            'collisions': sum(t['forbidden_contact'] for t in trials),
            'mean_reward': float(np.mean([t['reward'] for t in trials])),
            'mean_final_tilt_success_deg': float(np.mean([t['tilt_deg'] for t in successes])) if successes else None,
            'mean_final_air_gap_success_m': float(np.mean([t['bottom_clearance_m'] for t in successes])) if successes else None,
            'mean_peak_stable_airborne_lift_m': float(np.mean([t['peak_stable_airborne_lift_m'] for t in trials])),
            'trials': trials}


class MonitorTraining(BaseCallback):
    def __init__(self, output, eval_interval, started):
        super().__init__()
        self.output, self.interval, self.started = output, eval_interval, started
        self.next_eval = eval_interval
        self.next_save = 4096
        self.env = PipeGraspV3()
        self.best = (-1, -float('inf'))

    def _on_step(self):
        if self.num_timesteps >= self.next_save:
            save_model(self.model, self.output/'latest_model.zip')
            write_json(self.output/'progress.json', {'steps': self.num_timesteps, 'environment_version': ENV_VERSION,
                       'elapsed_seconds': time.monotonic()-self.started})
            self.next_save += 4096
        if self.num_timesteps < self.next_eval:
            return True
        batch = evaluate(self.env, lambda obs: self.model.predict(obs, deterministic=True)[0], 12, 30300)
        score = (batch['successes'], batch['mean_reward'])
        if score > self.best:
            self.best = score
            save_model(self.model, self.output/'best_model.zip')
            write_json(self.output/'best_validation.json', {'steps': self.num_timesteps, **batch})
        summary = {k: v for k, v in batch.items() if k != 'trials'}
        with (self.output/'learning.jsonl').open('a') as stream:
            stream.write(json.dumps({'steps': self.num_timesteps, **summary})+'\n')
        print(f"Validation {self.num_timesteps:,}: {batch['successes']}/{batch['episodes']} stable free lifts; "
              f"collision={batch['collisions']}; mean reward={batch['mean_reward']:.2f}", flush=True)
        self.next_eval += self.interval
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps', type=int, default=131072)
    p.add_argument('--envs', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--eval-interval', type=int, default=8192)
    p.add_argument('--eval-episodes', type=int, default=24)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if min(args.steps, args.envs, args.eval_interval, args.eval_episodes) < 1:
        p.error('All counts must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        p.error('Choose a new output directory; prior runs are preserved')
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    vec = make_vec_env(PipeGraspV3, n_envs=args.envs, seed=args.seed,
                       vec_env_cls=SubprocVecEnv if args.envs > 1 else None,
                       vec_env_kwargs={'start_method': 'forkserver'} if args.envs > 1 else None)
    callback = MonitorTraining(args.output, args.eval_interval, started)
    rollout = 128 if args.steps < 4096 else 512
    policy = PPO('MlpPolicy', vec, n_steps=rollout, batch_size=min(256, rollout*args.envs),
                 learning_rate=2e-4, gamma=GAMMA, gae_lambda=.95, ent_coef=.0005,
                 policy_kwargs={'net_arch': [128, 128], 'log_std_init': -1.2},
                 seed=args.seed, device='cpu', verbose=1)
    write_json(args.output/'environment.json', {'version': ENV_VERSION, 'seed': args.seed, 'envs': args.envs,
               'target_steps': args.steps, 'action_shape': list(vec.action_space.shape),
               'observation_shape': list(vec.observation_space.shape), 'initialization': 'fresh PPO weights',
               'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                                 ('grasp_v3.py', 'approach_control.py', 'simulation.py', 'assets/a7_o6_dn110.xml')}})
    try:
        policy.learn(total_timesteps=args.steps, callback=callback)
        save_model(policy, args.output/'final_model.zip')
        best = args.output/'best_model.zip'
        selected = PPO.load(best, device='cpu') if best.is_file() else policy
        env = callback.env
        learned = evaluate(env, lambda obs: selected.predict(obs, deterministic=True)[0], args.eval_episodes, 50500)
        reference = evaluate(env, lambda _obs: np.zeros(5), args.eval_episodes, 50500)
        write_json(args.output/'evaluation.json', {'environment_version': ENV_VERSION,
                   'actual_training_steps': policy.num_timesteps, 'wall_seconds': time.monotonic()-started,
                   'learned_residual': learned, 'reference_only': reference,
                   'success_rule': 'Entire pipe >=8 mm off table with no table contact; >=50 mm rise, tilt<30 deg, speed<0.2 m/s, thumb and other finger contact for 0.4 s.'})
        print(f"Held out: PPO residual {learned['successes']}/{args.eval_episodes}, "
              f"reference alone {reference['successes']}/{args.eval_episodes} stable lifts", flush=True)
    except KeyboardInterrupt:
        save_model(policy, args.output/'interrupted_model.zip')
        write_json(args.output/'interrupted.json', {'environment_version': ENV_VERSION, 'steps': policy.num_timesteps})
        print('Interrupted checkpoint saved', flush=True)
    finally:
        vec.close()
        callback.env.close()


if __name__ == '__main__':
    main()
