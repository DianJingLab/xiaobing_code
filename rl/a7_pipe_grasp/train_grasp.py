"""Train/evaluate a simulation-only PPO grasp policy; success uses real contacts."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import torch

from grasp_env import A7PipeGrasp, ENV_VERSION

ROOT = Path(__file__).resolve().parent


def evaluate(env, predict, episodes, seed):
    trials = []
    for index in range(episodes):
        obs, initial = env.reset(seed=seed+index)
        peak_lift = total = 0.
        while True:
            obs, reward, done, timeout, info = env.step(predict(obs))
            peak_lift = max(peak_lift, info['lift_m'])
            total += reward
            if done or timeout:
                trials.append({'seed': seed+index, 'reward': float(total), 'peak_lift_m': peak_lift,
                               'steps': env.count, 'initial_distance_m': initial['distance_m'], **info})
                break
    return {'episodes': episodes, 'successes': sum(t['is_success'] for t in trials),
            'collisions': sum(t['termination_reason'] == 'collision' for t in trials),
            'mean_episode_steps': float(np.mean([t['steps'] for t in trials])),
            'minimum_final_wrist_clearance_m': min(t['wrist_clearance_m'] for t in trials),
            'mean_reward': float(np.mean([t['reward'] for t in trials])),
            'mean_final_distance_m': float(np.mean([t['distance_m'] for t in trials])), 'trials': trials}


class Validate(BaseCallback):
    def __init__(self, output, interval):
        super().__init__()
        self.output, self.interval, self.next_eval = output, interval, interval
        self.env = A7PipeGrasp()
        self.best = (-1, -float('inf'))
        self.next_checkpoint = 4096

    def _on_step(self):
        if self.num_timesteps >= self.next_checkpoint:
            self.model.save(self.output / 'latest_model')
            (self.output / 'progress.json').write_text(json.dumps({'steps': self.num_timesteps,
                'environment_version': ENV_VERSION, 'elapsed_seconds': time.time()-self.model.start_time/1e9}, indent=2)+'\n')
            self.next_checkpoint += 4096
        if self.num_timesteps < self.next_eval:
            return True
        report = evaluate(self.env, lambda obs: self.model.predict(obs, deterministic=True)[0], 8, 30000)
        score = (report['successes'], report['mean_reward'])
        if score > self.best:
            self.best = score
            self.model.save(self.output / 'best_model')
            (self.output / 'best_validation.json').write_text(json.dumps(report, indent=2)+'\n')
        report.pop('trials')
        with (self.output / 'learning.jsonl').open('a') as stream:
            stream.write(json.dumps({'steps': self.num_timesteps, **report})+'\n')
        print(f"Validation {self.num_timesteps:,}: {report['successes']}/8 physical grasps", flush=True)
        print(f"  collisions={report['collisions']}/8, mean episode={report['mean_episode_steps']:.1f} steps, "
              f"wrist clearance>={report['minimum_final_wrist_clearance_m']:.3f} m", flush=True)
        self.next_eval += self.interval
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=1_000_000)
    parser.add_argument('--envs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval-episodes', type=int, default=20)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/ppo_dn110_v2')
    args = parser.parse_args()
    if args.steps <= 0 or args.envs <= 0 or args.eval_episodes <= 0:
        parser.error('steps, envs and eval-episodes must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('Output folder is not empty; choose a new output to preserve prior runs')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    vec = make_vec_env(A7PipeGrasp, n_envs=args.envs, seed=args.seed,
                       vec_env_cls=SubprocVecEnv if args.envs > 1 else None,
                       vec_env_kwargs={'start_method': 'forkserver'} if args.envs > 1 else None)
    callback = Validate(args.output, 32768)
    steps = 128 if args.steps < 2048 else 512
    policy = PPO('MlpPolicy', vec, n_steps=steps, batch_size=min(256, steps*args.envs),
                 learning_rate=3e-4, gamma=.99, gae_lambda=.95, ent_coef=.005,
                 policy_kwargs={'net_arch': [128, 128]}, seed=args.seed, device='cpu', verbose=1)
    (args.output / 'environment.json').write_text(json.dumps({'version': ENV_VERSION,
        'action_shape': list(vec.action_space.shape), 'observation_shape': list(vec.observation_space.shape),
        'action_description': 'Cartesian dx/dy/dz + yaw + six independent O6 joint increments',
        'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ('grasp_env.py', 'approach_control.py', 'simulation.py')}}, indent=2)+'\n')
    try:
        policy.learn(total_timesteps=args.steps, callback=callback)
        policy.save(args.output / 'final_model')
        # Selection uses validation seeds; final tests use disjoint reset seeds.
        selected = PPO.load(args.output / 'best_model.zip', device='cpu') if (args.output / 'best_model.zip').is_file() else policy
        eval_env = A7PipeGrasp()
        learned = evaluate(eval_env, lambda obs: selected.predict(obs, deterministic=True)[0], args.eval_episodes, 50000)
        zero = evaluate(eval_env, lambda obs: np.zeros(eval_env.action_space.shape), args.eval_episodes, 50000)
        rng = np.random.default_rng(90000)
        random = evaluate(eval_env, lambda obs: rng.uniform(-1., 1., eval_env.action_space.shape), args.eval_episodes, 50000)
        scene = ROOT / 'assets/a7_o6_dn110.xml'
        report = {'environment_version': ENV_VERSION, 'actual_training_steps': policy.num_timesteps, 'wall_seconds': time.monotonic()-started,
                  'seed': args.seed, 'scene_sha256': hashlib.sha256(scene.read_bytes()).hexdigest(),
                  'learned': learned, 'zero_action': zero, 'random_action': random,
                  'success_rule': 'Lift >=5 cm, thumb+finger force contacts, no table contact, tilt<30 deg, speed<0.2 m/s, maintained 0.4 s.',
                  'scope': 'Simulation only. A saved model does not imply successful grasp training; use held-out successes above.'}
        (args.output / 'evaluation.json').write_text(json.dumps(report, indent=2)+'\n')
        print(f"Held-out: {learned['successes']}/{args.eval_episodes} successful grasps; saved {args.output}", flush=True)
    except KeyboardInterrupt:
        policy.save(args.output / 'interrupted_model')
        (args.output / 'interrupted.json').write_text(json.dumps({'steps': policy.num_timesteps,
            'environment_version': ENV_VERSION, 'status': 'interrupted, model saved'}, indent=2)+'\n')
        print('Interrupted; current policy saved to interrupted_model.zip', flush=True)
    finally:
        vec.close()
        callback.env.close()


if __name__ == '__main__':
    main()
