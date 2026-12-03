"""Continue the V3 actor on randomized V4 grasp scenarios in MuJoCo."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from grasp_v3 import GAMMA, MAX_STEPS, PIPE_XY, PipeGraspV3
from grasp_v4 import ENV_VERSION, PipeGraspV4, scenario
from train_grasp_v3 import save_model, write_json

CASES = ('nominal', 'slippery', 'heavy', 'position', 'combined')
ROOT = Path(__file__).resolve().parent


def reset_v3(env, seed, condition):
    """Replay V3 under the same physical conditions and position estimate as V4."""
    actual = condition['offset']
    mu = condition['friction_scale']
    obs, info = env.reset(seed=seed, options={**condition, 'offset': actual+condition['error']})
    hand = np.array([env.model.body(int(body)).name.startswith('hand_left_')
                     for body in env.model.geom_bodyid]) & (env.model.geom_contype > 0)
    env.model.geom_friction[hand, 0] = mu
    env.data.qpos[env.sim.pipe_q:env.sim.pipe_q+2] = PIPE_XY+actual
    mujoco.mj_forward(env.model, env.data)
    env.state = env.measure()
    return env.observation(), info


def evaluate(env, predict, count, seed, cases=CASES):
    report = {}
    for case in cases:
        trials = []
        for index in range(count):
            episode_seed = seed+index
            condition = scenario(episode_seed, case)
            setup = {'seed': episode_seed, 'mass_scale': condition['mass_scale'],
                     'friction_scale': condition['friction_scale'], 'offset_xy_m': condition['offset'].tolist(),
                     'estimate_error_xy_m': condition['error'].tolist()}
            if isinstance(env, PipeGraspV4):
                obs, _ = env.reset(seed=episode_seed, options=condition)
            else:
                try:
                    obs, _ = reset_v3(env, episode_seed, condition)
                except RuntimeError as err:
                    if not str(err).startswith('No safe V3 waypoint'):
                        raise
                    trials.append({**setup, 'is_success': False, 'termination_reason': 'plan_unreachable',
                                   'return': -24., 'hold_steps': 0})
                    continue
            total = peak_lift = 0.
            contact_loss = False
            bilateral = False
            for _ in range(MAX_STEPS):
                obs, reward, done, timeout, info = env.step(predict(obs))
                total += reward
                peak_lift = max(peak_lift, info['lift_m'])
                grip = info['thumb_contact'] and info['finger_contact']
                if env.count >= 56 and bilateral and not grip:
                    contact_loss = True
                bilateral |= grip
                if done or timeout:
                    break
            trials.append({**setup, **info, 'return': total, 'peak_lift_m': peak_lift,
                           'lost_bilateral_contact_after_lift_phase': contact_loss})
        report[case] = {'successes': sum(t['is_success'] for t in trials), 'trials': count,
                        'mean_reward': float(np.mean([t['return'] for t in trials])),
                        'outcomes': dict(Counter(t['termination_reason'] for t in trials)), 'episodes': trials}
    return report


def counts(report):
    return {case: result['successes'] for case, result in report.items()}


class TrainingCallback(BaseCallback):
    def __init__(self, output, total, started):
        super().__init__()
        self.output, self.total, self.started = output, total, started
        self.env = PipeGraspV4()
        self.best = None
        self.next_save = 4096
        self.next_eval = 8192
        self.history = []

    def _on_step(self):
        if self.num_timesteps >= self.next_save:
            save_model(self.model, self.output/'latest_model.zip')
            write_json(self.output/'progress.json', {'steps': self.num_timesteps, 'target': self.total,
                       'elapsed_seconds': time.monotonic()-self.started})
            self.training_env.env_method('set_difficulty', min(1., self.num_timesteps/(self.total*.55)))
            self.next_save += 4096
        if self.num_timesteps >= self.next_eval:
            self.assess()
            self.next_eval += 8192
        return True

    def assess(self):
        report = evaluate(self.env, lambda obs: self.model.predict(obs, deterministic=True)[0],
                          6, 37000)
        by_case = counts(report)
        score = (sum(by_case.values()), by_case['combined']+by_case['slippery'],
                 sum(case['mean_reward'] for case in report.values()))
        if self.best is None or score > self.best:
            self.best = score
            save_model(self.model, self.output/'best_model.zip')
            write_json(self.output/'best_validation.json', {'steps': self.num_timesteps, 'result': report})
        self.history.append({'steps': self.num_timesteps, 'successes_out_of_6': by_case})
        write_json(self.output/'learning.json', self.history)
        print(f'Validation {self.num_timesteps:,} | success out of 6: {by_case}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=32768)
    parser.add_argument('--envs', type=int, default=4)
    parser.add_argument('--eval-episodes', type=int, default=16)
    args = parser.parse_args()
    if min(args.steps,args.envs,args.eval_episodes) < 1 or not args.checkpoint.is_file():
        parser.error('Use positive counts and an existing V3 checkpoint')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('Choose an empty output folder')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    v3_policy = PPO.load(args.checkpoint, device='cpu')
    vec = make_vec_env(PipeGraspV4, n_envs=args.envs, seed=412,
                       vec_env_cls=SubprocVecEnv if args.envs > 1 else None,
                       vec_env_kwargs={'start_method': 'forkserver'} if args.envs > 1 else None)
    cb = TrainingCallback(args.output, args.steps, started)
    try:
        rollout = min(256, max(2, args.steps//args.envs))
        policy = PPO('MlpPolicy', vec, n_steps=rollout, batch_size=min(256, rollout*args.envs),
                     learning_rate=1e-4, gamma=GAMMA, gae_lambda=.95, ent_coef=.0005,
                     policy_kwargs={'net_arch': [128, 128]}, seed=412, device='cpu', verbose=1)
        policy.policy.load_state_dict(v3_policy.policy.state_dict())
        write_json(args.output/'environment.json', {'version': ENV_VERSION, 'steps': args.steps, 'envs': args.envs,
                   'initialized_from': str(args.checkpoint.resolve()), 'initial_checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   'new_optimizer': True, 'training_seed': 412, 'validation_seed': 37000, 'held_out_seed': 58000})
        cb.init_callback(policy)
        cb.assess()
        try:
            policy.learn(total_timesteps=args.steps, callback=cb)
        except KeyboardInterrupt:
            save_model(policy, args.output/'interrupted_model.zip')
            write_json(args.output/'interrupted.json', {'steps': policy.num_timesteps})
            return
        cb.assess()
        save_model(policy, args.output/'final_model.zip')
        selected = PPO.load(args.output/'best_model.zip', device='cpu')
        old_env = PipeGraspV3()
        try:
            reports = {
                'v3_ppo': evaluate(old_env, lambda obs: v3_policy.predict(obs, deterministic=True)[0],
                                   args.eval_episodes, 58000),
                'v4_reference': evaluate(cb.env, lambda _obs: np.zeros(5), args.eval_episodes, 58000),
                'v4_before_training': evaluate(cb.env, lambda obs: v3_policy.predict(obs, deterministic=True)[0],
                                               args.eval_episodes, 58000),
                'v4_after_training': evaluate(cb.env, lambda obs: selected.predict(obs, deterministic=True)[0],
                                              args.eval_episodes, 58000),
            }
        finally:
            old_env.close()
        write_json(args.output/'evaluation.json', {'environment_version': ENV_VERSION,
                   'steps': policy.num_timesteps, 'episodes_per_case': args.eval_episodes,
                   'held_out_seed': 58000, 'wall_seconds': time.monotonic()-started, 'result': reports})
        for name, report in reports.items():
            print(name, counts(report), flush=True)
    finally:
        vec.close()
        cb.env.close()


if __name__ == '__main__':
    main()
