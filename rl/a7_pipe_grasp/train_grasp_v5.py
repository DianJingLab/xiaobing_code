"""Train a MuJoCo grasp selector and compare against V4 on paired held-out cases."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from grasp_v3 import MAX_STEPS
from grasp_v4 import PipeGraspV4, scenario
from grasp_v5 import GripDecisionEnv, MAX_ATTEMPTS, VERSION
from train_grasp_v3 import save_model, write_json

CASES = ('nominal', 'slippery', 'heavy', 'position', 'combined')
TEST_SEED = 84000
VALID_SEED = 79000
MODES = ('v4_ppo', 'v5_control', 'v5_ppo')


def rollout_v5(env, predict, seed, case):
    params = scenario(seed, case)
    obs, info = env.reset(seed=seed, options=params)
    ret = 0.
    for _ in range(MAX_ATTEMPTS):
        obs, reward, done, truncated, info = env.step(predict(obs))
        ret += reward
        if done or truncated:
            break
    return episode(params, info, ret, seed, case)


def rollout_v4(env, predict, seed, case):
    params = scenario(seed, case)
    obs, info = env.reset(seed=seed, options=params)
    s = env.sim
    ret = height = wrist = fingers = 0.
    for _ in range(MAX_STEPS):
        obs, reward, done, truncated, info = env.step(predict(obs))
        ret += reward
        height = max(height, info['lift_m'])
        wrist = max(wrist, float(np.rad2deg(np.max(np.abs(s.q[s.left_arm[-2:]])))))
        fingers = max(fingers, float(np.rad2deg(np.ptp(s.q[s.left_hand[2:]]))))
        if done or truncated:
            break
    return episode(params, {**info, 'peak_lift_m': height, 'peak_wrist_deg': wrist,
                            'peak_finger_spread_deg': fingers, 'steps': env.count}, ret, seed, case)


def episode(params, info, ret, seed, case):
    return {**info, 'seed': seed, 'case': case, 'return': float(ret),
            'offset_xy_m': params['offset'].tolist(), 'estimate_error_xy_m': params['error'].tolist(),
            'mass_scale': params['mass_scale'], 'friction_scale': params['friction_scale']}


def summarize(rows):
    n = len(rows)
    def mean(key):
        return float(np.mean([r[key] for r in rows]))
    attempts = [a for r in rows for a in r.get('attempts', [])]
    passed = [a for a in attempts if a['probe_passed']]
    return {'successes': sum(r['is_success'] for r in rows), 'trials': n,
            'first_attempt_successes': sum(r['is_success'] and len(r.get('attempts', [None])) == 1 for r in rows),
            'retry_successes': sum(r['is_success'] and len(r.get('attempts', [])) > 1 for r in rows),
            'outcomes': dict(Counter(r['termination_reason'] for r in rows)),
            'mean_steps': mean('steps'), 'mean_peak_wrist_deg': mean('peak_wrist_deg'),
            'max_peak_wrist_deg': max(r['peak_wrist_deg'] for r in rows),
            'mean_peak_finger_spread_deg': mean('peak_finger_spread_deg'),
            'probe_passes': len(passed), 'attempts': len(attempts),
            'unavailable_choices': sum(a['unavailable_choice'] for a in attempts),
            'max_qualified_probe_height_m': max((a['probe_height_m'] for a in passed), default=None)}


def policy_action(policy):
    return lambda obs: policy.predict(obs, deterministic=True)[0]


def init_evaluation(v4_path, v5_path, mode):
    global V4, V5, P4, P5
    torch.set_num_threads(1)
    V4 = PipeGraspV4() if mode == 'paired' else None
    V5 = GripDecisionEnv()
    P4 = policy_action(PPO.load(v4_path, device='cpu')) if V4 is not None else None
    P5 = policy_action(PPO.load(v5_path, device='cpu')) if v5_path else None


def evaluate_one(job):
    case, seed, mode = job
    if mode == 'v4_ppo':
        return rollout_v4(V4, P4, seed, case)
    predict = P5 if mode == 'v5_ppo' else lambda obs: V5.reference_action()
    return rollout_v5(V5, predict, seed, case)


def evaluate_batch(v4_path, v5_path, jobs, workers, kind):
    with ProcessPoolExecutor(workers, mp_context=get_context('fork'), initializer=init_evaluation,
                             initargs=(v4_path, v5_path, kind)) as pool:
        return list(pool.map(evaluate_one, jobs))


class TrainingProgress(BaseCallback):
    def __init__(self, output, budget, interval, workers, started):
        super().__init__()
        self.output, self.budget, self.interval = output, budget, interval
        self.workers, self.started = workers, started
        self.best_score = None
        self.records = []
        self.last = -1

    def _on_step(self):
        if self.num_timesteps % 128 == 0:
            self.progress()
        return True

    def _on_rollout_start(self):
        # SB3 updates weights after rollout end; assess the updated model here.
        if self.num_timesteps and self.num_timesteps % self.interval == 0:
            self.assess()

    def _on_training_end(self):
        if self.last != self.num_timesteps:
            self.assess()

    def progress(self):
        write_json(self.output/'progress.json', {'decisions': self.num_timesteps, 'budget': self.budget,
                   'elapsed_s': monotonic()-self.started, 'validation': self.records})

    def assess(self):
        model = self.output/f'decisions_{self.num_timesteps}.zip'
        save_model(self.model, model)
        jobs = [(case, VALID_SEED+i, 'v5_ppo') for case in CASES for i in range(4)]
        rows = evaluate_batch(None, model, jobs, self.workers, 'validation')
        summary = summarize(rows)
        difficult = sum(r['is_success'] for r in rows if r['case'] in ('slippery','combined'))
        score = (summary['successes'], difficult, summary['first_attempt_successes'], -summary['mean_steps'])
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            save_model(self.model, self.output/'best_model.zip')
        self.last = self.num_timesteps
        record = {'decisions': self.last, 'score': score, **summary}
        self.records.append(record)
        self.progress()
        print('validation:', record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--v4-checkpoint', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=3072)
    parser.add_argument('--envs', type=int, default=8)
    parser.add_argument('--eval-workers', type=int, default=8)
    parser.add_argument('--eval-count', type=int, default=16)
    parser.add_argument('--seed', type=int, default=412)
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.v4_checkpoint.is_file():
        parser.error('V4 checkpoint does not exist')
    torch.set_num_threads(1)
    started = monotonic()
    rollout = 32 * args.envs
    budget = ((args.steps+rollout-1)//rollout)*rollout
    best = args.output/'best_model.zip'
    if not args.evaluate_only:
        write_json(args.output/'config.json', {'version': VERSION, 'seed': args.seed, 'envs': args.envs,
                   'decisions': budget, 'rollout': rollout, 'validation_seed': VALID_SEED,
                   'v4_sha256': sha256(args.v4_checkpoint.read_bytes()).hexdigest()})
        vec = make_vec_env(GripDecisionEnv, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                           vec_env_kwargs={'start_method': 'fork'})
        cb = TrainingProgress(args.output, budget, rollout*2, args.eval_workers, started)
        try:
            PPO('MlpPolicy', vec, n_steps=32, batch_size=min(64,rollout), n_epochs=8,
                learning_rate=4e-4, gamma=.98, gae_lambda=.93, ent_coef=.018, seed=args.seed,
                policy_kwargs={'net_arch': [64, 64]}, device='cpu', verbose=1).learn(budget, callback=cb)
            save_model(cb.model, args.output/'final_model.zip')
        finally:
            vec.close()
    print('Running paired held-out evaluation', flush=True)
    jobs = [(case, TEST_SEED+i, mode) for case in CASES for i in range(args.eval_count) for mode in MODES]
    rows = evaluate_batch(args.v4_checkpoint, best, jobs, args.eval_workers, 'paired')
    summary = {}
    for offset, mode in enumerate(MODES):
        group = rows[offset::len(MODES)]
        summary[mode] = {'overall': summarize(group), 'by_case': {
            case: summarize([r for r in group if r['case']==case]) for case in CASES}, 'episodes': group}
        write_json(args.output/f'{mode}_episodes.json', group)
        print(mode, summary[mode]['overall'], flush=True)
    write_json(args.output/'evaluation.json', {'version':VERSION, 'seed_start':TEST_SEED,
               'trials_per_case':args.eval_count, 'paired':True, 'elapsed_s':monotonic()-started, 'modes':summary})


if __name__ == '__main__':
    main()
