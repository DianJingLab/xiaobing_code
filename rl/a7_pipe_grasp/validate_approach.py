"""Regression tests for the real wrist/table impact and episode reward exploit."""
import json
from pathlib import Path
import time

import numpy as np
from stable_baselines3.common.env_checker import check_env

from grasp_env import A7PipeGrasp, ENV_VERSION

ROOT = Path(__file__).resolve().parent


def run():
    started = time.monotonic()
    env = A7PipeGrasp()
    check_env(env, warn=True)
    rows = []
    for controller in ('zero', 'always_down', 'random', 'descend_close_lift'):
        for seed in range(50000, 50004):
            obs, info = env.reset(seed=seed)
            assert not info['thumb_contact'] and not info['finger_contact']
            rng = np.random.default_rng(seed)
            minimum = info['wrist_clearance_m']
            total = 0.
            for step in range(250):
                action = np.zeros(10)
                if controller == 'always_down':
                    action[2] = -1
                elif controller == 'random':
                    action = rng.uniform(-1., 1., 10)
                elif controller == 'descend_close_lift':
                    if step < 25:
                        action[2] = -1
                    elif step < 65:
                        action[4:] = 1
                    elif step < 95:
                        action[2] = 1
                obs, reward, done, timeout, info = env.step(action)
                total += reward
                minimum = min(minimum, info['wrist_clearance_m'])
                if done or timeout:
                    break
            assert not info['forbidden_contact'], (controller, seed, info)
            assert minimum >= .02, (controller, seed, minimum)
            if controller == 'zero':
                assert total > 0, total
            rows.append({'controller': controller, 'seed': seed, 'steps': step+1,
                         'total_reward': total, 'minimum_wrist_clearance_m': minimum, **info})
        print(controller, 'passed 4 randomized pipe placements', flush=True)
    # Reject non-finite commands and ensure filtering never writes actual qpos.
    env.reset(seed=50000)
    q = env.data.qpos.copy()
    env.approach.action_target(np.ones(10))
    assert np.array_equal(q, env.data.qpos)
    try:
        env.step(np.full(10, np.nan))
    except ValueError:
        pass
    else:
        raise AssertionError('NaN action accepted')
    report = {'passed': True, 'environment_version': ENV_VERSION, 'episodes': len(rows),
              'collision_terminations': sum(row['forbidden_contact'] for row in rows),
              'minimum_wrist_clearance_m': min(row['minimum_wrist_clearance_m'] for row in rows),
              'zero_action_mean_reward': float(np.mean([row['total_reward'] for row in rows if row['controller']=='zero'])),
              'collision_terminal_penalty': -20, 'gym_check_passed': True,
              'state_not_teleported_by_action_filter': True, 'wall_seconds': time.monotonic()-started,
              'scope': 'Adversarial/random simulation regression. Successful grasp learning is evaluated separately.', 'trials': rows}
    target = ROOT/'validation/approach_report.json'
    target.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'trials'}, indent=2))


if __name__ == '__main__':
    run()
