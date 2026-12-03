"""Regression for V2 reward exploit and verification of contact-only V3 grasps."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from stable_baselines3.common.env_checker import check_env

from grasp_v3 import GraspState, PipeGraspV3, lift_potential, step_reward
from train_grasp_v3 import evaluate, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'validation/grasp_v3.json')
    args = parser.parse_args()
    delta = np.zeros(5)
    pressed = GraspState(.026, -.001, 56., 0., 12., 12., 53., True, False)
    upright_on_table = replace(pressed, height=.06, tilt_deg=3.)
    airborne = replace(pressed, height=.060, gap=.035, tilt_deg=12., table_force=0., table_contact=False)
    slipped = replace(airborne, finger_force=0.)
    assert lift_potential(pressed) == 0 and not pressed.valid_lift
    assert not upright_on_table.valid_lift and lift_potential(upright_on_table) < .24
    assert airborne.valid_lift and not slipped.valid_lift
    assert step_reward(pressed, airborne, delta, False) > 0
    assert step_reward(pressed, pressed, delta, False) < 0
    assert step_reward(airborne, airborne, delta, False) < 0
    assert step_reward(airborne, slipped, delta, False) < 0
    env = PipeGraspV3()
    check_env(env, warn=True)
    assert not any(env.model.eq_obj1id[i] == env.model.joint('dn110_free_joint').id or
                   env.model.eq_obj2id[i] == env.model.joint('dn110_free_joint').id for i in range(env.model.neq))
    baseline = evaluate(env, lambda _obs: delta, 24, 52000)
    assert baseline['successes'] >= 20, baseline['successes']
    assert all(t['bottom_clearance_m'] >= .008 and not t['table_contact'] and t['hold_steps'] >= 10
               for t in baseline['trials'] if t['is_success'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {'reward_regression_passed': True, 'gym_check_passed': True,
               'reward_stationary_pressed': step_reward(pressed, pressed, delta, False),
               'reward_transition_to_airborne': step_reward(pressed, airborne, delta, False),
               'reference_only': baseline})
    print({k: v for k, v in baseline.items() if k != 'trials'})


if __name__ == '__main__':
    main()
