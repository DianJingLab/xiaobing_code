"""Simulation-only beginner task: bend the left elbow to 5 degrees and hold."""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np

from position_control import PositionArm


JOINT = 3  # arm_left_L4_Joint, zero-based
GOAL_DEG = 5.
TOLERANCE_DEG = .5
SPEED_TOLERANCE_DEG_S = 1.
STEP_SECONDS = .04
HOLD_STEPS = 25
MAX_STEPS = 75
ACTION_STEP_DEG = .5
COMMAND_RANGE_DEG = (-5., 10.)


class A7SimpleJoint(gym.Env):
    def __init__(self, cameras=False):
        super().__init__()
        self.arm = PositionArm('left', cameras=cameras)
        self.model, self.data = self.arm.model, self.arm.data
        self.action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (4,), dtype=np.float32)
        self.substeps = round(STEP_SECONDS / self.model.opt.timestep)
        self.previous_action = 0.
        self.count = self.hold = 0
        # The RViz sphere shows the palm position of the fixed goal pose.
        scratch = mujoco.MjData(self.model)
        scratch.qpos[self.arm.q_indices[JOINT]] = np.deg2rad(GOAL_DEG)
        mujoco.mj_forward(self.model, scratch)
        self.target = scratch.xpos[self.model.body('hand_left_lh_hand_base_link').id].copy()

    def observation(self):
        return np.array([(np.rad2deg(self.arm.q[JOINT]) - GOAL_DEG) / 10.,
                         np.rad2deg(self.arm.dq[JOINT]) / 30.,
                         (np.rad2deg(self.arm.target[JOINT]) - GOAL_DEG) / 10.,
                         self.previous_action], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        # Only reset assigns state. During an episode all motion uses motors.
        q = np.zeros(7)
        q[JOINT] = np.deg2rad(self.np_random.uniform(-3., 1.))
        self.data.qpos[self.arm.q_indices] = q
        self.data.qvel[self.arm.v_indices[JOINT]] = np.deg2rad(self.np_random.uniform(-2., 2.))
        self.arm.set_target(q)
        self.arm.last_torque[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.previous_action = 0.
        self.count = self.hold = 0
        self.error = abs(np.rad2deg(q[JOINT]) - GOAL_DEG)
        return self.observation(), self.info(False, False)

    def set_action(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (1,) or not np.isfinite(action).all():
            raise ValueError('Expected one finite elbow action')
        action = np.clip(action, -1., 1.)
        command = np.zeros(7)
        command[JOINT] = np.deg2rad(np.clip(np.rad2deg(self.arm.target[JOINT])
                                          + action[0] * ACTION_STEP_DEG, *COMMAND_RANGE_DEG))
        self.arm.set_target(command)
        return action

    def info(self, success, contact):
        return {'is_success': bool(success), 'contact': bool(contact),
                'error_deg': float(abs(np.rad2deg(self.arm.q[JOINT]) - GOAL_DEG)),
                'angle_deg': float(np.rad2deg(self.arm.q[JOINT])),
                'speed_deg_s': float(np.rad2deg(self.arm.dq[JOINT])),
                'other_error_deg': float(np.max(np.abs(np.rad2deg(np.delete(self.arm.q, JOINT))))),
                'hold_seconds': self.hold * STEP_SECONDS}

    def finish_action(self, action, contact):
        info = self.info(False, contact)
        stable = (info['error_deg'] <= TOLERANCE_DEG
                  and abs(info['speed_deg_s']) <= SPEED_TOLERANCE_DEG_S
                  and info['other_error_deg'] <= TOLERANCE_DEG and not contact)
        self.count += 1
        self.hold = self.hold + 1 if stable else 0
        success = self.hold >= HOLD_STEPS
        value = float(action[0])
        error = info['error_deg']
        reward = (2. * (self.error - error) / GOAL_DEG - .4 * (error / GOAL_DEG) ** 2
                  - .002 * value ** 2 - .01 * (value - self.previous_action) ** 2
                  + .2 * stable + 5. * success - 10. * bool(contact))
        self.previous_action, self.error = value, error
        info.update(is_success=bool(success), hold_seconds=self.hold * STEP_SECONDS)
        terminated = success or bool(contact)
        return (self.observation(), float(reward), terminated,
                self.count >= MAX_STEPS and not terminated, info)

    def step(self, action):
        action = self.set_action(action)
        contact = False
        for _ in range(self.substeps):
            self.arm.step()
            if self.data.ncon:
                contact = True
                break
        return self.finish_action(action, contact)
