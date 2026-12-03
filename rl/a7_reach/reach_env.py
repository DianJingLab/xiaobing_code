"""Gymnasium task for positioning the O6 palm mounting frame on the left A7 arm."""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np

from position_control import PositionArm


HOME = np.array([-.45, .35, 0., .95, 0., .10, 0.])
GOAL_SPREAD = np.array([.22, .16, .20, .28, .20, .24, .20])
PALM = 'hand_left_lh_hand_base_link'
STEP_SECONDS = .04
MAX_STEPS = 100
TOLERANCE_M = .02
HOLD_STEPS = 13
ACTION_SCALE = .045


class A7Reach(gym.Env):
    def __init__(self, cameras=False):
        self.arm = PositionArm('left', cameras=cameras)
        self.model, self.data = self.arm.model, self.arm.data
        self.palm_id = self.model.body(PALM).id
        self.scratch = mujoco.MjData(self.model)
        self.action_space = gym.spaces.Box(-1., 1., (7,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (34,), dtype=np.float32)
        self.target = np.zeros(3)
        self.goal_q = HOME.copy()
        self.previous_action = np.zeros(7)
        self.count = self.hold = 0
        self.substeps = round(STEP_SECONDS / self.model.opt.timestep)

    @property
    def palm(self):
        return self.data.xpos[self.palm_id].copy()

    def observation(self):
        arm = self.arm
        return np.concatenate((arm.q - HOME, arm.dq * .2, arm.target - HOME,
                               self.palm, (self.target - self.palm) * 10,
                               self.previous_action)).astype(np.float32)

    def sample_pose(self, center, spread, reference=None):
        for _ in range(256):
            q = center + self.np_random.uniform(-1., 1., 7) * spread
            self.scratch.qpos[self.arm.q_indices] = q
            mujoco.mj_forward(self.model, self.scratch)
            palm = self.scratch.xpos[self.palm_id].copy()
            if self.scratch.ncon:
                continue
            if reference is not None and not .035 <= np.linalg.norm(palm - reference) <= .17:
                continue
            return q, palm
        raise RuntimeError('Unable to sample a collision-free A7 pose')

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        q, palm = self.sample_pose(HOME, .045)
        self.goal_q, self.target = self.sample_pose(HOME, GOAL_SPREAD, palm)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm.q_indices] = q
        self.arm.set_target(q)
        self.arm.last_torque[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.previous_action[:] = 0
        self.count = self.hold = 0
        self.distance = float(np.linalg.norm(self.target - self.palm))
        return self.observation(), {'distance_m': self.distance}

    def set_action(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1., 1.)
        lower, upper = self.arm.joint_limits.T
        desired = np.clip(self.arm.target + action * ACTION_SCALE, lower + .05, upper - .05)
        self.arm.set_target(desired)
        return action

    def finish_action(self, action, contact):
        mujoco.mj_kinematics(self.model, self.data)
        distance = float(np.linalg.norm(self.target - self.palm))
        self.count += 1
        self.hold = self.hold + 1 if distance <= TOLERANCE_M and not contact else 0
        success = self.hold >= HOLD_STEPS
        reward = (10. * (self.distance - distance) - 4. * distance
                  - .015 * np.mean(np.square(action - self.previous_action)))
        if distance <= TOLERANCE_M and not contact:
            reward += .2
        if success:
            reward += 3.
        if contact:
            reward -= 5.
        self.previous_action[:] = action
        self.distance = distance
        return (self.observation(), float(reward), success or bool(contact),
                self.count >= MAX_STEPS and not (success or contact),
                {'is_success': success, 'contact': bool(contact), 'distance_m': distance})

    def step(self, action):
        action = self.set_action(action)
        contact = False
        for _ in range(self.substeps):
            self.arm.step()
            if self.data.ncon:
                contact = True
                break
        return self.finish_action(action, contact)
