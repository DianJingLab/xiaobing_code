"""Hybrid greeting: scripted arm lift/lower, PPO-controlled wrist waving."""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np

from position_control import PositionArm

STEP_SECONDS = .04
LIFT_SECONDS = 2.
WAVE_START = 2.4
WAVE_SECONDS = 6.
WAVE_END = WAVE_START + WAVE_SECONDS
LOWER_SECONDS = 2.
SETTLE_SECONDS = .6
MAX_STEPS = round((WAVE_END + LOWER_SECONDS + SETTLE_SECONDS) / STEP_SECONDS)
HOLD_STEPS = round(SETTLE_SECONDS / STEP_SECONDS)
WRIST = 5  # L6 is the palm-normal axis at the raised pose.
POSE_DEG = np.array([-51.55, .42, -79.38, 97.92, 52.25, 76.52, 0.])
AMPLITUDE_DEG = 10.
PERIOD_SECONDS = 2.
ACTION_STEP_DEG = 2.
OFFSET_LIMIT_DEG = 12.
RMSE_LIMIT_DEG = 2.


def smooth(x):
    x = float(np.clip(x, 0., 1.))
    return x ** 3 * (10. - 15. * x + 6. * x ** 2), 30. * x ** 2 * (1. - x) ** 2


def reference(t):
    """Return base joint pose/velocity and desired wave offset/velocity, in degrees."""
    if t < LIFT_SECONDS:
        factor, speed = smooth(t / LIFT_SECONDS)
        speed /= LIFT_SECONDS
        phase = 'raise'
    elif t < WAVE_END:
        factor, speed = 1., 0.
        phase = 'ready' if t < WAVE_START else 'wave'
    elif t < WAVE_END + LOWER_SECONDS:
        factor, speed = smooth((t - WAVE_END) / LOWER_SECONDS)
        factor, speed = 1. - factor, -speed / LOWER_SECONDS
        phase = 'lower'
    else:
        factor = speed = 0.
        phase = 'settle'
    offset = velocity = 0.
    if WAVE_START < t < WAVE_END:
        elapsed = t - WAVE_START
        a, da = smooth(elapsed / .4)
        b, db = smooth((WAVE_SECONDS - elapsed) / .4)
        envelope, envelope_speed = a * b, (da * b - a * db) / .4
        omega = 2. * np.pi / PERIOD_SECONDS
        offset = AMPLITUDE_DEG * envelope * np.sin(omega * elapsed)
        velocity = AMPLITUDE_DEG * (envelope_speed * np.sin(omega * elapsed)
                                    + envelope * omega * np.cos(omega * elapsed))
    return POSE_DEG * factor, POSE_DEG * speed, offset, velocity, phase


class A7Wave(gym.Env):
    def __init__(self, cameras=False):
        super().__init__()
        self.arm = PositionArm('left', cameras=cameras)
        self.model, self.data = self.arm.model, self.arm.data
        self.action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (8,), dtype=np.float32)
        self.substeps = round(STEP_SECONDS / self.model.opt.timestep)
        scratch = mujoco.MjData(self.model)
        scratch.qpos[self.arm.q_indices] = np.deg2rad(POSE_DEG)
        mujoco.mj_forward(self.model, scratch)
        self.target = scratch.xpos[self.model.body('hand_left_lh_hand_base_link').id].copy()
        self.count = self.hold = 0
        self.offset_command = self.previous_action = 0.

    @property
    def phase(self):
        return reference(self.count * STEP_SECONDS)[4]

    def observation(self):
        base, speed, wave, wave_speed, phase = reference(self.count * STEP_SECONDS)
        angle = np.rad2deg(self.arm.q[WRIST])
        velocity = np.rad2deg(self.arm.dq[WRIST])
        return np.array([(base[WRIST] + wave - angle) / 20.,
                         (velocity - speed[WRIST]) / 60., self.offset_command / OFFSET_LIMIT_DEG,
                         wave / AMPLITUDE_DEG, wave_speed / 40.,
                         float(phase == 'wave'), self.previous_action,
                         (np.rad2deg(self.arm.target[WRIST]) - angle) / 10.], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        q = np.zeros(7)
        self.offset_command = self.np_random.uniform(-.5, .5)
        q[WRIST] = np.deg2rad(self.offset_command)
        self.data.qpos[self.arm.q_indices] = q
        self.data.qvel[self.arm.v_indices[WRIST]] = np.deg2rad(self.np_random.uniform(-2., 2.))
        self.arm.set_target(q)
        self.arm.last_torque[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.count = self.hold = 0
        self.previous_action = self.square_error = self.other_peak_error = 0.
        self.wave_samples = 0
        self.minima, self.maxima = np.full(3, np.inf), np.full(3, -np.inf)
        return self.observation(), self.info(False, False)

    def set_action(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (1,) or not np.isfinite(action).all():
            raise ValueError('Expected one finite wrist action')
        action = np.clip(action, -1., 1.)
        self.offset_command = float(np.clip(self.offset_command + action[0] * ACTION_STEP_DEG,
                                            -OFFSET_LIMIT_DEG, OFFSET_LIMIT_DEG))
        # Wave reference is deliberately absent from motor commands. PPO must
        # produce the alternating offset; the other joints only lift/lower.
        command, velocity, _, _, _ = reference((self.count + 1) * STEP_SECONDS)
        command[WRIST] += self.offset_command
        self.arm.set_target(np.deg2rad(command), np.deg2rad(velocity))
        return action

    def info(self, success, contact):
        base, _, wave, _, phase = reference(self.count * STEP_SECONDS)
        return {'is_success': bool(success), 'contact': bool(contact), 'phase': phase,
                'angle_deg': float(np.rad2deg(self.arm.q[WRIST])),
                'target_angle_deg': float(base[WRIST] + wave),
                'error_deg': float(abs(np.rad2deg(self.arm.q[WRIST]) - base[WRIST] - wave)),
                'wave_rmse_deg': float(np.sqrt(self.square_error / max(1, self.wave_samples))),
                'cycles_completed': int(np.sum((self.minima <= -8.) & (self.maxima >= 8.))),
                'other_peak_error_deg': float(self.other_peak_error),
                'hold_seconds': self.hold * STEP_SECONDS}

    def finish_action(self, action, contact):
        self.count += 1
        t = self.count * STEP_SECONDS
        base, _, wave, _, _ = reference(t)
        angles = np.rad2deg(self.arm.q)
        error = angles[WRIST] - base[WRIST] - wave
        other = np.max(np.abs(np.delete(angles - base, WRIST)))
        self.other_peak_error = max(self.other_peak_error, float(other))
        if WAVE_START < t <= WAVE_END:
            self.square_error += error ** 2
            self.wave_samples += 1
            cycle = min(2, int((t - WAVE_START - 1e-8) / PERIOD_SECONDS))
            offset = angles[WRIST] - POSE_DEG[WRIST]
            self.minima[cycle] = min(self.minima[cycle], offset)
            self.maxima[cycle] = max(self.maxima[cycle], offset)
        info = self.info(False, contact)
        trajectory_ok = (info['cycles_completed'] == 3 and info['wave_rmse_deg'] <= RMSE_LIMIT_DEG
                         and self.other_peak_error <= 5.)
        settled = (t >= WAVE_END + LOWER_SECONDS and np.max(np.abs(angles)) <= 2.
                   and np.max(np.abs(np.rad2deg(self.arm.dq))) <= 5.)
        self.hold = self.hold + 1 if settled and trajectory_ok and not contact else 0
        success = self.count >= MAX_STEPS and self.hold >= HOLD_STEPS
        value = float(action[0])
        reward = (-min((error / 3.) ** 2, 100.) - .002 * value ** 2
                  - .005 * (value - self.previous_action) ** 2
                  + .1 * (abs(error) <= 2.) + 10. * success - 20. * bool(contact))
        self.previous_action = value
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
