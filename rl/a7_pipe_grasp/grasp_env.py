"""Above-rim grasp curriculum; commands pass through IK and table checks."""
import gymnasium as gym
import numpy as np
from approach_control import ApproachControl
from simulation import PipeSimulation

STEP_SECONDS = .04
MAX_STEPS = 250
LIFT_M = .05
HOLD_STEPS = 10
ENV_VERSION = 'dn110-above-rim-v2'


class A7PipeGrasp(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self):
        self.sim = PipeSimulation()
        self.model, self.data = self.sim.model, self.sim.data
        self.approach = ApproachControl(self.sim)
        self.action_space = gym.spaces.Box(-1., 1., (10,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (76,), dtype=np.float32)
        self.previous_action = np.zeros(10)
        self.count = self.hold = self.blocked_steps = 0
        self.start_z = self.sim.pipe_position[2]
        self.previous_distance = 0.
        self.approach.origin = self.data.site_xpos[self.sim.rim_site].copy()
        self.approach.command = self.approach.origin+[0, 0, .10]
        self.approach.yaw = 0.

    def distance(self):
        return float(np.linalg.norm(self.sim.grasp_position-self.data.site_xpos[self.sim.rim_site]))

    def observation(self):
        s = self.sim
        t = s.contacts()
        return np.concatenate((s.q[s.left_arm], s.dq[s.left_arm]*.2, s.target[s.left_arm],
                               s.q[s.left_hand], s.dq[s.left_hand]*.2, s.target[s.left_hand],
                               s.pipe_position, self.data.qpos[s.pipe_q+3:s.pipe_q+7],
                               self.data.qvel[s.pipe_v:s.pipe_v+6]*.2, s.grasp_position,
                               (self.data.site_xpos[s.rim_site]-s.grasp_position)*5,
                               [s.pipe_position[2]-self.start_z, float(t['thumb_contact']), float(t['finger_contact'])],
                               self.previous_action, self.approach.command,
                               [self.approach.yaw, self.approach.wrist_clearance()])).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        xy = np.array([.49, .24])+self.np_random.uniform(-.012, .012, 2)
        self.sim.reset(pipe_xy=xy)
        # Initialize above the rim; subsequent motion is entirely dynamic.
        rim = self.data.site_xpos[self.sim.rim_site].copy()
        rim[2] -= .001
        q = self.approach.reset(rim)
        self.sim.reset(arm=q, pipe_xy=xy)
        for _ in range(150):
            self.sim.step()
        if self.sim.contacts()['forbidden_contact']:
            raise RuntimeError('Reset pose has a physical robot collision')
        self.start_z = float(self.sim.pipe_position[2])
        self.previous_action[:] = 0
        self.count = self.hold = self.blocked_steps = 0
        self.previous_distance = self.distance()
        return self.observation(), self.info()

    def info(self):
        s = self.sim
        tilt = float(np.arccos(np.clip(self.data.xmat[s.pipe_id].reshape(3, 3)[2, 2], -1., 1.)))
        return {'is_success': self.hold >= HOLD_STEPS, 'distance_m': self.distance(),
                'lift_m': float(s.pipe_position[2]-self.start_z), 'tilt_deg': float(np.rad2deg(tilt)),
                'hold_steps': self.hold, 'wrist_clearance_m': self.approach.wrist_clearance(),
                'blocked_steps': self.blocked_steps, 'termination_reason': '', **s.contacts()}

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (10,) or not np.isfinite(action).all():
            raise ValueError('Expected ten finite Cartesian/hand actions')
        action = np.clip(action, -1., 1.)
        s = self.sim
        target, blocked = self.approach.action_target(action)
        self.blocked_steps += int(blocked)
        s.set_target(target)
        forbidden = False
        for _ in range(round(STEP_SECONDS/self.model.opt.timestep)):
            s.step()
            forbidden |= s.contacts()['forbidden_contact']
            if forbidden:
                break
        self.count += 1
        info = self.info()
        info['forbidden_contact'] |= forbidden
        speed = float(np.linalg.norm(self.data.qvel[s.pipe_v:s.pipe_v+3]))
        grasp = info['thumb_contact'] and info['finger_contact']
        valid_lift = (info['lift_m'] >= LIFT_M and grasp and not info['table_contact']
                      and not forbidden and info['tilt_deg'] < 30 and speed < .2)
        self.hold = self.hold+1 if valid_lift else 0
        info.update(hold_steps=self.hold, is_success=self.hold >= HOLD_STEPS, action_filtered=bool(blocked))
        distance = info['distance_m']
        # Surviving at a distance no longer accrues a cost that can be evaded by
        # ending early. Shaping rewards approach, contact and supported lifting.
        reward = (10*(self.previous_distance-distance)+.05+.20*np.exp(-distance/.04)
                  +.04*float(info['thumb_contact'])+.04*float(info['finger_contact'])
                  +.50*float(grasp)+20*np.clip(info['lift_m'], 0., .10)*float(grasp)
                  -.002*np.mean(action**2)-.003*np.mean((action-self.previous_action)**2)-.03*float(blocked))
        dropped = s.pipe_position[2] < .70
        escaped = not (.17 < s.pipe_position[0] < .83 and abs(s.pipe_position[1]) < .49)
        if forbidden or dropped or escaped:
            reward -= 20
            info['termination_reason'] = 'collision' if forbidden else ('dropped' if dropped else 'escaped')
        if info['is_success']:
            reward += 25
            info['termination_reason'] = 'success'
        terminated = bool(info['is_success'] or forbidden or dropped or escaped)
        truncated = self.count >= MAX_STEPS and not terminated
        if truncated:
            info['termination_reason'] = 'time_limit'
        self.previous_action[:] = action
        self.previous_distance = distance
        return self.observation(), float(reward), terminated, truncated, info
