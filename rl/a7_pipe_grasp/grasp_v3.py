"""DN110 grasp with a verified reference trajectory and learned residuals.

The reference controller reacts to measured initial pipe position. PPO adjusts
Cartesian position and finger closure within small bounds. The pipe is free in
MuJoCo throughout; reset does not pre-grasp, weld, or reposition it after motion.
"""
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

from approach_control import ApproachControl, rot_y
from simulation import PipeSimulation

ENV_VERSION = 'dn110-residual-lift-v3'
STEP_SECONDS = .04
MAX_STEPS = 110
LIFT_M = .05
HOLD_STEPS = 10
MIN_GAP_M = .008
TILT_LIMIT_DEG = 30.
GAMMA = .99
PIPE_XY = np.array([.49, .24])
PIPE_Z = .8005
TABLE_Z = .75
# Contact-only trajectory search; verified over the nominal tabletop position box.
GRASP_POINT = np.array([.41809056494, .305, .80758361699])
LIFT_VECTOR = np.array([.02460742459, .01831826008, .105])
YAW = .54183725634
LIFT_YAW = -.00773681429
WRIST_PITCH = .11350047484
GRIP = np.array([.92613996194, .50327485109, .14344649133, .97164065442, .97164065442, .97164065442])
PRESHAPE = GRIP * np.array([1., .55, .45, .75, .75, .75])


@dataclass(frozen=True)
class GraspState:
    height: float
    gap: float
    tilt_deg: float
    speed: float
    thumb_force: float
    finger_force: float
    table_force: float
    table_contact: bool
    forbidden: bool

    @property
    def grasp(self):
        return self.thumb_force > .03 and self.finger_force > .03

    @property
    def clear(self):
        return self.grasp and not self.forbidden and not self.table_contact and self.gap >= MIN_GAP_M and self.tilt_deg < TILT_LIMIT_DEG

    @property
    def valid_lift(self):
        return self.clear and self.height >= LIFT_M and self.speed < .2


def lift_potential(state):
    # At most 0.24 points for initial contact progress even at zero height.
    # A stationary tipped pipe, or a pipe still on the table, has no lift value.
    contact = (.12 * float(state.thumb_force > .03) + .12 * float(state.finger_force > .03))
    contact *= max(0., 1. - state.tilt_deg/TILT_LIMIT_DEG)
    lift = 10. * np.clip(state.height / LIFT_M, 0., 1.4) if state.clear else 0.
    stability = 1.5 * (1. - state.tilt_deg/TILT_LIMIT_DEG) if state.valid_lift else 0.
    return float(contact + lift + stability)


def step_reward(previous, state, delta, filtered, *, success=False, failure=False, timeout=False):
    # Discount-consistent progress; holding the same pose earns no recurring bonus.
    potential = 0. if (success or failure or timeout) else lift_potential(state)
    reward = GAMMA*potential - lift_potential(previous) - .015 - .003*float(np.mean(delta**2))
    reward -= .02 * bool(filtered)
    reward -= .10 * np.clip((state.table_force-4.)/12., 0., 4.)
    reward -= .07 * np.clip((state.tilt_deg-18.)/32., 0., 2.)
    if success:
        reward += 36. + 2.*(1.-state.tilt_deg/TILT_LIMIT_DEG)
    if failure:
        reward -= 24.
    if timeout:
        reward -= 8.
    return float(reward)


class PipeGraspV3(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self):
        self.sim = PipeSimulation()
        self.model, self.data = self.sim.model, self.sim.data
        self.approach = ApproachControl(self.sim)
        self.approach.rotation = rot_y(WRIST_PITCH) @ self.approach.rotation
        self.action_space = gym.spaces.Box(-1., 1., (5,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (57,), dtype=np.float32)
        s = self.sim
        self.pipe_geoms = self.model.geom_bodyid == s.pipe_id
        self.nominal_mass = float(self.model.body_mass[s.pipe_id])
        self.nominal_inertia = self.model.body_inertia[s.pipe_id].copy()
        self.nominal_friction = self.model.geom_friction[self.pipe_geoms].copy()
        names = [self.model.body(int(index)).name for index in self.model.geom_bodyid]
        self.contact_class = np.array([1 if name == 'table' else
            2 if name.startswith('hand_left_lh_thumb_') else
            3 if name.startswith('hand_left_lh_') and any(tag in name for tag in ('index', 'middle', 'ring', 'pinky')) else
            4 if name.startswith(('arm_', 'base_', 'hand_right')) else 0 for name in names])
        self.robot_geoms = np.array([name.startswith(('arm_', 'hand_')) for name in names])
        self.count = self.hold = self.max_hold = self.filtered = 0
        self.previous_action = np.zeros(5)
        self.residual = np.zeros(5)
        self.start_z = PIPE_Z
        self.offset = np.zeros(2)
        self.mass_scale = self.friction_scale = 1.
        self._force = np.zeros(6)

    def measure(self):
        s = self.sim
        thumb = fingers = table = 0.
        table_contact = forbidden = False
        for index, contact in enumerate(self.data.contact):
            g1, g2 = contact.geom1, contact.geom2
            if self.pipe_geoms[g1] or self.pipe_geoms[g2]:
                other = g2 if self.pipe_geoms[g1] else g1
                kind = self.contact_class[other]
                if not kind:
                    continue
                mujoco.mj_contactForce(self.model, self.data, index, self._force)
                force = max(0., float(self._force[0]))
                if kind == 1:
                    table += force
                    table_contact |= contact.dist <= 0 or force > .01
                elif kind == 2:
                    thumb += force
                elif kind == 3:
                    fingers += force
                elif kind == 4:
                    forbidden |= force > .01
            elif self.robot_geoms[g1] or self.robot_geoms[g2]:
                mujoco.mj_contactForce(self.model, self.data, index, self._force)
                forbidden |= self._force[0] > .01
        axis_z = np.clip(self.data.xmat[s.pipe_id, 8], -1., 1.)
        z = self.data.xpos[s.pipe_id, 2]
        # Lower bound on the clearance of the entire pipe, including the rim.
        bottom = z - .0505*abs(axis_z) - .060*np.sqrt(max(0., 1.-axis_z**2))
        speed = np.linalg.norm(self.data.qvel[s.pipe_v:s.pipe_v+3])
        return GraspState(float(z-self.start_z), float(bottom-TABLE_Z), float(np.degrees(np.arccos(axis_z))),
                          float(speed), thumb, fingers, table, bool(table_contact), bool(forbidden))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.offset = np.asarray(options.get('offset', self.np_random.uniform(-.012, .012, 2)), dtype=float)
        self.mass_scale = float(options.get('mass_scale', self.np_random.uniform(.85, 1.15)))
        self.friction_scale = float(options.get('friction_scale', self.np_random.uniform(.85, 1.15)))
        s = self.sim
        self.model.body_mass[s.pipe_id] = self.nominal_mass*self.mass_scale
        self.model.body_inertia[s.pipe_id] = self.nominal_inertia*self.mass_scale
        self.model.geom_friction[self.pipe_geoms, 0] = self.nominal_friction[:, 0]*self.friction_scale
        mujoco.mj_setConst(self.model, self.data)
        s.reset(pipe_xy=PIPE_XY+self.offset)
        point = GRASP_POINT+np.r_[self.offset, 0.]
        start = point+[0., 0., .065]
        end = point+LIFT_VECTOR
        self.waypoints = []
        last = None
        for index, pos in enumerate([start, (start+point)/2, point, (point+end)/2, end]):
            yaw = YAW + (0. if index < 3 else LIFT_YAW*(index-2)/2)
            arm, good = self.approach.inverse(pos, yaw=yaw, seed=last, iterations=60)
            target = s.target.copy()
            target[s.left_arm] = arm
            target[s.left_hand] = PRESHAPE if index < 3 else GRIP
            if not good or not self.approach.safe(target):
                raise RuntimeError(f'No safe V3 waypoint {index} for offset {self.offset}')
            self.waypoints.append(arm)
            last = arm
        s.reset(arm=self.waypoints[0], pipe_xy=PIPE_XY+self.offset)
        self.count = self.hold = self.max_hold = self.filtered = 0
        self.previous_action[:] = 0
        self.residual[:] = 0
        self.start_z = PIPE_Z
        self.state = self.measure()
        return self.observation(), self.info()

    @staticmethod
    def phase(tick):
        return 0 if tick < 12 else 1 if tick < 40 else 2 if tick < 56 else 3 if tick < 86 else 4

    def reference(self, t):
        if t < 12:
            l = r = 0
            u = 0.
            hand = PRESHAPE*(t/11.)
        elif t < 40:
            u = (t-12)/14.
            l = min(int(u), 1)
            r = l+1
            u -= l
            hand = PRESHAPE
        elif t < 56:
            l = r = 2
            u = 0.
            hand = PRESHAPE+(GRIP-PRESHAPE)*((t-40)/15.)
        elif t < 86:
            u = (t-56)/15.
            l = 2 + min(int(u), 1)
            r = l+1
            u -= l-2
            hand = GRIP
        else:
            l = r = 4
            u = 0.
            hand = GRIP
        u = u*u*(3.-2.*u)
        q = self.waypoints[l]+(self.waypoints[r]-self.waypoints[l])*u
        return q, hand.copy()

    def command(self, action):
        s, a = self.sim, self.approach
        self.residual = .75*self.residual + .25*action
        arm, hand = self.reference(self.count)
        reference = s.target.copy()
        reference[s.left_arm], reference[s.left_hand] = arm, hand
        if not np.any(self.residual) or self.count < 12:
            return reference, False
        d = a.scratch
        d.qpos[:] = self.data.qpos
        d.qpos[a.qidx] = arm
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        mujoco.mj_jacSite(self.model, d, a.jp, a.jr, s.grasp_site)
        jac = np.r_[a.jp[:, a.vidx], .25*a.jr[:, a.vidx]]
        displacement = np.r_[self.residual[:3]*[.003, .003, .003], 0., 0., 0.]
        angles = np.clip(jac.T @ np.linalg.solve(jac@jac.T + .0001*np.eye(6), displacement), -.025, .025)
        for scale in (1., .5):
            target = reference.copy()
            target[s.left_arm] += angles*scale
            if self.count >= 40:
                target[s.left_hand] += scale*np.r_[0., .018*self.residual[3], np.repeat(.045*self.residual[4], 4)]
            target = np.clip(target, s.limits[:, 0], s.limits[:, 1])
            if a.safe(target):
                return target, scale < 1.
        return reference, True

    def observation(self):
        s, st = self.sim, self.state
        return np.concatenate((s.q[s.controlled], .15*s.dq[s.controlled],
            (s.pipe_position-np.r_[PIPE_XY+self.offset, PIPE_Z])*10,
            self.data.xmat[s.pipe_id].reshape(3, 3)[:, 2], .4*self.data.qvel[s.pipe_v:s.pipe_v+6],
            [st.height*10, st.gap*10, min(st.thumb_force, 50.)/20., min(st.finger_force, 50.)/20., min(st.table_force, 50.)/20., self.count/MAX_STEPS, self.hold/HOLD_STEPS, float(st.table_contact), float(st.clear)],
            self.residual, self.previous_action)).astype(np.float32)

    def info(self):
        st = self.state
        return {'is_success': self.hold >= HOLD_STEPS, 'distance_m': float(np.linalg.norm(self.sim.grasp_position-self.data.site_xpos[self.sim.rim_site])),
                'lift_m': st.height, 'bottom_clearance_m': st.gap, 'tilt_deg': st.tilt_deg,
                'thumb_contact': st.thumb_force > .03, 'finger_contact': st.finger_force > .03,
                'table_contact': st.table_contact, 'table_force_n': st.table_force,
                'forbidden_contact': st.forbidden, 'valid_lift': st.valid_lift,
                'hold_steps': self.hold, 'max_hold_steps': self.max_hold, 'blocked_steps': self.filtered,
                'wrist_clearance_m': self.approach.wrist_clearance(), 'phase': self.phase(self.count),
                'mass_scale': self.mass_scale, 'friction_scale': self.friction_scale}

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (5,) or not np.isfinite(action).all():
            raise ValueError('Expected 5 finite residual actions')
        action = np.clip(action, -1., 1.)
        target, filtered = self.command(action)
        self.filtered += int(filtered)
        self.sim.set_target(target)
        valid_during_interval = True
        peak_force = 0.
        for _ in range(round(STEP_SECONDS/self.model.opt.timestep)):
            self.sim.step()
            state = self.measure()
            valid_during_interval &= state.valid_lift
            peak_force = max(peak_force, state.table_force)
            if state.forbidden:
                break
        self.count += 1
        self.hold = self.hold+1 if valid_during_interval else 0
        self.max_hold = max(self.hold, self.max_hold)
        success = self.hold >= HOLD_STEPS
        pipe = self.sim.pipe_position
        failure = state.forbidden or pipe[2] < .70 or not (.17 < pipe[0] < .83 and abs(pipe[1]) < .49)
        timeout = self.count >= MAX_STEPS and not (success or failure)
        force_cost = max(0., peak_force-state.table_force-4.)
        reward = step_reward(self.state, state, action-self.previous_action, filtered,
                             success=success, failure=failure, timeout=timeout)-.015*min(force_cost, 30.)
        self.state, self.previous_action = state, action
        info = self.info()
        info['termination_reason'] = ('success' if success else 'collision' if state.forbidden else
                                      'dropped_or_escaped' if failure else 'time_limit' if timeout else '')
        return self.observation(), reward, bool(success or failure), bool(timeout), info
