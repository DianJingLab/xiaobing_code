"""Robust DN110 lift in MuJoCo with contact feedback and a V3-compatible PPO."""
from dataclasses import dataclass

import mujoco
import numpy as np

import grasp_v3 as v3
from grasp_v3 import PipeGraspV3, PIPE_XY, PIPE_Z, MAX_STEPS
from approach_control import ApproachControl, rot_y
from simulation import PipeSimulation

ENV_VERSION = 'dn110-feedback-lift-v4'
@dataclass(frozen=True)
class Profile:
    point: tuple
    lift: tuple
    yaw: float
    pitch: float
    lift_yaw: float
    grip: tuple


# First two profiles were fitted on separate development cases. The V3
# profile gives the planner a different wrist orientation near reach limits.
PROFILES = (
    Profile((.39485552, .29464752, .81588528), (-.00199691, -.01366196, .105),
            .33535535, .60, -.17644106, (.86626493, .58, .51818158, 1.08931344, 1.08931344, 1.08931344)),
    Profile((.41560432, .28833013, .80851883), (.01300343, -.00897440, .105),
            .46089673, .25187066, -.24808488, (1.02398681, .58, .83309817, 1.27294837, 1.27294837, 1.27294837)),
    Profile(tuple(v3.GRASP_POINT), tuple(v3.LIFT_VECTOR), v3.YAW, v3.WRIST_PITCH, v3.LIFT_YAW, tuple(v3.GRIP)),
)


def scenario(seed, case):
    """Paired conditions used for both versions. Offsets describe truth and estimate."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-.012, .012, 2)
    mass = rng.uniform(.85, 1.15)
    mu = rng.uniform(.85, 1.15)
    error = np.zeros(2)
    if case in ('slippery', 'combined'):
        mu = rng.uniform(.32, .65)
    if case in ('heavy', 'combined'):
        mass = rng.uniform(1.4, 1.85)
    if case in ('position', 'combined'):
        pos = rng.uniform(-.04, .04, 2)
        error = rng.uniform(-.014, .014, 2)
    return dict(offset=pos, error=error, mass_scale=mass, friction_scale=mu)


class PipeGraspV4(PipeGraspV3):
    def __init__(self, difficulty=0.):
        super().__init__()
        self.difficulty = difficulty
        self.base_rotation = ApproachControl(self.sim).rotation
        self.hand_geoms = np.array([
            self.model.body(int(b)).name.startswith('hand_left_') for b in self.model.geom_bodyid
        ]) & (self.model.geom_contype > 0)
        self.nominal_hand_mu = self.model.geom_friction[self.hand_geoms, 0].copy()

    def set_difficulty(self, difficulty):
        self.difficulty = float(np.clip(difficulty, 0., 1.))

    def reset(self, *, seed=None, options=None):
        # Avoid the V3 reset, whose one-sided friction and fixed motion are the defects under test.
        from gymnasium import Env
        Env.reset(self, seed=seed)
        if options is None:
            cases = ('nominal', 'slippery', 'heavy', 'position', 'combined')
            hard_probability = .15 + .65*self.difficulty
            case = self.np_random.choice(cases, p=[1-hard_probability, *([hard_probability/4]*4)])
            options = scenario(int(self.np_random.integers(2**32)), case)
        actual = np.array(options['offset'], dtype=float)
        error = np.array(options.get('error', [0., 0.]), dtype=float)
        self.offset = actual+error
        self.mass_scale = float(options['mass_scale'])
        self.friction_scale = float(options['friction_scale'])
        s, m = self.sim, self.model
        m.body_mass[s.pipe_id] = self.nominal_mass*self.mass_scale
        m.body_inertia[s.pipe_id] = self.nominal_inertia*self.mass_scale
        # Both sides of the same contact must change. Scaling only the pipe is
        # masked below the nominal hand coefficient by MuJoCo's pair combination.
        m.geom_friction[self.pipe_geoms, 0] = self.nominal_friction[:, 0]*self.friction_scale
        m.geom_friction[self.hand_geoms, 0] = self.nominal_hand_mu*self.friction_scale
        mujoco.mj_setConst(m, self.data)
        s.reset(pipe_xy=PIPE_XY+actual)
        self.waypoints = None
        for index, profile in enumerate(PROFILES):
            self.profile_index = index
            self.approach.rotation = rot_y(profile.pitch) @ self.base_rotation
            self.grip = np.asarray(profile.grip)
            self.preshape = self.grip * [1., .55, .45, .75, .75, .75]
            self.waypoints = self.plan(self.offset, profile)
            if self.waypoints is not None:
                break
        self.plan_fallback = self.waypoints is None
        if self.plan_fallback:
            # An unreachable estimate is a measured planning failure, not a selectively skipped case.
            self.waypoints = [s.target[s.left_arm].copy()]*5
        s.reset(arm=self.waypoints[0], pipe_xy=PIPE_XY+actual)
        self.count = self.hold = self.max_hold = self.filtered = 0
        self.previous_action[:] = 0
        self.residual[:] = 0
        self.start_z = PIPE_Z
        self.delay = self.qualified = 0
        self.grip_bias = 0.
        self.lift_started = False
        self.max_bilateral_force = self.peak_height = 0.
        self.state = self.measure()
        return self.observation(), self.info()

    def plan(self, offset, profile):
        s = self.sim
        point = np.asarray(profile.point)+np.r_[offset, 0.]
        start, end = point+[0., 0., .065], point+np.asarray(profile.lift)
        waypoints, last = [], None
        for i, position in enumerate((start, (start+point)/2, point, (point+end)/2, end)):
            q, good = self.approach.inverse(position, yaw=profile.yaw + max(0, i-2)*profile.lift_yaw/2,
                                           seed=last, iterations=65)
            target = s.target.copy()
            target[s.left_arm] = q
            target[s.left_hand] = self.preshape if i < 3 else self.grip
            if not good or not self.approach.safe(target):
                return None
            waypoints.append(q)
            last = q
        return waypoints

    def reference(self, tick):
        if self.plan_fallback:
            return self.waypoints[0], np.zeros(6)
        t = tick-self.delay
        if t < 12:
            arm, hand = self.waypoints[0], self.preshape*(t/11.)
        elif t < 40:
            u = (t-12)/14.
            left = min(int(u), 1)
            arm, hand = self.interpolate(left, u-left), self.preshape.copy()
        elif t < 56:
            arm, hand = self.waypoints[2], self.preshape+(self.grip-self.preshape)*((t-40)/15.)
        else:
            u = min(2., (t-56)/15.)
            left = min(int(u), 1)
            arm, hand = self.interpolate(left+2, u-left), self.grip.copy()
        if t >= 43:
            hand += self.grip_bias*np.array([0., .05, .30, 1., 1., 1.])
        ids = self.sim.left_hand
        return arm, np.clip(hand, self.sim.limits[ids, 0], self.sim.limits[ids, 1])

    def interpolate(self, left, fraction):
        u = fraction*fraction*(3.-2.*fraction)
        return (1.-u)*self.waypoints[left]+u*self.waypoints[left+1]

    def command(self, action):
        st = self.state
        t = self.count-self.delay
        weak = min(st.thumb_force, st.finger_force)
        if t >= 43:
            # Maintain low-lag, bounded grip compensation based on both sides of the grasp.
            excess_table_load = st.table_force > 18.
            change = .007*(2.8-weak)
            if excess_table_load:
                change = min(change, 0.)
            self.grip_bias = float(np.clip(self.grip_bias + np.clip(change, -.015, .018), 0., .20))
        self.qualified = self.qualified+1 if weak >= .65 else 0
        if t >= 56 and not self.lift_started:
            if self.qualified >= 3 or self.delay >= 10:
                self.lift_started = True
            else:
                self.delay += 1
        if self.plan_fallback:
            return self.sim.target.copy(), True
        # Preserve the old PPO observation and action spaces so its weights can be continued.
        # Grip compensation is part of the reference; the policy controls the same five residuals.
        return super().command(action)

    def observation(self):
        result = super().observation()
        # The V3 progress feature now tracks the executed motion rather than the wall clock.
        result[44] = (self.count-self.delay)/MAX_STEPS
        return result

    def step(self, action):
        obs, reward, done, timeout, info = super().step(action)
        st = self.state
        self.peak_height = max(self.peak_height, st.height)
        self.max_bilateral_force = max(self.max_bilateral_force, min(st.thumb_force, st.finger_force))
        if self.plan_fallback:
            info.update(is_success=False, termination_reason='plan_unreachable')
            return obs, -24., True, False, info
        if timeout:
            if self.max_bilateral_force < .65:
                info['termination_reason'] = 'no_bilateral_grip'
            elif self.peak_height < .05:
                info['termination_reason'] = 'slip_before_clearance'
            elif not st.grasp:
                info['termination_reason'] = 'slip_after_lift'
            else:
                info['termination_reason'] = 'unstable_hold'
        # V3 already gates lift reward on full, stable clearance. Penalize a loss
        # of bilateral load in the air and reward progress toward the sustained hold.
        lost = self.lift_started and st.height > .012 and not st.grasp
        reward += .12*float(st.valid_lift) - .18*float(lost)
        info.update(grip_feedback_rad=self.grip_bias, lift_wait_steps=self.delay,
                    peak_bilateral_force_n=self.max_bilateral_force, approach_profile=self.profile_index)
        return obs, reward, done, timeout, info
