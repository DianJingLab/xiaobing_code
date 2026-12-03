"""MuJoCo-only grip selection, guarded 18 mm test lift, and regrasp."""
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

from approach_control import RIM_SEED, rot_y
from grasp_v3 import HOLD_STEPS, PIPE_XY, PIPE_Z, STEP_SECONDS
from grasp_v4 import PipeGraspV4, Profile, PROFILES, scenario

VERSION = 'dn110-guarded-regrasp-v5'
TEST_RISE = .018
WRIST_MAX_DEG = 87.
MAX_ATTEMPTS = 3
SPEEDS_MPS = (.018, .028, .040)
# These candidates were fit with physical contact and scored for wrist and finger posture.
CANDIDATES = (
    Profile((.41118129,.28806297,.80464519),(.00744915,-.01106918,.105), .33766236,.31778945,-.25157836,
            (.92853771,.57647983,.88163928,1.11017586,1.11017586,1.11017586)),
    Profile((.41784805,.27378748,.80740442),(.02442061,-.00290715,.105), .42074154,.32920823,-.28,
            (1.03000021,.56429152,.80941407,1.17679401,1.17679401,1.17679401)),
    Profile((.40825151,.28708692,.80595667),(.01452347,-.00939161,.105), .36945332,.28949818,-.28,
            (.96726569,.57954169,.86228506,1.11304012,1.11304012,1.11304012)),
    PROFILES[1], PROFILES[2],
)


@dataclass
class Plan:
    index: int
    points: np.ndarray
    grip: np.ndarray
    preshape: np.ndarray
    wrist_peak: float
    finger_spread: float
    cost: float


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


class PipeGraspV5(PipeGraspV4):
    """Physics controller. Policy choices are only used between grip attempts."""
    def __init__(self):
        super().__init__()
        self.limits = self.sim.limits
        self.substeps = round(STEP_SECONDS/self.model.opt.timestep)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        if options is None:
            case = self.np_random.choice(('nominal','slippery','heavy','position','combined'), p=[.15,.30,.10,.10,.35])
            options = scenario(int(self.np_random.integers(2**32)), case)
        actual = np.asarray(options['offset'], dtype=float)
        self.offset = actual+np.asarray(options.get('error', np.zeros(2)))
        self.initial_pipe_xy = PIPE_XY+actual
        self.mass_scale, self.friction_scale = float(options['mass_scale']), float(options['friction_scale'])
        s, m = self.sim, self.model
        m.body_mass[s.pipe_id] = self.nominal_mass*self.mass_scale
        m.body_inertia[s.pipe_id] = self.nominal_inertia*self.mass_scale
        m.geom_friction[self.pipe_geoms, 0] = self.nominal_friction[:, 0]*self.friction_scale
        m.geom_friction[self.hand_geoms, 0] = self.nominal_hand_mu*self.friction_scale
        mujoco.mj_setConst(m, self.data)
        s.reset(pipe_xy=PIPE_XY+actual)
        self.count = self.hold = self.max_hold = self.filtered = 0
        self.start_z = PIPE_Z
        self.phase_name = 'ready'
        self.attempts = []
        self.used = set()
        self.peak_height = self.max_wrist = self.max_finger_spread = 0.
        self.slip = self.force_drop = self.probe_height = 0.
        self.qualified_test = False
        self.done_reason = ''
        self.state = self.measure()
        self.plans = self.make_plans(self.offset)
        self.plan_fallback = not self.plans
        if self.plans:
            # Start at a common, safe hover, not a grip or in contact with the pipe.
            s.reset(arm=self.plans[0].points[0], pipe_xy=PIPE_XY+actual)
        self.initial_estimate = PIPE_XY+self.offset
        self.regrasp_offset = self.offset.copy()
        self.state = self.measure()
        return self.decision_observation(), self.info()

    def make_plans(self, offset):
        s, a = self.sim, self.approach
        candidates = []
        for i, p in enumerate(CANDIDATES):
            a.rotation = rot_y(p.pitch) @ self.base_rotation
            point = np.asarray(p.point)+np.r_[offset,0.]
            lift = np.asarray(p.lift)
            # Retain the contact-compatible initial lifting direction; the first
            # 18 mm of its vertical travel will be executed as a separate probe.
            cart = np.array([point+[0,0,.065], point+[0,0,.0325], point,
                             point+lift*(TEST_RISE/.105), point+lift*.5, point+lift])
            grip = np.asarray(p.grip)
            preshape = grip*[1.,.55,.45,.75,.75,.75]
            best = None
            for seed in (RIM_SEED, np.array([-.7,.4,.5,1.2,-1.1,-.7,.55]),
                         np.array([-.55,.9,.8,1.55,-.9,-.75,.45])):
                qs, last = [], seed
                for j, xyz in enumerate(cart):
                    q, good = a.inverse(xyz,yaw=p.yaw+p.lift_yaw*(0.,0.,0.,TEST_RISE/.105,.5,1.)[j],seed=last,iterations=60)
                    target = s.target.copy()
                    target[s.left_arm], target[s.left_hand] = q, preshape if j<3 else grip
                    if not good or np.rad2deg(np.max(np.abs(q[5:])))>WRIST_MAX_DEG or not a.safe(target):
                        break
                    qs.append(q)
                    last = q
                if len(qs)==len(cart):
                    peak = float(np.rad2deg(np.max(np.abs(np.asarray(qs)[:,5:]))))
                    spread = float(np.rad2deg(np.ptp(grip[2:])))
                    cost = .035*max(0.,peak-72.)+.025*spread+.1*abs(p.pitch)
                    if best is None or cost<best.cost:
                        best = Plan(i,np.asarray(qs),grip,preshape,peak,spread,cost)
            if best is not None:
                candidates.append(best)
        return sorted(candidates,key=lambda p: p.cost)

    def choices(self):
        return [p for p in self.plans if p.index not in self.used]

    def decision_observation(self):
        st = self.state
        available = {p.index:p for p in self.choices()}
        characteristics = [[float(i in available), available[i].cost if i in available else 0.]
                           for i in range(len(CANDIDATES))]
        return np.r_[self.regrasp_offset*15, len(self.attempts)/MAX_ATTEMPTS,
            self.slip*40, self.force_drop, self.probe_height*50, st.tilt_deg/30,
            st.table_force/12, np.ravel(characteristics)].astype(np.float32)

    def palm_relative(self):
        palm = self.approach.palm
        rot = self.data.xmat[palm].reshape(3,3)
        return rot.T@(self.sim.pipe_position-self.data.xpos[palm])

    def info(self):
        st = self.state
        return {'is_success':self.done_reason=='success','termination_reason':self.done_reason,
                'phase':self.phase_name,'lift_m':st.height,'peak_lift_m':self.peak_height,
                'bottom_clearance_m':st.gap,'table_contact':st.table_contact,'table_force_n':st.table_force,
                'thumb_force_n':st.thumb_force,'finger_force_n':st.finger_force,'tilt_deg':st.tilt_deg,
                'hold_steps':self.hold,'max_hold_steps':self.max_hold,'steps':self.count,
                'peak_wrist_deg':self.max_wrist,'peak_finger_spread_deg':self.max_finger_spread,
                'mass_scale':self.mass_scale,'friction_scale':self.friction_scale,
                'wrist_clearance_m':self.approach.wrist_clearance(),'probe_height_m':self.probe_height,
                'filtered':self.filtered,'attempts':list(self.attempts)}

    def tick(self, arm, hand, *, holding=False):
        s = self.sim
        target = s.target.copy()
        # Clamp per-tick command change even when switching grip profiles.
        ids = s.left_arm
        target[ids] += np.clip(arm-target[ids],-.039,.039)
        ids = s.left_hand
        target[ids] += np.clip(hand-target[ids],-.075,.075)
        target = np.clip(target,self.limits[:,0],self.limits[:,1])
        if not self.approach.safe(target):
            mid = (s.target+target)*.5
            self.filtered += 1
            target = mid if self.approach.safe(mid) else s.target.copy()
        s.set_target(target)
        valid = bool(holding and self.qualified_test)
        for _ in range(self.substeps):
            s.step()
            self.state = self.measure()
            self.peak_height = max(self.peak_height,self.state.height)
            valid &= self.state.valid_lift
            if self.state.forbidden:
                self.done_reason = 'collision'
                break
        self.count += 1
        self.hold = self.hold+1 if valid else 0
        self.max_hold = max(self.hold,self.max_hold)
        self.max_wrist = max(self.max_wrist,float(np.rad2deg(np.max(np.abs(s.q[s.left_arm[-2:]])))))
        self.max_finger_spread = max(self.max_finger_spread,float(np.rad2deg(np.ptp(s.q[s.left_hand[2:]]))))
        x,y,z = s.pipe_position
        if not self.done_reason and (z<.70 or not (.17<x<.83 and abs(y)<.49)):
            self.done_reason = 'dropped_or_escaped'
        if self.hold>=HOLD_STEPS and not self.done_reason:
            self.done_reason = 'success'

    def traverse(self, arm, hand, steps, *, holding=False):
        start = self.sim.target.copy()
        for j in range(1,steps+1):
            u = smooth(j/steps)
            self.tick((1-u)*start[self.sim.left_arm]+u*arm,
                      (1-u)*start[self.sim.left_hand]+u*hand, holding=holding)
            if self.done_reason:
                break

    @staticmethod
    def lift_pose(plan, z):
        heights = (0., TEST_RISE, .0525, .105)
        i = min(int(np.searchsorted(heights,z,side='right'))-1,2)
        i = max(0,i)
        fraction = np.clip((z-heights[i])/(heights[i+1]-heights[i]),0.,1.)
        return (1.-fraction)*plan.points[2+i]+fraction*plan.points[3+i]

    def step_attempt(self, profile_index, speed_index):
        available = self.choices()
        if self.done_reason:
            raise RuntimeError('reset before starting another attempt')
        if not available:
            self.done_reason = 'plan_unreachable' if not self.attempts else 'no_alternative_grip'
            return -24., True, False, self.info()
        selected = next((p for p in available if p.index==profile_index), None)
        unavailable = selected is None
        plan = selected or available[0]
        self.used.add(plan.index)
        speed = SPEEDS_MPS[int(speed_index)]
        self.qualified_test = False
        self.probe_height = self.slip = self.force_drop = 0.
        self.phase_name = 'approach'
        self.traverse(plan.points[0], plan.preshape, 20 if self.attempts else 12)
        if not self.done_reason: self.traverse(plan.points[1],plan.preshape,14)
        if not self.done_reason: self.traverse(plan.points[2],plan.preshape,14)
        self.phase_name = 'close'
        if not self.done_reason: self.traverse(plan.points[2],plan.grip,16)
        st = self.state
        start_z = self.sim.grasp_position[2]
        z = 0.
        probe_pass = False
        reason = 'weak_contact_before_probe'
        reference = self.palm_relative()
        load = min(st.thumb_force,st.finger_force)
        qualified = 0
        hand = plan.grip.copy()
        if not self.done_reason and load > .14:
            self.phase_name = 'probe'
            reason = 'probe_slip'
            steps = int(np.ceil(TEST_RISE/(STEP_SECONDS*speed)))
            for j in range(steps+8):
                # Advance slowly, then pause briefly at the end of the probe.
                z = TEST_RISE*min(1.,(j+1)/steps)
                self.tick(self.lift_pose(plan,z),hand)
                st = self.state
                self.probe_height = max(self.probe_height,st.height)
                hand_rise = max(0.,self.sim.grasp_position[2]-start_z)
                self.slip = max(self.slip,float(np.linalg.norm(self.palm_relative()-reference)))
                self.force_drop = max(self.force_drop,float(np.clip(1-min(st.thumb_force,st.finger_force)/max(load,.15),0,1)))
                passed = (st.height>=.010 and st.gap>=.0025 and not st.table_contact and st.tilt_deg<25.
                          and st.grasp and st.height>=.55*hand_rise and self.slip<.023)
                qualified = qualified+1 if passed else 0
                if qualified>=3 and (z>=TEST_RISE-.001 or st.height>=.020) and not self.done_reason:
                    probe_pass=True
                    break
                relative_now=float(np.linalg.norm(self.palm_relative()-reference))
                if self.done_reason or (j>=5 and relative_now>.011
                                        and min(st.thumb_force,st.finger_force)<.35*load):
                    break
            if probe_pass:
                self.phase_name = 'lift'
                self.qualified_test = True
                reason = 'slip_after_test'
                lost = 0
                prev_rel = self.palm_relative()
                for _ in range(64):
                    z = min(.105,z+STEP_SECONDS*.061)
                    self.tick(self.lift_pose(plan,z),hand,holding=True)
                    st=self.state
                    rel=self.palm_relative()
                    step_slip=float(np.linalg.norm(rel-prev_rel))
                    lost=lost+1 if not st.grasp else 0
                    prev_rel=rel
                    if self.done_reason or lost>=4 or (step_slip>.007 and not st.grasp):
                        break
        if self.done_reason=='success': reason='success'
        elif self.done_reason: reason=self.done_reason
        self.attempts.append({'profile':plan.index,'requested_profile':int(profile_index),'unavailable_choice':unavailable,
            'speed_mps':speed,'probe_passed':probe_pass,'probe_height_m':self.probe_height,
            'max_relative_slip_m':self.slip,'max_relative_force_drop':self.force_drop,'outcome':reason,
            'planned_wrist_peak_deg':plan.wrist_peak,'grip_finger_spread_deg':plan.finger_spread})
        if not self.done_reason:
            # Return while still holding. Open only after the pipe is supported by the table.
            self.phase_name = 'return'
            for j in range(1,21):
                self.tick(self.lift_pose(plan,z*(1-smooth(j/20))),hand)
                if self.done_reason: break
            for _ in range(7):
                if self.done_reason or self.state.table_contact:break
                self.tick(plan.points[2], hand)
            if not self.done_reason and not self.state.table_contact:
                self.done_reason='cannot_confirm_table_support'
            if not self.done_reason:
                self.phase_name='release'
                self.traverse(plan.points[2],plan.preshape*.30,9)
                if not self.done_reason:
                    self.phase_name='retreat'
                    self.traverse(plan.points[1],np.zeros(6),14)
                    if not self.done_reason:self.traverse(plan.points[0],np.zeros(6),14)
        if not self.done_reason and len(self.attempts)<MAX_ATTEMPTS:
            # Reobserve a displaced pipe while retaining the same pose-estimate bias.
            offset = self.offset + (self.sim.pipe_position[:2]-self.initial_pipe_xy)
            if np.linalg.norm(offset-self.regrasp_offset)>.004:
                self.plans = self.make_plans(offset)
                self.regrasp_offset = offset
        if not self.done_reason and (len(self.attempts)>=MAX_ATTEMPTS or not self.choices()):
            self.done_reason='attempt_budget'
        self.phase_name = 'done' if self.done_reason else 'ready'
        reward = (-.6-.018*max(0.,plan.wrist_peak-74)-.010*plan.finger_spread
                  -.25*unavailable + 2.*probe_pass - min(1.,self.slip*22))
        if self.done_reason=='success':reward+=26.
        elif self.done_reason:reward-=14.
        return float(reward),bool(self.done_reason),False,self.info()


class GripDecisionEnv(gym.Env):
    """One PPO decision per attempt: pose index and test-lift speed."""
    def __init__(self):
        self.controller=PipeGraspV5()
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(8+2*len(CANDIDATES),),dtype=np.float32)
        self.action_space=gym.spaces.MultiDiscrete([len(CANDIDATES),len(SPEEDS_MPS)])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.controller.reset(seed=seed,options=options)

    def step(self, action):
        action=np.asarray(action)
        if not self.action_space.contains(action):raise ValueError('Expected profile and speed indices')
        reward,done,truncated,info=self.controller.step_attempt(*action)
        return self.controller.decision_observation(),reward,done,truncated,info

    def reference_action(self):
        choices=self.controller.choices()
        return np.array([choices[0].index if choices else 0,1], dtype=np.int64)
