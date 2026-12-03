"""Simulation-only Cartesian approach control with geometric table checks."""
import mujoco
import numpy as np

RIM_SEED = np.array([-.5431, .4757, .5057, 1.4069, -1.1044, -.9200, .6163])
WRIST_MARGIN = .025


def rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


class ApproachControl:
    def __init__(self, sim):
        self.sim, self.model = sim, sim.model
        self.scratch = mujoco.MjData(self.model)
        self.palm = self.model.body('hand_left_lh_hand_base_link').id
        self.qidx = sim.q_indices[sim.left_arm]
        self.vidx = sim.v_indices[sim.left_arm]
        self.jp = np.zeros((3, self.model.nv))
        self.jr = self.jp.copy()
        self.scratch.qpos[:] = sim.data.qpos
        self.scratch.qpos[self.qidx] = 0
        mujoco.mj_kinematics(self.model, self.scratch)
        self.rotation = rot_y(-.70) @ self.scratch.xmat[self.palm].reshape(3, 3).copy()
        self.table = self.model.geom('table_top').id
        self.wrist_geoms, self.arm_geoms, self.finger_geoms = [], [], []
        for gid in range(self.model.ngeom):
            if not self.model.geom_contype[gid]:
                continue
            body = self.model.body(int(self.model.geom_bodyid[gid])).name
            if body == 'arm_left_L7_Link':
                self.wrist_geoms.append(gid)
            if body.startswith('arm_left_') or body == 'hand_left_lh_hand_base_link':
                self.arm_geoms.append(gid)
            elif body.startswith('hand_left_'):
                self.finger_geoms.append(gid)

    def inverse(self, point, yaw=0., seed=None, iterations=24):
        d, m = self.scratch, self.model
        d.qpos[:] = self.sim.data.qpos
        d.qpos[self.qidx] = RIM_SEED if seed is None else seed
        goal = rot_z(yaw) @ self.rotation
        lower, upper = self.sim.limits[self.sim.left_arm].T
        for _ in range(iterations):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            current = d.xmat[self.palm].reshape(3, 3)
            translation = point-d.site_xpos[self.sim.grasp_site]
            rotation = .5*sum(np.cross(current[:, j], goal[:, j]) for j in range(3))
            if np.linalg.norm(translation) < .00015 and np.linalg.norm(rotation) < .001:
                break
            mujoco.mj_jacSite(m, d, self.jp, self.jr, self.sim.grasp_site)
            jacobian = np.r_[self.jp[:, self.vidx], self.jr[:, self.vidx]*.25]
            delta = jacobian.T @ np.linalg.solve(jacobian@jacobian.T+.00004*np.eye(6), np.r_[translation, rotation*.25])
            d.qpos[self.qidx] = np.clip(d.qpos[self.qidx]+np.clip(delta, -.12, .12), lower+.015, upper-.015)
        mujoco.mj_kinematics(m, d)
        good = (np.linalg.norm(point-d.site_xpos[self.sim.grasp_site]) < .001
                and np.linalg.norm(d.xmat[self.palm].reshape(3, 3)-goal) < .015)
        return d.qpos[self.qidx].copy(), bool(good)

    def wrist_clearance(self, data=None):
        data = self.sim.data if data is None else data
        return min(mujoco.mj_geomDistance(self.model, data, gid, self.table, .30, None) for gid in self.wrist_geoms)

    def safe(self, target):
        d, m = self.scratch, self.model
        d.qpos[:] = self.sim.data.qpos
        d.qpos[self.sim.q_indices] = target
        for index in range(m.neq):
            if m.eq_type[index] == mujoco.mjtEq.mjEQ_JOINT:
                first, second = int(m.eq_obj1id[index]), int(m.eq_obj2id[index])
                if second >= 0:
                    angle = d.qpos[m.jnt_qposadr[second]]
                    d.qpos[m.jnt_qposadr[first]] = sum(m.eq_data[index, power]*angle**power for power in range(5))
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        for gid in self.arm_geoms:
            if mujoco.mj_geomDistance(m, d, gid, self.table, .04, None) < WRIST_MARGIN:
                return False
        for gid in self.finger_geoms:
            if mujoco.mj_geomDistance(m, d, gid, self.table, .01, None) < .004:
                return False
        for contact in d.contact:
            if contact.dist > 0:
                continue
            bodies = [m.body(int(m.geom_bodyid[g])).name for g in (contact.geom1, contact.geom2)]
            if 'dn110_pipe' in bodies:
                other = bodies[1-bodies.index('dn110_pipe')]
                if other.startswith(('arm_', 'base_', 'hand_right')):
                    return False
            elif any(name.startswith(('arm_', 'hand_')) for name in bodies):
                return False
        return True

    def reset(self, rim):
        self.origin = np.asarray(rim).copy()
        self.command = self.origin+[0., 0., .10]
        self.yaw = 0.
        q, good = self.inverse(self.command, iterations=120)
        target = self.sim.target.copy()
        target[self.sim.left_arm] = q
        if not good or not self.safe(target):
            raise RuntimeError('No collision-free above-rim reset pose')
        return q

    def action_target(self, action):
        sim = self.sim
        hand = np.clip(sim.target[sim.left_hand]+action[4:]*.035, sim.limits[sim.left_hand, 0], sim.limits[sim.left_hand, 1])
        point = np.clip(self.command+action[:3]*.004, self.origin+[-.06, -.07, -.015], self.origin+[.07, .07, .18])
        yaw = float(np.clip(self.yaw+action[3]*.02, -.30, .30))
        for scale in (1., .5, .25):
            candidate_point = self.command+(point-self.command)*scale
            candidate_yaw = self.yaw+(yaw-self.yaw)*scale
            q, good = self.inverse(candidate_point, candidate_yaw, sim.target[sim.left_arm], iterations=12)
            if not good or np.max(np.abs(q-sim.target[sim.left_arm])) > .06:
                continue
            target = sim.target.copy()
            target[sim.left_arm] = q
            target[sim.left_hand] += (hand-target[sim.left_hand])*scale
            if self.safe(target):
                self.command, self.yaw = candidate_point, candidate_yaw
                return target, scale < 1.
        return sim.target.copy(), True
