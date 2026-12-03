"""Position control for both A7 arms and both six-axis O6 hands in MuJoCo only."""
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
HOME_LEFT = np.array([-.45, .35, 0., .95, 0., .10, 0.])
HAND_SUFFIXES = ("thumb_cmc_yaw", "thumb_cmc_pitch", "index_mcp_pitch", "middle_mcp_pitch", "ring_mcp_pitch", "pinky_mcp_pitch")


class PipeSimulation:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/a7_o6_dn110.xml"))
        self.data = mujoco.MjData(self.model)
        assert (self.model.nq, self.model.nv, self.model.nu) == (43, 42, 26)
        self.actuator_ids = np.arange(self.model.nu)
        self.joint_ids = self.model.actuator_trnid[:, 0].copy()
        self.joint_names = [self.model.joint(int(index)).name for index in self.joint_ids]
        self.q_indices = self.model.jnt_qposadr[self.joint_ids].copy()
        self.v_indices = self.model.jnt_dofadr[self.joint_ids].copy()
        self.limits = self.model.jnt_range[self.joint_ids].copy()
        self.left_arm = np.array([self.joint_names.index(f"arm_left_L{i}_Joint") for i in range(1, 8)])
        self.left_hand = np.array([self.joint_names.index("hand_left_lh_"+name) for name in HAND_SUFFIXES])
        self.controlled = np.r_[self.left_arm, self.left_hand]
        self.pipe_id = self.model.body("dn110_pipe").id
        self.pipe_q = int(self.model.jnt_qposadr[self.model.joint("dn110_free_joint").id])
        self.pipe_v = int(self.model.jnt_dofadr[self.model.joint("dn110_free_joint").id])
        self.grasp_site = self.model.site("left_grasp_center").id
        self.rim_site = self.model.site("pipe_rim_target").id
        self.kp = np.array([800., 800., 500., 500., 300., 300., 200.]*2 + [2.]*12)
        self.kd = np.array([40., 40., 25., 25., 15., 10., 8.]*2 + [.06]*12)
        assert self.joint_names[14].startswith("hand_left"), "Unexpected source actuator order"
        self.target = np.zeros(self.model.nu)
        self.last_torque = np.zeros(self.model.nu)
        self.reset()

    @property
    def q(self):
        return self.data.qpos[self.q_indices].copy()

    @property
    def dq(self):
        return self.data.qvel[self.v_indices].copy()

    @property
    def pipe_position(self):
        return self.data.xpos[self.pipe_id].copy()

    @property
    def grasp_position(self):
        return self.data.site_xpos[self.grasp_site].copy()

    def reset(self, arm=None, pipe_xy=None):
        mujoco.mj_resetData(self.model, self.data)
        self.target[:] = 0
        self.target[self.left_arm] = HOME_LEFT if arm is None else arm
        self.data.qpos[self.q_indices] = self.target
        if pipe_xy is not None:
            self.data.qpos[self.pipe_q:self.pipe_q+2] = pipe_xy
        self.last_torque[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def set_target(self, target):
        target = np.asarray(target, dtype=float)
        if target.shape != (26,) or not np.isfinite(target).all():
            raise ValueError("Expected 26 finite position targets")
        if np.any(target < self.limits[:, 0]-1e-9) or np.any(target > self.limits[:, 1]+1e-9):
            raise ValueError("Joint position target outside limits")
        self.target[:] = target

    def step(self):
        torque = self.kp*(self.target-self.q) - self.kd*self.dq + self.data.qfrc_bias[self.v_indices]
        self.last_torque[:] = np.clip(torque, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        self.data.ctrl[:] = self.last_torque
        mujoco.mj_step(self.model, self.data)
        # Refresh transforms to the integrated qpos for observations/rendering.
        mujoco.mj_forward(self.model, self.data)
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            raise RuntimeError("Non-finite simulation state")
        if self.data.warning.number.sum():
            raise RuntimeError(f"MuJoCo warnings: {self.data.warning.number.tolist()}")

    def contacts(self):
        thumb = fingers = table = forbidden = False
        force = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            mujoco.mj_contactForce(self.model, self.data, index, force)
            if force[0] < .01:
                continue
            bodies = [self.model.body(int(self.model.geom_bodyid[gid])).name for gid in (contact.geom1, contact.geom2)]
            if "dn110_pipe" in bodies:
                other = bodies[1-bodies.index("dn110_pipe")]
                table |= other == "table"
                thumb |= other.startswith("hand_left_lh_thumb_")
                fingers |= other.startswith("hand_left_lh_") and any(token in other for token in ("index", "middle", "ring", "pinky"))
                # A palm contact is valid too, but cannot alone count as a grip.
                forbidden |= other.startswith(("arm_", "base_", "hand_right"))
            elif any(name.startswith(("arm_", "hand_")) for name in bodies):
                forbidden = True
        return {"thumb_contact": bool(thumb), "finger_contact": bool(fingers), "table_contact": bool(table), "forbidden_contact": bool(forbidden)}
