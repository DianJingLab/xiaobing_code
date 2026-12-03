"""Simulation-only A7 joint position interface. Angles are in radians."""
from pathlib import Path

import mujoco
import numpy as np


class PositionArm:
    """Seven position targets -> PD + model bias compensation -> limited motors.

    Commands may be updated at 100 Hz; the torque controller runs at the
    500 Hz physics rate. No robot SDK, ROS publisher, or network connection.
    """

    def __init__(self, side="left", cameras=False):
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        self.side = side
        self.cameras = cameras
        suffix = "_cameras" if cameras else ""
        self.model = mujoco.MjModel.from_xml_path(
            str(Path(__file__).resolve().parent / "assets" / f"a7_{side}{suffix}.xml"))
        self.data = mujoco.MjData(self.model)
        letter = "L" if side == "left" else "R"
        self.joint_names = [f"arm_{side}_{letter}{i}_Joint" for i in range(1, 8)]
        ids = np.array([self.model.joint(name).id for name in self.joint_names])
        self.q_indices = self.model.jnt_qposadr[ids].copy()
        self.v_indices = self.model.jnt_dofadr[ids].copy()
        self.actuator_ids = np.array([
            self.model.actuator(name + "_act").id for name in self.joint_names])
        if (self.model.nq, self.model.nv, self.model.nu) != (7, 7, 7):
            raise ValueError("Scene must contain exactly one seven-DOF arm")
        if not np.array_equal(self.model.actuator_trnid[self.actuator_ids, 0], ids):
            raise ValueError("Motor-to-joint mapping mismatch")
        self.joint_limits = self.model.jnt_range[ids].copy()
        self.torque_limits = self.model.actuator_ctrlrange[self.actuator_ids].copy()
        self.kp = np.array([800., 800., 500., 500., 300., 300., 200.])
        self.kd = np.array([40., 40., 25., 25., 15., 10., 8.])
        self.target = np.zeros(7)
        self.target_velocity = np.zeros(7)
        self.last_torque = np.zeros(7)
        self.saturated = np.zeros(7, dtype=bool)
        mujoco.mj_forward(self.model, self.data)

    @property
    def q(self):
        return self.data.qpos[self.q_indices].copy()

    @property
    def dq(self):
        return self.data.qvel[self.v_indices].copy()

    def set_target(self, radians, velocity=None):
        position = np.asarray(radians, dtype=float)
        speed = np.zeros(7) if velocity is None else np.asarray(velocity, dtype=float)
        if position.shape != (7,) or speed.shape != (7,):
            raise ValueError("Expected seven joint angles and seven reference velocities")
        if not (np.isfinite(position).all() and np.isfinite(speed).all()):
            raise ValueError("Command must be finite")
        if np.any(position < self.joint_limits[:, 0]) or np.any(position > self.joint_limits[:, 1]):
            raise ValueError("Position command outside joint limits")
        self.target[:] = position
        self.target_velocity[:] = speed

    def step(self):
        # qfrc_bias includes gravity/Coriolis, not passive joint damping.
        # Do not teleport qpos or cancel contacts to obtain a passing result.
        torque = (self.kp * (self.target - self.q)
                  + self.kd * (self.target_velocity - self.dq)
                  + self.data.qfrc_bias[self.v_indices])
        clipped = np.clip(torque, self.torque_limits[:, 0], self.torque_limits[:, 1])
        self.saturated[:] = np.abs(torque - clipped) > 1e-9
        self.last_torque[:] = clipped
        self.data.ctrl[self.actuator_ids] = clipped
        mujoco.mj_step(self.model, self.data)
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            raise RuntimeError("Non-finite simulation state")
        if self.data.warning.number.sum():
            raise RuntimeError(f"MuJoCo warning counts: {self.data.warning.number.tolist()}")

    def command_step(self, radians, velocity=None):
        """Advance 10 ms after issuing a position command (five physics steps)."""
        self.set_target(radians, velocity)
        for _ in range(5):
            self.step()
        return self.q
