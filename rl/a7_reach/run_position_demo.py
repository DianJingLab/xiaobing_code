"""Exercise every A7 joint, check stability, and save machine-readable evidence."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from position_control import PositionArm


def trajectory(t, amplitude):
    """2 s hold, fourteen signed 2 s steps, 10 s coupled sine, 3 s settle."""
    target, velocity = np.zeros(7), np.zeros(7)
    if t < 2:
        return "initial_hold", target, velocity
    if t < 30:
        segment = min(13, int((t - 2) / 2))
        target[segment // 2] = amplitude * (1 if segment % 2 == 0 else -1)
        return f"joint_{segment // 2 + 1}_{'plus' if segment % 2 == 0 else 'minus'}", target, velocity
    if t < 40:
        s = t - 30
        ramp = min(s, 1.)
        ramp_speed = 1. if s < 1 else 0.
        phase = 2 * np.pi * .2 * s + np.arange(7) * .25
        target = amplitude * ramp * np.sin(phase)
        velocity = amplitude * (ramp * 2 * np.pi * .2 * np.cos(phase)
                                + ramp_speed * np.sin(phase))
        return "combined_sine", target, velocity
    return "final_hold", target, velocity


def run(args):
    arm = PositionArm(args.side, cameras=args.cameras)
    amplitude = np.deg2rad(args.amplitude_deg)
    if not np.isfinite(amplitude) or not 0 < args.amplitude_deg <= 10:
        raise ValueError("Use a positive test amplitude of at most 10 degrees")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.viewer:
        import mujoco.viewer as mj_viewer
        context = mj_viewer.launch_passive(arm.model, arm.data)
    else:
        context = nullcontext(None)
    rows, contacts, saturation = [], 0, np.zeros(7, dtype=int)
    peak_speed, peak_torque = np.zeros(7), np.zeros(7)
    final_positions = {}
    dt = arm.model.opt.timestep
    nsteps = round(43. / dt)
    start = time.monotonic()
    completed = True
    with context as viewer:
        if viewer is not None:
            viewer.cam.lookat[:] = arm.model.stat.center
            viewer.cam.distance = 2.5
            viewer.cam.azimuth = 140
            viewer.cam.elevation = -15
        for k in range(nsteps):
            t = k * dt
            phase, target, velocity = trajectory(t, amplitude)
            # The high-level reference changes every 10 ms; torque at every 2 ms.
            if k % 5 == 0:
                arm.set_target(target, velocity)
            arm.step()
            contacts = max(contacts, arm.data.ncon)
            saturation += arm.saturated
            peak_speed = np.maximum(peak_speed, np.abs(arm.dq))
            peak_torque = np.maximum(peak_torque, np.abs(arm.last_torque))
            if (arm.q < arm.joint_limits[:, 0] - .001).any() or (arm.q > arm.joint_limits[:, 1] + .001).any():
                raise RuntimeError("Joint limit violation")
            if k % 5 == 4:
                rows.append((arm.data.time, phase, *arm.target, *arm.q,
                             *arm.dq, *arm.last_torque))
            if 2 <= t < 30 and (k + 1) % 1000 == 0:
                final_positions[phase] = arm.q.tolist()
            if viewer is not None and k % 10 == 0:
                if not viewer.is_running():
                    completed = False
                    break
                viewer.sync()
                time.sleep(max(0., start + arm.data.time - time.monotonic()))

    if not completed:
        print("Viewer closed before completion; validation interrupted, no new report written.")
        return 130
    with (args.output / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "phase"] + [f"target_{i}_rad" for i in range(1, 8)]
                        + [f"actual_{i}_rad" for i in range(1, 8)]
                        + [f"velocity_{i}_rad_s" for i in range(1, 8)]
                        + [f"torque_{i}_Nm" for i in range(1, 8)])
        writer.writerows(rows)
    times = np.array([r[0] for r in rows])
    targets = np.array([r[2:9] for r in rows])
    actual = np.array([r[9:16] for r in rows])
    err = targets - actual
    settled = (times < 1.99) | ((times >= 2.) & (times < 30.) & (((times - 2.) % 2) > 1.5)) | (times > 42.)
    sine = (times >= 31.) & (times < 40.)
    steady_error = np.rad2deg(np.max(np.abs(err[settled]), axis=0))
    sine_rmse = np.rad2deg(np.sqrt(np.mean(err[sine] ** 2, axis=0))) if sine.any() else np.full(7, np.inf)
    checks = {
        "completed_43s": completed and abs(arm.data.time - 43.) < 1e-6,
        "steady_error_below_0_2_deg": bool(np.max(steady_error) < .2),
        "sine_rmse_below_1_deg": bool(np.max(sine_rmse) < 1.),
        "no_unexpected_contacts": contacts == 0,
        "no_mujoco_warnings": not bool(arm.data.warning.number.sum()),
        "all_signed_commands_tested": len(final_positions) == 14,
    }
    for name, values in final_positions.items():
        index = int(name.split("_")[1]) - 1
        if values[index] * (1 if name.endswith("plus") else -1) <= .5 * amplitude:
            checks["all_signed_commands_tested"] = False
    report = {
        "passed": all(checks.values()), "checks": checks,
        "side": args.side, "mujoco_version": mujoco.__version__,
        "cameras_enabled": args.cameras,
        "numpy_version": np.__version__, "simulation_seconds": arm.data.time,
        "wall_seconds": time.monotonic() - start, "physics_hz": round(1. / dt),
        "command_hz": 100, "amplitude_deg": args.amplitude_deg,
        "joint_names": arm.joint_names,
        "kp": arm.kp.tolist(), "kd": arm.kd.tolist(),
        "steady_max_error_deg": steady_error.tolist(),
        "sine_rmse_deg": sine_rmse.tolist(),
        "peak_velocity_rad_s": peak_speed.tolist(),
        "peak_torque_Nm": peak_torque.tolist(),
        "motor_torque_limits_Nm": arm.torque_limits.tolist(),
        "saturation_fraction": (saturation / max(1, k + 1)).tolist(),
        "max_contacts": contacts,
        "warning_counts": arm.data.warning.number.tolist(),
        "signed_command_final_positions_rad": final_positions,
        "scope": "Small-motion simulation validation only; opposite arm/fingers welded. "
                 "PD includes model bias compensation; no hardware connection.",
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
        for i, ax in enumerate(axes.flat[:7]):
            ax.plot(times, np.rad2deg(targets[:, i]), "--", label="Target", linewidth=1)
            ax.plot(times, np.rad2deg(actual[:, i]), label="Actual", linewidth=.9)
            ax.set(title=f"{args.side} joint {i + 1}", ylabel="Angle (deg)")
            ax.grid(alpha=.25)
        axes.flat[0].legend()
        axes.flat[7].axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("Simulation time (s)")
        fig.suptitle(f"A7 {args.side}: signed position steps and coordinated sine tracking")
        fig.tight_layout()
        fig.savefig(args.output / "tracking.png", dpi=140)
        plt.close(fig)
    if args.snapshot:
        # Select MUJOCO_GL before starting Python when using offscreen EGL.
        from matplotlib import image
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = arm.model.stat.center
        camera.distance, camera.azimuth, camera.elevation = 2.5, 135., -15.
        with mujoco.Renderer(arm.model, height=480, width=640) as renderer:
            renderer.update_scene(arm.data, camera)
            image.imsave(args.output / "preview.png", renderer.render())
    print(json.dumps({"passed": report["passed"], "side": args.side,
                      "checks": checks, "max_steady_error_deg": float(max(steady_error)),
                      "max_sine_rmse_deg": float(max(sine_rmse)),
                      "report": str(args.output / "report.json")}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("left", "right"), default="left")
    parser.add_argument("--viewer", action="store_true", help="Open real-time interactive viewer")
    parser.add_argument("--cameras", action="store_true", help="Load head 335L + two wrist Gemini 2 cameras")
    parser.add_argument("--plot", action="store_true", help="Also save tracking.png (needs matplotlib)")
    parser.add_argument("--snapshot", action="store_true", help="Save final robot view (requires OpenGL)")
    parser.add_argument("--amplitude-deg", type=float, default=5.)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "runs" / "latest")
    raise SystemExit(run(parser.parse_args()))
