"""Desktop CLI: track a configured part with D415 or Gemini RGB-D via FoundationPose."""

import argparse
from contextlib import ExitStack
from itertools import product
import json
import logging
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("FDPOSE_ROOT", CODE_ROOT)).resolve()
sys.path.insert(0, str(CODE_ROOT / "src/fdpose_perception"))
from fdpose_perception.camera import open_d415, RGBDTimeout
from fdpose_perception.adapters.detector import Sam2Segmenter, TargetDetector
from fdpose_perception.adapters.foundationpose import draw_pose, make_validate
from fdpose_perception.adapters.ros2 import PosePublisher
from fdpose_perception.tracking import PosePipeline, TrackingSession, UNIT_TO_M, load_cad_from_target
from fdpose_perception.preview import make_preview
from fdpose_perception.pipe_catalog import load_catalog, load_pipe_mesh
from fdpose_perception.recording import Recorder, write_json


def add_common_args(parser, root):
    parser.add_argument("--foundationpose", type=Path, default=root / "third_party/FoundationPose")
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--mesh-units", choices=tuple(UNIT_TO_M), default="mm")
    parser.add_argument("--geometry", type=Path, required=True, help="CAD-to-target transform JSON")
    parser.add_argument("--weights", type=Path, help="YOLO weights, only used with --detector yolo")
    parser.add_argument("--detector", choices=("roi-sam2", "yolo"), default="roi-sam2")
    parser.add_argument("--target-roi", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"),
                        help="Normalized pipe box (0..1); without this, --show opens a box selector")
    parser.add_argument("--orientation-mode", choices=("raw", "axis-stable"), default="raw",
                        help="axis-stable adds a stable axial reference for axis-only tasks; roll is unobserved")
    parser.add_argument("--class-id", type=int, default=0, help="Target class ID in YOLO weights")
    parser.add_argument("--mask-backend", choices=("sam2", "yolo-seg"), default="sam2")
    parser.add_argument("--sam2-checkpoint", type=Path, default=root / "weights/sam2.1_hiera_small.pt")
    parser.add_argument("--camera", choices=("d415", "orbbec-ros"), default="d415")
    parser.add_argument("--camera-namespace", default="/gemini", help="ROS 2 namespace for Orbbec")
    parser.add_argument("--serial", required=True, help="Expected camera serial number")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=60,
                        help="Tracking frames after initialization, 0 for continuous")
    parser.add_argument("--init-width", type=int, default=640,
                        help="Downscale RGB, depth and mask for registration to this width")
    parser.add_argument("--est-refine-iter", type=int, default=3,
                        help="Registration refinement iterations")


def validate_inputs(parser, args):
    """File-existence checks; numeric checks stay in the CLI."""
    if not (args.foundationpose / "estimater.py").is_file():
        parser.error(f"Project FoundationPose source not found: {args.foundationpose}")
    if args.detector == "yolo" and args.weights is None:
        parser.error("--detector yolo requires --weights trained for this target")
    if args.detector == "roi-sam2":
        if args.mask_backend != "sam2":
            parser.error("--detector roi-sam2 requires --mask-backend sam2")
        if args.target_roi is None and not getattr(args, "show", False):
            parser.error("Headless pipe mode needs --target-roi X0 Y0 X1 Y1 (normalized 0..1)")
        if args.target_roi is not None:
            x0, y0, x1, y1 = args.target_roi
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                parser.error("--target-roi must satisfy 0 <= X0 < X1 <= 1 and 0 <= Y0 < Y1 <= 1")
    paths = [] if args.pipe_targets else [args.mesh, args.geometry]
    if args.detector == "yolo":
        paths.append(args.weights)
    for path in paths:
        if not path.is_file():
            parser.error(f"Input file not found: {path}")
    if args.mask_backend == "sam2" and not args.sam2_checkpoint.is_file():
        parser.error(f"SAM2 checkpoint not found: {args.sam2_checkpoint}")


def bootstrap(args, root, *, pipe_target=None, previous=None):
    """Prepare the output directory and build the mesh, detector, estimator and session."""
    import torch
    import trimesh

    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.output.parent / "ultralytics"))
    os.environ.setdefault("FDONPOSE_TMP", str(args.output / "tmp"))
    if previous is None:
        sys.path.insert(0, str(args.foundationpose.resolve()))
        from estimater import FoundationPose, set_seed

        logging.getLogger().setLevel(logging.WARNING)
        set_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("FoundationPose requires CUDA")
    if pipe_target is None:
        mesh = trimesh.load(args.mesh, force="mesh")
        mesh.apply_scale(UNIT_TO_M[args.mesh_units])
    else:
        mesh = load_pipe_mesh(pipe_target)
    corners = np.asarray(list(product(*mesh.bounds.T)))
    if previous is not None:
        previous.detector.pipe_engine.select_class(args.class_id)
        estimator = previous.estimator
        estimator.debug_dir = str(args.output)
        estimator.reset_object(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh)
        session = TrackingSession(estimator, torch.cuda.synchronize)
        session.reset_after_stream_gap()
        return SimpleNamespace(mesh=mesh, corners=corners, detector=previous.detector,
                               segmenter=previous.segmenter, estimator=estimator, session=session)
    segmenter = None
    if args.mask_backend == "sam2":
        segmenter = Sam2Segmenter(args.sam2_checkpoint, root / "third_party/sam2")
    if args.detector == "roi-sam2":
        from fdpose_perception.adapters.pipe_roi import PipeRoiDetector
        detector = PipeRoiDetector(segmenter, args.target_roi, args.output)
    else:
        detector = TargetDetector(args.weights, args.mask_backend, args.class_id)
        if detector.pipe_engine is not None:
            name = detector.pipe_engine.names[args.class_id]
            expected_name = pipe_target.name if pipe_target else "dn110mm-U031"
            if name != expected_name or (pipe_target is None and args.class_id != 4):
                raise ValueError(f"Expected YOLO target {expected_name}; got {args.class_id} = {name}")
    estimator = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                               mesh=mesh, debug=0, debug_dir=str(args.output))
    session = TrackingSession(estimator, torch.cuda.synchronize)
    return SimpleNamespace(mesh=mesh, corners=corners, detector=detector, segmenter=segmenter,
                           estimator=estimator, session=session)


def tracking_statistics(recorder):
    return {"statistics_sample_frames": len(recorder.times),
            "tracking_latency_p50_ms": float(np.median(recorder.times)) if recorder.times else None,
            "tracking_latency_p95_ms": float(np.percentile(recorder.times, 95)) if recorder.times else None,
            "position_std_xyz_mm": (np.std(recorder.translations, axis=0) * 1000).tolist() if recorder.translations else None,
            "last_position_xyz_m": recorder.translations[-1].tolist() if recorder.translations else None}


def build_summary(args, metadata, recorder, segmenter, *, extra=None):
    summary = {"camera_serial": metadata["serial"], "camera_backend": args.camera,
               "camera_metadata": metadata, "resolution": metadata["rgb_resolution"],
               "initialization_mask": "SAM2.1_hiera_small" if segmenter else "yolo-seg",
               "class_id": args.class_id if args.detector == "yolo" else None,
               "detector": args.detector, "target_roi": args.target_roi,
               "weights": str(args.weights) if args.weights else None,
               "class_name": getattr(args, "class_name",
                                     "dn110mm-U031" if args.detector == "yolo" and args.class_id == 4 else None),
               "mesh": str(args.mesh), "geometry": str(args.geometry),
               "mesh_units": args.mesh_units,
               "orientation_mode":args.orientation_mode,
               "axial_angle_observed":False if args.orientation_mode=="axis-stable" else None,
               "est_refine_iter": args.est_refine_iter,
               "register_ms": recorder.init_ms, "registrations": recorder.registrations,
               "tracked_poses": recorder.tracked_poses, "tracking_checks": recorder.checks,
               "tracking_recoveries": recorder.recoveries, "tracking_resets": recorder.resets,
               "tracking_fps": recorder.tracked_poses / recorder.duration if recorder.tracked_poses else None,
               "calibration_independently_validated": False, "pose_accuracy_validated": False}
    if extra:
        summary.update(extra)
    return summary


def write_summary(output, summary):
    write_json(Path(output) / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser, ROOT)
    parser.add_argument("--stream-width", type=int, default=640, help="D415 stream width")
    parser.add_argument("--stream-height", type=int, default=480, help="D415 stream height")
    parser.add_argument("--show", action="store_true",
                        help="Show live RGB and pose overlays on the Jetson desktop")
    parser.add_argument("--pipe-model-dir", type=Path,
                        help="Enable the desktop 8-class selector using the given SolidWorks PLY directory")
    parser.add_argument("--ros-pose-topic", help="Publish target poses as geometry_msgs/PoseStamped")
    parser.add_argument("--ros-axis-pose-topic", help="Separate topic for axis-stable reference poses; roll is unobserved")
    args = parser.parse_args(argv)
    if args.ros_axis_pose_topic:
        if args.orientation_mode != "axis-stable" or not args.ros_axis_pose_topic.startswith("/"):
            parser.error("--ros-axis-pose-topic needs --orientation-mode axis-stable and an absolute topic")
        if args.ros_axis_pose_topic == args.ros_pose_topic:
            parser.error("Raw and axis-stable ROS topics must be different")
    if args.class_id < 0:
        parser.error("--class-id must be nonnegative")
    if args.frames < 0:
        parser.error("--frames must be nonnegative")
    if args.stream_width <= 0 or args.stream_height <= 0 or args.init_width <= 0:
        parser.error("--stream-width, --stream-height and --init-width must be positive")
    if args.est_refine_iter < 1:
        parser.error("--est-refine-iter must be positive")
    if args.ros_pose_topic is not None and not args.ros_pose_topic.startswith('/'):
        parser.error("--ros-pose-topic must be an absolute ROS topic")
    if args.show and not os.environ.get("DISPLAY"):
        parser.error("--show needs a desktop display. Run from a terminal on the Jetson desktop.")
    args.pipe_targets = ()
    if args.pipe_model_dir is not None:
        if not args.show or args.camera != "orbbec-ros":
            parser.error("--pipe-model-dir needs --show and --camera orbbec-ros")
        if args.detector != "yolo" or args.mask_backend != "sam2" or not args.weights \
                or args.weights.suffix.lower() != ".engine":
            parser.error("--pipe-model-dir needs the eight-class TensorRT YOLO engine and SAM2")
        if args.orientation_mode != "raw" or args.ros_pose_topic or args.ros_axis_pose_topic:
            parser.error("--pipe-model-dir needs raw CAD orientation and does not publish ROS poses")
        try:
            args.pipe_targets = load_catalog(args.weights.parent.parent / "classes.txt", args.pipe_model_dir)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.class_id >= len(args.pipe_targets):
            parser.error(f"--class-id must be 0–{len(args.pipe_targets) - 1}")
    validate_inputs(parser, args)
    return args


def main():
    args = parse_args()
    selected_mode = bool(args.pipe_targets)
    cad_from_target = None if selected_mode else load_cad_from_target(args.geometry)
    model = None if selected_mode else bootstrap(args, ROOT)
    with ExitStack() as stack:
        if args.camera == "orbbec-ros":
            from fdpose_perception.orbbec_ros import open_orbbec_ros

            camera = stack.enter_context(open_orbbec_ros(args.serial, args.camera_namespace))
        else:
            camera = stack.enter_context(open_d415(args.serial, args.stream_width, args.stream_height))
        live_preview, preview = make_preview(camera.metadata["camera"], show=args.show,
                                             spawned=args.camera == "orbbec-ros",
                                             names=tuple(target.name for target in args.pipe_targets),
                                             initial_class=args.class_id)
        if preview:
            stack.callback(preview.close)
        print(json.dumps(camera.metadata), flush=True)
        if not selected_mode:
            run_pose_session(args, model, cad_from_target, camera, live_preview, preview, stack)
            return

        args.output.mkdir(parents=True, exist_ok=False)
        os.environ.setdefault("FDONPOSE_TMP", str(args.output / "tmp"))
        with (args.output / "target_switches.jsonl").open("x", encoding="utf-8") as switches:
            while not preview.closed:
                selection = preview.selected()
                revision, class_id = selection
                target = args.pipe_targets[class_id]
                active = argparse.Namespace(**vars(args))
                active.class_id, active.class_name = target.class_id, target.name
                active.mesh, active.mesh_units = target.mesh, target.units
                active.output = args.output / f"{revision:03d}-{target.mesh.stem}"
                active.geometry = active.output / "geometry.json"
                event = {"event": "pipe_selected", "revision": revision, "class_id": target.class_id,
                         "class_name": target.name, "mesh": str(target.mesh), "mesh_units": target.units,
                         "output": str(active.output)}
                switches.write(json.dumps(event) + "\n")
                switches.flush()
                print(json.dumps(event), flush=True)
                model = bootstrap(active, ROOT, pipe_target=target, previous=model)
                # Keep the uncalibrated SolidWorks origin and axes.
                write_json(active.geometry, {"units": "m", "frame": "solidworks_cad",
                                             "validated": False, "cad_to_target": np.eye(4).tolist()})
                run_pose_session(active, model, np.eye(4), camera, live_preview, preview, stack,
                                 selection=selection)
                if preview.selected() == selection:
                    break


def run_pose_session(args, model, cad_from_target, camera, live_preview, preview, stack, *, selection=None):
    target_name = getattr(args, "class_name", "dn110mm-U031")

    def closed():
        return bool(preview and (preview.closed or
                    (selection is not None and preview.selected() != selection)))

    def present(bgr, status):
        if selection is not None:
            return live_preview.present(bgr, f"{target_name} | {status}", target=selection)
        return preview.present(bgr, status) if preview else True

    K = camera.K
    frame_stamp_ns = None
    pose_publisher = None
    axis_publisher = None
    if args.ros_pose_topic:
        frame_id = camera.metadata.get("frame_id", "camera_color_optical_frame")
        pose_publisher = PosePublisher(args.ros_pose_topic, frame_id)
        stack.callback(pose_publisher.close)

    if args.ros_axis_pose_topic:
        frame_id = camera.metadata.get("frame_id", "camera_color_optical_frame")
        axis_publisher = PosePublisher(args.ros_axis_pose_topic, frame_id, node_name="fdpose_axis_pose")
        stack.callback(axis_publisher.close)

    stream_gap = [False]
    timeout_count = [0]

    def consume_stream_gap():
        gap = stream_gap[0]
        stream_gap[0] = False
        return gap

    def read_frame():
        nonlocal frame_stamp_ns
        deadline = time.monotonic() + 60.0
        interrupted = False
        while True:
            try:
                frame = camera.read_frame()
                break
            except RGBDTimeout as exc:
                timeout_count[0] += 1
                interrupted = True
                print(json.dumps({"event":"rgbd_wait", "reason":str(exc),
                                  "timeout_count":timeout_count[0]}),flush=True)
                if preview:
                    if live_preview:
                        live_preview.source = (0, 0)
                    blank = np.zeros((camera.metadata["rgb_resolution"][1],
                                      camera.metadata["rgb_resolution"][0],3),dtype=np.uint8)
                    if not present(blank,"Camera stream interrupted | waiting for synchronized RGB-D | Q to quit"):
                        raise KeyboardInterrupt
                if time.monotonic() >= deadline:
                    raise RGBDTimeout("Camera stream did not recover within 60 s; check camera driver/USB. " + str(exc)) from exc
        if interrupted:
            stream_gap[0] = True
            print(json.dumps({"event":"rgbd_stream_recovered", "action":"reset_pose_before_reinitialization"}),flush=True)
        if pose_publisher or axis_publisher:
            publisher = pose_publisher or axis_publisher
            frame_stamp_ns = camera.ros_stamp_ns() if camera.ros_stamp_ns else publisher.now_ns()
        if live_preview:
            live_preview.source = frame[2:4]
        return frame
    if args.detector == "roi-sam2" and model.detector.roi is None:
        from fdpose_perception.adapters.pipe_roi import choose_roi
        def selection_bgr():
            rgb = camera.read_frame()[0]
            return np.ascontiguousarray(rgb[:, :, ::-1])
        model.detector.roi = choose_roi(selection_bgr(), read_bgr=selection_bgr)
        args.target_roi = model.detector.roi


    publish = (lambda target_pose: pose_publisher.publish(target_pose, frame_stamp_ns)) if pose_publisher else None
    publish_axis = (lambda pose: axis_publisher.publish(pose,frame_stamp_ns)) if axis_publisher else None
    recorder = Recorder(args.output, K, cad_from_target, publish=publish,
                        orientation_mode=args.orientation_mode, publish_axis=publish_axis)
    def draw_output(bgr, cad_pose, target_pose):
        if args.orientation_mode == "axis-stable" and recorder.display_target_pose is not None:
            target_pose = recorder.display_target_pose
            cad_pose = target_pose @ np.linalg.inv(cad_from_target)
        return draw_pose(K,bgr,cad_pose,target_pose,model.mesh.bounds)

    def present_output(bgr,status):
        if args.orientation_mode == "axis-stable":
            status += " | Axis stable: axial angle UNOBSERVED"
        return present(bgr, status)

    print(json.dumps({"event":"orientation_output", "mode":args.orientation_mode,
                      "raw_field":"T_camera_target_m",
                      "axis_stable_field":"T_camera_target_axis_stable_m" if args.orientation_mode=="axis-stable" else None,
                      "axial_angle_observed":False if args.orientation_mode=="axis-stable" else None}),flush=True)
    pipeline = PosePipeline(model.session, model.detector,
                            model.segmenter.segment_box if model.segmenter else None,
                            model.corners, K, make_validate(model.corners, model.estimator, K),
                            init_width=args.init_width, est_refine_iter=args.est_refine_iter,
                            mask_backend=args.mask_backend, target_name=target_name,
                            show_yolo_box=selection is not None)
    ui = SimpleNamespace(
        read_frame=read_frame,
        consume_stream_gap=consume_stream_gap,
        present=present_output,
        emit=lambda obj: print(json.dumps({"class_name": target_name, **obj}
                                          if selection is not None else obj), flush=True),
        log=lambda msg: print(msg, flush=True),
        draw=draw_output,
        interactive=bool(preview),
        closed=closed)
    pipeline.run(ui, recorder, args.frames, warmup_frames=12 if selection is None or selection[0] == 0 else 0)
    extra = {"requested_stream_fps": 30 if args.camera == "d415" else None}
    if selection is not None:
        extra["selection_revision"] = selection[0]
    extra["rgbd_timeout_events"] = timeout_count[0]
    extra.update(tracking_statistics(recorder))
    if live_preview:
        extra.update(live_preview.measurements())
    write_summary(args.output, build_summary(args, camera.metadata, recorder, model.segmenter,
                                             extra=extra))


if __name__ == "__main__":
    main()
