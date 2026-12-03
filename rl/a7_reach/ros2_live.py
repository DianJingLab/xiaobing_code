"""Publish A7 + O6 simulation state and camera images to ROS 2."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from geometry_msgs.msg import TransformStamped
import mujoco
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from visualization_msgs.msg import Marker

from position_control import PositionArm
from run_position_demo import trajectory


ROOT = Path(__file__).resolve().parent
TOPIC = '/a7_sim'
FRAME = 'a7_sim_'
WORLD = FRAME + 'world'
POSE_HZ = 25
PHYSICS_BATCH = 5


def body_frame(model, body_id):
    return WORLD if body_id == 0 else FRAME + model.body(body_id).name


def format_vector(vector):
    return ' '.join(f'{float(value):.12g}' for value in vector)


def rpy(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    r = matrix.reshape(3, 3)
    horizontal = math.hypot(r[0, 0], r[1, 0])
    if horizontal < 1e-10:
        return math.atan2(-r[1, 2], r[1, 1]), math.atan2(-r[2, 0], horizontal), 0.0
    return math.atan2(r[2, 1], r[2, 2]), math.atan2(-r[2, 0], horizontal), math.atan2(r[1, 0], r[0, 0])


def robot_description(arm):
    """Build visual links from the same MJCF as the running simulation."""
    scene = ROOT / 'assets' / f'a7_{arm.side}_cameras.xml'
    source = ET.parse(scene).getroot()
    meshes = {mesh.attrib['name']: mesh for mesh in source.findall('./asset/mesh')}
    robot = ET.Element('robot', name='a7_o6_sim')
    ET.SubElement(robot, 'link', name=WORLD)
    model = arm.model
    for body in source.findall('.//worldbody//body'):
        body_id = model.body(body.attrib['name']).id
        frame = body_frame(model, body_id)
        link = ET.SubElement(robot, 'link', name=frame)
        for geom in body.findall('geom'):
            if not geom.get('class', '').endswith('_visual'):
                continue
            mesh = meshes[geom.attrib['mesh']]
            # Visual extensions introduced later must be converted explicitly.
            if (set(mesh.attrib) - {'name', 'file', 'scale'}
                    or set(geom.attrib) & {'euler', 'axisangle', 'xyaxes', 'zaxis', 'fromto'}):
                raise ValueError(f'Unsupported visual transform for {mesh.attrib["name"]}')
            visual = ET.SubElement(link, 'visual')
            ET.SubElement(visual, 'origin', xyz=geom.get('pos', '0 0 0'),
                          rpy=format_vector(rpy(np.fromstring(geom.get('quat', '1 0 0 0'), sep=' '))))
            geometry = ET.SubElement(visual, 'geometry')
            ET.SubElement(geometry, 'mesh', filename=(scene.parent / mesh.attrib['file']).resolve().as_uri(),
                          scale=mesh.get('scale', '1 1 1'))
            material = ET.SubElement(visual, 'material', name=frame + '_color')
            ET.SubElement(material, 'color', rgba=geom.get('rgba', '0.62 0.64 0.68 1'))
        joint_id = int(model.body_jntadr[body_id])
        active = model.body_jntnum[body_id] != 0
        name = model.joint(joint_id).name if active else frame + '_fixed'
        joint = ET.SubElement(robot, 'joint', name=name, type='revolute' if active else 'fixed')
        ET.SubElement(joint, 'parent', link=body_frame(model, model.body_parentid[body_id]))
        ET.SubElement(joint, 'child', link=frame)
        ET.SubElement(joint, 'origin', xyz=format_vector(model.body_pos[body_id]),
                      rpy=format_vector(rpy(model.body_quat[body_id])))
        if active:
            lower, upper = model.jnt_range[joint_id]
            actuator_id = arm.actuator_ids[arm.joint_names.index(name)]
            effort = max(abs(model.actuator_ctrlrange[actuator_id]))
            ET.SubElement(joint, 'axis', xyz=format_vector(model.jnt_axis[joint_id]))
            ET.SubElement(joint, 'limit', lower=str(lower), upper=str(upper), effort=str(effort), velocity='0')
    return ET.tostring(robot, encoding='unicode')


def transform(stamp, parent, child, position, quat):
    msg = TransformStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = map(float, position)
    w, x, y, z = map(float, quat)
    msg.transform.rotation.x, msg.transform.rotation.y = x, y
    msg.transform.rotation.z, msg.transform.rotation.w = z, w
    return msg


class CameraStream:
    def __init__(self, node, camera_id, name, width, height):
        role, channel = name.removeprefix('camera_').rsplit('_', 1)
        self.camera_id = camera_id
        self.frame = FRAME + name + '_optical_frame'
        self.depth = channel == 'depth'
        path = f'{TOPIC}/{role}/{"depth" if self.depth else "color"}'
        self.image = node.create_publisher(Image, path + '/image_raw', qos_profile_sensor_data)
        self.info = node.create_publisher(CameraInfo, path + '/camera_info', qos_profile_sensor_data)
        self.width, self.height = width, height
        focal = height / (2.0 * math.tan(math.radians(node.arm.model.cam_fovy[camera_id]) / 2.0))
        self.focal = focal
        self.cx, self.cy = (width - 1) / 2.0, (height - 1) / 2.0

    def publish(self, stamp, pixels):
        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = self.frame
        info.width, info.height = self.width, self.height
        info.distortion_model = 'plumb_bob'
        info.d = [0.] * 5
        f, cx, cy = self.focal, self.cx, self.cy
        info.k = [f, 0., cx, 0., f, cy, 0., 0., 1.]
        info.r = [1., 0., 0., 0., 1., 0., 0., 0., 1.]
        info.p = [f, 0., cx, 0., 0., f, cy, 0., 0., 0., 1., 0.]
        self.info.publish(info)
        if pixels is None:
            return
        msg = Image()
        msg.header = info.header
        msg.width, msg.height = self.width, self.height
        msg.encoding = '32FC1' if self.depth else 'rgb8'
        msg.step = self.width * (4 if self.depth else 3)
        msg.is_bigendian = 0
        msg.data = pixels.astype('<f4', copy=False).tobytes() if self.depth else pixels.tobytes()
        self.image.publish(msg)


class CameraRenderer:
    """Own the OpenGL context and render from independent copies of qpos."""

    def __init__(self, model, width, height):
        self.model = model
        self.data = mujoco.MjData(model)
        self.width, self.height = width, height
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = 0
        self.renderer = None

    def render(self, qpos, requested):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, width=self.width, height=self.height)
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        result = {}
        for stream in requested:
            if stream.depth:
                self.renderer.enable_depth_rendering()
            else:
                self.renderer.disable_depth_rendering()
            self.renderer.update_scene(self.data, stream.camera_id, scene_option=self.options)
            result[stream] = self.renderer.render()
        return result

    def close(self):
        if self.renderer is not None:
            self.renderer.close()


class A7Simulation(Node):
    def __init__(self, args):
        super().__init__('a7_mujoco')
        self.reach = None
        if args.policy:
            from stable_baselines3 import PPO
            from stable_baselines3.common.utils import check_for_correct_spaces
            import torch

            if args.policy_task == 'simple-joint':
                from simple_joint_env import A7SimpleJoint, HOLD_STEPS
                self.reach = A7SimpleJoint(cameras=True)
            elif args.policy_task == 'wave':
                from wave_env import A7Wave, HOLD_STEPS
                self.reach = A7Wave(cameras=True)
            else:
                from reach_env import A7Reach, HOLD_STEPS
                self.reach = A7Reach(cameras=True)

            torch.set_num_threads(1)
            self.policy_task = args.policy_task
            self.goal_hold_steps = HOLD_STEPS
            self.policy = PPO.load(args.policy, device='cpu')
            check_for_correct_spaces(self.reach, self.policy.observation_space, self.policy.action_space)
            self.arm = self.reach.arm
            self.obs, _ = self.reach.reset(seed=args.seed)
            self.policy_ticks = self.reach.substeps // PHYSICS_BATCH
            if self.reach.substeps % PHYSICS_BATCH:
                raise ValueError('Policy interval must be a multiple of the physics batch')
            self.ticks_left = self.pause_ticks = 0
            self.episode = 1
            self.goals = self.create_publisher(Marker, TOPIC + '/reach_goal', 10)
        else:
            self.arm = PositionArm(args.side, cameras=True)
        model = self.arm.model
        self.amplitude = math.radians(args.amplitude_deg)
        self.physics_period = model.opt.timestep * PHYSICS_BATCH
        self.dynamic_bodies = tuple(i for i in range(1, model.nbody) if model.body_jntnum[i])
        self.joint_pub = self.create_publisher(JointState, TOPIC + '/joint_states', 10)
        self.description_pub = self.create_publisher(
            String, TOPIC + '/robot_description', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.description_pub.publish(String(data=robot_description(self.arm)))
        self.transforms = TransformBroadcaster(self)
        self.static_transforms = StaticTransformBroadcaster(self)
        self.streams = tuple(CameraStream(self, i, model.camera(i).name, args.width, args.height)
                             for i in range(model.ncam))
        self.publish_static_transforms()
        self.camera_renderer = CameraRenderer(model, args.width, args.height)
        self.render_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='a7_camera')
        self.pending_frame = None
        self.publish_pose()
        self.create_timer(self.physics_period, self.step)
        self.create_timer(1 / POSE_HZ, self.publish_pose)
        if args.image_hz > 0:
            self.create_timer(1 / args.image_hz, self.schedule_images)
            self.create_timer(.01, self.publish_finished_images)
        mode = f'PPO {self.policy_task}' if self.reach else 'joint demo'
        self.get_logger().info(f'A7 + O6 ({args.side} arm, {mode}) publishing under {TOPIC}. Fixed Frame: {WORLD}.')

    def publish_static_transforms(self):
        model = self.arm.model
        stamp = self.get_clock().now().to_msg()
        transforms = [transform(stamp, body_frame(model, model.body_parentid[i]),
                                body_frame(model, i), model.body_pos[i], model.body_quat[i])
                      for i in range(1, model.nbody) if i not in self.dynamic_bodies]
        # MuJoCo cameras look down -Z with +Y up. The ROS image frame uses
        # +Z forward and +Y down. Include the actual render origin offset.
        for stream in self.streams:
            i = stream.camera_id
            optical = np.empty(4)
            mujoco.mju_mulQuat(optical, model.cam_quat[i], np.array([0., 1., 0., 0.]))
            transforms.append(transform(stamp, body_frame(model, model.cam_bodyid[i]),
                                        stream.frame, model.cam_pos[i], optical))
        self.static_transforms.sendTransform(transforms)

    def step(self):
        if self.reach:
            self.step_policy()
            return
        # Derive phase from the step count instead of comparing accumulated
        # floating point time to the boundaries of the position demo.
        step = round(self.arm.data.time / self.physics_period)
        _, q, dq = trajectory((step % 4300) * self.physics_period, self.amplitude)
        self.arm.command_step(q, dq)

    def step_policy(self):
        env = self.reach
        if self.pause_ticks:
            self.pause_ticks -= 1
            if self.pause_ticks == 0:
                self.obs, _ = env.reset()
                self.episode += 1
            return
        if self.ticks_left == 0:
            action, _ = self.policy.predict(self.obs, deterministic=True)
            self.action = env.set_action(action)
            self.ticks_left = self.policy_ticks
        contact = False
        for _ in range(PHYSICS_BATCH):
            self.arm.step()
            if self.arm.data.ncon:
                contact = True
                break
        self.ticks_left -= 1
        if not self.ticks_left or contact:
            self.obs, _, done, timeout, info = env.finish_action(self.action, contact)
            if done or timeout:
                outcome = 'success' if info['is_success'] else 'contact' if contact else 'timeout'
                if self.policy_task == 'wave':
                    error = f"wave RMSE {info['wave_rmse_deg']:.3f} deg, {info['cycles_completed']}/3 cycles"
                else:
                    error = (f"{info['error_deg']:.3f} deg" if self.policy_task == 'simple-joint'
                             else f"{info['distance_m'] * 1000:.1f} mm")
                self.get_logger().info(f"{self.policy_task} {self.episode}: {outcome}, final error {error}")
                self.pause_ticks = round(1.5 / self.physics_period)
                self.ticks_left = 0

    def publish_goal(self, stamp):
        marker = Marker()
        marker.header.frame_id = WORLD
        marker.header.stamp = stamp
        marker.ns = 'a7_reach'
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = map(float, self.reach.target)
        marker.pose.orientation.w = 1.
        marker.scale.x = marker.scale.y = marker.scale.z = .04
        marker.color.r = .2 if self.pause_ticks and self.reach.hold >= self.goal_hold_steps else 1.
        marker.color.g, marker.color.b, marker.color.a = .85, .12, .8
        if self.policy_task == 'wave':
            marker.type = Marker.TEXT_VIEW_FACING
            marker.pose.position.z += .3
            marker.scale.z = .05
            marker.text = f'Wave: {self.reach.phase}'
        self.goals.publish(marker)

    def publish_pose(self):
        arm = self.arm
        stamp = self.get_clock().now().to_msg()
        self.publish_transforms(stamp)
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = arm.joint_names
        msg.position = arm.q.tolist()
        msg.velocity = arm.dq.tolist()
        msg.effort = arm.last_torque.tolist()
        self.joint_pub.publish(msg)
        if self.reach:
            self.publish_goal(stamp)

    def publish_transforms(self, stamp):
        model, data = self.arm.model, self.arm.data
        mujoco.mj_kinematics(model, data)
        transforms = []
        for i in self.dynamic_bodies:
            parent = model.body_parentid[i]
            parent_inverse = np.empty(4)
            mujoco.mju_negQuat(parent_inverse, data.xquat[parent])
            quat = np.empty(4)
            mujoco.mju_mulQuat(quat, parent_inverse, data.xquat[i])
            pos = data.xmat[parent].reshape(3, 3).T @ (data.xpos[i] - data.xpos[parent])
            transforms.append(transform(stamp, body_frame(model, parent), body_frame(model, i), pos, quat))
        self.transforms.sendTransform(transforms)

    def schedule_images(self):
        if self.pending_frame is not None:
            return
        requested = [stream for stream in self.streams if stream.image.get_subscription_count()]
        info_only = [stream for stream in self.streams if stream not in requested and stream.info.get_subscription_count()]
        if not requested and not info_only:
            return
        stamp = self.get_clock().now().to_msg()
        if requested:
            self.publish_transforms(stamp)
            future = self.render_worker.submit(self.camera_renderer.render, self.arm.data.qpos.copy(), requested)
            self.pending_frame = stamp, future
        for stream in info_only:
            stream.publish(stamp, None)

    def publish_finished_images(self):
        if self.pending_frame is None or not self.pending_frame[1].done():
            return
        stamp, future = self.pending_frame
        self.pending_frame = None
        for stream, pixels in future.result().items():
            stream.publish(stamp, pixels)

    def close(self):
        self.render_worker.submit(self.camera_renderer.close).result()
        self.render_worker.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', choices=('left', 'right'), default='left')
    parser.add_argument('--policy', type=Path, help='Play a trusted left-arm PPO checkpoint')
    parser.add_argument('--policy-task', choices=('reach', 'simple-joint', 'wave'), default='reach')
    parser.add_argument('--seed', type=int, default=50000, help='Seed for policy playback targets')
    parser.add_argument('--amplitude-deg', type=float, default=5.)
    parser.add_argument('--image-hz', type=float, default=5., help='Target camera rate, 0 disables images')
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=240)
    args = parser.parse_args()
    if args.policy and (args.side != 'left' or not args.policy.is_file()):
        parser.error('--policy requires an existing checkpoint and --side left')
    if args.policy_task != 'reach' and not args.policy:
        parser.error('--policy-task requires --policy')
    if not 0 < args.amplitude_deg <= 10:
        parser.error('--amplitude-deg must be in (0, 10]')
    if not 0 <= args.image_hz <= 30:
        parser.error('--image-hz must be in [0, 30]')
    if not 0 < args.width <= 960 or not 0 < args.height <= 720:
        parser.error('Image dimensions must be positive and at most 960 x 720')
    rclpy.init(args=[])
    node = None
    try:
        node = A7Simulation(args)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # SIGTERM may invalidate the ROS wait set before spin observes shutdown.
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
