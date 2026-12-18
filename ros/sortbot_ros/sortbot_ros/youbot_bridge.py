"""Single-threaded simulation clock, action execution and synchronized RGB."""
from dataclasses import replace

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, TransformStamped
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rosgraph_msgs.msg import Clock as ClockMsg
from sensor_msgs.msg import CameraInfo, Image, JointState
from tf2_ros import StaticTransformBroadcaster

from sortbot_ros.conversions import image_to_msg, intrinsics_to_msg, matrix_to_transform, to_stamp
from sortbot_ros.trajectory_server import TrajectoryServer
from sortbot_vision.types import CameraIntrinsics
from youbot_sim.physics import Simulation
from youbot_sim.platform import Platform
from youbot_sim.scene import CAMERAS, TCP


class Bridge(Node):
    def __init__(self):
        super().__init__("youbot_sim")
        self.platform = Platform(robot=self.declare_parameter("robot", "youbot").value)
        profile = self.declare_parameter("profile", "wrist").value
        if profile not in ("wrist", "dual"):
            raise ValueError("Expected wrist or dual")
        self.rate = self.declare_parameter("camera_rate", 5.).value
        if not 0 < self.rate <= 100:
            raise ValueError("camera_rate must be in (0, 100]")
        cameras = {}
        for name, defaults in CAMERAS.items():
            if profile == "wrist" and name != "wrist":
                continue
            fields = {}
            for key in ("xyz", "look_at", "fovy"):
                default = getattr(defaults, key)
                fields[key] = self.declare_parameter(name + "_" + key, default).value
            cameras[name] = replace(defaults, **fields)

        self.sim = Simulation(self.platform, cameras)
        self.actions = [TrajectoryServer(self, self.sim, c) for c in self.platform.controllers]
        self.clock_pub = self.create_publisher(ClockMsg, "/clock", 10)
        self.joints_pub = self.create_publisher(JointState, "joint_states", 10)
        self.cube_pub = self.create_publisher(PointStamped, "sim/cube", 5)
        self.static = StaticTransformBroadcaster(self)
        self.frames = []
        self.add_frame("gripper_palm_link", "tcp", TCP, np.eye(3))
        self.streams = {}
        for name, camera in cameras.items():
            renderer = mujoco.Renderer(self.sim.model, height=camera.height, width=camera.width)
            frame = name + "_optical"
            self.add_frame(camera.parent, frame, camera.xyz, camera.rotation())
            intrinsics = CameraIntrinsics.from_fov(camera.width, camera.height, camera.fovy)
            rgb = self.create_publisher(Image, name + "/image_raw", 2)
            info = self.create_publisher(CameraInfo, name + "/camera_info", 2)
            self.streams[name] = renderer, frame, intrinsics, rgb, info
        self.static.sendTransform(self.frames)
        self.next_image = 0.
        self.timer = self.create_timer(.01, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def add_frame(self, parent, child, xyz, rotation):
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = parent, child
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = rotation, xyz
        tf.transform = matrix_to_transform(matrix)
        self.frames.append(tf)

    def tick(self):
        sim = self.sim
        for _ in range(round(.01 / sim.model.opt.timestep)):
            for action in self.actions:
                action.tick()
            sim.step()
        sim.sync()
        stamp = to_stamp(sim.data.time)
        self.clock_pub.publish(ClockMsg(clock=stamp))
        state = JointState()
        state.header.stamp = stamp
        state.name = list(sim.names + self.platform.fixed_base)
        state.position = sim.positions(sim.names).tolist() + [0.] * len(self.platform.fixed_base)
        state.velocity = [float(sim.data.joint(n).qvel[0]) for n in sim.names] + [0.] * len(self.platform.fixed_base)
        self.joints_pub.publish(state)
        for action in self.actions:
            action.feedback()
        cube = PointStamped()
        cube.header.stamp = stamp
        cube.header.frame_id = "base_footprint"
        cube.point.x, cube.point.y, cube.point.z = map(float, sim.cube)
        self.cube_pub.publish(cube)
        if sim.data.time + 1e-9 >= self.next_image:
            self.next_image += 1. / self.rate
            for name, (renderer, frame, intrinsics, rgb, info) in self.streams.items():
                renderer.update_scene(sim.data, camera=name)
                rgb.publish(image_to_msg(renderer.render(), "rgb8", stamp, frame))
                info.publish(intrinsics_to_msg(intrinsics, stamp, frame))

    def destroy_node(self):
        for renderer, *_ in self.streams.values():
            renderer.close()
        super().destroy_node()


def main():
    rclpy.init()
    node = Bridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
