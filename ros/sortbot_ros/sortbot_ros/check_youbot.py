"""DDS smoke test and transfer client for a fresh, isolated simulator."""
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory as Follow
from geometry_msgs.msg import PointStamped
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, JointState
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from youbot_sim.platform import Platform
from youbot_sim.reference import transfer
from youbot_sim.scene import EDGE, WORKCELLS, ZONE_HALF, cameras_for


class Check(Node):
    def __init__(self):
        super().__init__("check_youbot")
        self.platform = Platform(robot=self.declare_parameter("robot", "youbot").value)
        self.mock = self.declare_parameter("mock", False).value
        self.action_clients = {c.name: ActionClient(self, Follow, c.action) for c in self.platform.controllers}
        self.state = {}
        self.create_subscription(JointState, "joint_states", self.on_state, qos_profile_sensor_data)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        if self.mock:
            return
        profile = self.declare_parameter("profile", "wrist").value
        self.cameras = cameras_for(self.platform.robot, profile)
        self.frames = {}
        self.now = 0.
        self.cubes = []
        self.create_subscription(Clock, "/clock", self.on_clock, 10)
        self.create_subscription(PointStamped, "sim/cube", self.on_cube, 10)
        for name in self.cameras:
            for cls, topic in ((Image, "image_raw"), (CameraInfo, "camera_info")):
                self.create_subscription(cls, name + "/" + topic, self.on_image, qos_profile_sensor_data)

    def on_state(self, msg):
        self.state = dict(zip(msg.name, msg.position))

    def on_clock(self, msg):
        self.now = Time.from_msg(msg.clock).nanoseconds * 1e-9

    def on_cube(self, msg):
        self.cubes.append(np.array([msg.point.x, msg.point.y, msg.point.z]))

    def on_image(self, msg):
        if isinstance(msg, Image) and (msg.encoding != "rgb8" or len(msg.data) != msg.width * msg.height * 3):
            raise RuntimeError("Bad RGB frame")
        if isinstance(msg, CameraInfo) and msg.k[0] <= 0:
            raise RuntimeError("Missing focal length")
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        self.frames.setdefault(stamp, set()).add((msg.header.frame_id, type(msg)))
        if len(self.frames) > 8:
            del self.frames[min(self.frames)]

    def wait(self, ready, description, timeout=30.):
        deadline = time.monotonic() + timeout
        while not ready():
            if time.monotonic() > deadline:
                raise TimeoutError(description)
            rclpy.spin_once(self, timeout_sec=.1)

    def request(self, future):
        self.wait(future.done, "action response")
        return future.result()

    def send(self, controller, points, cancel=False):
        goal = Follow.Goal()
        goal.trajectory.joint_names = list(controller.joints)
        for t, q in points:
            goal.trajectory.points.append(JointTrajectoryPoint(
                positions=list(map(float, q)), time_from_start=Duration(seconds=t).to_msg()))
        feedback = []
        handle = self.request(self.action_clients[controller.name].send_goal_async(
            goal, feedback_callback=lambda msg: feedback.append(msg.feedback)))
        if not handle.accepted:
            raise RuntimeError(f"Goal rejected by {controller.name}")
        result = handle.get_result_async()
        self.wait(lambda: feedback, "trajectory feedback")
        first = feedback[0]
        if set(first.joint_names) != set(controller.joints) or len(first.actual.positions) != len(controller.joints):
            raise RuntimeError("Incomplete trajectory feedback")
        if cancel and not self.request(handle.cancel_goal_async()).goals_canceling:
            raise RuntimeError("Cancel rejected")
        reply = self.request(result)
        expected = GoalStatus.STATUS_CANCELED if cancel else GoalStatus.STATUS_SUCCEEDED
        if reply.status != expected or (not cancel and reply.result.error_code != Follow.Result.SUCCESSFUL):
            raise RuntimeError(f"{controller.name} status {reply.status}: {reply.result.error_string}")
        self.get_logger().info(f"{controller.name}: {len(feedback)} feedback messages, status {expected}")

    def check(self):
        workcell = WORKCELLS[self.platform.robot]
        self.wait(lambda: all(c.server_is_ready() for c in self.action_clients.values()), "action discovery")
        self.wait(lambda: all(np.isfinite(self.state.get(n, np.nan)) for n in self.platform.names), "joint states")
        self.wait(lambda: self.tf.can_transform("base_link", "gripper_palm_link", Time()), "arm TF")
        if self.platform.robot == "youbot_dual_arm":
            self.wait(lambda: self.tf.can_transform("base_link", "gripper_2_palm_link", Time()), "rear arm TF")
        if not self.mock:
            self.wait(lambda: self.now > 0 and self.cubes, "simulation clock and cube")
            if np.linalg.norm(self.cubes[-1] - workcell.pick) > .001:
                raise RuntimeError("Restart simulation before the transfer")
            for camera in self.cameras:
                frame = camera + "_optical"
                self.wait(lambda: self.tf.can_transform("base_link", frame, Time()), frame)
            expected_frames = {(name + "_optical", cls) for name in self.cameras for cls in (Image, CameraInfo)}
            self.wait(lambda: any(expected_frames <= received for received in self.frames.values()),
                      "synchronized RGB/CameraInfo")
        for c in self.platform.controllers:
            hold = [self.state[n] for n in c.joints]
            self.send(c, [(5., hold)], cancel=True)
            self.send(c, [(.4, hold)])
        if self.mock:
            return
        for controller, points in transfer(self.platform):
            self.send(controller, points)
        end = self.now + .4
        self.wait(lambda: self.now >= end, "settling")
        error = np.abs(self.cubes[-1] - workcell.target)
        if (max(q[2] for q in self.cubes) < workcell.pick[2] + .04 or error[2] > .001
                or np.max(error[:2]) + EDGE / np.sqrt(2) > ZONE_HALF):
            raise RuntimeError(f"Transfer failed: cube at {self.cubes[-1]}")
        self.get_logger().info(f"Transfer OK, cube at {self.cubes[-1]} m")


def main():
    rclpy.init()
    node = Check()
    try:
        node.check()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
