"""One independent ROS action server per position controller."""
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory as Follow
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.task import Future

from sortbot_ros.conversions import from_stamp, to_stamp
from youbot_sim.trajectory import Execution, Trajectory


class TrajectoryServer:
    def __init__(self, node, sim, controller):
        self.node = node
        self.sim = sim
        self.controller = controller
        self.pending = None
        self.handle = None
        self.server = ActionServer(node, Follow, controller.action, self.execute,
                                   goal_callback=self.accept,
                                   cancel_callback=lambda _: CancelResponse.ACCEPT)

    def accept(self, goal):
        if self.pending is not None:
            return GoalResponse.REJECT
        msg = goal.trajectory
        try:
            if (from_stamp(msg.header.stamp) or goal.multi_dof_trajectory.points
                    or goal.path_tolerance or goal.goal_tolerance
                    or getattr(goal, "component_path_tolerance", []) or getattr(goal, "component_goal_tolerance", [])):
                raise ValueError("Only immediate goals with default tolerances are supported")
            if any(len(p.velocities) or len(p.accelerations) or len(p.effort) for p in msg.points):
                raise ValueError("Expected position points only")
            timeout = from_stamp(goal.goal_time_tolerance)
            if timeout < 0:
                raise ValueError("Negative goal time tolerance")
            start = self.sim.positions(self.controller.joints)
            points = [(from_stamp(p.time_from_start), p.positions) for p in msg.points]
            self.pending = Trajectory(self.controller, start, msg.joint_names, points)
        except ValueError as exc:
            self.node.get_logger().warning(str(exc))
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    async def execute(self, handle):
        self.handle = handle
        self.done = Future()
        timeout = from_stamp(handle.request.goal_time_tolerance) or 1.
        self.run = Execution(self.pending, self.sim.data.time, timeout)
        # Yield to the same executor: only the physics timer touches MuJoCo.
        return await self.done

    def tick(self):
        if self.handle is None:
            return
        status = self.run.update(self.sim, self.handle.is_cancel_requested)
        if status is None:
            return
        result = Follow.Result()
        if status == "canceled":
            self.handle.canceled()
            result.error_string = "Canceled, holding measured position"
        elif status == "aborted":
            self.handle.abort()
            result.error_code = Follow.Result.GOAL_TOLERANCE_VIOLATED
            result.error_string = "Position tolerance exceeded"
        else:
            self.handle.succeed()
            result.error_code = Follow.Result.SUCCESSFUL
        self.done.set_result(result)
        self.handle = self.pending = None

    def feedback(self):
        if self.handle is None:
            return
        msg = Follow.Feedback()
        msg.header.stamp = to_stamp(self.sim.data.time)
        msg.joint_names = list(self.controller.joints)
        actual = self.sim.positions(self.controller.joints)
        elapsed = to_stamp(self.sim.data.time - self.run.start_time)
        for point, q in ((msg.desired, self.run.desired), (msg.actual, actual),
                         (msg.error, self.run.desired - actual)):
            point.positions = q.tolist()
            point.time_from_start = Duration(sec=elapsed.sec, nanosec=elapsed.nanosec)
        self.handle.publish_feedback(msg)
