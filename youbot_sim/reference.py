"""One fixed-base transfer. Only joint targets and durations cross the ROS boundary."""
import numpy as np

from .scene import TCP, WORKCELLS

LIFT = 0.050
OPEN = (0.011, 0.011)
GRASP = (0.0084, 0.0084)


def pose(platform, height=0., turn=None):
    """Planar IK for a downward palm. Compute lengths and zero angles from the URDF."""
    def origin(joint, field="xyz"):
        return np.fromstring(joint.find("origin").get(field), sep=" ")

    joints = [platform.joints[n] for n in platform.arm.joints]
    zero = [origin(j, "rpy") for j in joints]
    yaw_origin = origin(platform.joints["arm_joint_0"]) + origin(joints[0])
    shoulder_offset = origin(joints[1])
    tool = origin(joints[4]) + TCP
    workcell = WORKCELLS[platform.robot]
    if turn is None:
        turn = workcell.pick_turn
    x = np.linalg.norm(workcell.pick[:2] - yaw_origin[:2]) - shoulder_offset[0] + tool[0]
    z = workcell.pick[2] + height - yaw_origin[2] - shoulder_offset[2] + tool[2]
    a, b = [origin(j)[2] for j in joints[2:4]]
    cosine = (x*x + z*z - a*a - b*b) / (2*a*b)
    if abs(cosine) > 1:
        raise ValueError("Unreachable TCP")
    elbow = np.arccos(cosine)
    pitch = np.arctan2(x, z) - np.arctan2(b*np.sin(elbow), a+b*cosine)
    q = np.array([zero[0][2] - turn, pitch - zero[1][1], elbow - zero[2][1],
                  np.pi - pitch - elbow - zero[3][1], zero[4][2]])
    if np.any(q < platform.arm.lower) or np.any(q > platform.arm.upper):
        raise ValueError("Reference exceeds arm limits")
    return q


def transfer(platform):
    """Yield (controller, [(seconds from start, positions), ...])."""
    def vertical(start, end, turn):
        return [(i / 10, pose(platform, h, turn))
                for i, h in enumerate(np.linspace(start, end, 11)) if i]

    workcell = WORKCELLS[platform.robot]
    yield platform.arm, vertical(LIFT, 0., workcell.pick_turn)
    yield platform.gripper, [(0.3, GRASP)]
    yield platform.arm, vertical(0., LIFT, workcell.pick_turn)
    yield platform.arm, [(1.2, pose(platform, LIFT, workcell.target_turn))]
    yield platform.arm, vertical(LIFT, .002, workcell.target_turn)
    yield platform.gripper, [(0.3, OPEN)]
    yield platform.arm, vertical(.002, LIFT, workcell.target_turn)
