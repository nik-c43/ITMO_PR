"""One fixed-base transfer. Only joint targets and durations cross the ROS boundary."""
import numpy as np

from .scene import PICK, TCP, TURN

LIFT = 0.050
OPEN = (0.011, 0.011)
GRASP = (0.0084, 0.0084)


def pose(platform, height=0., turn=0.):
    """Planar IK for a downward palm. Compute lengths and zero angles from the URDF."""
    def origin(joint, field="xyz"):
        return np.fromstring(joint.find("origin").get(field), sep=" ")

    joints = [platform.joints[n] for n in platform.arm.joints]
    zero = [origin(j, "rpy") for j in joints]
    mount = origin(platform.joints["arm_joint_0"])
    shoulder = mount + origin(joints[0]) + origin(joints[1])
    tool = origin(joints[4]) + TCP
    x = PICK[0] - shoulder[0] + tool[0]
    z = PICK[2] + height - shoulder[2] + tool[2]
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

    yield platform.arm, vertical(LIFT, 0., 0.)
    yield platform.gripper, [(0.3, GRASP)]
    yield platform.arm, vertical(0., LIFT, 0.)
    yield platform.arm, [(1.2, pose(platform, LIFT, TURN))]
    yield platform.arm, vertical(LIFT, .002, TURN)
    yield platform.gripper, [(0.3, OPEN)]
    yield platform.arm, vertical(.002, LIFT, TURN)
