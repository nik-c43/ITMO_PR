"""Fixed workcell. Distances are in metres relative to base_footprint."""
from dataclasses import dataclass, replace
from xml.etree import ElementTree as ET

import numpy as np

from .model import add_robot, numbers

EDGE = 0.018
TABLE_Z = 0.038
PICK = np.array([0.401, 0., TABLE_Z + EDGE / 2])
TURN = 0.44
TARGET = np.array([0.167 + 0.234 * np.cos(TURN), 0.234 * np.sin(TURN), PICK[2]])
ZONE_HALF = 0.032
TCP = (0.004, 0., 0.072)


@dataclass(frozen=True)
class Workcell:
    table_xy: tuple
    table_half_size: tuple
    pick: np.ndarray
    target: np.ndarray
    pick_turn: float
    target_turn: float


def left_side_point(turn):
    return np.array([0.167 + 0.245 * np.cos(turn), 0.245 * np.sin(turn), PICK[2]])


LEFT_PICK_TURN = np.pi / 2 - 0.22
LEFT_TARGET_TURN = np.pi / 2 + 0.22
WORKCELLS = {
    "youbot": Workcell((.47, .05), (.13, .19), PICK, TARGET, 0., TURN),
    "youbot_dual_arm": Workcell((.04, .335), (.29, .13),
                               left_side_point(LEFT_PICK_TURN), left_side_point(LEFT_TARGET_TURN),
                               LEFT_PICK_TURN, LEFT_TARGET_TURN),
}


@dataclass(frozen=True)
class Camera:
    parent: str
    xyz: tuple
    look_at: tuple
    width: int
    height: int
    fovy: float

    def rotation(self):
        # Optical frame columns in parent coordinates, x right, y down, z forward.
        forward = np.subtract(self.look_at, self.xyz)
        if forward.shape != (3,) or not np.isfinite(forward).all() or np.linalg.norm(forward) < 1e-8:
            raise ValueError("Camera needs distinct xyz and look_at vectors")
        if not 0 < self.fovy < 180:
            raise ValueError("Camera fovy must lie between 0 and 180 degrees")
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        if np.linalg.norm(right) < 1e-8:
            raise ValueError("Camera needs a finite, non-vertical viewing direction")
        right /= np.linalg.norm(right)
        return np.column_stack((right, np.cross(forward, right), forward))


CAMERAS = {
    "wrist": Camera("gripper_palm_link", (-0.055, 0., -0.024), (0.004, 0., 0.084), 320, 180, 62.),
    "exterior": Camera("base_footprint", (0.83, -0.56, 0.52), (0.29, 0.04, 0.12), 320, 240, 46.),
}

DUAL_ARM_CAMERAS = {
    "wrist": CAMERAS["wrist"],
    "wrist_2": replace(CAMERAS["wrist"], parent="gripper_2_palm_link"),
    "exterior": replace(CAMERAS["exterior"], xyz=(0., 0., .52), look_at=(0., .30, .04)),
}


def cameras_for(robot, profile="dual"):
    defaults = DUAL_ARM_CAMERAS if robot == "youbot_dual_arm" else CAMERAS
    return {name: camera for name, camera in defaults.items() if profile == "dual" or name != "exterior"}


def scene(platform, cameras):
    root = ET.fromstring("""
    <mujoco model="youbot">
      <compiler angle="radian" eulerseq="XYZ" autolimits="true"/>
      <option timestep="0.001" integrator="implicitfast" cone="elliptic" impratio="50"/>
      <default><geom solref="0.003 1" solimp="0.95 0.99 0.001"/></default>
      <visual><map znear="0.002"/></visual>
      <worldbody>
        <light pos="0 0 2" dir="0 0 -1" directional="true" castshadow="false"/>
        <geom type="plane" size="0 0 0.05" pos="0 0 -0.084" rgba="0.27 0.30 0.32 1"/>
      </worldbody>
    </mujoco>""")
    world = root.find("worldbody")
    workcell = WORKCELLS[platform.robot]
    ET.SubElement(world, "geom", name="table", type="box", pos=numbers([*workcell.table_xy, TABLE_Z-.02]),
                  size=numbers([*workcell.table_half_size, .02]), rgba="0.72 0.58 0.42 1")
    ET.SubElement(world, "site", name="target", type="box",
                  pos=numbers([*workcell.target[:2], TABLE_Z+.0001]),
                  size=numbers([ZONE_HALF, ZONE_HALF, .0001]), rgba="0.05 0.28 0.92 1")
    cube = ET.SubElement(world, "body", name="cube", pos=numbers(workcell.pick),
                         euler=numbers([0, 0, workcell.pick_turn]))
    ET.SubElement(cube, "freejoint")
    ET.SubElement(cube, "geom", name="cube", type="box", size=numbers([EDGE/2]*3),
                  mass="0.008", rgba="0.9 0.02 0.02 1")
    bodies = add_robot(root, platform)
    ET.SubElement(bodies["gripper_palm_link"], "site", name="tcp", pos=numbers(TCP), size=".001", rgba="0 0 0 0")
    for name, camera in cameras.items():
        x, y, _ = camera.rotation().T
        ET.SubElement(bodies[camera.parent], "camera", name=name, pos=numbers(camera.xyz),
                      xyaxes=numbers([*x, *-y]), fovy=str(camera.fovy))
    return ET.tostring(root, encoding="unicode")
