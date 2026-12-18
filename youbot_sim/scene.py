"""Fixed workcell. Distances are in metres relative to base_footprint."""
from dataclasses import dataclass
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
    ET.SubElement(world, "geom", name="table", type="box", pos=numbers([.47, .05, TABLE_Z-.02]),
                  size="0.13 0.19 0.02", rgba="0.72 0.58 0.42 1")
    ET.SubElement(world, "site", name="target", type="box",
                  pos=numbers([*TARGET[:2], TABLE_Z+.0001]),
                  size=numbers([ZONE_HALF, ZONE_HALF, .0001]), rgba="0.05 0.28 0.92 1")
    cube = ET.SubElement(world, "body", name="cube", pos=numbers(PICK))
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
