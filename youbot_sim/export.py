"""Write the same expanded URDF and self-contained MJCF used by the launch file."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco

from .platform import ROBOTS, Platform
from .scene import CAMERAS, scene
from .physics import Simulation
from .model import numbers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--robot", choices=ROBOTS, default="youbot")
    parser.add_argument("--profile", choices=["wrist", "dual"], default="wrist")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    robot = Platform(robot=args.robot)
    cameras = CAMERAS if args.profile == "dual" else {"wrist": CAMERAS["wrist"]}
    mjcf = ET.fromstring(scene(robot, cameras))
    initial = Simulation(robot, cameras).data
    ET.SubElement(ET.SubElement(mjcf, "keyframe"), "key", name="home",
                  qpos=numbers(initial.qpos), ctrl=numbers(initial.ctrl))
    for name, root in (("youbot.urdf", robot.urdf), ("scene.xml", mjcf)):
        ET.indent(root)
        ET.ElementTree(root).write(args.out / name, encoding="utf-8", xml_declaration=True)
    mujoco.MjModel.from_xml_path(str(args.out / "scene.xml"))


if __name__ == "__main__":
    main()
