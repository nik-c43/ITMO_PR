"""youBot platform contract. Positions are radians (arm) and metres (fingers)."""
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import xacro
import yaml
from ament_index_python.packages import get_package_share_directory

ROBOTS = ("youbot", "youbot_dual_arm")


def share(package):
    return Path(get_package_share_directory(package))


def expand(mock=True, robot="youbot"):
    if robot not in ROBOTS:
        raise ValueError(f"Unknown youBot variant: {robot}")
    path = share("youbot_control") / "robots" / f"{robot}.urdf.xacro"
    xml = xacro.process_file(str(path), mappings={"use_mock_hardware": str(mock).lower()})
    urdf = ET.fromstring(xml.toxml())
    if robot == "youbot_dual_arm":
        # Keep the front arm at the single-arm mount for the existing workcell.
        front_mount = "joint[@name='arm_joint_0']/origin"
        urdf.find(front_mount).attrib.update(expand(mock).find(front_mount).attrib)
    return urdf


@dataclass(frozen=True)
class Controller:
    name: str
    joints: tuple
    lower: np.ndarray
    upper: np.ndarray
    speed: np.ndarray
    tolerance: float

    @property
    def action(self):
        return self.name + "/follow_joint_trajectory"


class Platform:
    def __init__(self, mock=True, robot="youbot"):
        self.robot = robot
        self.urdf = expand(mock, robot)
        self.joints = {j.get("name"): j for j in self.urdf.findall("joint")}
        self.fixed_base = tuple(n for n, j in self.joints.items() if j.get("type") == "continuous")
        hardware = {j.get("name"): j for j in self.urdf.findall("ros2_control/joint")}
        path = share("youbot_bringup") / "config/youbot_controllers.yaml"
        config = yaml.safe_load(path.read_text())

        def controller(name, kind, count, tolerance):
            spec = config[name]["ros__parameters"]
            names = tuple(spec["joints"])
            if len(names) != count or spec["command_interfaces"] != ["position"]:
                raise ValueError(f"Unexpected controller configuration for {name}")
            for joint in names:
                if self.joints[joint].get("type") != kind:
                    raise ValueError(f"Wrong joint type for {joint}")
                for key in ("command", "state"):
                    available = {i.get("name") for i in hardware[joint].findall(key + "_interface")}
                    if not available.issuperset(spec[key + "_interfaces"]):
                        raise ValueError(f"Missing {key} interface for {joint}")

            def limits(field):
                return np.array([float(self.joints[n].find("limit").get(field)) for n in names])

            return Controller(name, names, limits("lower"), limits("upper"), limits("velocity"), tolerance)

        self.arm = controller("arm_controller", "revolute", 5, 0.01)
        self.gripper = controller("gripper_controller", "prismatic", 2, 0.001)
        self.controllers = (self.arm, self.gripper)
        if robot == "youbot_dual_arm":
            self.controllers += (
                controller("arm_2_controller", "revolute", 5, 0.01),
                controller("gripper_2_controller", "prismatic", 2, 0.001),
            )
        self.names = tuple(name for spec in self.controllers for name in spec.joints)
