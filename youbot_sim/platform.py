"""One-arm platform contract. Positions are radians (arm) and metres (fingers)."""
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import xacro
import yaml
from ament_index_python.packages import get_package_share_directory


def share(package):
    return Path(get_package_share_directory(package))


def expand(mock=True):
    path = share("youbot_control") / "robots/youbot.urdf.xacro"
    xml = xacro.process_file(str(path), mappings={"use_mock_hardware": str(mock).lower()})
    return ET.fromstring(xml.toxml())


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
    def __init__(self, mock=True):
        self.urdf = expand(mock)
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
        self.names = self.arm.joints + self.gripper.joints
