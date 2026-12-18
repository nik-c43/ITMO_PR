"""Headless youBot, with a single source for the TF and MuJoCo models."""
from xml.etree import ElementTree as ET

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from youbot_sim.platform import ROBOTS, expand
from youbot_sim.scene import DUAL_ARM_CAMERAS, cameras_for


def generate_launch_description():
    namespace = LaunchConfiguration("namespace")
    robot = LaunchConfiguration("robot")
    args = [
        DeclareLaunchArgument("namespace", default_value=""),
        DeclareLaunchArgument("robot", default_value="youbot", choices=ROBOTS),
        DeclareLaunchArgument("profile", default_value="wrist", choices=["wrist", "dual"]),
        DeclareLaunchArgument("camera_rate", default_value="5.0"),
    ]
    params = {"robot": robot, "profile": LaunchConfiguration("profile"),
              "camera_rate": ParameterValue(LaunchConfiguration("camera_rate"), value_type=float)}
    for name in DUAL_ARM_CAMERAS:
        for key in ("xyz", "look_at", "fovy"):
            field = name + "_" + key
            args.append(DeclareLaunchArgument(field, default_value="", description="Override the robot variant default"))

    return LaunchDescription(args + [OpaqueFunction(function=nodes, args=[namespace, robot, params])])


def nodes(context, namespace, robot, params):
    variant = robot.perform(context)
    urdf = expand(robot=variant)
    description = ParameterValue(ET.tostring(urdf, encoding="unicode"), value_type=str)
    camera_overrides = {}
    for name in cameras_for(variant):
        for key in ("xyz", "look_at", "fovy"):
            field = name + "_" + key
            value = LaunchConfiguration(field)
            if value.perform(context):
                camera_overrides[field] = ParameterValue(value, value_type=float) if key == "fovy" else value
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher", namespace=namespace,
             parameters=[{"robot_description": description, "use_sim_time": True, "publish_frequency": 200.}],
             on_exit=EmitEvent(event=Shutdown(reason="robot_state_publisher stopped"))),
        Node(package="sortbot_ros", executable="youbot_bridge", namespace=namespace,
             parameters=[params, camera_overrides], output="screen", on_exit=EmitEvent(event=Shutdown(reason="MuJoCo stopped"))),
    ]
