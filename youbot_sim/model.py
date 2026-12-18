"""Convert the expanded platform URDF to MJCF without folding fixed TF frames."""
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .platform import share


def numbers(values):
    return " ".join(map(str, values))


def pose(element):
    origin = element.find("origin")
    return dict(pos=origin.get("xyz", "0 0 0"), euler=origin.get("rpy", "0 0 0"))


def hull(filename):
    # The pinned *_convex.dae files store one vertex set in link mesh
    # coordinates (metres), with no node transform. MuJoCo builds its hull.
    package, path = filename.removeprefix("package://").split("/", 1)
    dae = ET.parse(share(package) / path)
    source = dae.find(".//{*}vertices/{*}input[@semantic='POSITION']").get("source")[1:]
    array = dae.find(f".//{{*}}source[@id='{source}']/{{*}}float_array")
    return numbers(np.fromstring(array.text, sep=" "))


def geometry(asset, body, link, finger, colors):
    collision = link.find("collision")
    if collision is None:
        return
    shape = collision.find("geometry")[0]
    material = link.find("visual/material")
    color = colors[material.get("name") if material is not None else "DarkGrey"]
    # Robot contacts the environment and cube, not its own overlapping hulls.
    attrs = dict(rgba=color, contype="2", conaffinity="1", **pose(collision))
    if shape.tag == "mesh":
        filename = shape.get("filename")
        name = Path(filename).stem
        if asset.find(f"mesh[@name='{name}']") is None:
            ET.SubElement(asset, "mesh", name=name, vertex=hull(filename))
        attrs.update(type="mesh", mesh=name)
    elif shape.tag == "cylinder":
        attrs.update(type="cylinder", size=numbers([shape.get("radius"), float(shape.get("length")) / 2]))
    elif shape.tag == "box":
        attrs.update(type="box", size=numbers(np.fromstring(shape.get("size"), sep=" ") / 2))
    else:
        raise ValueError(shape.tag)
    if finger:
        attrs.update(contype="0", conaffinity="0")
        # Flat friction pads, aligned with the inner faces at y = +/- q.
        ET.SubElement(body, "geom", name=link.get("name") + "_pad", type="box",
                      pos="0 0.004 0.022", size="0.007 0.004 0.010", rgba=color,
                      contype="2", conaffinity="1", friction="1.5 0.003 0.0001", condim="4")
    ET.SubElement(body, "geom", **attrs)


def add_robot(root, platform):
    asset = ET.SubElement(root, "asset")
    actuators = ET.SubElement(root, "actuator")
    links = {e.get("name"): e for e in platform.urdf.findall("link")}
    colors = {e.get("name"): e.find("color").get("rgba") for e in platform.urdf.findall("material")}
    bodies = {"base_footprint": ET.SubElement(root.find("worldbody"), "body", name="base_footprint")}
    for name, joint in platform.joints.items():
        parent = bodies[joint.find("parent").get("link")]
        child = joint.find("child").get("link")
        link = links[child]
        body = bodies[child] = ET.SubElement(parent, "body", name=child, **pose(joint))
        finger = name in platform.gripper.joints
        geometry(asset, body, link, finger, colors)
        inertial = link.find("inertial")
        tensor = inertial.find("inertia")
        full = numbers(tensor.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
        ET.SubElement(body, "inertial", pos=pose(inertial)["pos"],
                      mass=inertial.find("mass").get("value"), fullinertia=full)
        body.set("gravcomp", "1")
        if name not in platform.names:
            continue
        limit = joint.find("limit")
        bounds = numbers([limit.get("lower"), limit.get("upper")])
        effort = limit.get("effort")
        ET.SubElement(body, "joint", name=name, type="slide" if finger else "hinge",
                      axis=joint.find("axis").get("xyz"), range=bounds,
                      armature="0.005" if finger else "0.025")
        ET.SubElement(actuators, "position", name=name, joint=name, ctrlrange=bounds,
                      forcerange=f"-{effort} {effort}", kp="3500" if finger else "850",
                      kv="14" if finger else "12")
    return bodies
