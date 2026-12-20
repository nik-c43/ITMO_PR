"""Convert the expanded platform URDF to MJCF without folding fixed TF frames."""
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import collada
import numpy as np
from collada.polylist import BoundPolylist

from .platform import share


def numbers(values):
    return " ".join(map(str, values))


def pose(element):
    origin = element.find("origin")
    if origin is None:
        return dict(pos="0 0 0", euler="0 0 0")
    return dict(pos=origin.get("xyz", "0 0 0"), euler=origin.get("rpy", "0 0 0"))


def mesh_path(filename):
    package, path = filename.removeprefix("package://").split("/", 1)
    return share(package) / path


def hull(filename):
    # The pinned *_convex.dae files store one vertex set in link mesh
    # coordinates (metres), with no node transform. MuJoCo builds its hull.
    dae = ET.parse(mesh_path(filename))
    source = dae.find(".//{*}vertices/{*}input[@semantic='POSITION']").get("source")[1:]
    array = dae.find(f".//{{*}}source[@id='{source}']/{{*}}float_array")
    return numbers(np.fromstring(array.text, sep=" "))


def primitive(shape):
    if shape.tag == "cylinder":
        size = numbers([shape.get("radius"), float(shape.get("length")) / 2])
    elif shape.tag == "box":
        size = numbers(np.fromstring(shape.get("size"), sep=" ") / 2)
    elif shape.tag == "sphere":
        size = shape.get("radius")
    else:
        raise ValueError(shape.tag)
    return dict(type=shape.tag, size=size)


def collision_geometry(asset, body, link, finger):
    collision = link.find("collision")
    if collision is None:
        return
    shape = collision.find("geometry")[0]
    # Robot contacts the environment and cube, not its own overlapping hulls.
    attrs = dict(rgba="0 0 0 0", contype="2", conaffinity="1", **pose(collision))
    if shape.tag == "mesh":
        filename = shape.get("filename")
        name = Path(filename).stem
        if asset.find(f"mesh[@name='{name}']") is None:
            ET.SubElement(asset, "mesh", name=name, vertex=hull(filename))
        attrs.update(type="mesh", mesh=name)
    else:
        attrs.update(primitive(shape))
    if finger:
        attrs.update(contype="0", conaffinity="0")
        # Flat friction pads, aligned with the inner faces at y = +/- q.
        ET.SubElement(body, "geom", name=link.get("name") + "_pad", type="box",
                      pos="0 0.004 0.022", size="0.007 0.004 0.010", rgba="0 0 0 0",
                      contype="2", conaffinity="1", friction="1.5 0.003 0.0001", condim="4")
    ET.SubElement(body, "geom", **attrs)


@lru_cache(maxsize=32)
def visual_surfaces(path):
    dae = collada.Collada(str(path))
    # Bound primitives apply the transforms from the COLLADA scene. The pinned
    # youBot assets use the same Z-up convention as the URDF.
    surfaces = []
    for geometry in dae.scene.objects("geometry"):
        for surface in geometry.primitives():
            if isinstance(surface, BoundPolylist):
                surface = surface.triangleset()
            indices, faces = np.unique(surface.vertex_index.ravel(), return_inverse=True)
            vertices = surface.vertex[indices] * (dae.assetInfo.unitmeter or 1.0)
            diffuse = surface.material.effect.diffuse if surface.material else None
            color = numbers(diffuse) if isinstance(diffuse, tuple) else None
            surfaces.append((numbers(vertices.ravel()), numbers(faces), color))
    return surfaces


def visual_geometry(asset, body, link, colors, meshes):
    for visual in link.findall("visual"):
        shape = visual.find("geometry")[0]
        material = visual.find("material")
        color = colors[material.get("name") if material is not None else "DarkGrey"]
        attrs = dict(contype="0", conaffinity="0", mass="0", **pose(visual))
        if shape.tag != "mesh":
            ET.SubElement(body, "geom", **attrs, **primitive(shape), rgba=color)
            continue

        path = mesh_path(shape.get("filename"))
        scale = shape.get("scale", "1 1 1")
        key = (path, scale)
        if key not in meshes:
            meshes[key] = []
            for vertices, faces, diffuse in visual_surfaces(path):
                name = f"visual_{path.stem}_{len(asset)}"
                ET.SubElement(asset, "mesh", name=name, vertex=vertices, face=faces, scale=scale)
                meshes[key].append((name, diffuse))
        for name, diffuse in meshes[key]:
            ET.SubElement(body, "geom", **attrs, type="mesh", mesh=name, rgba=diffuse or color)


def add_robot(root, platform):
    asset = ET.SubElement(root, "asset")
    actuators = ET.SubElement(root, "actuator")
    links = {e.get("name"): e for e in platform.urdf.findall("link")}
    colors = {e.get("name"): e.find("color").get("rgba") for e in platform.urdf.findall("material")}
    bodies = {"base_footprint": ET.SubElement(root.find("worldbody"), "body", name="base_footprint")}
    visual_meshes = {}
    for name, joint in platform.joints.items():
        parent = bodies[joint.find("parent").get("link")]
        child = joint.find("child").get("link")
        link = links[child]
        body = bodies[child] = ET.SubElement(parent, "body", name=child, **pose(joint))
        finger = name in platform.names and joint.get("type") == "prismatic"
        collision_geometry(asset, body, link, finger)
        visual_geometry(asset, body, link, colors, visual_meshes)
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
