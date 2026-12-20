"""These tests need the sourced platform packages, but no ROS daemon or GPU."""
import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco

pytest.importorskip("xacro")
pytest.importorskip("ament_index_python")
from youbot_sim.physics import Simulation
from youbot_sim.platform import Platform
from youbot_sim.reference import LIFT, pose, transfer
from youbot_sim.scene import WORKCELLS, cameras_for
from youbot_sim.trajectory import Execution, Trajectory


@pytest.fixture(scope="module")
def platform():
    return Platform()


@pytest.fixture(scope="module")
def dual_platform():
    return Platform(robot="youbot_dual_arm")


def test_platform_variants(platform):
    hardware = Platform(mock=False)
    assert hardware.names == platform.names
    assert [c.action for c in platform.controllers] == [
        "arm_controller/follow_joint_trajectory", "gripper_controller/follow_joint_trajectory"]
    assert platform.arm.joints == tuple(f"arm_joint_{i}" for i in range(1, 6))
    assert platform.gripper.joints == ("gripper_finger_joint_l", "gripper_finger_joint_r")
    assert platform.arm.lower[2] < 0 and platform.arm.upper[2] == 0
    np.testing.assert_allclose(platform.gripper.upper, .0115)
    for robot, mock in [(platform, True), (hardware, False)]:
        plugins = robot.urdf.findall("ros2_control/hardware/plugin")
        assert len(plugins) == 2
        assert all((p.text == "mock_components/GenericSystem") == mock for p in plugins)


def test_dual_arm_replaces_rear_plate(platform, dual_platform):
    dual = dual_platform
    assert dual.urdf.find("link[@name='plate_link']") is None
    assert dual.urdf.find("link[@name='gripper_2_palm_link']") is not None
    front_mount = "joint[@name='arm_joint_0']/origin"
    assert dual.urdf.find(front_mount).attrib == platform.urdf.find(front_mount).attrib
    rear_mount = dual.joints["arm_2_joint_0"]
    assert rear_mount.find("parent").get("link") == "base_link"
    assert float(rear_mount.find("origin").get("xyz").split()[0]) < 0
    assert float(rear_mount.find("origin").get("rpy").split()[2]) == pytest.approx(np.pi, abs=1e-4)

    sim = Simulation(dual)
    assert sim.model.nu == 14
    rear_arm, rear_gripper = dual.controllers[2:]
    assert (rear_arm.name, rear_gripper.name) == ("arm_2_controller", "gripper_2_controller")
    for name in rear_gripper.joints:
        finger = sim.model.joint(name)
        assert finger.type[0] == mujoco.mjtJoint.mjJNT_SLIDE
        link = sim.model.body(finger.bodyid[0]).name
        assert sim.model.geom(link + "_pad").contype[0] == 2
    front = sim.positions(platform.names)
    rear = sim.positions(rear_arm.joints)
    np.testing.assert_allclose(rear, pose(dual, LIFT, -WORKCELLS[dual.robot].pick_turn))
    rear[0] += .1
    sim.command(rear_arm.joints, rear)
    sim.command(rear_gripper.joints, [.009, .009])
    for _ in range(500):
        sim.step()
    np.testing.assert_allclose(sim.positions(rear_arm.joints), rear, atol=.001)
    np.testing.assert_allclose(sim.positions(rear_gripper.joints), [.009, .009], atol=.001)
    np.testing.assert_allclose(sim.positions(platform.names), front, atol=.001)


def test_zero_frames_and_limits(platform):
    sim = Simulation(platform)
    m, d = sim.model, sim.data
    d.qpos[:] = m.qpos0
    sim.sync()
    for name, joint in platform.joints.items():
        child = m.body(joint.find("child").get("link"))
        assert m.body(child.parentid[0]).name == joint.find("parent").get("link")
        origin = joint.find("origin")
        np.testing.assert_allclose(child.pos, np.fromstring(origin.get("xyz"), sep=" "))
        rpy = np.fromstring(origin.get("rpy"), sep=" ")
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, rpy, "XYZ")
        np.testing.assert_allclose(child.quat, quat, atol=1e-10)
        if name in platform.names:
            j = m.joint(name)
            assert d.joint(name).qpos[0] == 0
            np.testing.assert_allclose(j.axis, np.fromstring(joint.find("axis").get("xyz"), sep=" "))
            limit = joint.find("limit")
            np.testing.assert_allclose(j.range, [float(limit.get(k)) for k in ("lower", "upper")])
    assert m.njnt == 8  # seven controlled joints and the free cube
    assert m.neq == 0


def test_robot_visuals_are_separate_from_contacts(platform):
    model = Simulation(platform).model
    geoms = [model.geom(i) for i in range(model.ngeom)]
    visible_meshes = {
        model.mesh(geom.dataid[0]).name: geom for geom in geoms
        if geom.type[0] == mujoco.mjtGeom.mjGEOM_MESH and geom.rgba[3] > 0
    }
    for stem in ("base", "arm1", "finger"):
        visual_names = [name for name in visible_meshes if name.startswith(f"visual_{stem}_")]
        assert visual_names
        assert sum(model.mesh(name).facenum[0] for name in visual_names) > 500
    assert all(geom.contype[0] == geom.conaffinity[0] == 0 for geom in visible_meshes.values())
    assert model.geom("gripper_finger_link_l_pad").contype[0] == 2
    assert model.geom("gripper_finger_link_l_pad").rgba[3] == 0


@pytest.mark.parametrize("fixture", ["platform", "dual_platform"])
@pytest.mark.parametrize("profile", ["wrist", "dual"])
def test_rgb_and_optical_frames(request, fixture, profile):
    platform = request.getfixturevalue(fixture)
    cameras = cameras_for(platform.robot, profile)
    sim = Simulation(platform, cameras)
    assert sim.model.ncam == len(cameras)
    for name, cfg in cameras.items():
        parent = sim.data.body(cfg.parent)
        rotation = parent.xmat.reshape(3, 3)
        camera = sim.data.camera(name)
        np.testing.assert_allclose(camera.xpos, parent.xpos + rotation @ cfg.xyz, atol=1e-9)
        optical = camera.xmat.reshape(3, 3) @ np.diag([1, -1, -1])
        np.testing.assert_allclose(optical, rotation @ cfg.rotation(), atol=1e-9)
        with mujoco.Renderer(sim.model, height=cfg.height, width=cfg.width) as renderer:
            renderer.update_scene(sim.data, camera=name)
            rgb = renderer.render()
            assert rgb.shape == (cfg.height, cfg.width, 3) and rgb.dtype == np.uint8
            if name != "wrist_2":
                assert np.count_nonzero((rgb[:, :, 0] > 140) & (rgb[:, :, 1] < 45)) > 3


def test_dual_arm_workcell_is_on_the_left(dual_platform):
    sim = Simulation(dual_platform)
    exterior = sim.data.camera("exterior")
    np.testing.assert_allclose(exterior.xpos, [0., 0., .52])
    assert -exterior.xmat.reshape(3, 3)[1, 2] > 0
    assert sim.model.camera("wrist_2").bodyid[0] == sim.model.body("gripper_2_palm_link").id
    table = sim.model.geom("table")
    assert table.pos[1] > table.size[1]
    for point in (sim.cube, sim.data.site("target").xpos):
        assert np.all(np.abs(point[:2] - table.pos[:2]) < table.size[:2])


@pytest.mark.parametrize("fixture", ["platform", "dual_platform"])
@pytest.mark.parametrize("pause", [0, 20, 200])
def test_transfer(request, fixture, pause):
    platform = request.getfixturevalue(fixture)
    workcell = WORKCELLS[platform.robot]
    sim = Simulation(platform)
    np.testing.assert_allclose(sim.data.site("tcp").xpos, workcell.pick + [0, 0, LIFT], atol=1e-8)
    for i, (controller, points) in enumerate(transfer(platform)):
        plan = Trajectory(controller, sim.positions(controller.joints), controller.joints, points)
        run = Execution(plan, sim.data.time)
        for _ in range(3000):
            status = run.update(sim)
            sim.step()
            if status:
                break
        assert status == "succeeded"
        for _ in range(pause):
            sim.step()
        sim.sync()
        if i in (2, 3):
            assert sim.cube[2] > workcell.pick[2] + .045
            contacts = {sim.model.geom(g).name for c in sim.data.contact for g in c.geom}
            assert {"gripper_finger_link_l_pad", "gripper_finger_link_r_pad", "cube"} <= contacts
            assert "table" not in contacts
    for _ in range(500):
        sim.step()
    np.testing.assert_allclose(sim.cube, workcell.target, atol=.001)
    assert np.linalg.norm(sim.data.qvel[:3]) < .001


def test_invalid_goals_and_permutation(platform):
    c = platform.arm
    q = pose(platform, LIFT)
    for points in ([], [(0, q)], [(1, q), (1, q)], [(1, q[:-1])],
                   [(1, q*np.nan)], [(1, -q)], [(.001, q + .01)]):
        with pytest.raises(ValueError):
            Trajectory(c, q, c.joints, points)
    with pytest.raises(ValueError):
        Trajectory(c, q, c.joints[1:] + c.joints[1:2], [(1., q)])
    traj = Trajectory(c, q, c.joints[::-1], [(1., (q + .1)[::-1])])
    np.testing.assert_allclose(traj.sample(.5), q + .05)


@pytest.mark.parametrize("index", [0, 1])
def test_cancel_holds_measured_position(platform, index):
    sim = Simulation(platform)
    c = platform.controllers[index]
    start = sim.positions(c.joints)
    target = start * .9
    run = Execution(Trajectory(c, start, c.joints, [(1., target)]), 0.)
    for _ in range(300):
        assert run.update(sim) is None
        sim.step()
    measured = sim.positions(c.joints)
    assert np.linalg.norm(start - measured) > .0001
    assert run.update(sim, cancel=True) == "canceled"
    np.testing.assert_allclose(sim.data.ctrl[[sim.actuators[n] for n in c.joints]], measured)
    for _ in range(300):
        sim.step()
    np.testing.assert_allclose(sim.positions(c.joints), measured, atol=.001)


def test_missed_deadline(platform):
    sim = Simulation(platform)
    c = platform.arm
    start = sim.positions(c.joints)
    run = Execution(Trajectory(c, start, c.joints, [(1., start + .1)]), 0.)
    sim.data.time = 2.1
    assert run.update(sim) == "aborted"
