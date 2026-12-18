import mujoco

from .reference import LIFT, OPEN, pose
from .scene import WORKCELLS, cameras_for, scene


class Simulation:
    def __init__(self, platform, cameras=None):
        if cameras is None:
            cameras = cameras_for(platform.robot)
        self.model = mujoco.MjModel.from_xml_string(scene(platform, cameras))
        self.data = mujoco.MjData(self.model)
        self.names = platform.names
        self.indices = {n: self.model.joint(n).qposadr[0] for n in self.names}
        self.actuators = {n: self.model.actuator(n).id for n in self.names}
        home = [*pose(platform, LIFT), *OPEN]
        if platform.robot == "youbot_dual_arm":
            home.extend([*pose(platform, LIFT, -WORKCELLS[platform.robot].pick_turn), *OPEN])
        self.data.qpos[list(self.indices.values())] = home
        self.command(self.names, home)
        mujoco.mj_forward(self.model, self.data)

    def positions(self, names):
        return self.data.qpos[[self.indices[n] for n in names]]

    def command(self, names, targets):
        self.data.ctrl[[self.actuators[n] for n in names]] = targets

    def step(self):
        mujoco.mj_step(self.model, self.data)

    def sync(self):
        mujoco.mj_forward(self.model, self.data)

    @property
    def cube(self):
        return self.data.body("cube").xpos.copy()
