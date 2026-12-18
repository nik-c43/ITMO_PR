"""Position trajectories sampled in simulation time, independent of ROS."""
import numpy as np


class Trajectory:
    def __init__(self, controller, start, names, points):
        self.controller = controller
        if sorted(names) != sorted(controller.joints):
            raise ValueError("Expected each controller joint exactly once")
        order = [names.index(n) for n in controller.joints]
        self.times = [0.]
        self.positions = [start]
        for t, q in points:
            dt = t - self.times[-1]
            if not np.isfinite(dt) or dt <= 0 or len(q) != len(names):
                raise ValueError("Expected increasing positive times and complete positions")
            target = np.asarray(q, dtype=float)[order]
            if not np.isfinite(target).all() or (target < controller.lower).any() or (target > controller.upper).any():
                raise ValueError("Position outside URDF range")
            if (np.abs(target - self.positions[-1]) > dt * controller.speed + 1e-9).any():
                raise ValueError("Segment exceeds URDF velocity")
            self.times.append(t)
            self.positions.append(target)
        if len(self.times) < 2:
            raise ValueError("Empty trajectory")
        self.duration = self.times[-1]

    def sample(self, elapsed):
        if elapsed >= self.duration:
            return self.positions[-1]
        i = np.searchsorted(self.times, max(0., elapsed), side="right")
        u = (max(0., elapsed) - self.times[i-1]) / (self.times[i] - self.times[i-1])
        return (1-u) * self.positions[i-1] + u * self.positions[i]


class Execution:
    def __init__(self, trajectory, start_time, timeout=1.):
        self.trajectory = trajectory
        self.start_time = start_time
        self.timeout = timeout
        self.desired = trajectory.positions[0]

    def update(self, sim, cancel=False):
        controller = self.trajectory.controller
        elapsed = sim.data.time - self.start_time
        actual = sim.positions(controller.joints)
        if cancel:
            sim.command(controller.joints, actual)
            return "canceled"
        self.desired = self.trajectory.sample(elapsed)
        sim.command(controller.joints, self.desired)
        if elapsed >= self.trajectory.duration:
            if np.all(np.abs(self.desired - actual) <= controller.tolerance):
                return "succeeded"
            if elapsed >= self.trajectory.duration + self.timeout:
                sim.command(controller.joints, actual)
                return "aborted"
        return None
