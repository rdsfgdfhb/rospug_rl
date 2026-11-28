"""Finite-duration external forces at a body-fixed point in CPU simulation."""

from dataclasses import dataclass
import math

import mujoco
import numpy as np


@dataclass(frozen=True)
class ForceCommand:
    force_n: float
    height_m: float
    direction_deg: float
    duration_s: float

    def __post_init__(self):
        for name, lower, upper in (
            ("force_n", .1, 50.), ("height_m", 0., .5),
            ("direction_deg", 0., 360.), ("duration_s", .02, 2.),
        ):
            value = getattr(self, name)
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or not lower <= value <= upper):
                raise ValueError(f"{name} must be a finite number in [{lower}, {upper}]")

    @classmethod
    def from_payload(cls, payload):
        fields = {"force_n", "height_m", "direction_deg", "duration_s"}
        if set(payload) != fields | {"type"} or payload["type"] != "force":
            raise ValueError("Force command requires force_n, height_m, direction_deg, duration_s")
        return cls(**{name: payload[name] for name in fields})


@dataclass(frozen=True)
class GrabCommand:
    """Start, update, or release a mouse-driven trunk perturbation."""

    robot_id: str
    active: bool
    target_world_m: tuple[float, float, float] | None

    @classmethod
    def from_payload(cls, payload):
        base_fields = {"type", "robot_id", "active"}
        active = payload.get("active")
        if type(active) is not bool or type(payload.get("robot_id")) is not str:
            raise ValueError("Grab command requires robot_id and active")
        expected_fields = base_fields | ({"target_world_m"} if active else set())
        if set(payload) != expected_fields or payload.get("type") != "grab":
            raise ValueError("Grab command has invalid fields")
        if not active:
            return cls(payload["robot_id"], False, None)
        target = payload["target_world_m"]
        if (type(target) is not list or len(target) != 3
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in target)):
            raise ValueError("Grab target must contain three finite coordinates")
        if not (-1.45 <= target[0] <= 1.45 and -1.45 <= target[1] <= 1.45
                and .02 <= target[2] <= .45):
            raise ValueError("Grab target is outside the interactive area")
        return cls(payload["robot_id"], True, tuple(float(value) for value in target))


class ForcePulse:
    """Apply a world-fixed force to a point anchored on the trunk at trigger time.

    Height is initially measured above the ground plane (world Z=0). Direction
    is horizontal, relative to the trunk's yaw at trigger time: 0 forward,
    90 left, 180 backward. The lever arm produces the corresponding moment;
    this is an equivalent trunk wrench, not contact with the head or a hand.
    """

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.body = model.body("trunk_base").id
        self.command = None
        self.end_time = 0.
        self.force = np.zeros(3)
        self.point_local = np.zeros(3)
        self.last_point = np.zeros(3)
        self._applied = np.zeros(6)

    def clear(self):
        self.data.xfrc_applied[self.body] -= self._applied
        self._applied.fill(0.)
        self.command = None

    def start(self, command: ForceCommand):
        self.clear()
        mujoco.mj_forward(self.model, self.data)
        rotation = self.data.xmat[self.body].reshape(3, 3)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        angle = yaw + math.radians(command.direction_deg)
        self.force[:] = command.force_n * np.array([math.cos(angle), math.sin(angle), 0.])
        point = self.data.xpos[self.body].copy()
        point[2] = command.height_m
        self.point_local[:] = rotation.T @ (point - self.data.xpos[self.body])
        self.last_point[:] = point
        self.command = command
        self.end_time = self.data.time + command.duration_s

    def apply(self):
        """Refresh before each physics step, removing only our previous wrench."""
        self.data.xfrc_applied[self.body] -= self._applied
        self._applied.fill(0.)
        if self.command is None or self.data.time >= self.end_time - 1e-10:
            return
        rotation = self.data.xmat[self.body].reshape(3, 3)
        self.last_point[:] = self.data.xpos[self.body] + rotation @ self.point_local
        self._applied[:3] = self.force
        self._applied[3:] = np.cross(
            self.last_point - self.data.xipos[self.body], self.force)
        self.data.xfrc_applied[self.body] += self._applied

    def status(self):
        """Keep a dim, explicitly inactive trace for one simulated second."""
        if self.command is None or self.data.time > self.end_time + 1.:
            return None
        return {
            "active": self.data.time < self.end_time - 1e-10,
            "force_n": self.command.force_n,
            "height_m": self.command.height_m,
            "direction_deg": self.command.direction_deg,
            "remaining_s": max(0., self.end_time - self.data.time),
            "force_world_n": self.force.tolist(),
            "point_world_m": self.last_point.tolist(),
        }


class GrabSpring:
    """Mouse perturbation matching the MuJoCo viewer's root-body spring."""

    STIFFNESS = 100.
    DAMPING = math.sqrt(STIFFNESS)
    MAX_ACCELERATION = 200.
    UPDATE_TIMEOUT_S = .15

    def __init__(self, model, data, body_name="trunk_base"):
        self.model, self.data = model, data
        self.body = model.body(body_name).id
        joint = int(model.body_jntadr[self.body])
        if model.body_jntnum[self.body] != 1 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{body_name} must have exactly one free joint")
        self.qpos_address = int(model.jnt_qposadr[joint])
        self.dof_address = int(model.jnt_dofadr[joint])
        self.mass = float(model.body_subtreemass[self.body])
        self.target = None
        self.expires_at = 0.
        self._applied = np.zeros(6)

    def clear(self):
        self.data.xfrc_applied[self.body] -= self._applied
        self._applied.fill(0.)
        self.target = None

    def update(self, target_world_m):
        self.target = np.asarray(target_world_m, dtype=float)
        self.expires_at = self.data.time + self.UPDATE_TIMEOUT_S

    def apply(self):
        """Refresh the owned wrench before each physics substep."""
        self.data.xfrc_applied[self.body] -= self._applied
        self._applied.fill(0.)
        if self.target is None or self.data.time >= self.expires_at - 1e-10:
            self.target = None
            return
        position = self.data.qpos[self.qpos_address:self.qpos_address + 3]
        velocity = self.data.qvel[self.dof_address:self.dof_address + 3]
        acceleration = self.STIFFNESS * (self.target - position) - self.DAMPING * velocity
        magnitude = np.linalg.norm(acceleration)
        if magnitude > self.MAX_ACCELERATION:
            acceleration *= self.MAX_ACCELERATION / magnitude
        self._applied[:3] = self.mass * acceleration
        self.data.xfrc_applied[self.body] += self._applied
