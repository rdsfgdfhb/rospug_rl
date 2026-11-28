"""Absolute head targets for testing the existing policy command observations."""

from dataclasses import dataclass
import math

import mujoco
import numpy as np

HEAD_AXES = (
    ('neck_pitch', 30, '颈部俯仰'), ('head_pitch', 31, '头部俯仰'),
    ('head_yaw', 32, '左右转头'), ('head_roll', 33, '头部侧倾'),
)


class HeadTargetGeometry:
    """Query native head/trunk contacts without integrating or changing live data."""

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.qids = [int(model.joint(name).qposadr[0]) for name, _, _ in HEAD_AXES]
        # Match the head reachability audit, including fixed trunk attachments.
        self.head_mask = np.zeros(model.ngeom, dtype=bool)
        for name in ('head_roll_ground_collision', 'head_bottom_ground_collision',
                     'mouth_ground_collision'):
            self.head_mask[model.geom(name).id] = True
        weld = model.body_weldid[model.body('trunk_base').id]
        self.trunk_mask = model.body_weldid[model.geom_bodyid] == weld
        self._target = None
        self._penetration = 0.

    def penetration(self, absolute):
        """Return deepest penetration in metres; reuse unchanged target results."""
        absolute = np.asarray(absolute)
        if absolute.shape != (4,) or not np.isfinite(absolute).all():
            raise ValueError('Require four finite absolute head targets')
        target = tuple(absolute)
        if target == self._target:
            return self._penetration
        self.data.qpos[self.qids] = absolute
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        contacts = self.data.contact
        a, b = contacts.geom.T
        pairs = ((self.head_mask[a] & self.trunk_mask[b])
                 | (self.head_mask[b] & self.trunk_mask[a]))
        self._penetration = float(-np.minimum(contacts.dist[pairs], 0.).min(initial=0.))
        self._target = target
        return self._penetration


def head_controls(model, joint_names, home, *, task=None):
    """Use public HOME/stops and the selected task's absolute neck range."""
    controls = []
    for name, servo_id, label in HEAD_AXES:
        joint = model.joint(name)
        lower, upper = (round(math.degrees(float(value)), 10) for value in joint.range)
        if not bool(joint.limited[0]):
            raise ValueError('Head control requires mechanical limits: ' + name)
        if name == 'neck_pitch':
            command_lower = -100. if task in ('velocity', 'stand') else -63.
            if lower > command_lower or upper < 55. - 1e-8:
                raise ValueError('Public neck stops do not contain the agreed command range')
            lower, upper = command_lower, 55.
        angle = math.degrees(float(home[joint_names.index(name)]))
        if not lower <= angle <= upper:
            raise ValueError('Head HOME is outside the command range: ' + name)
        controls.append(dict(name=name, id=servo_id, label=label,
                             min_deg=lower, max_deg=upper, home_deg=angle))
    return controls


@dataclass(frozen=True)
class HeadPoseCommand:
    angles_deg: tuple[float, float, float, float]

    def validate(self, controls):
        if controls is None or len(controls) != 4 or len(self.angles_deg) != 4:
            raise ValueError('当前查看器不支持四轴头部指令')
        for value, axis in zip(self.angles_deg, controls, strict=True):
            if (type(value) not in (int, float)
                    or type(value) is float and not math.isfinite(value)):
                raise ValueError('头部目标必须是四个有限角度')
            if not axis['min_deg'] <= value <= axis['max_deg']:
                raise ValueError(f"{axis['label']}须在{axis['min_deg']:g}°～{axis['max_deg']:g}°")

    @classmethod
    def from_payload(cls, payload, controls):
        if (not isinstance(payload, dict)
                or set(payload) != {'type', 'angles_deg'} or payload['type'] != 'head_pose'
                or type(payload['angles_deg']) is not list):
            raise ValueError('Head command requires four absolute angles_deg')
        command = cls(tuple(payload['angles_deg']))
        command.validate(controls)
        return command
