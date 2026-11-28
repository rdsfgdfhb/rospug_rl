"""CPU BAM control with friction constraints routed by MuJoCo DOF index."""

import mujoco
import numpy as np
from bam.mujoco import MujocoController


class ServoController(MujocoController):
    """Retain BAM motor control and match its training friction subtraction."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        model = self.mujoco_model
        names = [model.joint(int(j)).name for j in self.joint_indexes]
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                               f'passive_{name}_backlash') for name in names]
        if any(i >= 0 for i in ids) and not all(i >= 0 for i in ids):
            raise ValueError('Mechanical gear play must cover every controlled servo')
        self._has_gear_play = all(i >= 0 for i in ids)
        if self._has_gear_play:
            self._play_qpos = model.jnt_qposadr[ids]
            self._play_dofs = model.jnt_dofadr[ids]

    def reset(self, qpos):
        self.model.reset()
        super().reset(qpos)
        if self._has_gear_play:
            self.q_target = self.q_target + qpos[self._play_qpos]
        self.last_ts = self.mujoco_data.time

    def encoder_positions(self):
        """Return output angles including serial mechanical play."""
        positions = self.mujoco_data.qpos[self.qpos_indexes]
        if self._has_gear_play:
            positions = positions + self.mujoco_data.qpos[self._play_qpos]
        return positions

    def update(self):
        if self._has_gear_play:
            # Upstream combines control and motor physics in update(), with
            # no separate encoder hook. Delegate both laws to BAM, supplying
            # output speed only to PD and motor speed only to torque/EMF.
            data, act = self.mujoco_data, self.model.actuator
            q, dq = data.qpos[self.qpos_indexes], data.qvel[self.dof_indexes]
            encoder_q = q + data.qpos[self._play_qpos]
            encoder_dq = dq + data.qvel[self._play_dofs]
            original_vin = act.vin
            if self.vin_drop_gain is not None:
                act.vin = original_vin - self.vin_drop_gain * np.abs(self._prev_motor_torque).sum()
                if self.vin_min is not None:
                    act.vin = max(act.vin, self.vin_min)
            dt = data.time - self.last_ts
            self.last_ts = data.time
            try:
                control = act.compute_control(self.q_target, encoder_q, encoder_dq, dt)
                torque = act.compute_torque(control, True, q, dq)
            finally:
                act.vin = original_vin
            self._prev_motor_torque = np.atleast_1d(torque).copy()
            data.ctrl[self.act_indexes] = torque
        else:
            super().update()
        data, model = self.mujoco_data, self.mujoco_model
        dofs = self.dof_indexes
        # Upstream CPU BAM selects joint IDs here. Friction constraints refer
        # to DOFs, whose indices differ after a free or multi-axis joint.
        rows = data.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
        friction = (data.efc_id[rows][None, :] == dofs[:, None]) @ data.efc_force[rows]
        external = -data.qfrc_bias[dofs] + data.qfrc_constraint[dofs] - friction
        loss, damping = self.model.compute_frictions(
            data.qfrc_actuator[dofs], external, data.qvel[dofs])
        model.dof_frictionloss[dofs] = loss
        model.dof_damping[dofs] = damping
