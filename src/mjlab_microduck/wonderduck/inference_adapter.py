"""Named joint and timing contract for identified CPU policy inference."""

from collections import deque

import mujoco
import numpy as np


class IdentifiedInferenceAdapter:
    """Enforce the named training contract in CPU observations and controls."""

    def __init__(self, model, data, home, delay_min_lag, delay_max_lag,
                 *, policy_reference=None):
        self.model = model
        self.data = data
        joint_ids = model.actuator_trnid[:, 0]
        if model.nu != 14 or len(np.unique(joint_ids)) != 14:
            raise ValueError("Identified inference requires 14 distinct driven joints")
        if not 0 <= delay_min_lag <= delay_max_lag:
            raise ValueError("Actuator delay must satisfy 0 <= min <= max")

        # mjlab's joint observations and JointPositionAction use natural joint
        # order; the MuJoCo controller uses XML actuator order.
        self.policy_to_actuator = np.argsort(joint_ids)
        self.actuator_to_policy = np.argsort(self.policy_to_actuator)
        policy_joints = joint_ids[self.policy_to_actuator]
        self.joint_names = tuple(model.joint(int(j)).name for j in policy_joints)
        self.qpos_indices = model.jnt_qposadr[policy_joints]
        self.qvel_indices = model.jnt_dofadr[policy_joints]
        passive = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                   f'passive_{name}_backlash') for name in self.joint_names]
        if any(i >= 0 for i in passive) and not all(i >= 0 for i in passive):
            raise ValueError('Inference requires gear play on all 14 servos or none')
        self._play_mask = np.array([i >= 0 for i in passive])
        ids = [max(i, 0) for i in passive]
        self._play_qpos = model.jnt_qposadr[ids]
        self._play_dofs = model.jnt_dofadr[ids]
        self.home = np.asarray(home, dtype=np.float32)[self.policy_to_actuator]
        self.policy_reference = (self.home.copy() if policy_reference is None else
                                 np.asarray(policy_reference, dtype=np.float32).copy())
        if self.policy_reference.shape != (14,) or not np.isfinite(self.policy_reference).all():
            raise ValueError("Policy reference requires fourteen finite angles")

        self.trunk_id = model.body("trunk_base").id
        sensor = model.sensor("imu_ang_vel")
        self.gyro_address = int(sensor.adr[0])
        self.imu_site_id = int(sensor.objid[0])
        self._previous_velocity = np.zeros(14, dtype=np.float32)
        self._delayed_velocity = self._previous_velocity.copy()

        head_names = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
        self._head_command_indices = [
            head_names.index(name) for name in self.joint_names if name in head_names
        ]
        self.lag = int(np.random.randint(delay_min_lag, delay_max_lag + 1))
        self._pending_targets = np.asarray(home, dtype=np.float32).copy()
        self._previous_action_targets = None
        self._target_history = deque(
            self._pending_targets.copy() for _ in range(self.lag)
        )

    def validate_policy(self, session, label):
        """Reject policies exported for another named joint layout."""
        metadata = session.get_modelmeta().custom_metadata_map
        names = metadata.get("joint_names")
        if not names:
            raise ValueError(
                f"{label} policy has no joint_names metadata; use the training "
                "exporter with the current model."
            )
        exported = tuple(name.strip() for name in names.split(","))
        if exported != self.joint_names:
            raise ValueError(
                f"{label} policy joint_names mismatch: exported={exported}, "
                f"model={self.joint_names}. Use a policy trained with the current "
                "joint mapping; do not relabel an old ONNX export."
            )
        encoded_home = metadata.get("default_joint_pos")
        if not encoded_home:
            raise ValueError(f"{label} policy has no default_joint_pos metadata")
        exported_home = np.array([float(value) for value in encoded_home.split(",")])
        if exported_home.shape != self.home.shape or not np.allclose(
            # mjlab's exporter rounds numeric metadata to three decimals.
            exported_home, self.home, atol=.00051, rtol=0
        ):
            raise ValueError(f"{label} policy default_joint_pos differs from model HOME")
        # Older saved policies declare a coupled HOME/reference contract.
        # New exports record the action reference separately from their goal.
        encoded_reference = metadata.get("policy_joint_reference", encoded_home)
        reference = np.asarray([float(value) for value in encoded_reference.split(",")],
                               dtype=np.float32)
        if reference.shape != (14,) or not np.isfinite(reference).all():
            raise ValueError(f"{label} policy has an invalid joint reference")
        self.policy_reference = reference

    def reset(self, targets):
        """Clear observation and actuator history at a simulation restart."""
        self._previous_velocity.fill(0)
        self._delayed_velocity.fill(0)
        self._previous_action_targets = None
        self.queue_targets(targets)
        self._target_history.clear()
        self._target_history.extend(self._pending_targets.copy() for _ in range(self.lag))

    def sample_observations(self):
        """Advance joint-velocity history once per policy period (20 ms)."""
        self._delayed_velocity = self._previous_velocity.copy()
        self._previous_velocity = self.encoder_velocities().astype(np.float32)

    def encoder_positions(self, *, actuator_order=False):
        """Absolute output angles for instantaneous physical measurements."""
        values = (self.data.qpos[self.qpos_indices]
                  + self.data.qpos[self._play_qpos] * self._play_mask)
        return values[self.actuator_to_policy] if actuator_order else values

    def encoder_velocities(self, *, actuator_order=False):
        """Output speeds without the policy's observation delay."""
        values = (self.data.qvel[self.qvel_indices]
                  + self.data.qvel[self._play_dofs] * self._play_mask)
        return values[self.actuator_to_policy] if actuator_order else values

    def joint_positions(self):
        return self.encoder_positions().astype(np.float32) - self.policy_reference

    def joint_velocities(self):
        """Reading observations/logging must not advance the delay buffer."""
        return self._delayed_velocity.copy()

    def body_gyro(self):
        """Express the mounted gyro in the same trunk frame as gravity."""
        gyro = self.data.sensordata[self.gyro_address:self.gyro_address + 3]
        sensor_to_world = self.data.site_xmat[self.imu_site_id].reshape(3, 3)
        world_to_trunk = self.data.xmat[self.trunk_id].reshape(3, 3).T
        return (world_to_trunk @ sensor_to_world @ gyro).astype(np.float32)

    def head_command(self, command):
        # The shared head reward resolves these joints in natural order too.
        return command[self._head_command_indices]

    def action_targets(self, action, scale, *, output_lowpass_alpha=1.):
        """Return absolute targets in XML order without changing raw actions."""
        if not np.isfinite(output_lowpass_alpha) or not 0. < output_lowpass_alpha <= 1.:
            raise ValueError('Position target lowpass alpha must be in (0,1]')
        targets = self.policy_reference + np.asarray(action, dtype=np.float32) * scale
        if self._previous_action_targets is not None:
            targets = (output_lowpass_alpha * targets
                       + (1. - output_lowpass_alpha) * self._previous_action_targets)
        self._previous_action_targets = targets.copy()
        return targets[self.actuator_to_policy]

    def queue_targets(self, targets):
        self._pending_targets = np.asarray(targets, dtype=np.float32).copy()

    def next_targets(self):
        """Advance actuator delay once per physics substep (5 ms)."""
        self._target_history.append(self._pending_targets.copy())
        return self._target_history.popleft()
