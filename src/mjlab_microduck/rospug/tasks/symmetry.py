"""Bilateral (left-right) symmetry augmentation for the 12-DoF ROSPug 45-D actor obs.

Actor observation layout (45-dim flat tensor):
    [0:3]   base_ang_vel      (roll, pitch, yaw)
    [3:6]   projected_gravity (gx, gy, gz)
    [6:18]  joint_pos_rel     (12 joints, relative to HOME)
    [18:30] joint_vel_rel     (12 joints)
    [30:42] last_action       (12 joints)
    [42:45] twist command     (lin_vel_x, lin_vel_y, ang_vel_z)

Joint ordering (matches robot.xml):
    0: front_left_hip_roll    (axis +X)    3: front_right_hip_roll    (axis +X)
    1: front_left_thigh_pitch (axis +Y)    4: front_right_thigh_pitch (axis +Y)
    2: front_left_calf_pitch  (axis +Y)    5: front_right_calf_pitch  (axis +Y)
    6: rear_left_hip_roll     (axis +X)    9: rear_right_hip_roll     (axis +X)
    7: rear_left_thigh_pitch  (axis +Y)   10: rear_right_thigh_pitch  (axis +Y)
    8: rear_left_calf_pitch   (axis +Y)   11: rear_right_calf_pitch   (axis +Y)
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg


ROSPUG_SYMMETRY_CFG = {
    "use_data_augmentation": False,
    "use_mirror_loss": True,
    "mirror_loss_coeff": 0.5,
    "data_augmentation_func": "mjlab_microduck.rospug.tasks.symmetry.rospug_vel_symmetry",
}

# Swap FL(0,1,2) <-> FR(3,4,5) and RL(6,7,8) <-> RR(9,10,11).
_JOINT_PERM: list[int] = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]

# Under sagittal-plane (Y -> -Y) reflection:
#   hip_roll (axis +X) negates (-1.0); thigh_pitch & calf_pitch (axis +Y) keep sign (+1.0).
_JOINT_SIGN: list[float] = [
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
]

_OBS_PERM: list[int] = (
    [0, 1, 2]                           # base_ang_vel
    + [3, 4, 5]                         # projected_gravity
    + [6 + j for j in _JOINT_PERM]     # joint_pos
    + [18 + j for j in _JOINT_PERM]    # joint_vel
    + [30 + j for j in _JOINT_PERM]    # last_action
    + [42, 43, 44]                      # twist command
)

_OBS_SIGN: list[float] = (
    [-1.0, 1.0, -1.0]    # base_ang_vel: negate roll, yaw
    + [1.0, -1.0, 1.0]   # projected_gravity: negate gy
    + _JOINT_SIGN        # joint_pos
    + _JOINT_SIGN        # joint_vel
    + _JOINT_SIGN        # last_action
    + [1.0, -1.0, -1.0]  # twist: negate lin_vel_y, ang_vel_z
)

_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_tensors(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if device not in _cache:
        _cache[device] = (
            torch.tensor(_OBS_PERM, dtype=torch.long, device=device),
            torch.tensor(_OBS_SIGN, dtype=torch.float32, device=device),
            torch.tensor(_JOINT_PERM, dtype=torch.long, device=device),
            torch.tensor(_JOINT_SIGN, dtype=torch.float32, device=device),
        )
    return _cache[device]


def rospug_vel_symmetry(
    env,
    obs: TensorDict | None,
    actions: torch.Tensor | None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Bilateral left-right mirror function for rsl_rl PPO symmetry_cfg."""
    del env
    aug_obs: TensorDict | None = None
    aug_actions: torch.Tensor | None = None

    if obs is not None:
        actor_orig: torch.Tensor = obs["actor"]
        obs_perm, obs_sign, _, _ = _get_tensors(actor_orig.device)
        actor_sym = actor_orig[:, obs_perm] * obs_sign

        critic_orig: torch.Tensor = obs["critic"]
        critic_repeated = torch.cat([critic_orig, critic_orig], dim=0)

        aug_obs = TensorDict(
            {
                "actor": torch.cat([actor_orig, actor_sym], dim=0),
                "critic": critic_repeated,
            },
            batch_size=[actor_orig.shape[0] * 2],
            device=actor_orig.device,
        )

    if actions is not None:
        _, _, act_perm, act_sign = _get_tensors(actions.device)
        actions_sym = actions[:, act_perm] * act_sign
        aug_actions = torch.cat([actions, actions_sym], dim=0)

    return aug_obs, aug_actions


__all__ = ["PpoWithSymmetryCfg", "ROSPUG_SYMMETRY_CFG", "rospug_vel_symmetry"]
