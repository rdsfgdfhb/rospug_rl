"""ROSPug 12-DoF quadruped velocity tracking RL environment (Flat & Rough).

Tuned for a 2.6 kg, 11.1 V, 25 kg*cm serial bus servo quadruped without BAM
calibration yet (Phase 1):
  - 45-D actor observation (no head/body command slots)
  - Bilateral left-right symmetry mirror loss (FL <-> FR, RL <-> RR)
  - Wide serial-bus-servo domain randomization:
      * 2-6 physics steps (10-30 ms) command delay
      * joint friction (0.5x-1.8x), damping (0.6x-1.5x), armature (0.8x-1.2x)
      * actuator gain/voltage-sag proxy via mass & friction DR + encoder bias
      * foot-ground friction (0.4-1.5), trunk CoM shift, velocity pushes
  - Two-stage action-rate and standing-env curricula for smooth sim2real gaits
"""

from __future__ import annotations

from copy import deepcopy
import math

import torch
import mjlab.terrains as terrain_gen
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.rospug.robot.rospug_constants import (
    ROSPUG_FOOT_GEOM_NAMES,
    ROSPUG_FOOT_SITE_NAMES,
    ROSPUG_HOME_BASE_HEIGHT,
    ROSPUG_WALK_ROBOT_CFG,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import _soften_terrain_contacts
from .symmetry import PpoWithSymmetryCfg, ROSPUG_SYMMETRY_CFG


NUM_STEPS_PER_ENV = 24


def _height_above_feet(
    env,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Trunk vertical height above the lowest foot site (works on flat, stairs & slopes)."""
    asset = env.scene[asset_cfg.name]
    foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2].amin(dim=1)
    return asset.data.root_link_pos_w[:, 2] - foot_z


def base_height_gaussian(
    env,
    target_height: float,
    std: float = 0.025,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=ROSPUG_FOOT_SITE_NAMES),
) -> torch.Tensor:
    """Reward keeping the trunk near the nominal standing height above the local ground."""
    height = _height_above_feet(env, asset_cfg)
    return torch.exp(-torch.square((height - target_height) / std))


def base_collapsed(
    env,
    min_height: float = 0.145,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=ROSPUG_FOOT_SITE_NAMES),
) -> torch.Tensor:
    """Terminate if the robot collapses its legs / sits on its belly."""
    height = _height_above_feet(env, asset_cfg)
    return height < min_height


def diagonal_trot_gait(
    env,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    command_threshold: float = 0.02,
) -> torch.Tensor:
    """Encourage a natural bio-inspired diagonal trot when moving, and 4-foot stance when stopped.

    Foot contact order matches ROSPUG_FOOT_GEOM_NAMES: [FL(0), FR(1), RL(2), RR(3)].
    - Diagonal sync: FL matches RR and FR matches RL.
    - Diagonal anti-phase: (FL, RR) alternates with (FR, RL) so the dog trots instead of shuffling.
    """
    sensor = env.scene.sensors[sensor_name]
    contacts = (sensor.data.found > 0).reshape(env.num_envs, 4).float()
    fl, fr, rl, rr = contacts[:, 0], contacts[:, 1], contacts[:, 2], contacts[:, 3]

    diag_sync = 1.0 - 0.5 * ((fl - rr).abs() + (fr - rl).abs())
    diag_antiphase = 0.5 * ((fl - fr).abs() + (rl - rr).abs())
    trot_score = diag_sync * diag_antiphase
    stand_score = contacts.mean(dim=1)

    cmd = env.command_manager.get_command(command_name)
    moving = torch.linalg.vector_norm(cmd[:, :3], dim=1) > command_threshold
    return torch.where(moving, trot_score, stand_score)


def action_acceleration_l2(env) -> torch.Tensor:
    """Second-order action smoothness ||a_t - 2*a_{t-1} + a_{t-2}||^2 for fluid sine-like leg swings."""
    act = env.action_manager.action
    if not hasattr(env, "_rospug_prev_act_1"):
        env._rospug_prev_act_1 = act.clone()
        env._rospug_prev_act_2 = act.clone()
        return torch.zeros(env.num_envs, device=env.device)

    fresh = env.episode_length_buf <= 2
    acc = act - 2.0 * env._rospug_prev_act_1 + env._rospug_prev_act_2
    cost = torch.where(fresh, torch.zeros(env.num_envs, device=env.device), torch.sum(torch.square(acc), dim=1))
    env._rospug_prev_act_2 = torch.where(fresh[:, None], act, env._rospug_prev_act_1)
    env._rospug_prev_act_1 = act.clone()
    return cost


def hip_roll_straight_l2(
    env,
    command_name: str = "twist",
    lateral_threshold: float = 0.05,
    strafe_scale: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(r".*hip_roll$",)),
) -> torch.Tensor:
    """Keep all 4 legs sleek and vertical under the body (eliminates spider/bow-legged splay).

    Full L2 penalty on hip_roll deviation when standing, walking straight, or turning;
    relaxed to ``strafe_scale`` only when a lateral strafing command (|vy| > threshold) is active.
    """
    asset = env.scene[asset_cfg.name]
    hip_q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    hip_l2 = torch.sum(torch.square(hip_q), dim=1)
    cmd = env.command_manager.get_command(command_name)
    strafing = cmd[:, 1].abs() > lateral_threshold
    scale = torch.where(strafing, torch.full_like(hip_l2, strafe_scale), torch.ones_like(hip_l2))
    return hip_l2 * scale

ROSPUG_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    # Sized for 12 GB Colab host RAM (~12x fewer geoms than 10x20x8m) while
    # keeping all 4 terrain types and 6 progressive difficulty curriculum rows.
    size=(6.0, 6.0),
    border_width=10.0,
    num_rows=6,
    num_cols=8,
    sub_terrains={
        "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.25),
        "pyramid_stairs": terrain_gen.BoxPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.0, 0.025),  # up to 2.5 cm for ~19 cm standing height
            step_width=0.22,
            platform_width=1.6,
            border_width=0.8,
        ),
        "random_grid": terrain_gen.BoxRandomGridTerrainCfg(
            proportion=0.30,
            grid_width=0.55,  # 10x10 = 100 boxes/patch (5.5m + 0.5m border = 6.0m)
            grid_height_range=(0.0, 0.018),  # up to 1.8 cm uneven cobblestones
            platform_width=1.4,
        ),
        "pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.20,
            slope_range=(0.03, 0.14),
            platform_width=1.6,
            vertical_scale=0.002,
        ),
    },
    add_lights=False,
)


def make_rospug_velocity_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create the 12-DoF ROSPug velocity tracking environment configuration."""

    std_standing = {
        r".*hip_roll.*": 0.05,
        r".*thigh_pitch.*": 0.12,
        r".*calf_pitch.*": 0.12,
    }
    std_walking = {
        r".*hip_roll.*": 0.10,
        r".*thigh_pitch.*": 0.45,
        r".*calf_pitch.*": 0.50,
    }

    site_names = list(ROSPUG_FOOT_SITE_NAMES)
    foot_geom_pattern = r"^(" + "|".join(ROSPUG_FOOT_GEOM_NAMES) + r")$"

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=foot_geom_pattern,
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    foot_height_scan_cfg = TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in site_names),
        pattern=RingPatternCfg.single_ring(radius=0.03, num_samples=2),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )

    cfg = make_velocity_env_cfg()

    # Scene & robot
    cfg.scene.entities = {"robot": deepcopy(ROSPUG_WALK_ROBOT_CFG)}
    cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg, foot_height_scan_cfg)
    cfg.scene.num_envs = 1 if play else 4096
    cfg.sim.mujoco.timestep = 0.005
    cfg.decimation = 4  # 50 Hz policy control (4 x 5 ms)
    cfg.viewer.body_name = "base_link"

    # Action scaling: 0.35 rad per unit action keeps leg swings compact and prevents hyperextension
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 0.35

    # === REWARDS (Graceful Spot/Go2-style vertical-leg diagonal trot) ===
    cfg.rewards["pose"].params["std_standing"] = std_standing
    cfg.rewards["pose"].params["std_walking"] = std_walking
    cfg.rewards["pose"].params["std_running"] = std_walking
    cfg.rewards["pose"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r".*",))
    cfg.rewards["pose"].params["walking_threshold"] = 0.02
    cfg.rewards["pose"].weight = 1.0

    # Keep all 4 hips sleek and vertical (no spider/crab splay) during straight & turning gaits
    cfg.rewards["hip_roll_straight"] = RewardTermCfg(
        func=hip_roll_straight_l2,
        weight=-2.5,
        params={
            "command_name": "twist",
            "lateral_threshold": 0.05,
            "strafe_scale": 0.2,
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*hip_roll$",)),
        },
    )

    # Allow subtle natural 3-5 deg weight-shift sway (fell_over=35 deg still blocks wheelies)
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("base_link",)
    cfg.rewards["upright"].weight = 1.8
    cfg.rewards["upright"].params["std"] = 0.28

    # Athletic crouched height (~0.163 m): lower CoM, springy knees, zero need to splay hips
    cfg.rewards["base_height"] = RewardTermCfg(
        func=base_height_gaussian,
        weight=1.2,
        params={
            "target_height": 0.163,
            "std": 0.025,
            "asset_cfg": SceneEntityCfg("robot", site_names=ROSPUG_FOOT_SITE_NAMES),
        },
    )

    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02

    for reward_name in ("foot_clearance", "foot_slip"):
        cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names

    # Stronger slip penalty eliminates stiff shuffling/ice-skating
    cfg.rewards["foot_slip"].weight = -0.50
    cfg.rewards["foot_slip"].params["command_threshold"] = 0.02

    cfg.rewards.pop("soft_landing", None)

    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )

    # Diagonal trot rhythm + crisp stride air-time window (0.14-0.26 s)
    cfg.rewards["diagonal_trot"] = RewardTermCfg(
        func=diagonal_trot_gait,
        weight=1.2,
        params={
            "sensor_name": feet_ground_cfg.name,
            "command_name": "twist",
            "command_threshold": 0.02,
        },
    )
    cfg.rewards["air_time"].weight = 1.0
    cfg.rewards["air_time"].params["command_threshold"] = 0.02
    cfg.rewards["air_time"].params["threshold_min"] = 0.14
    cfg.rewards["air_time"].params["threshold_max"] = 0.26

    # Tighter velocity tracking band so cmd=0.4 walks smoothly at ~0.4 m/s rather than rushing
    cfg.rewards["track_linear_velocity"].weight = 4.0
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.08)
    cfg.rewards["track_angular_velocity"].weight = 2.0
    cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.20)

    # Multi-order smoothness + energy efficiency for natural sine-like arcs & bus-servo longevity
    cfg.rewards["action_rate_l2"].weight = -0.03
    cfg.rewards["action_acc_l2"] = RewardTermCfg(
        func=action_acceleration_l2,
        weight=-0.02,
        params={},
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
        func=microduck_mdp.joint_torques_l2,
        weight=-0.01,
        params={},
    )
    cfg.rewards["joint_acc_l2"] = RewardTermCfg(
        func=microduck_mdp.joint_accelerations_l2,
        weight=-2.5e-7,
        params={},
    )

    # Sleek, neat paw lift (~3.5 cm) proportional to 16.3 cm athletic stance height
    cfg.rewards["foot_clearance"].params["command_threshold"] = 0.02
    cfg.rewards["foot_clearance"].params["target_height"] = 0.035

    cfg.rewards["foot_swing_height"].params["command_threshold"] = 0.02
    cfg.rewards["foot_swing_height"].params["target_height"] = 0.035

    # === TERMINATIONS ===
    # Terminate if the robot tilts past 35 deg (45 deg on rough slopes/stairs) OR collapses
    if "fell_over" in cfg.terminations:
        cfg.terminations["fell_over"].params["limit_angle"] = math.radians(45.0 if rough else 35.0)
    cfg.terminations["base_collapsed"] = TerminationTermCfg(
        func=base_collapsed,
        params={
            "min_height": 0.115 if rough else 0.120,
            "asset_cfg": SceneEntityCfg("robot", site_names=ROSPUG_FOOT_SITE_NAMES),
        },
    )

    # === EVENTS & DOMAIN RANDOMIZATION (Serial Bus Servo Focus) ===
    if "reset_base" in cfg.events:
        cfg.events["reset_base"].params["pose_range"]["z"] = (
            ROSPUG_HOME_BASE_HEIGHT - 0.005,
            ROSPUG_HOME_BASE_HEIGHT + 0.010,
        )

    if "foot_friction" in cfg.events:
        cfg.events["foot_friction"].params["asset_cfg"].geom_names = ROSPUG_FOOT_GEOM_NAMES
        cfg.events["foot_friction"].params["ranges"] = (0.4, 1.5)

    # Wide friction/damping/armature DR to bridge the pre-BAM gap for 25 kg*cm bus servos
    cfg.events["randomize_joint_friction"] = EventTermCfg(
        func=dr.dof_frictionloss,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
            "operation": "scale",
            "ranges": (0.5, 1.8),
        },
    )
    cfg.events["randomize_joint_damping"] = EventTermCfg(
        func=dr.dof_damping,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
            "operation": "scale",
            "ranges": (0.6, 1.5),
        },
    )
    cfg.events["randomize_armature"] = EventTermCfg(
        func=dr.joint_armature,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
            "operation": "scale",
            "ranges": (0.8, 1.2),
        },
    )
    cfg.events["randomize_mass_inertia"] = EventTermCfg(
        func=dr.pseudo_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
            "alpha_range": (math.log(0.85) / 2.0, math.log(1.15) / 2.0),
        },
    )
    cfg.events["randomize_com"] = EventTermCfg(
        func=dr.body_ipos,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
            "operation": "add",
            "ranges": (-0.015, 0.015),
        },
    )
    cfg.events["push_robot"] = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={
            "velocity_range": {
                "x": (-0.35, 0.35),
                "y": (-0.25, 0.25),
            },
        },
    )

    # === OBSERVATIONS (45-D Actor, Privileged Critic) ===
    del cfg.observations["actor"].terms["base_lin_vel"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel,
        scale=1.0,
    )

    for _term, _safe in (
        ("foot_contact_forces", microduck_mdp.foot_contact_forces_safe),
        ("foot_height", microduck_mdp.foot_height_safe),
        ("foot_air_time", microduck_mdp.foot_air_time_safe),
    ):
        if _term in cfg.observations["critic"].terms:
            cfg.observations["critic"].terms[_term].func = _safe

    # Realistic serial-bus-servo + IMU observation noise & latency
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )
    cfg.observations["actor"].terms["projected_gravity"] = deepcopy(
        cfg.observations["actor"].terms["projected_gravity"]
    )
    cfg.observations["actor"].terms["joint_pos"] = deepcopy(
        cfg.observations["actor"].terms["joint_pos"]
    )
    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )

    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.06, n_max=0.06)
    cfg.observations["actor"].terms["projected_gravity"].noise = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.015, n_max=0.015)
    # Larger joint_vel noise + 1-step lag because serial bus servos often compute velocity via finite diff
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.50, n_max=0.50)
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64

    cfg.observations["actor"].terms["projected_gravity"].delay_min_lag = 0
    cfg.observations["actor"].terms["projected_gravity"].delay_max_lag = 1
    cfg.observations["actor"].terms["projected_gravity"].delay_update_period = 64

    # IMU mounting-angle DR (±5 deg)
    cfg.observations["actor"].terms["base_ang_vel"].func = microduck_mdp.base_ang_vel_imu_misaligned
    cfg.observations["actor"].terms["base_ang_vel"].params = {"max_angle_deg": 5.0}
    cfg.observations["actor"].terms["projected_gravity"].func = microduck_mdp.projected_gravity_imu_misaligned
    cfg.observations["actor"].terms["projected_gravity"].params = {"max_angle_deg": 5.0}

    # Encoder zero-offset bias DR (±1.2 deg)
    if "encoder_bias" in cfg.events:
        cfg.events["encoder_bias"].params["bias_range"] = (-0.02, 0.02)
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False

    # === COMMANDS ===
    command: UniformVelocityCommandCfg = deepcopy(cfg.commands["twist"])
    cfg.commands["twist"] = command
    command.rel_standing_envs = 0.05
    command.rel_heading_envs = 0.0
    # Modest, hardware-safe velocity ranges for a 2.6 kg bus-servo quadruped
    command.ranges.lin_vel_x = (-0.5, 0.6)
    command.ranges.lin_vel_y = (-0.3, 0.3)
    command.ranges.ang_vel_z = (-1.2, 1.2)
    command.viz.z_offset = 0.5
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))
    cfg.commands["twist"].rel_turn_in_place_envs = 0.15

    # === TERRAIN ===
    if not rough:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
        cfg.curriculum.pop("terrain_levels", None)
    else:
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = deepcopy(ROSPUG_ROUGH_TERRAINS_CFG)
        cfg.scene.spec_fn = _soften_terrain_contacts
        cfg.sim.nconmax = 200
        cfg.sim.mujoco.iterations = 30
        cfg.sim.mujoco.ls_iterations = 50
        if play:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5

    # === CURRICULUM ===
    cfg.curriculum.pop("command_vel", None)
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.03},
                {"step": 500 * NUM_STEPS_PER_ENV, "weight": -0.08},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -0.15},
                {"step": 3000 * NUM_STEPS_PER_ENV, "weight": -0.25},
                {"step": 5000 * NUM_STEPS_PER_ENV, "weight": -0.35},
            ],
        },
    )
    cfg.curriculum["action_acc_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_acc_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.02},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.06},
                {"step": 2500 * NUM_STEPS_PER_ENV, "weight": -0.12},
            ],
        },
    )
    cfg.curriculum["standing_envs"] = CurriculumTermCfg(
        func=microduck_mdp.standing_envs_curriculum,
        params={
            "command_name": "twist",
            "standing_stages": [
                {"step": 0, "rel_standing_envs": 0.05},
                {"step": 500 * NUM_STEPS_PER_ENV, "rel_standing_envs": 0.10},
                {"step": 1500 * NUM_STEPS_PER_ENV, "rel_standing_envs": 0.20},
            ],
        },
    )

    if play:
        cfg.events.pop("push_robot", None)
        cfg.observations["actor"].enable_corruption = False

    cfg.seed = 42
    return cfg


RospugRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(256, 128, 64),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=deepcopy(ROSPUG_SYMMETRY_CFG),
    ),
    logger="tensorboard",
    upload_model=False,
    experiment_name="rospug_velocity",
    run_name="rospug_12dof",
    save_interval=250,
    num_steps_per_env=NUM_STEPS_PER_ENV,
    max_iterations=6_000,
    seed=42,
)
