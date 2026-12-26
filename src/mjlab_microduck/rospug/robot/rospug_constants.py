"""Robot and actuator configuration for the 12-DoF ROSPug quadruped.

Hardware baseline (Phase 1, pre-BAM):
  - Total mass: 2.60 kg (1.40 kg trunk + 4 x 0.30 kg legs)
  - Battery: 11.1 V (3S LiPo)
  - Actuators: 12x 25 kg*cm serial bus servos (~2.45 N*m stall, ±1.95 N*m RL cap)
  - Control latency: 2-6 physics steps (10-30 ms at 5 ms timestep) via XmlActuatorCfg
    built-in command delay buffer.

Once a single-servo pendulum testbench BAM calibration JSON is fitted, replace
``ROSPUG_BUS_SERVO_ACTUATOR`` with ``FrictionDRBamActuatorCfg(json_path=...)``
without changing any downstream task, observation, or export code.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg


_ROBOT_DIR: Path = Path(__file__).resolve().parent / "rospug" / "mujoco"
ROSPUG_ROBOT_XML: Path = _ROBOT_DIR / "robot.xml"
ROSPUG_SCENE_XML: Path = _ROBOT_DIR / "scene.xml"

assert ROSPUG_ROBOT_XML.exists(), f"ROSPug MJCF not found: {ROSPUG_ROBOT_XML}"

# Canonical 12-DoF joint order (matches robot.xml body tree & symmetry tables).
ROSPUG_JOINT_NAMES: tuple[str, ...] = (
    "front_left_hip_roll",
    "front_left_thigh_pitch",
    "front_left_calf_pitch",
    "front_right_hip_roll",
    "front_right_thigh_pitch",
    "front_right_calf_pitch",
    "rear_left_hip_roll",
    "rear_left_thigh_pitch",
    "rear_left_calf_pitch",
    "rear_right_hip_roll",
    "rear_right_thigh_pitch",
    "rear_right_calf_pitch",
)

ROSPUG_FOOT_SITE_NAMES: tuple[str, ...] = (
    "front_left_foot",
    "front_right_foot",
    "rear_left_foot",
    "rear_right_foot",
)

ROSPUG_FOOT_GEOM_NAMES: tuple[str, ...] = (
    "front_left_foot_collision",
    "front_right_foot_collision",
    "rear_left_foot_collision",
    "rear_right_foot_collision",
)

# Athletic Spot/Go2-style crouched standing pose (~0.162 m base height, 2.5 cm lower
# than straight-leg zero pose) so the legs sit vertically under the shoulders/hips
# with natural knee compliance and never need to splay outward like a spider.
ROSPUG_HOME_BASE_HEIGHT: float = 0.165

ROSPUG_HOME_JOINT_POS: dict[str, float] = {
    "front_left_hip_roll": 0.0,
    "front_left_thigh_pitch": 0.18,
    "front_left_calf_pitch": -0.36,
    "front_right_hip_roll": 0.0,
    "front_right_thigh_pitch": 0.18,
    "front_right_calf_pitch": -0.36,
    "rear_left_hip_roll": 0.0,
    "rear_left_thigh_pitch": 0.18,
    "rear_left_calf_pitch": -0.36,
    "rear_right_hip_roll": 0.0,
    "rear_right_thigh_pitch": 0.18,
    "rear_right_calf_pitch": -0.36,
}

ROSPUG_HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, ROSPUG_HOME_BASE_HEIGHT),
    joint_pos=ROSPUG_HOME_JOINT_POS,
    joint_vel={".*": 0.0},
)


def get_rospug_spec() -> mujoco.MjSpec:
    """Load the 12-DoF ROSPug MuJoCo specification."""
    return mujoco.MjSpec.from_file(str(ROSPUG_ROBOT_XML))


# Phase 1 serial bus servo actuator (pre-BAM):
# Uses the XML <position kp="18.0" kv="0.6" forcerange="-1.95 1.95"/> actuators
# together with mjlab 1.3.0's built-in delay buffer (2-6 x 5 ms = 10-30 ms).
ROSPUG_BUS_SERVO_ACTUATOR = XmlActuatorCfg(
    target_names_expr=(r"^(front|rear)_(left|right)_(hip_roll|thigh_pitch|calf_pitch)$",),
    delay_min_lag=2,
    delay_max_lag=6,
)

ROSPUG_COLLISIONS = CollisionCfg(
    geom_names_expr=(
        r"^(front|rear)_(left|right)_foot_collision$",
        r"^trunk_collision$",
        r"^(front|rear)_(left|right)_(hip|thigh|calf)_collision$",
    ),
    condim={
        r"^(front|rear)_(left|right)_foot_collision$": 3,
        r".*_collision$": 1,
    },
    priority={
        r"^(front|rear)_(left|right)_foot_collision$": 1,
    },
    friction={
        r"^(front|rear)_(left|right)_foot_collision$": (1.0,),
    },
)

ROSPUG_WALK_ROBOT_CFG = EntityCfg(
    spec_fn=get_rospug_spec,
    init_state=ROSPUG_HOME_FRAME,
    sort_actuators=True,
    collisions=(ROSPUG_COLLISIONS,),
    articulation=EntityArticulationInfoCfg(
        actuators=(ROSPUG_BUS_SERVO_ACTUATOR,),
        soft_joint_pos_limit_factor=0.9,
    ),
)
