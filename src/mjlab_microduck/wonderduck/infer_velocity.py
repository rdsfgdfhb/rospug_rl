"""Replay a WonderDuck ONNX policy in the original browser simulator."""

import argparse
import math
from pathlib import Path
import time

import mujoco
import numpy as np
import onnxruntime as ort

from .actuator.servo_controller import ServoController
from .cpu_actuator import load_wonderduck_model
from .fitted_control import policy_calibration
from .head_commands import HeadPoseCommand, HeadTargetGeometry, head_controls
from .inference_adapter import IdentifiedInferenceAdapter
from .position_targets import quantize_position_targets
from .robot.contact_profiles import CONTACT_PROFILES, apply_contact_profile, policy_contact_profile
from .robot.gear_play import add_gear_play
from .robot.resources import BAM_CALIBRATION_SHA256, BAM_DEFAULT_KP_FW, ROBOT_DIRECTORY
from .simulation_force import ForceCommand, ForcePulse, GrabCommand, GrabSpring
from .web_viewer import (
    REPLAY_DISPLAY_DIR, MotionCommand, MotionLimitsCommand, SimulationSpeedCommand, WebViewerServer,
)


PHYSICS_DT = .005
CONTROL_DT = .02
VIEWER_SYNC_HZ = 60.
VELOCITY_COMMAND_ALPHA = .2
DIRECTIONS = {"up": (0, 1), "down": (0, -1), "left": (1, 1), "right": (1, -1),
              "a": (2, 1), "e": (2, -1)}
RELEASE_AXES = {"x": 0, "y": 1, "yaw": 2}
HEAD_KEYS = {"z": (0, 1), "s": (0, -1), "up": (1, 1), "down": (1, -1),
             "left": (2, 1), "right": (2, -1), "a": (3, 1), "e": (3, -1)}
BODY_KEYS = {"up": (2, 1), "down": (2, -1), "left": (4, 1), "right": (4, -1),
             "a": (3, 1), "e": (3, -1)}
TASK_NAMES = {
    "velocity": "Velocity", "stand": "Stand", "velstand": "VelStand",
    "sitstand": "SitStand", "ground-pick": "GroundPick",
    "ball-kick-left": "Left BallKick", "ball-kick-right": "Right BallKick",
}
TASK_KEYS = {"sitstand": "y", "ground-pick": "g", "ball-kick-left": "k", "ball-kick-right": "l"}
BALL_XML = Path(__file__).resolve().parents[1] / "robot/microduck/ball.xml"
GROUND_PICK_PERIOD = 4.0


def build_model(args, calibration, foot):
    """Compile the active branch scene with its calibrated torque actuator."""
    motor = load_wonderduck_model(args.kp_fw, args.vin, None)
    spec = mujoco.MjSpec.from_file(str(args.robot_dir / "mujoco/scene_visual.xml"))
    apply_contact_profile(spec, wonderduck=True, profile=args.collision_profile)
    if foot:
        ball = mujoco.MjSpec.from_file(str(BALL_XML))
        ball.body("ball").pos = (.09, .042 if foot == "left" else -.042, .035)
        spec.attach(ball, prefix="", frame=spec.worldbody.add_frame())
    # The browser keeps its own colored meshes and animates them from qpos.
    appearance = [geom for geom in spec.geoms
                  if geom.group == 2 and geom.contype == geom.conaffinity == 0
                  and geom.density == 0 and geom.type == mujoco.mjtGeom.mjGEOM_MESH]
    appearance_meshes = {geom.meshname for geom in appearance}
    for geom in appearance:
        spec.delete(geom)
    physics_meshes = {geom.meshname for geom in spec.geoms}
    for name in appearance_meshes - physics_meshes:
        spec.delete(spec.mesh(name))
    force_limit = motor.actuator.vin * motor.kt.value / motor.R.value
    names = []
    for actuator in spec.actuators:
        joint = spec.joint(actuator.target)
        if joint.name.startswith("passive_"):
            continue
        names.append(actuator.name)
        actuator.set_to_motor()
        actuator.forcelimited = True
        actuator.forcerange = (-force_limit, force_limit)
        actuator.ctrllimited = False
        actuator.gear = [1., 0., 0., 0., 0., 0.]
        joint.damping = np.zeros((3, 1))
        joint.frictionloss = 0.
        joint.solref_friction = (-5.e4, -2.e2)
        joint.solimp_friction = (.99, .9999, .001, .5, 2.)
    if calibration and "gear_play" in calibration:
        for joint in spec.joints:
            if joint.name in names:
                joint.armature = motor.actuator.get_extra_inertia()
        add_gear_play(spec, calibration["gear_play"]["total_deg"])
    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    data = mujoco.MjData(model)
    controller = ServoController(motor, names, model, data,
                                 vin_drop_gain=args.vin_drop_gain, vin_min=None)
    return model, data, controller


def load_session(path, foot=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    if foot:
        from .tasks.kick_policy import KickPolicySession

        declared_foot = session.get_modelmeta().custom_metadata_map.get("kicking_foot")
        if declared_foot is not None and declared_foot != foot:
            raise ValueError(f"The exported kicking foot is {declared_foot}, but the task uses {foot}")
        return KickPolicySession(session)
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].shape != [1, 61] or inputs[0].type != "tensor(float)":
        raise ValueError("Expected one float32 ONNX input of shape [1, 61]")
    if len(outputs) != 1 or outputs[0].shape != [1, 14] or outputs[0].type != "tensor(float)":
        raise ValueError("Expected one float32 ONNX output of shape [1, 14]")
    return session


def select_delay(args, calibration):
    if args.delay is None:
        return calibration["delay_steps"] if calibration else (0, 0)
    if not args.delay:
        return (1, 2)
    if len(args.delay) == 1:
        return (args.delay[0], args.delay[0])
    if len(args.delay) == 2:
        return tuple(args.delay)
    raise ValueError("--delay accepts up to two physics-step counts")


class RealtimeSimulationClock:
    """Pace physics at its substep rate and publish viewer state independently."""

    def __init__(self, physics_dt, viewer_hz=VIEWER_SYNC_HZ,
                 clock=time.perf_counter, sleep=time.sleep):
        if physics_dt <= 0 or viewer_hz <= 0:
            raise ValueError("Physics timestep and viewer frequency must be positive")
        self.physics_dt = physics_dt
        self.viewer_dt = 1.0 / viewer_hz
        self.speed = 1.0
        self._clock = clock
        self._sleep = sleep
        self._physics_deadline = None
        self._viewer_deadline = None

    def reset(self):
        now = self._clock()
        self._physics_deadline = now
        self._viewer_deadline = now + self.viewer_dt

    def set_speed(self, speed):
        if (type(speed) not in (int, float)
                or speed not in tuple(step / 20 for step in range(1, 21))):
            raise ValueError("Unsupported simulation speed")
        self.speed = speed
        self._physics_deadline = self._clock()

    def wait_for_physics_step(self):
        if self._physics_deadline is None:
            self.reset()
        interval = self.physics_dt / self.speed
        self._physics_deadline += interval
        remaining = self._physics_deadline - self._clock()
        if remaining > 0:
            self._sleep(remaining)
        elif remaining < -4 * interval:
            # Do not accumulate an unbounded catch-up burst after a window stall.
            self._physics_deadline = self._clock()

    def viewer_sync_due(self):
        if self._viewer_deadline is None:
            self.reset()
        now = self._clock()
        if now < self._viewer_deadline:
            return False
        missed = math.floor((now - self._viewer_deadline) / self.viewer_dt) + 1
        self._viewer_deadline += missed * self.viewer_dt
        return True


class VelocitySimulation:
    def __init__(self, args):
        self.task = args.task
        self.accepts_velocity = self.task in ("velocity", "velstand")
        self.recovery_poses = self.task in ("stand", "velstand")
        self.policy_name = TASK_NAMES[self.task]
        self.task_key = TASK_KEYS.get(self.task)
        self.foot = {"ball-kick-left": "left", "ball-kick-right": "right"}.get(self.task)
        path = args.model
        self.session = load_session(path, self.foot)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        calibration = policy_calibration(path)
        if args.collision_profile is None:
            default_profile = {"velocity": "walk", "velstand": "full"}.get(self.task, "ground")
            args.collision_profile = metadata.get("collision_profile", default_profile)
        if args.kp_fw is None:
            args.kp_fw = calibration["firmware"]["kp"] if calibration else BAM_DEFAULT_KP_FW
        if calibration and args.kp_fw != calibration["firmware"]["kp"]:
            raise ValueError("The requested P gain differs from the exported calibration")
        # The old viewer permits replay across mechanical revisions using the
        # public fit. The export determines the delay and zero convention.
        self.model, self.data, self.motor = build_model(args, calibration, self.foot)
        self.home_id = self.model.key("home").id
        self.home = self.model.key_ctrl[self.home_id].astype(np.float32)
        self.adapter = IdentifiedInferenceAdapter(
            self.model, self.data, self.home, *select_delay(args, calibration),
        )
        self.adapter.validate_policy(self.session, self.policy_name)
        self.action_scale = float(metadata.get("action_scale", "1")) if args.action_scale is None else args.action_scale
        self.output_alpha = float(metadata.get("output_lowpass_alpha", "1"))
        self.clip_targets = metadata.get("absolute_position_target_bounds") == "public_hard_limits"
        self.quantize_targets = metadata.get("position_target_quantization") == "encoder_counts"
        if self.quantize_targets and (not self.clip_targets or self.output_alpha != 1.):
            raise ValueError("Encoder-count targets require public limits and unfiltered outputs")
        if not math.isfinite(self.action_scale) or not 0 < self.output_alpha <= 1:
            raise ValueError("Invalid ONNX action scale or output filter")
        self.target_bounds = self.model.jnt_range[self.model.actuator_trnid[:, 0]]
        self.trunk = self.model.body("trunk_base").id
        root = self.model.joint("root_freejoint").id
        self.root_dof = int(self.model.jnt_dofadr[root])
        self.root_qpos = int(self.model.jnt_qposadr[root])
        self.force = ForcePulse(self.model, self.data)
        self.grab = GrabSpring(self.model, self.data)
        self.head_controls = head_controls(
            self.model, self.adapter.joint_names, self.adapter.home, task=self.policy_name.lower(),
        )
        self.head_indices = [self.adapter.joint_names.index(axis["name"]) for axis in self.head_controls]
        self.head_home = np.array([axis["home_deg"] for axis in self.head_controls])
        self.head_geometry = HeadTargetGeometry(self.model)
        self.head_offset = np.zeros(4, dtype=np.float32)
        self.body_command = np.zeros(6, dtype=np.float32)
        self.target_velocity = np.zeros(3, dtype=np.float32)
        self.velocity = np.zeros(3, dtype=np.float32)
        self.last_action = np.zeros(14, dtype=np.float32)
        self.initial_velocity = (args.lin_vel_x, args.lin_vel_y, args.ang_vel_z)
        self.set_limits(args.velocity_limits)
        self.paused = False
        self.reset_count = 0
        self.reset()

    @property
    def motion_limits(self):
        return tuple((-value, value) for value in self.limits.tolist())

    def set_limits(self, limits):
        self.limits = np.asarray(limits, dtype=np.float32) if self.accepts_velocity else np.zeros(3, dtype=np.float32)
        self.set_velocity(self.target_velocity)

    def set_velocity(self, velocity):
        self.target_velocity[:] = np.clip(velocity, -self.limits, self.limits)

    def reset(self, pose="home"):
        self.force.clear()
        self.grab.clear()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_id)
        if self.foot:
            ball_qpos = int(self.model.joint("ball_free").qposadr[0])
            ball_pose = slice(ball_qpos, ball_qpos + 7)
            self.data.qpos[ball_pose] = self.model.qpos0[ball_pose]
            self.session.reset()
        if pose != "home":
            self.place_on_floor(pose)
        self.motor.reset(self.data.qpos)
        self.adapter.reset(self.home)
        self.last_action.fill(0.)
        self.velocity.fill(0.)
        self.sitting = False
        self.pick_started_at = None
        self.kick_started = False
        self.set_velocity(self.initial_velocity)
        self.head_offset.fill(0.)
        self.body_command.fill(0.)
        self.head_mode = self.body_mode = False
        self.head_warning = ""
        self.enabled = True
        mujoco.mj_forward(self.model, self.data)
        self.reset_pose = pose
        self.reset_count += 1

    def place_on_floor(self, pose):
        """Lower the rotated HOME pose to the lowest ground-contact vertex."""
        half = math.sqrt(.5)
        rotation = {
            "face_down": (half, 0., half, 0.),
            "face_up": (half, 0., -half, 0.),
            "left_side": (half, -half, 0., 0.),
            "right_side": (half, half, 0., 0.),
        }
        root = self.root_qpos
        self.data.qpos[root + 3:root + 7] = rotation[pose]
        mujoco.mj_forward(self.model, self.data)
        bottoms = []
        for index in range(self.model.ngeom):
            contact_bits = self.model.geom_contype[index] | self.model.geom_conaffinity[index]
            if self.model.geom_type[index] != mujoco.mjtGeom.mjGEOM_MESH or not contact_bits & 1:
                continue
            mesh = self.model.mesh(int(self.model.geom_dataid[index]))
            start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
            world_up = self.data.geom_xmat[index].reshape(3, 3)[2]
            vertices = self.model.mesh_vert[start:start + count]
            bottoms.append(self.data.geom_xpos[index, 2] + (vertices @ world_up).min())
        self.data.qpos[root + 2] += .001 - min(bottoms)

    def set_head_pose(self, command):
        command.validate(self.head_controls)
        target = np.asarray(command.angles_deg)
        self.head_offset[:] = np.deg2rad(target - self.head_home)
        penetration = self.head_geometry.penetration(np.deg2rad(target))
        self.head_warning = (f"头部目标与躯干相交约 {penetration * 1000:.1f} mm"
                             if penetration > 0 else "")

    def key(self, key):
        if key == "reset":
            self.reset()
        elif self.recovery_poses and key.startswith("reset_pose_"):
            self.reset(key.removeprefix("reset_pose_"))
        elif key == self.task_key:
            if self.enabled and not self.paused:
                self.trigger_task()
        elif key == "clear_motion":
            self.set_velocity((0., 0., 0.))
        elif key == " ":
            if self.head_mode:
                self.set_head_pose(HeadPoseCommand(tuple(self.head_home.tolist())))
            elif self.body_mode:
                self.body_command.fill(0.)
            else:
                self.set_velocity((0., 0., 0.))
        elif key == "t":
            self.enabled = not self.enabled
        elif key == "h":
            self.head_mode = not self.head_mode
            self.body_mode = False
        elif key == "b":
            self.body_mode = not self.body_mode
            self.head_mode = False
        elif key.startswith("motion_release_"):
            if not (self.head_mode or self.body_mode):
                self.target_velocity[RELEASE_AXES[key.removeprefix("motion_release_")]] = 0.
        elif self.head_mode and (direction := key.removeprefix("motion_hold_")) in HEAD_KEYS:
            axis, sign = HEAD_KEYS[direction]
            target = self.head_home + np.rad2deg(self.head_offset)
            bounds = self.head_controls[axis]
            target[axis] = np.clip(target[axis] + sign * 5., bounds["min_deg"], bounds["max_deg"])
            for index, control in enumerate(self.head_controls):
                target[index] = np.clip(target[index], control["min_deg"], control["max_deg"])
            self.set_head_pose(HeadPoseCommand(tuple(target.tolist())))
        elif self.body_mode and (direction := key.removeprefix("motion_hold_")) in BODY_KEYS:
            axis, sign = BODY_KEYS[direction]
            step, limit = (.01, .03) if axis == 2 else (math.radians(10.), math.radians(30.))
            self.body_command[axis] = np.clip(self.body_command[axis] + sign * step, -limit, limit)
        elif not self.head_mode and not self.body_mode:
            direction = key.removeprefix("motion_hold_")
            if direction in DIRECTIONS:
                axis, sign = DIRECTIONS[direction]
                if key != direction:
                    self.target_velocity[axis] = sign * self.limits[axis]
                else:
                    step = (.05, .05, .3)[axis]
                    self.target_velocity[axis] = np.clip(
                        self.target_velocity[axis] + sign * step, -self.limits[axis], self.limits[axis])

    def trigger_task(self):
        if self.foot:
            self.reset()
            self.kick_started = True
        elif self.task == "sitstand":
            self.sitting = not self.sitting
        elif self.task == "ground-pick" and self.pick_started_at is None:
            self.pick_started_at = self.data.time

    def command(self, command, viewer, clock):
        if isinstance(command, MotionCommand):
            self.set_velocity((command.vx, command.vy, command.yaw_rate))
        elif isinstance(command, MotionLimitsCommand):
            self.set_limits(command.limits)
            viewer.set_motion_limits(self.motion_limits)
        elif isinstance(command, HeadPoseCommand):
            self.set_head_pose(command)
        elif isinstance(command, ForceCommand):
            self.force.start(command)
        elif isinstance(command, GrabCommand):
            if command.active:
                self.grab.update(command.target_world_m)
            else:
                self.grab.clear()
        elif isinstance(command, SimulationSpeedCommand):
            clock.set_speed(command.speed)
        elif command == "pause":
            self.paused = not self.paused
            clock.reset()
        else:
            self.key(command)

    def task_twist(self):
        if self.task == "sitstand":
            return (float(self.sitting), 0., 0.)
        if self.task == "ground-pick":
            elapsed = 0. if self.pick_started_at is None else self.data.time - self.pick_started_at
            angle = 2. * math.pi * elapsed / GROUND_PICK_PERIOD
            return (math.cos(angle), math.sin(angle), 0.)
        return self.velocity

    def observations(self):
        gravity = -self.data.xmat[self.trunk].reshape(3, 3)[2]
        return np.concatenate((
            self.adapter.body_gyro(), gravity, self.adapter.joint_positions(),
            self.adapter.joint_velocities(), self.last_action, self.task_twist(),
            self.adapter.head_command(self.head_offset), self.body_command,
        ), dtype=np.float32)[None]

    def control_step(self):
        # Direct Velocity deployment keeps the command EMA and uses no
        # minimum-duration pulse, matching the original infer_velocity.py.
        self.velocity += VELOCITY_COMMAND_ALPHA * (self.target_velocity - self.velocity)
        if self.pick_started_at is not None and self.data.time - self.pick_started_at >= GROUND_PICK_PERIOD:
            self.pick_started_at = None
        mujoco.mj_forward(self.model, self.data)
        self.adapter.sample_observations()
        if self.enabled and (not self.foot or self.kick_started):
            obs = self.observations()
            if self.foot:
                action = self.session.act(obs[0])
            else:
                action = self.session.run([self.output_name], {self.input_name: obs})[0][0]
            if not np.isfinite(action).all():
                raise RuntimeError(f"{self.policy_name} ONNX returned non-finite actions")
            self.last_action[:] = action
            targets = self.adapter.action_targets(action, self.action_scale, output_lowpass_alpha=self.output_alpha)
            if self.clip_targets:
                targets = np.clip(targets, *self.target_bounds.T)
            if self.quantize_targets:
                targets = quantize_position_targets(targets.astype(np.float64), floor=np.floor, clamp=np.clip)
            self.adapter.queue_targets(targets)

    def physics_step(self):
        self.force.apply()
        self.grab.apply()
        self.motor.q_target[:] = self.adapter.next_targets()
        self.motor.update()
        mujoco.mj_step(self.model, self.data)

    def status(self, clock):
        trunk = self.data.body(self.trunk)
        w, x, y, z = trunk.xquat
        rotation = trunk.xmat.reshape(3, 3)
        vx, vy, _ = rotation.T @ self.data.qvel[self.root_dof:self.root_dof + 3]
        gyro = self.adapter.body_gyro()
        rpy = [math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
               math.asin(np.clip(2 * (w*y - z*x), -1., 1.)),
               math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))]
        status = {
            "policy": self.policy_name, "enabled": self.enabled, "simulation_paused": self.paused,
            "reset_pose": self.reset_pose if self.recovery_poses else None, "reset_count": self.reset_count,
            "simulation_speed": clock.speed, "command": list(map(float, self.task_twist())),
            "motion_limits": self.motion_limits, "body_velocity": [float(vx), float(vy), float(gyro[2])],
            "trunk_height_mm": float(trunk.xpos[2] * 1000.), "rpy_deg": np.rad2deg(rpy).tolist(),
            "imu_angular_velocity": gyro.tolist(), "projected_gravity": (-rotation[2]).tolist(),
            "force": self.force.status(),
            "head_pose": {
                "enabled": self.enabled, "targets_deg": (self.head_home + np.rad2deg(self.head_offset)).tolist(),
                "actual_deg": np.rad2deg(self.adapter.encoder_positions()[self.head_indices]).tolist(),
                "warning": self.head_warning, "message": "",
            },
        }
        if self.foot:
            status["kicks"] = {self.foot: {"loaded": True, "ready": self.enabled and not self.paused}}
        return status


def parse_args(argv=None, *, replay=False):
    parser = argparse.ArgumentParser(description=__doc__)
    if replay:
        parser.add_argument("task", choices=TASK_NAMES, help="Task used to train the policy")
        parser.add_argument("model", type=Path, help="Trained ONNX policy")
    else:
        policy = parser.add_mutually_exclusive_group(required=True)
        policy.add_argument("--walking", type=Path, help="Velocity or VelStand policy ONNX file")
        policy.add_argument("--standing", type=Path, help="Stand policy ONNX file")
        parser.add_argument("--web", action="store_true", help="Use the browser viewer (default)")
        parser.add_argument("--new-cmd-obs", action="store_true", help="Use 61-D observations (default)")
        parser.add_argument("--bam-profile", choices=("identified",), default="identified")
    parser.add_argument("--host", "--web-host", dest="web_host", default="0.0.0.0",
                        help="Browser server listen address (default: %(default)s)")
    parser.add_argument("--port", "--web-port", dest="web_port", type=int, default=8765,
                        help="Browser server port (default: %(default)s)")
    parser.add_argument("--robot-dir", type=Path, default=ROBOT_DIRECTORY,
                        help="Robot asset directory containing matching mujoco/ and display/ files")
    parser.add_argument("--collision-profile", choices=CONTACT_PROFILES)
    parser.add_argument("--kp-fw", type=float, help="Override the exported or default firmware P gain")
    parser.add_argument("--vin", type=float, default=7.7)
    parser.add_argument("--vin-drop-gain", type=float, default=0.)
    parser.add_argument("--velocity-limits", nargs=3, type=float, default=(.4, .3, 1.),
                        metavar=("VX", "VY", "YAW"))
    parser.add_argument("--lin-vel-x", type=float, default=0.)
    parser.add_argument("--lin-vel-y", type=float, default=0.)
    parser.add_argument("--ang-vel-z", type=float, default=0.)
    parser.add_argument("--action-scale", type=float)
    parser.add_argument("--delay", nargs="*", type=int, help="Actuator delay in 5 ms physics steps")
    args = parser.parse_args(argv)
    if not replay:
        args.task = "stand" if args.standing else "velocity"
        args.model = args.standing or args.walking
    args.model = args.model.expanduser()
    args.robot_dir = args.robot_dir.expanduser().resolve()
    if not args.model.is_file():
        parser.error(f"ONNX model file not found: {args.model}")
    if not 1 <= args.web_port <= 65535:
        parser.error("Browser port must be between 1 and 65535")
    if (not all(math.isfinite(value) for value in (
                args.kp_fw if args.kp_fw is not None else BAM_DEFAULT_KP_FW,
                args.vin, args.vin_drop_gain, *args.velocity_limits,
                args.lin_vel_x, args.lin_vel_y, args.ang_vel_z))
            or min(args.velocity_limits) < 0 or args.vin <= 0 or args.vin_drop_gain < 0
            or (args.kp_fw is not None and args.kp_fw <= 0)):
        parser.error("Invalid velocity limits or actuator parameters")
    if not replay and args.collision_profile is None:
        role = "standing" if args.standing else "walking"
        args.collision_profile = policy_contact_profile(args.model, role)
    return args


def main(*, replay=False):
    args = parse_args(replay=replay)
    simulation = VelocitySimulation(args)
    display_dir = REPLAY_DISPLAY_DIR if args.robot_dir == ROBOT_DIRECTORY else args.robot_dir / "display"
    clock = RealtimeSimulationClock(PHYSICS_DT)
    decimation = round(CONTROL_DT / PHYSICS_DT)
    print(f"Model: {args.robot_dir / 'mujoco/robot.xml'}")
    print(f"{simulation.policy_name}: {args.model}; BAM {BAM_CALIBRATION_SHA256[:12]}, "
          f"P{args.kp_fw:g}, {args.vin:g} V, drop {args.vin_drop_gain:g}; "
          f"{args.collision_profile} contacts, delay {simulation.adapter.lag} × 5 ms")
    try:
        with WebViewerServer(simulation.model, args.web_host, args.web_port,
                             simulation.motion_limits, simulation.head_controls,
                             recovery_poses=simulation.recovery_poses,
                             task_key=simulation.task_key,
                             display_dir=display_dir) as viewer:
            all_interfaces = args.web_host in ("0.0.0.0", "::")
            address = "localhost" if all_interfaces else args.web_host
            if ":" in address:
                address = f"[{address}]"
            print(f"Browser viewer: http://{address}:{viewer.port}", flush=True)
            if all_interfaces:
                print(f"LAN access: http://<replay-machine-IP>:{viewer.port}", flush=True)
            clock.reset()
            viewer.publish(simulation.data, simulation.status(clock))
            substep = 0
            while viewer.is_running():
                for command in viewer.commands():
                    simulation.command(command, viewer, clock)
                if not simulation.paused:
                    if substep == 0:
                        simulation.control_step()
                    simulation.physics_step()
                    substep = (substep + 1) % decimation
                if clock.viewer_sync_due():
                    viewer.publish(simulation.data, simulation.status(clock))
                clock.wait_for_physics_step()
    except KeyboardInterrupt:
        print("Browser viewer stopped.")


if __name__ == "__main__":
    main()
