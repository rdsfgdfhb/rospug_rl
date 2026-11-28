"""CPU MuJoCo policy stepping and its Viser controls."""

import math
from pathlib import Path
from queue import SimpleQueue
import time

import mujoco
import numpy as np
import onnxruntime as ort
import viser
from mjviser import ViserMujocoScene

from .actuator.servo_controller import ServoController
from .cpu_actuator import load_wonderduck_model
from .fitted_control import policy_calibration
from .inference_adapter import IdentifiedInferenceAdapter
from .position_targets import quantize_position_targets
from .robot.contact_profiles import apply_contact_profile
from .robot.gear_play import add_gear_play
from .robot.resources import BAM_DEFAULT_KP_FW, VISUAL_SCENE_XML

PHYSICS_DT = .005
CONTROL_DT = .02
CONTROL_STEPS = round(CONTROL_DT / PHYSICS_DT)
GROUND_PICK_PERIOD = 4.0
ZERO_POSE_COMMAND = np.zeros(10, dtype=np.float32)
BALL_XML = Path(__file__).resolve().parents[1] / "robot/microduck/ball.xml"
CONTACT_PROFILE = {"velocity": "walk", "velstand": "full"}
ACTION_LABEL = {
    "sitstand": "Toggle sit / stand",
    "ground-pick": "Pick up",
    "ball-kick-left": "Kick",
    "ball-kick-right": "Kick",
}
_HALF = math.sqrt(.5)
RECOVERY_ROTATIONS = {
    "Face down": (_HALF, 0., _HALF, 0.),
    "Face up": (_HALF, 0., -_HALF, 0.),
    "Left side": (_HALF, -_HALF, 0., 0.),
    "Right side": (_HALF, _HALF, 0., 0.),
}


def build_model(profile, calibration, foot):
    """Build the branch's calibrated robot and the training ball when needed."""
    kp = calibration["firmware"]["kp"] if calibration else BAM_DEFAULT_KP_FW
    motor = load_wonderduck_model(kp, 7.7, None)
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    apply_contact_profile(spec, wonderduck=True, profile=profile)
    if foot:
        ball = mujoco.MjSpec.from_file(str(BALL_XML))
        ball.body("ball").pos = (.09, .042 if foot == "left" else -.042, .035)
        spec.attach(ball, prefix="", frame=spec.worldbody.add_frame())

    force_limit = motor.actuator.vin * motor.kt.value / motor.R.value
    names = []
    for actuator in spec.actuators:
        joint = spec.joint(actuator.target)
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
            joint.armature = motor.actuator.get_extra_inertia()
    if calibration and "gear_play" in calibration:
        add_gear_play(spec, calibration["gear_play"]["total_deg"])
    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    data = mujoco.MjData(model)
    return model, data, ServoController(motor, names, model, data, vin_drop_gain=0., vin_min=None)


class PolicyReplay:
    """Step an exported actor with its named observations and action reference."""

    def __init__(self, task, path, profile=None):
        self.task = task
        self.foot = {"ball-kick-left": "left", "ball-kick-right": "right"}.get(task)
        self.walking = task in CONTACT_PROFILE
        self.recovery = task in ("stand", "velstand")

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        metadata = session.get_modelmeta().custom_metadata_map
        if self.foot:
            from .tasks.kick_policy import KickPolicySession

            if metadata.get("kicking_foot") not in (None, self.foot):
                raise ValueError(f"The ONNX kicking foot does not match {task}")
            session = KickPolicySession(session)
        else:
            inputs, outputs = session.get_inputs(), session.get_outputs()
            if (len(inputs) != 1 or len(outputs) != 1
                    or inputs[0].shape != [1, 61] or outputs[0].shape != [1, 14]
                    or inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)"):
                raise ValueError("Expected one float32 ONNX input [1, 61] and one output [1, 14]")
        self.session = session
        self.input_name = session.get_inputs()[0].name

        calibration = policy_calibration(path)
        self.profile = profile or metadata.get("collision_profile", CONTACT_PROFILE.get(task, "ground"))
        self.model, self.data, self.motor = build_model(self.profile, calibration, self.foot)
        self.home_id = self.model.key("home").id
        self.home = self.model.key_ctrl[self.home_id].astype(np.float32)
        delays = calibration["delay_steps"] if calibration else (0, 0)
        self.adapter = IdentifiedInferenceAdapter(self.model, self.data, self.home, *delays)
        self.adapter.validate_policy(session, task)
        self.scale = float(metadata.get("action_scale", "1"))
        self.alpha = float(metadata.get("output_lowpass_alpha", "1"))
        if not math.isfinite(self.scale) or not 0. < self.alpha <= 1.:
            raise ValueError("Invalid ONNX action scale or output filter")
        self.clip = metadata.get("absolute_position_target_bounds") == "public_hard_limits"
        self.quantize = metadata.get("position_target_quantization") == "encoder_counts"
        if self.quantize and (not self.clip or self.alpha != 1.):
            raise ValueError("Encoder-count targets require public limits and unfiltered outputs")
        self.target_bounds = self.model.jnt_range[self.model.actuator_trnid[:, 0]]
        self.trunk = self.model.body("trunk_base").id
        self.root_qpos = int(self.model.joint("root_freejoint").qposadr[0])
        self.last_action = np.zeros(14, dtype=np.float32)
        self.velocity = np.zeros(3, dtype=np.float32)
        self.target_velocity = np.zeros(3, dtype=np.float32)
        self.reset()

    def reset(self, pose="Home"):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_id)
        if self.foot:
            ball_start = int(self.model.joint("ball_free").qposadr[0])
            ball_pose = slice(ball_start, ball_start + 7)
            self.data.qpos[ball_pose] = self.model.qpos0[ball_pose]
            self.session.reset()
        if pose != "Home":
            self.place_on_floor(RECOVERY_ROTATIONS[pose])
        self.motor.reset(self.data.qpos)
        self.adapter.reset(self.home)
        self.last_action.fill(0.)
        self.velocity.fill(0.)
        self.sitting = False
        self.pick_started = None
        self.kick_started = False
        self.substep = 0
        mujoco.mj_forward(self.model, self.data)

    def place_on_floor(self, rotation):
        root = self.root_qpos
        self.data.qpos[root + 3:root + 7] = rotation
        mujoco.mj_forward(self.model, self.data)
        bottoms = []
        for geom in range(self.model.ngeom):
            contact_bits = self.model.geom_contype[geom] | self.model.geom_conaffinity[geom]
            if self.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH or not contact_bits & 1:
                continue
            mesh = self.model.mesh(int(self.model.geom_dataid[geom]))
            start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
            world_up = self.data.geom_xmat[geom].reshape(3, 3)[2]
            vertices = self.model.mesh_vert[start:start + count]
            bottoms.append(self.data.geom_xpos[geom, 2] + (vertices @ world_up).min())
        self.data.qpos[root + 2] += .001 - min(bottoms)

    def trigger(self):
        if self.foot:
            self.reset()
            self.kick_started = True
        elif self.task == "sitstand":
            self.sitting = not self.sitting
        elif self.task == "ground-pick" and self.pick_started is None:
            self.pick_started = self.data.time

    def twist(self):
        if self.task == "sitstand":
            return (float(self.sitting), 0., 0.)
        if self.task == "ground-pick":
            elapsed = 0. if self.pick_started is None else self.data.time - self.pick_started
            angle = 2. * math.pi * elapsed / GROUND_PICK_PERIOD
            return (math.cos(angle), math.sin(angle), 0.)
        return self.velocity

    def control_step(self):
        self.velocity += .2 * (self.target_velocity - self.velocity)
        if self.pick_started is not None and self.data.time - self.pick_started >= GROUND_PICK_PERIOD:
            self.pick_started = None
        mujoco.mj_forward(self.model, self.data)
        self.adapter.sample_observations()
        if self.foot and not self.kick_started:
            return
        gravity = -self.data.xmat[self.trunk].reshape(3, 3)[2]
        observation = np.concatenate((
            self.adapter.body_gyro(), gravity, self.adapter.joint_positions(),
            self.adapter.joint_velocities(), self.last_action, self.twist(), ZERO_POSE_COMMAND,
        ), dtype=np.float32)
        if self.foot:
            action = self.session.act(observation)
        else:
            action = self.session.run(None, {self.input_name: observation[None]})[0][0]
        if not np.isfinite(action).all():
            raise RuntimeError("ONNX policy returned non-finite actions")
        self.last_action[:] = action
        targets = self.adapter.action_targets(action, self.scale, output_lowpass_alpha=self.alpha)
        if self.clip:
            targets = np.clip(targets, *self.target_bounds.T)
        if self.quantize:
            targets = quantize_position_targets(targets.astype(np.float64), floor=np.floor, clamp=np.clip)
        self.adapter.queue_targets(targets)

    def step(self):
        if self.substep == 0:
            self.control_step()
        self.motor.q_target[:] = self.adapter.next_targets()
        self.motor.update()
        mujoco.mj_step(self.model, self.data)
        self.substep = (self.substep + 1) % CONTROL_STEPS


def serve_replay(replay, host, port):
    """Expose task controls in the browser and pace the simulation on the CPU."""
    server = viser.ViserServer(host=host, port=port, label=f"WonderDuck · {replay.task}")
    server.initial_camera.position = (.55, -.65, .35)
    server.initial_camera.look_at = (0., 0., .10)
    try:
        scene = ViserMujocoScene(server, replay.model, num_envs=1)
        scene.camera_tracking_enabled = False
        pause = server.gui.add_checkbox("Pause", initial_value=False)
        reset = server.gui.add_button("Reset")
        pending = SimpleQueue()
        if replay.recovery:
            pose = server.gui.add_dropdown("Reset pose", ("Home", *RECOVERY_ROTATIONS))
        if replay.walking:
            velocity = [
                server.gui.add_slider(name, -limit, limit, .01, 0.)
                for name, limit in (("Forward (m/s)", .4), ("Lateral (m/s)", .3), ("Turn (rad/s)", 1.))
            ]
        if replay.task in ACTION_LABEL:
            action = server.gui.add_button(ACTION_LABEL[replay.task])
            action.on_click(lambda _: pending.put(replay.trigger))
        reset.on_click(lambda _: pending.put(
            lambda: replay.reset(pose.value if replay.recovery else "Home")))

        scene.update_from_mjdata(replay.data)
        all_interfaces = host in ("0.0.0.0", "::")
        address = "localhost" if all_interfaces else host
        if ":" in address:
            address = f"[{address}]"
        port = server.get_port()
        print(f"Browser viewer: http://{address}:{port}", flush=True)
        if all_interfaces:
            print(f"LAN access: http://<replay-machine-IP>:{port}", flush=True)

        deadline = time.perf_counter()
        while True:
            while not pending.empty():
                pending.get_nowait()()
            if replay.walking:
                replay.target_velocity[:] = [slider.value for slider in velocity]
            if not pause.value:
                for _ in range(CONTROL_STEPS):
                    replay.step()
            scene.update_from_mjdata(replay.data)
            deadline = max(deadline + CONTROL_DT, time.perf_counter())
            time.sleep(max(deadline - time.perf_counter(), 0.))
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
