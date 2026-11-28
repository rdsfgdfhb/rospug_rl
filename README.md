# WonderDuck RL

**English** | [简体中文](README.zh-CN.md)

Reinforcement learning for Hiwonder's WonderDuck bipedal robot. Train walking,
fall recovery, sit-to-stand transitions, ground pickups, and ball kicks with
PPO in MuJoCo Warp. This repository includes the WonderDuck MJCF model, fitted
actuator parameters, task configurations, and ONNX policy export.

The training stack uses mjlab and rsl_rl.

## Quickstart

Install uv and use a CUDA-capable NVIDIA GPU for training. The project targets
Python 3.12. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/Hiwonder/wonderduck_rl.git
cd wonderduck_rl
uv sync --locked
uv run list-envs
```

On ARM systems such as DGX Spark, use `UV_HTTP_TIMEOUT=600 uv sync --locked`
if downloading the CUDA wheels times out.

Run a five-iteration smoke test with 64 environments before starting a full
training run.

```bash
uv run train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 64 --agent.max-iterations 5

uv run train Mjlab-Velocity-Flat-Wonderduck --env.scene.num-envs 4096
```

## Replay, resume, and export

Training logs and checkpoints for the walking task are written under
`logs/rsl_rl/wonderduck_velocity/`. Set `checkpoint` to the path of the
`model_N.pt` file from your run.

```bash
checkpoint=/path/to/model_N.pt

uv run play Mjlab-Velocity-Flat-Wonderduck --checkpoint-file "$checkpoint"

uv run train Mjlab-Velocity-Flat-Wonderduck --init-checkpoint "$checkpoint"

uv run scripts/export.py Mjlab-Velocity-Flat-Wonderduck \
  --checkpoint-file "$checkpoint" --onnx-file walking.onnx
```

The exported ONNX includes the trained observation normalizer. Use the task ID
that matches your checkpoint when replaying, resuming, or exporting it.

### Browser replay for ONNX

[Inference demo for this repository](https://wonderrl.hiwonder.com.cn/WonderDuck/Simulator/)

```bash
uv run scripts/replay_policy.py stand /path/to/standing.onnx
```

Replay uses the WonderDuck browser simulator on the CPU. The viewer renders
the detailed appearance of the bundled robot and shows the simulation mesh
in collision mode. Open `http://localhost:8765` on the replay machine or
`http://<replay-machine-IP>:8765` from another device on the LAN.
The viewer offers simulation speed and force controls.
Recovery tasks also offer upright, prone, supine, and side starting poses.
Use `--robot-dir /path/to/robot-assets` to replay with the robot revision
used in training. The directory must contain its matching `mujoco/` and
`display/` files.

Task names are `velocity`, `stand`, `velstand`, `sitstand`, `ground-pick`,
`ball-kick-left`, and `ball-kick-right`. Use `--port` to choose a different port.

## WonderDuck tasks

| Task ID | Behavior |
| --- | --- |
| `Mjlab-Velocity-Flat-Wonderduck` | Track walking velocity and head-pose commands on flat terrain |
| `Mjlab-StandUp-Flat-Wonderduck` | Rise from the ground and stabilize in a standing pose |
| `Mjlab-SitStand-Flat-Wonderduck` | Transition between sitting and standing on command |
| `Mjlab-GroundPick-Flat-Wonderduck` | Lower the beak to the ground and return to standing |
| `Mjlab-BallKick-Left-Flat-Wonderduck` | Kick a ball with the left foot |
| `Mjlab-BallKick-Right-Flat-Wonderduck` | Kick a ball with the right foot |

## Project structure

- WonderDuck task registration, rewards, and training configurations.
  [WonderDuck tasks](src/mjlab_microduck/wonderduck/tasks/)
- Robot MJCF, meshes, and actuator calibration.
  [WonderDuck robot assets](src/mjlab_microduck/wonderduck/robot/wonderduck/)
- WonderDuck's fitted BAM actuator model.
  [Actuator implementation](src/mjlab_microduck/wonderduck/actuator/)

## License

The code is licensed under Apache 2.0. [LICENSE](LICENSE)

The WonderDuck models and bundled upstream models listed in the following
notices are licensed under CC BY-NC-SA 4.0.
[WonderDuck model license](LICENSE-WONDERDUCK-MODELS.md) · [Upstream model license](LICENSE-MODELS.md)

## Acknowledgments

- [MicroDuck](https://github.com/pollen-robotics/microduck)
- [Microduck RL](https://github.com/pollen-robotics/microduck_rl)
- [MjLab](https://github.com/mujocolab/mjlab)
- [MuJoCo](https://mujoco.org/)
- [BAM](https://github.com/Rhoban/bam)
