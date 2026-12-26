# ROSPug RL

**English** | [简体中文](README.zh-CN.md)

Reinforcement learning training environments and deployment tooling for the
**12-DoF ROSPug serial-bus-servo quadruped robot**. Train omnidirectional flat-ground
locomotion and rough-terrain (stairs, cobblestones, slopes) policies with PPO in
**MuJoCo Warp**, **mjlab**, and **rsl_rl**, complete with the ROSPug MJCF model,
bus-servo latency & domain randomization, bilateral symmetry mirror loss, ONNX
policy export, and a ready-to-run Google Colab training notebook.

> See [docs/rospug_guide.md](docs/rospug_guide.md) for the joint ordering,
> 45-D observation layout, and real-robot deployment notes.

## Hardware Baseline

- **Kinematics**: 12-DoF quadruped (4 legs × 3 DoF: `hip_roll [X]`, `thigh_pitch [Y]`, `calf_pitch [Y]`; on the physical robot the 3rd servo drives the calf through a 1:1 four-bar linkage)
- **Total Mass**: 2.60 kg (including 3S battery, compute board, and sensors)
- **Actuators**: 11.1 V battery, 12 × 25 kg·cm serial bus servos (~2.45 N·m stall, ±2.20 N·m RL torque cap, 10–30 ms command delay, friction/damping/inertia DR)

## Train on Google Colab

No local NVIDIA GPU? Launch training directly on Google Colab (T4 / L4 / A100):

- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rdsfgdfhb/rospug_rl/blob/main/notebooks/rospug_colab_train.ipynb)
- Notebook: [notebooks/rospug_colab_train.ipynb](notebooks/rospug_colab_train.ipynb)

## Local Quickstart

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use a
CUDA-capable NVIDIA GPU (Python 3.12, Linux / WSL2 recommended):

```bash
git clone https://github.com/rdsfgdfhb/rospug_rl.git
cd rospug_rl
uv sync --locked
uv run list-envs | grep -i rospug
```

Run a 5-iteration smoke test with 64 environments before full training:

```bash
uv run train Mjlab-Velocity-Flat-Rospug \
  --env.scene.num-envs 64 --agent.max-iterations 5

uv run train Mjlab-Velocity-Flat-Rospug \
  --env.scene.num-envs 2048 --agent.max-iterations 6000
```

## Resume, Rough Terrain, and ONNX Export

Training logs and checkpoints are saved under `logs/rsl_rl/rospug_velocity/`
(flat) and `logs/rsl_rl/rospug_velocity_rough/` (rough terrain).

```bash
checkpoint=/path/to/model_N.pt

# Resume flat-ground training
uv run train Mjlab-Velocity-Flat-Rospug \
  --env.scene.num-envs 2048 --init-checkpoint "$checkpoint"

# Warm-start rough terrain (stairs, uneven grid, slopes) from a flat checkpoint
uv run train Mjlab-Velocity-Rough-Rospug \
  --env.scene.num-envs 1024 --agent.max-iterations 20000 \
  --init-checkpoint "$checkpoint"

# Export ONNX with baked-in observation normalization
uv run scripts/export.py Mjlab-Velocity-Flat-Rospug \
  --checkpoint-file "$checkpoint" --onnx-file rospug_walking.onnx
```

The exported ONNX graph includes the trained observation normalizer
(`EmpiricalNormalization`). Feed raw 45-D observations and map the 12-D output
via `target_rad = 0.35 * action`.

## ROSPug Tasks

| Task ID | Behavior |
| --- | --- |
| `Mjlab-Velocity-Flat-Rospug` | Omnidirectional flat-ground velocity tracking (stand, forward, backward, strafe, turn) with bilateral symmetry mirror loss and bus-servo DR |
| `Mjlab-Velocity-Rough-Rospug` | Rough-terrain locomotion over stairs, cobblestones, and slopes (6×8 compact terrain grid, 12 GB RAM friendly, supports warm-starting from flat checkpoints) |

## Project Structure

- [ROSPug tasks & symmetry](src/mjlab_microduck/rospug/tasks/): Flat/rough velocity env configs, foot-relative height reward/termination, and 45-D bilateral symmetry
- [ROSPug robot & MJCF](src/mjlab_microduck/rospug/robot/): `robot.xml`, `scene.xml`, 28 STL visual meshes, and delayed bus-servo actuator config
- [Colab notebook](notebooks/rospug_colab_train.ipynb): End-to-end setup, smoke test, training, and ONNX export
- [ROSPug guide](docs/rospug_guide.md): Joint ordering, observation layout, and Sim2Real deployment checklist

## License

Code is licensed under Apache 2.0 ([LICENSE](LICENSE)).
Bundled upstream model assets remain under their respective CC BY-NC-SA 4.0 notices:
[LICENSE-WONDERDUCK-MODELS.md](LICENSE-WONDERDUCK-MODELS.md) · [LICENSE-MODELS.md](LICENSE-MODELS.md).

## Acknowledgments

Built upon the following open-source projects:

- [WonderDuck RL](https://github.com/Hiwonder/wonderduck_rl)
- [MicroDuck RL](https://github.com/pollen-robotics/microduck_rl)
- [MjLab](https://github.com/mujocolab/mjlab)
- [MuJoCo](https://mujoco.org/)
- [BAM](https://github.com/Rhoban/bam)
