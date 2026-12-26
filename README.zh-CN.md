# ROSPug RL

[English](README.md) | **简体中文**

ROSPug RL 为 **12 自由度总线舵机四足机器狗 ROSPug** 提供强化学习训练环境与部署工具链。
项目基于 **MuJoCo Warp**、**mjlab** 与 **rsl_rl (PPO)**，支持平地全方向行走与阶梯/碎石/斜坡等粗糙地形训练，提供适配 ROSPug 的 MJCF 物理模型、总线舵机延迟与域随机化配置、左右对称镜像损失、ONNX 导出工具以及一键 Google Colab 训练 Notebook。

> 详细参数说明、45 维观测布局与真机部署参考见 [docs/rospug_guide.md](docs/rospug_guide.md)。

## 硬件基线

- **构型**：12 自由度四足（4 腿 × 3 关节：`hip_roll [X]`、`thigh_pitch [Y]`、`calf_pitch [Y]`，实机小腿由第 3 舵机经四连杆驱动）
- **整机重量**：2.60 kg（含 3S 电池、主控与传感器）
- **供电与执行器**：11.1 V 锂电池，12 × 25 kg·cm 串行总线舵机（堵转约 2.45 N·m，仿真限幅 ±2.20 N·m，含 10~30 ms 通信延迟与宽域摩擦/阻尼随机化）

## 一键在 Google Colab 训练

如果没有本地 NVIDIA GPU，可以直接在 Google Colab（T4 / L4 / A100）中一键打开并训练：

- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rdsfgdfhb/rospug_rl/blob/main/notebooks/rospug_colab_train.ipynb)
- Notebook 路径：[notebooks/rospug_colab_train.ipynb](notebooks/rospug_colab_train.ipynb)

## 本地快速开始

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 并使用支持 CUDA 的 NVIDIA GPU（推荐 Ubuntu 22.04 / WSL2，Python 3.12）：

```bash
git clone https://github.com/rdsfgdfhb/rospug_rl.git
cd rospug_rl
uv sync --locked
uv run list-envs | grep -i rospug
```

正式训练前，先用 64 个并行环境跑 5 轮冒烟测试：

```bash
uv run train Mjlab-Velocity-Flat-Rospug \
  --env.scene.num-envs 64 --agent.max-iterations 5
```

开始平地全方向行走训练（15 GB 显存如 T4 推荐 `2048` 环境，24 GB 如 4096 可拉满 `4096`）：

```bash
uv run train Mjlab-Velocity-Flat-Rospug \
  --env.scene.num-envs 2048 --agent.max-iterations 6000
```

## 续训、粗糙地形进阶与 ONNX 导出

平地训练日志与断点保存在 `logs/rsl_rl/rospug_velocity/`，粗糙地形保存在 `logs/rsl_rl/rospug_velocity_rough/`。

```bash
checkpoint=/path/to/model_N.pt

# 1. 从平地断点续训
uv run train Mjlab-Velocity-Flat-Rospug \
  --env.scene.num-envs 2048 --init-checkpoint "$checkpoint"

# 2. 从平地断点热启动粗糙地形（阶梯 / 碎石起伏 / 斜坡）
uv run train Mjlab-Velocity-Rough-Rospug \
  --env.scene.num-envs 1024 --agent.max-iterations 20000 \
  --init-checkpoint "$checkpoint"

# 3. 导出带观测归一化器的 ONNX 推理模型
uv run scripts/export.py Mjlab-Velocity-Flat-Rospug \
  --checkpoint-file "$checkpoint" --onnx-file rospug_walking.onnx
```

导出的 ONNX 模型已内置训练期观测归一化层（`EmpiricalNormalization`），推理输入为 **45 维原始观测**，输出 12 维动作经 `target = 0.35 * action`（相对零位）映射为关节目标角。

## ROSPug 注册任务

| 任务 ID | 行为说明 |
| --- | --- |
| `Mjlab-Velocity-Flat-Rospug` | 平地全方向速度跟踪（原地站立、前进、后退、横移、原地转向），含左右对称镜像损失与总线舵机域随机化 |
| `Mjlab-Velocity-Rough-Rospug` | 阶梯、起伏碎石与斜坡粗糙地形行走（6×8 精简地形网格，兼容 12 GB 宿主机内存，支持从平地断点热启动） |

## 项目结构

- [ROSPug 任务与对称损失](src/mjlab_microduck/rospug/tasks/)：平地/粗糙地形配置、相对足端站高奖励与塌陷终止、45 维左右镜像损失
- [ROSPug 机器人配置与 MJCF](src/mjlab_microduck/rospug/robot/)：`robot.xml`、`scene.xml`、28 个 STL 外观网格与总线舵机延迟执行器配置
- [Google Colab 训练 Notebook](notebooks/rospug_colab_train.ipynb)：含环境安装、冒烟测试、正式训练与 ONNX 导出
- [ROSPug 技术说明文档](docs/rospug_guide.md)：关节顺序、观测维度定义与真机部署注意事项

## 许可证

代码采用 Apache 2.0 许可证，详见 [LICENSE](LICENSE)。
上游附带模型资源遵循各自的模型许可协议：[LICENSE-WONDERDUCK-MODELS.md](LICENSE-WONDERDUCK-MODELS.md) · [LICENSE-MODELS.md](LICENSE-MODELS.md)。

## 致谢

本项目基于以下开源项目与框架构建：

- [WonderDuck RL](https://github.com/Hiwonder/wonderduck_rl)
- [MicroDuck RL](https://github.com/pollen-robotics/microduck_rl)
- [MjLab](https://github.com/mujocolab/mjlab)
- [MuJoCo](https://mujoco.org/)
- [BAM](https://github.com/Rhoban/bam)
