# ROSPug 12-DoF 强化学习技术说明

## 1. 关节顺序与机械限位（12 DoF）

与 [robot.xml](../src/mjlab_microduck/rospug/robot/rospug/mujoco/robot.xml) 及 [rospug_constants.py](../src/mjlab_microduck/rospug/robot/rospug_constants.py) 严格一致，默认运动微屈站姿 HOME 为 `hip_roll=0.0, thigh_pitch=+0.18, calf_pitch=-0.36 rad`（站高约 `0.163 m`）：

| 索引 | 关节名称 | 旋转轴 | 限位（rad） | 说明 |
| :---: | --- | :---: | :---: | --- |
| 0 | `front_left_hip_roll` | `+X` | `[-0.35, +0.35]` | 左前髋侧摆 |
| 1 | `front_left_thigh_pitch` | `+Y` | `[-0.80, +0.80]` | 左前大腿俯仰 |
| 2 | `front_left_calf_pitch` | `+Y` | `[-0.75, +0.85]` | 左前小腿俯仰（对应实机四连杆第 3 舵机） |
| 3 | `front_right_hip_roll` | `+X` | `[-0.35, +0.35]` | 右前髋侧摆 |
| 4 | `front_right_thigh_pitch` | `+Y` | `[-0.80, +0.80]` | 右前大腿俯仰 |
| 5 | `front_right_calf_pitch` | `+Y` | `[-0.75, +0.85]` | 右前小腿俯仰 |
| 6 | `rear_left_hip_roll` | `+X` | `[-0.35, +0.35]` | 左后髋侧摆 |
| 7 | `rear_left_thigh_pitch` | `+Y` | `[-0.80, +0.80]` | 左后大腿俯仰 |
| 8 | `rear_left_calf_pitch` | `+Y` | `[-0.75, +0.85]` | 左后小腿俯仰 |
| 9 | `rear_right_hip_roll` | `+X` | `[-0.35, +0.35]` | 右后髋侧摆 |
| 10 | `rear_right_thigh_pitch` | `+Y` | `[-0.80, +0.80]` | 右后大腿俯仰 |
| 11 | `rear_right_calf_pitch` | `+Y` | `[-0.75, +0.85]` | 右后小腿俯仰 |

## 2. 45 维 Actor 观测与动作映射（50 Hz）

导出的 `.onnx` 模型已将 `EmpiricalNormalization` 烘焙进计算图，推理时直接输入原始 45 维 `float32` 向量：

| 切片 | 维度 | 名称 | 单位 / 坐标系 |
| :---: | :---: | --- | --- |
| `[0:3]` | 3 | `base_ang_vel` | 机身坐标系角速度 `[wx, wy, wz]`（rad/s） |
| `[3:6]` | 3 | `projected_gravity` | 重力单位向量 `[0, 0, -1]` 投影到机身坐标系 |
| `[6:18]` | 12 | `joint_pos` | 12 关节相对零位角度（rad，按上表顺序） |
| `[18:30]` | 12 | `joint_vel` | 12 关节角速度（rad/s） |
| `[30:42]` | 12 | `last_action` | 上一控制周期 ONNX 原始输出（12 维，缩放前） |
| `[42:45]` | 3 | `command` | 机身速度指令 `[vx, vy, wz]`（m/s, m/s, rad/s） |

- **控制频率**：50 Hz（物理步长 5 ms，`decimation = 4`）。
- **动作映射**：`q_target = HOME + 0.35 * action`（其中 `HOME = [0.0, 0.18, -0.36] * 4`，观测 `joint_pos` 同样为 `q - HOME`，再按机械限位裁剪后发给 12 个总线舵机）。

## 3. 总线舵机仿真与域随机化参数

- 整机质量：`2.60 kg`（机身 `1.40 kg` + 四腿各 `0.30 kg`），训练期随机化 `±15%` 伪惯量与 `±15 mm` 质心偏移。
- 执行器基线（11.1 V / 25 kg·cm 舵机）：`kp = 32.0`、`kv = 1.2`、`forcerange = [-2.20, +2.20] N·m`、`damping = 0.10`、`frictionloss = 0.08`、`armature = 0.003`。
- 通信与控制延迟：`2 ~ 6` 物理步（`10 ~ 30 ms`）。
- 后续如果搭单舵机摆臂台标定出 BAM 参数 JSON，只需在 [rospug_constants.py](../src/mjlab_microduck/rospug/robot/rospug_constants.py) 中将 `ROSPUG_BUS_SERVO_ACTUATOR` 替换为 `FrictionDRBamActuatorCfg(json_path=...)`，无需改动任何训练任务或导出脚本。
