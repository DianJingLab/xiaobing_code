# A7 单臂 MuJoCo 位置控制验证

已跑通 A7 七关节的位置指令接口。左右臂分别测试；每次只有选定机械臂的 7 个关节可动，另一条机械臂和所有手指固定在零位。左右手使用灵心巧手 O6，沿用 `a7_o6_dc` 模型的安装位姿、惯量和碰撞几何。

本项目包含机械臂位置控制验证、ROS 2 实时显示、挥手和单关节入门训练，以及左臂到点 PPO 策略。训练与动作回放都在仿真中；下面的 CAN 查询工具用于读取实机位置。

## 统一整机 URDF

完整双臂、O6 双手和三台相机使用独立的描述包 [`a7_o6_description`](../../ros2_ws/src/a7_o6_description/README.md)，主文件为 `ros2_ws/src/a7_o6_description/urdf/a7_o6_full.urdf`。保留 26 个独立关节和 10 个手指 mimic 联动关节，相机固定在眼部和腕部连接件上。该整机 URDF 与本目录的单臂训练 XML 分开维护；训练 XML 固定另一条臂和手指，整机 URDF 保留全部关节。

仅查看完整模型和关节滑块：

```bash
bash /home/fan/桌面/SII/ros2_ws/src/a7_o6_description/view_model.sh
```

## 桌面管件抓取场景

DN110 细节版管件的抓取环境在 [`../a7_pipe_grasp/`](../a7_pipe_grasp/README.md)，包含完整双臂/双手、三台相机、0.75 m 高的桌子和竖放的中空自由管件。该环境提供单独的 Gymnasium 抓取任务和训练入口。

```bash
bash /home/fan/桌面/SII/rl/a7_pipe_grasp/open_scene.sh
```

## 只读查询实机关节角度

在连接机械臂 CAN 适配器的主控上运行，仅依赖 Python 3 标准库和 `ip`：

```bash
python3 read_a7_can.py --side both --samples 3
```

工具扫描已开启且波特率为 1 Mbit/s 的 `canN` 接口。默认通过实际响应识别 A7 V1 的 `0x06` 位置读取协议，或 A7 Lite/RS00 的 Type17 `0x7019 mechPos` 实测位置读取协议。可用 `--interfaces can1`、`--side left` 和 `--protocol a7-v1` 等参数缩小查询范围。反馈输出为 JSON，含 CAN 映射、缺失关节、弧度、角度和接收时间；只有一条机械臂七个关节全部返回有效位置时退出码为 0。

此工具只发送位置查询，不使能、回零、写入零位、切换模式或发送目标，也不自动修改网络接口。关闭或非 1 Mbit/s 的 CAN 接口会跳过。`auto` 识别的是通信协议；实际机型、零位和几何仍须单独核对。角度来自测量寄存器，不能用控制目标寄存器 `0x7016` 代替。RS00 寄存器定义参见[厂商协议源码](https://github.com/RobStride/Python_Sample/blob/main/robstride_dynamics/protocol.py)。

2026-12-01 在 Spark 实机完成读取验证：左臂 `can3`、ID `61～67`；右臂 `can2`、ID `51～57`，两臂均响应 A7 V1 协议。各连续三次返回全部七关节位置。工具与原始结果保存在 Spark 的 `~/robot_stack/apps/a7_readonly/`；读取左臂可运行：

```bash
python3 ~/robot_stack/apps/a7_readonly/read_a7_can.py \
  --interfaces can3 --side left --protocol a7-v1 --samples 3
```

接口名可能随 USB 设备重插或枚举改变，变更后需重新识别。实机当前姿态包含非零关节角，动作程序须从实测姿态平滑接入。后续驱动配置应使用 `arm_type: a7`、`auto_enable: false` 和已核实的 CAN 映射。

## 挥手：抬起左手，左右挥三次，再放下

在桌面终端运行，MuJoCo 窗口将循环播放完整动作；关闭窗口或按 Ctrl+C 停止：

```bash
cd /home/fan/桌面/SII/rl/a7_reach
bash open_wave.sh
```

掌心朝前，O6 手指固定在张开的零位。完整动作约 11 秒：2 秒抬手、0.4 秒预备、6 秒左右挥动三次、2 秒放下、0.6 秒收尾保持。手腕相对抬手姿态左右摆动约 ±10°，每次往复 2 秒。

这是组合控制任务：抬手和放下由预设的平滑关节轨迹执行，PPO 学习控制左腕 L6 的角度偏移来产生往复摆动。手腕波形只用于观测和奖励，不直接作为电机位置指令。其余关节跟随抬放轨迹；所有运动仍由原来的 PD、模型偏置补偿和限幅电机推进。

需要在 RViz 查看实时关节数据和三路相机时运行：

```bash
bash open_wave.sh --rviz
```

RViz 文字标记显示当前动作阶段，终端在每次完成后打印三次摆动的完成数量及手腕跟踪误差。RViz 的退出问题见下方“单关节入门动作”说明。

已完成 204,800 步 PPO 训练，随机种子为 42，使用 12 个固定验证种子选出第 98,304 步模型。另用 100 个测试种子随机化初始腕角偏移（±0.5°）和速度（±2°/s）：

| 腕部控制方式 | 成功 | 挥动期间平均 RMSE | 接触回合 |
|---|---:|---:|---:|
| PPO | 100/100 | 0.131° | 0 |
| 偏移指令保持初始值 | 0/100 | 6.963° | 0 |
| 随机动作 | 0/100 | 9.865° | 0 |

成功要求每次往复均到达相对中位至少 +8°和 −8°、共完成三次，挥动期间 RMSE ≤2°、其他关节相对抬放参考误差 ≤5°、没有接触，并在放下后回到零位附近保持。PPO 测试中其他关节最大参考误差约 2.431°。结果只覆盖这套固定节奏、幅度和小范围起始扰动，尚未验证实机。

`policies/o6_left_wave/` 保存模型、100 次逐回合报告、曲线、示例轨迹 CSV 和从实际仿真渲染的 `preview.gif`。可直接打开 [动作预览](policies/o6_left_wave/preview.gif) 和 [训练曲线](policies/o6_left_wave/learning_curve.png)。

重新训练（使用新的输出目录）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python -u train_wave.py \
  --steps 204800 --envs 8 --seed 42 --output runs/ppo_wave_retrain
```

回放新模型：`bash open_wave.sh --policy runs/ppo_wave_retrain/best_model.zip`。导出 GIF 时，在无窗口终端用 `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1` 运行 `python play_wave.py --gif runs/wave_preview.gif`。

## 更简单的入门动作：左肘弯曲 5°并保持

`simple_joint_env.py` 只让 PPO 控制左肘 `arm_left_L4_Joint`，目标固定为 5°。每次从 −3°到 1°随机起步，初始角速度随机为 ±2°/s；其他六个关节由位置控制器保持零位，O6 手指固定。策略每 40 ms 输出一个标量，调整肘关节目标角，每步最多增减 0.5°；底层仍使用原来的 PD 和模型偏置补偿，通过电机力矩推进仿真。

成功需要角度误差 ≤0.5°、角速度 ≤1°/s、其余关节角度误差 ≤0.5°，连续保持 25 个控制步（1 秒）且没有接触。每回合最多 3 秒。观测只有肘角误差、肘角速度、当前指令与目标之差和上一步动作，共 4 维；不需要图像或三维目标采样。

在桌面终端打开训练结果：

```bash
cd /home/fan/桌面/SII/rl/a7_reach
bash open_simple_joint.sh
```

RViz 会循环回放策略，黄色球表示固定目标姿态的掌座位置，成功后变绿；终端打印每回合的角度误差。每回合完成后停留 1.5 秒，再重置开始下一次。这个球仅用于显示，验收依据是关节角度和速度。

关闭 RViz 时，如果弹出保存布局提示，选择 **Close without Saving** 即可退出并停止仿真。

本机 RViz 在退出时偶发 C++/pthread 错误并返回非零退出码；启动脚本仍会清理后台仿真。已验证窗口运行期间的单关节策略、关节数据、六路彩色/深度图和对应 TF。这个退出问题尚未修复。

已完成 PPO 训练 102,400 步，训练随机种子为 42。通过 24 个固定验证种子选择第 81,920 步的模型，再用另外 100 个测试种子随机化起始角度和速度：

| 方法 | 成功 | 平均最终角度误差 | 接触回合 |
|---|---:|---:|---:|
| PPO | 100/100 | 0.019° | 0 |
| 随机动作 | 0/100 | 5.646° | 0 |
| 保持初始指令 | 0/100 | 5.968° | 0 |

PPO 平均在 1.708 秒内完成动作和 1 秒保持，其余关节在测试中最大偏离零位 0.0105°。模型、逐回合报告和学习曲线在 `policies/o6_left_simple_joint/`。这是固定角度、有限初始范围、一个训练种子的仿真结果，尚未验证实机。

重新训练（输出目录应为新目录）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python -u train_simple_joint.py \
  --steps 102400 --envs 8 --seed 42 --output runs/ppo_simple_joint_retrain
```

回放自己的检查点：

```bash
bash open_rviz.sh --policy-task simple-joint \
  --policy runs/ppo_simple_joint_retrain/best_model.zip
```

环境遵循 [Stable Baselines3 自定义环境接口](https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html)，训练前运行 `check_env` 检查。

## PPO 左臂到点策略

已训练 A7＋O6 左臂将 O6 掌座原点移动到三维目标。策略读取关节角度、速度及相对目标位置，以 25 Hz 输出七个关节的位置增量，O6 手指保持固定。目标随机抽取自起始点周围 3.5–17 cm 范围内经仿真筛选的可达位置；末端误差不超过 2 cm 并持续 13 个控制步（0.52 秒）为成功。每回合最多 4 秒。相机可以在回放时显示，策略输入不使用图像。

在 RViz 中循环回放策略，黄色球标出目标，成功后球变绿：

```bash
cd /home/fan/桌面/SII/rl/a7_reach
bash open_rviz.sh --policy policies/o6_left_reach/best_model.zip
```

训练使用 8 个并行 CPU 环境，共 204,800 步。`policies/o6_left_reach/` 保存最佳模型、选模曲线和 100 个独立测试种子的逐回合报告。最佳检查点来自第 196,608 步。下面三种方法使用同一批测试目标：

| 方法 | 成功 | 平均最终误差 | 有接触的回合 |
|---|---:|---:|---:|
| PPO | 100/100 | 1.3 mm | 0 |
| 随机动作 | 0/100 | 199.8 mm | 3 |
| 雅可比逆运动学 | 100/100 | 3.4 mm | 0 |

这些结果适用于仿真的局部可达区域。训练没有覆盖抓取、障碍绕行、全工作空间或实机控制。复训可以在现有 Python 环境中运行：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python -u train_reach.py \
  --steps 204800 --envs 8 --seed 42 --output runs/ppo_o6_left_retrain
```

## 在 RViz 里看实时数据

在 Ubuntu 桌面终端运行以下命令。窗口会显示 A7＋O6 的 3D 模型和头部、左右腕三路彩色图像，左臂循环执行位置演示。用 `--side right` 可改为右臂。要查看深度图，在左侧 **Displays** 勾选对应的 **Depth** 项。关闭 RViz 会停止仿真发布节点。

```bash
cd /home/fan/桌面/SII/rl/a7_reach
bash open_rviz.sh --side left
```

另开终端可查询数据。两个终端需要使用相同的 `ROS_DOMAIN_ID`。

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic list -t | grep /a7_sim/
ros2 topic echo /a7_sim/joint_states --once
ros2 topic hz /a7_sim/head/color/image_raw
```

| 数据 | ROS 2 话题 |
|---|---|
| 关节角度、速度、仿真驱动力矩 | `/a7_sim/joint_states` |
| 深度或彩色图像 | `/a7_sim/<位置>/<通道>/image_raw` |
| 对应图像内参 | `/a7_sim/<位置>/<通道>/camera_info` |
| RViz 模型和坐标变换 | `/a7_sim/robot_description`、`/tf`、`/tf_static` |

位置可取 `head`、`left_wrist`、`right_wrist`，通道可取 `color`、`depth`。图像话题按需渲染，默认目标频率为 5 Hz，尺寸为 320×240。彩色格式为 `rgb8`，深度为沿光轴的 `32FC1` 米值。自写节点订阅图像时使用 Sensor Data QoS（Best Effort）。RViz 的 Fixed Frame 为 `a7_sim_world`。

## 头部与双腕相机（2026-11-30）

`--cameras` 启用三台已有相机的仿真视点。头部 Gemini 335L 位于眼部开口，左右 Gemini 2 贴在原有手部连接件上。机身和末端网格已包含这些外壳，场景沿用原 CAD 的几何与惯量。

| 位置 | 型号 | 序列号 | 挂接连杆 |
|---|---|---|---|
| 头部 | Orbbec Gemini 335L | CP2C5630002S | base_base_link |
| 左腕 | Orbbec Gemini 2 | AY69663001W | arm_left_L7_Link |
| 右腕 | Orbbec Gemini 2 | AY6966300CG | arm_right_R7_Link |

在桌面终端查看带相机的位置控制演示：

```bash
cd /home/fan/桌面/SII/rl/a7_reach
/home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python \
  run_position_demo.py --side left --cameras --viewer
```

仿真三路视角、外观图及几何验证（本机已通过 Mesa/EGL）：

```bash
export MPLCONFIGDIR=/tmp/a7-matplotlib
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 \
  /home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python \
  validate_cameras.py --render
```

结果写入 `runs/camera_validation/`，基准图片和报告见 `validation/cameras/`。验证覆盖左右臂各 15 个姿态（零位及逐轴 ±5°），包括 CAD 外壳对齐、手腕随动、头部固定、光轴方向和 RGB/深度中心视线遮挡。左右臂还各跑了 43 秒位置控制回归。

启用相机时，七轴控制接口照常使用：

```python
arm = PositionArm(side="left", cameras=True)
```

RGB 视点名为 `camera_head_rgb`、`camera_left_wrist_rgb` 和 `camera_right_wrist_rgb`。对应的 `_depth` 视点可用于 MuJoCo 几何深度渲染。

`camera_mounts.json` 以从原 CAD 提取的外壳为定位依据，记录相对于安装连杆的 `xyz_m` 和 `quat_wxyz`。`rpy_deg` 是对应的常规 RPY 参考值，生成器读取四元数。修改定位后运行 `python assemble_cameras.py`，再运行验证。`assets/camera_anchors/` 内的 STL 用于复核定位，MuJoCo 场景仍直接使用原 CAD 网格。

相机外参由 CAD 外壳拟合，实机外参需以手眼标定为准。垂直视场角暂取 60°，渲染点沿光轴向前偏移 8 mm，以避开不透明的镜头盖。光学坐标系保留在名义镜头位置。

## 在这台电脑直接运行

已有 Python 环境包含 MuJoCo 3.17.0、NumPy 和 Matplotlib，可以直接复用，无需安装其他依赖：

```bash
cd /home/fan/桌面/SII/rl/a7_reach
export MPLCONFIGDIR=/tmp/a7-matplotlib
/home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python run_position_demo.py --side left --plot
```

成功时输出 `"passed": true`，进程退出码为 0。结果写入 `runs/latest/`：

- `report.json`：验收结果、误差、力矩、限幅比例和警告计数。
- `trajectory.csv`：100 Hz 的目标角度、实际角度、速度和指令力矩。
- `tracking.png`：目标与实际关节角的跟踪曲线。

`runs/`、虚拟环境和 Python 缓存已在本目录的 `.gitignore` 中排除。

打开实时窗口（演示约 43 秒；在桌面终端执行）：

```bash
/home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python run_position_demo.py --side left --viewer
```

使用 `--side right` 测右臂。`--amplitude-deg` 默认为 5，允许范围为大于 0 且不超过 10。关闭窗口会中断测试并返回 130，不会写出新的通过报告。

已验证本机可通过 Mesa/EGL 软件渲染生成预览图：

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 \
  /home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python \
  run_position_demo.py --side left --plot --snapshot
```

实时窗口需要可用的桌面 OpenGL 上下文。无窗口数值测试不依赖图形窗口。

## 在其他电脑安装

资产随代码保存在 `assets/`，运行时不依赖厂商仓库的绝对路径。Python 3.12 是本次验证版本。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_position_demo.py --side left --plot
```

## 位置指令接口

在本目录执行 Python，角度和角速度分别使用 rad、rad/s：

```python
import numpy as np
from position_control import PositionArm

arm = PositionArm(side="left")
target = np.deg2rad([5, 0, 0, 0, 0, 0, 0])
for _ in range(200):  # 2 秒仿真，每次前进 10 ms
    measured_angles = arm.command_step(target)
print(np.rad2deg(measured_angles))
```

接口拒绝错误维度、非有限数值和超过关节限位的指令。它不会直接修改 `qpos` 来实现跟踪。

控制链路为：目标角度 → PD + 模型重力/科氏偏置补偿 → 力矩限幅 → 源模型 motor。位置指令更新频率 100 Hz，力矩和物理积分频率 500 Hz，积分器为 `implicitfast`，重力为 9.81 m/s²。总力矩使用源模型的上限：前两轴 ±80 Nm，其余五轴 ±36 Nm。这些是仿真资产参数，未据此认定实际硬件额定值。

## 验收结果

2026-11-30，MuJoCo 3.17.0 / NumPy 2.5.4，单臂分别运行 43 秒仿真：

1. 2 秒零位保持。
2. 七个关节依次接受 +5°、−5° 指令，各保持 2 秒。
3. 10 秒七关节联合正弦运动，参考频率 0.2 Hz。
4. 3 秒回零保持。

| 指标 | 左臂 | 右臂 | 验收条件 |
|---|---:|---:|---|
| 稳态最大角度误差 | 0.000191° | 0.000190° | < 0.2° |
| 正弦运动最大单关节 RMSE | 0.420° | 0.420° | < 1° |
| 每关节正反向指令 | 通过 | 通过 | 全部 14 段跟踪方向正确 |
| 最大接触点数 | 0 | 0 | 0 |
| MuJoCo 数值警告 | 0 | 0 | 0 |

稳态误差取每个阶跃最后 0.5 秒与保持阶段的最差值；正弦误差在 31–40 秒计算，跳过开始 1 秒的幅值过渡。程序同时检查状态有限、关节限位、力矩限幅和仿真完成时间。

基准报告和曲线在 `validation/`，新运行结果放在 `runs/`。`validation/preview.png` 是实际 MuJoCo 软件渲染图。这里的小稳态误差依赖理想模型偏置补偿，不表示实机精度；本次只验证零位附近的小幅运动，没有验证全工作空间、接触任务或实机迁移。

## 资产来源及改动

整机模型来自本地厂商 `linker-sim-assets` 的 `a7_o6_dc`，包含左右 O6 的视觉网格、碰撞体和腕部安装位姿。

- 源仓库修订：`e6bcf44ff0203534e14500cb836f57e9f9492292`。
- `assets/source/` 保存原始 recipe、manifest 与 MJCF，供追溯，运行入口为 `assets/a7_left.xml` 或 `assets/a7_right.xml`。
- `assets/source_info.json` 记录源 XML 哈希、每个网格的 SHA-256 和派生改动。
- 源几何、惯量和机械臂电机限幅保留；只移除非选中关节及对应执行器、手指耦合约束，增加地面、灯光和积分设置。
- 模型引用的网格按内容哈希去重后约 82 MB，随项目保存在 `assets/meshes/`。

需要从新版本资产重新生成时运行（会更新本目录的派生模型）：

```bash
python prepare_assets.py --source /path/to/a7_o6_dc/workstation.xml
python assemble_cameras.py
```

后续到点任务可复用 `PositionArm.command_step()`，再增加目标采样、末端位置观测、奖励和 Gymnasium 接口。
