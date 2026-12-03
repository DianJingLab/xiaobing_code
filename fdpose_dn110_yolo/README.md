# DN110mm-U031 管件识别：YOLO11 + SAM2 + FoundationPose

**联动识别：** Gemini 335L 对齐 RGB-D → YOLO11 TensorRT FP16 检测 → SAM2 分割 → FoundationPose 注册、跟踪和周期复核。只接受 `dn110mm-U031`（类别 `4`，从 0 开始）。首次选择置信度最高的实例，跟踪时按当前投影关联同一根；不同时输出多根管件的位姿。另附可独立运行的 YOLO 检测工具（识别全部八类，不输出 6D 位姿）。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/fdpose_perception/` | RGB-D 同步及断流恢复、YOLO/TensorRT 接入、SAM2、FoundationPose 跟踪及日志 |
| `src/fdpose_bringup/` | 可选 ROS 2 launch 入口 |
| `scripts/` | Spark 启动、相机自检、合成 RGB-D 测试、断流恢复测试 |
| `config/` | 米制管件 PLY、目标几何、类别和引擎校验值、固定的上游版本 |
| `yolo_standalone/` | 独立 YOLO RGB-D 检测、ONNX/TensorRT 后端及测试；另有 Spark 60 FPS 版本 |
| `patches/` | FoundationPose 平台适配补丁及上游许可证 |
| `docs/spark-deployment-record.md` | 原 Spark 部署记录（其中路径和测试结果对应旧部署现场） |

## 1. Spark 联动识别

在已装好依赖的 Spark 上进入本目录运行。默认复用 `~/robot_stack/envs/fdpose-spark/bin/python`，可通过 `FDPOSE_PYTHON` 覆盖。Spark/Jazzy 默认匹配序列号 `CP2C5630002S`，640×480 @ 30 FPS，可通过 `ORBBEC_SERIAL`、`ORBBEC_WIDTH`、`ORBBEC_HEIGHT` 覆盖。

```bash
bash scripts/run_330s.sh --camera-test          # 读取 10 对 RGB-D，不加载模型
bash scripts/run_330s.sh                       # 在有 DISPLAY 的桌面打开预览
bash scripts/run_330s.sh --headless --frames 120 # 跟踪 120 帧后正常退出
```

三条命令分别运行；不要让独立 YOLO 与联动程序同时占用相机。按 Q / Esc 或 Ctrl+C 退出；如原后台预览在运行，先执行 `bash scripts/stop_pipe_preview.sh`。

**运行依赖与本地资源：**

- 复用原 Spark Python/CUDA 环境与 ROS 2 Jazzy Orbbec 驱动。驱动若非系统安装，保留原部署的 `.runtime/orbbec-jazzy-setup.bash` 和对应 overlay，或先 source 可用的驱动工作区。TensorRT 可来自该 Python 环境，或沿用原部署的 `.runtime/pipe-tensorrt/`。
- 本机目录已经放入与记录一致的 FP16 引擎、类别表及固定版本的 FoundationPose 平台适配源码。**这不是可直接运行的完整环境**：还需要原 Spark 的 SAM2 源码 `third_party/sam2/`、检查点 `weights/sam2.1_hiera_small.pt`、FoundationPose 权重 `third_party/FoundationPose/weights/`（含 `2023-10-28-18-33-37`、`2024-01-11-20-02-45`），以及相应的 CUDA/Python 扩展。优先从原 Spark 部署补齐，不要用本机副本覆盖已验证的 Spark 环境。
- 从 Git 检出后，按 `config/upstream.json` 恢复被忽略的上游源码和运行资源。固定 FoundationPose 版本后应用 `patches/0001-platform-compat.patch`；本机已有副本已应用，不要重复打补丁。上游源码及权重按各自许可证分发，不随此仓库提交。
- 联动引擎路径为 `weights/pipe_yolo/models/best_fp16.engine`，类别表为 `weights/pipe_yolo/classes.txt`。TensorRT 引擎如在别的 GPU 或 TensorRT 环境中无法反序列化，应在目标环境重新构建；联动启动不会自动回退到 ONNX。

日志和位姿保存在 `artifacts/gemini-*/`。短时 RGB-D 超时进入等待，恢复后重新注册，持续超过 60 秒报错。`T_camera_target_m` 是目标坐标到相机彩色光学坐标的变换，平移单位为米，不是机器人基座坐标。默认 `axis-stable` 稳定管轴任务参考系，不代表能测出真实绕轴朝向。米制 PLY 为近似模型，绝对位姿精度未独立测量；程序不发送机械臂命令。

## 2. 独立 YOLO

```bash
cd yolo_standalone
bash setup.sh                            # 首次使用；创建此目录自己的 .venv
bash run.sh --list-cameras
bash run.sh --no-web                     # 优先 TensorRT；引擎不存在才选 ONNX
bash run.sh --model models/best_fp32.onnx --image /path/to/image.jpg --no-web
```

Spark 原部署的 848×480 @ 60 FPS 入口是 `.venv/bin/python detect_848x480_60fps.py --no-web`。TensorRT 专用依赖及重建步骤见 [TensorRT 使用说明](yolo_standalone/TensorRT使用说明.md)。如只做离线图片测试，不需要接相机。

## Git 说明

源码、配置、类别表和米制 PLY 可纳入版本管理。本机的 `.engine`、`.onnx`、检查点、上游源码、私有运行库、日志和缓存默认忽略；Git 克隆不会带上这些文件。发布前请确认管件资产和模型的共享权限；FoundationPose 平台补丁附带上游许可证。

## 3. 八类管件可视化切换测试

在**已能运行联动识别的 Spark 桌面**执行。先停止占用 Gemini 的旧识别进程：

```bash
bash scripts/test_pipe_selector.sh
```

默认读取同级 `../8-model-ply/`，首次选中 `dn110mm-U031`。目录不在同级时可指定绝对路径：

```bash
PIPE_MODEL_DIR=/path/to/8-model-ply bash scripts/test_pipe_selector.sh
```

在实时预览上方的 **管件类别** 下拉框选择一个类别。程序保留相机取流和已加载的推理权重，只切换 YOLO 类别、替换 FoundationPose 网格并清除旧跟踪状态，等所选管件入镜后重新注册。黄色框是 YOLO 当前检测帧的 2D 框（注册时和跟踪周期复核时出现），3D 包围框和坐标轴是 FoundationPose 的位姿。选不到目标时不会用其他类代替。按 Q 或 Esc 退出。原 `run_330s.sh` 不加 `--pipe-model-dir` 时仍按原单类配置启动。

这八个 PLY 保留 SolidWorks 原始坐标轴，加载时从毫米缩放为米。类别表以引擎实际顺序为准，其中 `3 = dn75*50mm-U004` 对应 `dn75x50mm-U004.PLY`。切换模式不假设所有模型都有同一个管轴，不发布 ROS 位姿，也不控制机器人。每次切换的目标、路径和类别写入 `artifacts/gemini-*/poses/target_switches.jsonl`，各次位姿和摘要分别保存到 `poses/<序号>-<管件名>/`。

无需相机或 GPU 的回归测试（需 NumPy、OpenCV、trimesh；Tk 交互测试需桌面、Tk 和 Pillow）：

```bash
python3 -m unittest discover -s tests -v
```
