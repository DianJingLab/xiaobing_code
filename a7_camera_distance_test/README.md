# A7 相机点选测距（只读测试）

从 SII 的 `rl/a7_pipe_grasp/deploy/rviz` 整理而来。整机 URDF 和网格位于同级的 `../a7_o6_robot_sim/`。左键点击管壁，右键取消，Q 或 Esc 退出。`CAMERA RANGE` 是 RGB 光学中心到表面点的直线距离，`Z` 是沿相机前方的深度，均以米为单位。RViz 中的 XYZ 则相对于机器人 `base_base_link`。

在 Spark 上使用 ROS 2 Jazzy 和装有 NumPy、OpenCV、Orbbec SDK (`pyorbbecsdk`) 的兼容 Python 环境。启动前关闭原有的相机点选实例，避免争用相机。

```bash
# 在本目录执行。默认使用 Spark 上既有的相机 Python 环境，其他路径可覆盖。
bash open_preview.sh --camera head
# 也可选 left_wrist 或 right_wrist
source /opt/ros/jazzy/setup.bash
ros2 topic echo /a7_pipe_preview/distances
```

可用 `A7_PREVIEW_PYTHON` 指定 Python。默认仅手动点选，不依赖 YOLO/TensorRT；如需原来的自动检测，在 Spark 上追加 `--detect`，并保证 `--detector-dir` 指向含检测程序及 `models/best_fp16.engine` 的部署目录。可用 `--urdf` 覆盖模型路径，或用 `--feedback-script` 切换到既有的只读关节反馈脚本。

腕部变换使用采集时刻的关节反馈；反馈接口应已按原部署配置（左 `can1`、右 `can0`，1 Mbps）。程序只发送 CAN 位置读请求，不使能电机、不发送运动指令。测到的是管壁表面，不是管件中心或抓取目标；未经实物误差核对，勿接入抓取执行。

`evidence/` 保存原测试的 RViz 截图、距离截图和示例 JSON。新测量默认写入 `outputs/`，其中 `latest_distances.json` 为最新距离。离线测试（不接相机或电机）：

```bash
python3 -m unittest -v test_frames test_depth_coordinates
```
