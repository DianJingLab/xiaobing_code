# fdpose_bringup

日常 Spark 运行请使用项目根目录的 `bash scripts/run_330s.sh`，它会一并启动 Gemini 驱动。ROS launch 是可选入口，只启动感知进程；使用时须另行启动相机驱动并保持 ROS 命名空间和 ROS 域一致。

```bash
# 在已 source ROS 2 Jazzy 和 Orbbec 驱动的 Spark 项目根目录执行
colcon build --symlink-install --base-paths src --packages-up-to fdpose_bringup
source install/local_setup.bash
export ROS_DOMAIN_ID=117
ros2 launch fdpose_bringup fdpose_live.launch.py \
  project_root:="$PWD" serial:=CP2C5630002S frames:=120 \
  output:="artifacts/manual-$(date +%Y%m%d-%H%M%S)"
```

默认发布 `/fdpose_dn110/pose`（原始位姿，平移单位米）。这是相机光学坐标中的测量结果，不是机器人运动指令。
