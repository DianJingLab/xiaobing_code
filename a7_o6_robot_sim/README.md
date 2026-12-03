# A7 + O6 机器人仿真模型

- `ros2_ws/src/a7_o6_description/`：ROS 2 Jazzy 整机描述包，含双 A7、双 O6、三台相机的 URDF、网格、安装配置和 RViz 启动文件。主文件为 `urdf/a7_o6_full.urdf`（相对描述包）。
- `mujoco/a7_o6_dn110.xml`：可直接加载的 MuJoCo 场景，包含机器人、桌面和 DN110 管件。同目录附带模型引用的网格和管件源 STL；无需复制训练权重。

在本目录预览（仅仿真，不连接实机驱动）：

```bash
bash ros2_ws/src/a7_o6_description/view_model.sh
# 或使用已安装 MuJoCo 的 Python 环境：
python3 -m mujoco.viewer --mjcf=mujoco/a7_o6_dn110.xml
```

URDF 的上游模型资产授权仍待确认，公开发布前请先核实。模型来源与已有验证记录见描述包的 `provenance/` 和 `validation/`。
