# A7＋O6＋三台相机：统一整机 URDF

主文件为 `urdf/a7_o6_full.urdf`。这是一棵完整的机器人树，包含机身、两条 A7 机械臂、两只灵心巧手 O6，以及眼部 Gemini 335L 和左右腕 Gemini 2 的固定坐标系。

两条机械臂各保留 7 个独立旋转关节，两只 O6 各保留 6 个独立关节和 5 个手指联动关节。整机共 26 个独立关节、10 个 mimic 联动关节，全部保留厂商的关节名、轴向、零位、范围、惯量和碰撞体。没有把另一条机械臂或手指固定。

相机外壳已经包含在机身和腕部连接件的 CAD 网格中，原有装配惯量也保留；新增的是固定安装和光学坐标系，不重复叠加外壳、支架或质量。头部相机连接 `base_base_link`，两台腕部相机分别连接 `arm_left_L7_Link` 和 `arm_right_R7_Link`。三台相机均固定安装，没有虚构云台关节。位姿沿用已按眼部和腕部连接件修正的 `config/camera_mounts.json`，尚不是实机标定结果。

## 在桌面查看

以下命令从 `a7_o6_robot_sim/` 目录执行。

```bash
bash ros2_ws/src/a7_o6_description/view_model.sh
```

首次运行会编译这个描述包，然后打开 RViz 和关节滑块。可分别调整双臂和双手；手指末节按 mimic 关系联动。界面只发布模型关节状态，不启动实机驱动，不发布电机目标。预览使用本机 ROS domain 88 和 `/a7_model/` 命名空间；TF 也在该命名空间下。

也可手动构建和启动：

```bash
source /opt/ros/jazzy/setup.bash
cd ros2_ws
colcon build --packages-select a7_o6_description
source install/setup.bash
ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 ros2 launch a7_o6_description display.launch.py
```

相机光学帧包括 `camera_head_rgb_optical`、`camera_head_depth_optical`，以及两侧 `camera_<left_wrist|right_wrist>_camera_color_optical_frame` 和 `camera_<left_wrist|right_wrist>_camera_left_ir_optical_frame`。另保留六个 `camera_<位置>_<rgb|depth>_image_frame`，对应既有 MuJoCo 渲染使用的 8 mm 视点偏移；实机相机数据应使用其驱动与标定定义的光学帧。

URDF 定义相机的安装与坐标，不提供 RGB/深度图像采集节点。RViz 的 TF 显示项可查看安装坐标系；图像需另接相机驱动或仿真图像源。

## 来源与验证

整机使用厂商 `linker-sim-assets` 的 `a7_o6_dc`，修订 `e6bcf44ff0203534e14500cb836f57e9f9492292`。`provenance/` 保存原始 URDF、manifest、recipe、源文件和所有网格的 SHA-256。网格全部随本包提供，URDF 使用 `package://a7_o6_description/meshes/`，不依赖原厂仓库的相对目录。上游资产许可证尚待确认，未重新声明授权。

`validation/report.json` 记录树结构、关节数、mimic 关系、网格完整性、惯量以及 41 组双臂/双手姿态下的全坐标系正运动学校验。对照对象是未冻结关节的原始整机 MJCF 加上已修正的三台相机坐标系；`validation/check_urdf.txt` 保存 ROS 解析结果。验证不包含实机运动或相机外参标定。

`validation/ros_loading.json` 记录实际 ROS 2 加载结果：26 个滑块逐一更新后，发布 36 个关节角；10 个 mimic 关系、77 个 TF（含 33 个相机相关帧）均通过检查。检查在独立本机域运行，已关闭测试节点。

`validation/full_robot.png` 为直接导入交付 URDF 的静态零位预览。渲染工具临时用 Assimp 将 GLB 视觉网格转换为 OBJ，供不支持 GLB 的 MuJoCo URDF 导入器使用；交付 URDF 和原始网格没有因此改写。工具额外需要 Pillow 和系统 Assimp 库。

离线生成和验证工具在 `tools/`，需工作目录中的 NumPy、MuJoCo 环境和对应原始资产。仅运行描述包或 RViz 不需要这些 Python 依赖。早期 `a7_l6_assembly` 包保留供追溯，新的完整模型使用本包。
