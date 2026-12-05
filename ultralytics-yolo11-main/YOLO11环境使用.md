# YOLO11 本机环境

安装日期：2026-11-11。

## 启动

```bash
cd /home/fan/桌面/ultralytics-yolo11-main
source .venv/bin/activate
unset PYTHONPATH
python train.py
```

`unset PYTHONPATH` 仅对当前终端生效，用于避免系统 ROS 的 Python 包混入此环境。
开始训练前，请先修改 train.py 中的数据集路径、模型配置和训练参数。原始脚本未修改。
IDE 解释器选择 `/home/fan/桌面/ultralytics-yolo11-main/.venv/bin/python`。

## 主要版本

- Python 3.11.14
- torch 2.8.0+cu129 / torchvision 0.23.0+cu129
- CUDA 运行库 12.9，显卡 RTX 5080
- 本地 ultralytics 8.3.9，以 editable 模式安装，源码修改直接生效
- timm 1.0.25 / mmengine 0.10.4
- Triton 3.4.0（PyTorch 2.8.0 配套版本）
- NumPy 1.26.4 / OpenCV 4.11.0.86

已安装使用说明中的常用额外依赖以及实际导入需要的 easydict。
完整版本见 requirements-yolo11-installed.txt。后续安装依赖可使用 `pip install -c constraints-yolo11.txt 包名`，防止关键版本被替换。

## 已验证

- RTX 5080 CUDA 张量运算及反向传播。
- 项目本地源码导入。
- YOLO11n 从 YAML 构建，使用项目 bus.jpg 完成 GPU 推理（随机初始化权重，仅验证运行）。
- YOLO11n 使用合成标签完成损失计算和 GPU 反向传播。
- 清空 PYTHONPATH 后 pip check 通过。

## 可选模块

未安装 MMCV 的 CUDA 算子以及 Mamba、DCNv3/DCNv4、SMPConv、KAT、DSCN、SFS 等特殊编译扩展。这些只在对应改进模型中需要，基础 YOLO11 已通过验证。
原项目 test_env.py 同时导入所有这些可选扩展，因此不能作为基础环境是否可用的判断依据。
没有下载预训练权重或运行真实数据集训练。
