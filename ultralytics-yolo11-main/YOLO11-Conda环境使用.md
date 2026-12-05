# YOLO11 Conda 环境

创建日期：2026-11-11。环境名：yolo11。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate yolo11
unset PYTHONPATH
cd /home/fan/桌面/ultralytics-yolo11-main
python train.py
```

训练前请修改 train.py 中的数据集路径、模型配置和训练参数。
`unset PYTHONPATH` 仅影响当前终端，避免系统 ROS 的 Python 包混入环境。
IDE 解释器：`/home/fan/anaconda3/envs/yolo11/bin/python`。

主要版本：Python 3.11.14，torch 2.8.0+cu129，torchvision 0.23.0+cu129，timm 1.0.25，mmengine 0.10.4，NumPy 1.26.4，OpenCV 4.11.0.86，setuptools 78.1.0。
Triton 使用 PyTorch 2.8 配套的 3.4.0，未按说明降级为 3.2.0。
本地 ultralytics 8.3.9 已以 editable 模式安装，直接使用项目的自定义源码。
已安装说明中的常用依赖，并补装 easydict。

已验证：依赖检查、RTX 5080 上的 YOLO11n 示例图片推理，以及合成数据损失计算和反向传播。
推理验证使用随机初始化模型，仅验证环境运行；未执行真实数据集训练。

尚未安装可选的 MMCV CUDA 算子和 Mamba、DCNv3/DCNv4、SMPConv、KAT、DSCN、SFS 等特殊编译扩展。使用对应改进模型时需另行配置。
原项目 test_env.py 会同时导入许多可选扩展，不能用于判断基础 YOLO11 环境是否可用。

完整版本：requirements-conda-yolo11.txt；Conda 导出：environment-conda-yolo11.yml。
后续安装包可使用 `python -m pip install -c constraints-yolo11.txt 包名` 保护关键依赖版本。
原 .venv 环境仍保留。
