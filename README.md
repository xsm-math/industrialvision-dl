# IndustrialVision-DL

用公开 NEU 钢板表面缺陷数据做分类、检测和本地推理验收。

| 任务 | 已存实验结果 | 证据 |
|---|---|---|
| ResNet18 分类 | 固定测试集正确 **269/270** | [分类对照](reports/phase2/README.md) |
| YOLO11n 检测 | 固定测试集 **mAP@0.5 = 0.6769** | [检测指标 JSON](experiments/phase3-detection/test.json) |
| ResNet18 FP32 推理 | 同机 CPU 4 线程单张模型前向 p50 **19.41 → 3.24 ms**；270/270 预测一致 | [部署验收 JSON](experiments/phase5-deployment/verification.json) |

计时不含 HTTP，也不是 YOLO 的推理耗时。数据集不含正常品和生产批次信息，固定测试集成绩不代表现场良率。仓库不包含原始图像、标注文件或模型权重；按说明从数据提供方获取。

[复现指南](docs/reproduce.md) · [数据来源](docs/data.md) · [FastAPI 验收](experiments/phase5-deployment/http-verification.json)

## 实现概览

基于深度学习的工业表面缺陷检测与鲁棒性优化。使用东北大学 NEU-CLS 训练六分类 CNN 与 ResNet18，使用 NEU-DET 训练 YOLO11n。工程涵盖分层去重、预训练微调、固定划分评测、合成扰动和 ONNX Runtime 本地图片预测。[数据来源与获取说明](docs/data.md)

## 环境

推荐 Python 3.11。CPU 安装使用配套的 PyTorch 和 TorchVision wheel。以下命令均从仓库根目录执行。

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\Activate.ps1
```

若 `py -3.11` 找不到已安装的解释器，运行 `py -0p`，用 Python 3.11 的可执行文件绝对路径执行 `-m venv .venv`。已有本项目 `.venv` 时可直接开始运行。若 PowerShell 无法执行激活脚本，将下面命令的 `python` 换成 `.\.venv\Scripts\python.exe` 即可。

**Linux**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[dev]'
source .venv/bin/activate
```

```text
python -m industrialvision devices
python -m pytest -q
python -m industrialvision smoke --output runs/synthetic-smoke
```

设备选项为 `cpu`、`cuda`、`mps` 和 `auto`。`auto` 按 CUDA、MPS、CPU 的顺序选择当前 PyTorch 环境可用的设备。CPU wheel 只提供 CPU。安装相应加速版 wheel 的命令见 [PyTorch 版本安装说明](https://pytorch.org/get-started/previous-versions/)。

在 CPU 环境中安装检测 smoke 和部署的可选依赖。

```text
python -m pip install -e '.[dev,detect,deploy]'
```

本次分类对比和完整检测训练使用 CUDA 12.6 wheel。Windows 可建立独立的第二个环境。

```powershell
py -3.11 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv-gpu\Scripts\python.exe -m pip install -e '.[detect]'
```

Linux 使用 `python3.11 -m venv .venv-gpu`，然后把以上解释器路径替换为 `.venv-gpu/bin/python`。

## NEU-CLS 训练与验证

按[数据获取说明](docs/data.md)解压官方 NEU-CLS，再执行以下命令。`prepare` 在目录与数据匹配时会复现已保存的清单。

```text
python -m industrialvision prepare --root data/raw/NEU-CLS --output experiments/splits/neu_cls_seed42.csv --seed 42
python -m industrialvision train --config configs/neu_cls_cpu.yaml --output runs/neu-cls-cpu
python -m industrialvision evaluate --config configs/neu_cls_cpu.yaml --checkpoint runs/neu-cls-cpu/best.pt --split val --output runs/neu-cls-cpu-eval
python -m industrialvision predict --checkpoint runs/neu-cls-cpu/best.pt --image data/raw/NEU-CLS/Cr_257.bmp
```

每次训练输出配置、环境版本、逐轮指标、学习曲线、最佳验证混淆矩阵和 `best.pt`。验证集 Macro-F1 优先决定最佳 epoch，同分比较验证 loss。`evaluate` 默认读取验证集。完整对比通过 `classification --stage select` 与 `--stage test` 依序执行。检测转换、噪声评测和部署命令见复现说明。[完整复现步骤](docs/reproduce.md)

## 第一阶段结果

Windows CPU 上从随机初始化训练 8 轮。第 6 轮 checkpoint 对 270 张验证图像的复评结果如下。

| 模型 | 训练样本 | 参数量 | 最佳轮次 | 验证 Loss | 验证 Accuracy | 验证 Macro-F1 | 训练与逐轮验证耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Simple CNN，96×96，AdamW | 1,259 | 24,950 | 6 | 0.2246 | 92.22% (249/270) | 0.9225 | 26.63 s |

麻点类召回率是 33/45，其中 9 张被识别成夹杂。样本来自裁剪后已知含缺陷的单一公开数据集，当前数据缺少正常品与生产批次标签。验证结果代表固定划分上的六分类表现。[实验报告](reports/phase1/README.md) · [逐轮记录](experiments/phase1-neu-cls-cpu/history.csv) · [学习笔记](docs/learning/01-cnn-training.md)

## 完整实验结果

| 阶段 | 实测结果 | 记录 |
| --- | --- | --- |
| 分类对比 | 5 配置 × 3 种子。验证选定的微调版在 270 张测试图上正确 269 张，Accuracy 99.63% | [分类比较](reports/phase2/README.md) |
| 目标检测 | YOLO11n 在 270 张测试图上 mAP@0.5 = 0.6769，mAP@0.5:0.95 = 0.3725 | [检测实验](reports/phase3/README.md) |
| 鲁棒性 | 15 个 checkpoint 在干净图和 10 种扰动强度下评估 | [鲁棒性实验](reports/phase4/README.md) |
| ONNX 和 FastAPI | 对验证选中的分类器完成 CPU 数值校验和本地 HTTP 预测 | [部署验证](reports/phase5/README.md) |

中文笔记依次解释[卷积与反向传播](docs/learning/01-cnn-training.md)、[ResNet 迁移学习](docs/learning/02-transfer-learning.md)、[检测与 mAP](docs/learning/03-object-detection.md)、[扰动与消融](docs/learning/04-robustness.md)、[ONNX 部署](docs/learning/05-onnx-deployment.md)。分类和检测结果均来自 NEU 数据的固定划分。实际生产数据需要单独采集验证。

## 项目结构

| 位置 | 内容 |
| --- | --- |
| `configs/` | CPU 真实训练和合成 smoke 配置 |
| `src/industrialvision/` | 数据审计、模型、训练、评测、推理与 CLI |
| `tests/` | 单元与端到端测试 |
| `experiments/` | 固定划分与真实实验记录 |
| `reports/` | 实验报告与可视化 |
| `docs/learning/` | 中文算法与工程学习笔记 |
| `data/`、`runs/` | 本地原始数据、运行产物和权重 |
