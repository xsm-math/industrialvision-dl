# 第一阶段实验报告｜NEU-CLS Simple CNN

2026-11-18 在 Windows 10、AMD Ryzen 7 4800H 上验收。环境为 Python 3.11.18、PyTorch 2.14.1+cpu、TorchVision 0.29.1+cpu，使用 4 个 PyTorch CPU 线程。主机上的 CUDA 版 PyTorch 能识别 GTX 1660 Ti。本实验使用仓库内独立的 CPU 环境。[环境记录](../../experiments/phase1-neu-cls-cpu/environment.json) · [已安装版本](../../experiments/phase1-neu-cls-cpu/packages-windows-cpu.txt)

## 数据与训练

官方归档包含 1,800 张 `200×200` 灰度 BMP。准备脚本识别一组完全重复的像素，保留 `Pa_101.bmp` 并排除 `Pa_105.bmp`。去重后最小的 32×32 缩略图 RMSE 为 3.2506 灰度级，阈值 3.0 内有 0 对候选。按类分层后，训练、验证、测试分别为 1,259、270、270。切分、初始化和训练的种子均用 42。训练与 checkpoint 选择只用前两个划分。[官方数据页](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm) · [数据审计](../../experiments/splits/neu_cls_seed42.audit.json)

Simple CNN 从随机初始化开始。使用 96×96 灰度输入、随机水平与垂直翻转、CrossEntropyLoss、AdamW、batch size 32、固定学习率 0.001、weight decay 0.0001 和 Dropout 0.15。训练 8 轮。首个真实 batch 的第一层卷积 `features.0.weight` 梯度 L2 范数为 1.911042，优化器更新前后差值 L2 范数为 0.01199975。[本次配置](../../experiments/phase1-neu-cls-cpu/config.yaml) · [完整训练汇总](../../experiments/phase1-neu-cls-cpu/summary.json)

## 验证集结果

按验证 Macro-F1 最大、同分时验证 loss 最小、再同分时取最早 epoch 的规则选择 `best.pt`。从文件重载后在完整的 270 张验证图上独立复评，loss、指标和混淆矩阵与训练时的记录完全相同。按相同配置独立重跑，8 轮的非计时指标和 checkpoint 中的 20 个张量逐元素一致，两个 checkpoint 文件的 SHA-256 也一致。[独立复评](../../experiments/phase1-neu-cls-cpu/validation.json) · [复现核验](../../experiments/phase1-neu-cls-cpu/verification.json)

| 最佳轮次 | 参数量 | 验证 Loss | 验证 Accuracy | 验证 Macro-F1 | 训练与逐轮验证耗时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 / 8 | 24,950 | 0.224599 | 92.22%（249/270） | 0.922451 | 26.63 s |

| 类别 | Precision | Recall | F1 | 验证样本 |
| --- | ---: | ---: | ---: | ---: |
| `crazing` | 97.83% | 100.00% | 98.90% | 45 |
| `inclusion` | 72.88% | 95.56% | 82.69% | 45 |
| `patches` | 100.00% | 100.00% | 100.00% | 45 |
| `pitted_surface` | 94.29% | 73.33% | 82.50% | 45 |
| `rolled_in_scale` | 97.83% | 100.00% | 98.90% | 45 |
| `scratches` | 97.44% | 84.44% | 90.48% | 45 |

麻点共有 12 张错分，其中 9 张被预测为夹杂。划痕的 7 张错分也都流向夹杂。第 7 轮训练 loss 从 0.2934 小幅下降至 0.2908，验证 loss 从 0.2246 上升至 0.4443。第 8 轮训练 loss 也回升。这个变化说明指标受所选轮次影响，仅凭这一条曲线无法判断持续过拟合。[逐轮日志](../../experiments/phase1-neu-cls-cpu/history.csv)

![8 轮训练和验证曲线](learning_curves.png)

![第 6 轮验证集混淆矩阵](val_confusion.png)

## 实际执行的主要命令

下面的 `python` 指仓库内 `.venv`。复跑时将 `--output` 改成新目录，以保留已有运行产物。

```text
python -m pip check
python -m industrialvision devices
python -m pytest -q
python -m industrialvision smoke --config configs/smoke.yaml --output runs/synthetic-smoke
python -m industrialvision prepare --root data/raw/NEU-CLS --output experiments/splits/neu_cls_seed42.csv --seed 42
python -m industrialvision train --config configs/neu_cls_cpu.yaml --output runs/neu-cls-cpu
industrialvision evaluate --config configs/neu_cls_cpu.yaml --checkpoint runs/neu-cls-cpu/best.pt --split val --output runs/neu-cls-cpu-eval
python -m industrialvision predict --checkpoint runs/neu-cls-cpu/best.pt --image data/raw/NEU-CLS/Cr_257.bmp
python -m industrialvision train --config configs/neu_cls_cpu.yaml --output runs/neu-cls-cpu-repeat
```

最终 pytest 结果为 `13 passed in 8.87s`，静态检查和格式检查通过。测试涉及模型形状和梯度、灰度归一化、像素校验、分层去重、指标计算、设备选择、合成训练、checkpoint 复评及训练对测试集的隔离。CPU smoke 使用独立生成的图案验证张量、梯度和参数更新。本机 Windows `tar` 解压因 RAR filters 失败，改用 7-Zip 完成归档校验与提取。[数据准备命令](../../docs/data.md)

## 实验边界

本阶段只运行一个模型配置并确定其最佳训练轮次。保留的 270 张测试图在下一阶段确定比较协议后统一评估。单数据源的图像都是已裁剪缺陷，生产批次和无缺陷样本缺失。缩小图像可能丢失细纹，缩略图近重复检查也无法覆盖平移、变形或跨批次相似性。本次实测平台为 Windows CPU。
