# 第二阶段｜从卷积基线到 ResNet18 迁移学习

`models.py` 里的 `TransferResNet18` 从 ImageNet1K_V1 初始化骨干，将旧的线性层换成 Dropout 和 `Linear(512, 6)`。`data.py` 把灰度图复制到三个通道，各通道再分别做 ImageNet 标准化。五种配置都训练 96×96 输入，压缩了训练成本，同时偏离了预训练默认的 224×224 裁剪设置。网络的全局平均池化处理不同空间尺寸。[ResNet18 权重与预处理](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

残差块先学习 $F(x)$，再计算 $y=x+F(x)$。同形状时梯度包含恒等项 $I$。需要降采样或改变通道数的块用投影支路匹配形状。把残差恒等项和卷积的梯度路径画在同一张图上，随后找 TorchVision 的 `layer1` 到 `layer4`。 [ResNet 论文](https://arxiv.org/abs/1512.03385)

- 冻结实验的 AdamW 只接收分类头的 3,078 个参数。训练模式下骨干仍使用预训练 BN 均值与方差。头部 Dropout 仍会采样。
- 微调实验解冻 `layer4`，分类头用 0.001，骨干这组在两种方案中分别用 0.0002、0.00005。`layer4` 的参数可通过梯度更新，其 BN 缓冲区随前向更新。`layer1` 到 `layer3` 仍冻结。
- 对照实验把主微调配置的 `augment` 改为 `false`。增强开启时，水平翻转、垂直翻转各为 0.5，并以 0.5 概率使用 0.85–1.15 的随机亮度倍数。估计的是这套增强组合的联合效应。

`train.py` 的 `ReduceLROnPlateau` 监控验证 Macro-F1。绝对提升阈值 0.001，连续两轮达不到新提升时，各组学习率乘 0.5。选择 checkpoint 时用精确的验证 Macro-F1，再用验证交叉熵打破平局。四轮都没有更好的 checkpoint 时早停。因此 F1 已达到平台、交叉熵继续改善的过程中，调度与早停可以在不同轮次触发。

`classification --stage select` 对同一验证集训练每个配置的三个种子。先写 `selection.json`，再运行 `--stage test`。均值和样本标准差描述随机初始化和训练顺序的变动，三个种子共享同一个测试集。验证 loss 从较低点持续升高而训练 loss 继续降低时，检查过拟合。验证分数接近满分时，比较逐类错误、loss、运行成本和后续扰动测试更能看出实际差别。

动手核对 `tests/test_transfer.py`。在一次 forward/backward 前后，分别检查早期卷积层梯度、`layer4` 的 BN 缓冲区以及分类层梯度。用 `history.csv` 区分单轮验证波动、学习率降低和早停触发。
