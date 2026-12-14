# 第一阶段｜从灰度图到可评估的 CNN

## 从原始数据到 batch

`splits.py` 决定每张图的标签和划分。先去重再分层，比对同一份验证集才有意义。`data.py` 中的 `NeuClsDataset` 用索引返回一张图像与整数类别，`DataLoader` 把多个样本堆成 `[B, 1, 96, 96]` 的输入与 `[B]` 的 `int64` 标签。训练集每轮洗牌，验证集用固定顺序。`seed` 控制初始化、DataLoader 洗牌和训练增强，设备及依赖版本见运行目录的 `environment.json`。跨设备和 PyTorch 版本允许数值差异。[PyTorch 可复现性说明](https://docs.pytorch.org/docs/2.14/notes/randomness.html)

原始 8 位灰度值除以 255 得到 `[0,1]` 后做 $(x-0.5)/0.5$，输入约在 `[-1,1]`。这是固定变换，未从验证集或测试集估计统计量。96×96 降低 CPU 成本，也可能损失细小裂纹。训练时以 0.5 的概率分别水平与垂直翻转。我们假设这些方向变化保持缺陷类别，后续需要在同一验证集消融验证这一假设。单图预测和验证都使用同一套确定性预处理。

## 卷积与形状

卷积层为每个输出通道学习一组有限空间范围的权重。PyTorch 的 `Conv2d` 做互相关，可把一个输出项写作 $z_{o,h,w}=\sum_{c,i,j} W_{o,c,i,j} x_{c,sh+i-p,sw+j-p}$，其中 $s$ 是步幅，$p$ 是填充。在所有空间位置复用 $W$，纹理检测器可响应不同位置的相似局部结构。

| 阶段 | 单样本形状 | 作用 |
| --- | --- | --- |
| 输入 | `1 × 96 × 96` | 单通道灰度图 |
| 第一个卷积块 | `16 × 24 × 24` | 步幅 2 卷积和最大池化各缩小一次 |
| 第二个卷积块 | `32 × 12 × 12` | 更多通道组合局部响应 |
| 第三个卷积块 | `64 × 2 × 2` | 卷积后做 2×2 自适应平均池化 |
| 展平和线性分类头 | `6` | 每类一个 logit |

首层卷积核参数量是 $16\times1\times3\times3=144$。每个 BatchNorm 学习每通道的缩放和平移，共 $2C$ 个参数。Linear 的权重与偏置是 $256\times6+6$。按三组卷积、三组 BN 和分类头加总为 24,950 个可训练参数。ReLU、池化、Dropout 均无可训练权重。检查 `models.py` 对照形状和参数计算。

## 交叉熵和反向传播

对于真实类别 $y$，令 logits 为 $z_1,\ldots,z_K$。单样本损失为

$$
\ell=-\log p_y=\operatorname{logsumexp}(z)-z_y,\qquad p_k=\frac{e^{z_k}}{\sum_j e^{z_j}}.
$$

对 $z_k$ 求导得到 $\partial\ell/\partial z_k=p_k-\mathbf{1}_{k=y}$。一个真实类概率很低的样本，会对真实类 logit 提供较大的负梯度。`CrossEntropyLoss` 直接接收 logits 和类别索引并计算稳定的 log-softmax。`predict` 在读取 logits 后做 softmax，得到六个类别的概率。[CrossEntropyLoss 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.CrossEntropyLoss.html)

若末层 $z=Wh+b$ 且 $g=p-e_y$，则 $\nabla_W\ell=gh^\top$，$\nabla_b\ell=g$，$\nabla_h\ell=W^\top g$。反向传播把 $\nabla_h\ell$ 沿前面的池化、ReLU、BN 和卷积逐层传递。某个卷积权重在多个位置复用，它的梯度加总所有对应位置和 batch 样本的贡献。`loss.backward()` 通过 PyTorch autograd 完成这些链式求导。[PyTorch 自动微分教程](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial)

在 `engine.py` 找到每步的五个动作。`zero_grad` 清掉上一批梯度，`model(images)` 前向得到 logits，`criterion` 计算平均交叉熵，`loss.backward()` 写入 `.grad`，`optimizer.step()` 更新参数。首步记录 `features.0.weight` 的梯度 L2 范数和更新前后差值 L2 范数。两者都大于零，直接对应梯度传到首层且优化器改写了权重。

## 优化器、状态和过拟合

SGD 的基本更新是 $\theta\leftarrow\theta-\eta g$。AdamW 维护一阶动量 $m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t$ 与二阶动量 $v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2$。把二者分别除以 $1-\beta_1^t$ 和 $1-\beta_2^t$ 得到 $\hat m_t$ 和 $\hat v_t$，更新可写成

$$
\theta_t=(1-\eta\lambda)\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

第一项收缩权重，第二项按梯度历史自适应调整各坐标步幅。`train.py` 的优化器持有 CNN 所有可训练张量，所以卷积核、BN 的 `weight` 和 `bias`、分类层参数都会收到更新。BN 的 `running_mean`、`running_var` 是缓冲区，由 `train()` 模式的前向更新，也存入 `state_dict`。`eval()` 使用这些统计量并关闭 Dropout，`torch.inference_mode()` 关闭自动微分。验证需要同时控制这两种状态。[AdamW 论文](https://arxiv.org/abs/1711.05101)

训练 loss 持续下降，同时验证 loss 持续恶化或 Macro-F1 回落，是过拟合的常见迹象。个别轮次波动还可能来自小验证集、学习率或 BN 统计未稳定。这里每轮训练指标来自训练模式下不断变化的权重和增强样本，验证指标来自训练结束后的固定权重。若需要精确分析训练与验证差距，可用同一 checkpoint 和确定性预处理分别重算两套指标。

## 如何读实验产物

Accuracy 是正确样本数除以总数。混淆矩阵用行表示真实类、列表示预测类。对某类，Precision 衡量该列有多少正确，Recall 衡量该行有多少被识别，$F1=2TP/(2TP+FP+FN)$。Macro-F1 对六类等权求均值。分母为零时记零。`metrics.py` 先累加全划分混淆矩阵再算 F1，且按 batch 样本数加权汇总 loss。

1. 先执行 `python -m industrialvision smoke --output runs/learn-smoke`，在 `summary.json` 找到首层梯度和更新量。
2. 运行真实数据命令，查看 `history.csv` 与 `learning_curves.png`，写下训练 loss 和验证 loss 各自的走势。
3. 从 `val_confusion.png` 找出 Recall 最低的类。手算这类的 Recall 和 F1，与 `summary.json` 中的逐类指标核对。
4. 用 `evaluate` 重载 `best.pt` 核验验证结果。最优 checkpoint 由验证 Macro-F1 与 loss 选出，第二阶段确定配置后才使用固定测试集。

## 下一阶段的理论衔接

ResNet 学习 $y=x+F(x;\theta)$。同形状残差块里 $\partial y/\partial x=I+\partial F/\partial x$，恒等支路给梯度提供直接路径。使用 ImageNet 预训练 ResNet18 时，可把灰度复制为三通道，并使用该权重的 ImageNet 均值与标准差处理每一通道。第一阶段 CNN 仍保留灰度单通道方案。[ResNet 论文](https://arxiv.org/abs/1512.03385) · [TorchVision ResNet18 权重和预处理](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

冻结实验只更新新分类头，需要同时控制冻结骨干的 BN 模式，以保持预训练统计量。微调实验解冻选定层，允许特征随钢材纹理域调整，通常给解冻骨干设置比分类头更小的学习率。比较时保持固定划分和同一评价指标，写明各自的输入分辨率、训练预算和可训练参数量。增强消融应在同一架构和划分的两次训练之间只切换增强开关。噪声、模糊和明暗变化的鲁棒性评测还要固定扰动强度和随机种子。
