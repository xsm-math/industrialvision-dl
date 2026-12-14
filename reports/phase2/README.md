# 第二阶段｜NEU-CLS 分类比较

在 GTX 1660 Ti 上训练 5 个配置，每个配置跑种子 42、123、2027，共 15 次。所有运行使用同一份去重后 `1259 / 270 / 270` 划分、96×96 输入、AdamW、batch 32 和最多 14 轮。7 次运行触发早停。图像增强与随机初始化由各训练种子控制，三个种子共享同一批测试图。[训练配置](../../configs/classification_suite.yaml) · [选择与 checkpoint 哈希](../../experiments/phase2-classification/selection.json)

## 实测结果

下表是三个种子的均值。CPU 延迟用同一张预处理图、4 线程、batch 1，预热 20 次后记录 100 次前向。表中延迟是各运行中位数的均值。GPU 训练耗时包括逐轮验证与保存 checkpoint。

| 配置 | 总参数 / 可训练 | 验证 Accuracy | 验证 Macro-F1 | 测试 Accuracy | 测试 Macro-F1（均值 ± 样本 SD） | GPU 训练秒数 | CPU 前向 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A Simple CNN，从零训练 | 24,950 / 24,950 | 96.54% | 0.96579 | 95.93% | 0.95949 ± 0.00358 | 38.72 | 0.50 |
| B ResNet18，冻结骨干 | 11,179,590 / 3,078 | 97.65% | 0.97667 | 98.27% | 0.98271 ± 0.00428 | 46.87 | 19.42 |
| C ResNet18，微调 `layer4` | 11,179,590 / 8,396,806 | 100.00% | 1.00000 | 99.75% | 0.99753 ± 0.00428 | 32.30 | 19.28 |
| 微调，骨干 LR 0.00005 | 11,179,590 / 8,396,806 | 100.00% | 1.00000 | 99.75% | 0.99753 ± 0.00428 | 39.78 | 19.60 |
| 微调，无增强 | 11,179,590 / 8,396,806 | 100.00% | 1.00000 | 99.75% | 0.99753 ± 0.00214 | 37.35 | 19.67 |

[逐种子训练与测试结果](../../experiments/phase2-classification/comparison.csv) · [统计汇总](../../experiments/phase2-classification/aggregate.csv) · [逐类别 Precision、Recall、F1](../../experiments/phase2-classification/per_class.csv)

主微调配置的平均最佳验证 loss 为 0.002756，骨干学习率降低至 0.00005 后为 0.006774。关闭增强的微调配置平均最佳验证 loss 为 0.001404，在验证 Macro-F1 并列时胜出。选模规则在测试前固定，部署使用预先指定的种子 42 和该种子的第 7 轮 checkpoint。它在测试集上正确 269/270，Macro-F1 为 0.99630。唯一错分是一张划痕被判为夹杂。微调三组测试均值接近上限，每组累计两次错误预测，三个种子中的错误分布不同。该配置的干净分数适用于此 NEU 划分，强噪声下的表现另见鲁棒性报告。[扰动实验](../phase4/README.md)

## 学习曲线和混淆矩阵

种子 42 的代表图可以逐一查看。全部 15 次训练的逐轮学习率、loss、Accuracy 和 Macro-F1 均留存。

| 配置 | 学习曲线 | 验证矩阵 | 测试矩阵 |
| --- | --- | --- | --- |
| CNN | [曲线](cnn-learning.png) | [验证](cnn-val.png) | [测试](cnn-test.png) |
| 冻结 ResNet18 | [曲线](resnet-frozen-learning.png) | [验证](resnet-frozen-val.png) | [测试](resnet-frozen-test.png) |
| 微调 ResNet18 | [曲线](resnet-finetune-learning.png) | [验证](resnet-finetune-val.png) | [测试](resnet-finetune-test.png) |
| 微调低 LR | [曲线](resnet-finetune-low-lr-learning.png) | [验证](resnet-finetune-low-lr-val.png) | [测试](resnet-finetune-low-lr-test.png) |
| 微调无增强 | [曲线](resnet-finetune-noaug-learning.png) | [验证](resnet-finetune-noaug-val.png) | [测试](resnet-finetune-noaug-test.png) |

`classification --stage select` 和 `classification --stage test` 是两次独立命令。GPU 上严格确定性模式对 CNN 的 2×2 自适应平均池化反传缺少内核，代码使用等价的分块取均值实现。原 Windows CPU checkpoint 在当前评估入口继续可读。运行条件与命令见复现说明。[复现实验](../../docs/reproduce.md) · [PyTorch 确定性操作](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html)
