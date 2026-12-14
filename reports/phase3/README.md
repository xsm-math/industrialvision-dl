# 第三阶段｜NEU-DET YOLO11n 检测

官方档案的 1,800 对 JPEG/XML 全部匹配。去掉一张重复图后，训练、验证、测试分别为 1,259、270、270 张，对应 2,902、670、614 个框。灰度图与同编号分类 BMP 的最大像素 RMSE 为 2.37885。标签用每个 XML object 的类别，VOC 1 基包含坐标转成半开边再归一化为 YOLO 中心和宽高。保留的 81 个 `difficult` 对象也参与评估。[审计](../../experiments/phase3-detection/audit.json) · [官方数据说明](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm)

CPU smoke 在六张验证图上检查 COCO 预训练权重的原始检测头 `6 × 84 × 1029` 有限输出。正式训练从该权重开始，在 GTX 1660 Ti 完成 32 轮，输入 224×224，batch 16，AdamW，约 311.12 秒，未融合模型有 2,606,098 个参数。验证 mAP@0.5:0.95 的峰值在第 29 轮。[CPU smoke](../../experiments/phase3-detection/cpu-smoke.json) · [实际训练记录](../../experiments/phase3-detection/training.json) · [逐轮日志](../../experiments/phase3-detection/history.csv)

## 固定划分独立评估

| 划分 | 图像 | 框 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 验证 | 270 | 670 | 0.5195 | 0.6481 | 0.6444 | 0.3541 |
| 测试 | 270 | 614 | 0.5833 | 0.6814 | 0.6769 | 0.3725 |

AP 使用置信度下限 0.001 和 NMS IoU 0.7，Precision 与 Recall 采用 Ultralytics 标准验证的 F1 工作点。龟裂在测试集的 AP@0.5 仅为 0.3439，压入氧化铁皮为 0.3982，低于斑块的 0.8691。较松与严格 IoU 的 mAP 相差约 0.30，定位精度仍有改善空间。[验证分数](../../experiments/phase3-detection/validation.json) · [测试与逐类分数](../../experiments/phase3-detection/test.json) · [Ultralytics 验证说明](https://docs.ultralytics.com/modes/val)

测试图全量预测后，以 `conf=0.25`、同类且 `IoU ≥ 0.5` 做一对一匹配，得到 402 个匹配、247 个误检、212 个漏检。图例包含每主类一张代表预测图、6 张误检图、6 张漏检图。图像在本地 `runs/detection-test-native/cases/`，清单含对应来源和错误数。这一固定阈值的案例统计使用独立匹配规则。[案例清单](../../experiments/phase3-detection/cases.json)

框架首次把包含 `lvis` 字符的绝对路径误判为 LVIS，外部评估分支报告缺少 LVIS 标注。生成的 YAML 改用显式路径列表，使用相同数据清单与权重完成原生复评，两次四项指标和逐类分数相同。[复现实验](../../docs/reproduce.md)
