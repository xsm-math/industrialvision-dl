# 第五阶段｜ONNX 与 FastAPI 验收

部署权重是验证集预先选定的无增强 ResNet18 微调配置，种子 42、epoch 7。FP32 ONNX opset 18 使用动态 batch，空间尺寸 96×96。`onnx.checker` 结构校验通过，模型为单文件 **44,804,727 字节**，对应训练 checkpoint 为 44,788,043 字节。[模型元数据](../../experiments/phase5-deployment/metadata.json)

| 一致性检查 | 实测 |
| --- | ---: |
| 全量测试图 top-1 一致 | 270 / 270 |
| 最大 logit 绝对差 | 1.90735 × 10⁻⁵ |
| 最大概率绝对差 | 1.90735 × 10⁻⁶ |
| ONNX 测试 Accuracy / Macro-F1 | 99.63% / 0.99630 |

每个 logit 均满足 `atol=1e-4, rtol=1e-4`。CPU 为 Ryzen 7 4800H，4 线程，batch 1。每组预热 20 次，记录 100 次。后端为 `CPUExecutionProvider`。[数值与设备记录](../../experiments/phase5-deployment/verification.json)

| 计时范围 | p50 | p95 |
| --- | ---: | ---: |
| PyTorch 前向 | 19.41 ms | 24.01 ms |
| ONNX Runtime 前向 | 3.24 ms | 4.01 ms |
| ONNX Runtime 加解码、预处理与 softmax | 4.93 ms | 5.31 ms |

实测本机 HTTP 路由 `/health`、`/docs`、`/openapi.json` 均返回 200。上传验证图 `Cr_257.bmp` 返回 `crazing` 与 6 类概率，和直接 ONNX 推理一致。无效文件返回 422，超过上传字节限制返回 413。测试服务已关闭。ONNX 文件和元数据在本地 `runs/deployment/`，可用 `serve` 原地启动演示。[真实 HTTP 验收记录](../../experiments/phase5-deployment/http-verification.json) · [启动命令](../../docs/reproduce.md)
