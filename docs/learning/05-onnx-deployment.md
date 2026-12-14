# 第五阶段｜ONNX Runtime 与本地图片预测

部署配置由第二阶段验证集的模型排序确定，按预先指定的种子 42 取 checkpoint。`export-onnx` 使用 `torch.onnx.export` 把同一个 PyTorch 模型的参数与前向图写入 ONNX。输入是 `[B, C, H, W]` 的 `float32`，空间分辨率与通道数固定，batch 维可变，输出是 `B×6` logits。文件旁的 `metadata.json` 记录类别顺序、归一化、模型哈希、opset 和权重来源。 [PyTorch ONNX 导出说明](https://docs.pytorch.org/docs/stable/onnx_export.html)

用同一预处理张量分别调用 PyTorch 和 `CPUExecutionProvider`。逐元素检验 $|z_{ort}-z_{torch}|\leq10^{-4}+10^{-4}|z_{torch}|$，同时检查 270 张测试图的 top-1，并比较概率。数学上 softmax 先减最大值再指数化，避免大 logits 溢出，类别排序保持不变。导出和预测都没有梯度或参数更新。

`verification.json` 的基准测试先预热，再用相同的单张输入与 CPU 线程数计时。p50 代表一半调用不超过的延迟，p95 更能看到慢调用。模型前向时间与包含解码和预处理的时间分别记录。重启、HTTP、并发负载和机器环境都影响用户实际看到的延迟。[ONNX Runtime 线程配置](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)

`api.py` 只加载一次推理会话。`POST /predict` 读 multipart 图像，返回 `label` 和六类概率，`GET /health` 供检查模型是否就绪。使用 `/docs` 的文件上传或 `predict-onnx` 本地命令演示。输出分数是模型对六个已知缺陷类的相对概率，实际部署仍要评估校准、无缺陷图像和分布外输入。 [FastAPI 文件上传](https://fastapi.tiangolo.com/tutorial/request-files/)
