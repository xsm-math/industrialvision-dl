# 按顺序复现实验

从仓库根目录运行。先完成 README 的环境安装和数据获取。复跑时给 `--output` 新目录，或在分类协议的验证阶段复用已完成且配置一致的运行记录。以下命令使用本地 CLI，`python` 指已选虚拟环境的解释器。

## 分类对比

`classification --stage select` 只训练与验证。`selection.json` 记录选模准则、全部候选 checkpoint 的 SHA-256 和预先指定的部署 seed。随后 `--stage test` 加载这些 checkpoint 逐一评估锁定测试集并测量 CPU 延迟。

```powershell
& .\.venv-gpu\Scripts\python.exe -m industrialvision classification --stage select --plan configs/classification_suite.yaml --device cuda --output runs/classification
& .\.venv\Scripts\python.exe -m industrialvision classification --stage test --output runs/classification
```

Linux 把解释器路径换成 `.venv-gpu/bin/python` 与 `.venv/bin/python`。纯 CPU 主机使用 `--device cpu`，第一阶段 `configs/neu_cls_cpu.yaml` 提供更短的 CPU 基线。首次使用 ResNet18 时 TorchVision 会下载 `resnet18-f37072fd.pth`。可通过 `TORCH_HOME` 指定 Torch Hub 缓存目录，权重放在其 `hub/checkpoints/` 下。本次初始权重 SHA-256 为 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。[TorchVision 官方权重](https://download.pytorch.org/models/resnet18-f37072fd.pth)

## NEU-DET

安装 `[detect]` 选项并按数据页下载初始权重。CPU smoke 使用六张真实验证图，校验 YOLO 原始检测头输出。训练和评估命令分别使用训练、验证和测试划分。

```text
python -m industrialvision prepare-detection --output data/neu-det-yolo
python -m industrialvision detect --stage smoke --device cpu --output runs/detection-smoke
python -m industrialvision detect --stage train --device cuda --output runs/detection
python -m industrialvision detect --stage evaluate --device cuda --checkpoint runs/detection/fit/weights/best.pt --split val --output runs/detection-val
python -m industrialvision detect --stage evaluate --device cuda --checkpoint runs/detection/fit/weights/best.pt --split test --save-cases --output runs/detection-test
```

检测案例图在 `runs/detection-test/cases/` 中。若当前只有 CPU，可先执行数据转换与 smoke。训练命令也接受 `--device cpu`，完整训练所需时间随设备而变。

## 鲁棒性

```text
python -m industrialvision robustness --suite runs/classification --output runs/robustness --device cpu --seed 1729
```

该命令比较全部已选定 checkpoint。CSV 含逐种子和聚合结果，`cases/` 含所选部署种子在干净图与扰动图上的对应误例。

## ONNX 与 API

使用安装 `[deploy]` 的 CPU 环境。`export-onnx` 选择 `selection.json` 的配置与预定种子，做 ONNX 结构检查、固定测试集数值校验和 CPU 计时。

```text
python -m industrialvision export-onnx --suite runs/classification --output runs/deployment --cpu-threads 4
python -m industrialvision predict-onnx --bundle runs/deployment --image data/raw/NEU-CLS/Cr_257.bmp
python -m industrialvision serve --bundle runs/deployment --port 8000
```

服务绑定 `127.0.0.1`。打开本地 `/docs`，用 `POST /predict` 上传图片。也可在另一个终端直接调用，Windows PowerShell 将 `curl` 换成 `curl.exe`。

```bash
curl http://127.0.0.1:8000/health
curl -F 'file=@data/raw/NEU-CLS/Cr_257.bmp' http://127.0.0.1:8000/predict
```

响应包含 `label`、`probabilities` 和模型配置名。使用 `Ctrl+C` 关闭服务。默认最大文件 8 MiB，支持 Pillow 可解码的常用静态图像格式。
