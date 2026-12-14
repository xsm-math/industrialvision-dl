# NEU-CLS 数据获取与校验

东北大学宋克臣、闫云辉发布的 NEU Surface Defect Database 包含 1,800 张 200×200 灰度钢表面缺陷图像，每类 300 张。请在官方页面选择 **NEU-CLS** 一行的 Google Drive 或百度网盘。NEU-CLS 是分类版。NEU-DET 额外提供缺陷位置标注，用于后续检测阶段。[东北大学官方数据页](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm)

## 获取和放置

1. 下载官方 [`NEU-CLS.rar`](https://drive.google.com/file/d/1NGlXT9sIaQpyxUoT6MLKm1Pr6x8oxOvc/view)。如果 Google Drive 访问失败，使用[同一官方页面上的百度网盘](https://pan.baidu.com/s/1l_RjTP7aTwr57ahcwelTpA)。
2. 将归档放到 `data/downloads/NEU-CLS.rar`，解压到 `data/raw/`。Windows 10 自带的 `tar` 在本次验收中遇到 RAR filters 错误，可以用 7-Zip 图形界面，或使用下方命令。[7-Zip 官方下载](https://www.7-zip.org/download.html)
3. 确认 `data/raw/NEU-CLS/Cr_1.bmp` 和其他 BMP 直接位于同一目录。归档还含有 `Thumbs.db`，准备命令只扫描 BMP。若解压工具额外套了一层目录，更新 `--root` 和训练配置的 `data_root` 使二者都指向 BMP 所在目录。

```powershell
New-Item -ItemType Directory -Force -Path data/raw
& 'C:\Program Files\7-Zip\7z.exe' t data/downloads/NEU-CLS.rar
& 'C:\Program Files\7-Zip\7z.exe' x '-odata/raw' data/downloads/NEU-CLS.rar
Get-FileHash data/downloads/NEU-CLS.rar -Algorithm SHA256
```

```bash
mkdir -p data/raw
unrar t data/downloads/NEU-CLS.rar
unrar x data/downloads/NEU-CLS.rar data/raw/
sha256sum data/downloads/NEU-CLS.rar
```

本次从官方 Google Drive 下载的归档大小为 `50733617` 字节，实测 SHA-256 为 `a85bcc6bfa1a40e76f28079e135694aaf5f6a4ee01203f7eaacff0ebafaa96f8`。这是本项目的数据来源记录。

```text
python -m industrialvision prepare --root data/raw/NEU-CLS --output experiments/splits/neu_cls_seed42.csv --seed 42
```

## 标签与去重

| 类别 ID | 文件名前缀 | 类别 | 中文含义 |
| ---: | --- | --- | --- |
| 0 | `Cr` | `crazing` | 龟裂 |
| 1 | `In` | `inclusion` | 夹杂 |
| 2 | `Pa` | `patches` | 斑块 |
| 3 | `PS` | `pitted_surface` | 麻点 |
| 4 | `RS` | `rolled_in_scale` | 压入氧化铁皮 |
| 5 | `Sc` | `scratches` | 划痕 |

准备命令检查 6 类文件编号、解码格式、灰度模式和尺寸。SHA-256 的输入由图像模式、尺寸和解码后的像素组成，因此只改文件名仍会识别为同一图像。完全相同且同类别的图片只保留文件名排序最前的一张。不同标签共享相同像素时，命令会报出文件名并中止划分。其次把去重后图像以 BOX 插值缩为 32×32，用灰度值 RMSE ≤ 3 筛查同位置的近重复候选。平移、旋转、光照变化和同一钢卷批次仍可能引入相关性。归档未提供生产批次 ID。

按类目标比例为 70/15/15，整数取整使用最大余数法。`Pa_101.bmp` 与 `Pa_105.bmp` 相同，保留前者后，`patches` 分到 209/45/45，其余每类 210/45/45。总计 1,259/270/270。CSV 列出样本归属及其像素哈希，旁边的 `neu_cls_seed42.audit.json` 记录去重和各类计数。训练校验读取的实际像素，评估校验 checkpoint 的 CSV 哈希。[固定清单](../experiments/splits/neu_cls_seed42.csv) · [审计记录](../experiments/splits/neu_cls_seed42.audit.json)

## 使用条件与引用

作者公开提供数据下载并请求引用。官方页面与本次归档中未找到明确的数据许可条款，商业使用或再分发的许可应向权利方核实。仓库只保存代码、划分清单和汇总实验结果。`data/` 由 Git 忽略。[官方说明与引用列表](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm)

K. Song and Y. Yan. *A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects*. Applied Surface Science, 285, 858–864, 2013. [出版方论文页](https://www.sciencedirect.com/science/article/pii/S0169433213016437)

## NEU-DET 获取与转换

从官方页面的 **NEU-DET** 行下载，百度网盘提取码为 `pmqx`。官方 Google Drive 本次返回的是 ZIP 格式内容，大小 `27607059` 字节，SHA-256 为 `cf04bb0b05d364f23e05031b191b20b908a0e5eb11466df74ee7fba98ec835d5`。扩展名由下载客户端决定，7-Zip 可直接识别。解压后应有 `data/raw/NEU-DET/IMAGES/*.jpg` 和 `data/raw/NEU-DET/ANNOTATIONS/*.xml`。归档和解压目录同样放在 Git 忽略的 `data/`。[官方数据页](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm) · [官方 NEU-DET Google Drive](https://drive.google.com/file/d/1qrdZlaDi272eA79b0uCwwqPrm2Q_WI3k/view) · [官方百度网盘](https://pan.baidu.com/s/1nBbO-jWDm1_NHDQsc1dRkg)

```powershell
& 'C:\Program Files\7-Zip\7z.exe' t data/downloads/NEU-DET.zip
& 'C:\Program Files\7-Zip\7z.exe' x '-odata/raw' data/downloads/NEU-DET.zip
```

```bash
unzip -t data/downloads/NEU-DET.zip
unzip data/downloads/NEU-DET.zip -d data/raw
```

```text
python -m industrialvision prepare-detection --root data/raw/NEU-DET --cls-root data/raw/NEU-CLS --cls-manifest experiments/splits/neu_cls_seed42.csv --output data/neu-det-yolo
```

转换校验 JPEG/XML 文件名与尺寸，再通过同编号 NEU-CLS 原图的像素 RMSE 核验对应关系，沿用固定的训练、验证与测试划分。生成目录包含 YOLO 格式 labels、图像副本、`dataset.yaml`、清单和审计结果。174 个 XML 的 `<filename>` 仅含文件主名，配对一致。逐框使用 `<object><name>` 的标签，188 个框的类与图像文件前缀不同。去除与 `patches_101.jpg` 同像素的 `patches_105.jpg`，两个 XML 的框略有不同，本次保留前者的标注。`difficult` 和 `truncated` 保留审计计数，转换后对应框按常规标注参与训练和评估。

将官方 COCO 预训练 `yolo11n.pt` 下载到 `data/pretrained/yolo11n.pt`。本次文件 SHA-256 为 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`。Ultralytics 说明其 YOLO11 组件和模型采用 AGPL-3.0 或 Enterprise 许可。 [官方权重下载](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) · [YOLO11 许可说明](https://docs.ultralytics.com/models/yolo11/#citations-and-acknowledgments)
