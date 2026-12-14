# 第三阶段｜NEU-DET 检测框与 YOLO11n

分类给整张裁剪图一个标签。检测为每个缺陷给出类别和位置，所以一张图可以有多个框和多个类别。`det_dataset.py` 将官方 JPEG 与 XML 同名配对，通过 XML 的图像尺寸和文件名验证对应关系，并按 `<object>` 读取类别。相同样本编号的 JPEG 和分类 BMP 经过像素 RMSE 验证，检测沿用同一物理图片的划分。

VOC 的左上坐标从 1 开始且两端包含。按照半开边界框约定转换为 $[x_1,y_1,x_2,y_2]=[x_{min}-1,y_{min}-1,x_{max},y_{max}]$。除以图像宽高得到 YOLO 的 $(c_x/W,c_y/H,w/W,h/H)$，其中 $c_x=(x_1+x_2)/2$ 和 $w=x_2-x_1$。边缘测试用整数像素核对转换后是否覆盖整行或整列。训练框中的类别是从 0 开始的固定 ID。

`detect --stage smoke` 在 CPU 上加载 YOLO11n，读取各主类一张真实图并校验模型输出形状。`detect --stage train` 从 COCO 权重开始训练 NEU-DET，分类头适配 6 类，训练日志分别记录 `box_loss`、`cls_loss` 和 `dfl_loss`。可训练检测器参数由反向传播和 AdamW 更新。DFL 用离散距离上的预测分布表示框边，固定积分投影将分布转成距离。`fit/args.yaml` 和 `fit/results.csv` 保留框架实际配置与逐轮指标。[Ultralytics YOLO11 文档](https://docs.ultralytics.com/models/yolo11)

$\operatorname{IoU}(A,B)=|A\cap B|/|A\cup B|$。IoU≥0.5 表示按这个阈值满足定位重叠。AP 汇总不同置信度下的 Precision–Recall 曲线，mAP@0.5 对 6 类的 AP 求均值，mAP@0.5:0.95 又在 0.50、0.55、…、0.95 的 IoU 阈值上平均。NMS 阈值决定怎么去掉重复预测，评估匹配阈值决定预测能否算真阳性。`detect --stage evaluate` 的 AP 计算使用 0.001 的低置信度下限，保留置信度排序。[Ultralytics 验证文档](https://docs.ultralytics.com/modes/val)

案例图另外用置信度 0.25、匹配 IoU 0.5。`unmatched` 按置信度从高到低，把预测和同类标注一对一匹配。剩余预测是误检，剩余标注是漏检。对明显错分的一对框，需要分别记一次误检与漏检。实验报告同时保存验证和固定测试的分数。训练 loss 持续改善而验证 mAP 持续走低时，结合不同 IoU 的差距和实际错误框检查定位过拟合。
