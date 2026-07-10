# 轻量YOLO训练与Demo集成设计

## 1. 目标

在现有模块化Demo上增加可复现的数据审计、无泄漏划分、轻量YOLO训练/评估入口和真实检测后端。CPU环境仅执行小样本一轮冒烟训练，用于证明训练与推理链路可运行；正式mAP必须在完整划分和正式训练配置下重新测量。

本轮不实现正式增量学习和昇腾310B部署，也不把CPU冒烟结果作为比赛成绩。

## 2. 数据安全与原始数据保护

- 原始目录只读使用，不移动、不改名、不重写标签。
- 审计图片与同名TXT、`classes.txt`、尺寸、标签列数、类别范围、归一化坐标、重复文件和分布。
- 派生YOLO目录位于`artifacts/yolo_dataset/`并被Git忽略。
- 优先使用同盘硬链接；硬链接不可用时本地复制。
- 划分清单记录随机种子、分组规则、文件列表及SHA-256摘要。
- 不上传原始图像、标签、派生数据、权重或运行日志。

## 3. 划分策略

基础分层键为`传感器+场景`，同时统计各类别目标框覆盖。为降低连续编号样本跨集合泄漏风险，将同一传感器和场景下相邻编号按可配置窗口组成保守分组，整个分组只能进入一个集合。

默认比例为训练集70%、验证集15%、测试集15%，固定随机种子`20260705`。SAR不存在air样本，报告中必须明确该覆盖缺口，禁止伪造组合。

任何图片、标签或分组跨集合出现时，数据准备立即失败。

## 4. YOLO模型

第一版采用轻量YOLOv8n：结构简单、推理速度较高，并支持导出静态ONNX。CPU冒烟训练使用随机初始化结构、320输入、少量训练/验证样本、1个epoch和小batch，避免下载预训练权重。

正式训练配置使用640输入，可选择本地预训练权重；训练产物保存在`artifacts/runs/`，包括配置快照、指标、最佳权重和日志。类别顺序严格读取赛方`classes.txt`：

```text
0 soldier
1 small_aircraft
2 warship
3 tank
```

## 5. 推理接口

新增`YoloDetector`实现现有检测器契约：

```python
class YoloDetector:
    def detect(
        self, item: ImageInput, strategy: StrategyResult
    ) -> DetectionResult: ...
```

后端将YOLO输出转换成原图坐标`xyxy`、`scores`和`labels`，并记录纯模型推理耗时与权重版本。Pipeline公共返回结构不变。

Demo增加`--weights`参数：指定权重时使用YOLO；未指定时继续使用基线。YOLO加载或推理失败时抛出明确后端异常，不静默伪造结果。

## 6. 文件结构

```text
tools/audit_dataset.py
tools/prepare_yolo_dataset.py
detection/train_yolo.py
detection/evaluate_yolo.py
detection/yolo_backend.py
configs/yolo_smoke.yaml
configs/yolo_train.yaml
tests/test_dataset_audit.py
tests/test_dataset_split.py
tests/test_yolo_backend.py
```

## 7. 测试与验收

- 所有新行为先写失败测试，再实现。
- 审计真实数据返回750张图片、750个标签、2957个框和4个类别；该统计包含2026-07-02确认的人工标签修订。
- train/val/test图片、标签和分组互不交叉。
- 相同随机种子生成完全一致的清单。
- YOLO后端通过注入假模型验证多目标、多类别结果转换，不要求测试环境预装Ultralytics。
- 安装PyTorch/Ultralytics后，CPU完成一轮受限样本冒烟训练并生成可加载权重。
- 使用该权重运行Demo，输出保持`PipelineResult`契约并生成可视化。
- 原有测试全部继续通过。

## 8. 明确限制

- 文件名只用于构造训练元数据和划分分层，不作为正式场景模型推理输入。
- 未证明IR/SAR空间配准，不进行像素级双流融合或同步增强。
- CPU冒烟权重没有比赛精度意义。
- 本轮不报告正式mAP、New-mAP、KRR或310B FPS。
