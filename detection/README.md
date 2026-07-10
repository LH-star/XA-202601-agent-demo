# 目标检测模块

负责人：同学 4。基础检测 mAP 是本模块的核心客观指标。

## 模块职责

- 分别训练 IR 检测器 `det_ir` 和 SAR 检测器 `det_sar`；
- 根据 `StrategyResult` 选择模型、输入尺寸和阈值；
- 执行置信度过滤、NMS、坐标恢复和可视化；
- 输出 `DetectionResult`；
- 记录 Precision、Recall、mAP50、mAP50-95；
- 导出 ONNX 给同学 6；
- 有依据时实现可选结果级融合。

## 非职责

- 不改变 `classes.txt` 和数据 split；
- 不生成 SceneResult/StrategyResult；
- 不实现 Replay/KD；
- 不声称未在 310B 上测得的 FPS。

## 上下游关系

- 数据：同学 2 的 dataset.yaml 和 split manifest；
- 策略：同学 3 的 StrategyResult；
- 调用方：同学 1 Pipeline；
- 下游：同学 5 增量学习、同学 6 部署。

## 当前实现

```text
detection/baseline.py       仅用于链路冒烟测试
detection/postprocess.py    置信度过滤
detection/yolo_backend.py   Ultralytics YOLO 适配器
```

当前已有全量 raw/增强数据 baseline。正式岗位目标仍是分别报告 IR 和 SAR 检测器，而不是只保留一个全局模型。

## 当前调用

```python
from detection.yolo_backend import YoloDetector

detector = YoloDetector("runs/detect/baseline_raw_10epoch/weights/best.pt")
result = detector.detect(image_input, strategy_result)
```

训练示例：

```powershell
yolo detect train `
  data=artifacts/yolo_dataset/dataset.yaml `
  model=yolov8n.pt `
  imgsz=640 `
  epochs=10 `
  batch=4 `
  workers=0 `
  seed=0 `
  deterministic=True `
  name=baseline_raw_10epoch
```

## Mock 输出

```json
{
  "frame_id": "ir_r1_base_air_000010",
  "boxes": [[101.0, 88.0, 220.0, 236.0]],
  "labels": [0],
  "scores": [0.91],
  "coordinate_format": "xyxy_pixels",
  "model_version": "det-ir-v1",
  "inference_time_ms": 18.7,
  "warnings": []
}
```

## 测试

```powershell
python -m pytest -q tests/test_yolo_backend.py tests/test_demo_pipeline.py
```

## 验收

- IR/SAR 训练数据来源和样本数明确；
- 输出框为原图 `xyxy_pixels`；
- 类别顺序来自 `classes.txt`；
- 保存训练 config、seed、best.pt、results.csv 和模型版本；
- 分别报告 IR、SAR 指标；
- ONNX 输出与 PyTorch 输出误差在部署规范允许范围内。

## 规划中的目标文件

```text
detection/train_detector.py
detection/evaluate_detector.py
detection/infer_detector.py
detection/export_onnx.py
detection/late_fusion.py
```
