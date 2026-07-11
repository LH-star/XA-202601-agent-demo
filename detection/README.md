# 目标检测模型（Detector Agent）

## 负责人

同学 4，目标检测模型负责人（Detector Agent）；基础检测 mAP 对应赛事 30 分核心指标。

## 模块职责

训练和适配独立的 `det_ir`、`det_sar`，消费 Scene Agent 的场景指令，完成场景自适应推理、后处理、坐标恢复、mAP 评估、可视化和 ONNX 导出。IR/SAR 分开报告；没有可靠配对依据时不把拼接或特征融合设为默认训练输入。

## 代码放置位置

`detection/`；训练数据由 `artifacts/yolo_dataset/` 提供，策略和路由由 Pipeline/Decision 协作。

## 当前状态

`partial`：baseline、YOLO adapter 和基础后处理存在；独立正式 IR/SAR 检测器、v1 Router 集成和完整评估交付待完成。

### 当前代码与实际作用

- `baseline.py`：按图像亮度阈值寻找高亮区域，最多生成一个测试框，只用于链路烟雾测试。
- `postprocess.py`：按照策略阈值过滤检测结果，不改变坐标。
- `yolo_backend.py`：可加载 Ultralytics YOLO 权重，转换 boxes、scores、labels，并处理后端不可用错误。
- 当前三个文件都使用旧 `common/contracts.py`；`YoloDetector.detect()` 仍接收完整旧 `StrategyResult`，尚未满足 v1 `DetectionRequest` 边界。

当前结论：已有 YOLO 推理适配和旧链路后处理，但独立 `det_ir`、`det_sar` 正式交付与 v1 Detector 尚未完成。

### 负责人接下来要完成的事项

- 使用冻结 split 分别训练并评估 `det_ir`、`det_sar`，保存 config、seed、数据版本和 IR/SAR 独立指标。
- 实现 v1 `Detector.detect(ImageInput, DetectionRequest)`，不能接收完整 `StrategyResult`。
- 与同学 1 对齐 `DetectorRouter.resolve(detector_id)` 和 fallback 记录责任。
- 确保 boxes、scores、labels 等长，输出恢复到原图 `xyxy_pixels`，公共结果中不泄露 YOLO/torch 原生对象。
- 向同学 6 提供可复现的 ONNX 导出说明，但不宣称未实测的设备性能。
- 向同学 5 交付明确版本的基础检测模型、训练配置和 base test 指标，作为增量学习起点。

## 输入类型（v1）

`ImageInput` 与由 Pipeline 从策略提取的 `DetectionRequest`。Router 单独接收 `detector_id`；Detector 不接收完整 `StrategyResult`。

## 输出类型（v1）

`DetectionResult`，其 boxes 永远是原图像素 `xyxy_pixels`。

## 必须实现的 Protocol

```python
class Detector(Protocol):
    @property
    def detector_id(self) -> str: ...
    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult: ...

class DetectorRouter(Protocol):
    def resolve(self, detector_id: str) -> Detector: ...
```

## 最小实现模板

```python
from common.contracts_v1 import DetectionResult

class EmptyDetector:
    detector_id = "baseline"
    def detect(self, item, request):
        return DetectionResult(item.meta.frame_id, request.trace_id, (), (), (),
                               "xyxy_pixels", "detector_stub_v1", 0.0)
```

```json
{"contract_version":"1.0","frame_id":"ir_air_000001","trace_id":"trace_001","boxes":[],"scores":[],"labels":[],"coordinate_format":"xyxy_pixels","model_version":"detector_stub_v1","inference_time_ms":0.0,"warnings":[]}
```

## 如何单独运行

```powershell
# 使用固定 split 训练 raw 基准；权重和 runs 不提交 Git。
yolo detect train data=artifacts/yolo_dataset/dataset.yaml model=yolov8n.pt imgsz=640 epochs=10 batch=4 workers=0 name=baseline_raw_10epoch
```

## 测试

```powershell
python -m pytest -q tests/test_yolo_backend.py tests/test_contracts_v1.py
```

正式实现还必须补 Router fallback、原图坐标恢复、boxes/scores/labels 等长和 IR/SAR 分开评估测试。

## 禁止事项

- 不改 `classes.txt`、数据、标签或 split。
- 不接收完整 StrategyResult，不生成 Scene/Quality/Strategy 结果。
- 不输出原生 Ultralytics/torch 对象作为公共结果。
- 不提交权重、`runs/`、导出模型或伪造设备 FPS。

## PR 验收标准

- Protocol 签名与 v1 完全一致，Router 只解析 `detector_id`；
- boxes/scores/labels 长度一致，坐标回映射到原图；
- 请求与实际 detector 的 fallback 由 PipelineResult 可追踪；
- 给出数据版本、配置、模型摘要、IR/SAR mAP 和可复现命令。
