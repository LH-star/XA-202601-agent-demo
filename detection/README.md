# 目标检测模型（Detector Agent）

正式检测器实现 `common.interfaces.Detector`：输入为 `ImageInput + DetectionRequest`，输出为 `DetectionResult`。权重放在 `artifacts/models/detection/<model_id>/`；实现对象通过 `PipelineComponents.detectors` 注册，字典键必须等于 `detector_id`。完整约束见 [正式模型接入指南](../docs/model_integration_guide.md)。

## 负责人

同学 4，目标检测模型负责人（Detector Agent）；基础检测 mAP 对应赛事 30 分核心指标。

## 模块职责

训练和适配独立的 `det_ir`、`det_sar`，消费 Scene Agent 的场景指令，完成场景自适应推理、后处理、坐标恢复、mAP 评估、可视化和 ONNX 导出。IR/SAR 分开报告；没有可靠配对依据时不把拼接或特征融合设为默认训练输入。

## 代码放置位置

`detection/`；训练数据由 `artifacts/yolo_dataset/` 提供，策略和路由由 Pipeline/Decision 协作。

## 安装依赖

在仓库根目录激活虚拟环境后执行：

```powershell
python -m pip install -r detection/requirements.txt
```

该入口先安装公共依赖，再安装检测训练和适配所需的 PyTorch、Ultralytics 与无界面 OpenCV。PyTorch 的 CPU/CUDA/Ascend 构建必须与实际机器匹配；正式训练 PR 还要记录 Python、PyTorch、Ultralytics 和加速环境的精确版本。

任务领取、接口交付和验收命令统一见 [同学 4：目标检测交付卡](../docs/issue_backlog.md#同学-4目标检测交付卡)。任务状态只在 backlog 更新，本 README 只说明模块边界和使用方式。

## 当前状态

`partial`：`det_ir` 正式模型已交付，`det_sar` 正式模型已交付。

### det_ir（红外检测器）

- 数据版本：`base_split_v1`，IR-only 视图（train/val/test = 380/77/83）
- 固定 IR test=83 指标：
  - mAP50: **0.89**（比赛计分口径）
  - mAP50-95: 0.458（辅助诊断）
  - Precision: 0.936
  - Recall: 0.87
- 权重 SHA256：`9fea69e277c71e8261e5697f1243db177f108844c9290efee04c5713212ed896`
- 配置文件：`detection/configs/det_ir_v1.yaml`
- ONNX 已导出（opset=20），供同学6部署
- 适配器测试与 Pipeline 注入测试已通过

### det_sar（雷达检测器）

- 数据版本：`base_split_v1`，SAR-only 视图（train/val/test = 160/27/23）
- 固定 SAR test=23 指标：
  - mAP50: **0.869**（比赛计分口径）
  - mAP50-95: 0.404（辅助诊断）
  - Precision: 0.815
  - Recall: 0.909
- 权重 SHA256：`fa6a064fbd7c62fa580fa2d707ffb96c8ee21ad392d89114fa09f5d27b4a0181`
- 配置文件：`detection/configs/det_sar_v1.yaml`
- ONNX 已导出（opset=20），供同学6部署
- 适配器测试与 Pipeline 注入测试已通过

### 当前代码与实际作用

- `baseline.py`：按图像亮度阈值寻找高亮区域，最多生成一个测试框，只用于链路烟雾测试。
- `postprocess.py`：按阈值过滤 v1 `DetectionResult`，不改变原图坐标。
- `yolo_backend.py`：可加载 Ultralytics YOLO 权重，消费 v1 `DetectionRequest` 并转换 boxes、scores、labels。
- 当前三个文件均使用稳定 `common.contracts` 公共入口；`YoloDetector.detect()` 不接收完整 `StrategyResult`。

当前结论：`det_ir` 和 `det_sar` 正式训练与指标交付已完成，待 PR 合并后更新为正式状态。

## MVP/reference 边界

- `baseline.py` 的亮区检测器是 smoke reference，只验证检测 Contract、空结果和 Pipeline 路由，不是比赛 baseline。
- `yolo_backend.py` 和 `postprocess.py` 是正式基础适配层，接入真实权重后继续使用，不随 reference 退役。
- 当前 reference Pipeline 用同一个亮区算法模拟 `baseline`、`det_ir` 和 `det_sar`，这三个 ID 不代表已有三套正式模型。
- Detector 只接收 `DetectionRequest`；Router 位于 `pipeline/`，不属于检测模型内部。

**退役条件：**`det_ir`、`det_sar` 和可靠默认检测器分别完成指标评估、模型登记、坐标恢复测试与 fallback 集成后，默认 Pipeline 才能停止使用亮区 reference。测试仍需要的空检测器或固定检测器应迁入测试夹具；YOLO adapter 和后处理不得随之删除。

## 上一版与当前版

**上一版：**`Detector.detect(ImageInput, DetectionRequest)` 与 `DetectionResult` 的公共接口已经存在，但直接构造 `YoloDetector` 的调用可能没有显式提供模型版本，旧 registry 也可能缺少完整复现元数据。

**当前版：**`Detector.detect(ImageInput, DetectionRequest)` 和 `DetectionResult` 字段保持不变。直接调用 `YoloDetector` 时应从已验证 registry 读取资源：

```python
from detection.yolo_backend import YoloDetector
from pipeline.model_registry import load_model_registry

registry = load_model_registry("configs/model_registry.example.yaml")
resource = registry.get("det_ir_v1")

detector = YoloDetector(
    resource.artifact_path,
    model_version=resource.version,
    detector_id="det_ir",
)
```

当前示例 registry 仅演示接口，不表示示例权重已经交付；真实权重存在后才能实际构造检测器。`model_version` 现在是必填关键字参数，通常取自 `resource.version`，不能从 `best.pt` 或 `model.pt` 推断。

`resource.model_id` 是 registry 资源 ID（本例为版本化的 `det_ir_v1`），不等于 Decision、Router 和 `PipelineComponents.detectors` 使用的稳定路由 ID，不能直接作为 `detector_id`；这里应显式使用稳定路由 ID `det_ir`。

registry 条目必须提供 `version` 和 `reproduce_command`；正式资源还要补充真实路径、SHA256 和评估指标。registry loader 只校验元数据，不加载模型权重，也不验证权重文件已经存在；`YoloDetector` 构造时才要求实际资源可访问。

检测训练和数据消费者仍将空 label 视为合法零目标；missing、malformed、非法编码或越界框必须失败，不忽略坏行继续训练。

**兼容性：**Detector Protocol 签名兼容；`YoloDetector` 构造调用和旧 registry 配置需要修改，模块的 `partial` 状态不变。

**负责人需要操作：**同学 4 应从验证通过的 registry 传入 `resource.artifact_path` 和 `resource.version`，另显式使用稳定路由 ID `det_ir`，不能把 `resource.model_id` 当作路由 ID；同时补齐正式模型的真实资源与复现信息，并把坏标签作为数据修复问题反馈给同学 2。

### 负责人接下来要完成的事项

- 使用冻结 split 分别训练并评估 `det_ir`、`det_sar`，保存 config、seed、数据版本和 IR/SAR 独立指标。
- 比赛检测计分使用 `mAP50`；同时记录 `mAP50-95` 作为辅助诊断，但不得用它替代比赛分档口径。
- 保持 v1 `Detector.detect(ImageInput, DetectionRequest)`，不能恢复为接收完整 `StrategyResult`。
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
from common.contracts import DetectionResult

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

## 模型预处理交接规范

完整字段见 [正式模型接入指南](../docs/model_integration_guide.md#模型预处理交接规范)，唯一字段模板以 [ONNX 模型交付规范](../deployment/export_onnx_spec.md) 的 `input / preprocess / postprocess` 为准。同学 4 必须在 `det_ir_v1.yaml`、`det_sar_v1.yaml` 中记录实际的 `resize`、颜色空间、灰度转三通道规则、插值、padding、normalize、mean/std、dtype、layout、NMS 位置和坐标恢复方式，不得另建同义字段。

当前 `YoloDetector` 把 `item.image` 交给 Ultralytics，因此不能仅根据常见 YOLO 经验填写 ONNX/昇腾预处理。正式权重确定后，应使用同一组固定 test 图片记录 PyTorch 实际输入行为，并让 ONNX Runtime 和 Ascend 前处理复现；最终 `DetectionResult.boxes` 始终恢复为原图 `xyxy_pixels`。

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
