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

该入口先安装公共依赖，再安装检测训练和适配所需的 PyTorch、Ultralytics 与其兼容的 OpenCV。不要在同一环境额外安装 `opencv-python-headless`，否则会出现两个 `cv2` 提供者；若门禁报告冲突，先执行 `python -m pip uninstall opencv-python-headless`，再重新执行 `python -m pip install -r detection/requirements.txt`。PyTorch 的 CPU/CUDA/Ascend 构建必须与实际机器匹配；正式训练 PR 还要记录 Python、PyTorch、Ultralytics 和加速环境的精确版本。

任务领取、接口交付和验收命令统一见 [同学 4：目标检测交付卡](../docs/issue_backlog.md#同学-4目标检测交付卡)。任务状态只在 backlog 更新，本 README 只说明模块边界和使用方式。

## 当前状态

`formal_local_cpu_validated`：参考检测器、YOLO adapter、后处理和 V1 Router 接口已完成；`det_ir_v1`、`det_sar_v1` 已完成独立训练、冻结 test、PT/ONNX 交付和 CPU ONNX Runtime 对齐。`OnnxYoloDetector` 已在正式 Pipeline 中完成原始输出解码、host NMS 和原图坐标恢复；PyTorch 与 ONNX 的最终 `DetectionResult` 已在固定 IR/SAR 帧上对齐。没有 310B OM/ACL/FPS 结论。

### 当前代码与实际作用

- `baseline.py`：按图像亮度阈值寻找高亮区域，最多生成一个测试框，只用于链路烟雾测试。
- `postprocess.py`：按阈值过滤 v1 `DetectionResult`，不改变原图坐标。
- `yolo_backend.py`：可加载 Ultralytics YOLO 权重，固定 `rect=False` 的 640x640 letterbox，消费 v1 `DetectionRequest` 并转换 boxes、scores、labels。
- `onnx_backend.py`：执行固定 `[1, 8, 8400]` YOLOv8 ONNX 输出的解码、按类 host NMS 和 `xyxy_pixels` 原图坐标恢复。
- 上述正式 adapter 均使用稳定 `common.contracts` 公共入口；`Detector.detect()` 不接收完整 `StrategyResult`。

当前检测结果只使用固定 `base_split_v1` 的 sensor-only test：

| 模型 | sensor | test 样本 | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `det_ir_v1` | IR | 83 | 0.8150 | 0.7816 | 0.8213 | 0.4115 |
| `det_sar_v1` | SAR | 23 | 0.7329 | 0.7737 | 0.8164 | 0.3951 |

完整指标、权重 SHA256、配置/manifest 哈希和 CPU ONNX 对齐状态见 [IR 指标](../docs/metrics/det_ir_v1.json) 与 [SAR 指标](../docs/metrics/det_sar_v1.json)。这里的 CPU 时间和 ONNX Runtime FPS 不是 Ascend 310B 端侧 FPS。

## Detection Optimization v1

这是冻结正式检测器之后的候选性能优化工作流，用固定矩阵在本地生成执行计划、逐个训练候选，并仅按 val 指标生成比较报告。它与上表的当前冻结正式检测器严格分开：候选输出位于 `artifacts/models/detection_candidates/`，计划与排行榜建议放在 `artifacts/experiments/detection_optimization_v1/`，均不是正式交付物。

运行前须安装 `detection/requirements.txt`，物化固定 `base_split_v1` 数据，并生成 raw IR/SAR views。SAR `denoise_light` 候选还须按以下顺序生成处理数据和专用 view；两个命令都不改 raw 图像、标签或冻结 manifest：

```powershell
python -m tools.make_processed_yolo_dataset --input artifacts/yolo_dataset --output artifacts/yolo_dataset_denoise_light --mode denoise_light
python -m tools.build_sensor_yolo_views --input artifacts/yolo_dataset_denoise_light --manifest docs/base_split_manifest.csv --output artifacts/yolo_dataset_denoise_light/views
```

`denoise_light` 会按设计改变图像字节；视图工具仅在处理报告存在时允许该差异，同时继续冻结 split、文件名和标签哈希，未记录处理过程的数据集仍按 raw 图像哈希拒绝。

先校验四个候选并写出可审计计划：

```powershell
python -m tools.run_detection_optimization plan --matrix detection/configs/detection_optimization_v1.yaml --output artifacts/experiments/detection_optimization_v1/plan.json
```

随后显式选择候选逐个训练，四个候选 ID 的完整命令如下：

```powershell
python -m tools.run_detection_optimization train --matrix detection/configs/detection_optimization_v1.yaml --candidate det_ir_raw_e50_candidate
python -m tools.run_detection_optimization train --matrix detection/configs/detection_optimization_v1.yaml --candidate det_ir_raw_e100_candidate
python -m tools.run_detection_optimization train --matrix detection/configs/detection_optimization_v1.yaml --candidate det_sar_raw_e50_candidate
python -m tools.run_detection_optimization train --matrix detection/configs/detection_optimization_v1.yaml --candidate det_sar_denoise_light_e50_candidate
```

GPU 机器可在任一 train 命令末尾覆盖仅本次执行的参数，例如：

```powershell
python -m tools.run_detection_optimization train --matrix detection/configs/detection_optimization_v1.yaml --candidate det_ir_raw_e50_candidate --device 1 --batch 4 --workers 2
```

四个候选产物和 IR/SAR 两个 baseline 产物全部齐备后，才可生成 val 排名：

```powershell
python -m tools.run_detection_optimization compare --matrix detection/configs/detection_optimization_v1.yaml --output artifacts/experiments/detection_optimization_v1/leaderboard.json
```

选择边界固定为 `selection_split=val`，候选相对同 sensor baseline 的最低复核门槛为 mAP50 `+0.005`。test 只执行 membership/path/hash 完整性检查，不进入训练、评估或排名。compare 要求四个候选产物和两个 baseline 产物完整且可验证；缺少任一项都会失败，而不是生成部分排行榜。

plan/compare 的 `--output` 必须严格位于仓库 `artifacts/experiments/detection_optimization_v1/` 内部，不能等于该目录本身，并且文件名必须以 `.json` 结尾；该目录之外的模型、数据集、部署、锁、文档和仓库路径一律拒绝。绝对外部路径、`..` 逃逸、symlink/reparse、目录和特殊文件也都会被拒绝；缺失的用户指定父目录只会在这个固定报告根目录下创建。已有报告默认拒绝，只有 plan/compare 的 `--overwrite-artifacts` 能原子替换同一路径上的普通非链接 JSON 报告；该参数不会进入 train，也不能覆盖数据集、候选模型或正式产物。底层计划、训练或比较进度直接写入 stderr，不在内存中缓冲；命令成功和可处理失败都只向 stdout 写一个严格 JSON 对象，其中仓库内路径使用 POSIX 相对路径，外部绝对路径不会泄露到公共 JSON。

本工作流不会提升候选模型，不会评估 test，不会修改 registry，不会修改 Pipeline，不会导出 ONNX/OM，也不会更改开发板 release。达到 `+0.005` 只表示可以进入人工 promotion review，不能改变正式状态。

同一候选的训练锁位于 `artifacts/optimization_locks/<candidate_id>.lock`。发现陈旧锁时，必须先确认没有同 candidate 进程仍存活或正在写入，再手工删除该候选的精确 lock 文件；绝不能删除候选目录来“解锁”，更不能删除任何正式 artifacts。

## MVP/reference 边界

- `baseline.py` 的亮区检测器是 smoke reference，只验证检测 Contract、空结果和 Pipeline 路由，不是比赛 baseline。
- `yolo_backend.py` 和 `postprocess.py` 是正式基础适配层，接入真实权重后继续使用，不随 reference 退役。
- 当前 reference Pipeline 用同一个亮区算法模拟 `baseline`、`det_ir` 和 `det_sar`，这三个 ID 不代表已有三套正式模型。
- Detector 只接收 `DetectionRequest`；Router 位于 `pipeline/`，不属于检测模型内部。

**退役条件：**`det_ir`、`det_sar` 已完成指标评估、模型登记和坐标恢复测试；仍需在正式 factory 中完成权重 SHA 校验、Router/fallback 集成、Scene/Decision 的真实接入后，默认 Pipeline 才能停止使用亮区 reference。测试仍需要的空检测器或固定检测器应迁入测试夹具；YOLO adapter 和后处理不得随之删除。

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

**负责人需要操作：**两份检测器已从验证通过的 registry 使用 `resource.artifact_path` 和 `resource.version` 登记，并显式映射稳定路由 ID `det_ir` / `det_sar`。后续正式 Pipeline 仍须完成权重 SHA 校验和 Router 注入，并继续保持这种资源 ID 与路由 ID 分离；若发现坏标签，仍应反馈给数据工程而不是在检测模块内静默跳过。

### 负责人接下来要完成的事项

- 已使用冻结 split 分别训练并评估 `det_ir`、`det_sar`，保存 config、seed、数据版本和 IR/SAR 独立指标。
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
# 1. 确认当前机器的训练依赖和 cv2 provider 唯一；失败时不得开始训练。
python -m tools.check_training_environment

# 2. 先以受限原始数据本机物化 base_split_v1，再生成 sensor-only views。
python -m tools.bootstrap_local_data --source "D:\path\to\datasets_r1_base_train"
python -m tools.build_sensor_yolo_views --input artifacts/yolo_dataset --manifest docs/base_split_manifest.csv --output artifacts/yolo_dataset/views

# 3. 训练 raw 主基准。IR 和 SAR 的数据、权重、runs、指标完全分开；产物不提交 Git。
python -m detection.train --config detection/configs/det_ir_v1.yaml
python -m detection.train --config detection/configs/det_sar_v1.yaml

# 4. 只在固定 sensor-specific test split 上评估已保存的权重。
python -m detection.evaluate --config detection/configs/det_ir_v1.yaml
python -m detection.evaluate --config detection/configs/det_sar_v1.yaml

# 5. 导出 ONNX，并生成正式交付所需的 SHA256、model_spec 与固定参考输入/输出。
python -m detection.export_onnx --config detection/configs/det_ir_v1.yaml
python -m detection.export_onnx --config detection/configs/det_sar_v1.yaml

# 6. 部署端先在 CPU 上验收同一份 ONNX 和固定参考张量；未拿到 310B 时不运行 ATC/ACL。
python -m deployment.check_onnx `
  --model artifacts/models/detection/det_ir_v1/model.onnx `
  --spec artifacts/models/detection/det_ir_v1/model_spec.yaml `
  --artifact-kind formal `
  --report artifacts/models/deployment/det_ir_v1/onnx_check_report.json
```

两份配置是唯一的训练参数来源：`det_ir_v1.yaml` 固定读取 IR `380 / 77 / 83` 视图，`det_sar_v1.yaml` 固定读取 SAR `160 / 27 / 23` 视图，均使用 `base_split_v1`、raw、seed `20260705` 和十个 epoch。两种模态的原图尺寸为 `640x512`，YOLO 的实际模型输入固定为 `640x640`，通过 letterbox 填充后推理，最终 `DetectionResult` 的框仍恢复为原图 `xyxy_pixels`。命令拒绝空缺的 sensor view、非 raw 版本和非 `base_split_v1`，避免从错误数据版本产出“正式”权重。训练输出的 `model.pt`、`metrics.json`、`metrics_test.json`、`model.onnx`、`model_spec.yaml`、`reference_input.npy` 和 `reference_output.npy` 位于各自的 `artifacts/models/detection/<model_id>/`；所有 JSON 禁止 NaN/Infinity。

`model_spec.yaml` 以实际 ONNX Runtime session 的输入名、输出名、shape 和 dtype 为准，而不是手写假定；两个 `.npy` 文件来自同一份冻结 test 图像，`formal` 检查会拒绝缺失或不一致的参考文件。它们是本地受限交付物，不提交 Git。`reference_source` 只记录该 test 图像的仓库相对位置，不替代测试集 manifest，也不代表模型在该单张图上的比赛指标。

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
