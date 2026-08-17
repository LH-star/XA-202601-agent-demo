# 正式模型接入指南

本文回答四个问题：模型代码写在哪里、权重放在哪里、实现哪个接口、如何进入正式 Pipeline。公共数据类型从 `common.contracts` 导入，行为接口从 `common.interfaces` 导入；禁止在岗位目录中复制 dataclass 或另建一套 JSON。

## 一条接入规则

1. 岗位成员在自己的模块目录实现对应 Protocol，并完成单元测试。
2. 权重放入本机 `artifacts/models/<module>/<model_id>/`，该目录被 Git 忽略。
3. 在 `configs/model_registry.yaml` 登记资源元数据；格式参照 `configs/model_registry.example.yaml`。
4. 在集成测试中通过 `PipelineComponents` 注册实现，由同学 1 审核并装配正式入口。
5. Pipeline 只接收结构化 Contract 对象，不接收模型私有 tensor、Ultralytics Result 或 Ascend 原始缓冲区。

模型清单可在启动时校验，但不会自动加载权重：

```python
from pipeline.model_registry import load_model_registry

registry = load_model_registry("configs/model_registry.yaml")
det_ir = registry.get("det_ir_v1")
print(det_ir.version, det_ir.artifact_path, det_ir.backend)
print(det_ir.dataset_version, det_ir.reproduce_command)
```

## 岗位接入表

| 岗位 | 代码位置 | 必须实现 | 输入 | 输出 | 资源示例 |
| --- | --- | --- | --- | --- | --- |
| 同学 2 数据工程 | `data_pipeline/`、数据类 `tools/` | `Preprocessor`（在线需要时） | `ImageInput`、处理操作 | 保持身份信息的 `ImageInput` | `artifacts/yolo_dataset/`、manifest |
| 同学 3 场景与决策 | `scene_understanding/`、`decision/` | `SceneAnalyzer`、`QualityEstimator`、`DecisionEngine` | `ImageInput` 或场景/质量结果 | `SceneResult`、`QualityResult`、`StrategyResult` | `artifacts/models/scene/<model_id>/`、`artifacts/models/decision/<model_id>/` |
| 同学 4 检测 | `detection/` | `Detector` | `ImageInput`、`DetectionRequest` | `DetectionResult`，原图 `xyxy_pixels` | `artifacts/models/detection/<model_id>/` |
| 同学 5 增量 | `incremental/` | 在线 `IncrementalSelector`；离线 `IncrementalEvaluator` | 图像与检测结果；或模型版本 | `IncrementalSelectionResult`；`IncrementalEvaluationResult` | `artifacts/models/incremental/<model_id>/` |
| 同学 6 部署 | `deployment/` | 模型封装层与离线 benchmark | ONNX/OM、测试输入 | 模块 Contract；`DeploymentBenchmarkResult` | `artifacts/models/deployment/<model_id>/` |

完整字段约束见 [模块接口契约](module_contracts.md)。接口 Python 签名以 `common/interfaces.py` 为准，Schema 以 `schemas/` 为准。

## 正式装配位置

同学 1 不要求其他成员修改 `pipeline/v1_controller.py`。各岗位交付实现类后，在独立的集成入口中构造 `PipelineComponents`：

```python
from pipeline.factory import PipelineComponents, build_pipeline

components = PipelineComponents(
    preprocessor=MyPreprocessor(),
    scene_analyzer=MySceneAnalyzer("artifacts/models/scene/scene_v1/model.pt"),
    quality_estimator=MyQualityEstimator(),
    decision_engine=MyDecisionEngine(
        "artifacts/models/decision/decision_v1/model.pt"
    ),
    detectors={
        "baseline": BaselineDetectorAdapter(...),
        "det_ir": IrYoloDetector("artifacts/models/detection/det_ir_v1/model.pt"),
        "det_sar": SarYoloDetector("artifacts/models/detection/det_sar_v1/model.pt"),
    },
    incremental_selector=MyIncrementalSelector(),
    default_detector_id="baseline",
    backend="cpu",
)
pipeline = build_pipeline(components)
```

`detectors` 的键必须等于实现对象的 `detector_id`。决策模块只请求 detector ID；`DetectorRouter` 只解析 ID；请求和实际路由结果写入 `PipelineResult.requested_detector_id` 与 `resolved_detector_id`。

## 各模块最小实现

### 同学 3：场景模型

```python
from common.contracts import ImageInput, SceneResult

class MySceneAnalyzer:
    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        # 私有 tensor 只在本方法内部存在。
        return SceneResult(...)
```

场景输出只允许 `air / sea / urban / forest / unknown`。晴天、雾天、雨天、遮挡和干扰不能伪装成监督 scene 标签。

决策模型代码放在 `decision/`，权重放在
`artifacts/models/decision/<model_id>/`。它消费 `SceneResult` 和
`QualityResult`，输出 `StrategyResult`；不得加载检测权重或直接执行检测。
`RuleBasedPlanner` 只作为 reference、消融对照和 fallback。正式验收需要轻量、
可部署的 Decision Model，并与场景模型和检测模型一起交付 ONNX/OM。

### 同学 4：检测模型

```python
from common.contracts import DetectionRequest, DetectionResult, ImageInput

class IrYoloDetector:
    detector_id = "det_ir"

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        return DetectionResult(...)
```

Detector 不接收完整 `StrategyResult`。它只使用 `DetectionRequest` 中的阈值、类别过滤和追踪信息；resize 后必须把框映射回原图像素坐标。

### 同学 5：增量模块

在线 Selector 只判断样本是否进入候选池并返回结构化原因；离线 Evaluator 比较基础模型与候选模型，二者不得合成一个 `bool consider()`。

### 同学 6：部署模块

部署后端位于 SceneAnalyzer、DecisionEngine 或 Detector 实现内部：其 ONNX/OM 原始输出必须先适配成对应 Contract，不能直接传给 Pipeline。逐帧阶段耗时由 Pipeline 生成 `DeploymentTimingResult`；离线设备评测返回 `DeploymentBenchmarkResult`。赛事正式链路中的场景、决策、检测模型以及晋级后的增量候选模型都必须完成 CPU 对照与 310B 实测。若以后需要统一推理后端 Protocol，必须单独提交契约 PR，不能在某个部署实现中私自冻结。

## 模型预处理交接规范

模型负责人必须在 registry 的 `config_path` 指向的可提交配置中记录实际训练、评估和导出预处理。同学 6 不得根据模型文件名猜测输入规则；PyTorch、ONNX Runtime 和 Ascend OM 必须消费同一份配置语义。

唯一字段模板是 [ONNX 模型交付规范](../deployment/export_onnx_spec.md) 的 `input / preprocess / postprocess`，不得另建 `resize_mode`、`tensor_layout` 等同义字段。`DetectionRequest.input_size` 与 `FrameMeta.width/height` 描述原始帧尺寸，当前为 `[width, height] = [640, 512]`；它们不是静态模型 tensor 的 shape。正式 YOLO v1 模型以 `640x640` letterbox 输入，静态 `input.shape` 为 `[batch, channel, height, width] = [1, 3, 640, 640]`。

```yaml
input:
  name: images
  shape: [1, 3, 640, 640]
  dtype: float32
  layout: NCHW
  dynamic_batch: false

preprocess:
  resize: letterbox_to_model_input_640x640
  interpolation: bilinear
  padding: 114
  color_space: RGB
  channels: 3
  normalize: divide_by_255
  mean: [0.0, 0.0, 0.0]
  std: [1.0, 1.0, 1.0]
  layout_transform: HWC_TO_CHW

postprocess:
  decode: ultralytics_yolo
  nms: host
  sigmoid: model_defined
  softmax: false
  coordinate_restore: original_xyxy_pixels
  reference: deployment/export_onnx_spec.md
```

`preprocess.resize` 指定模型实际使用的 letterbox 目标；`DetectionRequest.input_size` 仅用于标识原始帧尺寸和最终坐标恢复，不能在运行时悄悄替换模型输入 shape。registry `input_size` 记录模型 tensor 尺寸，顺序为 `[width, height]`。`input.shape` 按模型 layout 展开；NCHW 时宽高位置相反。若正式权重使用动态尺寸或不同静态尺寸，模型负责人必须同步更新 registry、模型配置、导出说明和 Pipeline 装配配置，不能只改其中一处。灰度源图转换成 RGB 三通道的责任和具体实现写在模型配置说明中，但 canonical `channels` 字段只记录模型输入通道数。

交接规则：

1. `FrameMeta.width/height` 始终表示原图尺寸，预处理不得覆盖样本身份。
2. letterbox 的缩放比例和 padding 必须可重建，检测框最终恢复到原图 `xyxy_pixels`。
3. 当前 `YoloDetector` 的 PyTorch 路径由 Ultralytics 执行内部预处理；同学 4 必须用正式版本和样例确认其真实行为，再让 ONNX/OM 前处理复现，不能只凭经验填写。
4. ONNX/OM 接口按唯一模板记录输入名、shape、dtype、layout、动态维度、opset 和输出语义。
5. 同一组固定 test 样本分别经过 PyTorch、ONNX Runtime、Ascend；比较类别、score、bbox 和空检测行为。
6. `raw/denoise` 是离线图像数据版本；`resize/padding/color_space/normalize` 是模型输入预处理。两层必须分别记录。
7. 修改任一影响数值的字段后，必须重新导出模型并重新完成一致性测试，不能沿用旧 SHA256 或指标。

### 检测模型的正式交付包

`detection.export_onnx` 在模型所属的 `artifacts/models/detection/<model_id>/` 下生成 `model.onnx`、`model_spec.yaml`、`reference_input.npy` 和 `reference_output.npy`。`model_spec.yaml` 从实际 ONNX Runtime session 读取单一输入/输出的名称、固定 shape 和 dtype，包含 ONNX SHA256、PyTorch 权重 SHA256、`base_split_v1`、训练配置路径、配置/manifest 哈希、环境版本、预处理/后处理语义和可复现导出命令。两个参考数组来自同一份冻结 test 图像：第一个是 letterbox、RGB、`/255`、NCHW 后的模型输入，第二个是同一输入经 PyTorch 模型得到的输出；导出阶段会先在固定容差内比较 PyTorch 与 ONNX Runtime，随后部署检查器再以该 PyTorch 输出验证 ONNX Runtime。

同学 6 使用 `python -m deployment.check_onnx --artifact-kind formal` 验收该包；检查器必须通过 SHA256、opset、输入输出规格和固定参考输出比较，才可以进入 ATC/ACL 阶段。权重、ONNX、参考数组及检查报告均为本地 artifacts，Git 中只保留配置和代码，绝不以 smoke 权重或虚构检查报告代替正式交付。

## 模型资源清单

Git 只提交配置、校验值和指标，不提交大权重。

| 字段 | 含义 |
| --- | --- |
| `model_id` | 稳定的小写 snake_case 资源 ID |
| `version` | 必填的非空模型版本；不得使用含义漂移的 `latest` |
| `owner` | 负责人，如 `student_4` |
| `module` | `scene / quality / decision / detection / incremental / deployment` |
| `backend` | `pytorch / onnxruntime / ascend_om` 等实际后端 |
| `artifact_path` | 必须位于 `artifacts/models/` 下的仓库相对路径 |
| `sha256` | 权重确定后填写的 64 位小写摘要 |
| `input_size` | `[width, height]`；无固定尺寸时省略 |
| `dataset_version` | 训练使用的数据和 split 版本 |
| `reproduce_command` | 必填的非空训练、评估或导出命令 |
| `config_path` | 可提交的训练或导出配置 |
| `metrics_path` | 可提交的 JSON/CSV 指标文件 |

仓库中的 `configs/model_registry.example.yaml` 是**草案模板**，不是已经交付的真实模型清单。草案里的 `artifact_path`、`config_path`、`metrics_path`、样例输入路径和整条 `reproduce_command` 可能仍是占位内容；相应文件、权重和指标不保证存在。`sha256` 只可在权重尚未定稿的草案阶段省略。

正式集成时，负责人必须把占位内容替换为团队成员可取得的真实可访问路径、能够在已声明环境中实际执行的模型专用复现命令、确定的 `version` 与 64 位小写 `sha256`，再核对配置和指标。清单不得记录某个人电脑的绝对路径，也不得把参考 Pipeline 命令冒充模型训练或导出命令。

使用公共 `detection.yolo_backend.YoloDetector` 时必须传入显式 `model_version`，通常使用已校验 registry 条目的 `version`；禁止从 `model.pt` 或 `best.pt` 的 stem 推断：

```python
from detection.yolo_backend import YoloDetector

detector = YoloDetector(
    det_ir.artifact_path,
    model_version=det_ir.version,
    detector_id="det_ir",
)
```

## PR 验收

- 实现对象通过对应 Protocol 的接口测试。
- 返回值可由 `common.serialization.dumps_json()` 输出为标准 JSON，底层必须使用 `allow_nan=False`。
- 模型资源已登记，真实路径、`version`、`reproduce_command`、数据版本、配置、指标和 SHA256 可追踪。
- 集成测试至少覆盖正常调用、空结果和可恢复后端失败。
- 正式模型替换参考 baseline 后，README 的“当前状态”与指标同步更新。
