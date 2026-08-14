# 场景认知模型（Scene Agent）

## 负责人

同学 3，场景认知模型负责人（Scene Agent）；负责赛事场景理解能力和经验证的多模态创新路线。

## 模块职责

识别 `air`、`sea`、`urban`、`forest` 场景，并确认/输出 `IR`、`SAR` 传感器信息；配套 `decision/` 生成供检测模块消费的场景指令。负责场景模型训练、推理、精度实验、效果图和 ONNX 交接。当前没有真实天气、遮挡、干扰监督标签，也没有明确配对证据，因此这些内容只能作为后续数据证据充分时的扩展实验。

## 代码放置位置

`scene_understanding/`；训练数据入口为同学 2 维护的 `docs/scene_manifest.csv` 与 `data_pipeline/`。

## 安装依赖

在仓库根目录激活虚拟环境后执行：

```powershell
python -m pip install -r scene_understanding/requirements.txt
```

该入口先安装公共依赖，再安装场景训练所需的 PyTorch、TorchVision 和 scikit-learn。PyTorch 的 CPU/CUDA/Ascend 构建必须与实际机器匹配；正式训练 PR 还要记录 Python、PyTorch 和加速环境的精确版本。

任务领取、接口交付和验收命令统一见 [同学 3：场景认知与决策交付卡](../docs/issue_backlog.md#同学-3场景认知与决策交付卡)。任务状态只在 backlog 更新，本 README 只说明模块边界和使用方式。

## 当前状态

场景分类模型（v1）候选版本已提交，仍在验收中。
本模块当前为候选实现，待 Issue #21 全部验收通过后，方可作为正式场景识别模型使用。

### 模型信息

- **模型架构**: ResNet18（单通道适配）
- **输入尺寸**: 224×224（灰度图）
- **输出类别**: air / sea / urban / forest（4类）
- **数据版本**: base_split_v1
- **随机种子**: 20260705
- **训练轮数**: 30

### 性能指标（固定 test=106）

| 指标 | 值 |
|------|-----|
| 准确率 | **73.58%** |
| Macro-F1 | **74.20%** |

**混淆矩阵**:

| 真实\预测 | air | sea | urban | forest |
|-----------|-----|-----|-------|--------|
| air | **20** | **9** | 0 | 0 |
| sea | **2** | **23** | 0 | 0 |
| urban | **1** | 0 | **17** | **7** |
| forest | 0 | **9** | 0 | **18** |

**sensor×scene 分组指标**:

| 分组 | support | accuracy |
|------|---------|----------|
| IR_air | 29 | 68.97% |
| IR_forest | 18 | 50.00% |
| IR_sea | 18 | 88.89% |
| IR_urban | 18 | 83.33% |
| SAR_forest | 9 | 100.00% |
| SAR_sea | 7 | 100.00% |
| SAR_urban | 7 | 28.57% |

### 复现命令

```powershell
# 训练（正式）
python -m scene_understanding.train `
  --manifest docs/scene_manifest.csv `
  --config scene_understanding/configs/scene_v1.yaml `
  --output artifacts/models/scene/scene_v1 `
  --seed 20260705

# 训练（smoke，2轮）
python -m scene_understanding.train `
  --manifest docs/scene_manifest.csv `
  --config scene_understanding/configs/scene_v1.yaml `
  --output artifacts/models/scene/scene_v1_smoke `
  --seed 20260705 `
  --epochs 2

# 评估
python -m scene_understanding.evaluate `
  --manifest docs/scene_manifest.csv `
  --model artifacts/models/scene/scene_v1 `
  --output artifacts/models/scene/scene_v1/eval_result.json

# 导出 ONNX
python -m scene_understanding.export_onnx `
  --model-dir artifacts/models/scene/scene_v1 `
  --output artifacts/models/scene/scene_v1/scene_v1.onnx

# 运行测试
python -m pytest tests/test_scene_model.py tests/test_pipeline_factory.py -v
```

### 防泄漏验证

已通过防泄漏测试：修改文件名和 `scene_label` metadata 后，模型预测结果保持不变，证明推理仅依赖图像像素。

### 模型注册

- **model_id**: scene_v1
- **version**: v1.0
- **SHA256**: **714b067000094d5ede92c26d96a182d13885a387fcf75ef6504ee8270e9dc58a**
- **注册表**: configs/model_registry.yaml
- **权重路径**: artifacts/models/scene/scene_v1/model.pth
- **ONNX 路径**: artifacts/models/scene/scene_v1/scene_v1.onnx
- **评估指标**: docs/metrics/scene_v1.json

### 权重获取方式

权重文件不提交 Git。请从 GitHub Release 下载：
- **下载地址**：https://github.com/LH-star/XA-202601-agent-demo/releases/tag/scene_v1.0
- **文件名**：model.pth
- **SHA256**：714b067000094d5ede92c26d96a182d13885a387fcf75ef6504ee8270e9dc58a
- **版本**：scene_v1
- **数据版本**：base_split_v1

### 当前代码与实际作用

- `baseline.py` 中的 `BaselineSceneAnalyzer` 从文件名解析 `IR/SAR` 和 `air/sea/urban/forest`。
- 它使用 `FrameMeta` 和文件名解析 `IR/SAR`、`air/sea/urban/forest`，并返回 v1 `SceneResult`。
- 该实现用于 Contracts v1 参考链路和烟雾测试，不是训练得到的场景模型，不能用于报告分类准确率、Macro-F1 或真实泛化能力。
- 正式 `PixelSceneAnalyzer` 使用训练好的 ResNet18 模型，从图像像素产生场景预测，已通过防文件名和防 metadata 泄漏测试。

当前结论：参考 `SceneAnalyzer` 已接入 V1 Pipeline；候选 `PixelSceneAnalyzer` 已提交，待 Issue #21 验收通过后替换该 reference。

正式实现必须实现 `common.interfaces.SceneAnalyzer`，接收 `ImageInput` 并返回 `SceneResult`。模型代码留在本目录，权重放在 `artifacts/models/scene/<model_id>/`，由同学 1 通过 `PipelineComponents.scene_analyzer` 注册；详见 [正式模型接入指南](../docs/model_integration_guide.md)。

## MVP/reference 边界

- `BaselineSceneAnalyzer` 是 reference：它读取元数据和文件名，不是训练得到的分类器。
- 当前 reference Pipeline 正在使用它，因此在正式 SceneAnalyzer 接入前不能直接删除。
- 它不得用于计算 Accuracy、Macro-F1、混淆矩阵或证明模型泛化能力。
- 正式模型必须读取图像内容，并通过同一 `SceneAnalyzer` Protocol 接入。

**退役条件：**正式场景模型完成固定 test split 评估、登记模型版本、通过契约测试并由 `PipelineComponents.scene_analyzer` 接入后，默认 Pipeline 才能停止使用该 reference。仍需保留的烟雾测试逻辑应迁入测试夹具或明确的 reference 区。

## 输入类型（v1）

`ImageInput` 与运行级 `trace_id`。

## 输出类型（v1）

`SceneResult`。

## 必须实现的 Protocol

```python
class SceneAnalyzer(Protocol):
    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult: ...
```

## 最小实现模板

> ⚠️ **注意**：以下模板仅供接口联调参考，**不能复制到正式 `PixelSceneAnalyzer` 中使用**。正式模型必须从图像像素产生预测，不能读取 `item.meta.scene_label`。

```python
from common.contracts import SceneResult

class MySceneAnalyzer:
    def analyze(self, item, trace_id):
        # ⚠️ 仅供联调使用，正式模型不能这样写！
        return SceneResult(
            frame_id=item.meta.frame_id, trace_id=trace_id,
            scene_label=item.meta.scene_label, sensor_type=item.meta.sensor_type,
            scene_confidence=0.0, model_version="scene_stub_v1",
        )
```

```json
{"contract_version":"1.0","frame_id":"ir_air_000001","trace_id":"trace_001","scene_label":"air","sensor_type":"IR","scene_confidence":0.0,"model_version":"scene_stub_v1","warnings":[]}
```

## 测试

当前 baseline 由 `tests/test_demo_pipeline.py` 覆盖；正式实现已新增 `tests/test_scene_model.py` 和 `tests/test_pipeline_factory.py`，覆盖防泄漏测试、Dataset 像素推理、Adapter 注入测试。

## 禁止事项

- 不重新定义 `ImageInput`、`SceneResult` 或自建同名 JSON；过渡期按 [Contracts v1](../docs/module_contracts.md) 导入。
- 不修改 `data_pipeline/` 的原始数据、classes 或 split。
- 不输出天气、雾、雨、遮挡、干扰作为真实 scene_label。
- 不提交训练数据、权重或 `runs/`。

## PR 验收标准

- 实现精确 Protocol，`frame_id` 与 `trace_id` 保持一致；
- 输出只使用允许的场景、传感器和 warning code；
- 提供可复现训练/推理配置、指标与按 sensor×scene 的报告；
- 更新本 README 并通过新增测试。

## 最小 PipelineComponents 注入示例

以下示例展示如何使用当前 reference 组件构造 Pipeline：

```python
from decision.quality_baseline import BasicQualityEstimator
from decision.rule_based import RuleBasedPlanner
from detection.baseline import BaselineDetector
from incremental.buffer import IncrementalBuffer
from pipeline.controller import load_v1_image_input
from pipeline.factory import PipelineComponents, build_pipeline
from pipeline.preprocessing import IdentityPreprocessor
from scene_understanding.baseline import BaselineSceneAnalyzer

detectors = {
    "baseline": BaselineDetector(4, detector_id="baseline"),
    "det_ir": BaselineDetector(4, detector_id="det_ir"),
    "det_sar": BaselineDetector(4, detector_id="det_sar"),
}

pipeline = build_pipeline(PipelineComponents(
    preprocessor=IdentityPreprocessor(),
    scene_analyzer=BaselineSceneAnalyzer(),
    quality_estimator=BasicQualityEstimator(),
    decision_engine=RuleBasedPlanner(),
    detectors=detectors,
    incremental_selector=IncrementalBuffer(),
))

item = load_v1_image_input(r"D:\path\to\image.png")
result = pipeline.run(item, trace_id="demo")
print(result.scene)
