# 场景认知模型（Scene Agent）

## 责任与边界

本目录负责从单张 IR 或 SAR 图像像素识别 `air`、`sea`、`urban`、`forest`，并通过 `SceneAnalyzer` 返回 Contracts v1 `SceneResult`。传感器类型沿用可信的 `FrameMeta.sensor_type`，不从文件名猜测；没有依据时保持 `UNKNOWN`。

代码写在 `scene_understanding/`，模型资源放在 `artifacts/models/scene/<model_id>/`，统一登记在 `configs/model_registry.yaml`。任务范围和接口验收见[同学 3：场景认知与决策交付卡](../docs/issue_backlog.md#同学-3场景认知与决策交付卡)。本模块不负责学习式任务决策、目标检测、ONNX→OM 转换或 310B 实测。

晴天、雾天、雨天、遮挡和干扰没有真实监督标签，不能作为 `scene_label` 或分类指标的一部分；IR/SAR 没有明确配对证据，不做同步融合或同步增强。

## 当前状态

`scene_v1` 当前为 `formal_local_cpu_validated`：本机已从冻结 `base_split_v1` 训练 ResNet18 单通道模型，使用固定 test=106 完成一次评估，并完成 PyTorch→ONNX Runtime CPU 参考对齐。

| 项目 | 结果 |
| --- | --- |
| 数据与划分 | `docs/scene_manifest.csv`，train/val/test=`540/104/106` |
| 模型输入 | 灰度 `1×224×224`，原图 `640×512` |
| 训练 | 30 epochs，seed `20260705`，仅用 train 训练、val 选最佳权重 |
| test Accuracy | `78.30%` |
| test Macro-F1 | `77.85%` |
| 权重 SHA256 | `93e06415ddbb7f24b3d942135d66f01b2d0d6a3e0110f228bc1f95a9e961ba38` |
| ONNX | opset 17，静态输入 `[1, 1, 224, 224]`，PyTorch reference 对齐通过 |

按 `sensor×scene` 的 test 准确率、混淆矩阵、环境版本、manifest/config 哈希和 ONNX CPU 对齐记录在 [scene_v1.json](../docs/metrics/scene_v1.json)。其中 CPU ONNX Runtime benchmark 仅是开发验证，**不是**昇腾 310B 的延迟或 FPS。

已完成：`pipeline.formal` 在校验 registry SHA256 后会实际注入 `scene_v1`；`--runtime pytorch`、`hybrid_onnx` 和 `onnx` 三条正式本地链路均可调用该像素模型。默认的无权重 reference Pipeline 仍使用 `BaselineSceneAnalyzer`，不能因为本机权重已生成而误认为该 Demo 路径已经替换。

`build_scene_description` 已完成：它只消费 `SceneResult` 与 `QualityResult`，输出 canonical 描述并固定 `weather=unknown`，不读取文件名、目录或 manifest 标签。当前场景模型候选研究已冻结，不再为了收尾扩大搜索；仅 ONNX→OM、ACL 和 310B 实测属于硬件外部事项。

## 匿名模态判别

最终测试文件名不提供 IR/SAR 或场景线索，因此 `sensor_v1` 用于在 `SceneAnalyzer` 之前从**像素**判别 `IR` 或 `SAR`，让既有 `det_ir`/`det_sar` 路由仍可使用。离线训练的二分类监督仅来自冻结 `docs/scene_manifest.csv` 的 `sensor_type` 列；在线推理不读取文件名、目录、scene 标签或 manifest。

`sensor_v1` 的 verified GPU checkpoint、静态 ONNX、Ascend310B4 OM/ACL semantic parity、匿名文件名 `AUTO` routing 与 release freeze 均已完成。它仅是从图像像素解析 `IR`/`SAR` 的路由模型，不是场景模型，不产生检测 mAP，也不代表 Round 1 detector candidates 已晋级；Round 1 detector candidates 仍为 `unpromoted_pending_official_new_map50_and_krr`。

在线推理永不读取文件名、路径、scene 或 manifest 标签。下列评估只在冻结 `test=106` 上离线量化 `sensor_v1`；manifest 的 `sensor_type` 仅作为评估真值，标签不参与推理。它不重新训练、不覆盖 checkpoint/ONNX/OM、不改板端，且不替代隐藏测试检测 mAP。

```powershell
# 冻结 test=106 的离线模态路由评估；输出 Accuracy、2×2 混淆矩阵、召回率与低置信度比例。
& ".\.venv\Scripts\python.exe" -m scene_understanding.evaluate_sensor --config scene_understanding/configs/sensor_v1.yaml
```

结果写入 `artifacts/models/sensor/sensor_v1/metrics_test.json`。clean clone 或新 worktree 不包含被 Git 忽略的 sensor artifact；运行前必须恢复经 SHA256 校验的 `artifacts/models/sensor/sensor_v1/`，不得以重新训练替代恢复。

```powershell
# 仅 train=540 训练、val=104 选择 checkpoint；test=106 不参与训练或选择。
& ".\.venv\Scripts\python.exe" -m scene_understanding.train_sensor `
  --config scene_understanding/configs/sensor_v1.yaml

# 导出静态 [1,1,224,224] -> [1,2] ONNX，并做 PyTorch/ONNX Runtime reference 对齐。
& ".\.venv\Scripts\python.exe" -m scene_understanding.export_sensor_onnx `
  --config scene_understanding/configs/sensor_v1.yaml
```

`LogitSensorResolver` 的 logits 顺序固定为 `IR,SAR`，置信度低于 `0.75` 时只添加 `sensor_low_confidence` 告警，不根据文件名猜测、也不偷偷同时运行两套检测器。`SensorResolutionResult` 记录 frame/trace、预测模态、置信度和模型版本；V1 Pipeline 只在输入 `sensor=UNKNOWN/AUTO` 时创建带预测模态的工作副本，原始 `FrameMeta` 不被修改。显式 `IR`/`SAR` 调试输入会绕过该模型。

## 安装与正式命令

在仓库根目录激活项目虚拟环境后执行一次：

```powershell
python -m pip install -r scene_understanding/requirements.txt
```

以下命令都使用配置中冻结的 manifest、seed、类别顺序和 canonical 输出目录。`--overwrite-artifacts` 是显式重新生成本地工件的开关，避免静默创建旁路目录。

```powershell
# 训练：仅 train=540 训练，val=104 选择最佳权重
& ".\.venv\Scripts\python.exe" -m scene_understanding.train `
  --config scene_understanding/configs/scene_v1.yaml

# 固定 test=106：生成 artifacts/models/scene/scene_v1/metrics_test.json
& ".\.venv\Scripts\python.exe" -m scene_understanding.evaluate `
  --config scene_understanding/configs/scene_v1.yaml

# 导出静态 ONNX、model_spec.yaml 与 PyTorch reference tensors
& ".\.venv\Scripts\python.exe" -m scene_understanding.export_onnx `
  --config scene_understanding/configs/scene_v1.yaml

# ONNX Runtime CPU：校验 SHA、opset、I/O、reference 和 benchmark
& ".\.venv\Scripts\python.exe" -m deployment.check_onnx `
  --model artifacts/models/scene/scene_v1/scene_v1.onnx `
  --spec artifacts/models/scene/scene_v1/model_spec.yaml `
  --report artifacts/models/deployment/scene_v1/onnx_check.json `
  --artifact-kind formal

# 代码与接口回归
& ".\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_scene_experiment.py tests/test_scene_model.py tests/test_pipeline_factory.py
```

## 输入、输出与接入

正式实现类是 `scene_understanding.adapter.PixelSceneAnalyzer`：

```python
from scene_understanding.adapter import PixelSceneAnalyzer

scene_analyzer = PixelSceneAnalyzer(
    "artifacts/models/scene/scene_v1/model.pth",
    device="cpu",
)
```

它实现下列稳定 Protocol，直接由同学 1 在 `PipelineComponents.scene_analyzer` 注入：

```python
class SceneAnalyzer(Protocol):
    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult: ...
```

输入是 `ImageInput` 的像素与不可变 `FrameMeta`；输出保证沿用同一 `frame_id`、调用方的 `trace_id`、元数据 `sensor_type` 和像素预测的四类场景之一。模型预处理统一由 `preprocessing.py` 提供：灰度化、resize、`ToTensor`（含 `/255`）以及 mean/std=`0.5` 归一化。`FrameMeta.scene_label`、文件名、目录和 manifest 标签不参与预测。

```json
{
  "contract_version": "1.0",
  "frame_id": "frame_000001",
  "trace_id": "trace_001",
  "scene_label": "sea",
  "sensor_type": "SAR",
  "scene_confidence": 0.91,
  "model_version": "scene_v1",
  "warnings": []
}
```

资源交付时不要提交权重、ONNX 或 reference `.npy`。提交训练配置、代码、测试、`docs/metrics/scene_v1.json`、SHA256 和可访问的团队内部资源位置；拿到权重后必须先校验 SHA256。模型资源与公共参数约定见[模型接入指南](../docs/model_integration_guide.md)。

## MVP/reference 边界

- `baseline.py` 的 `BaselineSceneAnalyzer` 从 metadata/文件名解析场景，只能用于 Contracts v1 reference Pipeline、烟雾测试与 fallback，不能用于 Accuracy、Macro-F1 或泛化能力结论。
- `PixelSceneAnalyzer` 是像素模型，已通过防 metadata/文件名泄漏测试，并有本地固定 test、权重哈希和 ONNX CPU 对齐记录。
- 本地 CPU 交付不等于默认 Pipeline 已替换，也不等于 Ascend 310B 已部署或验收。

**退役条件：**当正式 `PixelSceneAnalyzer` 由 `PipelineComponents.scene_analyzer` 注入默认 Pipeline，通过实图端到端回归，并由部署模块完成 ONNX/OM/ACL/310B 的对应验收后，默认运行路径才可停止使用 `BaselineSceneAnalyzer`。reference 代码仍保留在明确的测试或 fallback 路径中。

## 禁止事项

- 不重新定义 `ImageInput`、`SceneResult` 或同名 JSON；只从 `common.contracts` 和 `common.interfaces` 导入公共类型。
- 不用 test 调参、选 checkpoint 或生成策略监督。
- 不修改数据 split、原始图片、标签或 `classes.txt`。
- 不把文件名、目录、metadata 或天气描述当成真实场景监督。
- 不把 ONNX Runtime CPU 结果标为 OM、ACL 或 310B 实测。
