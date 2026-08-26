# 任务决策模块

## 职责

本目录由同学 3 负责，是场景认知的配套决策层，不是独立第七岗位。它消费 `SceneResult` 与 `QualityResult`，仅产生 `StrategyResult` 中的**请求检测器**与检测参数；不加载检测权重、不解析 Router、不执行检测或 NMS。

上游是 `scene_understanding/` 和在线 Pipeline，下游是同学 1 的 `DetectorRouter` 与同学 4 的 `Detector`。详细任务边界、交付卡和验收口径见[同学 3：场景认知与决策交付卡](../docs/issue_backlog.md#同学-3场景认知与决策交付卡)。

## 当前状态

- `BasicQualityEstimator`：可用 reference。它计算 blur、contrast、noise、brightness 等**非监督图像属性**，不把天气、遮挡或干扰当监督标签。
- `RuleBasedPlanner`：可用 reference 和 fallback，对已知传感器请求 `det_ir` 或 `det_sar`，对未知传感器请求 `baseline`。
- `decision_v1`：本地正式的轻量可部署决策策略模型 v1，固定 `base_split_v1`、seed `20260705`，已完成 PT、ONNX、SHA256 和 CPU ONNX Runtime 对齐；权重与 ONNX 仍是本机 `artifacts/`，未提交 Git。
- `decision.reward_evidence`：已完成离线收益证据与晋级门禁。它只接受 train 的 `cross_fitted` 证据和 val 的 `held_out_validation` 证据；拒绝 test、训练内预测和候选集合漂移。`tools.run_decision_v2_experiment` 可在 GPU 机器产生所需 OOF 预测制品，但候选结论必须再经固定 val 比较后人工审阅。
- `decision.build_reward_evidence` 与 `decision.train_v2`：已提供 Decision v2 的候选训练链路。前者只把 train 的 `cross_fitted` 检测预测和 val 的 `held_out_validation` 检测预测，结合固定 split 的图像、标签 SHA256，写成可审计收益证据；test 只可保留在 manifest 索引中，不能被读取、写入或参与奖励。后者只从该证据训练候选权重，输出状态固定为 `candidate_not_promoted`，不会修改 registry、正式 Pipeline 或当前 `rule_decision_v1` 性能基准。
- **Decision v2 GPU 候选已验收且不晋级。** 回传 ZIP 的 SHA256、内部文件哈希和 PyTorch 加载均通过；固定 val 上 candidate mAP50=`0.764958`，rule mAP50=`0.769308`，差值为 `-0.004350`，且 `test_used=false`。因此没有修改 registry 或正式 Pipeline，详细证据见 [Decision v2 GPU 回传验收](../docs/metrics/decision_v2_gpu_handoff.json)。
- `pipeline.formal.build_formal_pipeline()` 已装配 `LearnedDecisionEngine`，并完成 IR/SAR 实图、Router fallback 追踪和 `strategy_ablation_v1`。无权重的 `build_v1_demo_pipeline()` 仍装配规则决策，供 CI/Demo 使用。

`decision_v1` 的当前监督是“已知 IR/SAR 传感器对应同模态检测器”的可部署路由基线。验证集路由准确率为 `1.0`，但这一指标**不等于目标检测 mAP 提升**。`strategy_ablation_v1` 已在 106 张 test、同一 Scene/Quality 结果和同一 IR/SAR 正式检测权重下比较：`rule_decision_v1` 本地 101-point mAP50 为 `0.720158`，`decision_v1` 为 `0.704986`。所以 `decision_v1` 不晋级为性能策略，不在 test 上调参；下一版只能以 train/val 检测收益生成监督后再冻结测试。

项目要求至少三个不同功能模型时，`decision_v1` 负责任务决策功能；IR/SAR 两个 Detector 都属于目标检测这一种功能，不能替代决策模型的独立职责。

## 接口

```python
DecisionEngine.plan(scene: SceneResult, quality: QualityResult) -> StrategyResult
```

`LearnedDecisionEngine` 的稳定导入与实例化方式如下。`model_path` 必须是本机验证过 SHA256 的正式制品，集成方必须从 registry 显式获取资源，不得从文件名猜版本。

```python
from decision.adapter import LearnedDecisionEngine

engine = LearnedDecisionEngine(
    "artifacts/models/decision/decision_v1/model.pth",
)
strategy = engine.plan(scene_result, quality_result)
```

已知 IR/SAR 产生 `det_ir` 或 `det_sar` 请求；`UNKNOWN` 传感器返回 `baseline`，并设置 `fallback_used=True`、warning `unknown_sensor`。请求值不代表最终实际检测器，Pipeline 必须记录 `requested_detector_id`、`resolved_detector_id`、`fallback_used` 和 `fallback_reason`。

最小结果形状：

```json
{"contract_version":"1.0","frame_id":"ir_air_000001","trace_id":"trace_001","detector_id":"det_ir","preprocess_ops":["raw"],"input_size":[640,512],"conf_threshold":0.25,"nms_threshold":0.45,"fusion_mode":"none","fallback_used":false,"strategy_version":"decision_v1","warnings":[]}
```

未知传感器的决策 fallback 仍是合法的 `StrategyResult`：

```json
{"contract_version":"1.0","frame_id":"unknown_000001","trace_id":"trace_001","detector_id":"baseline","preprocess_ops":["raw"],"input_size":[640,512],"conf_threshold":0.25,"nms_threshold":0.45,"fusion_mode":"none","fallback_used":true,"strategy_version":"decision_v1","warnings":["unknown_sensor"]}
```

## 模型与数据边界

`decision_v1` 的 11 维输入严格来自公共 Contract：四维 scene one-hot、三维 sensor one-hot、`blur_score`、`contrast_score`、`noise_score` 与 `brightness_score`。模型不读取图像文件名、路径、YOLO 标签、检测器实现或测试集标签。

训练仅读取 `docs/scene_manifest.csv` 中的 `train=540` 和 `val=104` 行。test=106 保留给正式端到端评估，不能用来生成监督、选策略或调阈值。正式资源登记在[模型注册表](../configs/model_registry.yaml)，本次指标和局限见[decision_v1 指标](../docs/metrics/decision_v1.json)。

## 本地命令

先按根目录 README 运行 `tools.bootstrap_local_data`，再生成同一台机器上的 `scene_v1` 权重。以下命令在仓库根目录执行。

```powershell
# 训练固定 decision_v1，并在 val 上选择权重；不会读取 test split
& ".\.venv\Scripts\python.exe" -m decision.train `
  --config decision/configs/decision_v1.yaml

# 导出 batch=1 的 [1, 11] ONNX，并与 PyTorch 固定输入输出对照
& ".\.venv\Scripts\python.exe" -m decision.export_onnx `
  --config decision/configs/decision_v1.yaml

# 用公共部署工具检查 ONNX、opset、输入输出、SHA256 与 CPU Runtime 对照
& ".\.venv\Scripts\python.exe" -m deployment.check_onnx `
  --model artifacts/models/decision/decision_v1/decision_v1.onnx `
  --spec artifacts/models/decision/decision_v1/model_spec.yaml `
  --report artifacts/models/deployment/decision_v1/onnx_check.json `
  --artifact-kind formal

# 决策模型、注册表和接口相关测试
& ".\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_decision_model.py tests/test_model_registry.py

# 决策收益证据来源与验证集晋级门禁；不读取或评估 test split
& ".\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_decision_reward_evidence.py tests/test_decision_model.py `
  tests/test_strategy_ablation.py

# 由冻结的 OOF/held-out detector predictions 生成 v2 收益证据；test 不参与
& ".\.venv\Scripts\python.exe" -m decision.build_reward_evidence `
  --predictions artifacts\runs\decision_evidence\detector_predictions.jsonl `
  --split-manifest docs\base_split_manifest.csv `
  --dataset artifacts\yolo_dataset `
  --output artifacts\runs\decision_evidence\decision_v2_evidence.jsonl

# 仅训练候选决策模型；成功也只会写 candidate_not_promoted 制品，仍需独立 val mAP50 晋级比较
& ".\.venv\Scripts\python.exe" -m decision.train_v2 `
  --config decision\configs\decision_v2.yaml `
  --evidence artifacts\runs\decision_evidence\decision_v2_evidence.jsonl

# 默认 dry-run：固定三折 train-only OOF 分组与八个 YOLO 任务，不训练、不读取 test
& ".\.venv\Scripts\python.exe" -m tools.run_decision_v2_experiment `
  --dataset artifacts\yolo_dataset `
  --output artifacts\runs\decision_v2_oof `
  --device 0 `
  --dry-run

# 需要 CUDA PyTorch 的 GPU 上一次完成 OOF detector -> reward evidence -> Decision v2 candidate；
# 需已具备 scene_v1 本机权重，val 不参与 detector checkpoint 选择，test 不参与本命令
& ".\.venv\Scripts\python.exe" -m tools.run_decision_v2_experiment `
  --dataset artifacts\yolo_dataset `
  --output artifacts\runs\decision_v2_oof `
  --device 0 `
  --epochs 10 `
  --execute

# 仅当八个 OOF 检测任务已完成、后续收益证据或候选训练失败时使用：
# 校验并复用 plan.json、detector_predictions.jsonl 和 OOF 作业来源制品，不调用 YOLO，也不要求 CUDA
& ".\.venv\Scripts\python.exe" -m tools.run_decision_v2_experiment `
  --dataset artifacts\yolo_dataset `
  --output artifacts\runs\decision_v2_oof `
  --resume-from-predictions

# 只在固定 val 比较 rule 与 candidate 的本地 mAP50；更高也只写 promotion_review_required，
# 不自动改 registry 或线上 Pipeline
& ".\.venv\Scripts\python.exe" -m tools.evaluate_decision_v2 `
  --dataset artifacts\yolo_dataset `
  --run-root artifacts\runs\decision_v2_oof `
  --device cpu

# 冻结 test 的策略比较；只评估，不在 test 上调参
& ".\.venv\Scripts\python.exe" -m tools.evaluate_strategy_ablation `
  --dataset artifacts\yolo_dataset `
  --output artifacts\runs\strategy_ablation_v1\strategy_ablation.csv `
  --metrics docs\metrics\strategy_ablation_v1.json
```

恢复模式会重新生成预期 OOF 计划并与已有 `plan.json` 做严格类型比较，再检查 `detector_predictions.jsonl` 的 train/val 覆盖、折号分配、图像与标签哈希、候选来源和 test 隔离。原运行目录还必须保留 8 份 `detector_jobs/<job_id>/training_manifest.csv` 与 8 份 `detector_models/<job_id>/weights/last.pt`，恢复入口会把其 SHA256 与每条预测的 provenance 对齐。校验通过后，它只继续生成收益证据、Decision v2 候选和 `run_report.json`；不会重新训练八个检测任务，也不会修改预测文件。保留原运行目录，恢复时不要使用 `--overwrite-artifacts`。如果候选目录已有不完整制品，应先保留现场并检查失败原因，不要覆盖整次 OOF 运行。

上述 CPU 对齐与 micro-benchmark 不代表 310B、OM、ACL 或整链路 FPS。那些结果只能由 `deployment/` 在真实设备环境中补充。

## MVP/reference 边界

- `quality_baseline.py` 与 `rule_based.py` 是 MVP/reference，实现接口联调、可解释 fallback 和消融基线，不是学习式质量/决策模型。
- `model.py`、`train.py`、`adapter.py`、`export_onnx.py` 与 `configs/decision_v1.yaml` 构成 `decision_v1` 本地正式模型交付。
- `decision_v1` 只证明可复现的已知模态路由与 CPU ONNX 等价。`strategy_ablation_v1` 已表明它未带来检测收益，不能替代 `rule_decision_v1` 作为当前性能基准，更不证明硬件性能。
- 检测权重加载、实际 detector fallback、NMS、原图坐标恢复和增量候选选择不属于本目录。

**退役条件：**formal Pipeline 注入、冻结 test 消融和 fallback 记录已经完成，但结果尚不支持退役。只有后续策略在 train/val 上确定动作与阈值、冻结后 test 明确优于 `rule_decision_v1`，并且所有正常/fallback 回归测试通过时，规则决策才可以退役；不得为了满足此条件在 test 上调参。`BasicQualityEstimator` 可继续作为非监督质量特征提取器；若替换，必须保持 `QualityResult` Contract 与数值边界。
