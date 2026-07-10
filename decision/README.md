# 任务决策模块

负责人：同学 3。该模块是比赛要求中的独立任务决策能力，不应被隐藏在检测脚本内部。

## 模块职责

- 消费 `SceneResult` 和 `QualityResult`；
- 输出检测器、预处理、输入尺寸、置信度阈值和 NMS 阈值；
- 在低置信度或模块失败时给出保守 fallback；
- 完成“固定策略 vs 决策策略”消融。

## 非职责

- 不读取或修改 YOLO 标签；
- 不训练 `det_ir/det_sar`；
- 不执行 NMS；
- 不报告检测 mAP 或板端 FPS。

## 上下游关系

- 上游：`scene_understanding/`；
- 下游：同学 4 的 Detector Router；
- 调用方：同学 1 Pipeline；
- 当前公共类型：`common.contracts.StrategyResult`。

## 当前实现

`rule_based.py` 提供可运行的规则 baseline。当前代码只接收 `SceneResult`，尚未独立接收 `QualityResult`，且 Pipeline 尚未执行所有 `preprocessing_mode`；这些属于后续联调任务。

## 当前调用

```python
from decision.rule_based import RuleBasedPlanner
from scene_understanding.baseline import BaselineSceneAnalyzer

scene = BaselineSceneAnalyzer().analyze(item)
strategy = RuleBasedPlanner(detector_name="baseline").plan(scene)
```

## 目标输出 Mock

```json
{
  "frame_id": "ir_r1_base_air_000001",
  "detector_id": "det_ir",
  "preprocess_ops": ["raw"],
  "input_size": [640, 512],
  "conf_threshold": 0.25,
  "nms_threshold": 0.45,
  "fusion_mode": "none",
  "fallback_used": false,
  "strategy_version": "decision-v1"
}
```

## 测试

```powershell
python -m pytest -q tests/test_demo_pipeline.py tests/test_contracts.py
```

## 验收

- 同一输入和配置得到可复现策略；
- 所有阈值在 `[0,1]`；
- IR 默认路由 `det_ir`，SAR 默认路由 `det_sar`；
- 未知传感器或低置信度场景必须设置 `fallback_used=true`；
- 输出可被 detection 模块直接消费；
- 提供固定策略和决策策略的检测指标对比。

## 规划中的目标文件

```text
decision/decision_model.py
decision/strategy_config.yaml
docs/strategy_ablation.csv
```
