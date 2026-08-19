# Decision v2 收益证据设计

## 目标

为后续 `decision_v2` 建立可审计、无 test 泄漏的离线监督入口。该模型只在
`det_ir` 与 `det_sar` 两个稳定路由 ID 间选择，检测阈值继续由候选检测器的冻结配置决定。

本设计不重训正式检测器、不生成伪 OOF 结果、不改写 `decision_v1`、模型注册表或在线
Pipeline。只有 evidence 制品经验证且验证集收益超过规则策略时，才允许后续单独的模型
训练与晋级 PR。

## 候选与数据隔离

- 候选集合固定为 `det_ir`、`det_sar`；每次 evidence 生成必须为两个候选都提供分数。
- `train` 样本仅接受 `cross_fitted` 预测：预测该帧的候选检测器训练数据中不得包含该帧，
  并记录 fold ID、训练集 manifest SHA256、模型版本和模型 SHA256。
- `val` 样本仅接受 `held_out_validation` 预测：候选检测器只能由 canonical `train` 训练，
  不得用 val 或 test 优化权重、阈值或后处理。
- `test` 行、标签、预测、指标和文件路径一律拒绝。test 只在候选动作、模型和阈值全部冻结
  后由独立评估流程使用一次。
- IR/SAR 是独立输入；候选比较不假设同名帧跨模态配准，也不做同步增强或融合。

## Evidence 制品

制品采用 JSONL，每行表示一帧，由 `decision.reward_evidence.DecisionRewardEvidence` 的
字段扩展得到：

```json
{
  "evidence_version": "decision_reward_v2",
  "frame_id": "ir_air_000001",
  "split": "train",
  "source": "cross_fitted",
  "fold_id": "fold_0",
  "candidate_utilities": {"det_ir": 0.81, "det_sar": 0.37},
  "candidate_provenance": {
    "det_ir": {"model_id": "det_ir_oof_fold_0", "model_sha256": "..."},
    "det_sar": {"model_id": "det_sar_oof_fold_0", "model_sha256": "..."}
  }
}
```

`candidate_utilities` 的每个值都是 `[0, 1]` 内有限数。它不是单帧 mAP50：全局 mAP50 不可
无歧义地拆为单帧标签。v2 使用固定 IoU=0.50 的逐帧、按类别一对一匹配 detection F1 作为
训练收益；正式晋级仍以独立 held-out validation 的全局 mAP50 和规则策略比较决定。

制品顶层报告额外记录 canonical split manifest、候选集合、reward 定义、生成命令、seed 和
环境版本。JSON 序列化必须使用 `allow_nan=False`。

## 生成流程

1. 使用固定 group-aware development folds 划分 canonical `train`；每折分别训练 `det_ir`
   和 `det_sar` 候选，预测其未见 fold 的 train 帧。
2. 使用 canonical `train` 完整训练两个同配置候选，只预测 canonical `val` 帧。
3. 对每个 frame/candidate 以固定模型输出、固定阈值和本帧 YOLO 标签计算逐帧 F1@0.50；
   标签只留在离线 evidence 生成阶段。
4. 校验制品 split/source/fold/candidate/provenance，写入 `artifacts/runs/decision_evidence/`。
5. `decision_v2` 训练器只读取已验证 evidence、SceneResult 和 QualityResult 特征；不得读取
   YOLO 标签、检测器权重、文件名或 test 数据。
6. 使用 validation 评估决策收益。仅当超过冻结 `rule_decision_v1` 的 validation mAP50 且
   无 fallback/契约回归时，才创建晋级候选；否则保留规则策略。

## 错误与验收

以下情形必须失败而非静默降级：缺少候选、候选集合漂移、重复 frame、非有限收益、test split、
train 非 OOF、val 非 held-out、缺少模型哈希、fold 与 source 不一致、以及 evidence 与
canonical split 不一致。

验收分三层：

1. 纯数据测试验证制品字段、拒绝路径和确定性；
2. 小型 fake detection 测试验证逐帧 F1 与 train/val 隔离；
3. 真实检测 OOF 运行生成制品后，独立运行 decision 训练和 validation 比较。真实训练完成前
   不宣称 `decision_v2` 已完成或优于规则。
