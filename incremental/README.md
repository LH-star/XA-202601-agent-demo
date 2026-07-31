# 增量学习模块

在线实现 `common.interfaces.IncrementalSelector` 并返回 `IncrementalSelectionResult`；离线模型比较实现 `IncrementalEvaluator` 并返回 `IncrementalEvaluationResult`。两者不得退回单一 `bool consider()`；资源与接入示例见 [正式模型接入指南](../docs/model_integration_guide.md)。

## 负责人

同学 5，增量学习负责人；New-mAP50 与 KRR 对应赛事 20 分增量指标。

## 模块职责

在线选择不确定或有价值的候选样本，离线完成少样本类别增量训练、旧类知识保持、新类表现评估与候选模型晋级。比赛增量阶段只能使用增量数据集，因此正式路线采用输出头扩展、KD/LwF，必要时评估不保存旧基础样本的 EWC；不承担同学 4 的基础检测器训练。

**核心原则：在线只选择候选，离线才训练和评估。**

## 代码放置位置

`incremental/`；数据来自 `docs/incremental_split_manifest.csv`，基础检测模型和评估协议与同学 4 对齐。

## 安装依赖

在仓库根目录激活虚拟环境后执行：

```powershell
python -m pip install -r incremental/requirements.txt
```

增量学习复用检测模型栈，因此该入口直接继承 `detection/requirements.txt`。正式算法 PR 仍需固定训练配置、随机种子以及 Python、PyTorch、Ultralytics 和加速环境的精确版本。

### 文件说明

| 文件 | 职责 |
|------|------|
| `manifest.py` | manifest 加载与 stage 校验 — `load_incremental_manifest`、`validate_stage`、`IncrementalSample` |
| `buffer.py` | 在线候选选择器 — `IncrementalBuffer`，不训练、不复制图像 |

任务领取、接口交付和验收命令统一见 [同学 5：增量学习交付卡](../docs/issue_backlog.md#同学-5增量学习交付卡)。任务状态只在 backlog 更新，本 README 只说明模块边界和使用方式。

## 当前状态

`manifest`：增量 manifest loader 已完成 (#14)。支持 750 行全字段解析、相对路径解析、class_ids 去重、stage 校验和完整的错误测试。

`buffer`：在线 `IncrementalBuffer.select()` 已实现 v1 `IncrementalSelector` 并返回结构化结果。固定 seed=42（仅用于快照溯源，当前选择逻辑为确定性阈值判断）、data_version="base_split_v1"。候选追踪包含 frame_id、image_path、stage、reason、uncertainty_score。不复制受限图像、不复制原图、不训练模型。正式选样策略、离线 `IncrementalEvaluator`、输出头扩展、KD/LwF/EWC 均未完成。

### 候选追踪规则

1. **确定性阈值选择** — 低置信度样本（最高分 < uncertainty_threshold）作为候选。
2. **seed 仅作溯源** — seed=42 记录在快照中，当前不参与随机抽样。
3. **data_version = "base_split_v1"** — 记录数据版本。
4. **候选记录字段** — frame_id、image_path、stage、reason、uncertainty_score。
5. **不复制原图** — 只存储元数据路径，不拷贝图像文件到 Git。
6. **来源 stage** — 从 `item.meta.split` 自动推导（`train`→`base_train`，`val`→`base_val`，`test`→`base_test`）。
7. **防泄漏** — `val` 和 `test` 样本只评估，不进入训练候选池。

## MVP/reference 边界

- `IncrementalBuffer` 是在线 reference Selector，只保存候选元数据，不复制图像、不确认标签、不训练模型。
- 它当前被 reference Pipeline 使用，但不代表类别增量、KD/LwF/EWC、New-mAP 或 KRR 已实现，也不是旧基础样本 Replay。
- 离线 `IncrementalEvaluator` 不进入逐帧在线 Pipeline。
- 后续正式 Selector 可以替换选样规则，离线训练和模型晋级仍保持独立。

**退役条件：**正式 Selector 完成选样协议、候选可追溯测试并通过 `PipelineComponents.incremental_selector` 接入后，可以停止默认使用该 buffer。若它仍作为简单选样基线，应保留用于消融；只有默认装配、测试和实验均不再引用时才可删除。Evaluator 和离线 KD/LwF 的完成不自动意味着在线 Selector 必须删除。

### 负责人接下来要完成的事项

- 保持在线选样符合 v1 `IncrementalSelector`，并继续返回结构化 `IncrementalSelectionResult`。
- 将离线评估实现为 `IncrementalEvaluator`，返回 `IncrementalEvaluationResult`；在线 Pipeline 不调用 Evaluator。
- 以已登记 base checkpoint 为起点实现输出头扩展和无旧基础样本 KD/LwF；增量阶段不得读取 base 图像或标签。
- 8 月官方数据到达前只允许用明确标记的代理类别划分验证算法，不得登记为比赛正式指标。
- 统一以 mAP50 记录每轮新增 class IDs、base/candidate 版本、old mAP50、KRR、New-mAP50、更新时间、迭代次数、收敛记录和晋级/拒绝原因；mAP50-95 可作为辅助诊断。
- KRR 按 `old_mAP50_after / old_mAP50_before` 计算并允许大于 1；当前 Contract 字段名保持兼容，由 #34 修正数值上限，零分母必须明确失败。
- 未经人工确认的新样本不得进入训练，未达门槛的候选模型不得覆盖稳定模型。
- 向同学 1 提交每轮 New-mAP50、KRR、更新时间、对比图和创新方案说明，用于报告与答辩。

## 输入类型（v1）

在线选择接收 `ImageInput`、`DetectionResult`；离线评估接收 `base_model_version`、`candidate_model_version`、`stage`。

## 输出类型（v1）

在线输出 `IncrementalSelectionResult`；离线输出 `IncrementalEvaluationResult`。两者不能混用。

## 必须实现的 Protocol

```python
class IncrementalSelector(Protocol):
    def select(self, item: ImageInput, detections: DetectionResult) -> IncrementalSelectionResult: ...

class IncrementalEvaluator(Protocol):
    def evaluate(self, base_model_version: str, candidate_model_version: str,
                 stage: str) -> IncrementalEvaluationResult: ...
```

## 最小调用示例

### Manifest 加载

```python
from incremental.manifest import load_incremental_manifest, validate_stage

# 加载 canonical manifest（含类别范围和增量 stage 登记）
samples = load_incremental_manifest(
    "docs/incremental_split_manifest.csv",
    allowed_class_ids={0, 1, 2, 3},
)
assert len(samples) == 750

# 取一个样本
s = samples[0]
print(s.image_path)    # 绝对路径（由 loader 基于 manifest 目录解析）
print(s.class_ids)     # (1,) 去重排序后的 tuple
print(s.stage)         # "base_train"

# stage 校验
validate_stage("base_train")                              # OK
validate_stage("incremental_round_1")                     # ContractError — 需显式登记
validate_stage("incremental_round_1", {"incremental_round_1"})  # OK
```

### 在线候选选择

```python
from incremental.buffer import IncrementalBuffer

buffer = IncrementalBuffer(seed=42, data_version="base_split_v1")

# stage 自动从 item.meta.split 推导，无需手动传递
# val/test 样本始终不进入候选池
result = buffer.select(image_input, detections)

print(result.selected)          # bool
print(result.reason)            # "low_confidence" | "not_selected"
print(result.uncertainty_score) # float in [0, 1]

# 查看已选候选
print(buffer.size)              # 候选数量
print(buffer.snapshot())        # 可复现摘要
```

## 如何单独运行

当前尚无正式 CLI，负责人完成模块后必须补充。

## 测试

```bash
# 专项测试（manifest + interface + manifest 工程）
pytest -q tests/test_incremental_manifest.py tests/test_interfaces.py tests/test_data_engineering_manifests.py

# 全量测试
pytest -q
```

当前 buffer 由 `tests/test_demo_pipeline.py` 覆盖；正式实现必须新增 Selector、Evaluator、晋级/拒绝、KRR/New-mAP 和离线不进入 Pipeline 的测试。

## 禁止事项

- 不修改原始数据、标签、split 或随意创建新类别。
- 在线 Pipeline 不得调用 `IncrementalEvaluator` 或触发训练。
- 不用 `bool` 替代结构化评估结果，不覆盖稳定模型而跳过指标门槛。
- 不读取或提交 base 图像/标签 replay buffer、权重、缓存或训练产物。
- 不复制受限图像到 Git。

## PR 验收标准

- 在线/离线 Protocol、类型和测试严格分离；
- 每次评估记录 base/candidate 版本、方法、old mAP、KRR、New-mAP、耗时与晋级原因；
- 正式训练输入仅来自组委会允许的当前增量数据；代理实验与正式结果明确隔离；
- `promoted=false` 时稳定模型版本不变；
- README、配置、可复现命令与指标摘要齐全；
- manifest loader 可读取全部 7 个字段，stage validator 拒绝未登记的增量 stage。
