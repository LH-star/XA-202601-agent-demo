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

> **正式训练尚未开始。** 当前仓库没有官方 `incremental_round_N` 数据；`base_train`、`base_val`、`base_test` 和 `test` 全部被训练入口拒绝。拿到官方增量包后，先由同学 2 审计并生成该轮 manifest，再填写本模块配置中的新旧类别 ID、数据版本和基础检测器权重。未来类别名只能在配置的 `classes_path` 指向组委会随数据发布的官方 `classes.txt` 后读取；代码和 YAML 都不得手写未来类别名。

> **代理阶段已交付（v1 proxy）。** 输出头扩展、KD/LwF、Evaluator、指标计算链路、代理 smoke 测试全部完成。
> ⚠️ 代理结果只能证明算法链路可以运行，**不得登记为比赛正式 New-mAP50/KRR**。
> 正式官方增量指标待 8 月官方数据到达后按正式轮次重新训练。

### 已完成

| 模块 | 文件 | 状态 |
|------|------|------|
| Manifest 加载与校验 | `manifest.py` | ✅ 7 字段解析、stage 校验、错误测试（750 行） |
| 在线候选选择器 | `buffer.py` | ✅ v1 `IncrementalSelector`，确定性阈值，不训练 |
| 检测头扩展 | `distillation.py` | ✅ `extend_yolo_head()` 旧权重拷贝 + 新通道 kaiming 初始化 |
| KD/LwF loss | `distillation.py` | ✅ `KDLoss` + `LwFLoss` + teacher clone/freeze |
| 训练 CLI | `train_incremental.py` | ✅ 完整训练循环（ultralytics + PyTorch 双路径）+ 收敛记录 |
| 离线 Evaluator | `evaluator.py` | ✅ `IncrementalEvaluatorImpl` + KRR/New-mAP 计算 |
| 评估 CLI | `evaluate.py` | ✅ `--config` / `--from-training-dir` / 自动晋级逻辑 |
| 代理数据 YAML 生成 | `data_config.py` | ✅ 从 manifest 过滤 new-class 样本生成 YOLO data.yaml |
| 配置 | `configs/no_old_data_v1.yaml` | ✅ 代理 old/new 类别划分 + 训练超参 |
| 测试 | `tests/test_incremental_*.py` | ✅ 135 测试覆盖 manifest/training/evaluator/pipeline |

### 文件说明

| 文件 | 职责 |
|------|------|
| `manifest.py` | manifest 加载与 stage 校验 — `load_incremental_manifest`、`validate_stage`、`IncrementalSample` |
| `buffer.py` | 在线候选选择器 — `IncrementalBuffer`，不训练、不复制图像 |
| `distillation.py` | 检测头扩展 + KD/LwF loss + 训练 wrapper |
| `data_config.py` | 从 manifest 构建 YOLO 代理 data.yaml |
| `train_incremental.py` | 离线增量训练 CLI — KD/LwF 完整训练循环 |
| `evaluator.py` | 离线 `IncrementalEvaluator` 实现 — KRR/New-mAP/晋级 |
| `evaluate.py` | 离线评估 CLI — 自动晋级决策 + 输出格式化 |
| `configs/no_old_data_v1.yaml` | 代理实验配置 — old/new 类别划分、训练超参 |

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

### 训练（官方数据到达后）

```bash
# 官方增量训练（必须先完成该轮数据审计）
# 先在配置中将 classes_path 改为官方包中的 classes.txt，替换模板 class IDs 与 checkpoint。
python -m incremental.train_incremental \
  --config incremental/configs/no_old_data_v1.yaml \
  --base-checkpoint artifacts/models/detection/det_ir_v1/model.pt \
  --output-dir artifacts/models/incremental/round_1/

# 仅校验配置和 stage 守卫（不训练）
python -m incremental.train_incremental \
  --config incremental/configs/no_old_data_v1.yaml \
  --dry-run
```

### 训练输出

- `candidate_proxy_v1.pt` — 代理候选权重（⚠️ 不得作为比赛正式模型）
- `training_metadata.json` — SHA256、seed、收敛日志、训练耗时、版本信息
- `proxy_data.yaml` — 生成的 YOLO 格式代理增量数据配置

### 评估

```bash
# 从训练目录读取元数据，传入 mAP 值
python -m incremental.evaluate \
  --from-training-dir artifacts/models/incremental/proxy_round_1/ \
  --old-map-before 0.72 --old-map-after 0.69 --new-map 0.45 \
  --stage incremental_round_1

# 保存结果到文件
python -m incremental.evaluate \
  --base-model-version det_ir_v1 \
  --candidate-model-version det_ir_inc_proxy_v1_r1 \
  --stage incremental_round_1 \
  --old-map-before 0.72 --old-map-after 0.69 --new-map 0.45 \
  --update-time-ms 123456.0 --promoted \
  --output artifacts/models/incremental/proxy_round_1/eval_result.json
```

### 测试

```bash
# 专项测试（按 #22 验收命令）
python -m pytest -q \
  tests/test_incremental_manifest.py \
  tests/test_incremental_training.py \
  tests/test_incremental_evaluator.py \
  tests/test_pipeline_v1.py

# 全量测试
python -m pytest -q
```

## MVP/reference 边界

- 在线 `IncrementalSelector` 只选样，不训练——它是 metadata-only selector，不存储、复制或重建旧基础图像或标签。
- 离线训练不得读取旧基础样本：`train_incremental.py` 和 `data_config.py` 内置 stage/class 守卫，拒绝 `base_train`、`base_test`、`base_val` 和未登记增量 stage 进入训练数据。
- 基础类别名从 `configs/data_split_v1.yaml` 读取；未来类别名只能由 `incremental_data.classes_path` 加载官方 `classes.txt`，并拒绝重映射已有类别 ID 或重复类别名。
- proxy 实验不代表正式比赛指标：所有代理配置、版本号、CLI 输出和元数据均含 `proxy` 标记，不得登记为正式 New-mAP50/KRR。
- 官方增量数据审计完成后，才启动正式轮次训练和评估（待 8 月官方数据到达并由同学 2 审计）。
- 离线 `IncrementalEvaluator` 根据 old/before、old/after、New-mAP50 和 KRR 做出 promote/reject 决策，不能退回 `bool consider()`。

**退役条件：**正式增量训练完成固定 test split 评估、登记正式模型版本、通过契约测试并记录官方 New-mAP50/KRR 后，proxy 配置和代理实验权重停止使用。仍需保留的算法烟雾测试逻辑应迁入测试夹具或明确的 reference 区。

## 旧基础样本 Replay

- 本次增量学习方案（#22）**不建立也不使用旧基础样本 replay buffer**。
- `incremental/buffer.py` 仅存储在线候选 metadata（frame_id、image_path、stage、reason、uncertainty_score），不复制、缓存或重建任何 base 图像像素或标签内容。
- 离线训练管线 `train_incremental.py` 只从 manifest 中按 `new_class_ids` + 合法 `stage_filter` 筛选增量样本，不从 buffer 读取旧样本。
- 旧类知识通过 KD/LwF 蒸馏 teacher 模型的 soft label 保持，不通过重放旧训练样本实现。
- 若后续官方规则允许保留旧类原型、特征摘要或 Fisher 信息，需另开 Issue 评估并实现，不在 #22 范围内。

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
