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

2026-09-14 旧类保持代码已经修复，完整证据与下一步见 [任务清单](../docs/issue_backlog.md#2026-09-13-旧类保持阻断与修复顺序)。正式训练保留原 `ultralytics_feature_distillation`，并增加 `old_class_bernoulli_kl_v1` 旧类输出监督；元数据必须同时证明旧类有效前景锚点和正损失步骤。现有 score-sprint 回传在 R2 validation 的旧类 AP 为零，仍不得作为得分保底候选；需要用修复后的代码重新生成短程候选。

`tools.select_incremental_candidate` 现在先要求每个模态同时具有正的新类 AP 和旧类代理 AP，再按原策略排序；全部不合格则退出码 2，不写入或覆盖选择报告。零旧类 AP（包括旧类验证证据缺失而得到零的情况）必须停止并补证，不能跳过。正 AP 只是最低可用性门禁，不等于满足 KRR 或比赛分数；现有历史包仍保留，不会被自动删除或撤换。

> **历史交付记录，非当前精度验收结论。** 官方 Round 1 数据准备与早期 GPU 重训曾交付，但当前仍需修复旧类保持。已收到 `datasets_r2_inc_train`，并通过只读审计：140 张图像、140 个标签、1006 个框，IR 100、SAR 40，尺寸均为 640x512。训练入口只接受 `incremental_round_N` stage，拒绝 `base_train`、`base_val`、`base_test`、`val` 和 `test`；**不得使用 base 图像或标签训练**，正式轮次只读取组委会指定的 R2 增量图片与标签。

`IncrementalBuffer` 是当前正式在线 metadata-only 选择实现：只记录候选身份和不确定性，不复制受限图像、不做 Replay、不在线更新模型，并且 val/test 永不进入训练候选池。离线 KD/LwF、Evaluator 与官方指标继续保持独立边界。

2026-08-26 首轮 IR/SAR 候选均通过 ZIP 哈希、基础权重身份、KD step、收敛记录和六类 YOLO 权重加载校验，但在 `ir_r2_inc_forest_000001`、`sar_r2_inc_forest_000001` 上都输出 300 个检测框并打满默认 `max_det`。候选三尺度新类别 bias 接近 0，而旧检测头同尺度 bias 均值约为 `-8.6/-7.2/-5.8`；PR #59 改为继承同尺度旧类别 bias 均值后重新训练。重训候选已通过饱和门禁：相同样本均输出 6 框；全部 100 张 IR 图像每图 5–10 框、40 张 SAR 图像每图 3–10 框，饱和图为 0。该扫描只使用训练数据排除实现故障，不是官方精度评估；重训候选不进入 registry、不接入 Pipeline、不登记 New-mAP50/KRR，等待官方增量测试集。完整哈希、训练元数据、首轮失败对照和全量扫描见 [Round 1 GPU 回传验收](../docs/metrics/incremental_round_1_gpu_handoff.json)。

官方 `classes.txt` 固定六类：`0 soldier`、`1 small_aircraft`、`2 warship`、`3 tank`、`4 patrol_boat`、`5 armored_vehicle`。旧类 ID 0-3 不变。正式数据准备会完整复制指定 R2 中 0-5 类合法标注，也会保留只含旧类的 R2 图像；类别名从复制到本地 artifact 的官方 `classes.txt` 读取，代码和 YAML 不重复手写未来类别名。

`tools.prepare_incremental_round` 会在 `artifacts/incremental_round_1_full_labels/` 中建立 IR/SAR 独立视图、完整 R2 标签副本、审计报告和可移植 manifest。它只读原始包，不覆盖已有 artifact；正式预检会核对标签类别与 manifest 来源类别一致，防止复用旧的仅新类缓存。IR 配置只能路由到 `det_ir`，SAR 配置只能路由到 `det_sar`；`--dry-run` 会先验证该边界且不会创建训练输出。

### R2 候选选择

`candidate_selection.py` 将 GPU 回传候选限制在官方 R2 `incremental_round_1` 的 `val` 指标中比较：新类 mAP50 优先，差距不超过 `0.005` 时比较旧类代理 mAP50，再比较 teacher drift 和更新时延。它拒绝 R1/base/test 指标和输出饱和候选，结果始终标记为等待官方 New-mAP50/KRR：

```powershell
& ".\.venv\Scripts\python.exe" -m tools.select_incremental_candidate `
  --config incremental\configs\round_1_candidate_selection.yaml `
  --metrics artifacts\experiments\incremental_round_1_gpu_metrics.json `
  --output artifacts\experiments\incremental_round_1_selection.json
```

GPU 运行矩阵、回传字段和禁止使用的数据范围见 [R2 增量模型冲分 GPU 操作单](../docs/GPU_INCREMENTAL_SCORE_SPRINT.md)。

> **代理阶段已交付（v1 proxy）。** 输出头扩展、KD/LwF、Evaluator、指标计算链路、代理 smoke 测试全部完成。
> ⚠️ 代理结果只能证明算法链路可以运行，**不得登记为比赛正式 New-mAP50/KRR**。
> 以上是历史权重记录。代码缺口已修复，但新的 IR/SAR 权重仍需短程 GPU 训练和固定 R2 validation，之后才可恢复完整候选矩阵。

### 已完成

下表记录历史组件实现，不表示已通过当前旧类保持验收；其中 KD/LwF loss 工具的存在不代表正式 Trainer 已调用旧类输出损失。

| 模块 | 文件 | 状态 |
|------|------|------|
| Manifest 加载与校验 | `manifest.py` | ✅ 7 字段解析、stage 校验、错误测试（750 行） |
| 在线候选选择器 | `buffer.py` | ✅ v1 `IncrementalSelector`，确定性阈值，不训练 |
| 检测头扩展 | `distillation.py` | ✅ `extend_yolo_head()` 旧权重拷贝 + 新类别继承同尺度旧类负 bias 先验，避免预测饱和 |
| KD/LwF loss | `distillation.py` | ✅ `KDLoss` + `LwFLoss` + teacher clone/freeze |
| 训练 CLI | `train_incremental.py` | ✅ 完整训练循环（ultralytics + PyTorch 双路径）+ 收敛记录 |
| 离线 Evaluator | `evaluator.py` | ✅ `IncrementalEvaluatorImpl` + KRR/New-mAP 计算 |
| 评估 CLI | `evaluate.py` | ✅ `--config` / `--from-training-dir` / 自动晋级逻辑 |
| 代理数据 YAML 生成 | `data_config.py` | ✅ 从 manifest 过滤 new-class 样本生成 YOLO data.yaml |
| 正式 Round 1 数据准备 | `official_round.py`、`tools/prepare_incremental_round.py` | ✅ IR/SAR 独立 artifact view、R2 全标签保留、SHA256 snapshot |
| 正式 Round 1 配置 | `configs/official_round_1_ir.yaml`、`configs/official_round_1_sar.yaml` | ✅ IR/SAR 路由、manifest、独立训练输出；新训练默认使用 R2 `raw` 图像，并显式记录基础训练、R2 增量训练与运行时三段预处理来源 |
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

### 训练（官方 Round 1）

**当前只允许短程验证：**代码已通过梯度、教师冻结、保存重载和六类 ONNX 导出测试，但尚无新 GPU 精度证据。先按相同固定 R2 train/val 各生成一个 IR/SAR 短程候选；旧类代理 AP 和新类 AP 均为正后，再恢复完整候选矩阵。只运行 `--dry-run` 不代表模型有效。

```powershell
# 0. 正式 GPU 路径必须通过 CUDA 门禁；输出中的 accelerator.cuda_available 必须为 true。
& .\.venv\Scripts\python.exe -m tools.check_training_environment --require-cuda

# 1. 只读审计并建立本机 Round 1 数据视图；替换 source 为本机官方包位置。
& .\.venv\Scripts\python.exe -m tools.prepare_incremental_round `
  --source "D:\path\to\datasets_r2_inc_train" `
  --output artifacts\incremental_round_1_full_labels

# 2. 训练前正式预检：IR 100 样本只匹配已登记的优化 IR 基座权重。
& .\.venv\Scripts\python.exe -m incremental.train_incremental `
  --config incremental\configs\official_round_1_ir.yaml `
  --base-checkpoint artifacts\models\detection_candidates\det_ir_raw_e100_candidate\model.pt `
  --registry configs\model_registry.yaml `
  --dry-run

# 3. GPU 正式训练：基础权重 SHA256 必须与 registry 完全一致；训练图像和标签只来自 R2。
# 配置默认输出到 round_1_optimized_base，避免覆盖已回传的候选。
& .\.venv\Scripts\python.exe -m incremental.train_incremental `
  --config incremental\configs\official_round_1_ir.yaml `
  --base-checkpoint artifacts\models\detection_candidates\det_ir_raw_e100_candidate\model.pt `
  --registry configs\model_registry.yaml `
  --output-dir artifacts\models\incremental\round_1_optimized_base\ir

# SAR 使用同样流程，但必须传 SAR 配置和优化 SAR 基座权重。基础权重历史上可来自
# denoise_light 数据视图；Round 1 配置默认用 raw R2 图像训练，并在 training_metadata.json
# 中分别记录 base_train_mode、incremental_train_mode 和 runtime_mode。R2 源图文件不会被改写。
& .\.venv\Scripts\python.exe -m incremental.train_incremental `
  --config incremental\configs\official_round_1_sar.yaml `
  --base-checkpoint artifacts\models\detection_candidates\det_sar_denoise_light_e50_candidate\model.pt `
  --registry configs\model_registry.yaml `
  --output-dir artifacts\models\incremental\round_1_optimized_base\sar
```

### 训练输出

- `candidate_round_1.pt` — 当前模态的六类正式数据候选权重，尚未经过官方增量测试集晋级。
- `incremental_data.yaml` — 从当前 Round 1 manifest 生成的 YOLO 训练数据配置。
- `training_metadata.json` — 基础/候选 SHA256、seed、KD step、teacher/student device、收敛日志、训练耗时和版本信息。

正式元数据必须包含正数 `kd_step_count`、`distillation_backend=ultralytics_feature_distillation`、`old_class_output_distillation=old_class_bernoulli_kl_v1`、正数 `old_class_output_positive_steps`，且 teacher/student 位于同一 CUDA device；证据不完整时训练入口或交接包工具不会放行候选。

### GPU 结果交接

GPU 电脑把 IR/SAR 输出放在同一个 `round_1` 根目录后，用公共工具生成带 SHA256 清单的私有 ZIP：

```powershell
& .\.venv\Scripts\python.exe -m tools.gpu_handoff pack `
  --profile incremental_round_1 `
  --source artifacts\models\incremental\round_1 `
  --commands-file artifacts\runs\gpu_commands.txt `
  --registry configs\model_registry.yaml `
  --output D:\transfer\incremental_round_1_handoff.zip
```

负责人电脑只通过验证器导入，不手工解压：

```powershell
& .\.venv\Scripts\python.exe -m tools.gpu_handoff verify `
  --archive D:\transfer\incremental_round_1_handoff.zip `
  --registry configs\model_registry.yaml `
  --output-root artifacts\imported_gpu_runs
```

原始数据、基础/候选权重、训练目录、命令记录和交接 ZIP 均不得提交到 Git；通过网盘、移动硬盘或其他受限渠道传递。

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
- 离线训练不得读取旧基础样本：`train_incremental.py` 和 `data_config.py` 内置 stage/class 守卫，只允许明确声明的 `incremental_round_N` 进入训练数据；它们不依赖文件路径中是否出现 `R1` 等字符串作判断。
- 基础类别名从 `configs/data_split_v1.yaml` 读取；未来类别名只能由 `incremental_data.classes_path` 加载官方 `classes.txt`，并拒绝重映射已有类别 ID 或重复类别名。
- proxy 实验不代表正式比赛指标：所有代理配置、版本号、CLI 输出和元数据均含 `proxy` 标记，不得登记为正式 New-mAP50/KRR。
- Round 1 数据准备和预检只是必要条件；当前还须完成旧类保持修复及短程验证才允许恢复正式 GPU 训练。候选权重不可提前登记为比赛最终结果。
- 离线 `IncrementalEvaluator` 根据 old/before、old/after、New-mAP50 和 KRR 做出 promote/reject 决策，不能退回 `bool consider()`。

**退役条件：**正式增量训练完成固定 test split 评估、登记正式模型版本、通过契约测试并记录官方 New-mAP50/KRR 后，proxy 配置和代理实验权重停止使用。仍需保留的算法烟雾测试逻辑应迁入测试夹具或明确的 reference 区。

## 旧基础样本 Replay

- 本次增量学习方案（#22）**不建立也不使用旧基础样本 replay buffer**。
- `incremental/buffer.py` 仅存储在线候选 metadata（frame_id、image_path、stage、reason、uncertainty_score），不复制、缓存或重建任何 base 图像像素或标签内容。
- 离线训练管线 `train_incremental.py` 只从 manifest 中按 `new_class_ids` + 合法 `stage_filter` 筛选增量样本，不从 buffer 读取旧样本。
- 正式训练在 R2 输入上使用教师旧类输出监督保护旧类，同时保留特征蒸馏，不重放旧训练样本；是否真正保持精度仍以固定 R2 validation 和后续官方 KRR 为准。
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
