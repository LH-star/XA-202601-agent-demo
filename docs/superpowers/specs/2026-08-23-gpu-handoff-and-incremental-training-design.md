# GPU 训练交接与增量训练修正设计

## 目标

修复 R2 Round 1 正式增量训练链路，使另一台 NVIDIA GPU 电脑产出的候选权重可以被负责人电脑验证、导入和继续评估。同时将包含受限路径与操作细节的 GPU 手册保留为本地私有文件，不再通过 GitHub 分发。

## 边界

- 不修改 R1、R2 原始数据。
- 不把原始数据、模型权重、GPU 运行目录或私有 GPU 手册提交 GitHub。
- 公共仓库保留训练代码、配置、交接工具、接口说明和自动化测试。
- GPU 手册保持单文件，在内部区分 Decision v2 OOF 与 R2 Round 1 增量训练。
- 正式增量训练只读取当前 R2 增量数据，不读取 R1/base 图像或标签。
- 候选权重在官方测试集评估前不得自动晋级或覆盖稳定模型。

## 私有手册

仓库中已跟踪的 `docs/gpu_machine_runbook.md` 将删除，根 README 和文档测试同时移除该链接。最新版手册保存在本机忽略目录：

`artifacts/private_guides/gpu_machine_runbook.md`

该文件可通过受限渠道单独发送到 GPU 电脑，但不属于 PR 内容。

## 正式 KD/LwF 训练

当前实例级 `forward` 替换会被 Ultralytics 重新构造 Trainer 模型时丢失。修正后由自定义 DetectionTrainer 明确接收扩展后的 student 模型，并在 Trainer 实际使用的模型上安装 KD loss。teacher 必须冻结并与当前 batch 位于同一 device。

训练至少记录以下证据：

- 每个 epoch 的 detection、KD 和 total loss；
- KD step 数量大于零；
- teacher 与 student 的 device；
- 基础权重和候选权重 SHA256；
- seed、配置快照、Ultralytics/PyTorch/CUDA 版本与训练耗时。

若正式配置训练结束后 KD step 为零、loss 非有限值或收敛记录为空，训练命令必须失败，不得发布候选权重。

## 基础权重身份

正式配置中的 `base_model.model_version` 是唯一身份来源。训练入口从 `configs/model_registry.yaml` 加载该资源，要求：

- IR 配置只能使用 `det_ir_v1`；
- SAR 配置只能使用 `det_sar_v1`；
- 传入权重的 SHA256 必须与 registry 一致；
- registry 缺少 SHA256、资源类型不符或哈希不一致时立即停止。

检查在创建输出目录和开始训练前完成。

## GPU 结果交接包

新增 `tools/gpu_handoff.py`，提供 `pack` 与 `verify` 两个子命令。

`pack` 在 GPU 电脑上执行，按 `decision_v2` 或 `incremental_round_1` profile 收集允许回传的文件，生成 ZIP。增量 profile 必须同时包含 IR/SAR 候选权重、两份训练元数据、环境报告和执行命令记录。

ZIP 内包含严格 JSON `handoff_manifest.json`，记录：

- schema 版本、profile、创建时间；
- 每个文件的相对路径、字节数和 SHA256；
- IR/SAR 的基础模型版本、基础权重 SHA256、候选版本和候选权重 SHA256；
- Python、PyTorch、Ultralytics、CUDA 和 GPU 信息；
- 数据版本、随机种子和训练命令。

`verify` 在负责人电脑上执行，先在临时目录完成 ZIP 路径安全、必需文件、大小、SHA256、严格 JSON、模型身份和元数据一致性校验，再原子发布到：

`artifacts/imported_gpu_runs/<profile>/<bundle_id>/`

校验失败时不得留下半成品，也不得修改模型 registry。权重只能通过网盘、移动硬盘或其他受限渠道传输。

## 文档一致性

- 根 README 只说明公共代码状态和交接工具，不链接私有手册。
- `incremental/README.md` 将官方输出改为 `candidate_round_1.pt`、`incremental_data.yaml` 和 `training_metadata.json`。
- CUDA 环境检查使用真实字段 `accelerator.cuda_available`。
- 公共文档明确：自动测试通过不等于真实 GPU KD 训练已经完成。

## 测试

- 单元测试证明自定义 Trainer 返回并训练注入后的 student，而不是新建未注入模型。
- 测试 teacher 跟随 batch device，并拒绝零 KD step、空收敛记录和非有限 loss。
- 测试 IR/SAR registry SHA256 正确通过、错权重和互换权重失败。
- 测试交接包正常打包、校验、导入，以及路径穿越、缺文件、篡改哈希、重复成员和元数据冲突失败。
- 文档测试保证公开 README 不再链接私有手册，正式输出名称保持一致。
- 最终运行专项测试、全量 pytest 与 `git diff --check`。

## 完成条件

代码可以在无 GPU 的 CI 中验证边界和 Trainer 注入；在真实 GPU 电脑上，正式训练只有在 KD step 与元数据证据完整时才产生可交接候选。负责人电脑能够仅凭 ZIP 和仓库代码验证来源、完整性和模型身份，并将结果导入本地 artifacts 继续官方评估。
