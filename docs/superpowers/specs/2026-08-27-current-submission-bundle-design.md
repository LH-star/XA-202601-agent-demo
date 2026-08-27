# XA-202601 当前参赛包设计说明

## 1. 目标

导出一个可交付、可解压验证的当前参赛候选包。该包用于阶段性提交和转移到其他电脑验收，不伪装成已经完成 Ascend 310B 与官方增量评估的最终包。按用户要求不包含演示视频。

## 2. 基线与输出

- 代码基线：`codex/report-rationale-role-update` 的提交 `f3789f0`，包含 `origin/develop` 当前功能与最新总体方案报告修订。
- 输出目录：`D:/Documents/LH/PyTorch/plan/artifacts/submission/`。
- 压缩包：`XA-202601_submission_bundle_20260827.zip`。
- 同目录生成压缩包 SHA256 sidecar，便于传输后核验。
- ZIP 顶层只包含一个目录 `XA-202601_submission_bundle_20260827/`。

## 3. 包含内容

### 3.1 可追踪源码与文档

从冻结 Git 提交导出全部 tracked 文件，包括：

- `common/`、`data_pipeline/`、`scene_understanding/`、`decision/`、`detection/`、`incremental/`、`deployment/`、`pipeline/`；
- `tools/`、`configs/`、`schemas/`、`tests/`、根 `README.md` 和 `requirements.txt`；
- 总体方案报告、数据说明、接口契约、模型接入说明和冻结指标 JSON。

不把 `.git` 历史放入参赛包。

### 3.2 正式模型资源

复制 registry 当前登记且本机 SHA256 校验通过的 8 个正式资源：

- `scene_v1`：PyTorch、ONNX；
- `decision_v1`：PyTorch、ONNX；
- `det_ir_v1`：PyTorch、ONNX；
- `det_sar_v1`：PyTorch、ONNX。

保持 `configs/model_registry.yaml` 使用的相对目录结构，使解压后 `tools.check_project_readiness --artifact-root .` 可以验证资源。

### 3.3 增量候选

只包含修复后并通过饱和门禁的 `incremental_round_1_7dadc16798f5b3e6`：

- IR/SAR 六类候选权重；
- 对应训练 metadata、handoff manifest 和 verification report；
- `docs/metrics/incremental_round_1_gpu_handoff.json`。

该候选放在 `candidates/incremental_round_1/`，不复制进正式 model registry，也不接入正式 Pipeline。旧的饱和失败候选和原始 GPU 交接 ZIP 不进入参赛包。

### 3.4 最小演示输入

从官方数据的冻结 test 中各复制一张无标签图像：

- 一张 IR；
- 一张 SAR。

仅用于解压后的本地单帧 smoke，不包含对应标签，不包含完整原始或处理后数据集。

### 3.5 包内说明和完整性文件

在 ZIP 顶层生成：

- `参赛包说明.md`：当前能力、目录、环境安装、测试、IR/SAR ONNX smoke 命令和已知外部阻塞；
- `PACKAGE_MANIFEST.json`：基线提交、生成时间、正式模型、增量候选、示例输入和排除项；
- `SHA256SUMS.txt`：除自身外所有包内文件的相对路径、大小和 SHA256。

说明必须明确：未包含视频；官方 New-mAP50/KRR 未测量；未执行真实 ATC；无 OM、ACL 和 310B FPS 结果。

## 4. 明确排除

- 原始 R1/R2 数据集和完整 `artifacts/yolo_dataset`；
- `.git`、`.venv`、`__pycache__`、`.pytest_cache`、IDE 文件、工作树和本机绝对路径；
- `runs/`、临时日志、渲染预览、测试缓存和历史 ZIP；
- Decision v2 未晋级候选、增量首个饱和失败候选；
- 演示视频；
- 未实际生成的 OM、ACL 可执行程序和任何虚构 310B 指标。

## 5. 验收流程

1. 对 staging 目录生成逐文件 SHA256，并检查不得包含禁入路径或扩展名。
2. 压缩后重新解压到新的临时目录。
3. 使用项目虚拟环境从解压目录运行 `python -m tools.check_project_readiness --repo-root . --artifact-root .`，要求 9 个内部门禁通过且 8 个正式模型资源均为 `present`。
4. 在解压目录运行一张 IR 和一张 SAR 的 `tools.run_formal_pipeline --runtime onnx`，要求三模型链路执行、请求与解析检测器一致、`fallback_used=false`。
5. 运行不依赖完整私有数据集的公共测试；完整 1153 项基线结果记录在包内说明中，并解释场景训练测试需要本地 bootstrap 数据。
6. 校验 ZIP sidecar SHA256 与实际压缩包一致。

## 6. 完成标准

- ZIP 可正常解压，且只含一个顶层目录；
- 包内说明、manifest 和 SHA256 清单完整；
- 正式模型 8/8 哈希通过；
- IR/SAR CPU ONNX smoke 均通过；
- 没有视频、原始数据、Git 历史、缓存、失败候选或虚构硬件产物；
- 输出明确标记为“当前参赛候选包”，而不是已经满足 310B 终验的最终包。
