# 昇腾 310B 部署与工程化模块

ONNX/OM backend 放在对应 `SceneAnalyzer`、`DecisionEngine` 或 `Detector` 封装内部，并把私有输出适配成公共 Contract。逐帧耗时由 Pipeline 汇总为 `DeploymentTimingResult`，离线硬件测试返回 `DeploymentBenchmarkResult`；资源位置与边界见 [正式模型接入指南](../docs/model_integration_guide.md)。

## 负责人

同学 6，昇腾 310B 部署与工程化负责人；端侧 FPS 对应赛事 10 分性能指标。

## 模块职责

接收模型负责人交付的场景、任务决策、检测和增量候选 ONNX，完成模型检查、CPU 对照、ATC 转换、CANN/ACL 推理、端到端计时和板端工程打包。`scene_v1`、`decision_v1`、`det_ir_v1`、`det_sar_v1`、`sensor_v1` 与 Round 1 六类别 IR/SAR 候选已在真实 Ascend310B4 上完成对应的 OM、ACL 技术验收和正式 Pipeline 调用；增量候选仍必须等官方 New-mAP50/KRR 后才可晋级。没有真实设备不得把 CPU 或 mock 结果声明为板端结果。

## 代码放置位置

`deployment/`；模型导出由同学 3、4、5 按各自模型负责，Pipeline 调用由同学 1 集成。

## 安装依赖

普通 CPU 环境在仓库根目录激活虚拟环境后执行：

```powershell
python -m pip install -r deployment/requirements.txt
```

该入口安装公共依赖、ONNX 和 ONNX Runtime，只覆盖模型检查与 CPU 对照。ATC、CANN 和 ACL 由目标 Ascend 环境单独安装，不能写入 pip requirements，也不能用 CPU 验证冒充 310B 实测。

任务领取、接口交付和验收命令统一见 [同学 6：部署与工程化交付卡](../docs/issue_backlog.md#同学-6部署与工程化交付卡)。任务状态只在 backlog 更新，本 README 只说明模块边界和使用方式。

## 当前状态

`cpu_preflight_complete`：

当前已完成 W1 ONNX 交付规范、四个基础正式模型的固定部署 spec、ONNX 文件检查、ONNX Graph 验证、输入输出规格检查、SHA256 校验、Opset 检查、动态轴检查、ONNX Runtime CPU 推理验证、参考输出比较、CPU Benchmark 和报告生成；`OnnxSceneAnalyzer`、`OnnxDecisionEngine` 与 `OnnxYoloDetector` 已通过 `pipeline.formal` 的 `onnx` 入口真实接入。四个基础模型已在 Ascend310B4/CANN 环境完成真实 ATC 转换、OM 加载与 ACL 适配。

当前实现支持在普通 CPU 环境下完成 ONNX 模型交付验收和性能参考，包括：

- ONNX 模型检查 CLI
- ONNX Runtime CPU backend
- Scene/Decision/Detector 的 typed CPU ONNX adapter 与全 ONNX Pipeline 装配
- CPU benchmark（warmup、平均耗时、P95、FPS）
- JSON/Markdown 报告生成
- 四个正式模型的 `deployment/specs/*.yaml`
- ATC 转换前的 registry、模型文件、SHA256、静态 shape 和 SoC 参数门禁
- 默认只生成命令与审计报告、必须显式 `--execute` 才调用 ATC 的转换入口

`ascend310b4_acl` 正式 Pipeline 已在真实板端完成 Scene、Decision、IR Detector 与 SAR Detector 的顺序单帧 warm benchmark：10 次 warmup、30 次测量，IR 平均延迟 `66.92 ms`、`14.94 FPS`，SAR 平均延迟 `66.06 ms`、`15.14 FPS`。这证明基础链路可运行，不代表检测 mAP、冷启动性能或增量候选部署结论。

`docs/metrics/ascend_auto_v7.json` 已登记 `candidate_auto_pipeline_verified`：两张文件名不含模态提示的匿名 smoke 图由 `sensor_v1` 解析为 IR/SAR，分别路由到六类别 IR/SAR 候选；从磁盘解码、Pipeline 到 YOLO 结果文件写出的 10 次 warmup、30 次测量为平均 `102.46 ms`、P95 `124.16 ms`、`9.76 FPS`。该设备技术证据不替代隐藏测试检测 mAP，也不改变候选未晋级状态。

### 当前代码与实际作用

当前目录已实现：

- `check_onnx.py`
  - ONNX 模型检查主入口。
  - 支持模型文件检查、ONNX Graph 验证、输入输出规格检查、SHA256 校验、Opset 检查、动态轴检查等。
  - 支持 `--artifact-kind toy/formal` 区分开发测试和正式模型验收。

- `onnx_runtime_backend.py`
  - ONNX Runtime CPU 推理后端。
  - 用于 ONNX 模型加载、CPU 推理验证和参考输出比较。
  - `formal` 交付必须提供同一输入样本生成的 `reference_input.npy` 和 `reference_output.npy`；缺任一文件即失败，随机输入只用于 `toy` smoke。

- `benchmark.py`
  - CPU Benchmark 工具。
  - 支持 warmup、多轮测量、平均耗时、P95、FPS 和运行环境记录。

- `reporting.py`
  - 报告生成器。
  - 输出 JSON 和 Markdown 格式验证报告。

- `specs/`
  - 固定 `scene_v1`、`decision_v1`、`det_ir_v1`、`det_sar_v1` 的 ONNX I/O、opset、参考张量和 ATC 输入格式。
  - `registry_model_id` 必须与 `configs/model_registry.yaml` 中对应 ONNX 资源一致。

- `ascend/convert_atc.py`
  - 校验正式 spec、registry、模型文件和 SHA256，并根据显式 `soc_version` 生成参数列表。
  - 默认只写 `prepared` 报告；`executed=false`、`atc_verified=false` 不表示 OM 已生成。
  - 只有在真实 CANN/ATC 环境中显式添加 `--execute` 才执行转换。

Contracts v1 已定义 `DeploymentTimingResult` 和 `DeploymentBenchmarkResult`，当前部署模块已完成 CPU/mock 验证闭环，可用于模型交付前检查和性能参考。

当前结论：部署模块已具备 ONNX 检查、CPU backend、benchmark、全模型 CPU ONNX Pipeline 接入和可审计 ATC 门禁；IR/SAR Detector 的 ONNX 解码、host NMS、原图坐标恢复与 PT 对齐已完成。基础四模型、`sensor_v1` 和 Round 1 六类别候选都已有真实 Ascend310B4 ATC、OM、CANN/ACL 与 Pipeline 技术证据。但 2026-09-13 复核已确认 score-sprint 候选旧类 AP 为零，除正式成绩待测外还存在真实的旧类保持阻断；技术可运行不等于模型精度验收通过。修复顺序见 [当前任务](../docs/issue_backlog.md#2026-09-13-旧类保持阻断与修复顺序)。

### Round 1 增量候选上板边界

### 匿名 IR/SAR 输入的 `sensor_v1` 预路由

最终测试文件名不会提供模态信息。完成 `sensor_v1` 训练、ONNX CPU 对齐、ATC 转 OM 和 ACL 语义一致性后，板端正式调用使用 `--sensor AUTO --sensor-model`。该模式把原始输入记为 `UNKNOWN`，由像素模型产生 `SensorResolutionResult`，随后选择既有 `det_ir` 或 `det_sar`；它不从文件名或路径读取提示。未提供 `--sensor-model` 的 `AUTO` 调用会明确失败，不能静默退回基础检测器。

```bash
python -m tools.run_ascend_pipeline \
  --image /root/xa-202601/incoming/anonymous_test_frame.png \
  --sensor AUTO \
  --sensor-model /root/xa-202601/om/sensor_v1.om \
  --scene-model /root/xa-202601/om/scene_v1.om \
  --decision-model /root/xa-202601/om/decision_v1.om \
  --det-ir-model /root/xa-202601/om/det_ir_v1.om \
  --det-sar-model /root/xa-202601/om/det_sar_v1.om \
  --output-json /root/xa-202601/logs/anonymous_pipeline.json
```

此命令已在匿名文件名 smoke 图上完成 `sensor_v1` 板端语义验收和 AUTO 路由。完整路径基准按比赛口径覆盖解码、sensor/scene/decision/detector、后处理和结果写出，当前 2 张匿名 smoke 图循环的 10+30 结果为 `9.76 FPS`；它仍不能替代官方隐藏测试上的检测指标。

### 正式提交结果与全流程 FPS

`tools.run_ascend_submission` 是正式目录推理入口：它递归读取测试图片、运行 Pipeline、将原图 `xyxy_pixels` 检测框写为同相对路径的 YOLO 文本，并在每行末尾写入置信度。输出行严格为 `class_id x_center y_center width height confidence`；无目标图片也会生成空的同名 `.txt`。最终测试文件名不提供模态时必须使用 `--sensor AUTO --sensor-model`，不能从文件名推断模态。

```bash
python -m tools.run_ascend_submission \
  --input-dir /root/xa-202601/incoming/final_test \
  --output-dir /root/xa-202601/results/final_test \
  --sensor AUTO \
  --sensor-model /root/xa-202601/om/sensor_v1.om \
  --scene-model /root/xa-202601/om/scene_v1.om \
  --decision-model /root/xa-202601/om/decision_v1.om \
  --det-ir-model /root/xa-202601/om/final_det_ir.om \
  --det-sar-model /root/xa-202601/om/final_det_sar.om \
  --class-count 6 \
  --report-json /root/xa-202601/logs/final_submission_report.json
```

报告以总帧数除以从磁盘读图开始、到结果 `.txt` 原子写入完成为止的总耗时计算 `end_to_end_fps`。模型加载和 Pipeline 装配明确排除在该统计之外，报告会列出 `image_decode`、`pipeline`、`yolo_result_write` 三个已包含阶段。

`tools.benchmark_ascend_submission` 用代表性图片做 `warmup + repeat` 的完整路径性能测试，输出目录必须和最终提交目录分开。它会重新解码每一帧并写结果文件。只有带 `--acceptance-profile`、模型和运行参数通过配置绑定、且完整测试目录每张图片恰好处理一次时，报告才会写入 `competition_fps_eligible=true`；缺少 profile 或出现输入复用时都会明确标记为开发期技术基准。正式 FPS 还应保留输入清单、输出目录和计时 JSON。

```bash
python -m tools.benchmark_ascend_submission \
  --input-dir /root/xa-202601/incoming/benchmark_images \
  --output-dir /root/xa-202601/results/benchmark_only \
  --sensor AUTO \
  --sensor-model /root/xa-202601/om/sensor_v1.om \
  --scene-model /root/xa-202601/om/scene_v1.om \
  --decision-model /root/xa-202601/om/decision_v1.om \
  --det-ir-model /root/xa-202601/om/final_det_ir.om \
  --det-sar-model /root/xa-202601/om/final_det_sar.om \
  --class-count 6 \
  --warmup 10 --repeat 30 \
  --output-json /root/xa-202601/logs/full_pipeline_benchmark.json
```

### 候选验收配置

`configs/competition_acceptance_v1.yaml` 和 `configs/competition_acceptance_v2.yaml` 保留为早期候选记录；当前板端技术候选使用 `configs/competition_acceptance_v3.yaml`，绑定 score-sprint 选择的 IR C2、SAR C0 六类 OM，以及已在 310B4 实测的 optimized-base 四类 OM 哈希。三者都不是最终成绩声明。配置固定基础四类与增量六类两种状态、IR/SAR 检测 OM 的版本和 SHA256、AUTO 模态判别、阈值及运行处理方式。`training_provenance` 另行记录基础权重历史处理、R2 增量训练处理和板端运行处理，三者不能由模型 ID 互相推断。两种状态必须写入不同的输出目录，避免官方 KRR 的增量前后预测混淆。

新的 `ascend310b4-formal-pipeline-runtime.zip` 会把该 YAML 放入 `runtime_code/configs/`；解压运行包后，目录推理和正式全目录 FPS 都应带上配置和状态。例如六类候选：

```bash
python -m tools.run_ascend_submission \
  --input-dir /root/xa-202601/incoming/final_test \
  --output-dir /root/xa-202601/results/incremental_predictions \
  --sensor AUTO \
  --sensor-model /root/xa-202601/om/sensor_v1.om \
  --scene-model /root/xa-202601/om/scene_v1.om \
  --decision-model /root/xa-202601/om/decision_v1.om \
  --det-ir-model /root/xa-202601/om/det_ir_opt_v1_inc_r2_round_1_score_sprint_c2_candidate.om \
  --det-sar-model /root/xa-202601/om/det_sar_opt_v1_inc_r2_round_1_score_sprint_c0_candidate.om \
  --acceptance-profile /root/xa-202601/app/formal_pipeline_current/runtime_code/configs/competition_acceptance_v3.yaml \
  --acceptance-state incremental_candidate \
  --report-json /root/xa-202601/logs/incremental_candidate_submission.json
```

`report-json` 内的 `acceptance` 字段保存配置 SHA256、模型 SHA256、输入图片哈希清单、状态、类别数和输入是否复用。若模型路径、版本、哈希、类别数或处理模式与冻结配置不一致，命令会在加载 OM 前失败。

### KRR 的四类增量前模型

`det_ir_opt_v1` 与 `det_sar_opt_v1` 是当前六类增量候选的四类父模型。它们已从已登记的 optimized-base 权重导出为静态 ONNX，并通过本地 ONNX Runtime 参考张量验收；导出配置分别为 `detection/configs/det_ir_opt_v1.yaml`、`detection/configs/det_sar_opt_v1.yaml`，模型身份见 `det_ir_opt_v1_onnx`、`det_sar_opt_v1_onnx` registry 条目。SAR 的训练来源为 `denoise_light`，但这两份基础模型和六类候选在板端均按冻结的 `raw` 运行规则处理输入。

该交接只用于产生 KRR 所需的“增量前模型-基础测试集”预测：两份 ONNX 已在 310B4 转为 OM，并以固定 reference 完成 `--class-count 4` 语义对齐；对应 OM SHA256 已写入 `competition_acceptance_v3.yaml` 的 `states.base`。默认验收仍要求 IoU 不低于 `0.95`；对类别、数量、置信度均一致的静态 OM FP16 小框，单边原图坐标偏差不超过 `0.25 px` 也会被记录为受限的量化误差通过。随后以 `--acceptance-state base --submission-set base_model_base_test` 处理官方基础测试集。不得用当前六类候选结果替代这一目录，也不得把 ONNX 哈希写成 OM 哈希。

### 工程保底包与三组运行入口

此处“保底包”仅指可恢复运行的工程快照，不保证比赛得分。相同 106 图的 AUTO 全流程复核为基础旧类 mAP50=0.722106、增量旧类 mAP50/KRR=0；不得继续以候选新类高分或 FPS 掩盖该问题。以下命令保留用于复现，当前模型与参数不变，模型精度修复另行验收。

2026-09-13：四类基础 IR/SAR、六类 score-sprint IR/SAR、sensor、scene、decision 共七份 OM 均已核对实际 SHA256。`run_fallback.sh` 从 v3 配置读取固定阈值、处理方式和官方结果目录名，并在推理前核对 OM 哈希。输出根目录可共用，但已经存在的同角色预测目录不能复用。

在现有 310B4/CANN 环境中，解压工程包后执行（替换数据集路径）：

```bash
cd /root/xa-202601/fallback_delivery
bash runtime_code/deployment/run_fallback.sh base_model_base_test /path/to/base_test /root/xa-202601/results/final_run "$PWD/om"
bash runtime_code/deployment/run_fallback.sh incremental_model_base_test /path/to/base_test /root/xa-202601/results/final_run "$PWD/om"
bash runtime_code/deployment/run_fallback.sh incremental_model_incremental_test /path/to/incremental_test /root/xa-202601/results/final_run "$PWD/om"
```

默认 Python 环境为 `/root/xa-202601/venv`；可通过 `XA_VENV` 指定已有环境。包中的 bootstrap ZIP 只安装 Python 依赖，不包含驱动或 CANN。若需要重建 Python 环境，先解压 `ascend310b4-runtime-bootstrap.zip`，再执行其中 `bootstrap/install_runtime.sh /root/xa-202601/venv`。不需要安装 PyTorch 或 ONNX Runtime 来运行 OM。

三条命令分别产生“基础模型-基础测试集推理结果”“增量模型-基础测试集推理结果”“增量模型-增量测试集推理结果”，每图一个六列 YOLO-confidence TXT，允许空检测文件。每条命令另外输出同名角色 JSON，记录帧数、总耗时、配置摘要和模型哈希。脚本自动预热两条检测路由，正式计时包含读图、推理和结果文件写出。

批量转换审计使用 `python -m tools.check_base_batch prepare|run|evaluate --help`。Windows 准备 106 张固定 R1 test 输入张量和 ONNX 输出，板端只接收 NPZ 参考包并返回实际输出；标签留在本机供官方脚本计算 mAP50。该工具显式固定模态以隔离转换误差，不是 AUTO 路由或比赛 FPS 测试。所有检查失败项保留，评估结果为 `review_required`，不自动更改正式模型状态。

本轮结果：整体 ONNX/OM mAP50 为 0.780672/0.781542，IR 为 0.838006/0.841591，SAR 为 0.510011/0.494426。SAR 的 soldier AP50 从 0.242904 降为 0.196150，定位到一个预测框跨过 GT IoU=0.5 边界；这是已知转换风险。101/106 图符合当前受限语义规则，另外五图失败项均保留。以上是固定本地划分的部署诊断，不是官方隐藏测试成绩，也不作为增量训练或调参依据。

三组板端演练已完成：前两组各 106 图，完整流程 FPS 为 10.294 和 10.258；第三组使用两张 R2 训练图作流程 smoke，不计算 New-mAP。工程包可恢复运行，完整参赛材料及正式指标仍需按官方交付要求确认。证据摘要见 `docs/metrics/base_batch_closeout_v1.json`。

### 板端候选发布冻结与复核

以下为旧版五模型发布冻结示例，保留用于追溯；当前七模型运行使用上面的工程包入口。在正式测评前，可生成一个不含模型、数据或日志的发布冻结包。它固定指定 OM 的板端路径和 SHA256，并附带独立的只读校验脚本；它不复制 OM，不会改变候选的未晋级状态，也不能替代官方 New-mAP50/KRR。

```powershell
& ".\.venv\Scripts\python.exe" -m tools.package_ascend_release_freeze `
  --runtime-dir /root/xa-202601/app/formal_pipeline_v7/runtime_code `
  --cann-root /usr/local/Ascend/ascend-toolkit/7.0.RC1 `
  --model 'sensor_v1|/root/xa-202601/om/sensor_v1.om|f29e7cdd5d88a6eea83143972c689aef5ae6b44b932a919dd63e87c7f18b31fa|sensor_v1@1.0.0' `
  --model 'scene_v1|/root/xa-202601/om/scene_v1.om|3e9c9f1b8b0e73f4642d7b32ea9afda9c0bec29005f333d3d3aaf354c8430552|scene_v1@1.0.0' `
  --model 'decision_v1|/root/xa-202601/om/decision_v1.om|59e61521bf53d057bd92fbaf0832bbce159ca46906484e10003c882988ad199d|decision_v1@1.0.0' `
  --model 'det_ir_v1_inc_r2_round_1_candidate|/root/xa-202601/om/det_ir_v1_inc_r2_round_1_candidate.om|d2b836c13e8a0d8b3cc4bf7a71a9751a5e2b412433a4c3e2759824eadc76d62d|det_ir_v1_inc_r2_round_1_candidate@1.0.0-candidate' `
  --model 'det_sar_v1_inc_r2_round_1_candidate|/root/xa-202601/om/det_sar_v1_inc_r2_round_1_candidate.om|900feb102854c8293db89061b522de16fa6b763263ea41bbb5153bf625a8774f|det_sar_v1_inc_r2_round_1_candidate@1.0.0-candidate' `
  --output artifacts\deployment\ascend310b4\release_v1 --overwrite
```

将生成的 ZIP 和同名 `.sha256.txt` 传到板端 `/root/xa-202601/incoming/`，执行：

```bash
cd /root/xa-202601/incoming
sed -i 's/\r$//' ascend310b4-release-freeze-v1.zip.sha256.txt
sha256sum -c ascend310b4-release-freeze-v1.zip.sha256.txt
mkdir -p /root/xa-202601/releases/release_v1
python3.10 -m zipfile -e ascend310b4-release-freeze-v1.zip /root/xa-202601/releases/release_v1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /root/xa-202601/venv/bin/activate
cd /root/xa-202601/releases/release_v1
```

然后执行：

```bash
python verify_ascend_release.py --manifest ascend_release_v1.json --output /root/xa-202601/logs/release_v1_check.json
```

结果为 `status=pass` 才说明 CANN/ACL、runtime 路径和五个 OM 都仍与冻结版本一致。`--skip-environment` 仅用于恢复后做文件身份排查，不能替代正常板端环境检查。

`artifacts/models/incremental/round_1/ir/` 与 `sar/` 保存 Round 1 六类别候选的 ONNX、固定参考数组、SHA256 和 `model_spec.yaml`。候选已通过本地 ONNX Runtime、真实 Ascend310B4 ATC/OM、ACL 语义后处理一致性和端侧完整路径 benchmark；它们在模型注册中仍是候选，不能覆盖正式基础版本，直到官方 New-mAP50/KRR 允许 `IncrementalEvaluator` 晋级。

在重新打包或上板前，必须由真实 R2 图像重建固定参考数组。`tools.build_incremental_candidate_reference` 复用正式检测前处理
`letterbox_bgr_to_rgb_chw_float32`，并在成功后记录源图、候选 PT、ONNX 的 SHA256，同时更新相邻 `model_spec.yaml` 的
`reference_source`。随机 tensor 只能用于 toy smoke，不能用于此候选验收。

```powershell
# 用一张真实 R2 IR 图重建 IR 候选的 PT/ONNX 参考数组和来源证据。
& ".\.venv\Scripts\python.exe" -m tools.build_incremental_candidate_reference `
  --sensor IR `
  --image "D:\Documents\LH\PyTorch\datasets_r2_inc_train\datasets_r2_inc_train\ir_r2_inc_forest_000001.png" `
  --checkpoint artifacts\imported_gpu_runs\incremental_round_1\incremental_round_1_7dadc16798f5b3e6\payload\ir\candidate_round_1.pt `
  --onnx artifacts\models\incremental\round_1\ir\model.onnx `
  --model-spec artifacts\models\incremental\round_1\ir\model_spec.yaml `
  --classes "D:\Documents\LH\PyTorch\datasets_r2_inc_train\datasets_r2_inc_train\classes.txt" `
  --output artifacts\models\incremental\round_1\ir `
  --overwrite

# 同样用真实 R2 SAR 图重建 SAR 候选参考数组。
& ".\.venv\Scripts\python.exe" -m tools.build_incremental_candidate_reference `
  --sensor SAR `
  --image "D:\Documents\LH\PyTorch\datasets_r2_inc_train\datasets_r2_inc_train\sar_r2_inc_forest_000001.png" `
  --checkpoint artifacts\imported_gpu_runs\incremental_round_1\incremental_round_1_7dadc16798f5b3e6\payload\sar\candidate_round_1.pt `
  --onnx artifacts\models\incremental\round_1\sar\model.onnx `
  --model-spec artifacts\models\incremental\round_1\sar\model_spec.yaml `
  --classes "D:\Documents\LH\PyTorch\datasets_r2_inc_train\datasets_r2_inc_train\classes.txt" `
  --output artifacts\models\incremental\round_1\sar `
  --overwrite

# 仅在两套真实参考均成功后，生成不含 PT 权重和 R2 原图的确定性候选上板包。
& ".\.venv\Scripts\python.exe" -m tools.package_incremental_candidate_deployment `
  --ir-model-dir artifacts\models\incremental\round_1\ir `
  --sar-model-dir artifacts\models\incremental\round_1\sar `
  --output artifacts\deployment\ascend310b4\incremental_round_1_candidate_v2
```

候选 OM 转换完成后，使用正式 Pipeline 时必须显式传递类别数；基础四类别模型不传该参数，仍默认 `4`：

```bash
python -m tools.run_ascend_pipeline \
  --image /root/xa-202601/incoming/ir_r2_inc_forest_000001.png \
  --sensor IR \
  --scene-model /root/xa-202601/om/scene_v1.om \
  --decision-model /root/xa-202601/om/decision_v1.om \
  --det-ir-model /root/xa-202601/om/det_ir_v1_inc_r2_round_1_candidate.om \
  --det-sar-model /root/xa-202601/om/det_sar_v1_inc_r2_round_1_candidate.om \
  --class-count 6 \
  --output-json /root/xa-202601/logs/incremental_candidate_ir.json
```

该调用只用于候选验证。候选只能在官方增量测试集取得可审核的 New-mAP50/KRR 后，经 `IncrementalEvaluator` 明确晋级，才允许替换正式版本。

## MVP/reference 边界

- 本目录当前包含 ONNX Runtime CPU backend、模型检查工具和 CPU benchmark，可用于模型交付前验收和 CPU 性能参考。
- Contracts 中的计时和 benchmark 结果类型属于正式公共基础，用于统一接口和结果格式，不代表真实设备部署成果。
- CPU/mock 测试只能验证接口、推理流程和统计口径，不能替代昇腾 310B 实测。
- `ascend310b4_acl` 是已验证的基础四模型真实设备 backend；IR/SAR 的 FP16 原始张量会与 FP32 参考值存在数值差异，验收采用已登记的语义后处理与原图坐标结果，不把该差异静默忽略。
- 部署 backend 应封装在对应 `SceneAnalyzer`、`DecisionEngine` 或 `Detector` 适配器内部，不能把设备私有输出泄露给 Pipeline。
- `--artifact-kind toy` 用于开发和 CI 验证，`formal` 用于正式模型验收，toy 结果不得登记为正式模型结果。
- `hybrid_onnx` 明确表示 Scene/Decision 走 CPU ONNX Runtime、Detector 走 PyTorch；`onnx` 表示三类模型都走 CPU ONNX Runtime。二者都不是 OM、ACL 或 310B 成果。

**退役条件：**CPU/mock reference 用于开发验证和 CI，不作为设备结果路径。基础四模型、`sensor_v1` 和 Round 1 候选的真实 Ascend backend 已完成一致性测试、设备实测和 Pipeline 装配；候选只有通过官方 New-mAP50/KRR 晋级后，才能替换正式设备版本。仍用于 CI 的 mock 应保留在测试夹具中。

### 负责人接下来要完成的事项

- 与同学 3/4/5 核对场景、决策、检测和增量候选模型的输入名、shape、dtype、opset 和输出结构，确保正式模型符合交付规范。
- 根据正式模型 spec 完成模型接入验证，确保 ONNX Runtime CPU 验证结果与模型方提供结果一致。
- 保存并复核 `ascend_auto_v7` 的设备证据；未来新一轮候选或正式晋级模型必须按同一 ATC、OM、ACL、语义一致性和端到端 benchmark 流程重新验收。
- 在不改变竞赛指标口径的前提下，补充量化专项、最终模型版本登记和比赛要求的端侧证据；FPS 不替代检测 mAP 或官方 New-mAP50/KRR。

## 模型预处理交接规范

统一示例见 [正式模型接入指南](../docs/model_integration_guide.md#模型预处理交接规范)，唯一字段模板以本目录的 [ONNX 模型交付规范](export_onnx_spec.md) 为准。同学 6 必须从模型 `config_path` 读取或等价实现已经登记的 `input / preprocess / postprocess`，不得在 ONNX/ACL 代码中另写一套字段名或未登记默认值。

部署验收必须使用同一组固定图片比较 PyTorch、ONNX Runtime 和 Ascend 输出。只有模型配置写 `postprocess.nms=host` 时才在模型外执行 NMS；图内或设备端已经执行 NMS 时不得重复执行。检测框始终按约定恢复到原图坐标，OM 原始输出不能被误认为最终 `DetectionResult`。

- 最终交付独立可运行工程、模型转换脚本、环境说明、硬件演示素材和端侧性能报告。

## 输入类型（v1）

在线计时关联 `frame_id`、`trace_id`、backend、model versions 与各阶段耗时；离线 benchmark 接收模型版本、warmup、测量次数和环境信息。

## 输出类型（v1）

`DeploymentTimingResult`（单帧）与 `DeploymentBenchmarkResult`（多轮）。

## 必须实现的 Protocol

当前 Contracts v1 未冻结 deployment 的 backend Protocol。模块实现应返回上述结果，任何新增 Protocol 必须先经同学 1 的契约评审。

## 最小实现模板

```python
from common.contracts import DeploymentTimingResult

def empty_timing(frame_id, trace_id):
    return DeploymentTimingResult(frame_id, trace_id, "cpu_mock", (), {}, 0.0)
```

```json
{"contract_version":"1.0","frame_id":"ir_air_000001","trace_id":"trace_001","backend":"cpu_mock","model_versions":[],"stage_times_ms":{},"total_time_ms":0.0,"warnings":[]}
```

## 如何单独运行

当前已提供 ONNX 检查 CLI 和 ATC 转换前预检 CLI，可在普通 CPU 环境下独立验证模型交付并生成命令。

### 检查 ONNX 模型

```bash
python -m deployment.check_onnx \
    --model path/to/model.onnx \
    --spec path/to/model_spec.yaml \
    --artifact-kind toy \
    --report artifacts/models/deployment/model_id/onnx_check_report.json
```
参数说明

|参数	|说明|
| --- | --- |
|--model	| ONNX 模型文件路径|
|--spec | model_spec.yaml 文件路径|
|--artifact-kind	| toy（开发/CI）或 formal（正式模型验收）|
|--report | JSON 报告输出路径，同时生成 Markdown 报告|

退出码
0：所有必检项通过
1：存在必检项失败

当前 CLI 支持 ONNX 文件检查、Graph 验证、输入输出规格检查、SHA256 校验、Opset 检查、动态轴检查等功能。

### 生成 ATC 命令与预检报告

下面的命令会核对 registry、模型文件、SHA256、静态输入和 SoC 参数，只生成报告，不调用 ATC。`Ascend310B1` 只是命令示例，必须替换为目标设备和 CANN 实际支持的 `soc_version`。

```bash
python -m deployment.ascend.convert_atc \
    --spec deployment/specs/det_ir_v1.yaml \
    --soc-version Ascend310B1 \
    --repository-root . \
    --report artifacts/deployment/det_ir_v1/atc_preflight.json
```

拿到真实环境并确认 CANN/ATC 版本后才可以添加 `--cann-version <version> --execute`。执行成功后还必须验证生成的 OM、ACL 输出和板端指标；dry-run 报告不能登记为硬件成果。

ATC 参数格式参考华为官方 [CANN 8.5 ATC 命令行参数](https://www.hiascend.com/document/detail/en/canncommercial/850/devaids/atctool/atlasatc_16_0039.html) 与 [`--input_format` 说明](https://www.hiascend.com/document/detail/en/canncommercial/850/devaids/atctool/atlasatcparam_16_0015.html)。ONNX 图像输入使用 `NCHW`；二维决策特征使用官方支持的 `ND`。

真实 Ascend 310B 的 ATC 转换、OM 推理和 ACL 后端运行需在设备环境到位后接入。

## 测试

正式实现必须新增 ONNX schema、CPU 结果一致性、耗时单位/有限值和 benchmark 统计测试；没有设备时只测试 CPU/mock，不宣称 Ascend 通过。

当前已实现部署专项测试：

- ONNX backend 加载与推理验证
- CPU 结果一致性检查
- benchmark 统计结果检查
- 耗时单位和有限值检查

运行：

```bash
pytest -q tests/test_deployment_backend.py tests/test_deployment_benchmark.py tests/test_deployment_formal_models.py tests/test_ascend_command_builder.py
```

## 禁止事项

- 不训练模型、不修改数据/标签/split，也不改变业务决策。
- 不把真实权重、ONNX、OM、设备日志、缓存或私有路径提交 Git。
- 不将多轮 benchmark 字段混入单帧 TimingResult。
- 不在没有实机、CANN 与环境记录时发布板端 FPS。

## PR 验收标准

- 输出遵从 v1 类型，阶段耗时单位为 ms 且总耗时口径明确；
- ONNX 输入输出名称、shape、dtype、opset 与模型方共同记录；
- benchmark 记录设备/软件环境、warmup、次数、平均/P95/FPS 或说明缺失；
- 测试与 README 明确区分 CPU/mock 和真实设备结果。
