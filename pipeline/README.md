# 系统集成 Pipeline

负责人：同学 1。该模块负责把独立能力串成端到端流程，不代替其他岗位实现算法。

## 模块职责

- 加载输入并生成公共输入对象；
- 调用 Scene、Decision、Detector 和 Incremental Buffer；
- 后续通过统一接口调用 CPU/Ascend backend；
- 管理 fallback、warning、trace_id 和模型版本；
- 输出结构化 PipelineResult；
- 统计端到端耗时和 FPS。

## 非职责

- 不训练场景、检测或增量模型；
- 不修改数据 split；
- 不把 baseline 结果当成比赛模型精度；
- 不伪造未实测的设备指标。

## 当前实现

`pipeline/controller.py` 已串联：

```text
Image Loader
  -> BaselineSceneAnalyzer
  -> RuleBasedPlanner
  -> BaselineDetector 或 YoloDetector
  -> confidence filter
  -> IncrementalBuffer
  -> PipelineResult
```

当前限制：场景模块仍是元数据辅助 baseline；策略给出的预处理尚未作为独立步骤执行；增量模块只缓存元数据；部署 backend 尚未接入。

## 运行命令

使用 baseline：

```powershell
python -m tools.run_demo `
  --image "<IR或SAR图像路径>" `
  --classes "<classes.txt路径>" `
  --output artifacts\demo_result.png
```

使用 YOLO 权重：

```powershell
python -m tools.run_demo `
  --image "<IR或SAR图像路径>" `
  --classes "<classes.txt路径>" `
  --weights runs\detect\baseline_raw_10epoch\weights\best.pt `
  --device cpu `
  --output artifacts\demo_yolo_result.png
```

## 当前输出示例

```json
{
  "ok": true,
  "backend": "cpu_baseline",
  "image_id": "ir_r1_base_air_000001",
  "total_time": 0.021,
  "end_to_end_fps": 47.62,
  "trace_id": "4d2f9e61-b690-4d30-a357-19ae8b7cb38c"
}
```

完整目标 JSON 见 [模块契约](../docs/module_contracts.md#38-pipelineresult)。

## 测试

```powershell
python -m pytest -q tests/test_contracts.py tests/test_demo_pipeline.py tests/test_demo_cli.py tests/test_yolo_backend.py
```

## 验收

- 单命令输入一张图并生成结构化 JSON 和可视化；
- 所有阶段遵守公共契约；
- fallback 有 warning，错误不被静默吞掉；
- trace_id 贯穿全链路；
- FPS 从图像读取前开始计时，到结构化结果形成后结束；
- 正式版本可切换 CPU/Ascend backend 而不改变业务 Pipeline。

## 规划中的目标文件

```text
pipeline/preprocessor.py
pipeline/fallbacks.py
pipeline/telemetry.py
pipeline/backend_router.py
configs/dev.yaml
configs/deploy.yaml
```
