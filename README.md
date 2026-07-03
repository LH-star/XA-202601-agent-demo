# 时变场景快速学习智能体 Demo

这是一个可运行的系统闭环 Demo，包含三个不同功能模块：

1. 场景与传感器认知：识别 `air/sea/urban/forest` 与 `IR/SAR`，同时估计图像质量。
2. 任务决策：根据场景、传感器和置信度生成检测策略。
3. 目标检测：使用轻量图像内容基线生成目标框，并预留训练模型后端替换点。

流水线还会对不确定样本执行增量候选注入，只记录本地路径元数据，不复制受限图像。

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 运行

在项目根目录执行：

```powershell
python -m tools.run_demo `
  --image datasets_r1_base_train/datasets_r1_base_train/ir_r1_base_air_000001.png `
  --classes datasets_r1_base_train/datasets_r1_base_train/classes.txt `
  --output artifacts/demo_result.png
```

标准输出是 `PipelineResult` JSON，包含 `scene`、`strategy`、`detections`、各阶段总耗时、端到端 FPS、追踪 ID 和增量缓冲状态。可视化结果写入 `artifacts/demo_result.png`。

## 测试

```powershell
python -m pytest -v
```

## 验收标准

- 合法图像运行返回退出码 0 和完整 JSON。
- 场景认知、任务决策和检测模块均真实执行。
- 类别名称严格从指定 `classes.txt` 读取。
- 输出检测框可视化、端到端耗时和 FPS。
- 未确认 IR/SAR 配准，不执行双流像素级融合。

## 限制

检测器是为验证接口和闭环而设计的 CPU 基线，不代表比赛 mAP。当前没有昇腾 310B/CANN 环境，因此输出 FPS 不是设备端 FPS，也没有生成或验证 OM 模型。

