# 场景认知与质量评估模块

负责人：同学 3。该岗位同时负责 `decision/`，但 Scene、Quality 和 Decision 必须保持三个清晰接口。

## 模块职责

- 训练四类场景模型：`air/sea/urban/forest`；
- 读取或识别传感器类型：`IR/SAR`；
- 评估 blur、contrast、noise、brightness；
- 输出 `SceneResult` 和 `QualityResult`；
- 为决策模块提供场景、传感器和质量信息。

## 非职责

- 不训练目标检测器；
- 不修改数据划分；
- 不把晴天、雾天、雨天、遮挡或干扰当作已确认监督类别；
- 不实现增量学习和部署 backend。

## 上下游关系

- 调用同学 2 的 `docs/scene_manifest.csv` 和 classification Dataset；
- 被同学 1 Pipeline 调用；
- 输出交给 `decision/`；
- 模型导出规范交给同学 6。

## 当前实现

`baseline.py` 是元数据辅助的 MVP baseline，会从文件名解析 scene/sensor，并计算简单图像统计。它只用于链路联调，不是正式场景模型精度结果。

## 当前调用

```python
from pathlib import Path
import numpy as np
from PIL import Image

from common.contracts import ImageInput
from scene_understanding.baseline import BaselineSceneAnalyzer

path = Path("samples/ir_r1_base_air_000001.png")
image = np.asarray(Image.open(path).convert("L"))
result = BaselineSceneAnalyzer().analyze(ImageInput(path.stem, image, path))
print(result)
```

## 目标接口 Mock

```json
{
  "frame_id": "ir_r1_base_air_000001",
  "scene_label": "air",
  "sensor_type": "IR",
  "scene_confidence": 0.93,
  "model_version": "scene-mobilenet-v1",
  "warnings": []
}
```

```json
{
  "frame_id": "ir_r1_base_air_000001",
  "blur_score": 0.12,
  "contrast_score": 0.74,
  "noise_score": 0.21,
  "brightness_score": 0.61,
  "quality_level": "high",
  "warnings": []
}
```

## 测试

```powershell
python -m pytest -q tests/test_demo_pipeline.py tests/test_contracts.py
```

## 验收

- 输入单张 IR/SAR 图像，输出契约一致的 SceneResult 和 QualityResult；
- 正式模型提供分类准确率、Macro-F1 和混淆矩阵；
- IR/SAR 与四类场景覆盖分别报告；
- baseline 警告不得从正式报告中删除。

## 规划中的目标文件

```text
scene_understanding/train_scene.py
scene_understanding/infer_scene.py
scene_understanding/quality_estimator.py
artifacts/models/scene_model.pt
docs/scene_confusion_matrix.png
```
