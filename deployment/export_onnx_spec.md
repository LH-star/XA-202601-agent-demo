# ONNX 模型交付规范（export_onnx_spec.md）

## 1. 目的

本文档规定项目中所有模型导出为 ONNX 时的统一交付要求，确保模型负责人（同学3、同学4）交付的 ONNX 模型能够被部署模块统一验证、转换和集成。

本文档仅规定模型交付规范，不包含 OM 转换、ACL 推理或 Ascend 310B 实机测试。

---

## 3. 模型交付信息

每个 ONNX 模型必须提供以下信息。

| 字段 | 是否必填 | 示例 |
|------|---------|------|
| 模型编号（model_id） | √ | detector_ir |
| 模型版本 | √ | v1.0.0 |
| ONNX Opset 版本 | √ | 13 |
| 训练框架 | √ | PyTorch 2.6 |
| 输入名称 | √ | input |
| 输出名称 | √ | output |
| 输入尺寸 | √ | [1,3,640,640] |
| 输出尺寸 | √ | [1,N,6] |
| 输入数据类型 | √ | float32 |
| 输出数据类型 | √ | float32 |
| 动态轴设置 | √ | Batch 或无 |

---

# 4. 输入输出规范

## 输入

统一说明：

名称：input

数据布局：NCHW

数据类型：float32

输入尺寸：[1,3,H,W]

默认批大小（Batch）为 1。

若支持动态批大小（Batch），应说明：

```
dynamic_axes:
    input:
        0: batch_size
```

---

## 输出

统一说明：

```
名称: output
```

README 中需说明：

- 输出尺寸
- 输出字段含义
- 是否包含后处理结果

---

# 5. 预处理规范

README 文档中应说明模型预处理流程，包括：

- 图像尺寸调整（Resize）
- 颜色空间（RGB/BGR）
- 归一化
- 均值（Mean）
- 标准差（Std）

---

# 6. 类别顺序

若模型涉及分类或目标检测，必须提供：

```
labels.txt
```

类别顺序必须与模型训练保持一致。

禁止部署阶段修改类别索引。

---

# 7. 后处理责任

模型负责人需说明：

是否包含：

- NMS
- Softmax
- Sigmoid
- Decode

若未包含，应明确由部署端完成。

---

# 8. PT / ONNX 一致性要求

模型负责人应保证在相同输入数据、相同预处理流程下，PyTorch 模型输出与 ONNX Runtime 推理输出保持一致。

建议判定标准：

| 指标 | 建议值 |
|------|---------|
|平均绝对误差（MAE） | ≤1e-5 |
| 相对误差  | ≤1e-4 |

若模型存在数值误差，应在 README 中说明原因。

---

# 9. 部署阶段命名边界

不同阶段产生的结果应明确区分。

| 阶段 | 输出 |
|------|------|
| PyTorch | *.pt |
| ONNX Runtime（CPU） | ONNX 推理结果 |
| ATC | *.om |
| ACL | ACL 推理结果 |
| Ascend 310B | Benchmark 结果 |

本阶段（W1）仅规定命名及交付要求，不要求完成 OM 转换或硬件测试。

---

# 10. ONNX 导出命令模板

模型负责人应至少提供一个可复现的导出命令，并保证导出的 ONNX 模型能够按照该命令重新生成。

示例：

```python
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=13,
    dynamic_axes={
        "input": {0: "batch"},
        "output": {0: "batch"}
    }
)
```

如模型不支持动态 Batch，可省略 `dynamic_axes`。

---

# 11. README 当前状态

当前阶段（W1）README 应包含：

- 模型名称
- 模型版本
- 输入输出说明
- ONNX 导出信息
- 导出命令
- 预处理方式
- 后处理责任
- 类别说明（如适用）

README 应与实际交付模型保持一致，当模型版本更新时同步更新。

---

# 12. 下一阶段依赖

W2：

- 实现 `deployment/check_onnx.py`
- 完成 ONNX Runtime CPU 推理验证

W3：

- 完成 ONNX → OM 转换
- 完成 ACL 推理接口

W4：

- 完成 Ascend 310B 部署
- 完成 Benchmark 与性能测试

---

# 13. 当前范围说明

本规范仅定义 ONNX 模型交付格式与文档要求。

以下内容不属于 W1 范围：

- ONNX Runtime 推理验证
- ATC 转换
- ACL 推理
- Ascend 310B 实机部署
- 性能基准测试

上述内容将在后续任务中完成。
