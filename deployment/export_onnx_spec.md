# ONNX 模型交付规范（export_onnx_spec.md）

## 1. 目的

本文档规定项目中所有模型导出为 ONNX 时的统一交付要求，确保模型负责人（同学3、同学4）交付的 ONNX 模型能够被部署模块统一验证、转换和集成。

本文档仅规定模型交付规范，不包含 OM 转换、ACL 推理或 Ascend 310B 实机测试。

---

## 2. 模型交付信息

每个 ONNX 模型必须提供以下信息。

| 字段 | 是否必填 | 示例 |
|------|---------|------|
| 模型编号（model_id） | √ | det_ir_v1|
| detector_id | √ | det_ir|
|owner | √ | 同学三 |
|backend | √ | onnxruntime |
|dataset_version | √ | dataset_v2|
|artifact_path  | √ |models/det_ir_v1.onnx|
|SHA256	| √ |	xxxxxxxxx|
|配置文件路径	| √ |	configs/det_ir.yaml|
|固定参考输入	| √ |	samples/input.npy|
|固定参考输出	| √ |	samples/output.npy|
| 模型版本 | √ | v1.0.0 |
| ONNX Opset 版本 | √ | 13 |
| 训练框架 | √ | PyTorch 2.6 |
| 输入名称 | √ | 实际导出的输入名称（如 images） |
| 输出名称 | √ | 实际导出的输出名称（如 output0） |
| 输入尺寸 | √ | [1,3,640,640] |
| 输出尺寸 | √ | 模型实际输出 Shape（如 [1,84,8400]） |
| 输入数据类型 | √ | float32 |
| 输出数据类型 | √ | float32 |
| 动态轴设置 | √ | Batch 或无 |

输入名称、输出名称及输出 Shape 应与实际导出的 ONNX 模型保持一致，不统一强制命名为 input / output。

---

# 3. 输入输出规范

## 输入

README 中必须记录模型实际输入规格，包括：

- 输入名称
- 数据布局（如 NCHW、NHWC）
- 输入数据类型（如 float32、float16、int8）
- 输入尺寸（实际 Shape）
- 通道数（1、3 或其他）
- 是否支持动态 Batch

例如：

输入名称：images

布局：NCHW

数据类型：float32

输入尺寸：[1,3,640,640]

以上仅为示例，应以模型实际导出信息为准。

---

## 输出

README 中需说明：

-输出名称（实际导出名称）
- 输出Shape（实际导出Shape）
- 输出字段含义
- 是否包含后处理结果

---

# 4. 预处理规范

README 中必须说明：

-Resize、Letterbox 或裁剪策略

-插值方法（Nearest、Bilinear 等）

-Padding 值

-输入颜色空间（RGB/BGR/Gray）

-输入通道数

-是否执行 /255

-Mean

-Std

-数据布局转换（HWC→CHW 或保持不变）

---

# 5. 类别顺序

若模型涉及分类或目标检测，应提供统一类别来源。

类别信息可采用以下任一方式：

-classes.txt
-dataset.yaml

类别顺序必须与模型训练保持一致。

禁止部署阶段修改类别索引。

---

# 6. 后处理责任

模型负责人必须说明模型是否包含：

- Decode
- NMS
- Sigmoid
- Softmax
- 坐标恢复

若模型未包含上述步骤，应提供：

- 后处理算法
- 参数配置
- 或参考实现

部署模块负责调用、执行和验证，不负责自行推断检测逻辑。

---

# 7. PT / ONNX 一致性要求

模型负责人应保证：

-输出名称一致
-输出 Shape 一致
-不存在 NaN 或 Infinity

比较时应说明：

-atol
-rtol

若：

误差 > 阈值

判定失败

若无法比较，应记录：

status: not_compared

reason: xxxx

---

# 8. 部署阶段命名边界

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

# 9. ONNX 导出命令模板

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

# 10. README 当前状态

当前阶段（W1）README 应包含：

- 模型名称
- 模型版本
- 输入输出说明
- ONNX 导出信息
- 导出命令
- 预处理方式
- 后处理责任
- 类别说明（classes.txt 或 dataset.yaml）

README 应与实际交付模型保持一致，当模型版本更新时同步更新。

---

# 11. 下一阶段依赖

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

# 12. 当前范围说明

本规范仅定义 ONNX 模型交付格式与文档要求。

以下内容不属于 W1 范围：

- ONNX Runtime 推理验证
- ATC 转换
- ACL 推理
- Ascend 310B 实机部署
- 性能基准测试

上述内容将在后续任务中完成。

---

#13.pytest结果

项目全量回归测试

执行命令：
python -m pytest -q

执行结果：
.............................................................................................ss..s.ss.......ssss [ 21%]
................................................................................................................ [ 43%]
.....................................ss....s.................................................................... [ 65%]
................................................................................................................ [ 87%]
.............................................................. [100%]

498 passed, 12 skipped in 209.81s (0:03:29)

上述测试仅证明文档规范及仓库回归测试通过，不代表 ONNX Runtime 推理、ATC 转换、ACL 推理或 Ascend 310B 实机部署已经完成，相关内容属于后续阶段工作。

---

# 14. ONNX 模型交付模板

模型负责人提交 ONNX 模型时，可直接复制以下模板填写。

```yaml
# =========================
# 基本信息
# =========================

model_id:                
detector_id:             
version:                 
owner:                   
backend:                 
training_framework:       
opset_version:           
dataset_version:       

# =========================
# 模型文件
# =========================

artifact_path:          
config_path:             
sha256:                  

# =========================
# 输入信息
# =========================

input:
  name:                 
  shape:              
  dtype:              
  layout:               
  dynamic_batch:      

# =========================
# 输出信息
# =========================

output:
  name:             
  shape:               
  dtype:               

# =========================
# 预处理
# =========================

preprocess:
  resize:                
  interpolation:         
  padding:               
  color_space:           
  channels:             
  normalize:             
  mean:                  
  std:                   
  layout_transform:      

# =========================
# 后处理
# =========================

postprocess:
  decode:                
  nms:                   
  sigmoid:              
  softmax:               
  coordinate_restore:    
  reference:             

# =========================
# 一致性验证
# =========================

consistency_check:
  output_name_match:     
  output_shape_match:    
  has_nan:               
  has_infinity:          
  atol:                  
  rtol:                  
  comparison_status:     
  reason:                

# =========================
# 固定参考数据
# =========================

runtime_check:
  # formal artifact: enabled must be true and both files are required.
  # The output must be generated from this exact input, not a random input.
  enabled: true
  input: path/to/reference_input.npy
  output: path/to/reference_output.npy
  atol: 1e-5
  rtol: 1e-3

# =========================
# 导出命令
# =========================

export_command: |
  # 在此填写可复现的 ONNX 导出命令

```

