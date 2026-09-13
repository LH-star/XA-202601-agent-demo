"""
check_onnx.py

ONNX模型检查与ONNX Runtime CPU验证工具

功能：
1. ONNX文件检查
2. model_spec.yaml读取
3. 输入输出规格检查
4. SHA256检查
5. ONNX Runtime CPU推理验证
6. Benchmark统计
7. 生成JSON报告

运行：

python -m deployment.check_onnx \
    --model toy.onnx \
    --spec model_spec.yaml \
    --report artifacts/models/deployment/toy/onnx_check.json
"""

import platform
import sys
import onnxruntime as ort

import os
import json
import argparse
import hashlib
from pathlib import Path

import onnx
import yaml

from deployment.onnx_runtime_backend import ONNXRuntimeBackend
from deployment.reporting import generate_markdown_report


def resolve_runtime_reference_paths(spec, spec_path):
    """Keep legacy repository-relative specs while supporting portable handoffs."""
    runtime_check = spec.get("runtime_check")
    if not isinstance(runtime_check, dict):
        return spec

    resolved = dict(runtime_check)
    for field in ("input", "output"):
        value = resolved.get(field)
        if not isinstance(value, str) or not value:
            continue
        path = Path(value)
        if not path.is_absolute() and not path.is_file():
            resolved[field] = str(Path(spec_path).parent / path)
    spec = dict(spec)
    spec["runtime_check"] = resolved
    return spec


# =========================
# SHA256
# =========================

def calculate_sha256(path):
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


# =========================
# 文件检查
# =========================

def check_file(model_path):
    if os.path.isfile(model_path):
        return {
            "status": "PASS",
            "reason": "model file exists"
        }
    return {
        "status": "FAIL",
        "reason": "model file not found"
    }


def normalize_dtype(dtype):
    """
    ONNX Runtime dtype统一映射

    用于比较model_spec.yaml
    """
    mapping = {
        "tensor(float)": "float32",
        "tensor(float16)": "float16",
        "tensor(double)": "float64",
        "tensor(int64)": "int64",
        "tensor(int32)": "int32",
        "tensor(uint8)": "uint8",
        "float32": "float32",
        "float16": "float16",
        "float64": "float64",
        "int64": "int64",
        "int32": "int32",
        "uint8": "uint8"
    }
    return mapping.get(dtype, dtype)


# =========================
# ONNX Graph检查
# =========================

def get_dynamic_axes(value_info):
    """
    获取ONNX tensor动态维度

    动态维度:
    - dim_param存在
    - dim_value不存在

    返回:
    [0, 2]
    """
    dynamic_axes = []
    for index, dim in enumerate(value_info.type.tensor_type.shape.dim):
        if dim.dim_param:
            dynamic_axes.append(index)
    return dynamic_axes


def collect_dynamic_axes(model_path):
    """
    收集模型动态维度信息
    """
    model = onnx.load(model_path)
    result = {}

    for tensor in list(model.graph.input) + list(model.graph.output):
        axes = get_dynamic_axes(tensor)
        if axes:
            result[tensor.name] = axes

    return result


def check_onnx_graph(model_path):
    """
    Read the protobuf model before the stricter ONNX Runtime session validation.

    ONNX Runtime loads the same graph immediately afterwards.  Keeping this
    check to protobuf deserialization avoids an uncatchable native crash in
    certain Windows ONNX wheel combinations while preserving a blocking
    structural read check.
    """
    try:
        onnx.load(model_path)
        return {
            "status": "PASS",
            "reason": "onnx protobuf readable"
        }
    except Exception as exc:
        return {
            "status": "FAIL",
            "reason": str(exc)
        }


def get_actual_opset(model_path):
    """获取模型实际 opset"""
    try:
        model = onnx.load(model_path)
        if model.opset_import:
            return model.opset_import[0].version
        return None
    except Exception:
        return None


# =========================
# 输入检查 (v1 规范)
# =========================

def check_tensor_list_v1(model_tensors, spec_tensors, kind="input"):
    """
    检查模型输入输出规格 (v1 规范)

    v1规则:
    1. 必须存在spec
    2. v1只支持单输入单输出
    3. name必须一致
    4. shape必须一致 (-1表示动态维度)
    5. dtype必须一致

    多输入输出: 返回 unsupported_schema
    """
    # spec存在检查
    if not spec_tensors:
        return {
            "status": "FAIL",
            "reason": "unsupported_schema",
            "detail": f"spec has no {kind} definition"
        }

    # v1限制: 只支持单tensor
    if len(model_tensors) != 1:
        return {
            "status": "FAIL",
            "reason": "unsupported_schema",
            "detail": f"v1 only supports single {kind} tensor, got {len(model_tensors)}"
        }

    if len(spec_tensors) != 1:
        return {
            "status": "FAIL",
            "reason": "unsupported_schema",
            "detail": f"v1 only supports single {kind} tensor in spec, got {len(spec_tensors)}"
        }

    model_tensor = model_tensors[0]
    spec_tensor = spec_tensors[0]

    # name检查
    if model_tensor["name"] != spec_tensor["name"]:
        return {
            "status": "FAIL",
            "reason": f"{kind} name mismatch",
            "model": model_tensor["name"],
            "spec": spec_tensor["name"]
        }

    # shape检查
    model_shape = model_tensor["shape"]
    spec_shape = spec_tensor["shape"]

    if len(model_shape) != len(spec_shape):
        return {
            "status": "FAIL",
            "reason": f"{kind} rank mismatch",
            "name": model_tensor["name"],
            "model_shape": model_shape,
            "spec_shape": spec_shape
        }

    for idx, (model_dim, spec_dim) in enumerate(zip(model_shape, spec_shape)):
        # 动态维度跳过
        if spec_dim == -1:
            continue

        # 检查是否为 int (ONNX Runtime 可能返回字符串)
        if not isinstance(model_dim, int):
            # 动态维度，但 spec 要求固定
            return {
                "status": "FAIL",
                "reason": f"{kind} shape mismatch: dynamic vs fixed",
                "name": model_tensor["name"],
                "dimension_index": idx,
                "model_shape": model_shape,
                "spec_shape": spec_shape
            }

        if model_dim != spec_dim:
            return {
                "status": "FAIL",
                "reason": f"{kind} shape mismatch",
                "name": model_tensor["name"],
                "model_shape": model_shape,
                "spec_shape": spec_shape
            }

    # dtype检查
    if normalize_dtype(model_tensor["dtype"]) != normalize_dtype(spec_tensor["dtype"]):
        return {
            "status": "FAIL",
            "reason": f"{kind} dtype mismatch",
            "name": model_tensor["name"],
            "model_dtype": model_tensor["dtype"],
            "spec_dtype": spec_tensor["dtype"]
        }

    return {
        "status": "PASS",
        "reason": f"all {kind} tensors matched"
    }


# =========================
# SHA检查
# =========================

def check_sha256(model_path, expected_sha, artifact_kind):
    """
    检查文件 SHA256

    Args:
        model_path: 模型文件路径
        expected_sha: 期望的 SHA256 值
        artifact_kind: 'toy' 或 'formal'

    Returns:
        dict: 检查结果
    """
    actual = calculate_sha256(model_path)

    # 没有提供预期 SHA
    if not expected_sha:
        if artifact_kind == "toy":
            return {
                "status": "PASS",
                "warning": "sha256_not_provided",
                "actual_sha256": actual,
                "reason": "toy artifact allows missing sha256"
            }
        else:
            return {
                "status": "FAIL",
                "reason": "formal artifact requires sha256",
                "actual_sha256": actual,
                "expected_sha256": None
            }

    # 比较 SHA
    if actual == expected_sha:
        return {
            "status": "PASS",
            "actual_sha256": actual,
            "expected_sha256": expected_sha,
            "reason": "sha256 matched"
        }

    return {
        "status": "FAIL",
        "reason": "sha256 mismatch",
        "actual_sha256": actual,
        "expected_sha256": expected_sha
    }


# =========================
# Opset检查
# =========================

def check_opset(model_path, expected_opset):
    """
    检查ONNX opset版本
    """
    if expected_opset is None:
        return {
            "status": "SKIP",
            "reason": "opset not provided in spec"
        }

    actual_opset = get_actual_opset(model_path)
    if actual_opset is None:
        return {
            "status": "FAIL",
            "reason": "no opset found in model"
        }

    if actual_opset == expected_opset:
        return {
            "status": "PASS",
            "actual": actual_opset,
            "expected": expected_opset,
            "reason": "opset matched"
        }

    return {
        "status": "FAIL",
        "actual": actual_opset,
        "expected": expected_opset,
        "reason": "opset mismatch"
    }


# =========================
# 主流程
# =========================

def main():
    parser = argparse.ArgumentParser(description="ONNX check tool")
    parser.add_argument("--model", required=True, help="ONNX model file path")
    parser.add_argument("--spec", required=True, help="model_spec.yaml file path")
    parser.add_argument("--report", required=True, help="JSON report output path")
    parser.add_argument(
        "--artifact-kind",
        choices=["toy", "formal"],
        default="formal",
        help="artifact type: toy (dev) or formal (production)"
    )
    args = parser.parse_args()

    # =====================
    # 初始化报告
    # =====================
    report = {
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "onnxruntime": ort.__version__
        },
        "backend": "onnxruntime_cpu",
        "model": os.path.basename(args.model),
        "artifact_kind": args.artifact_kind,
        "status": "PASS",
        "checks": []
    }

    # 创建报告目录
    report_dir = os.path.dirname(args.report)
    if report_dir:
        os.makedirs(report_dir, exist_ok=True)

    try:
        # =====================
        # 1. 文件检查
        # =====================
        file_check = check_file(args.model)
        report["checks"].append({
            "name": "file_check",
            **file_check,
            "required": True
        })

        # 如果文件不存在，无法继续
        if file_check["status"] == "FAIL":
            raise RuntimeError("Model file not found, cannot proceed")

        # =====================
        # 2. 读取 spec
        # =====================
        with open(args.spec, "r", encoding="utf-8") as f:
            spec = yaml.safe_load(f)
        spec = resolve_runtime_reference_paths(spec, args.spec)

        # =====================
        # 3. ONNX graph 检查
        # =====================
        onnx_check = check_onnx_graph(args.model)
        report["checks"].append({
            "name": "onnx_check",
            **onnx_check,
            "required": True
        })

        # =====================
        # 4. Opset 检查
        # =====================
        opset_check = check_opset(args.model, spec.get("opset_version"))
        report["checks"].append({
            "name": "opset_check",
            **opset_check,
            "required": True  # opset 必须匹配
        })

        # =====================
        # 5. 创建 backend 并获取输入输出
        # =====================
        backend = ONNXRuntimeBackend(args.model)
        inputs = backend.get_inputs()
        outputs = backend.get_outputs()

        report["model_info"] = {
            "inputs": inputs,
            "outputs": outputs,
            "dynamic_axes": collect_dynamic_axes(args.model)
        }

        # =====================
        # 6. 输入输出规格检查 (v1)
        # =====================
        input_spec = spec.get("inputs", [])
        if not input_spec:
            # 兼容旧格式 single input
            input_spec = [spec.get("input")] if spec.get("input") else []

        output_spec = spec.get("outputs", [])
        if not output_spec:
            output_spec = [spec.get("output")] if spec.get("output") else []

        input_check = check_tensor_list_v1(inputs, input_spec, kind="input")
        report["checks"].append({
            "name": "input_check",
            **input_check,
            "required": True
        })

        output_check = check_tensor_list_v1(outputs, output_spec, kind="output")
        report["checks"].append({
            "name": "output_check",
            **output_check,
            "required": True
        })

        # =====================
        # 7. SHA256 检查
        # =====================
        sha256_check = check_sha256(
            args.model,
            spec.get("sha256"),
            args.artifact_kind
        )
        report["checks"].append({
            "name": "sha256_check",
            **sha256_check,
            "required": True
        })

        # =====================
        # 8. Runtime 推理测试
        # =====================
        runtime_cfg = spec.get("runtime_check", {})
        runtime_result = backend.inference(
            reference=runtime_cfg,
            require_reference=args.artifact_kind == "formal",
        )
        report["checks"].append({
            "name": "runtime_test",
            **runtime_result,
            "required": True
        })

        # =====================
        # 9. Benchmark (只做 CPU session.run)
        # =====================
        print("Starting benchmark...")
        report["benchmark"] = backend.benchmark(warmup=10, repeat=100)
        print("Benchmark finished")

        # =====================
        # 10. 部署信息
        # =====================
        deployment = spec.get("deployment", {})
        report["deployment"] = {
            "target_soc": deployment.get("target_soc", {}).get("value"),
            "cann_version": deployment.get("cann_version", {}).get("value"),
            "atc_verified": deployment.get("atc", {}).get("verified", False),
            "atc_command": deployment.get("atc", {}).get("command"),
            "verification_status": "not_run_no_device"  # 明确标记未在真实设备验证
        }

    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = str(exc)
        report["checks"].append({
            "name": "execution_error",
            "status": "FAIL",
            "reason": str(exc),
            "required": True
        })

    # =====================
    # 汇总检查结果
    # =====================
    # 收集所有必检失败项
    blocking_failures = [
        item for item in report["checks"]
        if item.get("required", True) and item["status"] not in ["PASS", "SKIP"]
    ]

    if blocking_failures:
        report["status"] = "FAIL"
    else:
        report["status"] = "PASS"

    # =====================
    # 保存 JSON 报告 (allow_nan=False 防止 NaN 破坏 JSON)
    # =====================
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False, allow_nan=False)

    # =====================
    # 生成 Markdown 报告
    # =====================
    md_path = args.report.replace(".json", ".md")
    generate_markdown_report(report, md_path)

    # =====================
    # 打印报告到控制台
    # =====================
    print(json.dumps(report, indent=4, ensure_ascii=False, allow_nan=False))

    # =====================
    # 退出码
    # =====================
    if report["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
