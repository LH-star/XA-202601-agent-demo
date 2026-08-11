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


import os
import json
import argparse
import hashlib

import onnx
import yaml


from deployment.onnx_runtime_backend import (
    ONNXRuntimeBackend
)

# =========================
# SHA256
# =========================

def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(
        path,
        "rb"
    ) as f:

        for chunk in iter(
            lambda: f.read(4096),
            b""
        ):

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

    if dtype in [
        "tensor(float)",
        "float32"
    ]:
        return "float32"


    return dtype

# =========================
# ONNX Graph检查
# =========================

def check_onnx_graph(model_path):

    """
    使用 onnx checker
    检查模型结构是否合法
    """

    try:

        model = onnx.load(
            model_path
        )


        onnx.checker.check_model(
            model
        )


        return {
            "status": "PASS",
            "reason":
                "onnx graph valid"
        }


    except Exception as exc:

        return {
            "status": "FAIL",
            "reason": str(exc)
        }

# =========================
# 输入检查
# =========================

def check_tensor_list(
    model_tensors,
    spec_tensors
):
    """
    检查模型输入输出规格

    v1规则:
    1. 输入输出数量必须一致
    2. name必须一致
    3. shape必须一致
    4. dtype必须一致
    5. 动态维度允许使用 -1
    """


    if not spec_tensors:

        return {
            "status": "FAIL",
            "reason": "unsupported_schema"
        }


    if len(model_tensors) != len(spec_tensors):

        return {

            "status": "FAIL",

            "reason":
                "tensor number mismatch",

            "model_count":
                len(model_tensors),

            "spec_count":
                len(spec_tensors)

        }


    for model_tensor, spec_tensor in zip(
        model_tensors,
        spec_tensors
    ):


        # name检查

        if model_tensor["name"] != spec_tensor["name"]:

            return {

                "status":"FAIL",

                "reason":
                    "tensor name mismatch",

                "model":
                    model_tensor["name"],

                "spec":
                    spec_tensor["name"]

            }



        # shape检查

        model_shape = model_tensor["shape"]

        spec_shape = spec_tensor["shape"]


        if len(model_shape) != len(spec_shape):

            return {

                "status":"FAIL",

                "reason":
                    "tensor rank mismatch",

                "name":
                    model_tensor["name"]

            }


        for m, s in zip(
            model_shape,
            spec_shape
        ):

            # -1代表动态维度

            if s == -1:

                continue


            if m != s:

                return {

                    "status":"FAIL",

                    "reason":
                        "tensor shape mismatch",

                    "name":
                        model_tensor["name"],

                    "model_shape":
                        model_shape,

                    "spec_shape":
                        spec_shape

                }



        # dtype检查

        if normalize_dtype(
            model_tensor["dtype"]
        ) != normalize_dtype(
            spec_tensor["dtype"]
        ):

            return {

                "status":"FAIL",

                "reason":
                    "tensor dtype mismatch",

                "name":
                    model_tensor["name"]

            }



    return {

        "status":"PASS",

        "reason":
            "all tensors matched"

    }


# =========================
# SHA检查
# =========================

def check_sha256(
    model_path,
    expected_sha,
    artifact_kind
):
    actual = calculate_sha256(
        model_path
    )

    if not expected_sha:

        if artifact_kind == "toy":

            return {

                "status": "PASS",

                "warning":
                    "sha256_not_provided",

                "actual_sha256":
                    actual
            }


        else:

            return {

                "status": "FAIL",

                "reason":
                    "formal artifact requires sha256",

                "actual_sha256":
                    actual
            }


    actual = calculate_sha256(
        model_path
    )


    if actual == expected_sha:

        return {
            "status": "PASS"
        }


    return {
        "status": "FAIL",
        "reason": "sha256 mismatch"
    }

# =========================
# Opset检查
# =========================

def check_opset(model_path, expected_opset):
    """
    检查ONNX模型opset版本

    toy:
    可以不提供

    formal:
    如果spec提供，则必须一致
    """

    # import onnx


    if not expected_opset:
        return {
            "status": "SKIP",
            "reason": "opset not provided"
        }


    model = onnx.load(
        model_path
    )


    actual_opset = (
        model.opset_import[0].version
    )


    if actual_opset == expected_opset:

        return {
            "status": "PASS",
            "actual": actual_opset,
            "expected": expected_opset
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


    parser = argparse.ArgumentParser(
        description="ONNX check tool"
    )


    parser.add_argument(
        "--model",
        required=True
    )


    parser.add_argument(
        "--spec",
        required=True
    )


    parser.add_argument(
        "--report",
        required=True
    )

    parser.add_argument(
        "--artifact-kind",
        choices=[
            "toy",
            "formal"
        ],
        default="formal",
        help="artifact type"
    )

    args = parser.parse_args()

    report = {

        "backend":
            "onnxruntime_cpu",

        "model":
            os.path.basename(
                args.model
            ),

        "artifact_kind":
            args.artifact_kind

    }


    try:


        # 创建报告目录

        report_dir = os.path.dirname(
            args.report
        )

        if report_dir:

            os.makedirs(
                report_dir,
                exist_ok=True
            )



        # =====================
        # 文件检查
        # =====================

        file_check = check_file(
            args.model
        )
        # =====================
        # ONNX graph检查
        # =====================

        onnx_check = check_onnx_graph(
            args.model
        )

        # =====================
        # 读取spec
        # =====================

        with open(
                args.spec,
                "r",
                encoding="utf-8"
        ) as f:

            spec = yaml.safe_load(
                f
            )
        opset_check = check_opset(
            args.model,
            spec.get(
                "opset_version"
            )
        )

        # =====================
        # Opset检查
        # =====================



        report["opset_check"] = opset_check

        if opset_check["status"] == "FAIL":
            report["status"] = "FAIL"

            raise RuntimeError(
                "opset version mismatch"
            )
        report["onnx_check"] = onnx_check

        if onnx_check["status"] != "PASS":
            report["status"] = "FAIL"

            raise RuntimeError(
                "onnx graph invalid"
            )

        report["file_check"] = file_check



        if file_check["status"] != "PASS":

            report["status"] = "FAIL"

            raise RuntimeError(
                "model file invalid"
            )







        # =====================
        # backend
        # =====================

        backend = ONNXRuntimeBackend(
            args.model
        )



        inputs = backend.get_inputs()

        outputs = backend.get_outputs()



        report["model_info"] = {

            "inputs":
            inputs,

            "outputs":
            outputs

        }



        # =====================
        # 输入输出检查
        # =====================

        input_spec = spec.get(
            "inputs"
        )

        if input_spec is None:
            input_spec = [
                spec.get("input")
            ]

        output_spec = spec.get(
            "outputs"
        )

        if output_spec is None:
            output_spec = [
                spec.get("output")
            ]
        report["input_check"] = check_tensor_list(
            inputs,
            input_spec
        )

        report["output_check"] = check_tensor_list(
            outputs,
            output_spec
        )


        # =====================
        # SHA256
        # =====================

        report["sha256_check"] = check_sha256(

            args.model,

            spec.get(
                "sha256"
            ),

            args.artifact_kind

        )



        # =====================
        # runtime
        # =====================

        runtime_result = backend.inference()


        report["runtime_test"] = runtime_result



        # =====================
        # benchmark
        # =====================
        print("start benchmark")

        report["benchmark"] = backend.benchmark(

            warmup=10,

            repeat=100

        )
        # =====================
        # 汇总检查结果
        # =====================

        checks = [

            {
                "name": "file_check",
                **report["file_check"],
                "required": True
            },

            {
                "name": "opset_check",
                **report["opset_check"],
                "required": False
            },

            {
                "name": "input_check",
                **report["input_check"],
                "required": True
            },

            {
                "name": "output_check",
                **report["output_check"],
                "required": True
            },

            {
                "name": "sha256_check",
                **report["sha256_check"],
                "required": True
            },

            {
                "name": "runtime_test",
                **report["runtime_test"],
                "required": True
            }

        ]

        report["checks"] = checks

        blocking_failures = [

            item

            for item in checks

            if item["required"]

               and item["status"] != "PASS"

        ]

        if blocking_failures:

            report["status"] = "FAIL"

        else:

            report["status"] = "PASS"

        print("benchmark finished")



        # report["status"] = "PASS"



    except Exception as exc:


        report["status"] = "FAIL"

        report["error"] = str(exc)



    # =====================
    # 保存JSON
    # =====================

    print(report.keys())

    with open(

        args.report,

        "w",

        encoding="utf-8"

    ) as f:


        json.dump(

            report,

            f,

            indent=4,

            ensure_ascii=False,

            allow_nan=False

        )



    print(

        json.dumps(

            report,

            indent=4,

            ensure_ascii=False,

            allow_nan=False

        )

    )


    if report["status"] != "PASS":

        exit(1)




if __name__ == "__main__":

    main()