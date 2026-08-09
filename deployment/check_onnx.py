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
# 输入检查
# =========================

def check_input(
    model_input,
    spec_input
):

    if not spec_input:

        return {
            "status": "SKIP"
        }


    if (
        model_input["name"]
        ==
        spec_input["name"]

        and

        model_input["shape"]
        ==
        spec_input["shape"]

        and

        normalize_dtype(
            model_input["dtype"]
        )
        ==
        normalize_dtype(
            spec_input["dtype"]
        )
    ):

        return {
            "status": "PASS"
        }


    return {
        "status": "FAIL"
    }



# =========================
# 输出检查
# =========================

def check_output(
    model_output,
    spec_output
):

    if not spec_output:

        return {
            "status": "SKIP"
        }


    if (
        model_output["name"]
        ==
        spec_output["name"]

        and

        model_output["shape"]
        ==
        spec_output["shape"]

        and

        normalize_dtype(
            model_output["dtype"]
        )
        ==
        normalize_dtype(
            spec_output["dtype"]
        )

    ):

        return {
            "status": "PASS"
        }


    return {
        "status": "FAIL"
    }



# =========================
# SHA检查
# =========================

def check_sha256(
    model_path,
    expected_sha
):

    if not expected_sha:

        return {
            "status": "SKIP",
            "reason": "sha256 not provided"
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


    args = parser.parse_args()



    report = {

        "backend":
        "onnxruntime_cpu",

        "model":
        os.path.basename(
            args.model
        )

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


        report["file_check"] = file_check



        if file_check["status"] != "PASS":

            report["status"] = "FAIL"

            raise RuntimeError(
                "model file invalid"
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
            "input"
        )


        output_spec = spec.get(
            "output"
        )



        report["input_check"] = check_input(
            inputs[0],
            input_spec
        )


        report["output_check"] = check_output(
            outputs[0],
            output_spec
        )



        # =====================
        # SHA256
        # =====================

        report["sha256_check"] = check_sha256(

            args.model,

            spec.get(
                "sha256"
            )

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
        print("benchmark finished")



        report["status"] = "PASS"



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