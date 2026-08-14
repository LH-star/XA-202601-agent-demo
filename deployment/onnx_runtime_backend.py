"""
ONNX Runtime CPU 推理后端。
"""

import time
import platform
import sys

import numpy as np
import onnxruntime as ort

from deployment.benchmark import Benchmark


class ONNXRuntimeBackend:

    def __init__(self, model_path):
        """加载 ONNX 模型并使用 CPU。"""
        self.model_path = model_path

        self.session = ort.InferenceSession(
            model_path,
            providers=[
                "CPUExecutionProvider"
            ]
        )

    def _get_environment(self):
        """获取环境信息"""
        providers = []
        try:
            providers = self.session.get_providers()
        except:
            providers = ["unknown"]

        return {
            "platform": platform.platform(),
            "python": sys.version,
            "onnxruntime": ort.__version__,
            "providers": providers
        }

    def get_inputs(self):
        """获取所有模型输入信息"""
        result = []
        for item in self.session.get_inputs():
            result.append({
                "name": item.name,
                "shape": list(item.shape),  # 转为列表，便于 JSON 序列化
                "dtype": item.type,
                "dynamic_axes": [
                    i for i, dim in enumerate(item.shape)
                    if not isinstance(dim, int)  # 字符串表示动态维度
                ]
            })
        return result

    def get_all_inputs(self):
        """
        获取全部模型输入信息。
        """
        return [
            {
                "name": item.name,
                "shape": list(item.shape),
                "dtype": item.type
            }
            for item in self.session.get_inputs()
        ]

    def get_outputs(self):
        """获取所有模型输出信息"""
        result = []
        for item in self.session.get_outputs():
            result.append({
                "name": item.name,
                "shape": list(item.shape),
                "dtype": item.type,
                "dynamic_axes": [
                    i for i, dim in enumerate(item.shape)
                    if not isinstance(dim, int)
                ]
            })
        return result

    def get_all_outputs(self):
        """
        获取全部模型输出信息。
        """
        return [
            {
                "name": item.name,
                "shape": list(item.shape),
                "dtype": item.type
            }
            for item in self.session.get_outputs()
        ]

    def _create_dummy_input(self):
        """根据模型输入规格创建随机输入（仅用于单输入模型）"""
        inputs = self.session.get_inputs()

        if len(inputs) != 1:
            raise ValueError(
                f"Expected exactly 1 input, got {len(inputs)}. "
                "Current version only supports single-input models."
            )

        input_info = inputs[0]
        input_name = input_info.name
        shape = input_info.shape

        real_shape = []
        for dim in shape:
            if isinstance(dim, int):
                real_shape.append(dim)
            else:
                real_shape.append(1)  # 动态维度填充 1

        # 根据 dtype 创建对应的随机数据
        dtype_str = input_info.type
        if "float" in dtype_str:
            np_dtype = np.float32
        elif "int64" in dtype_str:
            np_dtype = np.int64
        elif "int32" in dtype_str:
            np_dtype = np.int32
        else:
            np_dtype = np.float32  # 默认

        dummy_input = np.random.randn(*real_shape).astype(np_dtype)
        return input_name, dummy_input

    def inference(
            self,
            reference=None
    ):
        """
        执行一次 CPU 推理。

        reference:
        可选参考输出配置

        支持:
        {
            "enabled": true,
            "output": "xxx.npy",
            "atol": 1e-5,
            "rtol": 1e-3
        }

        没有reference:
        返回 NOT_COMPARED
        """

        try:
            input_name, dummy_input = (
                self._create_dummy_input()
            )

            start = time.perf_counter()

            outputs = self.session.run(
                None,
                {
                    input_name: dummy_input
                }
            )

            end = time.perf_counter()

            cost_ms = (
                              end - start
                      ) * 1000

            # ======================
            # NaN / Inf检查
            # ======================

            output_check = self._check_outputs(
                outputs
            )

            if output_check["status"] != "PASS":
                return {
                    "status": "FAIL",
                    "time_ms": round(cost_ms, 3),
                    "output_check": output_check,
                    "output_count": len(outputs),
                    "compare": {
                        "status": "NOT_COMPARED",
                        "reason": "output check failed"
                    },
                    "environment": self._get_environment()
                }

            # ======================
            # reference比较
            # ======================

            compare_result = (
                self._compare_reference(
                    outputs,
                    reference
                )
            )

            final_status = "PASS"
            if compare_result["status"] == "FAIL":
                final_status = "FAIL"

            return {
                "status": final_status,
                "time_ms": round(cost_ms, 3),
                "output_check": output_check,
                "compare": compare_result,
                "output_count": len(outputs),
                "environment": self._get_environment()
            }

        except Exception as exc:
            return {
                "status": "FAIL",
                "error": str(exc),
                "environment": self._get_environment()
            }

    def _check_outputs(self, outputs):
        """检查输出是否包含 NaN 或 Inf。"""
        for index, output in enumerate(outputs):
            array = np.asarray(output)

            if np.isnan(array).any():
                return {
                    "status": "FAIL",
                    "reason": f"output {index} contains NaN"
                }

            if np.isinf(array).any():
                return {
                    "status": "FAIL",
                    "reason": f"output {index} contains Inf"
                }

        return {
            "status": "PASS",
            "reason": "all outputs are finite"
        }

    def _compare_reference(
            self,
            outputs,
            reference
    ):
        """
        比较参考输出。

        没有参考文件:
        NOT_COMPARED

        有参考:
        np.allclose比较
        """

        # ======================
        # 没提供reference
        # ======================

        if not reference:
            return {
                "status": "NOT_COMPARED",
                "reason": "reference output not provided"
            }

        if not reference.get("enabled", False):
            return {
                "status": "NOT_COMPARED",
                "reason": "reference comparison disabled"
            }

        output_path = reference.get("output")
        if not output_path:
            return {
                "status": "NOT_COMPARED",
                "reason": "reference output path missing"
            }

        try:
            expected = np.load(output_path)
            actual = np.asarray(outputs[0])

            atol = reference.get("atol", 1e-5)
            rtol = reference.get("rtol", 1e-3)

            # 计算最大误差
            diff = np.abs(actual - expected)
            max_abs_error = float(np.max(diff))

            # 计算相对误差（处理分母为零的情况）
            eps = 1e-10
            rel_diff = diff / (np.abs(expected) + eps)
            max_rel_error = float(np.max(rel_diff))

            matched = np.allclose(
                actual,
                expected,
                atol=atol,
                rtol=rtol
            )

            if matched:
                return {
                    "status": "PASS",
                    "atol": atol,
                    "rtol": rtol,
                    "max_abs_error": max_abs_error,
                    "max_rel_error": max_rel_error
                }

            return {
                "status": "FAIL",
                "reason": "output mismatch",
                "atol": atol,
                "rtol": rtol,
                "max_abs_error": max_abs_error,
                "max_rel_error": max_rel_error
            }

        except Exception as exc:
            return {
                "status": "FAIL",
                "reason": str(exc)
            }

    def benchmark(
        self,
        warmup=10,
        repeat=100
    ):
        """执行 CPU Benchmark。"""
        tester = Benchmark(
            session=self.session,
            warmup=warmup,
            repeat=repeat
        )

        return tester.run()