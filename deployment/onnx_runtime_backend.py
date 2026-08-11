"""
ONNX Runtime CPU 推理后端。
"""

import time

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

    def get_inputs(self):
        """获取模型输入信息。"""
        inputs = []

        for item in self.session.get_inputs():
            inputs.append({
                "name": item.name,
                "shape": list(item.shape),
                "dtype": item.type
            })

        return inputs
    def get_all_inputs(self):
        """
        获取全部模型输入信息。

        区别：
        get_inputs()
        旧接口，保持兼容

        get_all_inputs()
        新接口，用于完整验收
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
        """获取模型输出信息。"""
        outputs = []

        for item in self.session.get_outputs():
            outputs.append({
                "name": item.name,
                "shape": list(item.shape),
                "dtype": item.type
            })

        return outputs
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
        """根据模型输入规格创建随机输入。"""
        input_info = self.session.get_inputs()[0]

        input_name = input_info.name
        shape = input_info.shape

        real_shape = []

        for dim in shape:
            if isinstance(dim, int):
                real_shape.append(dim)
            else:
                real_shape.append(1)

        dummy_input = np.random.randn(
            *real_shape
        ).astype(np.float32)

        return input_name, dummy_input

    def inference(self):
        """执行一次 CPU 推理。"""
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

            output_check = self._check_outputs(
                outputs
            )

            return {
                "status": output_check["status"],
                "time_ms": round(
                    cost_ms,
                    3
                ),
                "output_check": output_check,
                "output_count": len(outputs)
            }

        except Exception as exc:

            return {
                "status": "FAIL",
                "error": str(exc)
            }

    def _check_outputs(self, outputs):
        """检查输出是否包含 NaN 或 Inf。"""
        for index, output in enumerate(outputs):

            array = np.asarray(output)

            if np.isnan(array).any():
                return {
                    "status": "FAIL",
                    "reason": (
                        f"output {index} contains NaN"
                    )
                }

            if np.isinf(array).any():
                return {
                    "status": "FAIL",
                    "reason": (
                        f"output {index} contains Inf"
                    )
                }

        return {
            "status": "PASS",
            "reason": "all outputs are finite"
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