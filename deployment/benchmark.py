"""
ONNX Runtime CPU 性能测试。
"""

import time
import platform
import sys

import numpy as np
import onnxruntime as ort


class Benchmark:

    def __init__(
        self,
        session,
        warmup=10,
        repeat=100
    ):
        self.session = session
        self.warmup = warmup
        self.repeat = repeat

    def create_input(self):
        """根据模型输入 Shape 创建随机测试数据（仅用于单输入模型）"""
        inputs = self.session.get_inputs()

        if len(inputs) != 1:
            raise ValueError(
                f"Expected exactly 1 input, got {len(inputs)}. "
                "Current benchmark only supports single-input models."
            )

        input_info = inputs[0]
        input_name = input_info.name
        shape = input_info.shape

        real_shape = []
        for dim in shape:
            if isinstance(dim, int):
                real_shape.append(dim)
            else:
                real_shape.append(1)

        # 根据 dtype 创建对应的随机数据
        dtype_str = input_info.type
        if "float" in dtype_str:
            np_dtype = np.float32
        elif "int64" in dtype_str:
            np_dtype = np.int64
        elif "int32" in dtype_str:
            np_dtype = np.int32
        else:
            np_dtype = np.float32

        data = np.random.randn(*real_shape).astype(np_dtype)
        return input_name, data

    def _get_environment(self):
        """获取环境信息"""
        providers = []
        if self.session:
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

    def run(self):
        """执行 Benchmark 并返回统计结果。"""
        if self.repeat <= 0:
            raise ValueError(
                "repeat must be greater than 0"
            )

        input_name, data = self.create_input()

        feed = {
            input_name: data
        }

        # Warmup
        for _ in range(self.warmup):
            self.session.run(
                None,
                feed
            )

        # Measured runs
        times = []

        for _ in range(self.repeat):

            start = time.perf_counter()

            self.session.run(
                None,
                feed
            )

            end = time.perf_counter()

            times.append(
                (end - start) * 1000
            )

        # 计算统计量
        times_array = np.array(times)
        p95 = np.percentile(times_array, 95)
        mean = np.mean(times_array)

        return {
            "warmup": self.warmup,
            "repeat": self.repeat,
            "avg_ms": round(mean, 3),
            "min_ms": round(np.min(times_array), 3),
            "max_ms": round(np.max(times_array), 3),
            "p95_ms": round(p95, 3),
            "fps": round(1000 / mean, 2) if mean > 0 else 0,
            "environment": self._get_environment()
        }