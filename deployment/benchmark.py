"""
ONNX Runtime CPU 性能测试。
"""

import time

import numpy as np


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
        """根据模型输入 Shape 创建随机测试数据。"""
        input_info = self.session.get_inputs()[0]

        input_name = input_info.name
        shape = input_info.shape

        real_shape = []

        for dim in shape:
            if isinstance(dim, int):
                real_shape.append(dim)
            else:
                real_shape.append(1)

        data = np.random.randn(
            *real_shape
        ).astype(np.float32)

        return input_name, data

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

        for _ in range(self.warmup):
            self.session.run(
                None,
                feed
            )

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

        return {
            "warmup": self.warmup,
            "repeat": self.repeat,
            "avg_ms": round(
                sum(times) / len(times),
                3
            ),
            "min_ms": round(
                min(times),
                3
            ),
            "max_ms": round(
                max(times),
                3
            )
        }