"""
生成 ONNX Markdown 验收报告。
"""

import json
from datetime import datetime


class ReportGenerator:

    def __init__(self, json_path):
        self.json_path = json_path

    def load_result(self):
        """读取 JSON 报告。"""
        with open(
            self.json_path,
            "r",
            encoding="utf-8"
        ) as file:
            return json.load(file)

    def generate(self, output_path):
        """根据 JSON 结果生成 Markdown 报告。"""
        result = self.load_result()

        content = []

        content.append(
            "# ONNX 模型验收报告\n\n"
        )

        content.append(
            "生成时间："
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            "\n\n"
        )

        content.append("---\n\n")

        content.append("## 1. 模型信息\n\n")

        content.append(
            f"- 模型路径：`{result.get('model', '')}`\n"
        )

        content.append(
            f"- 后端：`{result.get('backend', '')}`\n"
        )

        content.append("\n")

        content.append(
            "## 2. 最终验收结果\n\n"
        )

        content.append(
            f"**{result.get('status', 'UNKNOWN')}**\n\n"
        )

        checks = [
            ("文件检查", "file_check"),
            ("输入检查", "input_check"),
            ("输出检查", "output_check"),
            ("SHA256 检查", "sha256_check"),
            ("ORT CPU 推理", "runtime_test")
        ]

        for title, key in checks:

            item = result.get(
                key,
                {}
            )

            content.append(
                f"## {title}\n\n"
            )

            content.append(
                f"- 状态："
                f"`{item.get('status', 'UNKNOWN')}`\n"
            )

            if item.get("reason"):
                content.append(
                    f"- 原因：{item['reason']}\n"
                )

            content.append("\n")

        benchmark = result.get(
            "benchmark",
            {}
        )

        content.append(
            "## CPU Benchmark\n\n"
        )

        content.append(
            f"- Warmup："
            f"`{benchmark.get('warmup', 'N/A')}`\n"
        )

        content.append(
            f"- Repeat："
            f"`{benchmark.get('repeat', 'N/A')}`\n"
        )

        content.append(
            f"- 平均耗时："
            f"`{benchmark.get('avg_ms', 'N/A')} ms`\n"
        )

        content.append(
            f"- 最小耗时："
            f"`{benchmark.get('min_ms', 'N/A')} ms`\n"
        )

        content.append(
            f"- 最大耗时："
            f"`{benchmark.get('max_ms', 'N/A')} ms`\n"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                "".join(content)
            )

        return output_path