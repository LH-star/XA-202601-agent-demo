"""
ONNX 验收报告生成器

功能:
1. 读取 check_onnx.py 生成的 JSON
2. 生成 Markdown 验收报告
"""


import json
from datetime import datetime



class ReportGenerator:


    def __init__(
        self,
        json_path
    ):

        self.json_path = json_path



    def load_result(self):

        with open(
            self.json_path,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)



    def generate(
        self,
        output_path
    ):

        result = self.load_result()


        lines = []


        lines.append(
            "# ONNX模型验收报告\n\n"
        )


        lines.append(
            f"生成时间: "
            f"{datetime.now()}\n\n"
        )


        lines.append(
            "---\n\n"
        )



        # ===================
        # 基本信息
        # ===================

        lines.append(
            "## 1. 模型信息\n\n"
        )


        lines.append(
            f"- 模型: `{result.get('model','')}`\n"
        )


        lines.append(
            f"- Backend: `{result.get('backend','')}`\n"
        )


        lines.append(
            f"- Artifact类型: `{result.get('artifact_kind','')}`\n\n"
        )



        # ===================
        # 总结果
        # ===================

        lines.append(
            "## 2. 总体结果\n\n"
        )


        lines.append(
            f"状态: **{result.get('status')}**\n\n"
        )



        # ===================
        # 检查项
        # ===================

        lines.append(
            "## 3. 检查结果\n\n"
        )


        for item in result.get(
            "checks",
            []
        ):


            lines.append(
                f"### {item.get('name')}\n\n"
            )


            lines.append(
                f"- 状态: `{item.get('status')}`\n"
            )


            if item.get(
                "reason"
            ):

                lines.append(
                    f"- 原因: {item.get('reason')}\n"
                )


            lines.append(
                "\n"
            )



        # ===================
        # Benchmark
        # ===================

        benchmark = result.get(
            "benchmark",
            {}
        )


        lines.append(
            "## 4. CPU Benchmark\n\n"
        )


        lines.append(
            f"- Warmup: `{benchmark.get('warmup')}`\n"
        )


        lines.append(
            f"- Repeat: `{benchmark.get('repeat')}`\n"
        )


        lines.append(
            f"- 平均耗时: `{benchmark.get('avg_ms')} ms`\n"
        )


        lines.append(
            f"- 最小时延: `{benchmark.get('min_ms')} ms`\n"
        )


        lines.append(
            f"- 最大时延: `{benchmark.get('max_ms')} ms`\n"
        )



        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                "".join(lines)
            )


        return output_path
if __name__ == "__main__":

    import argparse


    parser = argparse.ArgumentParser(
        description="Generate ONNX markdown report"
    )


    parser.add_argument(
        "--json",
        required=True,
        help="onnx check json path"
    )


    parser.add_argument(
        "--output",
        required=True,
        help="markdown output path"
    )


    args = parser.parse_args()


    generator = ReportGenerator(
        args.json
    )


    result = generator.generate(
        args.output
    )


    print(
        "Report generated:"
    )

    print(
        result
    )