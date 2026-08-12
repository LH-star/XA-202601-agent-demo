"""
ONNX 验收报告生成器

功能:
1. 读取 check_onnx.py 生成的 JSON
2. 生成 Markdown 验收报告
"""

import json
from datetime import datetime


class ReportGenerator:

    def __init__(self, json_path):
        self.json_path = json_path

    def load_result(self):
        with open(self.json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def generate(self, output_path):
        result = self.load_result()
        lines = []

        lines.append("# ONNX 模型验收报告\n\n")
        lines.append(f"生成时间: {datetime.now()}\n\n")
        lines.append("---\n\n")

        # ===================
        # 基本信息
        # ===================
        lines.append("## 1. 模型信息\n\n")
        lines.append(f"- 模型: `{result.get('model', '')}`\n")
        lines.append(f"- Backend: `{result.get('backend', '')}`\n")
        lines.append(f"- Artifact 类型: `{result.get('artifact_kind', '')}`\n")

        env = result.get("environment", {})
        lines.append(f"- 平台: `{env.get('platform', '')}`\n")
        lines.append(f"- Python: `{env.get('python', '')}`\n")
        lines.append(f"- ONNX Runtime: `{env.get('onnxruntime', '')}`\n\n")

        # ===================
        # 总体结果
        # ===================
        lines.append("## 2. 总体结果\n\n")
        status = result.get("status", "UNKNOWN")
        status_icon = "✅" if status == "PASS" else "❌"
        lines.append(f"状态: {status_icon} **{status}**\n\n")

        if result.get("error"):
            lines.append(f"错误: `{result.get('error')}`\n\n")

        # ===================
        # 模型输入输出
        # ===================
        model_info = result.get("model_info", {})
        if model_info:
            lines.append("## 3. 模型输入输出\n\n")

            lines.append("### 输入\n\n")
            for inp in model_info.get("inputs", []):
                lines.append(f"- `{inp.get('name')}`: shape={inp.get('shape')}, dtype={inp.get('dtype')}\n")
                if inp.get("dynamic_axes"):
                    lines.append(f"  - 动态维度: {inp.get('dynamic_axes')}\n")

            lines.append("\n### 输出\n\n")
            for out in model_info.get("outputs", []):
                lines.append(f"- `{out.get('name')}`: shape={out.get('shape')}, dtype={out.get('dtype')}\n")
                if out.get("dynamic_axes"):
                    lines.append(f"  - 动态维度: {out.get('dynamic_axes')}\n")
            lines.append("\n")

        # ===================
        # 检查结果
        # ===================
        lines.append("## 4. 检查结果\n\n")

        checks = result.get("checks", [])
        for item in checks:
            name = item.get("name", "unknown")
            status = item.get("status", "UNKNOWN")
            status_icon = "✅" if status == "PASS" else "❌" if status == "FAIL" else "⚠️"
            required = "必检" if item.get("required", True) else "可选"

            lines.append(f"### {name} ({required}) {status_icon}\n\n")
            lines.append(f"- 状态: `{status}`\n")

            if item.get("reason"):
                lines.append(f"- 原因: {item.get('reason')}\n")

            # 显示详细信息
            if name == "sha256_check":
                if item.get("actual_sha256"):
                    lines.append(f"- 实际 SHA256: `{item.get('actual_sha256')}`\n")
                if item.get("expected_sha256"):
                    lines.append(f"- 期望 SHA256: `{item.get('expected_sha256')}`\n")
                if item.get("warning"):
                    lines.append(f"- 警告: `{item.get('warning')}`\n")

            if name == "runtime_test":
                if item.get("time_ms"):
                    lines.append(f"- 推理耗时: `{item.get('time_ms')} ms`\n")
                if item.get("output_check"):
                    oc = item.get("output_check")
                    lines.append(f"- 输出检查: `{oc.get('status')}` - {oc.get('reason', '')}\n")
                if item.get("compare"):
                    compare = item.get("compare")
                    lines.append(f"- 比较状态: `{compare.get('status')}`\n")
                    if compare.get("atol"):
                        lines.append(f"- atol: `{compare.get('atol')}`\n")
                    if compare.get("rtol"):
                        lines.append(f"- rtol: `{compare.get('rtol')}`\n")
                    if compare.get("max_abs_error"):
                        lines.append(f"- 最大绝对误差: `{compare.get('max_abs_error')}`\n")
                    if compare.get("max_rel_error"):
                        lines.append(f"- 最大相对误差: `{compare.get('max_rel_error')}`\n")
                if item.get("environment"):
                    env_inf = item.get("environment")
                    lines.append(f"- 推理环境: `{env_inf.get('providers', [])}`\n")

            if name in ["input_check", "output_check"]:
                if item.get("model"):
                    lines.append(f"- 模型值: `{item.get('model')}`\n")
                if item.get("spec"):
                    lines.append(f"- 期望值: `{item.get('spec')}`\n")
                if item.get("model_shape"):
                    lines.append(f"- 模型 shape: `{item.get('model_shape')}`\n")
                if item.get("spec_shape"):
                    lines.append(f"- 期望 shape: `{item.get('spec_shape')}`\n")

            if name == "opset_check":
                if item.get("actual"):
                    lines.append(f"- 实际 opset: `{item.get('actual')}`\n")
                if item.get("expected"):
                    lines.append(f"- 期望 opset: `{item.get('expected')}`\n")

            lines.append("\n")

        # ===================
        # Benchmark
        # ===================
        benchmark = result.get("benchmark", {})
        if benchmark:
            lines.append("## 5. CPU Benchmark\n\n")
            lines.append(f"- Warmup: `{benchmark.get('warmup')}`\n")
            lines.append(f"- Repeat: `{benchmark.get('repeat')}`\n")
            lines.append(f"- 平均耗时: `{benchmark.get('avg_ms')} ms`\n")
            lines.append(f"- 最小时延: `{benchmark.get('min_ms')} ms`\n")
            lines.append(f"- 最大时延: `{benchmark.get('max_ms')} ms`\n")
            lines.append(f"- P95 时延: `{benchmark.get('p95_ms')} ms`\n")
            lines.append(f"- FPS: `{benchmark.get('fps')}`\n\n")

            env_bm = benchmark.get("environment", {})
            if env_bm:
                lines.append("### Benchmark 环境\n\n")
                lines.append(f"- 平台: `{env_bm.get('platform', '')}`\n")
                lines.append(f"- ONNX Runtime: `{env_bm.get('onnxruntime', '')}`\n")
                lines.append(f"- Providers: `{env_bm.get('providers', [])}`\n\n")

        # ===================
        # 部署信息
        # ===================
        deployment = result.get("deployment", {})
        if deployment:
            lines.append("## 6. 部署信息\n\n")
            lines.append(f"- 目标 SoC: `{deployment.get('target_soc', '未指定')}`\n")
            lines.append(f"- ATC 验证状态: `{deployment.get('atc_verified', False)}`\n")
            lines.append(f"- 验证状态: `{deployment.get('verification_status', 'unknown')}`\n")
            if deployment.get("atc_command"):
                lines.append(f"- ATC 命令模板:\n```bash\n{deployment.get('atc_command')}\n```\n")

        # ===================
        # 错误信息
        # ===================
        if result.get("error"):
            lines.append("## 7. 错误信息\n\n")
            lines.append(f"```\n{result.get('error')}\n```\n\n")

        # 写入文件
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("".join(lines))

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

    generator = ReportGenerator(args.json)
    result = generator.generate(args.output)

    print("Report generated:")
    print(result)


def generate_markdown_report(report, output):
    """生成完整的 Markdown 报告"""
    lines = []

    # 标题
    lines.append("# ONNX 模型验收报告\n\n")

    # 总体状态
    status_emoji = "✅" if report.get("status") == "PASS" else "❌"
    lines.append(f"## 总体状态: {status_emoji} **{report.get('status')}**\n\n")

    # 1. 模型信息
    lines.append("## 1. 模型信息\n\n")
    lines.append(f"- 模型文件: `{report.get('model', '')}`\n")
    lines.append(f"- Backend: `{report.get('backend', '')}`\n")
    lines.append(f"- Artifact 类型: `{report.get('artifact_kind', '')}`\n")
    env = report.get("environment", {})
    lines.append(f"- 环境: `{env.get('platform', '')}`\n")
    lines.append(f"- Python: `{env.get('python', '')}`\n")
    lines.append(f"- ONNX Runtime: `{env.get('onnxruntime', '')}`\n\n")

    # 2. 模型输入输出
    model_info = report.get("model_info", {})
    if model_info:
        lines.append("## 2. 模型输入输出\n\n")

        lines.append("### 输入\n\n")
        for inp in model_info.get("inputs", []):
            lines.append(f"- `{inp.get('name')}`: shape={inp.get('shape')}, dtype={inp.get('dtype')}\n")
            if inp.get("dynamic_axes"):
                lines.append(f"  - 动态维度: {inp.get('dynamic_axes')}\n")

        lines.append("\n### 输出\n\n")
        for out in model_info.get("outputs", []):
            lines.append(f"- `{out.get('name')}`: shape={out.get('shape')}, dtype={out.get('dtype')}\n")
            if out.get("dynamic_axes"):
                lines.append(f"  - 动态维度: {out.get('dynamic_axes')}\n")
        lines.append("\n")

    # 3. 检查结果
    lines.append("## 3. 检查结果\n\n")

    checks = report.get("checks", [])
    for item in checks:
        name = item.get("name", "unknown")
        status = item.get("status", "UNKNOWN")
        status_icon = "✅" if status == "PASS" else "❌" if status == "FAIL" else "⚠️"
        required = "必检" if item.get("required", True) else "可选"

        lines.append(f"### {name} ({required}) {status_icon}\n\n")
        lines.append(f"- 状态: `{status}`\n")

        if item.get("reason"):
            lines.append(f"- 原因: {item.get('reason')}\n")

        if name == "sha256_check":
            if item.get("actual_sha256"):
                lines.append(f"- 实际 SHA256: `{item.get('actual_sha256')}`\n")
            if item.get("expected_sha256"):
                lines.append(f"- 期望 SHA256: `{item.get('expected_sha256')}`\n")

        if name == "runtime_test":
            if item.get("time_ms"):
                lines.append(f"- 推理耗时: `{item.get('time_ms')} ms`\n")
            if item.get("compare"):
                compare = item.get("compare")
                lines.append(f"- 比较状态: `{compare.get('status')}`\n")
                if compare.get("atol"):
                    lines.append(f"- atol: `{compare.get('atol')}`\n")
                if compare.get("rtol"):
                    lines.append(f"- rtol: `{compare.get('rtol')}`\n")

        lines.append("\n")

    # 4. Benchmark
    benchmark = report.get("benchmark", {})
    if benchmark:
        lines.append("## 4. CPU Benchmark\n\n")
        lines.append(f"- Warmup: `{benchmark.get('warmup')}`\n")
        lines.append(f"- Repeat: `{benchmark.get('repeat')}`\n")
        lines.append(f"- 平均耗时: `{benchmark.get('avg_ms')} ms`\n")
        lines.append(f"- 最小时延: `{benchmark.get('min_ms')} ms`\n")
        lines.append(f"- 最大时延: `{benchmark.get('max_ms')} ms`\n")
        lines.append(f"- P95 时延: `{benchmark.get('p95_ms')} ms`\n")
        lines.append(f"- FPS: `{benchmark.get('fps')}`\n\n")

    # 5. 错误信息
    if report.get("error"):
        lines.append("## 5. 错误信息\n\n")
        lines.append(f"```\n{report.get('error')}\n```\n\n")

    # 写入文件
    with open(output, "w", encoding="utf-8") as f:
        f.write("".join(lines))

    return output