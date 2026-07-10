"""Run the complete local agent pipeline and save a visualization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw

from common.errors import AgentError
from pipeline.controller import build_demo_pipeline


def load_classes(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"classes file does not exist: {path}")
    classes = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not classes:
        raise ValueError("classes file is empty")
    return classes


def save_visualization(image_path: Path, result, classes: list[str], output: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for box, score, label in zip(
        result.detections.boxes,
        result.detections.scores,
        result.detections.labels,
    ):
        x1, y1, x2, y2 = [float(v) for v in box]
        class_id = int(label)
        name = classes[class_id] if 0 <= class_id < len(classes) else f"class_{class_id}"
        draw.rectangle((x1, y1, x2, y2), outline=(255, 64, 64), width=3)
        draw.text((x1 + 3, max(0, y1 - 14)), f"{name} {float(score):.2f}", fill=(255, 64, 64))
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="时变场景快速学习智能体本地闭环 Demo")
    parser.add_argument("--image", type=Path, required=True, help="输入 IR 或 SAR 图像")
    parser.add_argument("--classes", type=Path, required=True, help="赛方 classes.txt")
    parser.add_argument("--output", type=Path, default=Path("artifacts/demo_result.png"))
    parser.add_argument("--weights", type=Path, help="可选YOLO .pt权重；未提供时使用基线")
    parser.add_argument("--device", default="cpu", help="YOLO设备，例如cpu或0")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        classes = load_classes(args.classes)
        pipeline = build_demo_pipeline(len(classes), weights=args.weights, device=args.device)
        result = pipeline.run(args.image)
        save_visualization(args.image, result, classes, args.output)
    except (AgentError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2

    payload = result.to_dict()
    payload.update({
        "ok": True,
        "backend": "yolo" if args.weights else "cpu_baseline",
        "visualization": str(args.output.resolve()),
        "incremental": {
            "buffer_size": pipeline.incremental_buffer.size,
            "status": "waiting_for_human_label" if pipeline.incremental_buffer.size else "not_selected",
        },
        "disclaimer": "闭环演示结果，不代表训练模型精度或昇腾310B实测性能",
    })
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
