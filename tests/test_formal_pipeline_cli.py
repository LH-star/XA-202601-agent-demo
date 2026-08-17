"""CLI behavior for the local formal Contracts v1 pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def test_formal_pipeline_cli_uses_explicit_sensor_and_clears_metadata_scene_hint(
    tmp_path: Path,
    capsys,
) -> None:
    from pipeline.controller import build_v1_demo_pipeline
    from pipeline.formal import load_formal_image_input
    from tools.run_formal_pipeline import main

    image_path = tmp_path / "sar_r1_base_air_000001.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)
    output_path = tmp_path / "formal.json"
    builder_calls: list[dict[str, object]] = []

    formal_item = load_formal_image_input(image_path, "IR")
    assert formal_item.meta.sensor_type.value == "IR"
    assert formal_item.meta.scene_label.value == "unknown"

    def pipeline_builder(**kwargs):
        builder_calls.append(kwargs)
        return build_v1_demo_pipeline(class_count=4)

    code = main(
        [
            "--image",
            str(image_path),
            "--sensor",
            "IR",
            "--output-json",
            str(output_path),
        ],
        pipeline_builder=pipeline_builder,
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload == json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["scene"]["sensor_type"] == "IR"
    # This injected reference Pipeline still uses its filename-based baseline.
    # The formal loader assertion above protects the actual PixelSceneAnalyzer path.
    assert payload["scene"]["scene_label"] == "air"
    assert payload["requested_detector_id"] == "det_ir"
    assert builder_calls == [{"registry_path": None, "device": "cpu"}]


def test_formal_pipeline_cli_passes_an_explicit_hybrid_onnx_runtime(
    tmp_path: Path,
    capsys,
) -> None:
    from pipeline.controller import build_v1_demo_pipeline
    from tools.run_formal_pipeline import main

    image_path = tmp_path / "ir_r1_base_sea_000001.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)
    builder_calls: list[dict[str, object]] = []

    def pipeline_builder(**kwargs):
        builder_calls.append(kwargs)
        return build_v1_demo_pipeline(class_count=4)

    code = main(
        ["--image", str(image_path), "--sensor", "IR", "--runtime", "hybrid_onnx"],
        pipeline_builder=pipeline_builder,
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out)["timing"]["backend"] == "cpu"
    assert builder_calls == [
        {"registry_path": None, "device": "cpu", "runtime": "hybrid_onnx"}
    ]


def test_formal_pipeline_cli_passes_an_explicit_full_onnx_runtime(
    tmp_path: Path,
    capsys,
) -> None:
    from pipeline.controller import build_v1_demo_pipeline
    from tools.run_formal_pipeline import main

    image_path = tmp_path / "sar_r1_base_sea_000001.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)
    builder_calls: list[dict[str, object]] = []

    def pipeline_builder(**kwargs):
        builder_calls.append(kwargs)
        return build_v1_demo_pipeline(class_count=4)

    code = main(
        ["--image", str(image_path), "--sensor", "SAR", "--runtime", "onnx"],
        pipeline_builder=pipeline_builder,
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out)["timing"]["backend"] == "cpu"
    assert builder_calls == [{"registry_path": None, "device": "cpu", "runtime": "onnx"}]
