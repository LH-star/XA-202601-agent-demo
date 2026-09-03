from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def test_ascend_pipeline_cli_forwards_om_paths_writes_json_and_closes(tmp_path: Path, capsys) -> None:
    from pipeline.controller import build_v1_demo_pipeline
    from tools.run_ascend_pipeline import main

    image_path = tmp_path / "sar_sample.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)
    model_paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det-ir", "det-sar")}
    for model in model_paths.values():
        model.write_bytes(b"om")
    output_path = tmp_path / "result.json"
    calls: list[dict[str, object]] = []

    class PipelineDouble:
        closed = False

        def __init__(self) -> None:
            self._pipeline = build_v1_demo_pipeline(class_count=4)

        def run(self, *args, **kwargs):
            return self._pipeline.run(*args, **kwargs)

        def close(self) -> None:
            type(self).closed = True

    def pipeline_builder(**kwargs):
        calls.append(kwargs)
        return PipelineDouble()

    code = main(
        [
            "--image", str(image_path),
            "--sensor", "SAR",
            "--scene-model", str(model_paths["scene"]),
            "--decision-model", str(model_paths["decision"]),
            "--det-ir-model", str(model_paths["det-ir"]),
            "--det-sar-model", str(model_paths["det-sar"]),
            "--class-count", "6",
            "--output-json", str(output_path),
        ],
        pipeline_builder=pipeline_builder,
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload == json.loads(output_path.read_text(encoding="utf-8"))
    assert calls == [{
        "scene_model": model_paths["scene"],
        "decision_model": model_paths["decision"],
        "det_ir_model": model_paths["det-ir"],
        "det_sar_model": model_paths["det-sar"],
        "class_count": 6,
        "device_id": 0,
    }]
    assert PipelineDouble.closed is True


def test_ascend_benchmark_cli_builds_once_writes_json_and_closes(tmp_path: Path, capsys) -> None:
    from pipeline.controller import build_v1_demo_pipeline
    from tools.benchmark_ascend_pipeline import main

    image_path = tmp_path / "ir_sample.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)
    model_paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det-ir", "det-sar")}
    for model in model_paths.values():
        model.write_bytes(b"om")
    output_path = tmp_path / "benchmark.json"
    calls: list[dict[str, object]] = []

    class PipelineDouble:
        closed = False

        def __init__(self) -> None:
            self._pipeline = build_v1_demo_pipeline(class_count=4)

        def run(self, *args, **kwargs):
            return self._pipeline.run(*args, **kwargs)

        def close(self) -> None:
            type(self).closed = True

    def pipeline_builder(**kwargs):
        calls.append(kwargs)
        return PipelineDouble()

    code = main(
        [
            "--image", str(image_path),
            "--sensor", "IR",
            "--scene-model", str(model_paths["scene"]),
            "--decision-model", str(model_paths["decision"]),
            "--det-ir-model", str(model_paths["det-ir"]),
            "--det-sar-model", str(model_paths["det-sar"]),
            "--warmup", "2",
            "--repeat", "3",
            "--output-json", str(output_path),
        ],
        pipeline_builder=pipeline_builder,
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload == json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["warmup_runs"] == 2
    assert payload["measured_runs"] == 3
    assert payload["sensor_type"] == "IR"
    assert calls == [{
        "scene_model": model_paths["scene"],
        "decision_model": model_paths["decision"],
        "det_ir_model": model_paths["det-ir"],
        "det_sar_model": model_paths["det-sar"],
        "class_count": 4,
        "device_id": 0,
    }]
    assert PipelineDouble.closed is True
