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
        "det_ir_version": "det_ir_v1@1.0.0",
        "det_sar_version": "det_sar_v1@1.0.0",
        "class_count": 6,
        "device_id": 0,
    }]
    assert PipelineDouble.closed is True


def test_ascend_pipeline_cli_forwards_explicit_candidate_detector_versions(
    tmp_path: Path,
    capsys,
) -> None:
    from pipeline.controller import build_v1_demo_pipeline
    from tools.run_ascend_pipeline import main

    image_path = tmp_path / "ir_sample.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)
    model_paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det-ir", "det-sar")}
    for model in model_paths.values():
        model.write_bytes(b"om")
    calls: list[dict[str, object]] = []

    class PipelineDouble:
        def __init__(self) -> None:
            self._pipeline = build_v1_demo_pipeline(class_count=6)

        def run(self, *args, **kwargs):
            return self._pipeline.run(*args, **kwargs)

        def close(self) -> None:
            pass

    def pipeline_builder(**kwargs):
        calls.append(kwargs)
        return PipelineDouble()

    code = main(
        [
            "--image", str(image_path), "--sensor", "IR",
            "--scene-model", str(model_paths["scene"]),
            "--decision-model", str(model_paths["decision"]),
            "--det-ir-model", str(model_paths["det-ir"]),
            "--det-sar-model", str(model_paths["det-sar"]),
            "--det-ir-version", "det_ir_v1_inc_r2_round_1_candidate@1.0.0-candidate",
            "--det-sar-version", "det_sar_v1_inc_r2_round_1_candidate@1.0.0-candidate",
            "--class-count", "6",
        ],
        pipeline_builder=pipeline_builder,
    )

    assert code == 0
    capsys.readouterr()
    assert calls[0]["det_ir_version"] == "det_ir_v1_inc_r2_round_1_candidate@1.0.0-candidate"
    assert calls[0]["det_sar_version"] == "det_sar_v1_inc_r2_round_1_candidate@1.0.0-candidate"


def test_ascend_pipeline_cli_auto_sensor_forwards_the_sensor_model(tmp_path: Path, capsys) -> None:
    from pipeline.controller import build_v1_demo_pipeline
    from tools.run_ascend_pipeline import main

    image_path = tmp_path / "anonymous.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)
    model_paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det-ir", "det-sar", "sensor")}
    for model in model_paths.values():
        model.write_bytes(b"om")
    calls: list[dict[str, object]] = []

    class PipelineDouble:
        def __init__(self) -> None:
            self._pipeline = build_v1_demo_pipeline(class_count=4)

        def run(self, *args, **kwargs):
            return self._pipeline.run(*args, **kwargs)

        def close(self) -> None:
            pass

    def pipeline_builder(**kwargs):
        calls.append(kwargs)
        return PipelineDouble()

    code = main(
        [
            "--image", str(image_path), "--sensor", "AUTO",
            "--sensor-model", str(model_paths["sensor"]),
            "--scene-model", str(model_paths["scene"]),
            "--decision-model", str(model_paths["decision"]),
            "--det-ir-model", str(model_paths["det-ir"]),
            "--det-sar-model", str(model_paths["det-sar"]),
        ],
        pipeline_builder=pipeline_builder,
    )

    assert code == 0
    capsys.readouterr()
    assert calls[0]["sensor_model"] == model_paths["sensor"]
    assert calls[0]["sensor_version"] == "sensor_v1@1.0.0"


def test_ascend_pipeline_cli_rejects_auto_without_sensor_model(tmp_path: Path, capsys) -> None:
    from tools.run_ascend_pipeline import main

    image_path = tmp_path / "anonymous.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)

    assert main([
        "--image", str(image_path), "--sensor", "AUTO",
        "--scene-model", str(tmp_path / "scene.om"),
        "--decision-model", str(tmp_path / "decision.om"),
        "--det-ir-model", str(tmp_path / "det_ir.om"),
        "--det-sar-model", str(tmp_path / "det_sar.om"),
    ]) == 2
    assert "sensor=auto requires --sensor-model" in capsys.readouterr().out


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
        "det_ir_version": "det_ir_v1@1.0.0",
        "det_sar_version": "det_sar_v1@1.0.0",
        "class_count": 4,
        "device_id": 0,
    }]
    assert PipelineDouble.closed is True


def test_ascend_benchmark_cli_forwards_explicit_candidate_detector_versions(tmp_path: Path, capsys) -> None:
    from pipeline.controller import build_v1_demo_pipeline
    from tools.benchmark_ascend_pipeline import main

    image_path = tmp_path / "sar_sample.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)
    model_paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det-ir", "det-sar")}
    for model in model_paths.values():
        model.write_bytes(b"om")
    output_path = tmp_path / "benchmark.json"
    calls: list[dict[str, object]] = []

    class PipelineDouble:
        def __init__(self) -> None:
            self._pipeline = build_v1_demo_pipeline(class_count=6)

        def run(self, *args, **kwargs):
            return self._pipeline.run(*args, **kwargs)

        def close(self) -> None:
            pass

    def pipeline_builder(**kwargs):
        calls.append(kwargs)
        return PipelineDouble()

    code = main(
        [
            "--image", str(image_path), "--sensor", "SAR",
            "--scene-model", str(model_paths["scene"]),
            "--decision-model", str(model_paths["decision"]),
            "--det-ir-model", str(model_paths["det-ir"]),
            "--det-sar-model", str(model_paths["det-sar"]),
            "--det-ir-version", "det_ir_v1_inc_r2_round_1_candidate@1.0.0-candidate",
            "--det-sar-version", "det_sar_v1_inc_r2_round_1_candidate@1.0.0-candidate",
            "--class-count", "6", "--warmup", "0", "--repeat", "1",
            "--output-json", str(output_path),
        ],
        pipeline_builder=pipeline_builder,
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out)["sensor_type"] == "SAR"
    assert calls[0]["det_ir_version"] == "det_ir_v1_inc_r2_round_1_candidate@1.0.0-candidate"
    assert calls[0]["det_sar_version"] == "det_sar_v1_inc_r2_round_1_candidate@1.0.0-candidate"


def test_ascend_benchmark_cli_auto_sensor_records_unknown_input_and_forwards_model(tmp_path: Path, capsys) -> None:
    from pipeline.controller import build_v1_demo_pipeline
    from tools.benchmark_ascend_pipeline import main

    image_path = tmp_path / "anonymous.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)
    output_path = tmp_path / "benchmark.json"
    model_paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det-ir", "det-sar", "sensor")}
    for model in model_paths.values():
        model.write_bytes(b"om")
    calls: list[dict[str, object]] = []

    class PipelineDouble:
        def __init__(self) -> None:
            self._pipeline = build_v1_demo_pipeline(class_count=4)

        def run(self, *args, **kwargs):
            return self._pipeline.run(*args, **kwargs)

        def close(self) -> None:
            pass

    def pipeline_builder(**kwargs):
        calls.append(kwargs)
        return PipelineDouble()

    code = main(
        [
            "--image", str(image_path), "--sensor", "AUTO", "--sensor-model", str(model_paths["sensor"]),
            "--scene-model", str(model_paths["scene"]), "--decision-model", str(model_paths["decision"]),
            "--det-ir-model", str(model_paths["det-ir"]), "--det-sar-model", str(model_paths["det-sar"]),
            "--warmup", "0", "--repeat", "1", "--output-json", str(output_path),
        ],
        pipeline_builder=pipeline_builder,
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out)["sensor_type"] == "UNKNOWN"
    assert calls[0]["sensor_model"] == model_paths["sensor"]
