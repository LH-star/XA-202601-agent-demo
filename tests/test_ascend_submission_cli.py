from __future__ import annotations

import json
from pathlib import Path


def _model_paths(tmp_path: Path) -> dict[str, Path]:
    paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det-ir", "det-sar", "sensor")}
    for path in paths.values():
        path.write_bytes(b"om")
    return paths


def test_submission_cli_forwards_auto_models_writes_report_and_closes(tmp_path: Path, capsys) -> None:
    from tools.run_ascend_submission import main

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "anonymous.png").write_bytes(b"image")
    report_path = tmp_path / "report.json"
    paths = _model_paths(tmp_path)
    calls: list[dict[str, object]] = []

    class PipelineDouble:
        closed = False

        def close(self) -> None:
            type(self).closed = True

    def pipeline_builder(**kwargs):
        calls.append(kwargs)
        return PipelineDouble()

    def runner(_pipeline, **kwargs):
        assert kwargs["sensor_type"] == "AUTO"
        assert kwargs["class_count"] == 6
        return {"processed_frames": 1, "end_to_end_fps": 12.5}

    code = main(
        [
            "--input-dir", str(input_dir), "--output-dir", str(tmp_path / "labels"),
            "--sensor", "AUTO", "--sensor-model", str(paths["sensor"]),
            "--scene-model", str(paths["scene"]), "--decision-model", str(paths["decision"]),
            "--det-ir-model", str(paths["det-ir"]), "--det-sar-model", str(paths["det-sar"]),
            "--class-count", "6", "--report-json", str(report_path),
        ],
        pipeline_builder=pipeline_builder,
        runner=runner,
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out) == json.loads(report_path.read_text(encoding="utf-8"))
    assert calls[0]["sensor_model"] == paths["sensor"]
    assert calls[0]["det_ir_version"] == "det_ir_v1@1.0.0"
    assert PipelineDouble.closed is True


def test_full_benchmark_cli_forwards_iterations_and_marks_auto_input(tmp_path: Path, capsys) -> None:
    from tools.benchmark_ascend_submission import main

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "anonymous.png").write_bytes(b"image")
    output_path = tmp_path / "benchmark.json"
    paths = _model_paths(tmp_path)
    captured: dict[str, object] = {}

    class PipelineDouble:
        def close(self) -> None:
            pass

    def runner(_pipeline, **kwargs):
        captured.update(kwargs)
        return {"processed_frames": 30, "end_to_end_fps": 10.0, "competition_fps_eligible": True}

    code = main(
        [
            "--input-dir", str(input_dir), "--output-dir", str(tmp_path / "labels"),
            "--sensor", "AUTO", "--sensor-model", str(paths["sensor"]),
            "--scene-model", str(paths["scene"]), "--decision-model", str(paths["decision"]),
            "--det-ir-model", str(paths["det-ir"]), "--det-sar-model", str(paths["det-sar"]),
            "--warmup", "10", "--repeat", "30", "--output-json", str(output_path),
        ],
        pipeline_builder=lambda **_kwargs: PipelineDouble(),
        runner=runner,
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out) == json.loads(output_path.read_text(encoding="utf-8"))
    assert captured["warmup_runs"] == 10
    assert captured["measured_runs"] == 30
    assert captured["sensor_type"] == "AUTO"


def test_submission_cli_rejects_auto_without_sensor_model(tmp_path: Path, capsys) -> None:
    from tools.run_ascend_submission import main

    assert main([
        "--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "labels"), "--sensor", "AUTO",
        "--scene-model", str(tmp_path / "scene.om"), "--decision-model", str(tmp_path / "decision.om"),
        "--det-ir-model", str(tmp_path / "det_ir.om"), "--det-sar-model", str(tmp_path / "det_sar.om"),
    ]) == 2
    assert "sensor=auto requires --sensor-model" in capsys.readouterr().out
