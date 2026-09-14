from __future__ import annotations

import json
import hashlib
from pathlib import Path

import yaml


def _model_paths(tmp_path: Path) -> dict[str, Path]:
    paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det-ir", "det-sar", "sensor")}
    for path in paths.values():
        path.write_bytes(b"om")
    return paths


def _acceptance_profile(tmp_path: Path, paths: dict[str, Path]) -> Path:
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    payload = {
        "schema_version": "xa_competition_acceptance_v1",
        "status": "candidate_pending_official_metrics",
        "runtime": {"sensor": "AUTO", "confidence_threshold": 0.25, "nms_threshold": 0.45, "sensor_minimum_confidence": 0.75, "ir_process_mode": "raw", "sar_process_mode": "raw"},
        "training_provenance": {
            "IR": {"base_model_id": "det_ir_opt_v1", "base_train_mode": "raw", "incremental_train_mode": "raw", "runtime_mode": "raw", "evidence": "legacy_inferred_raw"},
            "SAR": {"base_model_id": "det_sar_opt_v1", "base_train_mode": "denoise_light", "incremental_train_mode": "raw", "runtime_mode": "raw", "evidence": "legacy_inferred_raw"},
        },
        "models": {
            "sensor": {"version": "sensor_v1@1.0.0", "sha256": digest(paths["sensor"])},
            "scene": {"version": "scene_v1@1.0.0", "sha256": digest(paths["scene"])},
            "decision": {"version": "decision_v1@1.0.0", "sha256": digest(paths["decision"])},
            "det_ir": {"sha256": digest(paths["det-ir"])},
            "det_sar": {"sha256": digest(paths["det-sar"])},
        },
        "states": {
            "base": {"class_count": 4, "prediction_namespace": "base_predictions", "detectors": {"IR": "det_ir_opt_v1@1.0.0", "SAR": "det_sar_opt_v1@1.0.0"}},
            "incremental_candidate": {"class_count": 6, "prediction_namespace": "incremental_predictions", "detectors": {"IR": "det_ir_v1_inc_r2_round_1_candidate@1.0.0-candidate", "SAR": "det_sar_v1_inc_r2_round_1_candidate@1.0.0-candidate"}},
        },
        "submission_sets": {
            "base_model_base_test": {"state": "base", "output_directory": "基础模型-基础测试集推理结果"},
            "incremental_model_base_test": {"state": "incremental_candidate", "output_directory": "增量模型-基础测试集推理结果"},
            "incremental_model_incremental_test": {"state": "incremental_candidate", "output_directory": "增量模型-增量测试集推理结果"},
        },
    }
    path = tmp_path / "acceptance.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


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
                "--input-dir", str(input_dir), "--output-dir", str(tmp_path / "incremental_predictions"),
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


def test_submission_cli_forwards_explicit_old_detector_bindings(tmp_path: Path) -> None:
    from tools.run_ascend_submission import main

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "anonymous.png").write_bytes(b"image")
    paths = _model_paths(tmp_path)
    captured: dict[str, object] = {}

    class PipelineDouble:
        def close(self) -> None:
            pass

    def builder(**kwargs):
        captured.update(kwargs)
        return PipelineDouble()

    code = main(
        [
            "--input-dir", str(input_dir), "--output-dir", str(tmp_path / "labels"),
            "--sensor", "AUTO", "--sensor-model", str(paths["sensor"]),
            "--scene-model", str(paths["scene"]), "--decision-model", str(paths["decision"]),
            "--det-ir-model", str(paths["det-ir"]), "--det-sar-model", str(paths["det-sar"]),
            "--det-ir-old-model", str(paths["det-ir"]), "--det-sar-old-model", str(paths["det-sar"]),
            "--det-ir-old-version", "det_ir_opt_v1@1.0.0", "--det-sar-old-version", "det_sar_opt_v1@1.0.0",
            "--class-count", "6",
        ],
        pipeline_builder=builder,
        runner=lambda *_args, **_kwargs: {"processed_frames": 1, "end_to_end_fps": 1.0},
    )

    assert code == 0
    assert captured["det_ir_old_model"] == paths["det-ir"]
    assert captured["det_sar_old_model"] == paths["det-sar"]
    assert captured["det_ir_old_version"] == "det_ir_opt_v1@1.0.0"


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
            "--warmup", "10", "--repeat", "30", "--warmup-routes", "--output-json", str(output_path),
        ],
        pipeline_builder=lambda **_kwargs: PipelineDouble(),
        runner=runner,
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out) == json.loads(output_path.read_text(encoding="utf-8"))
    assert captured["warmup_runs"] == 10
    assert captured["measured_runs"] == 30
    assert captured["sensor_type"] == "AUTO"
    assert captured["warmup_routes"] is True
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["competition_fps_eligible"] is False
    assert payload["competition_fps_eligibility_reason"] == "acceptance_profile_required"


def test_full_benchmark_cli_marks_identity_bound_full_input_run_as_eligible(tmp_path: Path, capsys) -> None:
    from tools.benchmark_ascend_submission import main

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    for index in range(30):
        (input_dir / f"anonymous_{index:03d}.png").write_bytes(b"image")
    output_path = tmp_path / "benchmark.json"
    paths = _model_paths(tmp_path)
    profile = _acceptance_profile(tmp_path, paths)

    class PipelineDouble:
        def close(self) -> None:
            pass

    def runner(_pipeline, **_kwargs):
        return {
            "processed_frames": 30,
            "input_image_count": 30,
            "end_to_end_fps": 10.0,
            "competition_fps_eligible": True,
        }

    code = main(
        [
            "--input-dir", str(input_dir), "--output-dir", str(tmp_path / "incremental_predictions"),
            "--sensor", "AUTO", "--sensor-model", str(paths["sensor"]),
            "--scene-model", str(paths["scene"]), "--decision-model", str(paths["decision"]),
            "--det-ir-model", str(paths["det-ir"]), "--det-sar-model", str(paths["det-sar"]),
            "--acceptance-profile", str(profile), "--acceptance-state", "incremental_candidate",
            "--warmup", "10", "--repeat", "30", "--output-json", str(output_path),
        ],
        pipeline_builder=lambda **_kwargs: PipelineDouble(),
        runner=runner,
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["competition_fps_eligible"] is True
    assert payload["competition_fps_eligibility_reason"] == "identity_bound_full_input_pass"
    assert payload["acceptance"]["state"] == "incremental_candidate"


def test_submission_cli_forwards_explicit_route_warmup(tmp_path: Path, capsys) -> None:
    from tools.run_ascend_submission import main

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "anonymous.png").write_bytes(b"image")
    report_path = tmp_path / "report.json"
    paths = _model_paths(tmp_path)
    captured: dict[str, object] = {}

    class PipelineDouble:
        def close(self) -> None:
            pass

    def runner(_pipeline, **kwargs):
        captured.update(kwargs)
        return {"processed_frames": 1, "end_to_end_fps": 12.5}

    code = main(
        [
            "--input-dir", str(input_dir), "--output-dir", str(tmp_path / "labels"),
            "--sensor", "AUTO", "--sensor-model", str(paths["sensor"]),
            "--scene-model", str(paths["scene"]), "--decision-model", str(paths["decision"]),
            "--det-ir-model", str(paths["det-ir"]), "--det-sar-model", str(paths["det-sar"]),
            "--report-json", str(report_path), "--warmup-routes",
        ],
        pipeline_builder=lambda **_kwargs: PipelineDouble(),
        runner=runner,
    )

    assert code == 0
    assert captured["warmup_routes"] is True
    assert captured["flat_output"] is True


def test_full_benchmark_marks_repeated_input_as_development_only(tmp_path: Path) -> None:
    from deployment.submission import benchmark_submission

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "frame.png").write_bytes(b"image")

    class PipelineDouble:
        def run(self, _item):
            from common.contracts import DetectionResult

            return type("Result", (), {"detections": DetectionResult("frame", "trace", (), (), (), "xyxy_pixels", "det", 0.1), "timing": type("Timing", (), {"backend": "test", "model_versions": ("det",)})()})()

    def loader(path, sensor):
        from common.contracts import FrameMeta, ImageInput, SceneLabel, SensorType, Split
        import numpy as np

        return ImageInput(FrameMeta(path.stem, path, None, SensorType.IR, SceneLabel.UNKNOWN, Split.TEST, 1, 1, None, "raw"), np.zeros((1, 1), dtype=np.uint8))

    result = benchmark_submission(PipelineDouble(), input_root=input_dir, output_root=tmp_path / "output", sensor_type="IR", class_count=6, warmup_runs=0, measured_runs=2, image_loader=loader)

    assert result["input_image_count"] == 1
    assert result["input_reused"] is True
    assert result["competition_fps_eligible"] is False


def test_submission_cli_rejects_auto_without_sensor_model(tmp_path: Path, capsys) -> None:
    from tools.run_ascend_submission import main

    assert main([
        "--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "labels"), "--sensor", "AUTO",
        "--scene-model", str(tmp_path / "scene.om"), "--decision-model", str(tmp_path / "decision.om"),
        "--det-ir-model", str(tmp_path / "det_ir.om"), "--det-sar-model", str(tmp_path / "det_sar.om"),
    ]) == 2
    assert "sensor=auto requires --sensor-model" in capsys.readouterr().out


def test_submission_cli_profile_binds_runtime_and_writes_acceptance_evidence(tmp_path: Path, capsys) -> None:
    from tools.run_ascend_submission import main

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "anonymous.png").write_bytes(b"image")
    paths = _model_paths(tmp_path)
    report_path = tmp_path / "report.json"
    profile = _acceptance_profile(tmp_path, paths)

    class PipelineDouble:
        def close(self) -> None:
            pass

    def runner(_pipeline, **_kwargs):
        return {"processed_frames": 1, "input_image_count": 1, "end_to_end_fps": 10.0}

    code = main(
        [
            "--input-dir", str(input_dir), "--output-dir", str(tmp_path / "增量模型-基础测试集推理结果"),
            "--sensor", "AUTO", "--sensor-model", str(paths["sensor"]),
            "--scene-model", str(paths["scene"]), "--decision-model", str(paths["decision"]),
            "--det-ir-model", str(paths["det-ir"]), "--det-sar-model", str(paths["det-sar"]),
            "--acceptance-profile", str(profile), "--acceptance-state", "incremental_candidate",
            "--submission-set", "incremental_model_base_test",
            "--report-json", str(report_path),
        ],
        pipeline_builder=lambda **_kwargs: PipelineDouble(),
        runner=runner,
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["acceptance"]["state"] == "incremental_candidate"
    assert payload["acceptance"]["submission_set"] == "incremental_model_base_test"
    assert payload["acceptance"]["input_inventory"]["image_count"] == 1
    assert payload == json.loads(report_path.read_text(encoding="utf-8"))
