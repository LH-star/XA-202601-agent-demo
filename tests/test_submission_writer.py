from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from types import MappingProxyType

import numpy as np
import pytest

from common.contracts import DetectionResult, FrameMeta, ImageInput, SceneLabel, SensorType, Split


def _detection(*, boxes=((64.0, 51.2, 192.0, 153.6),), scores=(0.9,), labels=(2,)) -> DetectionResult:
    return DetectionResult(
        frame_id="frame",
        trace_id="trace",
        boxes=boxes,
        scores=scores,
        labels=labels,
        coordinate_format="xyxy_pixels",
        model_version="detector@1",
        inference_time_ms=1.0,
    )


def test_render_yolo_predictions_uses_normalized_xywh_and_confidence() -> None:
    from deployment.submission import render_yolo_predictions

    lines = render_yolo_predictions(_detection(), width=640, height=512, class_count=6)

    assert lines == "2 0.200000 0.200000 0.200000 0.200000 0.900000\n"


def test_render_yolo_predictions_rejects_label_outside_active_class_space() -> None:
    from deployment.submission import SubmissionError, render_yolo_predictions

    with pytest.raises(SubmissionError, match="outside class_count"):
        render_yolo_predictions(_detection(labels=(6,)), width=640, height=512, class_count=6)


def test_write_submission_label_preserves_relative_name_and_writes_empty_file(tmp_path: Path) -> None:
    from deployment.submission import write_submission_label

    output = write_submission_label(
        output_root=tmp_path / "results",
        relative_image_path=Path("nested") / "anonymous.png",
        detection=_detection(boxes=(), scores=(), labels=()),
        width=640,
        height=512,
        class_count=6,
    )

    assert output == tmp_path / "results" / "nested" / "anonymous.txt"
    assert output.read_text(encoding="utf-8") == ""


def _image_input(path: Path) -> ImageInput:
    return ImageInput(
        meta=FrameMeta(
            frame_id=path.stem,
            image_path=path,
            label_path=None,
            sensor_type=SensorType.UNKNOWN,
            scene_label=SceneLabel.UNKNOWN,
            split=Split.TEST,
            width=640,
            height=512,
            sha256=None,
            process_version="raw",
        ),
        image=np.zeros((512, 640), dtype=np.uint8),
    )


def test_run_submission_measures_loading_pipeline_and_result_write(tmp_path: Path) -> None:
    from deployment.submission import run_submission

    input_root = tmp_path / "input"
    input_root.mkdir()
    for name in ("first.png", "second.jpg"):
        (input_root / name).write_bytes(b"image")
    loaded: list[Path] = []

    def loader(path: Path, sensor: str) -> ImageInput:
        assert sensor == "AUTO"
        loaded.append(path)
        return _image_input(path)

    class PipelineDouble:
        def run(self, item: ImageInput):
            return SimpleNamespace(
                detections=_detection(),
                timing=SimpleNamespace(backend="ascend310b4_acl", model_versions=("scene@1", "detector@1")),
            )

    report = run_submission(
        PipelineDouble(),
        input_root=input_root,
        output_root=tmp_path / "output",
        sensor_type="AUTO",
        class_count=6,
        image_loader=loader,
    )

    assert loaded == [input_root / "first.png", input_root / "second.jpg"]
    assert (tmp_path / "output" / "first.txt").is_file()
    assert (tmp_path / "output" / "second.txt").is_file()
    assert report["processed_frames"] == 2
    assert report["measurement_scope"] == "full_disk_to_result_file"
    assert report["included_stages"] == ["image_decode", "pipeline", "yolo_result_write"]
    assert report["competition_fps_eligible"] is True
    assert report["input_reused"] is False
    assert report["benchmark_kind"] == "directory_full_pass"
    assert report["end_to_end_fps"] > 0.0


def test_full_submission_benchmark_reloads_images_and_marks_warmup_unmeasured(tmp_path: Path) -> None:
    from deployment.submission import benchmark_submission

    input_root = tmp_path / "input"
    input_root.mkdir()
    (input_root / "frame.png").write_bytes(b"image")
    calls: list[Path] = []

    def loader(path: Path, _sensor: str) -> ImageInput:
        calls.append(path)
        return _image_input(path)

    class PipelineDouble:
        def run(self, item: ImageInput):
            return SimpleNamespace(
                detections=_detection(),
                timing=SimpleNamespace(backend="ascend310b4_acl", model_versions=("scene@1", "detector@1")),
            )

    report = benchmark_submission(
        PipelineDouble(),
        input_root=input_root,
        output_root=tmp_path / "benchmark-output",
        sensor_type="AUTO",
        class_count=6,
        image_loader=loader,
        warmup_runs=1,
        measured_runs=3,
    )

    assert len(calls) == 4
    assert report["warmup_runs"] == 1
    assert report["measured_runs"] == 3
    assert report["competition_fps_eligible"] is False
    assert report["input_reused"] is True
    assert report["benchmark_kind"] == "repeated_input_development_benchmark"
    assert report["unique_processed_frames"] == 1
    assert report["full_input_pass"] is False
    assert report["processed_frames"] == 3


def test_full_submission_benchmark_marks_partial_input_as_development_only(tmp_path: Path) -> None:
    from deployment.submission import benchmark_submission

    input_root = tmp_path / "input"
    input_root.mkdir()
    (input_root / "first.png").write_bytes(b"first")
    (input_root / "second.png").write_bytes(b"second")

    class PipelineDouble:
        def run(self, item: ImageInput):
            return SimpleNamespace(
                detections=_detection(),
                timing=SimpleNamespace(backend="ascend310b4_acl", model_versions=("detector@1",)),
            )

    report = benchmark_submission(
        PipelineDouble(),
        input_root=input_root,
        output_root=tmp_path / "benchmark-output",
        sensor_type="IR",
        class_count=6,
        image_loader=lambda path, _sensor: _image_input(path),
        warmup_runs=0,
        measured_runs=1,
    )

    assert report["processed_frames"] == 1
    assert report["unique_processed_frames"] == 1
    assert report["input_reused"] is False
    assert report["full_input_pass"] is False
    assert report["competition_fps_eligible"] is False
    assert report["benchmark_kind"] == "partial_input_development_benchmark"


def test_full_submission_benchmark_summarizes_pipeline_stage_times(tmp_path: Path) -> None:
    from deployment.submission import benchmark_submission

    input_root = tmp_path / "input"
    input_root.mkdir()
    (input_root / "first.png").write_bytes(b"first")
    (input_root / "second.png").write_bytes(b"second")
    run_count = 0

    class PipelineDouble:
        def run(self, _item: ImageInput):
            nonlocal run_count
            run_count += 1
            return SimpleNamespace(
                detections=_detection(),
                timing=SimpleNamespace(
                    backend="ascend310b4_acl",
                    model_versions=("detector@1",),
                    stage_times_ms=MappingProxyType(
                        {"sensor": float(run_count), "detection": float(run_count * 10)}
                    ),
                ),
            )

    report = benchmark_submission(
        PipelineDouble(),
        input_root=input_root,
        output_root=tmp_path / "benchmark-output",
        sensor_type="AUTO",
        class_count=6,
        image_loader=lambda path, _sensor: _image_input(path),
        warmup_runs=0,
        measured_runs=2,
    )

    assert report["stage_latency_ms"] == {
        "detection": {"count": 2, "mean": 15.0, "p50": 15.0, "p95": 19.5, "max": 20.0},
        "sensor": {"count": 2, "mean": 1.5, "p50": 1.5, "p95": 1.95, "max": 2.0},
    }


def test_full_submission_benchmark_prewarms_auto_routes_before_repeated_measurement(tmp_path: Path) -> None:
    from deployment.submission import benchmark_submission

    input_root = tmp_path / "input"
    input_root.mkdir()
    (input_root / "frame.png").write_bytes(b"image")
    loaded_sensors: list[str] = []

    def loader(path: Path, sensor: str) -> ImageInput:
        loaded_sensors.append(sensor)
        item = _image_input(path)
        resolved_sensor = SensorType.UNKNOWN if sensor == "AUTO" else SensorType(sensor)
        return ImageInput(meta=replace(item.meta, sensor_type=resolved_sensor), image=item.image)

    class PipelineDouble:
        def run(self, item: ImageInput):
            detector = "det_ir" if item.meta.sensor_type is SensorType.IR else "det_sar"
            return SimpleNamespace(
                detections=_detection(),
                resolved_detector_id=detector,
                timing=SimpleNamespace(backend="ascend310b4_acl", model_versions=("detector@1",)),
            )

    report = benchmark_submission(
        PipelineDouble(),
        input_root=input_root,
        output_root=tmp_path / "benchmark-output",
        sensor_type="AUTO",
        class_count=6,
        image_loader=loader,
        warmup_routes=True,
        warmup_runs=1,
        measured_runs=2,
    )

    assert loaded_sensors == ["IR", "SAR", "AUTO", "AUTO", "AUTO"]
    assert report["warmup"]["resolved_detector_ids"] == ["det_ir", "det_sar"]
    assert report["detector_model_load_excluded"] is True


def test_run_submission_warms_each_auto_route_before_the_timed_pass(tmp_path: Path) -> None:
    from deployment.submission import run_submission

    input_root = tmp_path / "input"
    input_root.mkdir()
    (input_root / "frame.png").write_bytes(b"image")
    loaded_sensors: list[str] = []

    def loader(path: Path, sensor: str) -> ImageInput:
        loaded_sensors.append(sensor)
        item = _image_input(path)
        resolved_sensor = SensorType.UNKNOWN if sensor == "AUTO" else SensorType(sensor)
        return ImageInput(meta=replace(item.meta, sensor_type=resolved_sensor), image=item.image)

    class PipelineDouble:
        def run(self, item: ImageInput):
            detector = "det_ir" if item.meta.sensor_type is SensorType.IR else "det_sar"
            return SimpleNamespace(
                detections=_detection(),
                resolved_detector_id=detector,
                timing=SimpleNamespace(backend="ascend310b4_acl", model_versions=("detector@1",)),
            )

    report = run_submission(
        PipelineDouble(),
        input_root=input_root,
        output_root=tmp_path / "output",
        sensor_type="AUTO",
        class_count=6,
        image_loader=loader,
        warmup_routes=True,
    )

    assert loaded_sensors == ["IR", "SAR", "AUTO"]
    assert report["warmup"]["requested_routes"] == ["IR", "SAR"]
    assert report["warmup"]["resolved_detector_ids"] == ["det_ir", "det_sar"]
    assert report["detector_model_load_excluded"] is True


def test_official_submission_flattens_result_names_and_rejects_stem_collisions(tmp_path: Path) -> None:
    from deployment.submission import SubmissionError, run_submission

    input_root = tmp_path / "input"
    (input_root / "first").mkdir(parents=True)
    (input_root / "second").mkdir()
    (input_root / "first" / "frame.png").write_bytes(b"first")
    (input_root / "second" / "frame.png").write_bytes(b"second")

    class PipelineDouble:
        def run(self, _item: ImageInput):
            return SimpleNamespace(
                detections=_detection(),
                timing=SimpleNamespace(backend="ascend310b4_acl", model_versions=("detector@1",)),
            )

    with pytest.raises(SubmissionError, match="duplicate image stems"):
        run_submission(
            PipelineDouble(),
            input_root=input_root,
            output_root=tmp_path / "output",
            sensor_type="IR",
            class_count=6,
            flat_output=True,
            image_loader=lambda path, _sensor: _image_input(path),
        )
