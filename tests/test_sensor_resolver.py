from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common.contracts import FrameMeta, ImageInput, SceneLabel, SensorType, Split


def make_unknown_item(filename: str = "anonymous_frame.png") -> ImageInput:
    return ImageInput(
        meta=FrameMeta(
            frame_id="anonymous-frame-1",
            image_path=Path(filename),
            label_path=None,
            sensor_type=SensorType.UNKNOWN,
            scene_label=SceneLabel.UNKNOWN,
            split=Split.TEST,
            width=8,
            height=6,
            sha256=None,
            process_version="raw",
        ),
        image=np.full((6, 8), 17, dtype=np.uint8),
    )


def test_logit_sensor_resolver_uses_pixels_not_filename() -> None:
    from scene_understanding.sensor_resolver import LogitSensorResolver

    observed: list[np.ndarray] = []

    def predict_logits(image: np.ndarray) -> np.ndarray:
        observed.append(image.copy())
        return np.asarray([[0.0, 3.0]], dtype=np.float32)

    result = LogitSensorResolver(
        predict_logits,
        model_version="sensor_v1@1.0.0",
    ).resolve(make_unknown_item("ir_definitely_not_a_sensor_hint.png"), trace_id="sensor-trace")

    assert len(observed) == 1
    assert np.array_equal(observed[0], np.full((6, 8), 17, dtype=np.uint8))
    assert result.frame_id == "anonymous-frame-1"
    assert result.trace_id == "sensor-trace"
    assert result.sensor_type is SensorType.SAR
    assert result.sensor_confidence == pytest.approx(0.952574, abs=1e-6)
    assert result.model_version == "sensor_v1@1.0.0"
    assert result.warnings == ()


def test_logit_sensor_resolver_marks_low_confidence_without_fallback() -> None:
    from scene_understanding.sensor_resolver import LogitSensorResolver

    result = LogitSensorResolver(
        lambda _image: np.asarray([[0.0, 0.1]], dtype=np.float32),
        model_version="sensor_v1@1.0.0",
        minimum_confidence=0.75,
    ).resolve(make_unknown_item(), trace_id="sensor-trace")

    assert result.sensor_type is SensorType.SAR
    assert result.warnings == ("sensor_low_confidence",)


def test_logit_sensor_resolver_rejects_non_binary_or_non_finite_logits() -> None:
    from common.errors import RecoverableModelError
    from scene_understanding.sensor_resolver import LogitSensorResolver

    resolver = LogitSensorResolver(
        lambda _image: np.asarray([[0.0, np.nan]], dtype=np.float32),
        model_version="sensor_v1@1.0.0",
    )

    with pytest.raises(RecoverableModelError, match="sensor_logits_invalid"):
        resolver.resolve(make_unknown_item(), trace_id="sensor-trace")


def test_onnx_sensor_resolver_returns_a_typed_pixel_prediction(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    import torch

    from dataclasses import replace
    from scene_understanding.export_sensor_onnx import export_formal_sensor_onnx
    from scene_understanding.sensor_experiment import load_sensor_config
    from scene_understanding.sensor_model import build_sensor_model
    from scene_understanding.sensor_onnx_adapter import OnnxSensorResolver

    root = Path(__file__).resolve().parents[1]
    config = replace(
        load_sensor_config(root / "scene_understanding" / "configs" / "sensor_v1.yaml"),
        output_root=tmp_path / "sensor_v1",
    )
    config.output_root.mkdir()
    torch.save(build_sensor_model().state_dict(), config.weight_path)
    export_formal_sensor_onnx(config)

    result = OnnxSensorResolver(config.onnx_path, model_version="sensor_v1@1.0.0").resolve(
        make_unknown_item(),
        trace_id="sensor-onnx-trace",
    )

    assert result.frame_id == "anonymous-frame-1"
    assert result.trace_id == "sensor-onnx-trace"
    assert result.sensor_type in {SensorType.IR, SensorType.SAR}
    assert 0.0 <= result.sensor_confidence <= 1.0
