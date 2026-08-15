"""Tests for the reproducible formal IR/SAR detector experiment entry points."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from detection.experiment import (
    DetectionExperimentError,
    collect_detection_metrics,
    evaluate_detector,
    export_detector_onnx,
    load_experiment_config,
    train_detector,
)


ROOT = Path(__file__).resolve().parents[1]


def write_sensor_view(tmp_path: Path, sensor: str, counts: dict[str, int]) -> Path:
    view = tmp_path / sensor.lower()
    view.mkdir()
    Image.fromarray(np.full((512, 640, 3), 80, dtype=np.uint8), mode="RGB").save(
        view / "reference.png"
    )
    for split, count in counts.items():
        (view / f"{split}.txt").write_text(
            "\n".join("reference.png" for _ in range(count))
            + "\n",
            encoding="utf-8",
        )
    dataset = view / "dataset.yaml"
    dataset.write_text(
        "train: train.txt\nval: val.txt\ntest: test.txt\nnames: {0: target}\n",
        encoding="utf-8",
    )
    return dataset


def write_identity_onnx(path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    tensor = onnx.TensorProto
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["images"], ["output0"])],
        "identity",
        [onnx.helper.make_tensor_value_info("images", tensor.FLOAT, [1, 3, 640, 640])],
        [onnx.helper.make_tensor_value_info("output0", tensor.FLOAT, [1, 3, 640, 640])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.save(model, path)


def test_ir_experiment_config_uses_canonical_sensor_view() -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / "det_ir_v1.yaml")

    assert config.model_id == "det_ir_v1"
    assert config.detector_id == "det_ir"
    assert config.sensor_type == "IR"
    assert config.dataset_version == "base_split_v1"
    assert config.data_path == ROOT / "artifacts" / "yolo_dataset" / "views" / "ir" / "dataset.yaml"
    assert config.native_image_size == (640, 512)
    assert config.model_input_size == 640
    assert config.onnx_simplify is False
    assert config.expected_split_counts == {"train": 380, "val": 77, "test": 83}


def test_config_rejects_detector_id_that_does_not_match_sensor(tmp_path: Path) -> None:
    source = (ROOT / "detection" / "configs" / "det_ir_v1.yaml").read_text(encoding="utf-8")
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(source.replace("detector_id: det_ir", "detector_id: det_sar"), encoding="utf-8")

    with pytest.raises(DetectionExperimentError, match="detector_id"):
        load_experiment_config(invalid)


@pytest.mark.parametrize(
    ("source_text", "message"),
    [
        ("dataset_version: base_split_v2", "dataset_version"),
        ("process_version: denoise", "process_version"),
    ],
)
def test_config_rejects_noncanonical_formal_detector_data(
    tmp_path: Path, source_text: str, message: str
) -> None:
    source = (ROOT / "detection" / "configs" / "det_ir_v1.yaml").read_text(encoding="utf-8")
    invalid = tmp_path / "invalid.yaml"
    original = "dataset_version: base_split_v1" if source_text.startswith("dataset") else "process_version: raw"
    invalid.write_text(source.replace(original, source_text), encoding="utf-8")

    with pytest.raises(DetectionExperimentError, match=message):
        load_experiment_config(invalid)


def test_collect_detection_metrics_serializes_mandatory_map50() -> None:
    metrics = SimpleNamespace(
        box=SimpleNamespace(mp=0.8, mr=0.7, map50=0.6, map=0.4),
        speed={"preprocess": 1.2, "inference": 3.4, "postprocess": 0.5},
    )

    report = collect_detection_metrics(metrics, split="test", model_id="det_ir_v1")

    assert report["split"] == "test"
    assert report["model_id"] == "det_ir_v1"
    assert report["metrics"] == {
        "precision": 0.8,
        "recall": 0.7,
        "map50": 0.6,
        "map50_95": 0.4,
    }
    assert json.dumps(report, allow_nan=False)


def test_train_detector_copies_best_weight_and_writes_metrics(tmp_path: Path) -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / "det_ir_v1.yaml")
    data_path = write_sensor_view(tmp_path, "IR", config.expected_split_counts)
    config = config.with_paths(
        data_path=data_path,
        output_root=tmp_path / "output",
        run_project=tmp_path / "runs",
    )

    class FakeYolo:
        def __init__(self, _model: str) -> None:
            pass

        def train(self, **kwargs: object) -> SimpleNamespace:
            assert kwargs["imgsz"] == 640
            save_dir = Path(str(kwargs["project"])) / str(kwargs["name"])
            weight = save_dir / "weights" / "best.pt"
            weight.parent.mkdir(parents=True)
            weight.write_bytes(b"formal-weight")
            return SimpleNamespace(
                save_dir=save_dir,
                results_dict={
                    "metrics/precision(B)": 0.8,
                    "metrics/recall(B)": 0.7,
                    "metrics/mAP50(B)": 0.66,
                    "metrics/mAP50-95(B)": 0.4,
                },
            )

    result = train_detector(config, yolo_factory=FakeYolo)

    assert result.weight_path.read_bytes() == b"formal-weight"
    report = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert report["model_id"] == "det_ir_v1"
    assert report["metrics"]["map50"] == pytest.approx(0.66)


def test_train_detector_refuses_to_silently_suffix_an_existing_run_name(tmp_path: Path) -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / "det_ir_v1.yaml")
    data_path = write_sensor_view(tmp_path, "IR", config.expected_split_counts)
    config = config.with_paths(
        data_path=data_path,
        output_root=tmp_path / "output",
        run_project=tmp_path / "runs",
    )
    (config.run_project / config.run_name).mkdir(parents=True)

    with pytest.raises(DetectionExperimentError, match="run directory already exists"):
        train_detector(config, yolo_factory=lambda _model: pytest.fail("YOLO must not start"))


def test_export_detector_onnx_requires_expected_output(tmp_path: Path) -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / "det_sar_v1.yaml")
    weight_path = tmp_path / "model.pt"
    weight_path.write_bytes(b"weight")
    config = config.with_paths(data_path=tmp_path / "dataset.yaml", output_root=tmp_path / "output")

    class FakeYolo:
        def __init__(self, _weight: str) -> None:
            pass

        def export(self, **_kwargs: object) -> str:
            return str(tmp_path / "unexpected.onnx")

    with pytest.raises(DetectionExperimentError, match="does not exist"):
        export_detector_onnx(config, weight_path=weight_path, yolo_factory=FakeYolo)


def test_evaluate_detector_writes_fixed_test_metrics(tmp_path: Path) -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / "det_sar_v1.yaml")
    data_path = write_sensor_view(tmp_path, "SAR", config.expected_split_counts)
    output_root = tmp_path / "output"
    weight_path = output_root / "model.pt"
    weight_path.parent.mkdir()
    weight_path.write_bytes(b"weight")
    config = config.with_paths(data_path=data_path, output_root=output_root)

    class FakeYolo:
        def __init__(self, _weight: str) -> None:
            pass

        def val(self, **kwargs: object) -> SimpleNamespace:
            assert kwargs["split"] == "test"
            assert kwargs["imgsz"] == 640
            return SimpleNamespace(
                box=SimpleNamespace(mp=0.75, mr=0.65, map50=0.55, map=0.35), speed={}
            )

    report_path = evaluate_detector(config, yolo_factory=FakeYolo)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["split"] == "test"
    assert report["metrics"]["map50"] == pytest.approx(0.55)


def test_export_detector_onnx_copies_returned_model(tmp_path: Path) -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / "det_sar_v1.yaml")
    weight_path = tmp_path / "model.pt"
    weight_path.write_bytes(b"weight")
    data_path = write_sensor_view(tmp_path, "SAR", config.expected_split_counts)
    config = config.with_paths(data_path=data_path, output_root=tmp_path / "output")
    exported = tmp_path / "exported.onnx"
    write_identity_onnx(exported)

    class FakeYolo:
        def __init__(self, _weight: str) -> None:
            pass

        def export(self, **kwargs: object) -> str:
            assert kwargs["format"] == "onnx"
            assert kwargs["opset"] == 13
            assert kwargs["imgsz"] == 640
            assert kwargs["simplify"] is False
            return str(exported)

    result = export_detector_onnx(config, weight_path=weight_path, yolo_factory=FakeYolo)

    assert result.onnx_path.read_bytes() == exported.read_bytes()


def test_export_detector_onnx_accepts_export_written_at_target_path(tmp_path: Path) -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / "det_ir_v1.yaml")
    weight_path = tmp_path / "model.pt"
    weight_path.write_bytes(b"weight")
    data_path = write_sensor_view(tmp_path, "IR", config.expected_split_counts)
    config = config.with_paths(data_path=data_path, output_root=tmp_path / "output")

    class FakeYolo:
        def __init__(self, _weight: str) -> None:
            pass

        def export(self, **_kwargs: object) -> str:
            config.onnx_path.parent.mkdir()
            write_identity_onnx(config.onnx_path)
            return str(config.onnx_path)

    result = export_detector_onnx(config, weight_path=weight_path, yolo_factory=FakeYolo)

    assert result.onnx_path.is_file()


def test_export_writes_formal_onnx_handoff_spec_and_fixed_reference(tmp_path: Path) -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / "det_ir_v1.yaml")
    data_path = write_sensor_view(tmp_path, "IR", config.expected_split_counts)
    weight_path = tmp_path / "model.pt"
    weight_path.write_bytes(b"weight")
    config = config.with_paths(data_path=data_path, output_root=tmp_path / "output")
    exported = tmp_path / "exported.onnx"
    write_identity_onnx(exported)

    class FakeYolo:
        def __init__(self, _weight: str) -> None:
            pass

        def export(self, **_kwargs: object) -> str:
            return str(exported)

    result = export_detector_onnx(config, weight_path=weight_path, yolo_factory=FakeYolo)

    spec = yaml.safe_load(result.spec_path.read_text(encoding="utf-8"))
    assert spec["model_id"] == "det_ir_v1"
    assert spec["sha256"]
    assert spec["inputs"] == [{"name": "images", "shape": [1, 3, 640, 640], "dtype": "float32"}]
    assert spec["outputs"] == [{"name": "output0", "shape": [1, 3, 640, 640], "dtype": "float32"}]
    assert spec["runtime_check"]["enabled"] is True
    assert np.load(result.reference_input_path, allow_pickle=False).shape == (1, 3, 640, 640)
    assert np.load(result.reference_output_path, allow_pickle=False).shape == (1, 3, 640, 640)


@pytest.mark.parametrize("module", ["detection.train", "detection.evaluate", "detection.export_onnx"])
def test_formal_detector_cli_help_is_available(module: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout.lower()
