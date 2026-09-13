"""Tests for the reproducible formal IR/SAR detector experiment entry points."""

from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

import detection.experiment as experiment
from detection.experiment import (
    DetectionExperimentError,
    _validate_frozen_sensor_view,
    _runtime_environment,
    collect_detection_metrics,
    evaluate_detector,
    export_detector_onnx,
    load_experiment_config,
    train_detector,
)


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_runtime_environment_uses_plain_json_yaml_strings() -> None:
    environment = _runtime_environment()

    assert all(type(value) is str and value for value in environment.values())


def write_frozen_sensor_view(tmp_path: Path) -> tuple[Path, Path, dict[int, str], Path]:
    root = tmp_path / "yolo_dataset"
    view = root / "views" / "ir"
    names = {0: "soldier", 1: "small_aircraft", 2: "warship", 3: "tank"}
    records: list[dict[str, str]] = []
    for split, filename in (("train", "ir_train.png"), ("val", "ir_val.png"), ("test", "ir_test.png")):
        image = root / "images" / split / filename
        label = root / "labels" / split / f"{Path(filename).stem}.txt"
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((512, 640, 3), 80, dtype=np.uint8), mode="RGB").save(image)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        records.append(
            {
                "filename": filename,
                "split": split,
                "group": "0",
                "sensor_type": "IR",
                "scene_label": "air",
                "image_sha256": _sha256(image),
                "label_sha256": _sha256(label),
            }
        )

    manifest = tmp_path / "base_split_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    view.mkdir(parents=True)
    for record in records:
        (view / f"{record['split']}.txt").write_text(
            f"./../../images/{record['split']}/{record['filename']}\n",
            encoding="utf-8",
        )
    dataset = view / "dataset.yaml"
    dataset.write_text(
        yaml.safe_dump(
            {"train": "train.txt", "val": "val.txt", "test": "test.txt", "names": names},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return dataset, manifest, names, root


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


@pytest.mark.parametrize(
    ("config_name", "model_id", "sensor_type", "expected_output"),
    [
        (
            "det_ir_opt_v1.yaml",
            "det_ir_opt_v1",
            "IR",
            "artifacts/models/detection/det_ir_opt_v1",
        ),
        (
            "det_sar_opt_v1.yaml",
            "det_sar_opt_v1",
            "SAR",
            "artifacts/models/detection/det_sar_opt_v1",
        ),
    ],
)
def test_optimized_base_export_configs_use_canonical_raw_runtime_views(
    config_name: str,
    model_id: str,
    sensor_type: str,
    expected_output: str,
) -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / config_name)

    assert config.model_id == model_id
    assert config.sensor_type == sensor_type
    assert config.process_version == "raw"
    assert config.data_path == (
        ROOT / "artifacts" / "yolo_dataset" / "views" / sensor_type.lower() / "dataset.yaml"
    )
    assert config.output_root == ROOT / expected_output
    assert config.onnx_opset == 13
    assert config.onnx_simplify is False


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


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        ("native_image_size: [640, 512]", "native_image_size: [641, 512]", "native_image_size"),
        ("model_input_size: 640", "model_input_size: 512", "model_input_size"),
        (
            "data_path: artifacts/yolo_dataset/views/ir/dataset.yaml",
            "data_path: artifacts/other/dataset.yaml",
            "data_path",
        ),
    ],
)
def test_config_rejects_unfrozen_formal_geometry_or_data_path(
    tmp_path: Path, original: str, replacement: str, message: str
) -> None:
    source = (ROOT / "detection" / "configs" / "det_ir_v1.yaml").read_text(encoding="utf-8")
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(source.replace(original, replacement), encoding="utf-8")

    with pytest.raises(DetectionExperimentError, match=message):
        load_experiment_config(invalid)


def test_frozen_sensor_view_rejects_same_count_wrong_test_member(tmp_path: Path) -> None:
    dataset, manifest, names, _root = write_frozen_sensor_view(tmp_path)
    (dataset.parent / "test.txt").write_text(
        "./../../images/test/not_in_manifest.png\n", encoding="utf-8"
    )

    with pytest.raises(DetectionExperimentError, match="test list does not match frozen manifest"):
        _validate_frozen_sensor_view(dataset, "IR", manifest, names)


def test_frozen_sensor_view_rejects_rewritten_image_bytes(tmp_path: Path) -> None:
    dataset, manifest, names, root = write_frozen_sensor_view(tmp_path)
    (root / "images" / "test" / "ir_test.png").write_bytes(b"tampered")

    with pytest.raises(DetectionExperimentError, match="image hash mismatch"):
        _validate_frozen_sensor_view(dataset, "IR", manifest, names)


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
            self.model = torch.nn.Identity()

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
    assert report["weight_sha256"] == hashlib.sha256(b"formal-weight").hexdigest()
    assert report["provenance"]["config_sha256"] == _sha256(config.source_path)
    assert report["provenance"]["base_split_manifest_sha256"] == _sha256(
        ROOT / "docs" / "base_split_manifest.csv"
    )
    assert set(report["provenance"]["environment"]) == {
        "python",
        "torch",
        "ultralytics",
        "opencv",
    }


def test_train_detector_decodes_train_val_but_never_test_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, manifest, _names, _root = write_frozen_sensor_view(
        tmp_path / "artifacts"
    )
    config = load_experiment_config(ROOT / "detection/configs/det_ir_v1.yaml")
    config = replace(
        config.with_paths(
            data_path=dataset,
            output_root=tmp_path / "output",
            run_project=tmp_path / "runs",
        ),
        expected_split_counts={"train": 1, "val": 1, "test": 1},
    )
    monkeypatch.setattr(experiment, "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(experiment, "_FROZEN_SPLIT_MANIFEST", manifest)
    original_open = experiment.Image.open
    decoded_splits: set[str] = set()

    def guarded_open(path: object, *args: object, **kwargs: object) -> object:
        image_path = Path(path)  # type: ignore[arg-type]
        if "test" in image_path.parts:
            pytest.fail(f"training decoded held-out test image: {image_path}")
        decoded_splits.update(set(image_path.parts) & {"train", "val"})
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(experiment.Image, "open", guarded_open)

    class FakeYolo:
        def __init__(self, _model: str) -> None:
            pass

        def train(self, **kwargs: object) -> SimpleNamespace:
            save_dir = Path(str(kwargs["project"])) / str(kwargs["name"])
            weight = save_dir / "weights/best.pt"
            weight.parent.mkdir(parents=True)
            weight.write_bytes(b"weight")
            return SimpleNamespace(
                save_dir=save_dir,
                results_dict={
                    "precision": 0.8,
                    "recall": 0.7,
                    "map50": 0.6,
                    "map50_95": 0.4,
                },
            )

    train_detector(config, yolo_factory=FakeYolo)

    assert decoded_splits == {"train", "val"}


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


def test_train_detector_rejects_unexpected_ultralytics_save_directory(tmp_path: Path) -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / "det_ir_v1.yaml")
    data_path = write_sensor_view(tmp_path, "IR", config.expected_split_counts)
    config = config.with_paths(
        data_path=data_path,
        output_root=tmp_path / "output",
        run_project=tmp_path / "runs",
    )

    class FakeYolo:
        def __init__(self, _model: str) -> None:
            self.model = torch.nn.Identity()

        def train(self, **kwargs: object) -> SimpleNamespace:
            save_dir = Path(str(kwargs["project"])) / f"{kwargs['name']}2"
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

    with pytest.raises(DetectionExperimentError, match="unexpected training save directory"):
        train_detector(config, yolo_factory=FakeYolo)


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
    config = config.with_paths(
        data_path=data_path,
        output_root=output_root,
        run_project=tmp_path / "runs",
    )

    class FakeYolo:
        def __init__(self, _weight: str) -> None:
            self.model = torch.nn.Identity()

        def val(self, **kwargs: object) -> SimpleNamespace:
            assert kwargs["split"] == "test"
            assert kwargs["imgsz"] == 640
            assert kwargs["project"] == str(config.run_project)
            assert kwargs["name"] == f"{config.run_name}_test"
            assert kwargs["exist_ok"] is False
            return SimpleNamespace(
                save_dir=Path(str(kwargs["project"])) / str(kwargs["name"]),
                box=SimpleNamespace(mp=0.75, mr=0.65, map50=0.55, map=0.35),
                speed={},
            )

    report_path = evaluate_detector(config, yolo_factory=FakeYolo)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["split"] == "test"
    assert report["metrics"]["map50"] == pytest.approx(0.55)
    assert report["weight_sha256"] == hashlib.sha256(b"weight").hexdigest()
    assert report["provenance"]["config_sha256"] == _sha256(config.source_path)


def test_evaluate_detector_rejects_unexpected_ultralytics_save_directory(tmp_path: Path) -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / "det_sar_v1.yaml")
    data_path = write_sensor_view(tmp_path, "SAR", config.expected_split_counts)
    output_root = tmp_path / "output"
    weight_path = output_root / "model.pt"
    weight_path.parent.mkdir()
    weight_path.write_bytes(b"weight")
    config = config.with_paths(
        data_path=data_path,
        output_root=output_root,
        run_project=tmp_path / "runs",
    )

    class FakeYolo:
        def __init__(self, _weight: str) -> None:
            self.model = torch.nn.Identity()

        def val(self, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                save_dir=Path(str(kwargs["project"])) / f"{kwargs['name']}2",
                box=SimpleNamespace(mp=0.75, mr=0.65, map50=0.55, map=0.35),
                speed={},
            )

    with pytest.raises(DetectionExperimentError, match="unexpected evaluation save directory"):
        evaluate_detector(config, yolo_factory=FakeYolo)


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
            self.model = torch.nn.Identity()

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
            self.model = torch.nn.Identity()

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
            self.model = torch.nn.Identity()

        def export(self, **_kwargs: object) -> str:
            return str(exported)

    result = export_detector_onnx(config, weight_path=weight_path, yolo_factory=FakeYolo)

    spec = yaml.safe_load(result.spec_path.read_text(encoding="utf-8"))
    assert spec["model_id"] == "det_ir_v1"
    assert spec["sha256"]
    assert spec["inputs"] == [{"name": "images", "shape": [1, 3, 640, 640], "dtype": "float32"}]
    assert spec["outputs"] == [{"name": "output0", "shape": [1, 3, 640, 640], "dtype": "float32"}]
    assert spec["runtime_check"]["enabled"] is True
    assert spec["runtime_check"]["reference_backend"] == "pytorch"
    assert spec["provenance"]["config_sha256"] == _sha256(config.source_path)
    assert np.load(result.reference_input_path, allow_pickle=False).shape == (1, 3, 640, 640)
    assert np.load(result.reference_output_path, allow_pickle=False).shape == (1, 3, 640, 640)


def test_export_detector_onnx_rejects_pytorch_onnx_output_mismatch(tmp_path: Path) -> None:
    config = load_experiment_config(ROOT / "detection" / "configs" / "det_ir_v1.yaml")
    data_path = write_sensor_view(tmp_path, "IR", config.expected_split_counts)
    weight_path = tmp_path / "model.pt"
    weight_path.write_bytes(b"weight")
    config = config.with_paths(data_path=data_path, output_root=tmp_path / "output")
    exported = tmp_path / "exported.onnx"
    write_identity_onnx(exported)

    class DoubleModel(torch.nn.Module):
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return value * 2

    class FakeYolo:
        def __init__(self, _weight: str) -> None:
            self.model = DoubleModel()

        def export(self, **_kwargs: object) -> str:
            return str(exported)

    with pytest.raises(DetectionExperimentError, match="PyTorch and ONNX outputs differ"):
        export_detector_onnx(config, weight_path=weight_path, yolo_factory=FakeYolo)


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
