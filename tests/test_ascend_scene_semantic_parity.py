from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _write_manifest(root: Path) -> Path:
    images = root / "images"
    images.mkdir()
    rows = []
    for sensor, scene, value in (("IR", "air", 32), ("SAR", "sea", 224)):
        path = images / f"{sensor.lower()}_{scene}.png"
        Image.fromarray(np.full((12, 16), value, dtype=np.uint8)).save(path)
        rows.append(
            {
                "image_path": str(path.relative_to(root)).replace("\\", "/"),
                "split": "test",
                "scene_label": scene,
                "sensor_type": sensor,
                "process_version": "raw",
            }
        )
    manifest = root / "scene_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def test_scene_parity_bundle_is_deterministic_and_contains_no_raw_images(tmp_path: Path) -> None:
    from tools.build_ascend_scene_parity_bundle import build_scene_parity_bundle

    manifest = _write_manifest(tmp_path)
    model = tmp_path / "scene.onnx"
    model.write_bytes(b"onnx")
    output = tmp_path / "bundle.npz"
    metadata = tmp_path / "bundle.json"

    def infer(value: np.ndarray) -> np.ndarray:
        return np.asarray([[value.mean(), 0.0, 1.0, -1.0]], dtype=np.float32)

    report = build_scene_parity_bundle(
        manifest_path=manifest,
        model_path=model,
        output_path=output,
        metadata_path=metadata,
        per_group=1,
        infer=infer,
    )

    payload = np.load(output, allow_pickle=False)
    metadata_payload = json.loads(metadata.read_text(encoding="utf-8"))
    assert report["sample_count"] == 2
    assert payload["inputs"].shape == (2, 1, 1, 224, 224)
    assert payload["expected_logits"].shape == (2, 1, 4)
    assert metadata_payload["samples"][0]["image_path"].startswith("images/")
    assert all("image_bytes" not in item for item in metadata_payload["samples"])
    assert not any(path.suffix.lower() in {".png", ".jpg", ".jpeg"} for path in output.parent.iterdir())


def test_scene_semantic_parity_separates_strict_tensor_and_semantic_results(tmp_path: Path) -> None:
    from deployment.ascend.scene_parity import evaluate_scene_semantic_parity

    bundle = tmp_path / "bundle.npz"
    np.savez_compressed(
        bundle,
        inputs=np.zeros((2, 1, 1, 224, 224), dtype=np.float32),
        expected_logits=np.asarray(
            [[[0.1, 0.2, 3.0, -1.0]], [[2.0, 0.1, -1.0, 0.0]]], dtype=np.float32
        ),
    )
    actual = iter(
        (
            np.asarray([[0.1, 0.2, 2.99, -1.0]], dtype=np.float32),
            np.asarray([[2.0, 0.1, -1.0, 0.0]], dtype=np.float32),
        )
    )

    result = evaluate_scene_semantic_parity(
        bundle,
        run=lambda _value: next(actual),
        max_probability_delta=0.01,
    )

    assert result["acceptance_status"] == "PASS"
    assert result["strict_tensor_status"] == "FAIL"
    assert result["semantic_status"] == "PASS"
    assert result["summary"]["semantic_matches"] == 2


def test_scene_parity_accepts_stable_labels_with_a_visible_confidence_warning(tmp_path: Path) -> None:
    from deployment.ascend.scene_parity import evaluate_scene_semantic_parity

    bundle = tmp_path / "bundle.npz"
    np.savez_compressed(
        bundle,
        inputs=np.zeros((1, 1, 1, 224, 224), dtype=np.float32),
        expected_logits=np.asarray([[[0.0, 0.0, 3.0, 0.0]]], dtype=np.float32),
    )

    result = evaluate_scene_semantic_parity(
        bundle,
        run=lambda _value: np.asarray([[0.0, 0.0, 2.4, 0.0]], dtype=np.float32),
        max_probability_delta=0.01,
    )

    assert result["strict_tensor_status"] == "FAIL"
    assert result["semantic_status"] == "PASS"
    assert result["confidence_drift_status"] == "WARNING"
    assert result["acceptance_status"] == "PASS_WITH_WARNING"


def test_scene_parity_check_uses_the_ascend_session_and_writes_a_json_report(tmp_path: Path) -> None:
    from tools.check_ascend_scene_semantic_parity import check_scene_semantic_parity

    bundle = tmp_path / "bundle.npz"
    np.savez_compressed(
        bundle,
        inputs=np.zeros((1, 1, 1, 224, 224), dtype=np.float32),
        expected_logits=np.asarray([[[0.0, 0.0, 3.0, 0.0]]], dtype=np.float32),
    )
    model = tmp_path / "scene.om"
    model.write_bytes(b"om")
    report_path = tmp_path / "report.json"

    class FakeSession:
        def __init__(self, path: Path) -> None:
            assert path == model

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def run(self, value: np.ndarray) -> tuple[np.ndarray, ...]:
            assert value.shape == (1, 1, 224, 224)
            return (np.asarray([[0.0, 0.0, 2.999, 0.0]], dtype=np.float32),)

    report = check_scene_semantic_parity(
        model_path=model,
        bundle_path=bundle,
        output_path=report_path,
        session_factory=FakeSession,
    )

    assert report["acceptance_status"] == "PASS"
    assert json.loads(report_path.read_text(encoding="utf-8"))["semantic_status"] == "PASS"
