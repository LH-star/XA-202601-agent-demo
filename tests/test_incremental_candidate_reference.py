"""Real-image provenance checks for six-class incremental detector candidates."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from detection.preprocessing import letterbox_bgr_to_rgb_chw_float32


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_identity_onnx(path: Path) -> None:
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


def _write_model_spec(path: Path) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "runtime_check": {
                    "input": "artifacts/models/incremental/round_1/ir/reference_input.npy",
                    "output": "artifacts/models/incremental/round_1/ir/reference_output.npy",
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def test_build_reference_uses_canonical_real_image_preprocessing_and_records_provenance(
    tmp_path: Path,
) -> None:
    from tools.build_incremental_candidate_reference import build_candidate_reference

    image_path = tmp_path / "ir_r2_inc_sea_000001.png"
    pixels = np.zeros((512, 640), dtype=np.uint8)
    pixels[0, 0] = 11
    pixels[100, 100] = 231
    Image.fromarray(pixels, mode="L").save(image_path)
    checkpoint_path = tmp_path / "candidate_round_1.pt"
    checkpoint_path.write_bytes(b"candidate")
    onnx_path = tmp_path / "model.onnx"
    _write_identity_onnx(onnx_path)
    spec_path = tmp_path / "model_spec.yaml"
    _write_model_spec(spec_path)

    class FakeYolo:
        def __init__(self, _checkpoint: str) -> None:
            self.model = torch.nn.Identity()

    result = build_candidate_reference(
        sensor_type="IR",
        image_path=image_path,
        checkpoint_path=checkpoint_path,
        onnx_path=onnx_path,
        model_spec_path=spec_path,
        output_dir=tmp_path / "output",
        class_names=("soldier", "small_aircraft", "warship", "tank", "patrol_boat", "armored_vehicle"),
        yolo_factory=FakeYolo,
    )

    expected_input = letterbox_bgr_to_rgb_chw_float32(pixels, 640)
    np.testing.assert_array_equal(np.load(result.input_path, allow_pickle=False), expected_input)
    np.testing.assert_array_equal(np.load(result.output_path, allow_pickle=False), expected_input)
    assert result.metadata["source_image_sha256"] == _sha256(image_path)
    assert result.metadata["checkpoint_sha256"] == _sha256(checkpoint_path)
    assert result.metadata["onnx_sha256"] == _sha256(onnx_path)
    assert result.metadata["sensor_type"] == "IR"
    assert result.metadata["class_names"][-2:] == ["patrol_boat", "armored_vehicle"]
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert spec["reference_source"] == str(image_path)
    assert spec["reference_source_sha256"] == _sha256(image_path)


def test_build_reference_rejects_sensor_filename_mismatch(tmp_path: Path) -> None:
    from tools.build_incremental_candidate_reference import CandidateReferenceError, build_candidate_reference

    image_path = tmp_path / "sar_r2_inc_sea_000001.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8), mode="L").save(image_path)

    with pytest.raises(CandidateReferenceError, match="does not match sensor"):
        build_candidate_reference(
            sensor_type="IR",
            image_path=image_path,
            checkpoint_path=tmp_path / "candidate_round_1.pt",
            onnx_path=tmp_path / "model.onnx",
            model_spec_path=tmp_path / "model_spec.yaml",
            output_dir=tmp_path / "output",
            class_names=("soldier",),
        )


def test_build_reference_matches_formal_grayscale_loader_for_rgba_sar(tmp_path: Path) -> None:
    from tools.build_incremental_candidate_reference import build_candidate_reference

    image_path = tmp_path / "sar_r2_inc_forest_000001.png"
    rgba = np.zeros((512, 640, 4), dtype=np.uint8)
    rgba[:, :, 0] = 50
    rgba[:, :, 1] = 100
    rgba[:, :, 2] = 200
    rgba[:, :, 3] = 20
    Image.fromarray(rgba, mode="RGBA").save(image_path)
    checkpoint_path = tmp_path / "candidate_round_1.pt"
    checkpoint_path.write_bytes(b"candidate")
    onnx_path = tmp_path / "model.onnx"
    _write_identity_onnx(onnx_path)
    spec_path = tmp_path / "model_spec.yaml"
    _write_model_spec(spec_path)

    class FakeYolo:
        def __init__(self, _checkpoint: str) -> None:
            self.model = torch.nn.Identity()

    result = build_candidate_reference(
        sensor_type="SAR",
        image_path=image_path,
        checkpoint_path=checkpoint_path,
        onnx_path=onnx_path,
        model_spec_path=spec_path,
        output_dir=tmp_path / "output",
        class_names=("soldier",),
        yolo_factory=FakeYolo,
    )

    with Image.open(image_path) as image:
        expected_source = np.asarray(image.convert("L"))
    np.testing.assert_array_equal(
        np.load(result.input_path, allow_pickle=False),
        letterbox_bgr_to_rgb_chw_float32(expected_source, 640),
    )
