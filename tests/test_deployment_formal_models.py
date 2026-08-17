from __future__ import annotations

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC_IDS = {
    "scene_v1": "scene_v1_onnx",
    "decision_v1": "decision_v1_onnx",
    "det_ir_v1": "det_ir_v1_onnx",
    "det_sar_v1": "det_sar_v1_onnx",
}


@pytest.mark.parametrize(("spec_name", "registry_model_id"), SPEC_IDS.items())
def test_formal_deployment_specs_match_model_registry(
    spec_name: str,
    registry_model_id: str,
) -> None:
    from deployment.ascend.convert_atc import load_deployment_spec, validate_registry_alignment

    spec = load_deployment_spec(ROOT / "deployment" / "specs" / f"{spec_name}.yaml")

    assert spec.model_id == spec_name
    assert spec.registry_model_id == registry_model_id
    validate_registry_alignment(
        spec,
        registry_path=ROOT / "configs" / "model_registry.yaml",
    )


@pytest.mark.parametrize("spec_name", SPEC_IDS)
def test_formal_deployment_specs_are_static_single_input(spec_name: str) -> None:
    from deployment.ascend.convert_atc import load_deployment_spec

    spec = load_deployment_spec(ROOT / "deployment" / "specs" / f"{spec_name}.yaml")

    assert len(spec.inputs) == 1
    assert all(isinstance(value, int) and value > 0 for value in spec.inputs[0].shape)
    assert spec.inputs[0].dtype == "float32"
