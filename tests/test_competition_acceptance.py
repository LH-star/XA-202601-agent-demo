from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _profile(path: Path, *, sar_mode: str = "raw") -> Path:
    payload = {
        "schema_version": "xa_competition_acceptance_v1",
        "status": "candidate_pending_official_metrics",
        "runtime": {
            "sensor": "AUTO",
            "confidence_threshold": 0.25,
            "nms_threshold": 0.45,
            "sensor_minimum_confidence": 0.75,
            "ir_process_mode": "raw",
            "sar_process_mode": sar_mode,
        },
        "training_provenance": {
            "IR": {
                "base_model_id": "det_ir_opt_v1",
                "base_train_mode": "raw",
                "incremental_train_mode": "raw",
                "runtime_mode": "raw",
                "evidence": "legacy_inferred_raw",
            },
            "SAR": {
                "base_model_id": "det_sar_opt_v1",
                "base_train_mode": "denoise_light",
                "incremental_train_mode": "raw",
                "runtime_mode": "raw",
                "evidence": "legacy_inferred_raw",
            },
        },
        "states": {
            "base": {
                "class_count": 4,
                "prediction_namespace": "base_predictions",
                "detectors": {
                    "IR": {"version": "det_ir_opt_v1@1.0.0"},
                    "SAR": {"version": "det_sar_opt_v1@1.0.0"},
                },
            },
            "incremental_candidate": {
                "class_count": 6,
                "prediction_namespace": "incremental_predictions",
                "detectors": {
                    "IR": {"version": "det_ir_v1_inc_r2_round_1_candidate@1.0.0-candidate"},
                    "SAR": {"version": "det_sar_v1_inc_r2_round_1_candidate@1.0.0-candidate"},
                },
            },
        },
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_acceptance_profile_accepts_raw_candidate_runtime_for_optimized_sar_base(tmp_path: Path) -> None:
    from deployment.acceptance import load_acceptance_profile

    profile = load_acceptance_profile(_profile(tmp_path / "profile.yaml", sar_mode="raw"))

    assert profile.runtime["sar_process_mode"] == "raw"


def test_acceptance_profile_rejects_runtime_mode_that_conflicts_with_candidate_provenance(tmp_path: Path) -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile

    with pytest.raises(AcceptanceError, match="training_provenance.SAR.runtime_mode"):
        load_acceptance_profile(_profile(tmp_path / "profile.yaml", sar_mode="denoise_light"))


def test_acceptance_profile_rejects_overlapping_prediction_namespaces(tmp_path: Path) -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile

    path = _profile(tmp_path / "profile.yaml")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["states"]["incremental_candidate"]["prediction_namespace"] = "base_predictions"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(AcceptanceError, match="prediction namespaces must be distinct"):
        load_acceptance_profile(path)


def test_acceptance_manifest_binds_input_inventory_and_model_hashes(tmp_path: Path) -> None:
    from deployment.acceptance import build_acceptance_manifest, load_acceptance_profile, validate_acceptance_runtime

    profile_path = _profile(tmp_path / "profile.yaml")
    profile = load_acceptance_profile(profile_path)
    models = {name: tmp_path / f"{name}.om" for name in ("sensor", "scene", "decision", "det_ir", "det_sar")}
    for name, model_path in models.items():
        model_path.write_bytes(name.encode("ascii"))
    runtime = {
        "sensor": "AUTO",
        "class_count": 6,
        "confidence_threshold": 0.25,
        "nms_threshold": 0.45,
        "sensor_minimum_confidence": 0.75,
        "ir_process_mode": "raw",
        "sar_process_mode": "raw",
        "models": {name: {"path": models[name], "version": version} for name, version in {
            "sensor": "sensor_v1@1.0.0", "scene": "scene_v1@1.0.0", "decision": "decision_v1@1.0.0",
            "det_ir": "det_ir_v1_inc_r2_round_1_candidate@1.0.0-candidate",
            "det_sar": "det_sar_v1_inc_r2_round_1_candidate@1.0.0-candidate",
        }.items()},
    }
    profile = profile.with_model_hashes({name: _sha256(path) for name, path in models.items()})
    validate_acceptance_runtime(profile, "incremental_candidate", runtime)
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "frame_0001.png").write_bytes(b"one")
    manifest = build_acceptance_manifest(
        profile,
        "incremental_candidate",
        runtime,
        input_root=input_dir,
        output_root=tmp_path / "incremental_predictions",
        measured_runs=1,
        input_image_count=1,
    )

    assert manifest["profile_sha256"] == profile.sha256
    assert manifest["state"] == "incremental_candidate"
    assert manifest["input_inventory"]["image_count"] == 1
    assert manifest["models"]["det_sar"]["sha256"] == _sha256(models["det_sar"])


def test_acceptance_manifest_rejects_an_output_root_outside_the_state_namespace(tmp_path: Path) -> None:
    from deployment.acceptance import AcceptanceError, build_acceptance_manifest, load_acceptance_profile

    profile = load_acceptance_profile(_profile(tmp_path / "profile.yaml"))
    models = {name: tmp_path / f"{name}.om" for name in ("sensor", "scene", "decision", "det_ir", "det_sar")}
    for model_path in models.values():
        model_path.write_bytes(b"om")
    runtime = {
        "sensor": "AUTO", "class_count": 6, "confidence_threshold": 0.25,
        "nms_threshold": 0.45, "sensor_minimum_confidence": 0.75,
        "ir_process_mode": "raw", "sar_process_mode": "raw",
        "models": {
            "sensor": {"path": models["sensor"], "version": "sensor_v1@1.0.0"},
            "scene": {"path": models["scene"], "version": "scene_v1@1.0.0"},
            "decision": {"path": models["decision"], "version": "decision_v1@1.0.0"},
            "det_ir": {"path": models["det_ir"], "version": "det_ir_v1_inc_r2_round_1_candidate@1.0.0-candidate"},
            "det_sar": {"path": models["det_sar"], "version": "det_sar_v1_inc_r2_round_1_candidate@1.0.0-candidate"},
        },
    }
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "frame.png").write_bytes(b"image")

    with pytest.raises(AcceptanceError, match="prediction_namespace"):
        build_acceptance_manifest(
            profile,
            "incremental_candidate",
            runtime,
            input_root=input_dir,
            output_root=tmp_path / "wrong_namespace",
            measured_runs=1,
            input_image_count=1,
        )


def test_acceptance_profile_binds_detector_hashes_and_class_count_per_state(tmp_path: Path) -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile, validate_acceptance_runtime

    profile_path = _profile(tmp_path / "profile.yaml")
    payload = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    models = {name: tmp_path / f"{name}.om" for name in ("sensor", "scene", "decision", "det_ir", "det_sar")}
    for name, model_path in models.items():
        model_path.write_bytes(name.encode("ascii"))
    payload["states"]["base"]["detectors"]["IR"]["sha256"] = _sha256(models["det_ir"])
    payload["states"]["base"]["detectors"]["SAR"]["sha256"] = _sha256(models["det_sar"])
    profile_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    profile = load_acceptance_profile(profile_path)
    runtime = {
        "sensor": "AUTO",
        "class_count": 6,
        "confidence_threshold": 0.25,
        "nms_threshold": 0.45,
        "sensor_minimum_confidence": 0.75,
        "ir_process_mode": "raw",
        "sar_process_mode": "raw",
        "models": {name: {"path": models[name], "version": "unused"} for name in models},
    }

    with pytest.raises(AcceptanceError, match="runtime.class_count"):
        validate_acceptance_runtime(profile, "base", runtime)


def test_sensor_aware_preprocessor_changes_sar_pixels_without_changing_meta(tmp_path: Path) -> None:
    import numpy as np

    from common.contracts import FrameMeta, ImageInput, SceneLabel, SensorType, Split
    from pipeline.preprocessing import SensorAwarePreprocessor

    image = np.array([[0, 255, 0], [255, 0, 255], [0, 255, 0]], dtype=np.uint8)
    item = ImageInput(
        FrameMeta("frame", tmp_path / "frame.png", None, SensorType.SAR, SceneLabel.UNKNOWN, Split.TEST, 3, 3, None, "raw"),
        image,
    )

    processed = SensorAwarePreprocessor(sar_mode="denoise_light").process(item, ("raw",))

    assert processed.meta == item.meta
    assert processed.image.shape == item.image.shape
    assert not np.array_equal(processed.image, item.image)


def test_committed_acceptance_profile_separates_base_and_candidate_detector_identities() -> None:
    from deployment.acceptance import load_acceptance_profile

    profile = load_acceptance_profile(REPOSITORY_ROOT / "configs" / "competition_acceptance_v1.yaml")

    assert profile.states["base"]["class_count"] == 4
    assert profile.states["incremental_candidate"]["class_count"] == 6
    assert profile.states["base"]["prediction_namespace"] != profile.states["incremental_candidate"]["prediction_namespace"]
    assert profile.states["base"]["detectors"]["IR"]["sha256"] != profile.states["incremental_candidate"]["detectors"]["IR"]["sha256"]


def test_run2_acceptance_profile_binds_the_verified_optimized_candidate_models() -> None:
    from deployment.acceptance import load_acceptance_profile

    profile = load_acceptance_profile(REPOSITORY_ROOT / "configs" / "competition_acceptance_v2.yaml")
    candidate = profile.states["incremental_candidate"]["detectors"]

    assert candidate["IR"] == {
        "version": "det_ir_opt_v1_inc_r2_round_1_candidate@1.0.0-candidate",
        "sha256": "1d5cbcc366b799eeb55659f89d420b85986805428c1cf7cfdf9e2b9c73872d44",
    }
    assert candidate["SAR"] == {
        "version": "det_sar_opt_v1_inc_r2_round_1_candidate@1.0.0-candidate",
        "sha256": "d36912b07f3e6bd8923ac9a91ed45aee79e77ed27fb68c2dcc2647bdab5856a4",
    }


def test_score_sprint_acceptance_profile_binds_the_selected_board_candidate_models() -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile, validate_acceptance_profile

    profile = load_acceptance_profile(REPOSITORY_ROOT / "configs" / "competition_acceptance_v3.yaml")
    candidate = profile.states["incremental_candidate"]["detectors"]

    assert profile.payload["status"] == "candidate_pending_official_metrics"
    assert profile.runtime["ir_process_mode"] == "raw"
    assert profile.runtime["sar_process_mode"] == "raw"
    assert profile.states["base"]["detectors"] == {
        "IR": {
            "version": "det_ir_opt_v1@1.0.0",
            "sha256": "552c1d5c13986d2d77fa494c2f8b545d9d39b3f15b78c3ac75ab20eed08ce18a",
        },
        "SAR": {
            "version": "det_sar_opt_v1@1.0.0",
            "sha256": "444be179ce0fb636aabce19a8369d3b5e4287c1f296d9e21bd7dcb60b880c0be",
        },
    }
    assert candidate["IR"] == {
        "version": "det_ir_opt_v1_inc_r2_round_1_score_sprint_c2_candidate@1.0.0-candidate",
        "sha256": "2d831613d3f1f2c2d59a9813065ad813437050cf392d187eb08543ac864842b8",
    }
    assert candidate["SAR"] == {
        "version": "det_sar_opt_v1_inc_r2_round_1_score_sprint_c0_candidate@1.0.0-candidate",
        "sha256": "6cc2aff750e6e589f370018901407a666c17e006f8e20afbbbc6be3bfb810152",
    }
    validate_acceptance_profile(profile)
    with pytest.raises(AcceptanceError, match="candidate_pending_official_metrics.*final"):
        validate_acceptance_profile(profile, require_final_freeze=True)


def test_v4_profile_declares_class_partition_fusion_and_requires_seven_models() -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile, validate_acceptance_runtime

    profile = load_acceptance_profile(REPOSITORY_ROOT / "configs" / "competition_acceptance_v4.yaml")
    fusion = profile.states["incremental_candidate"]["fusion"]
    assert fusion == {"mode": "class_partition_v1", "old_classes": [0, 1, 2, 3], "new_classes": [4, 5], "old_state": "base"}

    runtime = {
        "sensor": "AUTO",
        "class_count": 6,
        "confidence_threshold": 0.25,
        "nms_threshold": 0.45,
        "sensor_minimum_confidence": 0.75,
        "ir_process_mode": "raw",
        "sar_process_mode": "raw",
        "models": {name: {"path": "missing", "version": "unknown"} for name in ("sensor", "scene", "decision", "det_ir", "det_sar")},
    }
    with pytest.raises(AcceptanceError, match="det_ir_old"):
        validate_acceptance_runtime(profile, "incremental_candidate", runtime)


def test_profile_requires_base_detector_identity_to_match_provenance(tmp_path: Path) -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile, validate_acceptance_profile

    path = _profile(tmp_path / "profile.yaml")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["states"]["base"]["detectors"]["IR"]["version"] = "det_ir_v1@1.0.0"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    profile = load_acceptance_profile(path)

    with pytest.raises(AcceptanceError, match="base_model_id.*det_ir_v1"):
        validate_acceptance_profile(profile)


def test_runtime_validation_rejects_pending_profile_with_mismatched_base_identity(tmp_path: Path) -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile, validate_acceptance_runtime

    path = _profile(tmp_path / "profile.yaml")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["states"]["base"]["detectors"]["IR"]["version"] = "det_ir_v1@1.0.0"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    profile = load_acceptance_profile(path)

    with pytest.raises(AcceptanceError, match="base_model_id.*det_ir_v1"):
        validate_acceptance_runtime(profile, "incremental_candidate", {})


def test_profile_rejects_cross_sensor_base_identity_even_when_version_matches(tmp_path: Path) -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile, validate_acceptance_profile

    path = _profile(tmp_path / "profile.yaml")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["training_provenance"]["IR"]["base_model_id"] = "det_sar_v1"
    payload["states"]["base"]["detectors"]["IR"]["version"] = "det_sar_v1@1.0.0"
    payload["states"]["base"]["detectors"]["SAR"]["version"] = "det_sar_opt_v1@1.0.0"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    profile = load_acceptance_profile(path)

    with pytest.raises(AcceptanceError, match="role|sensor|IR"):
        validate_acceptance_profile(profile)


def test_profile_accepts_verified_base_identity_but_pending_profile_cannot_be_final_frozen(tmp_path: Path) -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile, validate_acceptance_profile

    path = _profile(tmp_path / "profile.yaml")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["states"]["base"]["detectors"]["IR"]["version"] = "det_ir_opt_v1@1.0.0"
    payload["states"]["base"]["detectors"]["SAR"]["version"] = "det_sar_opt_v1@1.0.0"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    profile = load_acceptance_profile(path)

    validate_acceptance_profile(profile)
    with pytest.raises(AcceptanceError, match="candidate_pending_official_metrics.*final"):
        validate_acceptance_profile(profile, require_final_freeze=True)


def test_submission_ready_profile_can_be_packaged_before_organizer_scoring(tmp_path: Path) -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile, validate_acceptance_profile

    path = _profile(tmp_path / "profile.yaml")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["status"] = "submission_ready_pending_official_scoring"
    payload["states"]["base"]["detectors"]["IR"]["version"] = "det_ir_opt_v1@1.0.0"
    payload["states"]["base"]["detectors"]["SAR"]["version"] = "det_sar_opt_v1@1.0.0"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    profile = load_acceptance_profile(path)

    validate_acceptance_profile(profile, require_submission_ready=True)
    with pytest.raises(AcceptanceError, match="submission_ready_pending_official_scoring.*final"):
        validate_acceptance_profile(profile, require_final_freeze=True)


def test_profile_rejects_noncanonical_state_class_count(tmp_path: Path) -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile

    path = _profile(tmp_path / "profile.yaml")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["states"]["base"]["class_count"] = 5
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(AcceptanceError, match="states.base.class_count.*4"):
        load_acceptance_profile(path)


def test_committed_run2_profile_remains_pending_and_rejects_final_freeze() -> None:
    from deployment.acceptance import AcceptanceError, load_acceptance_profile, validate_acceptance_profile

    profile = load_acceptance_profile(REPOSITORY_ROOT / "configs" / "competition_acceptance_v2.yaml")

    assert profile.payload["status"] == "candidate_pending_official_metrics"
    with pytest.raises(AcceptanceError, match="base_model_id.*det_ir_v1"):
        validate_acceptance_profile(profile, require_final_freeze=True)


def test_run2_profile_declares_three_official_prediction_sets() -> None:
    from deployment.acceptance import load_acceptance_profile

    profile = load_acceptance_profile(REPOSITORY_ROOT / "configs" / "competition_acceptance_v2.yaml")

    assert profile.submission_sets == {
        "base_model_base_test": {
            "state": "base",
            "output_directory": "基础模型-基础测试集推理结果",
        },
        "incremental_model_base_test": {
            "state": "incremental_candidate",
            "output_directory": "增量模型-基础测试集推理结果",
        },
        "incremental_model_incremental_test": {
            "state": "incremental_candidate",
            "output_directory": "增量模型-增量测试集推理结果",
        },
    }


def test_c0_submission_profile_binds_board_verified_models_and_required_result_roles() -> None:
    from deployment.acceptance import load_acceptance_profile, validate_acceptance_profile

    profile = load_acceptance_profile(REPOSITORY_ROOT / "configs" / "competition_acceptance_c0_50_submission.yaml")

    assert profile.payload["status"] == "submission_ready_pending_official_scoring"
    assert profile.states["incremental_candidate"]["detectors"] == {
        "IR": {
            "version": "det_ir_c0_50_selected_candidate@1.0.0-candidate",
            "sha256": "c7244257f4c0fffef193f948a3effd0c3e323c1ee00b2cab9a139207cb435d6c",
        },
        "SAR": {
            "version": "det_sar_c0_50_selected_candidate@1.0.0-candidate",
            "sha256": "907ee145293e4c8e2173ea87afe39bab858ee320c9490bbce2facabb3cd95c38",
        },
    }
    assert set(profile.submission_sets) == {
        "base_model_base_test",
        "incremental_model_base_test",
        "incremental_model_incremental_test",
    }
    validate_acceptance_profile(profile, require_submission_ready=True)
