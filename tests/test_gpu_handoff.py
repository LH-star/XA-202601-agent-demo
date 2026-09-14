from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import stat
import warnings
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest
import yaml


_ENVIRONMENT = {
    "python": "3.11.9",
    "torch": "2.5.1+cu124",
    "ultralytics": "8.4.120",
    "cuda_available": True,
    "cuda_runtime": "12.4",
    "gpu_name": "NVIDIA Test GPU",
    "platform": "Windows-11",
}


def _write_registry(path: Path, ir_digest: str, sar_digest: str) -> Path:
    models = []
    for model_id, digest in (("det_ir_v1", ir_digest), ("det_sar_v1", sar_digest)):
        models.append(
            {
                "model_id": model_id,
                "version": "1.0.0",
                "owner": "student_4",
                "module": "detection",
                "backend": "pytorch",
                "artifact_path": f"artifacts/models/detection/{model_id}/model.pt",
                "dataset_version": "base_split_v1",
                "reproduce_command": "python -m detection.evaluate",
                "sha256": digest,
            }
        )
    path.write_text(
        yaml.safe_dump({"registry_version": "1.0", "models": models}),
        encoding="utf-8",
    )
    return path


def _write_incremental_source(tmp_path: Path) -> tuple[Path, Path, Path]:
    source = tmp_path / "round_1"
    base_digests = {
        "ir": sha256(b"base-ir").hexdigest(),
        "sar": sha256(b"base-sar").hexdigest(),
    }
    for sensor, model_id in (("ir", "det_ir_v1"), ("sar", "det_sar_v1")):
        directory = source / sensor
        directory.mkdir(parents=True)
        candidate = directory / "candidate_round_1.pt"
        candidate.write_bytes(f"candidate-{sensor}".encode())
        metadata = {
            "experiment": f"official_incremental_round_1_{sensor}",
            "method": "kd_lwf",
            "seed": 20260705,
            "data_version": "datasets_r2_inc_train",
            "base_model_version": model_id,
            "base_model_sha256": base_digests[sensor],
            "candidate_model_version": f"{model_id}_inc_r2_round_1",
            "checkpoint_sha256": sha256(candidate.read_bytes()).hexdigest(),
            "training_time_ms": 1000.0,
            "total_iterations": 2,
            "convergence_log": [
                {"epoch": 1, "detection": 1.0, "kd": 0.25, "total": 1.25}
            ],
            "backend": "ultralytics",
            "official_eligible": True,
            "promotable": False,
            "distillation_backend": "ultralytics_feature_distillation",
            "kd_step_count": 2,
            "old_class_output_distillation": "old_class_bernoulli_kl_v1",
            "teacher_foreground_threshold": 0.25,
            "old_class_output_steps": 2,
            "old_class_output_positive_steps": 1,
            "teacher_device": "cuda:0",
            "student_device": "cuda:0",
            "validation_split": {
                "strategy": "stratified_holdout_v1",
                "fraction": 0.2,
                "seed": 20260705,
                "train_images": 80 if sensor == "ir" else 32,
                "val_images": 20 if sensor == "ir" else 8,
                "train_class_ids": [2, 3, 4, 5],
                "val_class_ids": [2, 3, 4, 5],
                "train_list_sha256": "a" * 64,
                "val_list_sha256": "b" * 64,
            },
            "config_snapshot": {
                "official_round": {
                    "stage": "incremental_round_1",
                    "sensor_type": sensor.upper(),
                }
            },
        }
        (directory / "training_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
    commands = tmp_path / "gpu_commands.txt"
    commands.write_text("python -m incremental.train_incremental ...\n", encoding="utf-8")
    registry = _write_registry(
        tmp_path / "registry.yaml",
        base_digests["ir"],
        base_digests["sar"],
    )
    return source, commands, registry


def _write_decision_source(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "decision_run"
    candidate = source / "decision_v2_candidate"
    candidate.mkdir(parents=True)
    (source / "plan.json").write_text('{"seed": 20260705}', encoding="utf-8")
    (source / "run_report.json").write_text('{"ok": true}', encoding="utf-8")
    (source / "validation_comparison.json").write_text(
        '{"candidate": "decision_v2_candidate"}',
        encoding="utf-8",
    )
    (source / "validation_comparison.csv").write_text(
        "candidate,score\ndecision_v2_candidate,0.8\n",
        encoding="utf-8",
    )
    (candidate / "model.pth").write_bytes(b"decision-v2")
    commands = tmp_path / "decision_commands.txt"
    commands.write_text("python -m decision.train_policy ...\n", encoding="utf-8")
    return source, commands


def test_incremental_handoff_round_trip_preserves_weights_and_metadata(
    tmp_path: Path,
) -> None:
    from tools.gpu_handoff import pack_gpu_handoff, verify_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    archive = pack_gpu_handoff(
        profile="incremental_round_1",
        source_root=source,
        commands_path=commands,
        output_path=tmp_path / "transfer" / "round_1.zip",
        environment=_ENVIRONMENT,
        registry_path=registry,
        created_at_utc="2026-08-23T12:00:00+00:00",
    )

    imported = verify_gpu_handoff(
        archive_path=archive,
        output_root=tmp_path / "imports",
        registry_path=registry,
    )

    assert (imported / "payload" / "ir" / "candidate_round_1.pt").read_bytes() == b"candidate-ir"
    assert (imported / "payload" / "sar" / "candidate_round_1.pt").read_bytes() == b"candidate-sar"
    report = json.loads((imported / "verification_report.json").read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["profile"] == "incremental_round_1"
    assert report["bundle_id"] == imported.name


@pytest.mark.parametrize("field,value", [
    ("old_class_output_distillation", None),
    ("old_class_output_positive_steps", 0),
    ("old_class_output_positive_steps", 3),
    ("teacher_foreground_threshold", 0.01),
])
def test_pack_rejects_missing_or_invalid_old_output_evidence(tmp_path, field, value):
    from tools.gpu_handoff import GPUHandoffError, pack_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    path = source / "ir" / "training_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata[field] = value
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(GPUHandoffError, match="old.class|foreground"):
        pack_gpu_handoff(profile="incremental_round_1", source_root=source,
                         commands_path=commands, output_path=tmp_path / "blocked.zip",
                         environment=_ENVIRONMENT, registry_path=registry)
    assert not (tmp_path / "blocked.zip").exists()


@pytest.mark.parametrize(
    "validation_split",
    (
        None,
        {
            "strategy": "stratified_holdout_v1",
            "fraction": 0.25,
            "seed": 20260705,
            "train_images": 80,
            "val_images": 20,
            "train_class_ids": [2, 3, 4, 5],
            "val_class_ids": [2, 3, 4, 5],
            "train_list_sha256": "a" * 64,
            "val_list_sha256": "b" * 64,
        },
    ),
)
def test_pack_rejects_missing_or_changed_independent_validation_evidence(
    tmp_path: Path,
    validation_split: dict | None,
) -> None:
    from tools.gpu_handoff import GPUHandoffError, pack_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    path = source / "ir" / "training_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if validation_split is None:
        metadata.pop("validation_split")
    else:
        metadata["validation_split"] = validation_split
    path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(GPUHandoffError, match="validation"):
        pack_gpu_handoff(
            profile="incremental_round_1",
            source_root=source,
            commands_path=commands,
            output_path=tmp_path / "blocked-validation.zip",
            environment=_ENVIRONMENT,
            registry_path=registry,
        )


def test_pack_accepts_declared_incremental_preprocessing_metadata(tmp_path: Path) -> None:
    from tools.gpu_handoff import pack_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    for sensor, base_mode in (("ir", "raw"), ("sar", "denoise_light")):
        path = source / sensor / "training_metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["preprocessing"] = {
            "base_train_mode": base_mode,
            "incremental_train_mode": "raw",
            "runtime_mode": "raw",
            "evidence": "declared",
        }
        path.write_text(json.dumps(metadata), encoding="utf-8")

    archive = pack_gpu_handoff(
        profile="incremental_round_1",
        source_root=source,
        commands_path=commands,
        output_path=tmp_path / "declared-preprocessing.zip",
        environment=_ENVIRONMENT,
        registry_path=registry,
    )

    assert archive.is_file()


def test_decision_handoff_round_trip_preserves_candidate_and_reports(
    tmp_path: Path,
) -> None:
    from tools.gpu_handoff import pack_gpu_handoff, verify_gpu_handoff

    source, commands = _write_decision_source(tmp_path)
    archive = pack_gpu_handoff(
        profile="decision_v2",
        source_root=source,
        commands_path=commands,
        output_path=tmp_path / "decision.zip",
        environment=_ENVIRONMENT,
        registry_path=tmp_path / "unused-registry.yaml",
    )

    imported = verify_gpu_handoff(
        archive_path=archive,
        output_root=tmp_path / "imports",
        registry_path=tmp_path / "unused-registry.yaml",
    )

    assert (
        imported / "payload" / "decision_v2" / "decision_v2_candidate" / "model.pth"
    ).read_bytes() == b"decision-v2"
    assert (imported / "payload" / "decision_v2" / "run_report.json").is_file()


def test_verify_rejects_decision_model_summary_mismatch(tmp_path: Path) -> None:
    from tools.gpu_handoff import GPUHandoffError, pack_gpu_handoff, verify_gpu_handoff

    source, commands = _write_decision_source(tmp_path)
    original = pack_gpu_handoff(
        profile="decision_v2",
        source_root=source,
        commands_path=commands,
        output_path=tmp_path / "original-decision.zip",
        environment=_ENVIRONMENT,
        registry_path=tmp_path / "unused-registry.yaml",
    )
    tampered = tmp_path / "tampered-decision.zip"
    with ZipFile(original, "r") as source_zip, ZipFile(tampered, "w") as target_zip:
        for info in source_zip.infolist():
            content = source_zip.read(info.filename)
            if info.filename == "handoff_manifest.json":
                manifest = json.loads(content)
                manifest["models"][0]["candidate_sha256"] = "0" * 64
                content = json.dumps(manifest, allow_nan=False).encode("utf-8")
            target_zip.writestr(info.filename, content)

    with pytest.raises(GPUHandoffError, match="decision model summary"):
        verify_gpu_handoff(
            archive_path=tampered,
            output_root=tmp_path / "imports",
            registry_path=tmp_path / "unused-registry.yaml",
        )


def test_pack_requires_a_cuda_environment(tmp_path: Path) -> None:
    from tools.gpu_handoff import GPUHandoffError, pack_gpu_handoff

    source, commands = _write_decision_source(tmp_path)
    environment = {**_ENVIRONMENT, "cuda_available": False}
    with pytest.raises(GPUHandoffError, match="CUDA-capable"):
        pack_gpu_handoff(
            profile="decision_v2",
            source_root=source,
            commands_path=commands,
            output_path=tmp_path / "decision.zip",
            environment=environment,
            registry_path=tmp_path / "unused-registry.yaml",
        )


def test_incremental_handoff_accepts_registered_optimized_base_versions(
    tmp_path: Path,
) -> None:
    """A stronger immutable base may seed R2 training without replacing det_*_v1."""
    from tools.gpu_handoff import pack_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    registry_payload = yaml.safe_load(registry.read_text(encoding="utf-8"))
    optimized = {
        "ir": ("det_ir_opt_v1", sha256(b"optimized-base-ir").hexdigest()),
        "sar": ("det_sar_opt_v1", sha256(b"optimized-base-sar").hexdigest()),
    }
    for sensor, (model_id, digest) in optimized.items():
        registry_payload["models"].append(
            {
                "model_id": model_id,
                "version": "1.0.0",
                "owner": "student_4",
                "module": "detection",
                "backend": "pytorch",
                "artifact_path": f"artifacts/models/detection_candidates/{model_id}/model.pt",
                "dataset_version": "base_split_v1",
                "reproduce_command": "python -m detection.evaluate",
                "sha256": digest,
            }
        )
        metadata_path = source / sensor / "training_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["base_model_version"] = model_id
        metadata["base_model_sha256"] = digest
        metadata["candidate_model_version"] = f"{model_id}_inc_r2_round_1"
        metadata["image_process_mode"] = "raw" if sensor == "ir" else "denoise_light"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    registry.write_text(yaml.safe_dump(registry_payload), encoding="utf-8")

    archive = pack_gpu_handoff(
        profile="incremental_round_1",
        source_root=source,
        commands_path=commands,
        output_path=tmp_path / "optimized-base-round-1.zip",
        environment=_ENVIRONMENT,
        registry_path=registry,
    )

    assert archive.is_file()


def test_incremental_handoff_accepts_legacy_optimized_sar_base_with_inferred_raw_warning(
    tmp_path: Path,
) -> None:
    """A legacy R2 handoff remains auditable when its process mode was not recorded."""
    from tools.gpu_handoff import pack_gpu_handoff, verify_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    registry_payload = yaml.safe_load(registry.read_text(encoding="utf-8"))
    optimized_sar_digest = sha256(b"optimized-base-sar").hexdigest()
    registry_payload["models"].append(
        {
            "model_id": "det_sar_opt_v1",
            "version": "1.0.0",
            "owner": "student_4",
            "module": "detection",
            "backend": "pytorch",
            "artifact_path": "artifacts/models/detection_candidates/det_sar_opt_v1/model.pt",
            "dataset_version": "base_split_v1",
            "reproduce_command": "python -m detection.evaluate",
            "sha256": optimized_sar_digest,
        }
    )
    metadata_path = source / "sar" / "training_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["base_model_version"] = "det_sar_opt_v1"
    metadata["base_model_sha256"] = optimized_sar_digest
    metadata["candidate_model_version"] = "det_sar_opt_v1_inc_r2_round_1"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    registry.write_text(yaml.safe_dump(registry_payload), encoding="utf-8")

    archive = pack_gpu_handoff(
        profile="incremental_round_1",
        source_root=source,
        commands_path=commands,
        output_path=tmp_path / "optimized-sar-without-evidence.zip",
        environment=_ENVIRONMENT,
        registry_path=registry,
    )
    imported = verify_gpu_handoff(
        archive_path=archive,
        output_root=tmp_path / "imports",
        registry_path=registry,
    )

    report = json.loads((imported / "verification_report.json").read_text(encoding="utf-8"))
    assert report["warnings"] == ["legacy_preprocess_mode_missing"]


def test_verify_accepts_legacy_manifest_without_preprocess_summary(
    tmp_path: Path,
) -> None:
    """Archives created before preprocessing summaries can still be verified."""
    from tools.gpu_handoff import pack_gpu_handoff, verify_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    archive = pack_gpu_handoff(
        profile="incremental_round_1",
        source_root=source,
        commands_path=commands,
        output_path=tmp_path / "current-format.zip",
        environment=_ENVIRONMENT,
        registry_path=registry,
    )
    legacy = tmp_path / "legacy-format.zip"
    with ZipFile(archive, "r") as source_zip, ZipFile(legacy, "w", compression=ZIP_DEFLATED) as target_zip:
        for info in source_zip.infolist():
            content = source_zip.read(info.filename)
            if info.filename == "handoff_manifest.json":
                manifest = json.loads(content)
                for model in manifest["models"]:
                    model.pop("preprocessing", None)
                content = json.dumps(manifest, allow_nan=False).encode("utf-8")
            target_zip.writestr(info.filename, content)

    imported = verify_gpu_handoff(
        archive_path=legacy,
        output_root=tmp_path / "imports",
        registry_path=registry,
    )

    report = json.loads((imported / "verification_report.json").read_text(encoding="utf-8"))
    assert report["warnings"] == ["legacy_preprocess_mode_missing"]


def test_pack_rejects_candidate_hash_mismatch(tmp_path: Path) -> None:
    from tools.gpu_handoff import GPUHandoffError, pack_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    metadata_path = source / "ir" / "training_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["checkpoint_sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(GPUHandoffError, match="candidate sha256 mismatch"):
        pack_gpu_handoff(
            profile="incremental_round_1",
            source_root=source,
            commands_path=commands,
            output_path=tmp_path / "handoff.zip",
            environment=_ENVIRONMENT,
            registry_path=registry,
        )


def test_pack_rejects_unregistered_base_hash(tmp_path: Path) -> None:
    from tools.gpu_handoff import GPUHandoffError, pack_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    metadata_path = source / "sar" / "training_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["base_model_sha256"] = "f" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(GPUHandoffError, match="registered base sha256 mismatch"):
        pack_gpu_handoff(
            profile="incremental_round_1",
            source_root=source,
            commands_path=commands,
            output_path=tmp_path / "handoff.zip",
            environment=_ENVIRONMENT,
            registry_path=registry,
        )


def _write_single_member_archive(
    path: Path,
    member: str,
    *,
    symlink: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        info = ZipInfo(member)
        if symlink:
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, b"payload")
    if "\\" in member:
        normalized = member.replace("\\", "/").encode("utf-8")
        archive_bytes = path.read_bytes()
        assert archive_bytes.count(normalized) == 2
        path.write_bytes(archive_bytes.replace(normalized, member.encode("utf-8")))
    return path


@pytest.mark.parametrize(
    ("member", "symlink"),
    (
        ("../escape.pt", False),
        ("/absolute.pt", False),
        ("C:/drive.pt", False),
        ("payload\\backslash.pt", False),
        ("payload/link.pt", True),
    ),
)
def test_verify_rejects_unsafe_zip_members(
    tmp_path: Path,
    member: str,
    symlink: bool,
) -> None:
    from tools.gpu_handoff import GPUHandoffError, verify_gpu_handoff

    archive = _write_single_member_archive(
        tmp_path / "unsafe.zip",
        member,
        symlink=symlink,
    )

    with pytest.raises(GPUHandoffError, match="unsafe zip member"):
        verify_gpu_handoff(
            archive_path=archive,
            output_root=tmp_path / "imports",
            registry_path=tmp_path / "registry.yaml",
        )


def test_verify_rejects_duplicate_zip_members(tmp_path: Path) -> None:
    from tools.gpu_handoff import GPUHandoffError, verify_gpu_handoff

    archive_path = tmp_path / "duplicate.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with ZipFile(archive_path, "w") as archive:
            archive.writestr("handoff_manifest.json", b"{}")
            archive.writestr("handoff_manifest.json", b"{}")

    with pytest.raises(GPUHandoffError, match="duplicate zip member"):
        verify_gpu_handoff(
            archive_path=archive_path,
            output_root=tmp_path / "imports",
            registry_path=tmp_path / "registry.yaml",
        )


def test_verify_rejects_tampered_payload_without_partial_import(tmp_path: Path) -> None:
    from tools.gpu_handoff import GPUHandoffError, pack_gpu_handoff, verify_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    original = pack_gpu_handoff(
        profile="incremental_round_1",
        source_root=source,
        commands_path=commands,
        output_path=tmp_path / "original.zip",
        environment=_ENVIRONMENT,
        registry_path=registry,
    )
    tampered = tmp_path / "tampered.zip"
    with ZipFile(original, "r") as source_zip, ZipFile(tampered, "w") as target_zip:
        for info in source_zip.infolist():
            content = source_zip.read(info.filename)
            if info.filename == "payload/ir/candidate_round_1.pt":
                content = b"tampered"
            target_zip.writestr(info.filename, content)

    imports = tmp_path / "imports"
    with pytest.raises(GPUHandoffError, match="(?:size|sha256) mismatch"):
        verify_gpu_handoff(
            archive_path=tampered,
            output_root=imports,
            registry_path=registry,
        )

    assert not any(path.name.startswith("incremental_round_1_") for path in imports.rglob("*"))


def test_verify_refuses_to_overwrite_an_imported_bundle(tmp_path: Path) -> None:
    from tools.gpu_handoff import GPUHandoffError, pack_gpu_handoff, verify_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    archive = pack_gpu_handoff(
        profile="incremental_round_1",
        source_root=source,
        commands_path=commands,
        output_path=tmp_path / "handoff.zip",
        environment=_ENVIRONMENT,
        registry_path=registry,
    )
    output_root = tmp_path / "imports"
    verify_gpu_handoff(
        archive_path=archive,
        output_root=output_root,
        registry_path=registry,
    )

    with pytest.raises(GPUHandoffError, match="already exists"):
        verify_gpu_handoff(
            archive_path=archive,
            output_root=output_root,
            registry_path=registry,
        )


def test_verify_rejects_undeclared_extra_member(tmp_path: Path) -> None:
    from tools.gpu_handoff import GPUHandoffError, pack_gpu_handoff, verify_gpu_handoff

    source, commands, registry = _write_incremental_source(tmp_path)
    original = pack_gpu_handoff(
        profile="incremental_round_1",
        source_root=source,
        commands_path=commands,
        output_path=tmp_path / "original.zip",
        environment=_ENVIRONMENT,
        registry_path=registry,
    )
    archive_path = tmp_path / "extra.zip"
    with ZipFile(original, "r") as source_zip, ZipFile(archive_path, "w") as target_zip:
        for info in source_zip.infolist():
            target_zip.writestr(info.filename, source_zip.read(info.filename))
        target_zip.writestr("payload/undeclared.txt", b"unexpected")

    with pytest.raises(GPUHandoffError, match="zip members do not match"):
        verify_gpu_handoff(
            archive_path=archive_path,
            output_root=tmp_path / "imports",
            registry_path=registry,
        )


@pytest.mark.parametrize(
    ("manifest", "message"),
    (
        (b'{"schema_version": NaN}', "non-finite JSON value"),
        (b'{"schema_version": "a", "schema_version": "b"}', "duplicate JSON key"),
    ),
)
def test_verify_rejects_non_standard_manifest_json(
    tmp_path: Path,
    manifest: bytes,
    message: str,
) -> None:
    from tools.gpu_handoff import GPUHandoffError, verify_gpu_handoff

    archive_path = tmp_path / "invalid-json.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("handoff_manifest.json", manifest)

    with pytest.raises(GPUHandoffError, match=message):
        verify_gpu_handoff(
            archive_path=archive_path,
            output_root=tmp_path / "imports",
            registry_path=tmp_path / "registry.yaml",
        )


def test_verify_cleans_staging_when_atomic_publication_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.gpu_handoff import pack_gpu_handoff, verify_gpu_handoff

    source, commands = _write_decision_source(tmp_path)
    archive = pack_gpu_handoff(
        profile="decision_v2",
        source_root=source,
        commands_path=commands,
        output_path=tmp_path / "decision.zip",
        environment=_ENVIRONMENT,
        registry_path=tmp_path / "unused-registry.yaml",
    )
    original_replace = Path.replace

    def fail_staging_replace(path: Path, target: Path) -> Path:
        if ".stage-" in path.name:
            raise OSError("simulated publication failure")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_staging_replace)
    output_root = tmp_path / "imports"
    with pytest.raises(Exception, match="unable to verify GPU handoff archive"):
        verify_gpu_handoff(
            archive_path=archive,
            output_root=output_root,
            registry_path=tmp_path / "unused-registry.yaml",
        )

    assert not list(output_root.rglob("*.stage-*"))
