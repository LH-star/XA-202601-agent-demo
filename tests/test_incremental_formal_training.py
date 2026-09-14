from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from common.errors import ConfigError


ROOT = Path(__file__).resolve().parents[1]


def _write_registry(
    path: Path,
    *,
    model_id: str,
    digest: str | None,
    module: str = "detection",
    backend: str = "pytorch",
) -> Path:
    entry = {
        "model_id": model_id,
        "version": "1.0.0",
        "owner": "student_4",
        "module": module,
        "backend": backend,
        "artifact_path": f"artifacts/models/detection/{model_id}/model.pt",
        "dataset_version": "base_split_v1",
        "reproduce_command": "python -m detection.evaluate",
    }
    if digest is not None:
        entry["sha256"] = digest
    path.write_text(
        yaml.safe_dump({"registry_version": "1.0", "models": [entry]}),
        encoding="utf-8",
    )
    return path


def test_registered_checkpoint_accepts_exact_detection_weight(tmp_path: Path) -> None:
    from incremental.base_checkpoint import verify_registered_checkpoint

    weight = tmp_path / "det_ir.pt"
    weight.write_bytes(b"registered-ir-weight")
    digest = sha256(weight.read_bytes()).hexdigest()
    registry = _write_registry(
        tmp_path / "registry.yaml",
        model_id="det_ir_v1",
        digest=digest,
    )

    identity = verify_registered_checkpoint(
        model_version="det_ir_v1",
        checkpoint_path=weight,
        registry_path=registry,
    )

    assert identity.model_id == "det_ir_v1"
    assert identity.path == weight.resolve()
    assert identity.sha256 == digest


def test_registered_checkpoint_rejects_swapped_sensor_weight(tmp_path: Path) -> None:
    from incremental.base_checkpoint import verify_registered_checkpoint

    registered_ir = b"registered-ir-weight"
    supplied_sar = tmp_path / "det_sar.pt"
    supplied_sar.write_bytes(b"registered-sar-weight")
    registry = _write_registry(
        tmp_path / "registry.yaml",
        model_id="det_ir_v1",
        digest=sha256(registered_ir).hexdigest(),
    )

    with pytest.raises(ConfigError, match="sha256 mismatch.*det_ir_v1"):
        verify_registered_checkpoint(
            model_version="det_ir_v1",
            checkpoint_path=supplied_sar,
            registry_path=registry,
        )


@pytest.mark.parametrize(
    ("module", "backend"),
    (("incremental", "pytorch"), ("detection", "onnxruntime")),
)
def test_registered_checkpoint_requires_pytorch_detection_resource(
    tmp_path: Path,
    module: str,
    backend: str,
) -> None:
    from incremental.base_checkpoint import verify_registered_checkpoint

    weight = tmp_path / "weight.pt"
    weight.write_bytes(b"weight")
    registry = _write_registry(
        tmp_path / "registry.yaml",
        model_id="det_ir_v1",
        digest=sha256(weight.read_bytes()).hexdigest(),
        module=module,
        backend=backend,
    )

    with pytest.raises(ConfigError, match="PyTorch detection resource"):
        verify_registered_checkpoint(
            model_version="det_ir_v1",
            checkpoint_path=weight,
            registry_path=registry,
        )


def test_registered_checkpoint_requires_registry_digest(tmp_path: Path) -> None:
    from incremental.base_checkpoint import verify_registered_checkpoint

    weight = tmp_path / "weight.pt"
    weight.write_bytes(b"weight")
    registry = _write_registry(
        tmp_path / "registry.yaml",
        model_id="det_ir_v1",
        digest=None,
    )

    with pytest.raises(ConfigError, match="must declare sha256"):
        verify_registered_checkpoint(
            model_version="det_ir_v1",
            checkpoint_path=weight,
            registry_path=registry,
        )


class _DeviceModel:
    def __init__(self, device: str) -> None:
        self._parameter = SimpleNamespace(device=torch.device(device), requires_grad=False)

    def parameters(self):
        yield self._parameter


def _fake_distillation_trainer(
    *,
    epoch: int = 0,
    dis_loss: float | None = 0.25,
    teacher_device: str = "cpu",
    student_device: str = "cpu",
):
    loss_items = {
        "box_loss": torch.tensor(1.0),
        "cls_loss": torch.tensor(2.0),
        "dfl_loss": torch.tensor(3.0),
    }
    if dis_loss is not None:
        loss_items["dis_loss"] = torch.tensor(dis_loss)
    wrapped = SimpleNamespace(
        teacher_model=_DeviceModel(teacher_device),
        student_model=_DeviceModel(student_device),
    )
    return SimpleNamespace(epoch=epoch, loss_items=loss_items, model=wrapped)


def test_incremental_trainer_returns_the_injected_student_instance() -> None:
    from incremental.ultralytics_kd import (
        DistillationEvidence,
        build_incremental_trainer,
    )

    student = object()
    trainer_type = build_incremental_trainer(student, DistillationEvidence())
    trainer = object.__new__(trainer_type)

    assert trainer.get_model() is student


def test_distillation_evidence_records_finite_losses_and_devices() -> None:
    from incremental.ultralytics_kd import DistillationEvidence

    evidence = DistillationEvidence()
    evidence.record_batch(_fake_distillation_trainer(epoch=0, dis_loss=0.25))
    evidence.record_batch(_fake_distillation_trainer(epoch=1, dis_loss=0.5))

    evidence.require_complete()

    assert evidence.kd_step_count == 2
    assert evidence.teacher_device == "cpu"
    assert evidence.student_device == "cpu"
    assert evidence.convergence_log() == [
        {"epoch": 1, "detection": 6.0, "kd": 0.25, "total": 6.25},
        {"epoch": 2, "detection": 6.0, "kd": 0.5, "total": 6.5},
    ]


@pytest.mark.parametrize(
    ("trainer", "message"),
    (
        (_fake_distillation_trainer(dis_loss=None), "dis_loss"),
        (_fake_distillation_trainer(dis_loss=float("nan")), "finite"),
        (
            _fake_distillation_trainer(
                dis_loss=0.25,
                teacher_device="cpu",
                student_device="cuda:0",
            ),
            "same device",
        ),
    ),
)
def test_distillation_evidence_rejects_invalid_training_batch(
    trainer,
    message: str,
) -> None:
    from incremental.ultralytics_kd import DistillationEvidence

    with pytest.raises(RuntimeError, match=message):
        DistillationEvidence().record_batch(trainer)


def test_distillation_evidence_rejects_zero_or_missing_kd_steps() -> None:
    from incremental.ultralytics_kd import DistillationEvidence

    with pytest.raises(RuntimeError, match="no training batches"):
        DistillationEvidence().require_complete()

    evidence = DistillationEvidence()
    evidence.record_batch(_fake_distillation_trainer(dis_loss=0.0))
    with pytest.raises(RuntimeError, match="positive distillation loss"):
        evidence.require_complete()


def test_run_distillation_training_passes_formal_ultralytics_arguments(
    tmp_path: Path,
) -> None:
    from incremental.ultralytics_kd import run_distillation_training

    student = object()

    class FakeYolo:
        def __init__(self) -> None:
            self.callbacks = {"on_train_batch_end": []}
            self.train_kwargs = None

        def add_callback(self, event, callback) -> None:
            self.callbacks[event].append(callback)

        def train(self, **kwargs):
            self.train_kwargs = kwargs
            trainer = _fake_distillation_trainer(dis_loss=0.25)
            trainer.loss_items["old_cls_loss"] = torch.tensor(0.1)
            trainer.model.output_distillation_version = "old_class_bernoulli_kl_v1"
            trainer.model.old_class_active_anchors = 3
            for callback in tuple(self.callbacks["on_train_batch_end"]):
                callback(trainer)
            return object()

    yolo = FakeYolo()
    teacher = tmp_path / "teacher.pt"
    teacher.write_bytes(b"teacher")

    evidence = run_distillation_training(
        yolo_model=yolo,
        student_model=student,
        teacher_checkpoint=teacher,
        distillation_weight=0.5,
        train_kwargs={"epochs": 1, "device": "cpu"},
        ultralytics_version="8.4.120",
    )

    assert evidence.kd_step_count == 1
    assert yolo.train_kwargs["distill_model"] == str(teacher.resolve())
    assert yolo.train_kwargs["dis"] == 0.5
    trainer = object.__new__(yolo.train_kwargs["trainer"])
    assert trainer.get_model() is student
    assert yolo.callbacks["on_train_batch_end"] == []
    assert evidence.to_metadata()["old_class_output_positive_steps"] == 1


def test_formal_evidence_rejects_feature_only_or_zero_output_supervision():
    from incremental.ultralytics_kd import DistillationEvidence

    evidence = DistillationEvidence(require_old_class_output=True)
    trainer = _fake_distillation_trainer()
    with pytest.raises(RuntimeError, match="old_cls_loss"):
        evidence.record_batch(trainer)
    trainer.loss_items["old_cls_loss"] = torch.tensor(0.0)
    trainer.model.output_distillation_version = "old_class_bernoulli_kl_v1"
    trainer.model.old_class_active_anchors = 0
    evidence.record_batch(trainer)
    with pytest.raises(RuntimeError, match="no positive old-class"):
        evidence.require_complete()


def test_run_distillation_training_rejects_unpinned_ultralytics(tmp_path: Path) -> None:
    from incremental.ultralytics_kd import run_distillation_training

    with pytest.raises(RuntimeError, match="Ultralytics 8.4.120"):
        run_distillation_training(
            yolo_model=SimpleNamespace(),
            student_model=object(),
            teacher_checkpoint=tmp_path / "teacher.pt",
            distillation_weight=0.5,
            train_kwargs={},
            ultralytics_version="8.3.0",
        )


def test_ultralytics_training_uses_verified_teacher_and_returns_kd_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incremental.base_checkpoint import VerifiedCheckpoint
    from incremental.train_incremental import _train_with_ultralytics
    from incremental.ultralytics_kd import DistillationEvidence

    teacher = tmp_path / "teacher.pt"
    teacher.write_bytes(b"teacher")
    verified = VerifiedCheckpoint(
        model_id="det_ir_v1",
        path=teacher.resolve(),
        sha256=sha256(teacher.read_bytes()).hexdigest(),
    )
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    student_model = object()

    class FakeYolo:
        def __init__(self) -> None:
            self.model = student_model

        def save(self, path: str) -> None:
            Path(path).write_bytes(b"candidate")

    monkeypatch.setattr(
        "incremental.data_config.build_proxy_data_yaml",
        lambda **kwargs: {
            "train_images": 1,
            "val_images": 1,
            "missing": [],
            "total_classes": 6,
        },
    )
    monkeypatch.setattr(
        "incremental.distillation.extend_yolo_head",
        lambda model, **kwargs: model,
    )
    captured = {}

    def fake_run_distillation_training(**kwargs):
        captured.update(kwargs)
        evidence = DistillationEvidence()
        evidence.record_batch(_fake_distillation_trainer(dis_loss=0.25))
        return evidence

    monkeypatch.setattr(
        "incremental.ultralytics_kd.run_distillation_training",
        fake_run_distillation_training,
    )
    config = {
        "experiment": {
            "name": "official_incremental_round_1_ir",
            "seed": 20260705,
            "proxy_split": {
                "old_class_ids": [0, 1, 2, 3],
                "new_class_ids": [4, 5],
            },
        },
        "official_round": {"stage": "incremental_round_1", "sensor_type": "IR"},
        "training": {
            "epochs": 1,
            "batch_size": 1,
            "learning_rate": 0.001,
            "weight_decay": 0.0005,
            "distillation_backend": "ultralytics_feature_distillation",
            "distillation_weight": 0.5,
            "device": "cpu",
            "imgsz": 64,
        },
        "incremental_data": {
            "manifest": str(tmp_path / "manifest.csv"),
            "stage_filter": ["incremental_round_1"],
            "classes_path": None,
            "validation": {
                "strategy": "stratified_holdout_v1",
                "fraction": 0.2,
                "seed": 20260705,
            },
        },
    }

    checkpoint, convergence, total_iterations, _, evidence = _train_with_ultralytics(
        config,
        output_dir,
        FakeYolo(),
        verified_checkpoint=verified,
    )

    assert checkpoint.name == "candidate_round_1.pt"
    assert convergence == [
        {"epoch": 1, "detection": 6.0, "kd": 0.25, "total": 6.25}
    ]
    assert total_iterations == 1
    assert evidence.kd_step_count == 1
    assert captured["teacher_checkpoint"] == teacher.resolve()
    assert captured["student_model"] is student_model
    assert captured["distillation_weight"] == 0.5


@pytest.mark.parametrize(
    "config_name",
    ("official_round_1_ir.yaml", "official_round_1_sar.yaml"),
)
def test_official_configs_declare_the_formal_distillation_backend(
    config_name: str,
) -> None:
    config = yaml.safe_load(
        (ROOT / "incremental" / "configs" / config_name).read_text(encoding="utf-8")
    )

    assert config["training"]["distillation_backend"] == (
        "ultralytics_feature_distillation"
    )
    assert config["training"]["distillation_weight"] == 0.5
    assert "kd_temperature" not in config["training"]
    assert "kd_alpha" not in config["training"]


def test_detection_requirements_pin_the_formal_ultralytics_backend() -> None:
    requirements = (ROOT / "detection" / "requirements.txt").read_text(
        encoding="utf-8"
    )

    assert "ultralytics==8.4.120" in requirements
