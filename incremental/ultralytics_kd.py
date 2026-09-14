"""Ultralytics integration for observable formal knowledge distillation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping


_SUPPORTED_ULTRALYTICS_VERSION = "8.4.120"


def _as_finite_float(value: Any, field_name: str) -> float:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "item"):
        value = value.item()
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"{field_name} must be finite")
    return result


def _unwrap_model(model: Any) -> Any:
    seen: set[int] = set()
    while hasattr(model, "module") and id(model) not in seen:
        seen.add(id(model))
        model = model.module
    return model


def _parameter_device(model: Any, field_name: str) -> str:
    try:
        parameter = next(iter(model.parameters()))
    except (AttributeError, StopIteration, TypeError) as exc:
        raise RuntimeError(f"{field_name} has no parameters") from exc
    return str(parameter.device)


@dataclass(slots=True)
class DistillationEvidence:
    """Collect proof that the real Trainer executed distillation batches."""

    records: list[dict[str, float | int]] = field(default_factory=list)
    kd_step_count: int = 0
    teacher_device: str | None = None
    student_device: str | None = None
    require_old_class_output: bool = False
    old_class_output_steps: int = 0
    old_class_output_positive_steps: int = 0

    def record_batch(self, trainer: Any) -> None:
        loss_items = getattr(trainer, "loss_items", None)
        if not isinstance(loss_items, Mapping) or "dis_loss" not in loss_items:
            raise RuntimeError("formal distillation batch did not expose dis_loss")

        kd_loss = _as_finite_float(loss_items["dis_loss"], "dis_loss")
        old_loss = 0.0
        if self.require_old_class_output:
            if "old_cls_loss" not in loss_items:
                raise RuntimeError("formal batch did not expose old_cls_loss")
            old_loss = _as_finite_float(loss_items["old_cls_loss"], "old_cls_loss")
            if old_loss < 0:
                raise RuntimeError("old_cls_loss must be non-negative")
        detection_loss = sum(
            _as_finite_float(value, str(name))
            for name, value in loss_items.items()
            if name not in {"dis_loss", "old_cls_loss"} and str(name).endswith("_loss")
        )
        kd_loss += old_loss
        total_loss = detection_loss + kd_loss
        if not math.isfinite(total_loss):
            raise RuntimeError("total distillation loss must be finite")

        wrapped = _unwrap_model(getattr(trainer, "model", None))
        teacher = getattr(wrapped, "teacher_model", None)
        student = getattr(wrapped, "student_model", None)
        if teacher is None or student is None:
            raise RuntimeError("formal Trainer model is not a teacher/student wrapper")
        if self.require_old_class_output:
            if getattr(wrapped, "output_distillation_version", None) != "old_class_bernoulli_kl_v1":
                raise RuntimeError("formal Trainer is missing old-class output distillation")
            if any(parameter.requires_grad for parameter in teacher.parameters()):
                raise RuntimeError("old-class distillation teacher must be frozen")
            if int(getattr(wrapped, "old_class_active_anchors", 0)) > 0:
                self.old_class_output_steps += 1
                self.old_class_output_positive_steps += int(old_loss > 0)
        teacher_device = _parameter_device(teacher, "teacher_model")
        student_device = _parameter_device(student, "student_model")
        if teacher_device != student_device:
            raise RuntimeError("teacher and student must use the same device")

        if self.teacher_device not in {None, teacher_device} or self.student_device not in {
            None,
            student_device,
        }:
            raise RuntimeError("teacher/student device changed during training")
        self.teacher_device = teacher_device
        self.student_device = student_device
        self.kd_step_count += 1
        self.records.append(
            {
                "epoch": int(getattr(trainer, "epoch", 0)) + 1,
                "detection": detection_loss,
                "kd": kd_loss,
                "total": total_loss,
            }
        )

    def convergence_log(self) -> list[dict[str, float | int]]:
        by_epoch: dict[int, list[dict[str, float | int]]] = {}
        for record in self.records:
            by_epoch.setdefault(int(record["epoch"]), []).append(record)
        result: list[dict[str, float | int]] = []
        for epoch in sorted(by_epoch):
            rows = by_epoch[epoch]
            result.append(
                {
                    "epoch": epoch,
                    "detection": sum(float(row["detection"]) for row in rows) / len(rows),
                    "kd": sum(float(row["kd"]) for row in rows) / len(rows),
                    "total": sum(float(row["total"]) for row in rows) / len(rows),
                }
            )
        return result

    def require_complete(self) -> None:
        if not self.records or self.kd_step_count == 0:
            raise RuntimeError("formal distillation recorded no training batches")
        if not any(float(record["kd"]) > 0.0 for record in self.records):
            raise RuntimeError("formal distillation recorded no positive distillation loss")
        if self.teacher_device is None or self.teacher_device != self.student_device:
            raise RuntimeError("formal distillation did not prove matching devices")
        if not self.convergence_log():
            raise RuntimeError("formal distillation convergence log is empty")
        if self.require_old_class_output and self.old_class_output_positive_steps == 0:
            raise RuntimeError("formal distillation recorded no positive old-class output supervision")

    def to_metadata(self) -> dict[str, Any]:
        self.require_complete()
        metadata = {
            "distillation_backend": "ultralytics_feature_distillation",
            "kd_step_count": self.kd_step_count,
            "teacher_device": self.teacher_device,
            "student_device": self.student_device,
        }
        if self.require_old_class_output:
            metadata.update({
                "old_class_output_distillation": "old_class_bernoulli_kl_v1",
                "teacher_foreground_threshold": 0.25,
                "old_class_output_steps": self.old_class_output_steps,
                "old_class_output_positive_steps": self.old_class_output_positive_steps,
            })
        return metadata


def build_incremental_trainer(student_model: Any, evidence: DistillationEvidence):
    """Return a Trainer class that preserves the already extended student."""

    del evidence  # The callback owns evidence; the class only preserves model identity.
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    class IncrementalKDTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            del cfg, weights, verbose
            return student_model

        def set_model_attributes(self):
            super().set_model_attributes()
            from incremental.output_distillation import OldClassDistillationModel
            from ultralytics.utils.checks import check_imgsz

            if not isinstance(self.model, OldClassDistillationModel):
                stride = max(int(self.model.stride.max()), 32)
                self.args.imgsz = check_imgsz(self.args.imgsz, stride=stride, floor=stride, max_dim=1)
                self.model = OldClassDistillationModel(
                    teacher_model=self.args.distill_model, student_model=self.model
                )

    IncrementalKDTrainer.__name__ = "IncrementalKDTrainer"
    return IncrementalKDTrainer


def run_distillation_training(
    *,
    yolo_model: Any,
    student_model: Any,
    teacher_checkpoint: str | Path,
    distillation_weight: float,
    train_kwargs: Mapping[str, Any],
    ultralytics_version: str,
) -> DistillationEvidence:
    """Run the pinned formal distillation backend and return verified evidence."""

    if ultralytics_version != _SUPPORTED_ULTRALYTICS_VERSION:
        raise RuntimeError(
            f"formal distillation requires Ultralytics {_SUPPORTED_ULTRALYTICS_VERSION}; "
            f"got {ultralytics_version}"
        )
    weight = float(distillation_weight)
    if not math.isfinite(weight) or weight <= 0.0:
        raise RuntimeError("distillation_weight must be a positive finite number")
    teacher_path = Path(teacher_checkpoint).resolve()
    if not teacher_path.is_file():
        raise RuntimeError(f"teacher checkpoint not found: {teacher_path}")
    reserved = {"trainer", "distill_model", "dis"} & set(train_kwargs)
    if reserved:
        raise RuntimeError(f"reserved formal training arguments: {sorted(reserved)}")

    if train_kwargs.get("resume"):
        raise RuntimeError("old-class output training requires a fresh run, not a legacy resume")
    evidence = DistillationEvidence(require_old_class_output=True)
    trainer_type = build_incremental_trainer(student_model, evidence)
    yolo_model.add_callback("on_train_batch_end", evidence.record_batch)
    try:
        yolo_model.train(
            trainer=trainer_type,
            distill_model=str(teacher_path),
            dis=weight,
            **dict(train_kwargs),
        )
    finally:
        callbacks = getattr(yolo_model, "callbacks", {}).get("on_train_batch_end", [])
        if evidence.record_batch in callbacks:
            callbacks.remove(evidence.record_batch)
    evidence.require_complete()
    return evidence
