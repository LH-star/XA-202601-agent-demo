"""Old-class output supervision on R2 inputs for the pinned YOLO backend."""
from __future__ import annotations

import torch
from torch.nn import functional as F
from ultralytics.nn.distill_model import DistillationModel


OUTPUT_DISTILLATION_VERSION = "old_class_bernoulli_kl_v1"
TEACHER_FOREGROUND_THRESHOLD = 0.25


def old_class_output_loss(student_logits, teacher_logits):
    """Bernoulli KL on teacher foreground anchors, using only old channels.

    YOLO classes are independent sigmoid outputs, not a softmax distribution.
    Teacher background anchors are excluded to avoid overwhelming sparse old
    objects with negative targets. The threshold is fixed, not test-tuned.
    """
    if (student_logits.ndim != 3 or teacher_logits.ndim != 3
            or student_logits.shape[0] != teacher_logits.shape[0]
            or student_logits.shape[2] != teacher_logits.shape[2]
            or student_logits.shape[1] < teacher_logits.shape[1]
            or teacher_logits.shape[1] == 0):
        raise ValueError("old-class logits must be aligned [batch, classes, anchors]")
    student = student_logits[:, :teacher_logits.shape[1]].float()
    teacher = teacher_logits.detach().float()
    if not torch.isfinite(student).all() or not torch.isfinite(teacher).all():
        raise ValueError("old-class logits must be finite")
    target = teacher.sigmoid()
    mask = target.amax(dim=1) >= TEACHER_FOREGROUND_THRESHOLD
    anchors = int(mask.sum().item())
    if anchors == 0:
        return student.sum() * 0.0, 0
    cross_entropy = F.binary_cross_entropy_with_logits(student, target, reduction="none")
    entropy = F.binary_cross_entropy_with_logits(teacher, target, reduction="none")
    kl = (cross_entropy - entropy).clamp_min(0.0)
    return (kl * mask.unsqueeze(1)).sum() / (anchors * teacher.shape[1]), anchors


class OldClassDistillationModel(DistillationModel):
    """Keep native feature KD and add explicit old classifier output KL."""

    old_class_active_anchors = 0
    output_distillation_version = OUTPUT_DISTILLATION_VERSION

    def loss(self, batch, preds=None):
        losses, items = super().loss(batch, preds)
        self.old_class_active_anchors = 0
        if not self.training:
            extra = losses.new_zeros(1)
        else:
            teacher_head = self._teacher_feats[self.feats_idx[-1]]
            student_head = self._student_feats[self.feats_idx[-1]]
            teacher = self.decouple_outputs(teacher_head, branch="one2many")
            student = self.decouple_outputs(student_head, branch="one2many")
            if not isinstance(teacher, dict) or not isinstance(student, dict):
                raise RuntimeError("old-class distillation requires pinned YOLO score dictionaries")
            if getattr(self.student_model, "end2end", False):
                raise RuntimeError("old-class output distillation currently supports YOLOv8 one2many only")
            value, self.old_class_active_anchors = old_class_output_loss(student["scores"], teacher["scores"])
            extra = (value * self.dis * batch["img"].shape[0]).reshape(1)
        items["old_cls_loss"] = extra.detach().squeeze(0) / batch["img"].shape[0]
        return torch.cat([losses, extra]), items
