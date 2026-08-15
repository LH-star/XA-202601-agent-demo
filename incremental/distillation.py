"""YOLO detection head extension and Knowledge Distillation / LwF loss.

All functions operate on ``torch.nn.Module`` instances and do **not**
require ``ultralytics`` at import time.  Callers are responsible for
loading YOLO weights (e.g. via ``ultralytics.YOLO``) and passing the
underlying ``nn.Module`` to this module.

``torch`` is imported lazily so that ``incremental`` can still be
imported in CI environments without PyTorch installed.
"""

from __future__ import annotations

import copy
from typing import Any

# Lazy torch imports — resolved on first call to _ensure_torch().
_torch: Any = None
_nn: Any = None
_F: Any = None


def _ensure_torch() -> tuple[Any, Any, Any]:
    """Resolve lazy torch imports once.  Returns ``(torch, nn, F)``."""
    global _torch, _nn, _F
    if _torch is None:
        import torch

        _torch = torch
        import torch.nn

        _nn = torch.nn
        import torch.nn.functional

        _F = torch.nn.functional
    return _torch, _nn, _F


# ---------------------------------------------------------------------------
# Detection head extension
# ---------------------------------------------------------------------------


def _find_detect_module(model: Any) -> Any:
    """Return the Detect head submodule of a YOLOv8/v10 model graph.

    Heuristic: the last module whose class name contains ``"Detect"``
    (case‑insensitive).  Falls back to the final child if no Detect
    module is found (useful for mock / stripped models).
    """
    for module in reversed(list(model.modules())):
        if "detect" in type(module).__name__.lower():
            return module
    children = list(model.children())
    if children:
        return children[-1]
    raise ValueError("Cannot locate Detect head in model graph")


def _extend_conv2d_out_channels(
    conv: Any,
    old_class_count: int,
    added_class_count: int,
) -> Any:
    """Return a new ``Conv2d`` with *added_class_count* extra output channels.

    Old weights and bias are copied into the first *old_class_count*
    positions; new channels are initialised with kaiming uniform.
    """
    torch_mod, nn_mod, _ = _ensure_torch()
    new_out = conv.out_channels + added_class_count
    new_conv = nn_mod.Conv2d(
        conv.in_channels,
        new_out,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
    )

    with torch_mod.no_grad():
        new_conv.weight[: conv.out_channels] = conv.weight
        if conv.bias is not None:
            new_conv.bias[: conv.out_channels] = conv.bias
            fan_in, _ = nn_mod.init._calculate_fan_in_and_fan_out(new_conv.weight)
            bound = 1.0 / (fan_in**0.5) if fan_in > 0 else 0.0
            nn_mod.init.uniform_(new_conv.bias[conv.out_channels :], -bound, bound)

    return new_conv


def extend_yolo_head(
    model: Any,
    old_class_count: int,
    added_class_count: int,
) -> Any:
    """Extend the YOLO detection head to support extra classes.

    Modifies *model* in place.  Only ``nn.Conv2d`` layers whose output
    channel count equals *old_class_count* are extended (this matches
    the per‑anchor classification heads in YOLOv8/v10 Detect modules).

    Also synchronises ``Detect.nc`` and ``Detect.no`` metadata when
    present so that real Ultralytics inference / training does not
    operate with a stale output-channel layout.

    Parameters
    ----------
    model:
        A YOLO ``nn.Module`` (typically ``ultralytics_model.model``).
    old_class_count:
        Number of classes the base model was trained on.
    added_class_count:
        Number of **new** classes to add.

    Returns
    -------
        The same *model* instance (modified in place).

    Raises
    ------
    ValueError
        If *added_class_count* <= 0 or no extendable Conv2d layers are found.
    """
    _, nn_mod, _ = _ensure_torch()
    if added_class_count <= 0:
        raise ValueError("added_class_count must be positive")

    detect = _find_detect_module(model)
    extended_any = False

    for name, child in detect.named_modules():
        if not isinstance(child, nn_mod.Conv2d):
            continue
        if child.out_channels != old_class_count:
            continue
        new_conv = _extend_conv2d_out_channels(child, old_class_count, added_class_count)

        # Navigate to the parent of the target Conv2d.  PyTorch module
        # names may contain numeric segments for ModuleList / Sequential
        # children (e.g. "cv3.0.2") — those must be accessed via
        # __getitem__ rather than getattr.  Split on *every* dot and
        # try int-subscript before getattr for each segment.
        parent = detect
        parts = name.split(".") if "." in name else [name]
        *parents, leaf = parts  # all but last = path to parent; last = target
        for part in parents:
            try:
                parent = parent[int(part)]
            except (ValueError, TypeError):
                parent = getattr(parent, part)
        # Replace the leaf module.
        try:
            leaf_idx = int(leaf)
            parent[leaf_idx] = new_conv
        except (ValueError, TypeError):
            setattr(parent, leaf, new_conv)
        extended_any = True

    if not extended_any:
        raise ValueError(
            f"No Conv2d layers with out_channels={old_class_count} "
            f"found in Detect head.  Is this a supported YOLO architecture?"
        )

    # Synchronise Detect‑level metadata so that real Ultralytics
    # inference (which reads detect.nc / detect.no) stays consistent
    # with the extended classification convolution outputs.
    new_total = old_class_count + added_class_count
    if hasattr(detect, "nc"):
        detect.nc = new_total
    if hasattr(detect, "no"):
        # no = nc + 4 * reg_max (default reg_max=16 in YOLOv8).
        # We preserve the existing reg_max-derived portion.
        reg_portion = getattr(detect, "no", old_class_count) - old_class_count
        if reg_portion < 0:
            reg_portion = 0
        detect.no = new_total + reg_portion

    return model


# ---------------------------------------------------------------------------
# Knowledge Distillation loss
# ---------------------------------------------------------------------------


class KDLoss:
    """Kullback‑Leibler distillation loss between teacher and student logits.

    Teacher predictions are treated as soft targets for the **old** class
    positions.  The student's logits are sliced to the old‑class indices
    so that new‑class predictions do not affect the distillation term.

    Parameters
    ----------
    old_class_count:
        Number of base classes (positions ``0 .. old_class_count-1``).
    temperature:
        Softmax temperature.  Higher values soften the teacher distribution.
    """

    def __init__(
        self,
        old_class_count: int,
        temperature: float = 3.0,
    ) -> None:
        if old_class_count < 1:
            raise ValueError("old_class_count must be >= 1")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.old_class_count = old_class_count
        self.temperature = temperature

    def __call__(
        self,
        student_logits: Any,
        teacher_logits: Any,
    ) -> Any:
        """Compute the KD loss for one batch.

        Parameters
        ----------
        student_logits:
            Shape ``(N, old_C + new_C)`` — student predictions.
        teacher_logits:
            Shape ``(N, old_C)`` — frozen teacher predictions.

        Returns
        -------
            Scalar KL‑divergence loss (mean over batch).
        """
        _, _, F_mod = _ensure_torch()
        student_old = student_logits[:, : self.old_class_count]
        t = self.temperature
        loss = F_mod.kl_div(
            F_mod.log_softmax(student_old / t, dim=1),
            F_mod.softmax(teacher_logits / t, dim=1),
            reduction="batchmean",
        )
        return loss * (t * t)


# ---------------------------------------------------------------------------
# LwF (Learning without Forgetting) loss wrapper
# ---------------------------------------------------------------------------


class LwFLoss:
    """LwF‑style loss combining detection loss with KD distillation.

    ``loss = detection_loss + alpha * kd_loss``

    Parameters
    ----------
    old_class_count:
        Number of base classes.
    alpha:
        Weight of the KD term relative to the detection loss.
    temperature:
        KD softmax temperature.
    """

    def __init__(
        self,
        old_class_count: int,
        alpha: float = 0.5,
        temperature: float = 3.0,
    ) -> None:
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = alpha
        self.kd = KDLoss(old_class_count, temperature=temperature)

    def __call__(
        self,
        detection_loss: Any,
        student_logits: Any,
        teacher_logits: Any,
    ) -> dict[str, Any]:
        """Return a dict with ``"detection"``, ``"kd"``, and ``"total"`` keys."""
        kd_val = self.kd(student_logits, teacher_logits)
        total = detection_loss + self.alpha * kd_val
        return {"detection": detection_loss, "kd": kd_val, "total": total}


# ---------------------------------------------------------------------------
# Training wrapper (orchestrates one step, records metadata)
# ---------------------------------------------------------------------------


class IncrementalTrainingWrapper:
    """Lightweight training‑step controller for incremental KD/LwF.

    This wrapper does **not** own a dataloader or optimisation loop —
    it provides a single ``train_step`` that downstream CLI / notebook
    code can call inside its own epoch iteration.

    Parameters
    ----------
    student:
        Model being trained (head already extended).
    teacher:
        Frozen base model (same architecture, original head).
    loss_fn:
        ``LwFLoss`` (or compatible) that accepts
        ``(det_loss, student_logits, teacher_logits)``.
    old_class_count:
        Number of base classes — used to slice student output.
    """

    def __init__(
        self,
        student: Any,
        teacher: Any,
        loss_fn: LwFLoss,
        old_class_count: int,
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.loss_fn = loss_fn
        self.old_class_count = old_class_count
        self.iteration: int = 0

    # ------------------------------------------------------------------
    def train_step(
        self,
        batch: Any,
        optimizer: Any,
    ) -> dict[str, float]:
        """Run one training step.

        Parameters
        ----------
        batch:
            A batch from the dataloader (images + targets).
        optimizer:
            Active optimizer.

        Returns
        -------
        dict
            ``{"detection": float, "kd": float, "total": float, "iteration": int}``
        """
        torch_mod, _, _ = _ensure_torch()

        self.student.train()
        self.teacher.eval()
        optimizer.zero_grad()

        student_out = self.student(batch)
        detection_loss = self._extract_detection_loss(student_out)

        with torch_mod.no_grad():
            teacher_out = self.teacher(batch)
            teacher_logits = self._extract_logits(teacher_out)

        student_logits = self._extract_logits(student_out)

        losses = self.loss_fn(detection_loss, student_logits, teacher_logits)
        losses["total"].backward()
        optimizer.step()

        self.iteration += 1
        return {
            "detection": float(losses["detection"].detach().cpu()),
            "kd": float(losses["kd"].detach().cpu()),
            "total": float(losses["total"].detach().cpu()),
            "iteration": self.iteration,
        }

    @staticmethod
    def _extract_detection_loss(model_output: Any) -> Any:
        """Best‑effort extraction of a scalar detection loss."""
        torch_mod, _, _ = _ensure_torch()
        if isinstance(model_output, torch_mod.Tensor):
            if model_output.numel() == 1:
                return model_output.squeeze()
            return model_output.mean()
        if isinstance(model_output, (list, tuple)):
            for item in model_output:
                if isinstance(item, torch_mod.Tensor) and item.numel() == 1:
                    return item.squeeze()
        if hasattr(model_output, "loss"):
            loss = model_output.loss
            if isinstance(loss, torch_mod.Tensor):
                return loss.squeeze() if loss.numel() == 1 else loss.mean()
        total = torch_mod.tensor(0.0)
        if isinstance(model_output, dict):
            for v in model_output.values():
                if isinstance(v, torch_mod.Tensor) and v.numel() == 1:
                    total = total + v
        return total

    @staticmethod
    def _extract_logits(model_output: Any) -> Any:
        """Best‑effort extraction of class logits from model output."""
        torch_mod, _, _ = _ensure_torch()
        if isinstance(model_output, torch_mod.Tensor):
            return model_output
        if isinstance(model_output, (list, tuple)):
            for item in model_output:
                if isinstance(item, torch_mod.Tensor) and item.ndim >= 2:
                    return item
        if hasattr(model_output, "logits"):
            return model_output.logits
        if isinstance(model_output, dict):
            for key in ("logits", "cls_logits", "pred"):
                if key in model_output:
                    return model_output[key]
        raise ValueError("Cannot extract logits from model output")


# ---------------------------------------------------------------------------
# Teacher / student factory helpers
# ---------------------------------------------------------------------------


def freeze_model(model: Any) -> Any:
    """Set ``requires_grad=False`` on all parameters and return *model*."""
    for p in model.parameters():
        p.requires_grad = False
    return model


def clone_model_for_teacher(model: Any) -> Any:
    """Return a frozen deep‑copy of *model* suitable as a KD teacher."""
    teacher = copy.deepcopy(model)
    return freeze_model(teacher)
