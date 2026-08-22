"""Incremental training CLI — KD/LwF without reading base images/labels.

Usage (proxy phase)::

    python -m incremental.train_incremental \\
      --config incremental/configs/no_old_data_v1.yaml \\
      --base-checkpoint artifacts/models/detection/det_ir_v1/model.pt \\
      --output-dir artifacts/models/incremental/proxy_round_1/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _sha256_hex(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _candidate_artifact_name(config: dict[str, Any]) -> str:
    """Return a candidate checkpoint name that preserves proxy/official status."""
    official = config.get("official_round")
    if isinstance(official, dict) and official.get("stage") == "incremental_round_1":
        return "candidate_round_1.pt"
    return "candidate_proxy_v1.pt"


def _candidate_model_version(config: dict[str, Any]) -> str:
    base_version = str(config.get("base_model", {}).get("model_version", ""))
    official = config.get("official_round")
    if isinstance(official, dict) and official.get("stage") == "incremental_round_1":
        return f"{base_version}_inc_r2_round_1"
    return f"{base_version}_inc_proxy_v1"


# ---------------------------------------------------------------------------
# config guards
# ---------------------------------------------------------------------------


def _assert_no_base_train_references(config: dict[str, Any]) -> None:
    """Refuse configs that would train on old/base class samples."""
    from incremental.data_config import _validate_training_stages

    proxy = config.get("experiment", {}).get("proxy_split", {})
    old_ids = set(proxy.get("old_class_ids", []))
    incremental_data = config.get("incremental_data", {})
    class_filter = set(incremental_data.get("class_filter", []))
    _validate_training_stages(set(incremental_data.get("stage_filter", [])))
    overlap = old_ids & class_filter
    if overlap:
        raise SystemExit(
            f"Configuration error: class_filter contains old class IDs "
            f"{sorted(overlap)}. Incremental training must only use "
            f"new_class_ids."
        )


def validate_official_incremental_preflight(config: dict[str, Any]) -> dict[str, object]:
    """Validate an official Round 1 route before loading any model weights."""
    from common.contracts import SensorType, Split
    from data_pipeline.yolo_labels import parse_yolo_label
    from incremental.data_config import load_canonical_class_names, load_class_names_file
    from incremental.manifest import load_incremental_manifest

    official = config.get("official_round")
    if not isinstance(official, dict):
        raise SystemExit("official_round must declare incremental_round_1 and one sensor")
    stage = official.get("stage")
    sensor_name = official.get("sensor_type")
    if stage != "incremental_round_1" or sensor_name not in {"IR", "SAR"}:
        raise SystemExit("official_round must declare incremental_round_1 and one sensor")

    experiment = config.get("experiment")
    proxy = experiment.get("proxy_split") if isinstance(experiment, dict) else None
    if not isinstance(proxy, dict) or proxy.get("old_class_ids") != [0, 1, 2, 3]:
        raise SystemExit("official Round 1 must preserve old class IDs [0, 1, 2, 3]")
    if proxy.get("new_class_ids") != [4, 5]:
        raise SystemExit("official Round 1 new class IDs must be [4, 5]")

    incremental_data = config.get("incremental_data")
    if not isinstance(incremental_data, dict):
        raise SystemExit("official Round 1 requires incremental_data")
    if incremental_data.get("class_filter") != [4, 5]:
        raise SystemExit("official Round 1 class_filter must be [4, 5]")
    if incremental_data.get("stage_filter") != ["incremental_round_1"]:
        raise SystemExit("official Round 1 stage_filter must be [incremental_round_1]")

    classes_path = incremental_data.get("classes_path")
    if not isinstance(classes_path, str) or not classes_path.strip():
        raise SystemExit("official Round 1 requires incremental_data.classes_path")
    classes = load_class_names_file(Path(classes_path))
    canonical = load_canonical_class_names()
    if set(classes) != set(range(6)) or any(classes[index] != name for index, name in canonical.items()):
        raise SystemExit("official Round 1 classes_path must preserve canonical classes 0..3 and define 0..5")

    base_model = config.get("base_model")
    if not isinstance(base_model, dict) or base_model.get("class_count") != 4:
        raise SystemExit("official Round 1 base_model.class_count must be 4")
    expected_detector = {"IR": "det_ir", "SAR": "det_sar"}[sensor_name]
    if base_model.get("detector_id") != expected_detector:
        raise SystemExit(
            f"official Round 1 detector {base_model.get('detector_id')!r} does not match {sensor_name}"
        )

    manifest_path = incremental_data.get("manifest")
    if not isinstance(manifest_path, str) or not manifest_path.strip():
        raise SystemExit("official Round 1 requires incremental_data.manifest")
    try:
        samples = load_incremental_manifest(
            Path(manifest_path),
            allowed_incremental_stages={"incremental_round_1"},
            allowed_class_ids=set(range(6)),
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"official Round 1 manifest is invalid: {exc}") from exc
    if not samples:
        raise SystemExit("official Round 1 manifest must contain at least one sample")

    expected_sensor = SensorType(sensor_name)
    for sample in samples:
        if sample.split is not Split.INCREMENTAL or sample.stage != stage:
            raise SystemExit("official Round 1 manifest rows must use split=incremental and the declared stage")
        if sample.sensor_type is not expected_sensor:
            raise SystemExit("official Round 1 manifest sensor does not match configured sensor")
        if not set(sample.class_ids) & {4, 5}:
            raise SystemExit("official Round 1 manifest row has no new-class provenance")
        if not sample.image_path.is_file() or not sample.label_path.is_file():
            raise SystemExit("official Round 1 manifest references a missing image or label")
        labels = parse_yolo_label(sample.label_path, class_count=6)
        if not labels or any(box.class_id not in {4, 5} for box in labels):
            raise SystemExit("official Round 1 prepared labels must contain only new classes [4, 5]")

    return {
        "stage": stage,
        "sensor_type": sensor_name,
        "detector_id": expected_detector,
        "sample_count": len(samples),
        "new_class_ids": [4, 5],
    }


def _configured_class_names(incremental_data: dict[str, Any]) -> dict[int, str] | None:
    """Load future class names only from the released official classes file."""
    raw_path = incremental_data.get("classes_path")
    if raw_path is None:
        return None
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise SystemExit("incremental_data.classes_path must be a non-empty path or null")
    from incremental.data_config import load_class_names_file

    return load_class_names_file(Path(raw_path.strip()))


def _resolve_config(
    config_path: Path,
    base_checkpoint: str | None,
    output_dir: str | None,
) -> dict[str, Any]:
    if not config_path.is_file():
        raise SystemExit(f"Config file not found: {config_path}")
    with config_path.open(encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if base_checkpoint:
        config.setdefault("base_model", {})["checkpoint"] = base_checkpoint
    if output_dir:
        config.setdefault("output", {})["dir"] = output_dir
    _assert_no_base_train_references(config)
    return config


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------


def _save_metadata(
    output_dir: Path,
    config: dict[str, Any],
    checkpoint_path: Path,
    training_time_ms: float,
    convergence_log: list[dict[str, Any]],
    total_iterations: int,
    *,
    backend: str = "ultralytics",
    official_eligible: bool = False,
    promotable: bool = False,
) -> dict[str, Any]:
    exp = config.get("experiment", {})
    base_cfg = config.get("base_model", {})
    base_sha256 = None
    base_checkpoint = base_cfg.get("checkpoint")
    if base_checkpoint:
        base_path = Path(base_checkpoint)
        if base_path.is_file():
            base_sha256 = _sha256_hex(base_path)

    meta = {
        "experiment": exp.get("name"),
        "method": exp.get("method"),
        "seed": exp.get("seed"),
        "data_version": exp.get("data_version"),
        "base_model_version": base_cfg.get("model_version"),
        "base_model_sha256": base_sha256,
        "candidate_model_version": _candidate_model_version(config),
        "checkpoint_sha256": _sha256_hex(checkpoint_path) if checkpoint_path.is_file() else None,
        "training_time_ms": training_time_ms,
        "total_iterations": total_iterations,
        "convergence_log": convergence_log,
        "backend": backend,
        "official_eligible": official_eligible,
        "promotable": promotable,
        "saved_at_utc": _now_utc_iso(),
        "config_snapshot": config,
    }
    meta_path = output_dir / "training_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Metadata saved to {meta_path}")
    return meta


# ---------------------------------------------------------------------------
# training loop (ultralytics-based)
# ---------------------------------------------------------------------------


def _train_with_ultralytics(
    config: dict[str, Any],
    output_dir: Path,
    base_model: Any,
) -> tuple[Path, list[dict[str, Any]], int, float]:
    """Run incremental KD/LwF training via ultralytics engine.

    Returns ``(checkpoint_path, convergence_log, total_iterations, training_time_ms)``.
    """
    t_start = time.perf_counter()

    exp = config["experiment"]
    train_cfg = config["training"]
    proxy = exp["proxy_split"]
    old_class_count = len(proxy["old_class_ids"])
    new_class_count = len(proxy["new_class_ids"])
    total_classes = old_class_count + new_class_count

    # --- Build proxy data config -------------------------------------------
    from incremental.data_config import build_proxy_data_yaml

    manifest_path = Path(
        config.get("incremental_data", {}).get(
            "manifest", "docs/incremental_split_manifest.csv"
        )
    )
    if not manifest_path.is_absolute():
        manifest_path = (Path.cwd() / manifest_path).resolve()

    data_yaml_path = output_dir / "incremental_data.yaml"

    data_summary = build_proxy_data_yaml(
        manifest_path=manifest_path,
        output_path=data_yaml_path,
        new_class_ids=set(proxy["new_class_ids"]),
        old_class_ids=set(proxy["old_class_ids"]),
        stage_filter=set(
            config.get("incremental_data", {}).get("stage_filter", [])
        ),
        class_names=_configured_class_names(config.get("incremental_data", {})),
    )
    print(f"Incremental data YAML: {data_yaml_path}")
    print(f"  Train images : {data_summary['train_images']}")
    print(f"  Missing      : {len(data_summary['missing'])}")
    print(f"  Total classes: {data_summary['total_classes']}")

    if data_summary["train_images"] == 0:
        raise RuntimeError(
            "No training images found for the official incremental round. "
            "Audit the released incremental manifest, then check that "
            f"new_class_ids={proxy['new_class_ids']} samples exist in the selected stage."
        )

    # --- Prepare student model with extended head --------------------------
    from incremental.distillation import extend_yolo_head

    nn_module = getattr(base_model, "model", base_model)

    # Clone BEFORE extension for teacher
    import copy

    teacher_nn = copy.deepcopy(nn_module)
    for p in teacher_nn.parameters():
        p.requires_grad = False
    teacher_nn.eval()

    print(f"Extending head: {old_class_count} → {total_classes} classes")
    extend_yolo_head(
        nn_module, old_class_count=old_class_count, added_class_count=new_class_count
    )

    student_nn = nn_module

    # --- Set seed ----------------------------------------------------------
    from common.reproducibility import set_seed

    set_seed(exp["seed"])

    # --- Device ------------------------------------------------------------
    device_str = train_cfg.get("device", "cpu")
    try:
        import torch

        if device_str == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda")
        elif device_str == "mps" and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    except ImportError:
        device = None  # ultralytics will pick

    print(f"Device: {device_str}")

    # --- Training via ultralytics API --------------------------------------
    try:
        from ultralytics import YOLO
    except ImportError:
        raise RuntimeError(
            "ultralytics is required for training. Install with: "
            "pip install ultralytics"
        )

    # Wrap the student nn.Module back into a YOLO object for training
    base_model.model = student_nn
    student = base_model

    # --- Register KD callback ---------------------------------------------
    convergence_log: list[dict[str, Any]] = []
    epoch_losses: list[dict[str, float]] = []
    total_iterations = 0

    kd_alpha = train_cfg.get("kd_alpha", 0.5)
    kd_temperature = train_cfg.get("kd_temperature", 3.0)

    # The KD loss is injected by overriding the model's train step.
    # We use _predict_once + criterion to get both loss and predictions.
    _original_predict_once = student_nn.__class__._predict_once

    def _kd_injected_train_forward(model_self, x, *args, **kwargs):
        """Custom forward that adds KD loss during training."""
        if not model_self.training:
            # Inference: use original behaviour
            # model_self is the student model; call the original forward
            return _kd_injected_train_forward._original_forward(
                model_self, x, *args, **kwargs
            )

        # Training: compute detection loss + KD loss
        is_dict = isinstance(x, dict)
        img = x["img"] if is_dict else x

        # Get student raw predictions
        student_preds = _original_predict_once(model_self, img)

        # Get teacher raw predictions
        with torch.no_grad():
            teacher_preds = _original_predict_once(teacher_nn, img)

        # Compute detection loss via the model's criterion
        if hasattr(model_self, "criterion"):
            det_loss, loss_items = model_self.criterion(student_preds, x)
        elif hasattr(model_self, "loss"):
            det_loss, loss_items = model_self.loss(x, student_preds)
        else:
            det_loss, loss_items = model_self.compute_loss(student_preds, x)

        # Compute KD loss on old-class classification channels
        kd_loss = _compute_yolo_kd_loss(
            student_preds,
            teacher_preds,
            old_class_count=old_class_count,
            temperature=kd_temperature,
        )

        total_loss = det_loss + kd_alpha * kd_loss

        # Track per-step metrics
        epoch_losses.append(
            {
                "detection": float(det_loss.detach().cpu()),
                "kd": float(kd_loss.detach().cpu()),
                "total": float(total_loss.detach().cpu()),
            }
        )

        # Append kd_loss to loss_items for logging
        try:
            import torch as _t

            kd_item = kd_loss.detach().cpu().unsqueeze(0)
            loss_items = _t.cat([loss_items.detach().cpu(), kd_item])
        except Exception:
            pass

        return total_loss, loss_items

    # Store original forward so we can reference it in the injected function
    # and then restore it afterward
    _original_forward = student_nn.forward

    try:
        # Inject KD forward
        _kd_injected_train_forward._original_forward = _original_forward
        student_nn.forward = _kd_injected_train_forward.__get__(
            student_nn, student_nn.__class__
        )

        # --- Run training --------------------------------------------------
        epochs = train_cfg.get("epochs", 50)
        batch_size = train_cfg.get("batch_size", 8)
        lr = train_cfg.get("learning_rate", 0.001)
        weight_decay = train_cfg.get("weight_decay", 0.0005)
        imgsz = train_cfg.get("imgsz", 640)

        print(f"Starting training: {epochs} epochs, batch={batch_size}, lr={lr}")

        # ultralytics model.train()
        train_results = student.train(
            data=str(data_yaml_path),
            epochs=epochs,
            batch=batch_size,
            lr0=lr,
            weight_decay=weight_decay,
            imgsz=imgsz,
            device=device_str,
            workers=0,  # safe default for Windows
            verbose=True,
            exist_ok=True,
            project=str(output_dir.parent),
            name=output_dir.name,
            # Disable heavy augmentations for proxy
            mosaic=0.0,
            mixup=0.0,
            copy_paste=0.0,
        )

        total_iterations = epochs * max(1, data_summary["train_images"] // batch_size)

    finally:
        # Restore original forward
        student_nn.forward = _original_forward

    # --- Build convergence log from epoch summaries ------------------------
    # Aggregate per-step losses into per-epoch averages
    steps_per_epoch = max(1, data_summary["train_images"] // batch_size)
    for i in range(0, len(epoch_losses), steps_per_epoch):
        chunk = epoch_losses[i : i + steps_per_epoch]
        if not chunk:
            continue
        avg = {
            "epoch": len(convergence_log) + 1,
            "detection": sum(d["detection"] for d in chunk) / len(chunk),
            "kd": sum(d["kd"] for d in chunk) / len(chunk),
            "total": sum(d["total"] for d in chunk) / len(chunk),
        }
        convergence_log.append(avg)

    # --- Save checkpoint ---------------------------------------------------
    checkpoint_path = output_dir / _candidate_artifact_name(config)

    # Restore original model forward before saving
    student_nn.forward = _original_forward
    student.save(str(checkpoint_path))

    training_time_ms = (time.perf_counter() - t_start) * 1000.0

    return checkpoint_path, convergence_log, total_iterations, training_time_ms


def _compute_yolo_kd_loss(
    student_preds: list[Any],
    teacher_preds: list[Any],
    old_class_count: int,
    temperature: float,
) -> Any:
    """Compute KD loss between student and teacher YOLO predictions.

    YOLOv8/v10 head output per detection scale has shape
    ``(B, 4*reg_max + nc, H, W)`` where:

    * channels ``0 .. 4*reg_max-1`` are bbox / DFL regression features;
    * channels ``-nc:`` (the last *nc* channels) are per-class logits.

    This function extracts **only the old-class classification logits**
    from the final *nc* channels of both student and teacher, leaving
    regression and new-class channels untouched.

    Returns a scalar zero tensor when no valid 4-D prediction pairs
    are found (e.g. mismatched tensor ranks or channel counts).
    """
    import torch
    import torch.nn.functional as F

    total_kd = torch.tensor(0.0)
    count = 0

    for sp, tp in zip(student_preds, teacher_preds):
        if sp.dim() != 4 or tp.dim() != 4:
            continue

        # Teacher total channels = 4*reg_max + old_class_count
        nc_teacher_total = tp.shape[1]
        # Student total channels = 4*reg_max + old_class_count + new_class_count
        nc_student_total = sp.shape[1]

        if nc_teacher_total < old_class_count or nc_student_total < old_class_count:
            continue

        # Classification channels are the LAST nc channels of each tensor.
        # Teacher has only old classes → last old_class_count channels.
        tc = tp[:, -old_class_count:, :, :]  # (B, old_C, H, W)

        # Student has old + new classes; old-class logits are channels
        # [-(old+new) .. -new] relative to end, i.e. skip the new-class tail.
        nc_new = nc_student_total - nc_teacher_total
        if nc_new < 0:
            # Should not happen for a properly extended model.
            nc_new = 0
        if nc_new > 0:
            sc = sp[:, -(old_class_count + nc_new) : -nc_new, :, :]
        else:
            sc = sp[:, -old_class_count:, :, :]

        # Guard against zero-element slices producing wrong dim.
        if sc.shape[1] != old_class_count or tc.shape[1] != old_class_count:
            continue

        B, C, H, W = sc.shape
        sc_flat = sc.permute(0, 2, 3, 1).reshape(-1, C)
        tc_flat = tc.permute(0, 2, 3, 1).reshape(-1, C)

        kd = F.kl_div(
            F.log_softmax(sc_flat / temperature, dim=1),
            F.softmax(tc_flat / temperature, dim=1),
            reduction="batchmean",
        )
        total_kd = total_kd + (kd * temperature * temperature)
        count += 1

    if count == 0:
        # No valid prediction scales — return a legal zero loss on the
        # same device as the inputs so backprop does not fail.
        return torch.tensor(0.0)

    return total_kd / count


# ---------------------------------------------------------------------------
# fallback training loop (no ultralytics, pure PyTorch)
# ---------------------------------------------------------------------------


def _train_pure_pytorch(
    config: dict[str, Any],
    output_dir: Path,
    base_model: Any,
) -> tuple[Path, list[dict[str, Any]], int, float]:
    """Fallback training using IncrementalTrainingWrapper + simple dataloader.

    This path is used when the ultralytics-based training path cannot run
    (e.g., missing data or dependency issues). It still exercises the
    complete KD/LwF pipeline with a small synthetic dataset.
    """
    t_start = time.perf_counter()

    exp = config["experiment"]
    train_cfg = config["training"]
    proxy = exp["proxy_split"]
    old_class_count = len(proxy["old_class_ids"])
    new_class_count = len(proxy["new_class_ids"])

    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
    except ImportError:
        raise RuntimeError(
            "PyTorch is required for fallback training. Install with: pip install torch"
        )

    from common.reproducibility import set_seed
    from incremental.distillation import (
        LwFLoss,
        IncrementalTrainingWrapper,
        clone_model_for_teacher,
        extend_yolo_head,
    )

    set_seed(exp["seed"])

    # --- Prepare models ----------------------------------------------------
    nn_module = getattr(base_model, "model", base_model)
    teacher_nn = clone_model_for_teacher(nn_module)
    extend_yolo_head(
        nn_module, old_class_count=old_class_count, added_class_count=new_class_count
    )
    student_nn = nn_module

    device_str = train_cfg.get("device", "cpu")
    try:
        if device_str == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    except Exception:
        device = torch.device("cpu")

    student_nn.to(device)
    teacher_nn.to(device)

    # --- Build optimizer ---------------------------------------------------
    epochs = train_cfg.get("epochs", 50)
    lr = train_cfg.get("learning_rate", 0.001)
    weight_decay = train_cfg.get("weight_decay", 0.0005)
    kd_alpha = train_cfg.get("kd_alpha", 0.5)
    kd_temperature = train_cfg.get("kd_temperature", 3.0)

    optimizer = optim.SGD(
        student_nn.parameters(), lr=lr, momentum=0.937, weight_decay=weight_decay
    )

    # --- Build loss --------------------------------------------------------
    lwf_loss = LwFLoss(
        old_class_count=old_class_count,
        alpha=kd_alpha,
        temperature=kd_temperature,
    )

    wrapper = IncrementalTrainingWrapper(
        student=student_nn,
        teacher=teacher_nn,
        loss_fn=lwf_loss,
        old_class_count=old_class_count,
    )

    # --- Synthetic dataloader for proxy smoke ------------------------------
    batch_size = train_cfg.get("batch_size", 8)
    imgsz = train_cfg.get("imgsz", 640)

    class _SyntheticYOLODataset(torch.utils.data.Dataset):
        """Minimal synthetic dataset for proxy pipeline validation.

        Generates random images and empty targets so the training loop
        can execute.  This is *only* used when real data is unavailable.
        """

        def __init__(self, num_samples: int = 32, img_size: int = 640):
            self.num_samples = num_samples
            self.img_size = img_size

        def __len__(self) -> int:
            return self.num_samples

        def __getitem__(self, idx: int) -> torch.Tensor:
            return torch.randn(3, self.img_size, self.img_size)

    synthetic = _SyntheticYOLODataset()
    dataloader = torch.utils.data.DataLoader(
        synthetic, batch_size=batch_size, shuffle=True
    )

    # --- Training loop -----------------------------------------------------
    convergence_log: list[dict[str, Any]] = []
    total_iterations = 0

    print(f"Fallback training: {epochs} epochs, device={device}")
    print("⚠️  Using synthetic data — results are for pipeline validation only.")

    for epoch in range(1, epochs + 1):
        epoch_losses: list[dict[str, float]] = []
        for batch in dataloader:
            batch = batch.to(device)
            losses = wrapper.train_step(batch, optimizer)
            epoch_losses.append(losses)
            total_iterations += 1

        avg_det = sum(d["detection"] for d in epoch_losses) / len(epoch_losses)
        avg_kd = sum(d["kd"] for d in epoch_losses) / len(epoch_losses)
        avg_total = sum(d["total"] for d in epoch_losses) / len(epoch_losses)

        convergence_log.append(
            {
                "epoch": epoch,
                "detection": avg_det,
                "kd": avg_kd,
                "total": avg_total,
            }
        )

        if epoch % max(1, epochs // 10) == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{epochs}  "
                f"det={avg_det:.4f}  kd={avg_kd:.4f}  total={avg_total:.4f}"
            )

    # --- Save checkpoint ---------------------------------------------------
    checkpoint_path = output_dir / "candidate_proxy_v1.pt"
    try:
        torch.save(
            {
                "model_state_dict": student_nn.state_dict(),
                "old_class_count": old_class_count,
                "new_class_count": new_class_count,
                "epoch": epochs,
                "seed": exp["seed"],
            },
            checkpoint_path,
        )
    except Exception as exc:
        print(f"Warning: Could not save checkpoint: {exc}")
        checkpoint_path.touch()

    training_time_ms = (time.perf_counter() - t_start) * 1000.0

    return checkpoint_path, convergence_log, total_iterations, training_time_ms


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Incremental training (KD/LwF)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML config (e.g. incremental/configs/no_old_data_v1.yaml)",
    )
    parser.add_argument(
        "--base-checkpoint",
        type=str,
        default=None,
        help="Path to the base YOLO checkpoint (.pt)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for candidate checkpoint and metadata",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate config and data only (no training)",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        default=False,
        help="Run synthetic smoke training with random data "
        "(ONLY for pipeline validation; results are NOT official)",
    )
    args = parser.parse_args(argv)

    # --- Load config --------------------------------------------------------
    config = _resolve_config(args.config, args.base_checkpoint, args.output_dir)
    output_dir = Path(config["output"]["dir"])
    official_preflight = (
        validate_official_incremental_preflight(config)
        if "official_round" in config
        else None
    )

    exp = config["experiment"]
    base_cfg = config["base_model"]
    proxy = exp["proxy_split"]

    print(f"Experiment : {exp['name']}")
    print(f"Method     : {exp['method']}")
    print(f"Seed       : {exp['seed']}")
    print(f"Proxy old  : {proxy['old_class_ids']}")
    print(f"Proxy new  : {proxy['new_class_ids']}")
    if official_preflight is None:
        print("⚠️  PROXY EXPERIMENT — results must NOT be registered as official")
    else:
        print(
            "Official data preflight: "
            f"{official_preflight['sensor_type']} -> {official_preflight['detector_id']} "
            f"({official_preflight['sample_count']} samples)"
        )
    print(f"    Data version: {exp['data_version']}")
    print(f"    Base model : {base_cfg.get('model_version', 'unknown')}")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "official_preflight" if official_preflight is not None else "proxy_config",
                    "preflight": official_preflight,
                },
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return

    if args.synthetic_smoke and official_preflight is not None:
        raise SystemExit(
            "--synthetic-smoke cannot be used with an official_round configuration"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load base model ----------------------------------------------------
    checkpoint = base_cfg.get("checkpoint")
    if not checkpoint:
        raise SystemExit(
            "No --base-checkpoint provided. "
            "Specify a base YOLO .pt file to start incremental training."
        )

    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise SystemExit(f"Base checkpoint not found: {checkpoint_path}")

    print(f"Base checkpoint: {checkpoint_path}")
    print(f"  SHA256: {_sha256_hex(checkpoint_path)}")

    try:
        from ultralytics import YOLO

        base_model = YOLO(str(checkpoint_path))
    except ImportError:
        raise SystemExit(
            "ultralytics is not installed. "
            "Install with: pip install ultralytics"
        )
    except Exception as exc:
        raise SystemExit(f"Failed to load base checkpoint: {exc}")

    # --- Train --------------------------------------------------------------
    checkpoint_path_out: Path
    convergence_log: list[dict[str, Any]]
    total_iterations: int
    training_time_ms: float
    backend: str
    official_eligible: bool
    promotable: bool

    if args.synthetic_smoke:
        # ---- Explicit synthetic smoke path ----------------------------------
        print("⚠️  SYNTHETIC SMOKE MODE — using random data for pipeline validation.")
        print("    Results are NOT representative of real model quality.")
        print("    Synthetic weights must NOT enter evaluation promotion path.")
        (
            checkpoint_path_out,
            convergence_log,
            total_iterations,
            training_time_ms,
        ) = _train_pure_pytorch(config, output_dir, base_model)
        backend = "synthetic_smoke"
        official_eligible = False
        promotable = False
    else:
        # ---- Real training path — no silent fallback ------------------------
        backend = "ultralytics"
        official_eligible = official_preflight is not None
        promotable = False  # official test evaluation is still required.
        try:
            (
                checkpoint_path_out,
                convergence_log,
                total_iterations,
                training_time_ms,
            ) = _train_with_ultralytics(config, output_dir, base_model)
        except Exception as exc:
            print(f"Real training failed: {exc}", file=sys.stderr)
            print(
                "Training aborted.  To run a synthetic smoke test for pipeline "
                "validation only, re-run with --synthetic-smoke.",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc

    # --- Save metadata ------------------------------------------------------
    meta = _save_metadata(
        output_dir,
        config,
        checkpoint_path_out,
        training_time_ms,
        convergence_log,
        total_iterations,
        backend=backend,
        official_eligible=official_eligible,
        promotable=promotable,
    )

    print()
    print("=" * 60)
    print("Training complete.")
    print(f"  Backend: {backend}")
    print(f"  Official eligible: {official_eligible}")
    print(f"  Promotable: {promotable}")
    print(f"  Candidate checkpoint: {checkpoint_path_out}")
    print(f"  SHA256: {meta['checkpoint_sha256']}")
    print(f"  Training time: {training_time_ms / 1000:.1f}s")
    print(f"  Total iterations: {total_iterations}")
    print(f"  Epochs recorded: {len(convergence_log)}")
    if convergence_log:
        final = convergence_log[-1]
        print(
            f"  Final losses: det={final['detection']:.4f}, "
            f"kd={final['kd']:.4f}, total={final['total']:.4f}"
        )
    print(f"  Candidate version: {meta['candidate_model_version']}")
    if official_preflight is None:
        print("⚠️  PROXY EXPERIMENT — do NOT register as official New-mAP50/KRR.")
    else:
        print("Official-data candidate still requires the later official test evaluation.")
    print("=" * 60)


if __name__ == "__main__":
    main()
