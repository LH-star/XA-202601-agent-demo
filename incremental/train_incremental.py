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

from incremental.base_checkpoint import verify_registered_checkpoint


_OFFICIAL_VALIDATION_POLICY = {
    "strategy": "stratified_holdout_v1",
    "fraction": 0.2,
    "seed": 20260705,
}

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
    """Refuse base data; allow old labels only on the official R2 route."""
    from incremental.data_config import _validate_training_stages

    proxy = config.get("experiment", {}).get("proxy_split", {})
    old_ids = set(proxy.get("old_class_ids", []))
    incremental_data = config.get("incremental_data", {})
    class_filter = set(incremental_data.get("class_filter", []))
    _validate_training_stages(set(incremental_data.get("stage_filter", [])))
    if "official_round" in config:
        validate_official_incremental_preflight(config)
        return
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
    if incremental_data.get("class_filter") != [0, 1, 2, 3, 4, 5]:
        raise SystemExit("official Round 1 class_filter must be [0, 1, 2, 3, 4, 5]")
    if incremental_data.get("stage_filter") != ["incremental_round_1"]:
        raise SystemExit("official Round 1 stage_filter must be [incremental_round_1]")
    if incremental_data.get("validation") != _OFFICIAL_VALIDATION_POLICY:
        raise SystemExit(
            "official Round 1 validation must use the frozen "
            "stratified_holdout_v1 policy (fraction=0.2, seed=20260705)"
        )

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

    preprocessing = config.get("preprocessing", {})
    if not isinstance(preprocessing, dict):
        raise SystemExit("preprocessing must be a mapping")
    image_process_mode = preprocessing.get("mode", "raw")
    from data_pipeline.image_processing import PROCESS_MODES

    if image_process_mode not in PROCESS_MODES:
        raise SystemExit("official Round 1 preprocessing.mode is not supported")
    runtime_mode = preprocessing.get("runtime_mode", image_process_mode)
    if runtime_mode not in PROCESS_MODES:
        raise SystemExit("official Round 1 preprocessing.runtime_mode is not supported")
    base_mode = base_model.get("preprocessing_mode", "unknown")
    if base_mode != "unknown" and base_mode not in PROCESS_MODES:
        raise SystemExit("official Round 1 base_model.preprocessing_mode is not supported")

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
        if not sample.image_path.is_file() or not sample.label_path.is_file():
            raise SystemExit("official Round 1 manifest references a missing image or label")
        labels = parse_yolo_label(sample.label_path, class_count=6)
        if {box.class_id for box in labels} != set(sample.class_ids):
            raise SystemExit(
                "official Round 1 prepared label class IDs disagree with manifest provenance; "
                "run fresh preparation into a new output directory"
            )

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


def _load_validation_split_evidence(output_dir: Path) -> dict[str, Any]:
    data_yaml_path = output_dir / "incremental_data.yaml"
    try:
        data_config = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise RuntimeError("official candidate is missing resolved validation evidence") from exc
    if not isinstance(data_config, dict):
        raise RuntimeError("official candidate validation evidence must be a mapping")
    evidence = data_config.get("validation_split")
    expected_fields = {
        "strategy",
        "fraction",
        "seed",
        "train_images",
        "val_images",
        "train_class_ids",
        "val_class_ids",
        "train_list_sha256",
        "val_list_sha256",
    }
    if not isinstance(evidence, dict) or set(evidence) != expected_fields:
        raise RuntimeError("official candidate validation evidence is incomplete")
    if (
        evidence.get("strategy") != _OFFICIAL_VALIDATION_POLICY["strategy"]
        or evidence.get("fraction") != _OFFICIAL_VALIDATION_POLICY["fraction"]
        or evidence.get("seed") != _OFFICIAL_VALIDATION_POLICY["seed"]
    ):
        raise RuntimeError("official candidate validation evidence policy is inconsistent")
    for field in ("train_images", "val_images"):
        value = evidence.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise RuntimeError(f"official candidate validation evidence has invalid {field}")
    train_classes = evidence.get("train_class_ids")
    val_classes = evidence.get("val_class_ids")
    if (
        not isinstance(train_classes, list)
        or any(isinstance(value, bool) or not isinstance(value, int) for value in train_classes)
        or train_classes != val_classes
        or not {4, 5}.issubset(train_classes)
    ):
        raise RuntimeError("official candidate validation evidence has incomplete class coverage")

    resolved_lists: dict[str, Path] = {}
    split_members: dict[str, set[Path]] = {}
    for split in ("train", "val"):
        raw_path = data_config.get(split)
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise RuntimeError(f"official candidate validation evidence is missing {split} list")
        list_path = Path(raw_path)
        if not list_path.is_absolute():
            list_path = (data_yaml_path.parent / list_path).resolve()
        if not list_path.is_file():
            raise RuntimeError(f"official candidate validation evidence {split} list is missing")
        expected_digest = evidence.get(f"{split}_list_sha256")
        if (
            not isinstance(expected_digest, str)
            or len(expected_digest) != 64
            or any(character not in "0123456789abcdef" for character in expected_digest)
            or _sha256_hex(list_path) != expected_digest
        ):
            raise RuntimeError(f"official candidate validation evidence {split} list hash mismatch")
        resolved_lists[split] = list_path.resolve()
        try:
            raw_members = [
                line.strip()
                for line in list_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, UnicodeError) as exc:
            raise RuntimeError(
                f"official candidate validation evidence {split} list is unreadable"
            ) from exc
        declared_count = evidence[f"{split}_images"]
        if len(raw_members) != declared_count:
            raise RuntimeError(
                f"official candidate validation evidence {split} image count mismatch"
            )
        members = {
            (Path(member) if Path(member).is_absolute() else list_path.parent / member).resolve()
            for member in raw_members
        }
        if len(members) != len(raw_members):
            raise RuntimeError(
                f"official candidate validation evidence {split} list contains duplicates"
            )
        split_members[split] = members
    if resolved_lists["train"] == resolved_lists["val"]:
        raise RuntimeError("official candidate train and validation lists must be independent")
    if split_members["train"] & split_members["val"]:
        raise RuntimeError("official candidate validation evidence contains overlapping samples")
    return dict(evidence)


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
    training_evidence: Any | None = None,
) -> dict[str, Any]:
    exp = config.get("experiment", {})
    base_cfg = config.get("base_model", {})
    base_sha256 = None
    base_checkpoint = base_cfg.get("checkpoint")
    if base_checkpoint:
        base_path = Path(base_checkpoint)
        if base_path.is_file():
            base_sha256 = _sha256_hex(base_path)

    preprocessing = config.get("preprocessing", {})
    if not isinstance(preprocessing, dict):
        preprocessing = {}
    incremental_mode = str(preprocessing.get("mode", "raw"))
    runtime_mode = str(preprocessing.get("runtime_mode", incremental_mode))
    base_mode = str(base_cfg.get("preprocessing_mode", "unknown"))
    validation_split = (
        _load_validation_split_evidence(output_dir) if official_eligible else None
    )

    meta = {
        "experiment": exp.get("name"),
        "method": exp.get("method"),
        "seed": exp.get("seed"),
        "data_version": exp.get("data_version"),
        "base_model_version": base_cfg.get("model_version"),
        "base_model_sha256": base_sha256,
        # Keep this alias for older handoff consumers. New consumers use the
        # explicit three-stage record below.
        "image_process_mode": incremental_mode,
        "preprocessing": {
            "base_train_mode": base_mode,
            "incremental_train_mode": incremental_mode,
            "runtime_mode": runtime_mode,
            "evidence": "declared",
        },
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
    if training_evidence is not None:
        meta.update(training_evidence.to_metadata())
    if validation_split is not None:
        meta["validation_split"] = validation_split
    meta_path = output_dir / "training_metadata.json"
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Metadata saved to {meta_path}")
    return meta


# ---------------------------------------------------------------------------
# training loop (ultralytics-based)
# ---------------------------------------------------------------------------


def _train_with_ultralytics(
    config: dict[str, Any],
    output_dir: Path,
    base_model: Any,
    *,
    verified_checkpoint: Any | None = None,
) -> tuple[Path, list[dict[str, Any]], int, float, Any]:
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
    incremental_data = config.get("incremental_data", {})
    validation = incremental_data.get("validation")
    validation_fraction = validation.get("fraction") if isinstance(validation, dict) else None
    validation_seed = validation.get("seed") if isinstance(validation, dict) else None

    data_summary = build_proxy_data_yaml(
        manifest_path=manifest_path,
        output_path=data_yaml_path,
        new_class_ids=set(proxy["new_class_ids"]),
        old_class_ids=set(proxy["old_class_ids"]),
        stage_filter=set(
            config.get("incremental_data", {}).get("stage_filter", [])
        ),
        class_names=_configured_class_names(config.get("incremental_data", {})),
        image_process_mode=str(config.get("preprocessing", {}).get("mode", "raw")),
        sensor_type=str(config.get("official_round", {}).get("sensor_type", "")) or None,
        preserve_old_labels=isinstance(config.get("official_round"), dict),
        validation_fraction=validation_fraction,
        validation_seed=validation_seed,
    )
    print(f"Incremental data YAML: {data_yaml_path}")
    print(f"  Train images : {data_summary['train_images']}")
    print(f"  Val images   : {data_summary['val_images']}")
    print(f"  Missing      : {len(data_summary['missing'])}")
    print(f"  Total classes: {data_summary['total_classes']}")

    if data_summary["train_images"] == 0:
        raise RuntimeError(
            "No training images found for the official incremental round. "
            "Audit the released incremental manifest, then check that "
            f"new_class_ids={proxy['new_class_ids']} samples exist in the selected stage."
        )
    if validation is not None and data_summary["val_images"] == 0:
        raise RuntimeError("Independent R2 validation split contains no images")

    # --- Prepare student model with extended head --------------------------
    from incremental.distillation import extend_yolo_head

    nn_module = getattr(base_model, "model", base_model)

    print(f"Extending head: {old_class_count} → {total_classes} classes")
    extend_yolo_head(
        nn_module, old_class_count=old_class_count, added_class_count=new_class_count
    )

    student_nn = nn_module

    # --- Set seed ----------------------------------------------------------
    from common.reproducibility import set_seed

    set_seed(exp["seed"])

    # Wrap the student nn.Module back into a YOLO object for training
    base_model.model = student_nn
    student = base_model

    from incremental.ultralytics_kd import run_distillation_training

    try:
        import ultralytics
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is required for training. Install detection/requirements.txt"
        ) from exc

    device_str = str(train_cfg.get("device", "cpu"))
    epochs = int(train_cfg.get("epochs", 50))
    batch_size = int(train_cfg.get("batch_size", 8))
    lr = float(train_cfg.get("learning_rate", 0.001))
    weight_decay = float(train_cfg.get("weight_decay", 0.0005))
    imgsz = int(train_cfg.get("imgsz", 640))
    distillation_backend = train_cfg.get(
        "distillation_backend", "ultralytics_feature_distillation"
    )
    if distillation_backend != "ultralytics_feature_distillation":
        raise RuntimeError(f"unsupported formal distillation backend: {distillation_backend}")
    distillation_weight = float(
        train_cfg.get("distillation_weight", train_cfg.get("kd_alpha", 0.5))
    )
    checkpoint_value = config.get("base_model", {}).get("checkpoint")
    teacher_checkpoint = (
        verified_checkpoint.path
        if verified_checkpoint is not None
        else Path(str(checkpoint_value)).resolve()
    )

    print(f"Device: {device_str}")
    print(f"Starting training: {epochs} epochs, batch={batch_size}, lr={lr}")
    evidence = run_distillation_training(
        yolo_model=student,
        student_model=student_nn,
        teacher_checkpoint=teacher_checkpoint,
        distillation_weight=distillation_weight,
        train_kwargs={
            "data": str(data_yaml_path),
            "epochs": epochs,
            "batch": batch_size,
            "lr0": lr,
            "weight_decay": weight_decay,
            "imgsz": imgsz,
            "device": device_str,
            "workers": 0,
            "verbose": True,
            "exist_ok": True,
            "project": str(output_dir.parent),
            "name": output_dir.name,
            "mosaic": 0.0,
            "mixup": 0.0,
            "copy_paste": 0.0,
        },
        ultralytics_version=ultralytics.__version__,
    )
    convergence_log = evidence.convergence_log()
    total_iterations = evidence.kd_step_count

    # --- Save checkpoint ---------------------------------------------------
    checkpoint_path = output_dir / _candidate_artifact_name(config)

    student.save(str(checkpoint_path))

    training_time_ms = (time.perf_counter() - t_start) * 1000.0

    return checkpoint_path, convergence_log, total_iterations, training_time_ms, evidence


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
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("configs/model_registry.yaml"),
        help="Model registry used to verify formal base checkpoint identity",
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

    verified_checkpoint = None
    if official_preflight is not None:
        verified_checkpoint = verify_registered_checkpoint(
            model_version=str(base_cfg.get("model_version", "")),
            checkpoint_path=checkpoint_path,
            registry_path=args.registry,
        )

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

    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Train --------------------------------------------------------------
    checkpoint_path_out: Path
    convergence_log: list[dict[str, Any]]
    total_iterations: int
    training_time_ms: float
    backend: str
    official_eligible: bool
    promotable: bool
    training_evidence: Any | None = None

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
                training_evidence,
            ) = _train_with_ultralytics(
                config,
                output_dir,
                base_model,
                verified_checkpoint=verified_checkpoint,
            )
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
        training_evidence=training_evidence,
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
