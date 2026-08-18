"""Development-only planning and ranking for scene-model candidates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Iterable

from scene_understanding.group_validation import build_development_group_folds


_CANDIDATE_IDS = ("scene_baseline", "scene_robust_intensity")


class CandidateExperimentError(ValueError):
    """Raised when candidate metrics cannot form an auditable ranking."""


@dataclass(frozen=True, slots=True)
class CandidateFoldMetrics:
    candidate_id: str
    fold_index: int
    macro_f1: float
    ir_air_recall: float

    def __post_init__(self) -> None:
        if self.candidate_id not in _CANDIDATE_IDS:
            raise CandidateExperimentError("unknown scene candidate")
        if self.fold_index < 0:
            raise CandidateExperimentError("fold_index must be non-negative")
        for value in (self.macro_f1, self.ir_air_recall):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise CandidateExperimentError("candidate metrics must be finite")
            if not 0.0 <= float(value) <= 1.0:
                raise CandidateExperimentError("candidate metrics must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class CandidateSummary:
    candidate_id: str
    mean_macro_f1: float
    minimum_macro_f1: float
    mean_ir_air_recall: float
    fold_count: int


def summarize_candidate_folds(
    reports: Iterable[CandidateFoldMetrics], *, expected_fold_count: int
) -> tuple[CandidateSummary, ...]:
    """Rank complete candidate fold reports without making a promotion decision."""
    if expected_fold_count <= 0:
        raise CandidateExperimentError("expected_fold_count must be positive")
    by_candidate: dict[str, list[CandidateFoldMetrics]] = {}
    for report in reports:
        by_candidate.setdefault(report.candidate_id, []).append(report)
    summaries: list[CandidateSummary] = []
    for candidate_id in _CANDIDATE_IDS:
        values = by_candidate.get(candidate_id, [])
        if len(values) != expected_fold_count or {value.fold_index for value in values} != set(range(expected_fold_count)):
            raise CandidateExperimentError("each candidate must provide every development fold exactly once")
        summaries.append(
            CandidateSummary(
                candidate_id=candidate_id,
                mean_macro_f1=sum(value.macro_f1 for value in values) / expected_fold_count,
                minimum_macro_f1=min(value.macro_f1 for value in values),
                mean_ir_air_recall=sum(value.ir_air_recall for value in values) / expected_fold_count,
                fold_count=expected_fold_count,
            )
        )
    return tuple(
        sorted(
            summaries,
            key=lambda value: (
                -value.mean_macro_f1,
                -value.minimum_macro_f1,
                -value.mean_ir_air_recall,
                value.candidate_id,
            ),
        )
    )


def fold_dataset_indices(
    rows: Iterable[dict[str, str]], filenames: tuple[str, ...]
) -> tuple[int, ...]:
    """Map a fold's approved filenames to scene-manifest dataset indices."""
    materialized_rows = list(rows)
    by_filename = {Path(row["image_path"]).name: index for index, row in enumerate(materialized_rows)}
    if len(by_filename) != len(materialized_rows):
        raise CandidateExperimentError("scene manifest contains duplicate filenames")
    indices: list[int] = []
    for filename in filenames:
        if filename not in by_filename:
            raise CandidateExperimentError("unknown scene-manifest filename")
        indices.append(by_filename[filename])
    return tuple(indices)


def run_development_candidates(
    *,
    config_path: str | Path,
    split_manifest_path: str | Path,
    output_path: str | Path,
    fold_count: int = 3,
    seed: int = 20260705,
    epochs: int | None = None,
) -> dict[str, object]:
    """Train candidates on development folds only and write a ranking report."""
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score, recall_score
    from torch.utils.data import DataLoader, Subset

    from data_pipeline.dataset import MultiModalManifestDataset
    from scene_understanding.experiment import load_scene_config
    from scene_understanding.model import build_scene_model
    from scene_understanding.preprocessing import build_scene_candidate_train_transform, build_scene_evaluation_transform
    from scene_understanding.train import set_scene_seed

    config = load_scene_config(config_path)
    folds = build_development_group_folds(
        split_manifest_path,
        fold_count=fold_count,
        seed=seed,
    )
    classes = {label: index for index, label in enumerate(config.classes)}
    results: list[CandidateFoldMetrics] = []
    actual_epochs = config.epochs if epochs is None else epochs
    if actual_epochs <= 0:
        raise CandidateExperimentError("epochs must be positive")

    # Dataset construction reads manifest rows only. Subsets below contain the
    # development filenames emitted by group_validation, so no test image is loaded.
    train_datasets = {
        candidate_id: MultiModalManifestDataset(
            config.manifest_path,
            mode="classification",
            transform=build_scene_candidate_train_transform(candidate_id),
            scene_to_index=classes,
        )
        for candidate_id in _CANDIDATE_IDS
    }
    evaluation_dataset = MultiModalManifestDataset(
        config.manifest_path,
        mode="classification",
        transform=build_scene_evaluation_transform(),
        scene_to_index=classes,
    )

    for candidate_offset, candidate_id in enumerate(_CANDIDATE_IDS):
        for fold in folds:
            job_seed = seed + candidate_offset * 100 + fold.fold_index
            set_scene_seed(job_seed)
            train_data = train_datasets[candidate_id]
            train_indices = fold_dataset_indices(train_data.rows, fold.training_filenames)
            validation_indices = fold_dataset_indices(
                evaluation_dataset.rows,
                fold.validation_filenames,
            )
            train_loader = DataLoader(
                Subset(train_data, train_indices),
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                generator=torch.Generator().manual_seed(job_seed),
            )
            validation_loader = DataLoader(
                Subset(evaluation_dataset, validation_indices),
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
            )
            device = torch.device(config.device)
            model = build_scene_model(num_classes=len(config.classes), input_channels=1).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
            criterion = nn.CrossEntropyLoss()
            best: CandidateFoldMetrics | None = None
            for _ in range(actual_epochs):
                model.train()
                for batch in train_loader:
                    optimizer.zero_grad()
                    loss = criterion(model(batch["image"].to(device)), batch["target"].to(device))
                    loss.backward()
                    optimizer.step()
                model.eval()
                labels: list[int] = []
                predictions: list[int] = []
                air_labels: list[int] = []
                air_predictions: list[int] = []
                with torch.inference_mode():
                    for batch in validation_loader:
                        prediction = model(batch["image"].to(device)).argmax(dim=1).cpu().tolist()
                        target = batch["target"].tolist()
                        labels.extend(target)
                        predictions.extend(prediction)
                        for value, predicted, scene, sensor in zip(
                            target,
                            prediction,
                            batch["scene_label"],
                            batch["sensor_type"],
                        ):
                            if scene == "air" and sensor == "IR":
                                air_labels.append(value)
                                air_predictions.append(predicted)
                metric = CandidateFoldMetrics(
                    candidate_id,
                    fold.fold_index,
                    float(f1_score(labels, predictions, average="macro")),
                    (
                        float(
                            recall_score(
                                air_labels,
                                air_predictions,
                                labels=[classes["air"]],
                                average="macro",
                                zero_division=0,
                            )
                        )
                        if air_labels
                        else 0.0
                    ),
                )
                if best is None or metric.macro_f1 > best.macro_f1:
                    best = metric
            assert best is not None
            results.append(best)
    summaries = summarize_candidate_folds(results, expected_fold_count=len(folds))
    report: dict[str, object] = {
        "status": "completed_development_only",
        "split_manifest_path": Path(split_manifest_path).as_posix(),
        "seed": seed,
        "test_used": False,
        "epochs": actual_epochs,
        "fold_count": len(folds),
        "fold_metrics": [asdict(value) for value in results],
        "ranking": [asdict(value) for value in summaries],
        "selected_candidate_id": summaries[0].candidate_id,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def write_candidate_dry_run_report(
    *,
    split_manifest_path: str | Path,
    output_path: str | Path,
    fold_count: int = 3,
    seed: int = 20260705,
) -> dict[str, object]:
    """Write a pre-training plan proving that candidate jobs exclude test rows."""
    folds = build_development_group_folds(split_manifest_path, fold_count=fold_count, seed=seed)
    jobs = [
        {
            "candidate_id": candidate_id,
            "fold_index": fold.fold_index,
            "training_samples": len(fold.training_filenames),
            "validation_samples": len(fold.validation_filenames),
            "validation_group_keys": [list(key) for key in fold.validation_group_keys],
        }
        for candidate_id in _CANDIDATE_IDS
        for fold in folds
    ]
    report: dict[str, object] = {
        "status": "dry_run",
        "split_manifest_path": Path(split_manifest_path).as_posix(),
        "seed": seed,
        "fold_count": fold_count,
        "candidate_ids": list(_CANDIDATE_IDS),
        "job_count": len(jobs),
        "test_used": False,
        "jobs": jobs,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
