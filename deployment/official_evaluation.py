"""Validate official prediction directories and invoke the supplied evaluator unchanged."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Callable, Iterable, Mapping, Sequence


class OfficialEvaluationError(ValueError):
    """Raised when an official evaluation input cannot be trusted."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prediction_paths(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise OfficialEvaluationError(f"prediction directory does not exist: {directory}")
    nested = sorted(path for path in directory.rglob("*.txt") if path.parent != directory)
    if nested:
        raise OfficialEvaluationError(
            f"prediction directory contains nested .txt files that the official evaluator ignores: {nested[0]}"
        )
    paths = sorted((path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".txt"), key=lambda path: path.name)
    stems = [path.stem for path in paths]
    if len(stems) != len(set(stems)):
        raise OfficialEvaluationError(f"prediction directory contains duplicate file stems: {directory}")
    return {path.stem: path for path in paths}


def _validate_prediction_row(path: Path, line_number: int, text: str, class_count: int) -> None:
    parts = text.replace(",", " ").split()
    if len(parts) != 6:
        raise OfficialEvaluationError(f"{path} line {line_number} must contain six YOLO-confidence values")
    try:
        values = [float(item) for item in parts]
    except ValueError as exc:
        raise OfficialEvaluationError(f"{path} line {line_number} contains non-numeric content") from exc
    if not all(math.isfinite(value) for value in values):
        raise OfficialEvaluationError(f"{path} line {line_number} contains NaN or Infinity")
    label = values[0]
    if not label.is_integer() or not 0 <= int(label) < class_count:
        raise OfficialEvaluationError(
            f"{path} line {line_number} label {label!r} outside [0, {class_count - 1}]"
        )
    center_x, center_y, width, height, confidence = values[1:]
    if not 0.0 <= center_x <= 1.0 or not 0.0 <= center_y <= 1.0:
        raise OfficialEvaluationError(f"{path} line {line_number} center coordinates must be normalized to [0, 1]")
    if not 0.0 < width <= 1.0 or not 0.0 < height <= 1.0:
        raise OfficialEvaluationError(f"{path} line {line_number} width and height must be in (0, 1]")
    if not 0.0 <= confidence <= 1.0:
        raise OfficialEvaluationError(f"{path} line {line_number} confidence must be in [0, 1]")


def validate_prediction_directory(
    directory: str | Path,
    *,
    expected_stems: Iterable[str],
    class_count: int,
) -> dict[str, object]:
    """Require one flat, syntactically valid prediction file for every GT image."""

    root = Path(directory).resolve()
    expected = {str(stem) for stem in expected_stems}
    if not expected:
        raise OfficialEvaluationError("ground-truth directory contains no .txt files")
    paths = _prediction_paths(root)
    actual = set(paths)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise OfficialEvaluationError(f"missing prediction files: {', '.join(missing[:5])}")
    if extra:
        raise OfficialEvaluationError(f"unexpected prediction files: {', '.join(extra[:5])}")
    files: list[dict[str, str]] = []
    for stem in sorted(expected):
        path = paths[stem]
        for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig", errors="strict").splitlines(), start=1):
            line = raw.strip()
            if line and not line.startswith("#"):
                _validate_prediction_row(path, line_number, line, class_count)
        files.append({"name": path.name, "sha256": _sha256_file(path)})
    manifest = "\n".join(f"{item['name']}:{item['sha256']}" for item in files).encode("utf-8")
    return {"directory": str(root), "file_count": len(files), "sha256": hashlib.sha256(manifest).hexdigest()}


def _ground_truth_stems(directory: str | Path) -> set[str]:
    root = Path(directory).resolve()
    if not root.is_dir():
        raise OfficialEvaluationError(f"ground-truth directory does not exist: {root}")
    paths = [path for path in root.iterdir() if path.is_file() and path.suffix.lower() == ".txt"]
    if not paths:
        raise OfficialEvaluationError(f"ground-truth directory contains no .txt files: {root}")
    return {path.stem for path in paths}


def _load_evaluator(path: Path) -> ModuleType:
    specification = importlib.util.spec_from_file_location("xa_official_evaluator", path)
    if specification is None or specification.loader is None:
        raise OfficialEvaluationError(f"unable to load official evaluator: {path}")
    module = importlib.util.module_from_spec(specification)
    previous = sys.modules.get(specification.name)
    # Dataclasses with postponed annotations resolve their owner via sys.modules.
    sys.modules[specification.name] = module
    try:
        specification.loader.exec_module(module)
        if not callable(getattr(module, "evaluate_all", None)):
            raise OfficialEvaluationError("official evaluator must expose evaluate_all")
    except BaseException:
        if previous is None:
            sys.modules.pop(specification.name, None)
        else:
            sys.modules[specification.name] = previous
        raise
    return module


def evaluate_official_submission(
    *,
    official_script: str | Path,
    expected_script_sha256: str | None,
    base_gt_dir: str | Path,
    old_base_predictions: str | Path,
    new_base_predictions: str | Path,
    incremental_gt_dir: str | Path,
    new_incremental_predictions: str | Path,
    names: Sequence[str],
    old_classes: Sequence[int],
    new_classes: Sequence[int],
    fps: float | None,
) -> dict[str, object]:
    """Run the organizer-supplied scoring algorithm after validating its exact inputs."""

    script = Path(official_script).resolve()
    if not script.is_file():
        raise OfficialEvaluationError(f"official evaluator does not exist: {script}")
    script_hash = _sha256_file(script)
    if expected_script_sha256 is not None and script_hash.lower() != expected_script_sha256.lower():
        raise OfficialEvaluationError("official evaluator SHA256 does not match the expected value")
    class_count = len(names)
    if class_count == 0:
        raise OfficialEvaluationError("names must contain at least one class")
    base_stems = _ground_truth_stems(base_gt_dir)
    incremental_stems = _ground_truth_stems(incremental_gt_dir)
    inventories = {
        "old_base": validate_prediction_directory(old_base_predictions, expected_stems=base_stems, class_count=class_count),
        "new_base": validate_prediction_directory(new_base_predictions, expected_stems=base_stems, class_count=class_count),
        "new_incremental": validate_prediction_directory(
            new_incremental_predictions, expected_stems=incremental_stems, class_count=class_count
        ),
    }
    evaluator = _load_evaluator(script)
    evaluate_all: Callable[..., Mapping[str, object]] = evaluator.evaluate_all
    result = evaluate_all(
        base_gt_dir=str(Path(base_gt_dir).resolve()),
        old_model_base_predictions=str(Path(old_base_predictions).resolve()),
        new_model_base_predictions=str(Path(new_base_predictions).resolve()),
        incremental_gt_dir=str(Path(incremental_gt_dir).resolve()),
        new_model_incremental_predictions=str(Path(new_incremental_predictions).resolve()),
        names=list(names),
        old_classes=list(old_classes),
        new_classes=list(new_classes),
        fps=fps,
    )
    if not isinstance(result, Mapping):
        raise OfficialEvaluationError("official evaluator returned a non-mapping result")
    return {
        "official_script": {"path": str(script), "sha256": script_hash},
        "prediction_inventories": inventories,
        "result": dict(result),
    }
