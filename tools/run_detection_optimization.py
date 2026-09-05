"""Run the validation-only detector optimization workflow."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import Mapping, Sequence

import yaml

from detection.optimization import (
    DetectionOptimizationError,
    build_execution_plan,
    compare_candidates,
    load_optimization_matrix,
    train_candidate,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = Path("artifacts/experiments/detection_optimization_v1")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)

    plan = operations.add_parser("plan")
    plan.add_argument("--matrix", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--skip-dataset-check", action="store_true")
    plan.add_argument("--overwrite-artifacts", action="store_true")

    train = operations.add_parser("train")
    train.add_argument("--matrix", type=Path, required=True)
    train.add_argument("--candidate", required=True)
    train.add_argument("--device")
    train.add_argument("--batch", type=int)
    train.add_argument("--workers", type=int)

    compare = operations.add_parser("compare")
    compare.add_argument("--matrix", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--overwrite-artifacts", action="store_true")
    return parser


def _lstat_if_exists(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _is_link_or_reparse(metadata: object) -> bool:
    mode = metadata.st_mode  # type: ignore[attr-defined]
    if stat.S_ISLNK(mode):
        return True
    attributes = getattr(metadata, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(reparse_flag and attributes & reparse_flag)


def _require_directory(path: Path, name: str) -> os.stat_result:
    metadata = _lstat_if_exists(path)
    if metadata is None:
        try:
            path.mkdir()
        except FileExistsError:
            pass
        metadata = _lstat_if_exists(path)
    if metadata is None:
        raise OSError(f"cannot create {name}: {path}")
    if _is_link_or_reparse(metadata):
        raise DetectionOptimizationError(
            f"output path must not contain a link or reparse point: {path}"
        )
    if not stat.S_ISDIR(metadata.st_mode):
        raise DetectionOptimizationError(f"output parent is not a directory: {path}")
    return metadata


def _absolute_output_path(requested: Path) -> tuple[Path, Path]:
    repository = Path(os.path.abspath(REPOSITORY_ROOT))
    report_root = repository / REPORT_ROOT
    candidate = requested if requested.is_absolute() else repository / requested
    output = Path(os.path.abspath(candidate))
    try:
        relative = output.relative_to(report_root)
    except ValueError as exc:
        raise DetectionOptimizationError(
            f"output must be a JSON report strictly below {REPORT_ROOT.as_posix()}/"
        ) from exc
    if not relative.parts or output.suffix != ".json":
        raise DetectionOptimizationError(
            f"output must be a JSON report strictly below {REPORT_ROOT.as_posix()}/"
        )
    return output, report_root


def _ensure_safe_parent(output: Path, report_root: Path) -> None:
    repository = Path(os.path.abspath(REPOSITORY_ROOT))
    repository_metadata = _lstat_if_exists(repository)
    if repository_metadata is None:
        raise DetectionOptimizationError(
            f"repository root is not a directory: {repository}"
        )
    if _is_link_or_reparse(repository_metadata):
        raise DetectionOptimizationError(
            f"repository root must not be a link or reparse point: {repository}"
        )
    if not stat.S_ISDIR(repository_metadata.st_mode):
        raise DetectionOptimizationError(
            f"repository root is not a directory: {repository}"
        )

    current = repository
    for part in REPORT_ROOT.parts:
        current = current / part
        _require_directory(current, "fixed report root")

    relative_parent = output.parent.relative_to(report_root)
    for part in relative_parent.parts:
        current = current / part
        _require_directory(current, "output parent")

    resolved_report_root = report_root.resolve(strict=True)
    resolved_parent = output.parent.resolve(strict=True)
    if resolved_parent != resolved_report_root and not resolved_parent.is_relative_to(
        resolved_report_root
    ):
        raise DetectionOptimizationError(
            f"output parent escapes {REPORT_ROOT.as_posix()}/"
        )


def _same_file(metadata: os.stat_result, current: os.stat_result) -> bool:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
    ) == (
        current.st_dev,
        current.st_ino,
        current.st_mode,
    )


def _prepare_output(
    requested: Path,
    *,
    overwrite: bool,
) -> tuple[Path, Path, os.stat_result | None]:
    output, report_root = _absolute_output_path(requested)
    _ensure_safe_parent(output, report_root)
    metadata = _lstat_if_exists(output)
    if metadata is not None:
        if _is_link_or_reparse(metadata) or not stat.S_ISREG(metadata.st_mode):
            raise DetectionOptimizationError(
                f"output must be a regular non-link report file: {output}"
            )
        if not overwrite:
            raise DetectionOptimizationError(
                f"refusing existing report without --overwrite-artifacts: {output}"
            )
    return output, report_root, metadata


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-standard JSON constant: {value}")


def _serialize_json(payload: Mapping[str, object], *, indent: int | None) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
        separators=(",", ":") if indent is None else None,
    ) + "\n"


def _write_report(
    output: Path,
    report_root: Path,
    original: os.stat_result | None,
    payload: Mapping[str, object],
) -> None:
    serialized = _serialize_json(payload, indent=2)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())

        read_back = json.loads(
            temporary.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
        if read_back != payload:
            raise DetectionOptimizationError(
                "temporary report does not match the operation result"
            )

        _ensure_safe_parent(output, report_root)
        current = _lstat_if_exists(output)
        if original is None:
            if current is not None:
                raise DetectionOptimizationError(
                    f"output appeared before atomic promotion: {output}"
                )
        elif current is None or not _same_file(original, current):
            raise DetectionOptimizationError(
                f"existing report changed before atomic promotion: {output}"
            )
        if current is not None and (
            _is_link_or_reparse(current) or not stat.S_ISREG(current.st_mode)
        ):
            raise DetectionOptimizationError(
                f"output is no longer a regular non-link report file: {output}"
            )

        os.replace(temporary, output)
        temporary = None
        promoted = _lstat_if_exists(output)
        if promoted is None or _is_link_or_reparse(promoted) or not stat.S_ISREG(
            promoted.st_mode
        ):
            raise DetectionOptimizationError(
                f"atomic promotion did not create a regular report: {output}"
            )
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def _display_path(value: object) -> str:
    path = Path(value)  # type: ignore[arg-type]
    repository = Path(os.path.abspath(REPOSITORY_ROOT))
    absolute = path if path.is_absolute() else repository / path
    absolute = Path(os.path.abspath(absolute))
    try:
        return absolute.relative_to(repository).as_posix()
    except ValueError:
        name = path.name
        return f"<external-path>/{name}" if name else "<external-path>"


def _replace_path_variant(message: str, variant: str, replacement: str) -> str:
    if not variant:
        return message
    return re.sub(re.escape(variant), lambda _match: replacement, message, flags=re.I)


def _input_path_variants(path: Path) -> set[str]:
    repository = Path(os.path.abspath(REPOSITORY_ROOT))
    absolute = path if path.is_absolute() else repository / path
    absolute = Path(os.path.abspath(absolute))
    return {
        str(path),
        path.as_posix(),
        str(absolute),
        absolute.as_posix(),
    }


def _sanitize_error(exc: BaseException, args: argparse.Namespace) -> str:
    message = str(exc)
    repository = Path(os.path.abspath(REPOSITORY_ROOT))
    for variant in sorted(
        {str(repository), repository.as_posix()},
        key=len,
        reverse=True,
    ):
        message = _replace_path_variant(message, variant, ".")

    for name in ("matrix", "output"):
        value = getattr(args, name, None)
        if value is None:
            continue
        path = Path(value)
        replacement = _display_path(path)
        if not replacement.startswith("<external-path>"):
            continue
        for variant in sorted(_input_path_variants(path), key=len, reverse=True):
            message = _replace_path_variant(message, variant, replacement)
    return message.replace("\\", "/")


def _run(args: argparse.Namespace) -> dict[str, object]:
    matrix = load_optimization_matrix(args.matrix)
    if args.operation == "plan":
        output, report_root, original = _prepare_output(
            args.output,
            overwrite=args.overwrite_artifacts,
        )
        with redirect_stdout(sys.stderr):
            summary = build_execution_plan(
                matrix,
                require_datasets=not args.skip_dataset_check,
            )
        _write_report(output, report_root, original, summary)
        return {
            "ok": True,
            "operation": "plan",
            "output": _display_path(output),
            "summary": summary,
        }
    if args.operation == "train":
        with redirect_stdout(sys.stderr):
            result = train_candidate(
                matrix,
                args.candidate,
                device=args.device,
                batch=args.batch,
                workers=args.workers,
            )
        effective_execution = result.report["optimization"]["effective_execution"]
        return {
            "ok": True,
            "operation": "train",
            "candidate_id": args.candidate,
            "weight_path": _display_path(result.weight_path),
            "metrics_path": _display_path(result.metrics_path),
            "selection_split": "val",
            "test_used": False,
            "effective_execution": effective_execution,
        }
    output, report_root, original = _prepare_output(
        args.output,
        overwrite=args.overwrite_artifacts,
    )
    with redirect_stdout(sys.stderr):
        summary = compare_candidates(matrix)
    _write_report(output, report_root, original, summary)
    return {
        "ok": True,
        "operation": "compare",
        "output": _display_path(output),
        "summary": summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run one optimization operation and emit exactly one JSON result object."""
    args = _parser().parse_args(argv)
    try:
        result = _run(args)
        output = _serialize_json(result, indent=None)
    except (
        DetectionOptimizationError,
        OSError,
        UnicodeError,
        yaml.YAMLError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        output = _serialize_json(
            {
                "ok": False,
                "operation": args.operation,
                "error": _sanitize_error(exc, args),
            },
            indent=None,
        )
        sys.stdout.write(output)
        return 2
    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
