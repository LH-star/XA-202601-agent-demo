"""Write official YOLO-with-confidence labels and measure full disk-to-file inference."""

from __future__ import annotations

from collections.abc import Mapping
import math
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable
from uuid import uuid4

import numpy as np

from common.contracts import DetectionResult, ImageInput


_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
_INCLUDED_STAGES = ["image_decode", "pipeline", "yolo_result_write"]


class SubmissionError(ValueError):
    """Raised when an official submission artifact cannot be safely produced."""


ImageLoader = Callable[[Path, str], ImageInput]


def discover_submission_images(input_root: str | Path) -> tuple[Path, ...]:
    """Return a deterministic recursive list of supported input images."""

    root = Path(input_root).resolve()
    if not root.is_dir():
        raise SubmissionError(f"input_root must be an existing directory: {root}")
    images = tuple(sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES),
        key=lambda path: path.relative_to(root).as_posix().lower(),
    ))
    if not images:
        raise SubmissionError(f"input_root contains no supported images: {root}")
    return images


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_inventory(input_root: Path, paths: tuple[Path, ...]) -> dict[str, object]:
    files = [
        {"path": path.relative_to(input_root).as_posix(), "sha256": _sha256_file(path)}
        for path in paths
    ]
    encoded = json.dumps(files, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return {"image_count": len(files), "files": files, "sha256": hashlib.sha256(encoded).hexdigest()}


def _prepare_output_root(input_root: Path, output_root: Path) -> None:
    if output_root == input_root or input_root in output_root.parents or output_root in input_root.parents:
        raise SubmissionError("input_root and output_root must not overlap")
    if output_root.exists() and not output_root.is_dir():
        raise SubmissionError(f"output_root must be a directory: {output_root}")
    if output_root.is_dir() and any(output_root.iterdir()):
        raise SubmissionError("output_root must be empty to prevent mixed prediction evidence")


def render_yolo_predictions(
    detection: DetectionResult,
    *,
    width: int,
    height: int,
    class_count: int,
) -> str:
    """Convert original-pixel `xyxy` detections into official YOLO confidence rows."""

    if not isinstance(detection, DetectionResult):
        raise SubmissionError("detection must be a DetectionResult")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise SubmissionError("width must be a positive integer")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise SubmissionError("height must be a positive integer")
    if isinstance(class_count, bool) or not isinstance(class_count, int) or class_count <= 0:
        raise SubmissionError("class_count must be a positive integer")
    if detection.coordinate_format != "xyxy_pixels":
        raise SubmissionError("submission writer requires xyxy_pixels detections")

    rows: list[str] = []
    for index, (box, score, label) in enumerate(zip(detection.boxes, detection.scores, detection.labels)):
        if label >= class_count:
            raise SubmissionError(f"detection label {label} outside class_count={class_count}")
        if not math.isfinite(float(score)) or not 0.0 <= float(score) <= 1.0:
            raise SubmissionError(f"detection score {index} must be finite and within [0, 1]")
        x0, y0, x1, y1 = (float(value) for value in box)
        if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
            raise SubmissionError(f"detection box {index} contains a non-finite coordinate")
        x0, x1 = np.clip((x0, x1), 0.0, float(width))
        y0, y1 = np.clip((y0, y1), 0.0, float(height))
        if x1 <= x0 or y1 <= y0:
            raise SubmissionError(f"detection box {index} has no positive area after image-boundary clipping")
        center_x = (x0 + x1) / (2.0 * width)
        center_y = (y0 + y1) / (2.0 * height)
        box_width = (x1 - x0) / width
        box_height = (y1 - y0) / height
        rows.append(
            f"{int(label)} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f} {float(score):.6f}"
        )
    return "\n".join(rows) + ("\n" if rows else "")


def _output_path(output_root: Path, relative_image_path: Path) -> Path:
    if relative_image_path.is_absolute() or ".." in relative_image_path.parts:
        raise SubmissionError("relative_image_path must stay below input_root")
    if relative_image_path.suffix.lower() not in _IMAGE_SUFFIXES:
        raise SubmissionError("relative_image_path must name a supported image")
    return output_root / relative_image_path.with_suffix(".txt")


def write_submission_label(
    *,
    output_root: str | Path,
    relative_image_path: Path,
    detection: DetectionResult,
    width: int,
    height: int,
    class_count: int,
) -> Path:
    """Atomically create the same-relative-name official result text file."""

    root = Path(output_root).resolve()
    destination = _output_path(root, relative_image_path)
    content = render_yolo_predictions(detection, width=width, height=height, class_count=class_count)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8", newline="\n")
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def _default_image_loader(path: Path, sensor_type: str) -> ImageInput:
    from pipeline.ascend_formal import load_ascend_image_input

    return load_ascend_image_input(path, sensor_type)


def _process_frame(
    pipeline: Any,
    *,
    input_root: Path,
    output_root: Path,
    image_path: Path,
    sensor_type: str,
    class_count: int,
    image_loader: ImageLoader,
    flat_output: bool = False,
) -> tuple[float, Any, Path]:
    started = perf_counter()
    item = image_loader(image_path, sensor_type)
    result = pipeline.run(item)
    detection = getattr(result, "detections", None)
    if not isinstance(detection, DetectionResult):
        raise SubmissionError("pipeline result must expose a DetectionResult as detections")
    destination = write_submission_label(
        output_root=output_root,
        relative_image_path=Path(image_path.name) if flat_output else image_path.relative_to(input_root),
        detection=detection,
        width=item.meta.width,
        height=item.meta.height,
        class_count=class_count,
    )
    return (perf_counter() - started) * 1000.0, result, destination


def _validate_flat_output_names(paths: tuple[Path, ...]) -> None:
    stems = [path.stem for path in paths]
    if len(stems) == len(set(stems)):
        return
    duplicates = sorted({stem for stem in stems if stems.count(stem) > 1})
    raise SubmissionError(
        "official flat output cannot represent duplicate image stems: " + ", ".join(duplicates[:5])
    )


def _model_versions(results: Iterable[Any]) -> tuple[str, ...]:
    versions: list[str] = []
    for result in results:
        timing = getattr(result, "timing", None)
        for version in getattr(timing, "model_versions", ()):
            text = str(version)
            if text and text not in versions:
                versions.append(text)
    return tuple(versions)


def _stage_latency_summary(results: Iterable[Any]) -> dict[str, dict[str, float | int]]:
    samples: dict[str, list[float]] = {}
    for result in results:
        timing = getattr(result, "timing", None)
        stage_times = getattr(timing, "stage_times_ms", {})
        if not isinstance(stage_times, Mapping):
            continue
        for name, value in stage_times.items():
            if not isinstance(name, str) or not name or isinstance(value, bool):
                continue
            duration = float(value)
            if not math.isfinite(duration) or duration < 0.0:
                continue
            samples.setdefault(name, []).append(duration)
    return {
        name: {
            "count": len(values),
            "mean": float(np.mean(values)),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }
        for name, values in sorted(samples.items())
    }


def _warm_submission_routes(
    pipeline: Any,
    *,
    paths: tuple[Path, ...],
    sensor_type: str,
    image_loader: ImageLoader,
) -> dict[str, object]:
    """Trigger each requested detector route before the formal timed pass.

    This intentionally does not create result files: warmup establishes lazy
    detector model state, while the measured pass remains disk-to-label only.
    """

    normalized_sensor = str(sensor_type).upper()
    requested_routes = ["IR", "SAR"] if normalized_sensor == "AUTO" else [normalized_sensor]
    resolved_detector_ids: list[str] = []
    for route in requested_routes:
        item = image_loader(paths[0], route)
        result = pipeline.run(item)
        detector_id = getattr(result, "resolved_detector_id", None)
        if not isinstance(detector_id, str) or not detector_id:
            raise SubmissionError("route warmup pipeline result must expose resolved_detector_id")
        resolved_detector_ids.append(detector_id)
    return {
        "requested_routes": requested_routes,
        "resolved_detector_ids": resolved_detector_ids,
    }


def _summary(
    *,
    results: list[Any],
    latencies_ms: list[float],
    total_elapsed_ms: float,
    sensor_type: str,
    warmup_runs: int,
    measured_runs: int,
    input_inventory: dict[str, object],
    route_warmup: dict[str, object] | None = None,
    flat_output: bool = False,
) -> dict[str, object]:
    if not results or not latencies_ms or total_elapsed_ms <= 0.0:
        raise SubmissionError("full submission measurement produced no positive-duration frames")
    timing = getattr(results[0], "timing", None)
    latency_array = np.asarray(latencies_ms, dtype=np.float64)
    input_image_count = int(input_inventory["image_count"])
    unique_processed_frames = min(measured_runs, input_image_count)
    input_reused = measured_runs > input_image_count
    full_input_pass = measured_runs == input_image_count
    if full_input_pass:
        benchmark_kind = "directory_full_pass"
    elif input_reused:
        benchmark_kind = "repeated_input_development_benchmark"
    else:
        benchmark_kind = "partial_input_development_benchmark"
    return {
        "benchmark_id": str(uuid4()),
        "backend": str(getattr(timing, "backend", "unknown")),
        "model_versions": list(_model_versions(results)),
        "stage_latency_ms": _stage_latency_summary(results),
        "sensor_type": "UNKNOWN" if str(sensor_type).upper() == "AUTO" else str(sensor_type).upper(),
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "processed_frames": measured_runs,
        "unique_processed_frames": unique_processed_frames,
        "input_image_count": input_image_count,
        "input_reused": input_reused,
        "full_input_pass": full_input_pass,
        "input_inventory": input_inventory,
        "total_elapsed_ms": float(total_elapsed_ms),
        "avg_latency_ms": float(total_elapsed_ms / measured_runs),
        "p50_latency_ms": float(np.percentile(latency_array, 50)),
        "p95_latency_ms": float(np.percentile(latency_array, 95)),
        "min_latency_ms": float(np.min(latency_array)),
        "max_latency_ms": float(np.max(latency_array)),
        "end_to_end_fps": float(1000.0 * measured_runs / total_elapsed_ms),
        "measurement_scope": "full_disk_to_result_file",
        "output_layout": "flat_official" if flat_output else "relative_path",
        "included_stages": list(_INCLUDED_STAGES),
        "initialization_excluded": ["pipeline_build", "eager_model_load"],
        "detector_model_load_excluded": route_warmup is not None,
        "warmup": route_warmup or {"requested_routes": [], "resolved_detector_ids": []},
        "competition_fps_eligible": full_input_pass,
        "benchmark_kind": benchmark_kind,
        "contract_version": "1.0",
    }


def run_submission(
    pipeline: Any,
    *,
    input_root: str | Path,
    output_root: str | Path,
    sensor_type: str,
    class_count: int,
    image_loader: ImageLoader = _default_image_loader,
    warmup_routes: bool = False,
    flat_output: bool = False,
) -> dict[str, object]:
    """Process every image once, writing official labels and full-path timing evidence."""

    source = Path(input_root).resolve()
    destination = Path(output_root).resolve()
    paths = discover_submission_images(source)
    if flat_output:
        _validate_flat_output_names(paths)
    _prepare_output_root(source, destination)
    inventory = _input_inventory(source, paths)
    route_warmup = (
        _warm_submission_routes(
            pipeline,
            paths=paths,
            sensor_type=sensor_type,
            image_loader=image_loader,
        )
        if warmup_routes
        else None
    )
    results: list[Any] = []
    latencies: list[float] = []
    started = perf_counter()
    for path in paths:
        elapsed, result, _ = _process_frame(
            pipeline,
            input_root=source,
            output_root=destination,
            image_path=path,
            sensor_type=sensor_type,
            class_count=class_count,
            image_loader=image_loader,
            flat_output=flat_output,
        )
        latencies.append(elapsed)
        results.append(result)
    total_elapsed = (perf_counter() - started) * 1000.0
    return _summary(
        results=results,
        latencies_ms=latencies,
        total_elapsed_ms=total_elapsed,
        sensor_type=sensor_type,
        warmup_runs=0,
        measured_runs=len(paths),
        input_inventory=inventory,
        route_warmup=route_warmup,
        flat_output=flat_output,
    )


def benchmark_submission(
    pipeline: Any,
    *,
    input_root: str | Path,
    output_root: str | Path,
    sensor_type: str,
    class_count: int,
    warmup_runs: int,
    measured_runs: int,
    image_loader: ImageLoader = _default_image_loader,
    warmup_routes: bool = False,
) -> dict[str, object]:
    """Benchmark full decode-to-write execution while keeping model initialization outside timing."""

    if isinstance(warmup_runs, bool) or not isinstance(warmup_runs, int) or warmup_runs < 0:
        raise SubmissionError("warmup_runs must be a non-negative integer")
    if isinstance(measured_runs, bool) or not isinstance(measured_runs, int) or measured_runs <= 0:
        raise SubmissionError("measured_runs must be a positive integer")
    source = Path(input_root).resolve()
    destination = Path(output_root).resolve()
    paths = discover_submission_images(source)
    _prepare_output_root(source, destination)
    inventory = _input_inventory(source, paths)
    route_warmup = (
        _warm_submission_routes(
            pipeline,
            paths=paths,
            sensor_type=sensor_type,
            image_loader=image_loader,
        )
        if warmup_routes
        else None
    )
    for index in range(warmup_runs):
        _process_frame(
            pipeline,
            input_root=source,
            output_root=destination,
            image_path=paths[index % len(paths)],
            sensor_type=sensor_type,
            class_count=class_count,
            image_loader=image_loader,
        )
    results: list[Any] = []
    latencies: list[float] = []
    started = perf_counter()
    for index in range(measured_runs):
        elapsed, result, _ = _process_frame(
            pipeline,
            input_root=source,
            output_root=destination,
            image_path=paths[index % len(paths)],
            sensor_type=sensor_type,
            class_count=class_count,
            image_loader=image_loader,
        )
        latencies.append(elapsed)
        results.append(result)
    total_elapsed = (perf_counter() - started) * 1000.0
    return _summary(
        results=results,
        latencies_ms=latencies,
        total_elapsed_ms=total_elapsed,
        sensor_type=sensor_type,
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        input_inventory=inventory,
        route_warmup=route_warmup,
    )
