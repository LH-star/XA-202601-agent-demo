"""Reference assembly and image loading for the Contracts v1 pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from common.contracts import FrameMeta, ImageInput, SceneLabel, SensorType, Split
from common.errors import InputError
from decision.quality_baseline import BasicQualityEstimator
from decision.rule_based import RuleBasedPlanner
from detection.baseline import BaselineDetector
from incremental.buffer import IncrementalBuffer
from pipeline.preprocessing import IdentityPreprocessor
from pipeline.factory import PipelineComponents, build_pipeline
from pipeline.v1_controller import V1Pipeline
from scene_understanding.baseline import BaselineSceneAnalyzer


def _sensor_and_scene(path: Path) -> tuple[SensorType, SceneLabel]:
    tokens = path.stem.lower().split("_")
    sensor = next((SensorType(value.upper()) for value in ("ir", "sar") if value in tokens), SensorType.UNKNOWN)
    scene = next(
        (SceneLabel(value) for value in ("air", "sea", "urban", "forest") if value in tokens),
        SceneLabel.UNKNOWN,
    )
    return sensor, scene


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_v1_image_input(image_path: str | Path) -> ImageInput:
    path = Path(image_path).resolve()
    if not path.is_file():
        raise InputError(f"image does not exist: {path}")
    try:
        image = np.asarray(Image.open(path).convert("L"))
    except (OSError, UnidentifiedImageError) as exc:
        raise InputError(f"unable to read image: {path}") from exc
    sensor, scene = _sensor_and_scene(path)
    height, width = image.shape[:2]
    return ImageInput(
        meta=FrameMeta(
            frame_id=path.stem,
            image_path=path,
            label_path=None,
            sensor_type=sensor,
            scene_label=scene,
            split=Split.TEST,
            width=width,
            height=height,
            sha256=_sha256(path),
            process_version="raw",
        ),
        image=image,
    )


def build_v1_demo_pipeline(class_count: int) -> V1Pipeline:
    detectors = {
        "baseline": BaselineDetector(class_count, detector_id="baseline"),
        "det_ir": BaselineDetector(class_count, detector_id="det_ir"),
        "det_sar": BaselineDetector(class_count, detector_id="det_sar"),
    }
    return build_pipeline(PipelineComponents(
        preprocessor=IdentityPreprocessor(),
        scene_analyzer=BaselineSceneAnalyzer(),
        quality_estimator=BasicQualityEstimator(),
        decision_engine=RuleBasedPlanner(),
        detectors=detectors,
        incremental_selector=IncrementalBuffer(),
        default_detector_id="baseline",
        backend="cpu",
    ))
