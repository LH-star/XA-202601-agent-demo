"""End-to-end controller for the local MVP demonstration."""

from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from PIL import Image, UnidentifiedImageError

from common.contracts import ImageInput, PipelineResult
from common.errors import InputError, RecoverableModelError
from decision.rule_based import RuleBasedPlanner
from detection.baseline import BaselineDetector
from detection.postprocess import filter_by_confidence
from detection.yolo_backend import YoloDetector
from incremental.buffer import IncrementalBuffer
from scene_understanding.baseline import BaselineSceneAnalyzer


class AgentPipeline:
    def __init__(self, scene_analyzer, strategy_planner, detector, buffer) -> None:
        self.scene_analyzer = scene_analyzer
        self.strategy_planner = strategy_planner
        self.detector = detector
        self.incremental_buffer = buffer

    def _load(self, path: Path) -> ImageInput:
        if not path.is_file():
            raise InputError(f"image does not exist: {path}")
        try:
            image = np.asarray(Image.open(path).convert("L"))
        except (OSError, UnidentifiedImageError) as exc:
            raise InputError(f"unable to read image: {path}") from exc
        return ImageInput(path.stem, image, path)

    def run(self, image_path: str | Path) -> PipelineResult:
        started = perf_counter()
        item = self._load(Path(image_path).resolve())
        try:
            scene = self.scene_analyzer.analyze(item)
        except RecoverableModelError:
            scene = BaselineSceneAnalyzer().analyze(item)
        strategy = self.strategy_planner.plan(scene)
        raw_detections = self.detector.detect(item, strategy)
        detections = filter_by_confidence(raw_detections, strategy.confidence_threshold)
        elapsed = perf_counter() - started
        result = PipelineResult(
            image_id=item.image_id,
            scene=scene,
            strategy=strategy,
            detections=detections,
            total_time=elapsed,
            end_to_end_fps=1.0 / max(elapsed, 1e-9),
            trace_id=str(uuid4()),
        )
        self.incremental_buffer.consider(item, result)
        return result


def build_demo_pipeline(
    class_count: int,
    weights: str | Path | None = None,
    device: str = "cpu",
    yolo_model=None,
) -> AgentPipeline:
    detector = (
        YoloDetector(weights, device=device, model=yolo_model)
        if weights is not None
        else BaselineDetector(class_count)
    )
    return AgentPipeline(
        BaselineSceneAnalyzer(),
        RuleBasedPlanner("yolo" if weights is not None else "baseline"),
        detector,
        IncrementalBuffer(),
    )
