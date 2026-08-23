"""Validation-only promotion comparison tests for the Decision v2 candidate."""

from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from common.contracts import (
    DetectionResult,
    QualityLevel,
    QualityResult,
    SceneLabel,
    SceneResult,
    StrategyResult,
)


_FIELDS = (
    "filename",
    "split",
    "group",
    "sensor_type",
    "scene_label",
    "image_sha256",
    "label_sha256",
)


class _Scene:
    def analyze(self, item, trace_id):
        return SceneResult(
            frame_id=item.meta.frame_id,
            trace_id=trace_id,
            scene_label=SceneLabel.AIR,
            sensor_type=item.meta.sensor_type,
            scene_confidence=0.8,
            model_version="fake_scene",
        )


class _Quality:
    def assess(self, item, trace_id):
        return QualityResult(
            frame_id=item.meta.frame_id,
            trace_id=trace_id,
            blur_score=0.5,
            contrast_score=0.5,
            noise_score=0.1,
            brightness_score=0.5,
            quality_level=QualityLevel.HIGH,
            model_version="fake_quality",
        )


class _Policy:
    def __init__(self, detector_id: str, version: str) -> None:
        self.detector_id = detector_id
        self.version = version

    def plan(self, scene, quality):
        return StrategyResult(
            frame_id=scene.frame_id,
            trace_id=scene.trace_id,
            detector_id=self.detector_id,
            preprocess_ops=("raw",),
            input_size=(64, 48),
            conf_threshold=0.25,
            nms_threshold=0.45,
            fusion_mode="none",
            fallback_used=False,
            strategy_version=self.version,
        )


class _Detector:
    def __init__(self, detector_id: str, *, good: bool) -> None:
        self.detector_id = detector_id
        self.good = good
        self.calls: list[str] = []

    def detect(self, item, request):
        self.calls.append(item.meta.frame_id)
        box = ((16.0, 12.0, 48.0, 36.0),) if self.good else ((0.0, 0.0, 5.0, 5.0),)
        return DetectionResult(
            frame_id=item.meta.frame_id,
            trace_id=request.trace_id,
            boxes=box,
            scores=(0.9,),
            labels=(0,),
            coordinate_format="xyxy_pixels",
            model_version=f"{self.detector_id}_fake",
            inference_time_ms=1.0,
        )


def _write_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    dataset_root = tmp_path / "dataset"
    image_path = dataset_root / "images" / "val" / "ir_val.png"
    label_path = dataset_root / "labels" / "val" / "ir_val.txt"
    image_path.parent.mkdir(parents=True)
    label_path.parent.mkdir(parents=True)
    Image.fromarray(np.full((48, 64), 16, dtype=np.uint8)).save(image_path)
    label_path.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    manifest = tmp_path / "base_split_manifest.csv"
    rows = [
        {
            "filename": "ir_val.png",
            "split": "val",
            "group": "1",
            "sensor_type": "IR",
            "scene_label": "air",
            "image_sha256": sha256(image_path.read_bytes()).hexdigest(),
            "label_sha256": sha256(label_path.read_bytes()).hexdigest(),
        },
        {
            # Must never be opened by the validation-only evaluator.
            "filename": "sar_test_missing.png",
            "split": "test",
            "group": "2",
            "sensor_type": "SAR",
            "scene_label": "air",
            "image_sha256": "a" * 64,
            "label_sha256": "b" * 64,
        },
    ]
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    run_root = tmp_path / "run"
    run_root.mkdir()
    for candidate_id in ("det_ir", "det_sar"):
        weight = run_root / "detector_models" / f"{candidate_id}_full_train" / "weights" / "last.pt"
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(candidate_id.encode("utf-8"))
    candidate_weight = run_root / "decision_v2_candidate" / "model.pth"
    candidate_weight.parent.mkdir(parents=True)
    candidate_weight.write_bytes(b"candidate")
    (run_root / "detector_predictions.jsonl").write_text(
        json.dumps(
            {
                "frame_id": "ir_val",
                "split": "val",
                "source": "held_out_validation",
                "fold_id": None,
                "candidate_predictions": {
                    candidate_id: {"boxes": [], "scores": [], "labels": []}
                    for candidate_id in ("det_ir", "det_sar")
                },
                "candidate_provenance": {
                    candidate_id: {
                        "model_id": f"{candidate_id}_full_train",
                        "model_sha256": sha256(
                            (run_root / "detector_models" / f"{candidate_id}_full_train" / "weights" / "last.pt").read_bytes()
                        ).hexdigest(),
                        "model_version": "test",
                        "training_manifest_sha256": "c" * 64,
                    }
                    for candidate_id in ("det_ir", "det_sar")
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return dataset_root, manifest, run_root


def test_validation_comparison_shares_upstream_and_never_opens_test(tmp_path: Path) -> None:
    from tools.evaluate_decision_v2 import evaluate_decision_v2

    dataset_root, manifest, run_root = _write_fixture(tmp_path)
    ir_detector = _Detector("det_ir", good=False)
    sar_detector = _Detector("det_sar", good=True)
    report = evaluate_decision_v2(
        dataset_root,
        run_root=run_root,
        manifest_path=manifest,
        scene_analyzer=_Scene(),
        quality_estimator=_Quality(),
        planners={
            "rule": _Policy("det_ir", "rule"),
            "candidate": _Policy("det_sar", "candidate"),
        },
        detectors={"det_ir": ir_detector, "det_sar": sar_detector},
    )

    assert report["evaluation_split"] == "val"
    assert report["test_used"] is False
    assert report["status"] == "promotion_review_required"
    assert report["metrics"]["candidate"]["map50"] > report["metrics"]["rule"]["map50"]
    assert ir_detector.calls == ["ir_val"]
    assert sar_detector.calls == ["ir_val"]
    assert (run_root / "validation_comparison.csv").is_file()
    assert (run_root / "validation_comparison.json").is_file()
