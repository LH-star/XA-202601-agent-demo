"""JSONL contract tests for leakage-safe decision reward artifacts."""

from __future__ import annotations

import json
from hashlib import sha256

import pytest
from PIL import Image

from common.contracts import Split
import decision.reward_artifacts as reward_artifacts
from decision.reward_artifacts import (
    CandidateProvenance,
    DecisionRewardArtifactError,
    DecisionRewardRecord,
    read_decision_reward_records,
    validate_decision_reward_records,
    write_decision_reward_records,
)
from decision.build_reward_evidence import (
    RewardEvidenceBuildError,
    _read_targets,
    build_reward_evidence,
    main as build_reward_evidence_main,
)


_SHA256 = "a" * 64
_TRAINING_MANIFEST_SHA256 = "b" * 64


def _file_sha256(path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _candidate_payload(*, matching: bool) -> dict[str, object]:
    box = [25.0, 20.0, 75.0, 60.0] if matching else [0.0, 0.0, 10.0, 10.0]
    provenance = {
        "model_id": "detector-v1",
        "model_version": "v1",
        "model_sha256": _SHA256,
        "training_manifest_sha256": _TRAINING_MANIFEST_SHA256,
    }
    return {
        "det_ir": {"boxes": [box], "scores": [0.9], "labels": [0]},
        "det_sar": {"boxes": [], "scores": [], "labels": []},
        "provenance": {"det_ir": provenance, "det_sar": {**provenance, "model_id": "sar-v1"}},
    }


def _write_builder_fixture(tmp_path, *, include_test_row: bool = True):
    dataset_root = tmp_path / "dataset"
    rows: list[dict[str, str]] = []
    for split, frame_id in (("train", "train-001"), ("val", "val-001")):
        image_path = dataset_root / "images" / split / f"{frame_id}.png"
        label_path = dataset_root / "labels" / split / f"{frame_id}.txt"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (100, 80), 64).save(image_path)
        label_path.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        rows.append(
            {
                "filename": image_path.name,
                "split": split,
                "image_sha256": _file_sha256(image_path),
                "label_sha256": _file_sha256(label_path),
            }
        )
    if include_test_row:
        # These files deliberately do not exist. A train/val-only builder must never open them.
        rows.append(
            {
                "filename": "test-001.png",
                "split": "test",
                "image_sha256": "c" * 64,
                "label_sha256": "c" * 64,
            }
        )

    manifest_path = tmp_path / "base_split_manifest.csv"
    manifest_path.write_text(
        "filename,split,image_sha256,label_sha256\n"
        + "".join(
            f"{row['filename']},{row['split']},{row['image_sha256']},{row['label_sha256']}\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    return dataset_root, manifest_path


def _write_predictions(path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_read_targets_clamps_yolo_rounding_tolerance_to_image_bounds(tmp_path) -> None:
    dataset_root = tmp_path / "dataset"
    image_path = dataset_root / "images" / "train" / "edge.png"
    label_path = dataset_root / "labels" / "train" / "edge.txt"
    image_path.parent.mkdir(parents=True)
    label_path.parent.mkdir(parents=True)
    Image.new("L", (640, 512), 64).save(image_path)
    label_path.write_text(
        "2 0.382031 0.985352 0.039062 0.029297\n",
        encoding="utf-8",
    )

    targets = _read_targets(
        dataset_root,
        {
            "filename": image_path.name,
            "split": "train",
            "image_sha256": _file_sha256(image_path),
            "label_sha256": _file_sha256(label_path),
        },
    )

    assert len(targets) == 1
    assert targets[0].label == 2
    assert targets[0].box[:3] == pytest.approx((232.0, 497.000192, 256.99968))
    assert targets[0].box[3] == 512.0


def test_read_targets_rejects_tolerance_box_without_image_intersection(tmp_path) -> None:
    dataset_root = tmp_path / "dataset"
    image_path = dataset_root / "images" / "train" / "outside.png"
    label_path = dataset_root / "labels" / "train" / "outside.txt"
    image_path.parent.mkdir(parents=True)
    label_path.parent.mkdir(parents=True)
    Image.new("L", (640, 512), 64).save(image_path)
    label_path.write_text(
        "0 -0.0000007 0.5 0.0000004 0.2\n",
        encoding="utf-8",
    )

    with pytest.raises(RewardEvidenceBuildError, match="no positive-area image intersection"):
        _read_targets(
            dataset_root,
            {
                "filename": image_path.name,
                "split": "train",
                "image_sha256": _file_sha256(image_path),
                "label_sha256": _file_sha256(label_path),
            },
        )


def _prediction_row(*, frame_id: str, split: str, source: str, fold_id: str | None, matching: bool = True) -> dict[str, object]:
    payload = _candidate_payload(matching=matching)
    return {
        "frame_id": frame_id,
        "split": split,
        "source": source,
        "fold_id": fold_id,
        "candidate_predictions": {"det_ir": payload["det_ir"], "det_sar": payload["det_sar"]},
        "candidate_provenance": payload["provenance"],
    }


def test_build_reward_evidence_uses_train_and_validation_only_when_manifest_contains_test(
    tmp_path,
) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    output = tmp_path / "reward_evidence.jsonl"
    _write_predictions(
        predictions,
        [
            _prediction_row(
                frame_id="train-001", split="train", source="cross_fitted", fold_id="fold_0"
            ),
            _prediction_row(
                frame_id="val-001", split="val", source="held_out_validation", fold_id=None
            ),
        ],
    )

    records = build_reward_evidence(predictions, manifest_path, dataset_root, output)

    assert [(record.frame_id, record.candidate_utilities) for record in records] == [
        ("train-001", {"det_ir": 1.0, "det_sar": 0.0}),
        ("val-001", {"det_ir": 1.0, "det_sar": 0.0}),
    ]
    assert read_decision_reward_records(output) == records
    report = json.loads(output.with_suffix(".report.json").read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert report["test_used"] is False
    assert report["train_count"] == 1
    assert report["val_count"] == 1
    assert {record.frame_id for record in records} == {"train-001", "val-001"}


def test_build_reward_evidence_requires_predictions_for_every_train_and_validation_frame(
    tmp_path,
) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    _write_predictions(
        predictions,
        [
            _prediction_row(
                frame_id="train-001", split="train", source="cross_fitted", fold_id="fold_0"
            )
        ],
    )

    with pytest.raises(RewardEvidenceBuildError, match="prediction frame_id coverage mismatch"):
        build_reward_evidence(predictions, manifest_path, dataset_root, tmp_path / "out.jsonl")


def test_build_reward_evidence_rejects_train_image_hash_mismatch(tmp_path) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    _write_predictions(
        predictions,
        [
            _prediction_row(
                frame_id="train-001", split="train", source="cross_fitted", fold_id="fold_0"
            ),
            _prediction_row(
                frame_id="val-001", split="val", source="held_out_validation", fold_id=None
            ),
        ],
    )
    Image.new("L", (100, 80), 65).save(dataset_root / "images" / "train" / "train-001.png")

    with pytest.raises(RewardEvidenceBuildError, match="canonical image SHA256 mismatch"):
        build_reward_evidence(predictions, manifest_path, dataset_root, tmp_path / "out.jsonl")


@pytest.mark.parametrize("output_name", ["predictions.jsonl", "base_split_manifest.csv"])
def test_build_reward_evidence_rejects_output_that_overwrites_input(tmp_path, output_name: str) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    _write_predictions(
        predictions,
        [
            _prediction_row(
                frame_id="train-001", split="train", source="cross_fitted", fold_id="fold_0"
            ),
            _prediction_row(
                frame_id="val-001", split="val", source="held_out_validation", fold_id=None
            ),
        ],
    )
    output = predictions if output_name == "predictions.jsonl" else manifest_path

    with pytest.raises(RewardEvidenceBuildError, match="output path"):
        build_reward_evidence(predictions, manifest_path, dataset_root, output)


def test_build_reward_evidence_rejects_output_inside_canonical_dataset(tmp_path) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    _write_predictions(
        predictions,
        [
            _prediction_row(
                frame_id="train-001", split="train", source="cross_fitted", fold_id="fold_0"
            ),
            _prediction_row(
                frame_id="val-001", split="val", source="held_out_validation", fold_id=None
            ),
        ],
    )

    with pytest.raises(RewardEvidenceBuildError, match="output path"):
        build_reward_evidence(
            predictions,
            manifest_path,
            dataset_root,
            dataset_root / "labels" / "train" / "reward_evidence.jsonl",
        )


@pytest.mark.parametrize("protected_input", ["prediction", "manifest"])
def test_build_reward_evidence_rejects_sidecar_that_overwrites_input(
    tmp_path, protected_input: str
) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    _write_predictions(
        predictions,
        [
            _prediction_row(
                frame_id="train-001", split="train", source="cross_fitted", fold_id="fold_0"
            ),
            _prediction_row(
                frame_id="val-001", split="val", source="held_out_validation", fold_id=None
            ),
        ],
    )
    if protected_input == "prediction":
        collision_input = tmp_path / "reward.report.json"
        predictions.replace(collision_input)
        predictions = collision_input
    else:
        collision_input = tmp_path / "reward.report.json"
        manifest_path.replace(collision_input)
        manifest_path = collision_input

    output = tmp_path / "reward.jsonl"
    with pytest.raises(RewardEvidenceBuildError, match="output path"):
        build_reward_evidence(predictions, manifest_path, dataset_root, output)


def test_build_reward_evidence_rejects_duplicate_prediction_frame_id(tmp_path) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    train_row = _prediction_row(
        frame_id="train-001", split="train", source="cross_fitted", fold_id="fold_0"
    )
    _write_predictions(
        predictions,
        [
            train_row,
            train_row,
            _prediction_row(
                frame_id="val-001", split="val", source="held_out_validation", fold_id=None
            ),
        ],
    )

    with pytest.raises(RewardEvidenceBuildError, match="duplicate prediction frame_id"):
        build_reward_evidence(predictions, manifest_path, dataset_root, tmp_path / "out.jsonl")


def test_build_reward_evidence_cli_accepts_dataset_argument(tmp_path, capsys) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    output = tmp_path / "reward_evidence.jsonl"
    _write_predictions(
        predictions,
        [
            _prediction_row(
                frame_id="train-001", split="train", source="cross_fitted", fold_id="fold_0"
            ),
            _prediction_row(
                frame_id="val-001", split="val", source="held_out_validation", fold_id=None
            ),
        ],
    )

    assert build_reward_evidence_main(
        [
            "--predictions",
            str(predictions),
            "--split-manifest",
            str(manifest_path),
            "--dataset",
            str(dataset_root),
            "--output",
            str(output),
        ]
    ) == 0
    assert json.loads(capsys.readouterr().out)["records"] == 2


def test_build_reward_evidence_cli_rejects_legacy_dataset_root_argument(tmp_path) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    _write_predictions(predictions, [])

    with pytest.raises(SystemExit, match="2"):
        build_reward_evidence_main(
            [
                "--predictions",
                str(predictions),
                "--split-manifest",
                str(manifest_path),
                "--dataset-root",
                str(dataset_root),
                "--output",
                str(tmp_path / "out.jsonl"),
            ]
        )


def test_build_reward_evidence_rejects_test_prediction_without_reading_test_files(tmp_path) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    _write_predictions(
        predictions,
        [
            _prediction_row(
                frame_id="test-001", split="test", source="cross_fitted", fold_id="fold_0"
            )
        ],
    )

    with pytest.raises(RewardEvidenceBuildError, match="test"):
        build_reward_evidence(predictions, manifest_path, dataset_root, tmp_path / "out.jsonl")


def test_build_reward_evidence_rejects_split_mismatch(tmp_path) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    _write_predictions(
        predictions,
        [
            _prediction_row(
                frame_id="train-001", split="val", source="held_out_validation", fold_id=None
            )
        ],
    )

    with pytest.raises(RewardEvidenceBuildError, match="split does not match"):
        build_reward_evidence(predictions, manifest_path, dataset_root, tmp_path / "out.jsonl")


@pytest.mark.parametrize("mutation", ["missing_candidate", "uneven_prediction_arrays"])
def test_build_reward_evidence_rejects_invalid_candidate_prediction_payload(tmp_path, mutation: str) -> None:
    dataset_root, manifest_path = _write_builder_fixture(tmp_path)
    row = _prediction_row(
        frame_id="train-001", split="train", source="cross_fitted", fold_id="fold_0"
    )
    candidates = row["candidate_predictions"]
    assert isinstance(candidates, dict)
    if mutation == "missing_candidate":
        candidates.pop("det_sar")
    else:
        candidates["det_ir"] = {"boxes": [[25, 20, 75, 60]], "scores": [], "labels": [0]}
    predictions = tmp_path / "predictions.jsonl"
    _write_predictions(predictions, [row])

    with pytest.raises(RewardEvidenceBuildError, match="candidate"):
        build_reward_evidence(predictions, manifest_path, dataset_root, tmp_path / "out.jsonl")


def _provenance(
    model_id: str,
    model_sha256: str = _SHA256,
    *,
    model_version: str = "v1",
    training_manifest_sha256: str = _TRAINING_MANIFEST_SHA256,
) -> CandidateProvenance:
    return CandidateProvenance(
        model_id=model_id,
        model_sha256=model_sha256,
        model_version=model_version,
        training_manifest_sha256=training_manifest_sha256,
    )


def _record(
    *,
    frame_id: str = "train-001",
    split: Split = Split.TRAIN,
    source: str = "cross_fitted",
    fold_id: str | None = "fold_0",
    utilities: dict[str, float] | None = None,
    provenance: dict[str, CandidateProvenance] | None = None,
) -> DecisionRewardRecord:
    return DecisionRewardRecord(
        frame_id=frame_id,
        split=split,
        source=source,
        fold_id=fold_id,
        candidate_utilities=utilities or {"det_ir": 0.75, "det_sar": 0.5},
        candidate_provenance=provenance
        or {
            "det_ir": _provenance("det_ir_oof_fold_0"),
            "det_sar": _provenance("det_sar_oof_fold_0"),
        },
    )


def test_jsonl_round_trip_accepts_valid_train_and_validation_records(tmp_path) -> None:
    records = (
        _record(),
        _record(
            frame_id="val-001",
            split=Split.VAL,
            source="held_out_validation",
            fold_id=None,
            provenance={
                "det_ir": _provenance("det_ir_full_train"),
                "det_sar": _provenance("det_sar_full_train"),
            },
        ),
    )
    output = tmp_path / "reward_evidence.jsonl"

    write_decision_reward_records(output, records)

    assert read_decision_reward_records(output) == records
    assert validate_decision_reward_records(records) == records
    assert json.loads(output.read_text(encoding="utf-8").splitlines()[0]) == records[0].to_dict()


def test_test_split_is_rejected() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="only train and val"):
        _record(split=Split.TEST)


@pytest.mark.parametrize("sha256", ["A" * 64, "a" * 63, "not-a-sha"])
def test_invalid_provenance_sha256_is_rejected(sha256: str) -> None:
    with pytest.raises(DecisionRewardArtifactError, match="64-character lowercase SHA256"):
        _provenance("det_ir_oof_fold_0", sha256)


@pytest.mark.parametrize("model_version", ["", "   ", 1])
def test_provenance_requires_non_empty_model_version(model_version: object) -> None:
    with pytest.raises(DecisionRewardArtifactError, match="model_version must be a non-empty string"):
        _provenance("det_ir_oof_fold_0", model_version=model_version)  # type: ignore[arg-type]


def test_provenance_requires_training_manifest_sha256() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="64-character lowercase SHA256"):
        _provenance("det_ir_oof_fold_0", training_manifest_sha256="c" * 63)


@pytest.mark.parametrize(
    "utilities",
    [
        {"det_ir": 0.5},
        {"det_ir": 0.5, "det_sar": 0.4, "baseline": 0.2},
    ],
)
def test_candidate_set_must_be_exactly_ir_and_sar(utilities: dict[str, float]) -> None:
    with pytest.raises(DecisionRewardArtifactError, match="exactly det_ir and det_sar"):
        _record(utilities=utilities)


def test_candidate_utility_keys_must_be_strings() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="candidate utility keys must be strings"):
        _record(utilities={"det_ir": 0.5, 1: 0.4})  # type: ignore[dict-item]


def test_batch_rejects_duplicate_frame_ids() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="duplicate frame_id"):
        validate_decision_reward_records((_record(), _record()))


def test_candidate_provenance_must_match_the_exact_candidate_set() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="candidate provenance must contain exactly det_ir and det_sar"):
        _record(
            provenance={
                "det_ir": _provenance("det_ir_oof_fold_0"),
                "baseline": _provenance("baseline_oof_fold_0"),
            },
        )


def test_nan_is_rejected_before_json_serialization() -> None:
    with pytest.raises(DecisionRewardArtifactError, match=r"finite scores in \[0, 1\]"):
        _record(utilities={"det_ir": float("nan"), "det_sar": 0.4})


@pytest.mark.parametrize("utility", [float("nan"), float("inf"), float("-inf"), -0.01, 1.01])
def test_invalid_utility_range_is_rejected(utility: float) -> None:
    with pytest.raises(DecisionRewardArtifactError, match=r"finite scores in \[0, 1\]"):
        _record(utilities={"det_ir": utility, "det_sar": 0.4})


@pytest.mark.parametrize(
    ("split", "source", "fold_id", "message"),
    [
        (Split.TRAIN, "held_out_validation", "fold_0", "train records must use cross_fitted"),
        (Split.TRAIN, "cross_fitted", None, "cross_fitted train records require a fold_id"),
        (Split.VAL, "cross_fitted", None, "val records must use held_out_validation"),
        (Split.VAL, "held_out_validation", "fold_0", "held_out_validation records must not have a fold_id"),
    ],
)
def test_split_source_and_fold_rules_are_enforced(
    split: Split,
    source: str,
    fold_id: str | None,
    message: str,
) -> None:
    with pytest.raises(DecisionRewardArtifactError, match=message):
        _record(split=split, source=source, fold_id=fold_id)


def test_candidate_provenance_keys_must_be_strings() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="candidate provenance keys must be strings"):
        _record(provenance={"det_ir": _provenance("det_ir_oof_fold_0"), 1: _provenance("det_sar_oof_fold_0")})  # type: ignore[dict-item]


def test_batch_rejects_provenance_drift_within_one_oof_fold() -> None:
    changed = _record(
        frame_id="train-002",
        provenance={
            "det_ir": _provenance("det_ir_oof_fold_0", "c" * 64),
            "det_sar": _provenance("det_sar_oof_fold_0"),
        },
    )

    with pytest.raises(DecisionRewardArtifactError, match="candidate provenance drift"):
        validate_decision_reward_records((_record(), changed))


def test_batch_allows_different_provenance_for_different_oof_folds() -> None:
    fold_one = _record(
        frame_id="train-101",
        fold_id="fold_1",
        provenance={
            "det_ir": _provenance("det_ir_oof_fold_1", "c" * 64),
            "det_sar": _provenance("det_sar_oof_fold_1", "d" * 64),
        },
    )

    assert validate_decision_reward_records((_record(), fold_one)) == (_record(), fold_one)


def test_batch_rejects_provenance_drift_within_held_out_validation() -> None:
    first = _record(
        frame_id="val-001",
        split=Split.VAL,
        source="held_out_validation",
        fold_id=None,
        provenance={
            "det_ir": _provenance("det_ir_full_train"),
            "det_sar": _provenance("det_sar_full_train"),
        },
    )
    changed = _record(
        frame_id="val-002",
        split=Split.VAL,
        source="held_out_validation",
        fold_id=None,
        provenance={
            "det_ir": _provenance("det_ir_full_train", "c" * 64),
            "det_sar": _provenance("det_sar_full_train"),
        },
    )

    with pytest.raises(DecisionRewardArtifactError, match="candidate provenance drift"):
        validate_decision_reward_records((first, changed))


def test_writer_uses_strict_standard_json(monkeypatch, tmp_path) -> None:
    original_dumps = reward_artifacts.json.dumps
    calls: list[dict[str, object]] = []

    def strict_dumps(*args, **kwargs):
        calls.append(kwargs)
        return original_dumps(*args, **kwargs)

    monkeypatch.setattr(reward_artifacts.json, "dumps", strict_dumps)

    write_decision_reward_records(tmp_path / "records.jsonl", (_record(),))

    assert calls
    assert all(call["allow_nan"] is False for call in calls)
