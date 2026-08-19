# Decision v2 Evidence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a test-isolated OOF/validation reward evidence boundary and a non-promoting `decision_v2` candidate trainer.

**Architecture:** `decision/reward_artifacts.py` owns JSONL schema and split/provenance validation. `decision/reward_utility.py` computes deterministic per-frame F1@IoU50. `decision/build_reward_evidence.py` converts normalized candidate predictions and canonical train/val labels to evidence. `decision/train_v2.py` consumes only validated evidence plus public Scene/Quality features and never touches the registry or Pipeline.

**Tech Stack:** Python 3.11, dataclasses, JSONL, PyTorch, Pillow, pytest, existing Contracts v1.

---

## File Map

- Create `decision/reward_artifacts.py`: immutable evidence records, JSONL reader/writer, validation.
- Create `decision/reward_utility.py`: finite box validation, IoU and class-aware F1.
- Create `decision/build_reward_evidence.py`: canonical-label conversion CLI.
- Create `decision/v2_experiment.py`, `decision/train_v2.py`, `decision/configs/decision_v2.yaml`: candidate-only training.
- Create `tests/test_decision_reward_artifacts.py`, `tests/test_decision_reward_utility.py`, `tests/test_decision_v2_training.py`.
- Modify `decision/README.md` and `tests/test_collaboration_docs.py`.

## Task 1: Evidence JSONL Contract

**Files:** Create `decision/reward_artifacts.py`; create `tests/test_decision_reward_artifacts.py`.

- [ ] Write a failing test for the immutable train record:

```python
def test_train_record_requires_cross_fitted_provenance() -> None:
    from decision.reward_artifacts import CandidateProvenance, DecisionRewardRecord

    record = DecisionRewardRecord(
        frame_id="ir_air_000001", split="train", source="cross_fitted", fold_id="fold_0",
        candidate_utilities={"det_ir": 0.8, "det_sar": 0.2},
        candidate_provenance={
            "det_ir": CandidateProvenance("det_ir_oof_fold_0", "a" * 64),
            "det_sar": CandidateProvenance("det_sar_oof_fold_0", "b" * 64),
        },
    )
    assert record.to_dict()["source"] == "cross_fitted"
```

- [ ] Run `& "..\\..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_decision_reward_artifacts.py`; expect import failure.
- [ ] Implement `CandidateProvenance` and `DecisionRewardRecord`, with exact candidates `det_ir`/`det_sar`, finite `[0,1]` utilities, 64-character lowercase SHA256, and only train/cross_fitted or val/held_out_validation source combinations.
- [ ] Add batch validation rejecting duplicate frame IDs, candidate drift, test splits and non-string JSON keys. Serialize with `json.dumps(..., allow_nan=False)`.
- [ ] Rerun the focused test; expect PASS.
- [ ] Commit: `git add decision/reward_artifacts.py tests/test_decision_reward_artifacts.py; git commit -m "feat: add decision reward artifact contract"`.

## Task 2: Per-frame Reward Utility

**Files:** Create `decision/reward_utility.py`; create `tests/test_decision_reward_utility.py`.

- [ ] Write failing tests:

```python
def test_frame_f1_rewards_one_class_aware_iou_match() -> None:
    from decision.reward_utility import DetectionBox, frame_f1_at_iou50
    box = (0, 0, 10, 10)
    assert frame_f1_at_iou50((DetectionBox(0, 0.9, box),), (DetectionBox(0, 1.0, box),)) == pytest.approx(1.0)

def test_frame_f1_penalizes_duplicate_predictions() -> None:
    from decision.reward_utility import DetectionBox, frame_f1_at_iou50
    box = (0, 0, 10, 10)
    assert frame_f1_at_iou50((DetectionBox(0, 0.9, box), DetectionBox(0, 0.8, box)), (DetectionBox(0, 1.0, box),)) == pytest.approx(2 / 3)
```

- [ ] Run `& "..\\..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_decision_reward_utility.py`; expect import failure.
- [ ] Implement `DetectionBox(label, score, box)` and `frame_f1_at_iou50`. Sort prediction scores descending, match each at most once to an unused same-class target with IoU >= 0.50, return 1.0 for empty/empty and 0.0 for only-one-empty.
- [ ] Reject non-finite values, negative labels, nonpositive boxes and invalid scores; rerun tests; expect PASS.
- [ ] Commit: `git add decision/reward_utility.py tests/test_decision_reward_utility.py; git commit -m "feat: add per-frame decision reward utility"`.

## Task 3: Canonical-label Evidence Builder

**Files:** Create `decision/build_reward_evidence.py`; modify `decision/reward_artifacts.py` and `tests/test_decision_reward_artifacts.py`.

- [ ] Write a failing test for mismatch with canonical split:

```python
def test_builder_rejects_prediction_split_that_disagrees_with_manifest(tmp_path: Path) -> None:
    from decision.build_reward_evidence import build_reward_evidence
    with pytest.raises(ValueError, match="canonical split"):
        build_reward_evidence(tmp_path / "predictions.jsonl", tmp_path / "base_split_manifest.csv", tmp_path / "yolo_dataset", tmp_path / "evidence.jsonl")
```

- [ ] Run the single test; expect import failure.
- [ ] Ingest normalized JSONL rows containing `frame_id`, `split`, `source`, `fold_id`, predictions for both candidates and both candidate provenance objects. Reject test rows, split disagreement, missing candidate, train non-OOF records and val non-held-out records.
- [ ] Read only `dataset_root/labels/train` and `dataset_root/labels/val`; convert YOLO boxes to original pixels; calculate each candidate F1; write evidence JSONL plus a sidecar report below `artifacts/runs/decision_evidence/`.
- [ ] Add CLI:

```powershell
& ".\.venv\Scripts\python.exe" -m decision.build_reward_evidence `
  --predictions artifacts\runs\decision_evidence\detector_predictions.jsonl `
  --split-manifest docs\base_split_manifest.csv `
  --dataset artifacts\yolo_dataset `
  --output artifacts\runs\decision_evidence\decision_v2_evidence.jsonl
```

- [ ] Run artifact/utility tests; expect PASS. Commit: `git add decision/build_reward_evidence.py decision/reward_artifacts.py tests/test_decision_reward_artifacts.py; git commit -m "feat: build validated decision reward evidence"`.

## Task 4: Decision v2 Candidate Trainer

**Files:** Create `decision/v2_experiment.py`, `decision/train_v2.py`, `decision/configs/decision_v2.yaml`, `tests/test_decision_v2_training.py`.

- [ ] Write a failing deterministic label test:

```python
def test_choose_reward_target_prefers_best_and_breaks_ties_to_det_ir() -> None:
    from decision.v2_experiment import choose_reward_target
    assert choose_reward_target({"det_ir": 0.8, "det_sar": 0.2}) == 0
    assert choose_reward_target({"det_ir": 0.5, "det_sar": 0.5}) == 0
```

- [ ] Run `& "..\\..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_decision_v2_training.py`; expect import failure.
- [ ] Implement `choose_reward_target`, verified-evidence SHA256, and feature assembly using only existing `build_decision_features(scene, quality)` plus evidence frame IDs. Train only evidence train rows and score only evidence val rows.
- [ ] Write weights/report below `artifacts/models/decision/decision_v2_candidate/` with status `candidate_not_promoted`, evidence hash, seed, split counts, validation mean utility and route counts. Do not touch `configs/model_registry.yaml` or formal Pipeline.
- [ ] Run trainer test and a CLI without evidence; it must fail loudly rather than consume test/in-sample data:

```powershell
& ".\.venv\Scripts\python.exe" -m decision.train_v2 `
  --config decision\configs\decision_v2.yaml `
  --evidence artifacts\runs\decision_evidence\decision_v2_evidence.jsonl
```

- [ ] Commit: `git add decision/v2_experiment.py decision/train_v2.py decision/configs/decision_v2.yaml tests/test_decision_v2_training.py; git commit -m "feat: add decision v2 candidate trainer"`.

## Task 5: Documentation and Regression

**Files:** Modify `decision/README.md`; modify `tests/test_collaboration_docs.py`.

- [ ] Add a failing documentation test asserting `cross_fitted`, `held_out_validation`, and `candidate_not_promoted` exist in the decision README.
- [ ] Run it and verify it fails.
- [ ] Document the two commands, OOF/held-out prerequisite, no automatic registry promotion, and the separate final validation mAP50 comparison against `rule_decision_v1`.
- [ ] Run:

```powershell
git diff --check
& "..\\..\\.venv\\Scripts\\python.exe" -m pytest -q -p no:cacheprovider
```

- [ ] Confirm zero whitespace errors and all tests pass. Commit: `git add decision/README.md tests/test_collaboration_docs.py; git commit -m "docs: explain decision v2 evidence workflow"`.

## Deferred Real Evidence Run

This PR does not train detectors. The next PR must train group-aware cross-fitted `det_ir` and `det_sar` experts, emit the normalized prediction JSONL, build evidence, then compare the trained candidate with `rule_decision_v1` on held-out validation by global mAP50. Freeze candidate, threshold and route only after that comparison; evaluate test once afterward.
