# Sensor V1 Fixed-Test Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Add a reproducible, pixel-only offline evaluation for the frozen sensor_v1 IR/SAR resolver on the immutable R1 test split.

**Architecture:** Add a small evaluator beside scene_understanding/evaluate.py. It reuses the frozen manifest, existing dataset, deterministic transform, ResNet18 builder, and safe weight loader. It writes evidence only beside ignored model artifacts.

**Tech Stack:** Python 3.11, PyTorch, torchvision, scikit-learn, PyYAML, pytest.

---

## File Map

- Modify: scene_understanding/sensor_experiment.py — canonical test metrics path.
- Create: scene_understanding/evaluate_sensor.py — test loader, artifact validation, inference, report and CLI.
- Modify: tests/test_sensor_experiment.py — metrics path regression.
- Create: tests/test_sensor_evaluation.py — split selection, report and failure tests.
- Modify: scene_understanding/README.md — actual model status and evaluation command.
- Modify: tests/test_collaboration_docs.py — README regression.

### Task 1: Freeze the Canonical Metrics Path

**Files:**
- Modify: scene_understanding/sensor_experiment.py
- Test: tests/test_sensor_experiment.py

- [ ] **Step 1: Write the failing test**

    def test_sensor_config_uses_a_canonical_test_metrics_path() -> None:
        from scene_understanding.sensor_experiment import load_sensor_config

        config = load_sensor_config(ROOT / "scene_understanding" / "configs" / "sensor_v1.yaml")
        assert config.metrics_path == config.output_root / "metrics_test.json"

- [ ] **Step 2: Run the test to verify it fails**

Run:

    & "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_sensor_experiment.py::test_sensor_config_uses_a_canonical_test_metrics_path

Expected: FAIL because SensorExperimentConfig has no metrics_path.

- [ ] **Step 3: Implement the minimal path property**

Add after reference_output_path:

    @property
    def metrics_path(self) -> Path:
        return self.output_root / "metrics_test.json"

Do not make the output location configurable.

- [ ] **Step 4: Run focused tests**

Run:

    & "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_sensor_experiment.py

Expected: PASS.

- [ ] **Step 5: Commit**

    git add scene_understanding/sensor_experiment.py tests/test_sensor_experiment.py
    git commit -m "feat: define sensor test metrics path"

### Task 2: Implement Pixel-Only Fixed-Test Evaluation

**Files:**
- Create: scene_understanding/evaluate_sensor.py
- Create: tests/test_sensor_evaluation.py

- [ ] **Step 1: Write failing loader and report tests**

    def test_sensor_evaluator_selects_only_frozen_test_split() -> None:
        from scene_understanding.evaluate_sensor import build_formal_sensor_test_loader
        from scene_understanding.sensor_experiment import load_sensor_config

        loader = build_formal_sensor_test_loader(
            load_sensor_config(ROOT / "scene_understanding" / "configs" / "sensor_v1.yaml")
        )
        assert len(loader.dataset) == 106
        assert loader.dataset.dataset.class_to_index == {"IR": 0, "SAR": 1}

For a temporary config, patch the model and loader with deterministic logits and assert:

    report = evaluate_formal_sensor(config, overwrite=True)
    assert report["test_samples"] == 4
    assert report["classes"] == ["IR", "SAR"]
    assert report["confusion_matrix"] == [[1, 1], [0, 2]]
    assert report["metrics"]["accuracy"] == pytest.approx(0.75)
    assert report["low_confidence"]["threshold"] == 0.75
    assert config.metrics_path.is_file()

The fixture supplies image and target only; prediction must never use filename, path, scene, metadata, or sensor_type.

- [ ] **Step 2: Add hard-failure tests**

    def test_sensor_evaluator_rejects_weight_hash_drift(tmp_path: Path) -> None:
        with pytest.raises(SensorExperimentError, match="pytorch_weight_sha256"):
            evaluate_formal_sensor(config_with_mismatched_model_spec, overwrite=True)

    def test_sensor_evaluator_rejects_non_finite_logits(monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(module, "build_sensor_model", lambda: NonFiniteSensor())
        with pytest.raises(SensorExperimentError, match="non-finite"):
            evaluate_formal_sensor(config, overwrite=True)

- [ ] **Step 3: Run the tests to verify they fail**

Run:

    & "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_sensor_evaluation.py

Expected: FAIL because scene_understanding.evaluate_sensor does not exist.

- [ ] **Step 4: Implement the evaluator**

Create these public functions:

    def build_formal_sensor_test_loader(config: SensorExperimentConfig) -> DataLoader: ...
    def evaluate_formal_sensor(config: SensorExperimentConfig, *, overwrite: bool = False) -> dict[str, object]: ...

Loader requirements:
- Call validate_sensor_manifest(config).
- Use MultiModalManifestDataset with mode="classification", build_scene_evaluation_transform(), classification_target_column="sensor_type", and class_to_index={"IR": 0, "SAR": 1}.
- Select only split == "test", require 106 rows, then return a non-shuffled DataLoader.

Evaluator requirements:
1. Reject a missing checkpoint, existing report without overwrite, or absent/malformed model_spec.yaml.
2. Safe-load YAML; require matching model_id, model_version, postprocess.classes exactly ["IR", "SAR"], and pytorch_weight_sha256 matching the current checkpoint hash.
3. Load build_sensor_model with load_scene_weights; infer under torch.inference_mode; calculate torch.softmax(logits, dim=1); reject non-finite values and unexpected [N,2] shape.
4. Calculate accuracy, fixed-order confusion_matrix(labels, predictions, labels=[0, 1]), and per-class recall. A zero-support class has recall 0.0.
5. Mark low confidence when top probability is lower than 0.75, matching LogitSensorResolver.
6. Strictly serialize with allow_nan=False to config.metrics_path.

Report shape:

    {
        "model_id": "sensor_v1",
        "model_version": "1.0.0",
        "status": "formal_tested",
        "split": "test",
        "test_samples": 106,
        "classes": ["IR", "SAR"],
        "metrics": {"accuracy": 0.0},
        "confusion_matrix": [[0, 0], [0, 0]],
        "per_class_recall": {"IR": 0.0, "SAR": 0.0},
        "low_confidence": {"threshold": 0.75, "count": 0, "rate": 0.0},
        "weight_sha256": "...",
        "provenance": {"config_sha256": "...", "scene_manifest_sha256": "..."},
    }

Add main() with --config and explicit --overwrite-artifacts, matching scene_understanding.evaluate.

- [ ] **Step 5: Run sensor tests**

Run:

    & "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_sensor_evaluation.py tests/test_sensor_experiment.py tests/test_sensor_resolver.py

Expected: PASS.

- [ ] **Step 6: Commit**

    git add scene_understanding/evaluate_sensor.py tests/test_sensor_evaluation.py
    git commit -m "feat: evaluate sensor routing on frozen test split"

### Task 3: Correct Handoff Documentation and Generate Evidence

**Files:**
- Modify: scene_understanding/README.md
- Modify: tests/test_collaboration_docs.py

- [ ] **Step 1: Add failing documentation regression**

    def test_scene_readme_documents_sensor_test_evaluation_and_board_boundary() -> None:
        readme = (ROOT / "scene_understanding" / "README.md").read_text(encoding="utf-8")
        assert "evaluate_sensor" in readme
        assert "metrics_test.json" in readme
        assert "不重新训练" in readme
        assert "不替代隐藏测试检测 mAP" in readme

- [ ] **Step 2: Run it to verify failure**

Run:

    & "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py::test_scene_readme_documents_sensor_test_evaluation_and_board_boundary

Expected: FAIL because the README claims sensor_v1 is not trained or deployed.

- [ ] **Step 3: Update README**

Replace the stale status with this boundary: imported GPU checkpoint, static ONNX, Ascend310B4 OM/ACL semantic parity, and anonymous AUTO route are complete. The model only resolves sensor type; its offline routing metric is not detector mAP, official candidate promotion, or a new hardware benchmark.

Add:

    & ".\.venv\Scripts\python.exe" -m scene_understanding.evaluate_sensor --config scene_understanding/configs/sensor_v1.yaml

Document that it writes artifacts/models/sensor/sensor_v1/metrics_test.json, uses only frozen test labels for offline scoring, requires restored ignored sensor artifacts, and neither retrains nor changes board files.

- [ ] **Step 4: Run documentation and module tests**

Run:

    & "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py tests/test_sensor_experiment.py tests/test_sensor_evaluation.py

Expected: PASS.

- [ ] **Step 5: Generate local evidence**

Run from the main repository checkout where ignored sensor artifacts exist:

    & ".\.venv\Scripts\python.exe" -m scene_understanding.evaluate_sensor --config scene_understanding/configs/sensor_v1.yaml --overwrite-artifacts

Expected: a strict JSON report at artifacts/models/sensor/sensor_v1/metrics_test.json. Confirm model.pth, ONNX, source data, and board paths did not change.

- [ ] **Step 6: Run full suite and commit**

Run:

    & "..\..\.venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider

Expected: all tests pass.

    git add scene_understanding/README.md tests/test_collaboration_docs.py
    git commit -m "docs: record sensor routing evaluation"

## Plan Self-Review

- Spec coverage: Task 1 freezes the evidence path; Task 2 covers fixed-test pixel inference, binary ordering, hashes, finite values, confidence, and strict JSON; Task 3 corrects the handoff and generates ignored evidence.
- No deferred work: every required behavior has a file, test, implementation detail, and verification command.
- Type consistency: all tasks use SensorExperimentConfig, SensorExperimentError, metrics_path, build_sensor_model, load_scene_weights, and fixed IR,SAR ordering.
