# GPU Training Handoff and Incremental Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make official R2 incremental GPU training genuinely apply distillation and produce a cryptographically verifiable handoff bundle that the owner computer can import without GitHub or raw-data transfer.

**Architecture:** Keep public executable code in the repository and keep the operator runbook under ignored local artifacts. Formal training uses an Ultralytics DetectionTrainer subclass that returns the already extended student and Ultralytics' device-safe distillation wrapper, while callbacks collect proof that distillation ran. A profile-driven ZIP handoff tool validates metadata and registry identities both before packaging and before atomic import.

**Tech Stack:** Python 3.11, PyTorch, Ultralytics 8.4.120, PyYAML, `zipfile`, `hashlib`, pytest, PowerShell documentation.

---

## File Map

- Create `incremental/base_checkpoint.py`: registry-backed checkpoint identity verification.
- Create `incremental/ultralytics_kd.py`: formal Trainer class factory and distillation evidence collector.
- Modify `incremental/train_incremental.py`: use verified checkpoint and formal distillation integration.
- Modify `incremental/configs/official_round_1_ir.yaml`: declare formal feature-distillation settings.
- Modify `incremental/configs/official_round_1_sar.yaml`: declare formal feature-distillation settings.
- Modify `detection/requirements.txt`: pin the Ultralytics API version used by formal distillation.
- Modify `tools/check_training_environment.py`: add an explicit CUDA-required gate.
- Create `tools/gpu_handoff.py`: package and verify private GPU result archives.
- Create `tests/test_incremental_formal_training.py`: checkpoint and Trainer integration tests.
- Create `tests/test_gpu_handoff.py`: archive integrity and atomic import tests.
- Modify `tests/test_training_environment.py`: CUDA-required CLI tests.
- Modify `tests/test_collaboration_docs.py`: public/private documentation consistency tests.
- Modify `README.md`: remove the private runbook link and keep truthful status.
- Modify `incremental/README.md`: correct official output and handoff commands.
- Delete tracked `docs/gpu_machine_runbook.md` after copying its corrected version to ignored local artifacts.
- Create local ignored `artifacts/private_guides/gpu_machine_runbook.md`: single private operator manual.

### Task 1: Enforce CUDA and registered base checkpoint identity

**Files:**
- Create: `incremental/base_checkpoint.py`
- Modify: `tools/check_training_environment.py`
- Test: `tests/test_incremental_formal_training.py`
- Test: `tests/test_training_environment.py`

- [ ] **Step 1: Write failing checkpoint identity tests**

Add tests that construct a temporary registry and assert that `verify_registered_checkpoint()` accepts only a matching detection/PyTorch resource and exact SHA256. Include wrong digest, wrong module, missing digest, and swapped IR/SAR model IDs.

```python
identity = verify_registered_checkpoint(
    model_version="det_ir_v1",
    checkpoint_path=weight,
    registry_path=registry,
)
assert identity.sha256 == sha256(weight.read_bytes()).hexdigest()

with pytest.raises(ConfigError, match="sha256 mismatch"):
    verify_registered_checkpoint(
        model_version="det_ir_v1",
        checkpoint_path=wrong_weight,
        registry_path=registry,
    )
```

- [ ] **Step 2: Run checkpoint tests and verify failure**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_incremental_formal_training.py
```

Expected: collection or import failure because `incremental.base_checkpoint` does not exist.

- [ ] **Step 3: Implement registry-backed verification**

Implement a frozen `VerifiedCheckpoint` containing `model_id`, `path`, and `sha256`. Load `pipeline.model_registry`, require `module == "detection"`, `backend == "pytorch"`, and a non-empty registry digest, then compare the local file hash with `hmac.compare_digest`.

```python
@dataclass(frozen=True, slots=True)
class VerifiedCheckpoint:
    model_id: str
    path: Path
    sha256: str

def verify_registered_checkpoint(*, model_version, checkpoint_path, registry_path):
    resource = load_model_registry(registry_path).get(model_version)
    if resource.module != "detection" or resource.backend != "pytorch":
        raise ConfigError("formal incremental base model must be a PyTorch detection resource")
    actual = sha256_file(checkpoint_path)
    if resource.sha256 is None or not hmac.compare_digest(actual, resource.sha256):
        raise ConfigError(f"sha256 mismatch for registered base model {model_version}")
    return VerifiedCheckpoint(model_version, checkpoint_path.resolve(), actual)
```

- [ ] **Step 4: Add explicit `--require-cuda` behavior**

Update the environment CLI so `--require-cuda` returns exit code 2 when dependencies are present but `accelerator.cuda_available` is false. Keep `--report-only` diagnostic behavior.

```python
cuda_missing = args.require_cuda and not report["accelerator"]["cuda_available"]
if not args.report_only and (not report["ok"] or cuda_missing):
    return 2
```

- [ ] **Step 5: Run Task 1 tests**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_incremental_formal_training.py `
  tests/test_training_environment.py
```

Expected: all tests pass.

### Task 2: Make formal Ultralytics distillation observable and mandatory

**Files:**
- Create: `incremental/ultralytics_kd.py`
- Modify: `incremental/train_incremental.py`
- Modify: `incremental/configs/official_round_1_ir.yaml`
- Modify: `incremental/configs/official_round_1_sar.yaml`
- Modify: `detection/requirements.txt`
- Test: `tests/test_incremental_formal_training.py`

- [ ] **Step 1: Write failing Trainer identity and evidence tests**

Use fake student, teacher wrapper, and trainer objects to assert that the Trainer factory returns the exact captured student, that batch callbacks record finite `dis_loss`, matching teacher/student devices, and at least one positive distillation loss.

```python
trainer_cls = build_incremental_trainer(student, evidence)
trainer = object.__new__(trainer_cls)
assert trainer.get_model() is student

evidence.record_batch(fake_trainer)
assert evidence.kd_step_count == 1
assert evidence.teacher_device == evidence.student_device
```

Also test `evidence.require_complete()` rejects zero steps, missing `dis_loss`, non-finite losses, device mismatch, and empty convergence.

- [ ] **Step 2: Run the new tests and verify failure**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_incremental_formal_training.py
```

Expected: import failure for `incremental.ultralytics_kd`.

- [ ] **Step 3: Implement Trainer and evidence collector**

Create `DistillationEvidence` with per-batch records and epoch aggregation. Create a lazy Trainer factory so importing `incremental` does not require Ultralytics.

```python
def build_incremental_trainer(student_model, evidence):
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    class IncrementalKDTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return student_model

    IncrementalKDTrainer.__name__ = "IncrementalKDTrainer"
    return IncrementalKDTrainer
```

The callback reads `trainer.loss_items["dis_loss"]`, unwraps `trainer.model.teacher_model` and `student_model`, validates devices and records `trainer.epoch`.

- [ ] **Step 4: Replace the instance-level forward patch**

For formal rounds, call:

```python
trainer_cls = build_incremental_trainer(student_nn, evidence)
student.add_callback("on_train_batch_end", evidence.record_batch)
student.train(
    trainer=trainer_cls,
    distill_model=str(verified_checkpoint.path),
    dis=training["distillation_weight"],
    ...,
)
evidence.require_complete()
```

Remove the old `_kd_injected_train_forward` path from formal training. Save `kd_step_count`, `distillation_backend`, device evidence and convergence records in strict JSON with `allow_nan=False`. Do not write candidate or metadata when evidence is incomplete.

- [ ] **Step 5: Pin and configure the formal backend**

Set `ultralytics==8.4.120` and change the official configs to:

```yaml
training:
  distillation_backend: ultralytics_feature_distillation
  distillation_weight: 0.5
```

Keep proxy-only mathematical helpers for tests, but do not claim they are the formal backend.

- [ ] **Step 6: Run incremental tests**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_incremental_formal_training.py `
  tests/test_incremental_training.py `
  tests/test_official_incremental_preflight.py
```

Expected: all tests pass and formal metadata tests assert positive KD evidence.

### Task 3: Build the verifiable GPU handoff archive

**Files:**
- Create: `tools/gpu_handoff.py`
- Create: `tests/test_gpu_handoff.py`

- [ ] **Step 1: Write failing incremental bundle round-trip tests**

Create two fake sensor directories with candidate weights and strict training metadata, plus a commands file. Pack them, verify them into a destination, and assert byte-for-byte weights and verification report.

```python
archive = pack_gpu_handoff(
    profile="incremental_round_1",
    source_root=source,
    commands_path=commands,
    output_path=tmp_path / "handoff.zip",
    environment=environment,
    registry_path=registry,
)
imported = verify_gpu_handoff(
    archive_path=archive,
    output_root=tmp_path / "imports",
    registry_path=registry,
)
assert (imported / "payload/ir/candidate_round_1.pt").read_bytes() == b"ir"
```

- [ ] **Step 2: Write failing hostile-archive tests**

Cover `../escape`, absolute paths, backslashes, duplicate members, symlink entries, undeclared extras, missing required files, size mismatch, SHA mismatch, malformed/non-standard JSON, metadata/model mismatch, destination collision and simulated publication failure.

- [ ] **Step 3: Run handoff tests and verify failure**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_gpu_handoff.py
```

Expected: import failure because `tools.gpu_handoff` does not exist.

- [ ] **Step 4: Implement strict manifest and pack profiles**

Define schema `xa_gpu_handoff_v1`, profiles `incremental_round_1` and `decision_v2`, and dataclasses for manifest entries. Use POSIX relative paths only, strict `json.dumps(..., allow_nan=False)`, and sorted archive members.

For incremental bundles require:

```text
payload/ir/candidate_round_1.pt
payload/ir/training_metadata.json
payload/sar/candidate_round_1.pt
payload/sar/training_metadata.json
payload/commands.txt
handoff_manifest.json
```

Cross-check metadata candidate/base SHA256 and registered base identities before writing the archive.

- [ ] **Step 5: Implement safe verification and atomic import**

Read each ZIP member through `ZipFile.open`, never `extractall`. Reject unsafe metadata and undeclared members, verify byte counts and SHA256, then write into a unique staging directory. Publish with `Path.replace()` only after every check succeeds and write `verification_report.json` after publication.

- [ ] **Step 6: Add CLI subcommands**

```powershell
python -m tools.gpu_handoff pack `
  --profile incremental_round_1 `
  --source artifacts\models\incremental\round_1 `
  --commands-file artifacts\runs\gpu_commands.txt `
  --output D:\transfer\incremental_round_1.zip

python -m tools.gpu_handoff verify `
  --archive D:\transfer\incremental_round_1.zip `
  --output-root artifacts\imported_gpu_runs
```

- [ ] **Step 7: Run handoff tests**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_gpu_handoff.py
```

Expected: all round-trip and hostile archive tests pass.

### Task 4: Correct the public/private documentation boundary

**Files:**
- Modify: `README.md`
- Modify: `incremental/README.md`
- Modify: `tests/test_collaboration_docs.py`
- Delete: `docs/gpu_machine_runbook.md`
- Create outside Git: `artifacts/private_guides/gpu_machine_runbook.md`

- [ ] **Step 1: Write failing documentation consistency tests**

Assert the root README does not contain `docs/gpu_machine_runbook.md`, the tracked file is absent, and the incremental README contains the formal candidate names, `gpu_handoff pack`, `gpu_handoff verify`, `accelerator.cuda_available`, and the statement that weights must not enter Git.

- [ ] **Step 2: Run documentation tests and verify failure**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py
```

Expected: failure on tracked private guide and stale proxy output names.

- [ ] **Step 3: Produce the private single-file manual**

Update the existing guide so its two paths are clearly separated and every formal GPU command uses `--require-cuda`, registered weights, strict completion checks, and `gpu_handoff pack`. Copy it to the root workspace ignored path:

`artifacts/private_guides/gpu_machine_runbook.md`

Then delete the tracked `docs/gpu_machine_runbook.md` and remove its root README link.

- [ ] **Step 4: Correct the public incremental README**

Document official outputs:

```text
candidate_round_1.pt
incremental_data.yaml
training_metadata.json
```

Include only the public pack/verify interface, not private source paths or the full GPU operator sequence.

- [ ] **Step 5: Run documentation tests**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py
```

Expected: all tests pass.

### Task 5: End-to-end verification

**Files:**
- Verify all files above.

- [ ] **Step 1: Run focused suites**

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_incremental_formal_training.py `
  tests/test_incremental_training.py `
  tests/test_official_incremental_preflight.py `
  tests/test_gpu_handoff.py `
  tests/test_training_environment.py `
  tests/test_collaboration_docs.py
```

- [ ] **Step 2: Run all tests**

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider
```

- [ ] **Step 3: Run repository checks**

```powershell
git diff --check
git status --short
git check-ignore artifacts/private_guides/gpu_machine_runbook.md
```

Expected: tests pass, diff check is clean, the private guide is ignored, and no model/archive/raw-data file is staged.

- [ ] **Step 4: Inspect final handoff boundary**

Confirm the public diff contains code, tests, public README corrections and deletion of the tracked runbook only. Confirm the private guide exists under the root workspace `artifacts/private_guides/` and is absent from `git ls-files`.
