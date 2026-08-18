# Scene Group Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create deterministic, development-only group folds for selecting scene-model candidates without reading the fixed test split.

**Architecture:** `scene_understanding/group_validation.py` owns manifest parsing, composite sequence-group validation, deterministic stratum assignment, and immutable fold records. It is independent of PyTorch and model training. A focused test module supplies tiny CSV manifests and also verifies the canonical manifest behavior.

**Tech Stack:** Python 3.11, standard library `csv`/`hashlib`/`dataclasses`, pytest.

---

### Task 1: Define observable group-fold behavior

**Files:**
- Create: `tests/test_scene_group_validation.py`
- Create: `scene_understanding/group_validation.py`

- [ ] **Step 1: Write failing tests**

```python
from scene_understanding.group_validation import build_development_group_folds

folds = build_development_group_folds(manifest_path, fold_count=3, seed=20260705)
assert len(folds) == 3
assert set().union(*(set(fold.validation_filenames) for fold in folds)) == development_filenames
assert test_filenames.isdisjoint(
    set().union(*(set(fold.validation_filenames) | set(fold.training_filenames) for fold in folds))
)
```

Add focused cases for deterministic assignment, repeated numeric groups in
different strata, and a composite group that incorrectly spans `train` and
`test`.

- [ ] **Step 2: Verify RED**

Run: `& "..\\..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_scene_group_validation.py`

Expected: collection fails because `scene_understanding.group_validation` does
not exist.

- [ ] **Step 3: Implement the minimal public API**

```python
@dataclass(frozen=True, slots=True)
class DevelopmentGroupFold:
    fold_index: int
    training_filenames: tuple[str, ...]
    validation_filenames: tuple[str, ...]
    validation_group_keys: tuple[tuple[str, str, str], ...]

def build_development_group_folds(
    manifest_path: str | Path,
    *,
    fold_count: int = 3,
    seed: int = 20260705,
) -> tuple[DevelopmentGroupFold, ...]:
    ...
```

Read only the canonical manifest fields `filename`, `split`, `group`,
`sensor_type`, and `scene_label`. Use `(sensor_type, scene_label, group)` as
the group key and never place a `test` filename in a fold.

- [ ] **Step 4: Verify GREEN**

Run: `& "..\\..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_scene_group_validation.py`

Expected: all new tests pass.

### Task 2: Guard the public contract and regressions

**Files:**
- Modify: `tests/test_scene_group_validation.py`
- Modify: `scene_understanding/group_validation.py`

- [ ] **Step 1: Add failing malformed-manifest tests**

```python
with pytest.raises(GroupValidationError, match="missing required fields"):
    build_development_group_folds(missing_group_csv)

with pytest.raises(GroupValidationError, match="at least 3 development groups"):
    build_development_group_folds(too_small_stratum_csv, fold_count=3)
```

- [ ] **Step 2: Verify RED**

Run: `& "..\\..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_scene_group_validation.py`

Expected: failing behavior is missing validation or the expected error message.

- [ ] **Step 3: Add only the required validation**

Reject zero/negative folds, missing or empty fields, unsupported splits,
duplicate filenames, cross-boundary composite groups, and a stratum with fewer
groups than folds. Return sorted immutable tuples so repeated calls are byte
for-byte stable.

- [ ] **Step 4: Verify regression suite**

Run: `& "..\\..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_scene_group_validation.py tests/test_scene_experiment.py`

Expected: all tests pass; existing `scene_v1` behavior is unchanged.

### Task 3: Commit the isolated validation boundary

**Files:**
- Create: `scene_understanding/group_validation.py`
- Create: `tests/test_scene_group_validation.py`
- Create: `docs/superpowers/specs/2026-08-18-scene-group-validation-design.md`
- Create: `docs/superpowers/plans/2026-08-18-scene-group-validation.md`

- [ ] **Step 1: Run full project verification**

Run: `& "..\\..\\.venv\\Scripts\\python.exe" -m pytest -q -p no:cacheprovider`

Expected: all tracked tests pass. Model artifacts are intentionally not needed
for this unit because it only reads manifests.

- [ ] **Step 2: Check patch hygiene**

Run: `git diff --check; git status --short`

Expected: only the four files above are modified or added.

- [ ] **Step 3: Commit**

```powershell
git add scene_understanding/group_validation.py tests/test_scene_group_validation.py docs/superpowers/specs/2026-08-18-scene-group-validation-design.md docs/superpowers/plans/2026-08-18-scene-group-validation.md
git commit -m "feat: add scene group validation folds"
```
