# Data Safety Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make dataset materialization, label loading, auditing, and candidate image processing fail safely without mutating restricted source data or accepting ambiguous samples.

**Architecture:** Put YOLO label semantics in `data_pipeline/yolo_labels.py` and pixel operations in `data_pipeline/image_processing.py`. Raw materialization becomes copy-or-verify, while processed datasets are built in a staging directory, validated, and promoted only after all checks pass.

**Tech Stack:** Python 3.10+, pathlib, tempfile, shutil, hashlib, NumPy, Pillow, optional OpenCV, pytest.

---

## File Map

- Create `data_pipeline/yolo_labels.py`: strict shared YOLO parser and contextual error type.
- Create `data_pipeline/image_processing.py`: sensor-aware mode lookup and pixel operations.
- Modify `data_pipeline/dataset.py`: strict labels and classification targets.
- Modify `tools/audit_dataset.py`: reuse label parser and reject unknown metadata.
- Modify `tools/build_incremental_manifest.py`: propagate label failures.
- Modify `tools/prepare_yolo_dataset.py`: copy-or-verify materialization.
- Modify `tools/make_processed_yolo_dataset.py`: staging, path safety, validation, portable metadata.
- Modify `data_pipeline/augmentation_ir.py` and `data_pipeline/augmentation_sar.py`: remain the single preset sources.
- Test in `tests/test_dataset_audit.py`, `tests/test_dataset_split.py`, `tests/test_data_bootstrap.py`, and `tests/test_data_engineering_manifests.py`.

### Task 1: Add strict shared YOLO label parsing

**Files:**
- Create: `data_pipeline/yolo_labels.py`
- Modify: `data_pipeline/dataset.py:83-98`
- Modify: `tools/audit_dataset.py:92-132`
- Modify: `tools/build_incremental_manifest.py:61-78`
- Test: `tests/test_dataset_audit.py`
- Test: `tests/test_data_engineering_manifests.py`

- [ ] **Step 1: Write failing parser and Dataset tests**

Add `import pytest` and `from common.errors import InputError` to `tests/test_data_engineering_manifests.py`, then add tests that distinguish a real empty label from a missing or malformed label:

```python
def test_dataset_accepts_present_empty_label_file(tmp_path: Path):
    label = tmp_path / "empty.txt"
    label.write_text("", encoding="utf-8")
    dataset = object.__new__(MultiModalManifestDataset)
    dataset.manifest_path = tmp_path / "manifest.csv"

    labels = dataset._read_detection_labels({"label_path": label.name})

    assert labels.shape == (0, 5)


@pytest.mark.parametrize(
    "content, message",
    [
        ("0 0.5 0.5 0.2\n", "expected 5 columns"),
        ("x 0.5 0.5 0.2 0.2\n", "class id"),
        ("0 nan 0.5 0.2 0.2\n", "finite"),
        ("0 1.2 0.5 0.2 0.2\n", "outside image bounds"),
    ],
)
def test_dataset_rejects_malformed_labels(tmp_path: Path, content: str, message: str):
    label = tmp_path / "bad.txt"
    label.write_text(content, encoding="utf-8")
    dataset = object.__new__(MultiModalManifestDataset)
    dataset.manifest_path = tmp_path / "manifest.csv"

    with pytest.raises(InputError, match=message):
        dataset._read_detection_labels({"label_path": label.name})


def test_dataset_rejects_missing_label(tmp_path: Path):
    dataset = object.__new__(MultiModalManifestDataset)
    dataset.manifest_path = tmp_path / "manifest.csv"

    with pytest.raises(InputError, match="missing.txt"):
        dataset._read_detection_labels({"label_path": "missing.txt"})
```

Add the incremental-manifest regression:

```python
def test_incremental_manifest_rejects_missing_label(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    label = next((dataset / "labels").rglob("*.txt"))
    label.unlink()

    with pytest.raises(InputError, match=label.name):
        build_incremental_manifest(dataset, tmp_path / "incremental.csv")
```

- [ ] **Step 2: Run the new tests and verify RED**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_data_engineering_manifests.py -k "empty_label or malformed_labels or missing_label"
```

Expected: FAIL because missing labels currently return an empty `(0, 5)` array and malformed rows are skipped.

- [ ] **Step 3: Implement `data_pipeline/yolo_labels.py`**

Create the shared parser with these public values:

```python
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from common.errors import InputError


@dataclass(frozen=True, slots=True)
class YoloBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def as_row(self) -> tuple[float, float, float, float, float]:
        return (
            float(self.class_id),
            self.x_center,
            self.y_center,
            self.width,
            self.height,
        )


class YoloLabelError(InputError):
    def __init__(self, code: str, path: Path, line_number: int | None, detail: str) -> None:
        self.code = code
        self.path = path
        self.line_number = line_number
        self.detail = detail
        location = str(path) if line_number is None else f"{path}: line {line_number}"
        super().__init__(f"{location}: {detail}")


def parse_yolo_label(path: str | Path, class_count: int | None = None) -> tuple[YoloBox, ...]:
    label_path = Path(path)
    if not label_path.is_file():
        raise YoloLabelError("missing_label", label_path, None, "label file does not exist")

    boxes: list[YoloBox] = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise YoloLabelError("invalid_columns", label_path, line_number, "expected 5 columns")
        try:
            class_id = int(fields[0])
        except ValueError as exc:
            raise YoloLabelError("invalid_class_id", label_path, line_number, "class id must be an integer") from exc
        try:
            x, y, width, height = (float(value) for value in fields[1:])
        except ValueError as exc:
            raise YoloLabelError("invalid_number", label_path, line_number, "coordinates must be numeric") from exc
        values = (x, y, width, height)
        if not all(math.isfinite(value) for value in values):
            raise YoloLabelError("invalid_number", label_path, line_number, "coordinates must be finite")
        if class_id < 0 or (class_count is not None and class_id >= class_count):
            raise YoloLabelError("invalid_class_id", label_path, line_number, f"class id {class_id} is out of range")
        eps = 1e-6
        in_range = (
            -eps <= x <= 1 + eps
            and -eps <= y <= 1 + eps
            and 0 < width <= 1 + eps
            and 0 < height <= 1 + eps
            and -eps <= x - width / 2
            and x + width / 2 <= 1 + eps
            and -eps <= y - height / 2
            and y + height / 2 <= 1 + eps
        )
        if not in_range:
            raise YoloLabelError("invalid_box", label_path, line_number, "box is outside image bounds")
        boxes.append(YoloBox(class_id, x, y, width, height))
    return tuple(boxes)
```

- [ ] **Step 4: Route Dataset and incremental manifest loading through the parser**

Replace the Dataset label loop with:

```python
boxes = parse_yolo_label(label_path)
if not boxes:
    return np.zeros((0, 5), dtype=np.float32)
return np.asarray([box.as_row() for box in boxes], dtype=np.float32)
```

In `build_incremental_manifest()`, call `parse_yolo_label(label_path)` and derive `class_ids` from `box.class_id`. Do not catch `YoloLabelError`; the CLI boundary will report it.

- [ ] **Step 5: Adapt `read_yolo_label()` without changing its public return type**

Keep callers compatible by wrapping the shared parser:

```python
def read_yolo_label(label_path: Path, class_count: int | None = None) -> tuple[list[int], list[AuditIssue]]:
    try:
        boxes = parse_yolo_label(label_path, class_count)
    except YoloLabelError as exc:
        return [], [AuditIssue(exc.code, label_path.name, exc.detail)]
    if not boxes:
        return [], [AuditIssue("empty_label", label_path.name, "label file has no boxes", fatal=False)]
    return [box.class_id for box in boxes], []
```

- [ ] **Step 6: Reject unknown classification targets**

Replace the `-1` fallback in `MultiModalManifestDataset.__getitem__()`:

```python
scene_label = row.get("scene_label", "")
try:
    target = self.scene_to_index[scene_label]
except KeyError as exc:
    raise InputError(f"unknown scene_label {scene_label!r} in {self.manifest_path}") from exc
```

Add:

```python
def test_classification_dataset_rejects_unknown_scene(tmp_path: Path):
    image = tmp_path / "ir_r1_base_unknown_000001.png"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(image)
    manifest = tmp_path / "scene.csv"
    manifest.write_text(
        "image_path,scene_label,sensor_type,split\n"
        f"{image.name},unknown,IR,test\n",
        encoding="utf-8",
    )

    dataset = MultiModalManifestDataset(manifest, mode="classification")
    with pytest.raises(InputError, match="unknown scene_label"):
        dataset[0]
```

- [ ] **Step 7: Run focused tests and verify GREEN**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_dataset_audit.py tests/test_data_engineering_manifests.py
```

Expected: all selected tests PASS.

- [ ] **Step 8: Commit the shared label parser**

```powershell
git add data_pipeline/yolo_labels.py data_pipeline/dataset.py tools/audit_dataset.py tools/build_incremental_manifest.py tests/test_dataset_audit.py tests/test_data_engineering_manifests.py
git commit -m "fix: reject invalid dataset labels"
```

### Task 2: Replace hard-link materialization with copy-or-verify

**Files:**
- Modify: `tools/prepare_yolo_dataset.py:176-243`
- Test: `tests/test_dataset_split.py`
- Test: `tests/test_data_bootstrap.py`

- [ ] **Step 1: Write failing independence and stale-target tests**

```python
def test_materialized_files_are_independent_copies(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)
    source_hash = file_sha256(records[0].image)

    destination = next(output.rglob(records[0].image.name))
    destination.write_bytes(b"changed")

    assert file_sha256(records[0].image) == source_hash


def test_materialize_rejects_existing_mismatched_target(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    stale = output / "images" / "train" / split.train[0].image.name
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")

    with pytest.raises(ValueError, match="hash mismatch"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)
```

- [ ] **Step 2: Run the tests and verify RED**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_dataset_split.py -k "independent_copies or mismatched_target"
```

Expected: the hard-link test FAILS because modifying the destination changes the source; the stale target test FAILS because existing files are accepted.

- [ ] **Step 3: Implement copy-or-verify**

Replace `_link_or_copy()` with:

```python
def _copy_or_verify(source: Path, destination: Path) -> str:
    source_hash = _sha256(source)
    if destination.exists():
        if not destination.is_file() or _sha256(destination) != source_hash:
            raise ValueError(f"{destination}: existing destination hash mismatch")
        return "verified"
    shutil.copy2(source, destination)
    if _sha256(destination) != source_hash:
        raise ValueError(f"{destination}: copied file hash mismatch")
    return "copy"
```

Call `_copy_or_verify()` for image and label targets. After all copies, verify the target image/label hashes before writing `dataset.yaml` and manifests.

- [ ] **Step 4: Run split and bootstrap tests**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_dataset_split.py tests/test_data_bootstrap.py
```

Expected: all selected tests PASS, including the existing stale-bootstrap regression.

- [ ] **Step 5: Commit safe materialization**

```powershell
git add tools/prepare_yolo_dataset.py tests/test_dataset_split.py tests/test_data_bootstrap.py
git commit -m "fix: copy and verify materialized datasets"
```

### Task 3: Centralize image processing and make CLAHE strict

**Files:**
- Create: `data_pipeline/image_processing.py`
- Modify: `tools/make_processed_yolo_dataset.py:16-91`
- Modify: `data_pipeline/augmentation_ir.py`
- Modify: `data_pipeline/augmentation_sar.py`
- Test: `tests/test_data_engineering_manifests.py`

- [ ] **Step 1: Write failing strict-CLAHE and preset tests**

Add `import builtins`, `import pytest`, and `from common.errors import ConfigError` to the test module. Update existing direct `process_image()` test calls to pass an explicit `sensor="IR"` or `sensor="SAR"`, then add:

```python
def test_clahe_requires_opencv(monkeypatch):
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(ConfigError, match="OpenCV"):
        process_image(Image.new("L", (8, 8), 64), "clahe", sensor="IR")


def test_sensor_presets_drive_different_clahe_parameters():
    assert get_process_parameters("clahe", "IR")["clip_limit"] == 2.0
    assert get_process_parameters("clahe", "SAR")["clip_limit"] == 1.5
```

- [ ] **Step 2: Run the tests and verify RED**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_data_engineering_manifests.py -k "clahe_requires or sensor_presets"
```

Expected: FAIL because CLAHE currently catches `ImportError` and silently runs `ImageOps.equalize`, while parameters are hard-coded.

- [ ] **Step 3: Implement the shared image-processing API**

Create these stable functions in `data_pipeline/image_processing.py`; import `math`, `Path`, `ConfigError`, and the two preset mappings explicitly:

```python
PROCESS_MODES = {
    "raw", "clahe", "denoise", "denoise_light", "denoise_medium",
    "denoise_strong", "sharpen", "brightness", "clahe_denoise",
}


def sensor_from_filename(path: str | Path) -> str:
    token = Path(path).stem.lower().split("_", 1)[0]
    return token.upper() if token in {"ir", "sar"} else "UNKNOWN"


def get_process_parameters(mode: str, sensor: str, brightness_factor: float | None = None) -> dict[str, object]:
    presets = IR_PROCESS_PRESETS if sensor == "IR" else SAR_PROCESS_PRESETS if sensor == "SAR" else None
    if presets is None:
        raise ConfigError(f"unsupported sensor for image processing: {sensor}")
    try:
        parameters = dict(presets[mode])
    except KeyError as exc:
        raise ConfigError(f"unknown process mode: {mode}") from exc
    if mode == "brightness" and brightness_factor is not None:
        if not math.isfinite(brightness_factor) or brightness_factor <= 0:
            raise ConfigError("brightness_factor must be a positive finite number")
        parameters["factor"] = brightness_factor
    return parameters
```

Implement `process_image(image, mode, *, sensor, brightness_factor=None)` with Pillow for median filter, unsharp mask, and brightness. For CLAHE, import `cv2` in a narrow `try/except ImportError` and raise `ConfigError("OpenCV is required for CLAHE processing")`; do not catch processing exceptions or call `ImageOps.equalize`.

Return the processed `Image.Image` so existing callers remain compatible. Add:

```python
def processing_backend(mode: str) -> str:
    if mode == "raw":
        return "copy"
    if mode in {"clahe", "clahe_denoise"}:
        return "opencv"
    return "pillow"
```

The dataset tool obtains report metadata from `get_process_parameters()` and `processing_backend()` rather than changing the `process_image()` return type.

- [ ] **Step 4: Delegate the tool to the shared module**

Remove the duplicate `PROCESS_PARAMS`, `_apply_clahe_like()`, `process_image()`, and sensor parser from the tool. Re-export the imported `process_image` name for existing callers, and use `sensor_from_filename()` plus `process_image()` for every non-raw image.

- [ ] **Step 5: Run image-processing tests**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_data_engineering_manifests.py -k "process_image or modality_specific or denoise or clahe"
```

Expected: all selected tests PASS.

- [ ] **Step 6: Commit shared image processing**

```powershell
git add data_pipeline/image_processing.py data_pipeline/augmentation_ir.py data_pipeline/augmentation_sar.py tools/make_processed_yolo_dataset.py tests/test_data_engineering_manifests.py
git commit -m "fix: make image processing reproducible"
```

### Task 4: Make processed-dataset generation transactional

**Files:**
- Modify: `tools/make_processed_yolo_dataset.py:94-237`
- Test: `tests/test_data_engineering_manifests.py`

- [ ] **Step 1: Write failing path-safety and staging tests**

Add `import pytest` to `tests/test_data_engineering_manifests.py`, then add:

```python
@pytest.mark.parametrize("destination_kind", ["same", "child", "parent"])
def test_processed_dataset_rejects_overlapping_paths(tmp_path: Path, destination_kind: str):
    dataset = make_yolo_dataset(tmp_path)
    destination = {
        "same": dataset,
        "child": dataset / "processed",
        "parent": dataset.parent,
    }[destination_kind]

    with pytest.raises(ValueError, match="overlap"):
        make_processed_dataset(dataset, destination, mode="brightness")


def test_processed_dataset_rejects_non_empty_output(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    output.mkdir()
    (output / "stale.png").write_bytes(b"stale")

    with pytest.raises(ValueError, match="non-empty"):
        make_processed_dataset(dataset, output, mode="raw")


def test_failed_processing_does_not_publish_destination(tmp_path: Path, monkeypatch):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"

    def fail(*args, **kwargs):
        raise RuntimeError("processing failed")

    monkeypatch.setattr("tools.make_processed_yolo_dataset.process_image", fail)
    with pytest.raises(RuntimeError, match="processing failed"):
        make_processed_dataset(dataset, output, mode="brightness")

    assert not output.exists()


def test_raw_processing_copies_images_byte_for_byte(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    source_image = next((dataset / "images").rglob("*.png"))
    output = tmp_path / "processed"

    make_processed_dataset(dataset, output, mode="raw")

    copied = next((output / "images").rglob(source_image.name))
    assert copied.read_bytes() == source_image.read_bytes()
```

- [ ] **Step 2: Run path-safety tests and verify RED**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_data_engineering_manifests.py -k "overlapping_paths or non_empty_output or does_not_publish"
```

Expected: FAIL because the current tool writes directly into any resolved destination.

- [ ] **Step 3: Add preflight helpers**

Implement:

```python
def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _validate_roots(source: Path, destination: Path) -> None:
    if source == destination or _is_relative_to(source, destination) or _is_relative_to(destination, source):
        raise ValueError(f"input and output paths must not overlap: {source} / {destination}")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"output directory must be absent or empty, got non-empty: {destination}")
```

- [ ] **Step 4: Split generation from promotion**

Move the existing generation body into `_build_processed_dataset(src, stage, ...)`. In `make_processed_dataset()`:

```python
_validate_roots(src, dst)
dst.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix=f".{dst.name}-", dir=dst.parent) as temporary:
    stage = Path(temporary) / "dataset"
    stage.mkdir()
    summary = _build_processed_dataset(src, stage, mode, brightness_factor, ir_mode, sar_mode)
    _validate_processed_dataset(src, stage, summary["counts"])
    if dst.exists():
        dst.rmdir()  # safe because preflight proved it is empty
    stage.replace(dst)
summary["output"] = str(dst)
return summary
```

For raw images use `shutil.copy2()`. For processed images save the returned Pillow image. Write split CSV/JSON paths as `images/<split>/<name>` and `labels/<split>/<name>`, not resolved absolute paths.

- [ ] **Step 5: Add post-generation validation**

Implement `_validate_processed_dataset()` with this structure:

```python
def _validate_processed_dataset(source: Path, stage: Path, expected_counts: dict[str, int]) -> None:
    for split, expected_count in expected_counts.items():
        source_labels = source / "labels" / split
        stage_images = stage / "images" / split
        stage_labels = stage / "labels" / split
        image_stems = {path.stem for path in stage_images.iterdir() if path.is_file()}
        label_stems = {path.stem for path in stage_labels.iterdir() if path.is_file()}
        if image_stems != label_stems or len(image_stems) != expected_count:
            raise ValueError(f"{split}: processed image/label stems or counts do not match")
        for label in stage_labels.iterdir():
            source_label = source_labels / label.name
            if not source_label.is_file() or _sha256(label) != _sha256(source_label):
                raise ValueError(f"{split}: copied label hash mismatch: {label.name}")

    manifest = stage / "split_manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for field in ("image_path", "label_path"):
                resolved = resolve_manifest_path(row[field], manifest)
                if not resolved.is_file() or not _is_relative_to(resolved, stage):
                    raise ValueError(f"manifest {field} is invalid: {row[field]}")
```

Import `resolve_manifest_path` and reuse the existing `_sha256()` helper.

- [ ] **Step 6: Run all data-engineering tests**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_dataset_audit.py tests/test_dataset_split.py tests/test_data_engineering_manifests.py tests/test_data_bootstrap.py
```

Expected: all selected tests PASS.

- [ ] **Step 7: Commit transactional generation**

```powershell
git add tools/make_processed_yolo_dataset.py tests/test_data_engineering_manifests.py
git commit -m "fix: publish processed datasets transactionally"
```

### Task 5: Reject unknown audited metadata

**Files:**
- Modify: `tools/audit_dataset.py:168-188`
- Test: `tests/test_dataset_audit.py`

- [ ] **Step 1: Write the failing audit test**

```python
def test_audit_rejects_unknown_sensor_and_scene(tmp_path: Path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "classes.txt").write_text("vehicle\n", encoding="utf-8")
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(root / "mystery.png")
    (root / "mystery.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = audit_dataset(root)

    assert not report.valid
    assert {issue.code for issue in report.issues} >= {"unknown_sensor", "unknown_scene"}
```

- [ ] **Step 2: Run the test and verify RED**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_dataset_audit.py::test_audit_rejects_unknown_sensor_and_scene
```

Expected: FAIL because the current audit reports `valid=True`.

- [ ] **Step 3: Emit fatal audit issues**

After `_parse_name()`:

```python
if sensor == "unknown":
    report.issues.append(AuditIssue("unknown_sensor", image_path.name, "filename does not identify IR or SAR"))
if scene == "unknown":
    report.issues.append(AuditIssue("unknown_scene", image_path.name, "filename does not identify a supported scene"))
```

- [ ] **Step 4: Run the data plan verification suite**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_dataset_audit.py tests/test_dataset_split.py tests/test_data_engineering_manifests.py tests/test_data_bootstrap.py
```

Expected: all selected tests PASS.

- [ ] **Step 5: Commit audit metadata validation**

```powershell
git add tools/audit_dataset.py tests/test_dataset_audit.py
git commit -m "fix: reject unknown dataset metadata"
```
