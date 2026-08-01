# Canonical IR/SAR YOLO Views Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从冻结的 canonical manifest 和本机 YOLO 数据集生成确定、可移植、传感器纯净的 IR/SAR 训练视图，完成 Issue #16。

**Architecture:** 新工具先把 canonical CSV 解析成不可变记录并完成固定数量、文件配对、类别映射和 SHA256 预检，再把八个 YAML/TXT 文件渲染为内存字节。输出不存在时通过同级 staging 目录整体发布；已存在且字节完全一致时无写入返回，其他已有输出明确失败。工具只读 `images/`、`labels/` 和 canonical manifest，不复制或修改数据。

**Tech Stack:** Python 3.10+、标准库（`argparse`、`csv`、`hashlib`、`json`、`pathlib`、`tempfile`）、PyYAML、pytest。

---

## 文件结构

- 新增 `tools/build_sensor_yolo_views.py`：canonical 记录解析、输入完整性校验、可移植视图渲染、安全发布和 CLI。
- 新增 `tests/test_sensor_yolo_views.py`：固定数量、传感器纯度、路径可移植性、hash/stem 校验、确定性、失败原子性和 CLI 测试。
- 修改 `data_pipeline/README.md`：新增命令、八个本地产物、与统一 raw 入口的区别以及 #17/#18 交接规则。
- 保留 `docs/superpowers/specs/2026-08-01-sensor-yolo-views-design.md`：已批准设计。
- 新增本计划：TDD 执行记录。

### Task 1: Canonical manifest 契约与固定数量

**Files:**
- Create: `tools/build_sensor_yolo_views.py`
- Create: `tests/test_sensor_yolo_views.py`

- [ ] **Step 1: 写入 manifest 契约失败测试**

在 `tests/test_sensor_yolo_views.py` 写入：

```python
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pytest

from tools.build_sensor_yolo_views import (
    EXPECTED_SENSOR_COUNTS,
    EXPECTED_TOTAL_COUNTS,
    _read_canonical_manifest,
    _validate_fixed_counts,
)


ROOT = Path(__file__).resolve().parents[1]


def test_repository_canonical_manifest_has_issue_16_fixed_counts():
    records = _read_canonical_manifest(ROOT / "docs" / "base_split_manifest.csv")

    _validate_fixed_counts(records)

    totals = Counter(record.split for record in records)
    sensors = Counter((record.sensor_type, record.split) for record in records)
    assert dict(totals) == EXPECTED_TOTAL_COUNTS
    assert {
        sensor: {split: sensors[(sensor, split)] for split in ("train", "val", "test")}
        for sensor in ("IR", "SAR")
    } == EXPECTED_SENSOR_COUNTS


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("split", "dev", "invalid split"),
        ("sensor_type", "RGB", "invalid sensor_type"),
        ("filename", "../escape.png", "plain filename"),
        ("image_sha256", "not-a-hash", "image_sha256"),
    ],
)
def test_canonical_manifest_rejects_invalid_identity_fields(
    tmp_path: Path,
    field: str,
    value: str,
    message: str,
):
    row = {
        "filename": "ir_r1_base_air_000001.png",
        "split": "train",
        "group": "0",
        "sensor_type": "IR",
        "scene_label": "air",
        "image_sha256": "a" * 64,
        "label_sha256": "b" * 64,
    }
    row[field] = value
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

    with pytest.raises(ValueError, match=message):
        _read_canonical_manifest(manifest)


def test_canonical_manifest_rejects_duplicate_filename(tmp_path: Path):
    row = {
        "filename": "ir_r1_base_air_000001.png",
        "split": "train",
        "group": "0",
        "sensor_type": "IR",
        "scene_label": "air",
        "image_sha256": "a" * 64,
        "label_sha256": "b" * 64,
    }
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerows([row, row])

    with pytest.raises(ValueError, match="duplicate canonical filename"):
        _read_canonical_manifest(manifest)
```

- [ ] **Step 2: 运行测试并确认因模块缺失而失败**

Run:

```powershell
& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q tests/test_sensor_yolo_views.py
```

Expected: collection 失败，包含 `ModuleNotFoundError: No module named 'tools.build_sensor_yolo_views'`。

- [ ] **Step 3: 实现最小 manifest 解析与计数校验**

新建 `tools/build_sensor_yolo_views.py`，先写入：

```python
"""Build portable sensor-only YOLO views from the canonical split."""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


SPLITS = ("train", "val", "test")
SENSORS = ("IR", "SAR")
EXPECTED_TOTAL_COUNTS = {"train": 540, "val": 104, "test": 106}
EXPECTED_SENSOR_COUNTS = {
    "IR": {"train": 380, "val": 77, "test": 83},
    "SAR": {"train": 160, "val": 27, "test": 23},
}
REQUIRED_FIELDS = {
    "filename",
    "split",
    "group",
    "sensor_type",
    "scene_label",
    "image_sha256",
    "label_sha256",
}
SHA256_RE = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class CanonicalRecord:
    filename: str
    split: str
    sensor_type: str
    image_sha256: str
    label_sha256: str


def _read_canonical_manifest(path: str | Path) -> list[CanonicalRecord]:
    manifest = Path(path).resolve()
    try:
        with manifest.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or set(reader.fieldnames) != REQUIRED_FIELDS:
                raise ValueError(
                    f"{manifest}: canonical manifest fields must be exactly "
                    f"{sorted(REQUIRED_FIELDS)}"
                )
            rows = list(reader)
    except csv.Error as exc:
        raise ValueError(f"{manifest}: invalid canonical CSV: {exc}") from exc

    records: list[CanonicalRecord] = []
    identities: set[tuple[str, str]] = set()
    folded_identities: set[tuple[str, str]] = set()
    for index, row in enumerate(rows, start=2):
        filename = row["filename"]
        split = row["split"]
        sensor = row["sensor_type"]
        if not filename or PurePosixPath(filename).name != filename or "\\" in filename:
            raise ValueError(f"{manifest}:{index}: filename must be a plain filename")
        if split not in SPLITS:
            raise ValueError(f"{manifest}:{index}: invalid split: {split!r}")
        if sensor not in SENSORS:
            raise ValueError(f"{manifest}:{index}: invalid sensor_type: {sensor!r}")
        for field in ("image_sha256", "label_sha256"):
            value = row[field]
            if SHA256_RE.fullmatch(value) is None:
                raise ValueError(f"{manifest}:{index}: invalid {field}")
        identity = (split, filename)
        folded = (split, filename.casefold())
        if identity in identities or folded in folded_identities:
            raise ValueError(f"{manifest}:{index}: duplicate canonical filename: {filename}")
        identities.add(identity)
        folded_identities.add(folded)
        records.append(
            CanonicalRecord(
                filename=filename,
                split=split,
                sensor_type=sensor,
                image_sha256=row["image_sha256"],
                label_sha256=row["label_sha256"],
            )
        )
    return records


def _validate_fixed_counts(records: Sequence[CanonicalRecord]) -> None:
    totals = Counter(record.split for record in records)
    actual_totals = {split: totals[split] for split in SPLITS}
    if actual_totals != EXPECTED_TOTAL_COUNTS:
        raise ValueError(
            f"canonical split counts must be {EXPECTED_TOTAL_COUNTS}, got {actual_totals}"
        )
    sensors = Counter((record.sensor_type, record.split) for record in records)
    actual_sensors = {
        sensor: {split: sensors[(sensor, split)] for split in SPLITS}
        for sensor in SENSORS
    }
    if actual_sensors != EXPECTED_SENSOR_COUNTS:
        raise ValueError(
            f"canonical sensor counts must be {EXPECTED_SENSOR_COUNTS}, got {actual_sensors}"
        )
```

- [ ] **Step 4: 运行测试并确认通过**

Run: `& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q tests/test_sensor_yolo_views.py`

Expected: `6 passed`。

- [ ] **Step 5: 提交 manifest 契约**

```powershell
git add tools/build_sensor_yolo_views.py tests/test_sensor_yolo_views.py
git commit -m "test(data): define canonical sensor view contract"
```

### Task 2: 输入预检与可移植八文件渲染

**Files:**
- Modify: `tools/build_sensor_yolo_views.py`
- Modify: `tests/test_sensor_yolo_views.py`

- [ ] **Step 1: 写入完整视图生成失败测试**

向测试文件增加以下 imports 和 helper：

```python
import hashlib
import os
import yaml

from tools.build_sensor_yolo_views import build_sensor_yolo_views


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _make_fixed_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    dataset = tmp_path / "yolo_dataset"
    manifest = tmp_path / "base_split_manifest.csv"
    output = dataset / "views"
    names = {0: "soldier", 1: "small_aircraft", 2: "warship", 3: "tank"}
    dataset.mkdir()
    (dataset / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(dataset.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": names,
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    rows: list[dict[str, str]] = []
    sequence = 1
    for sensor in ("IR", "SAR"):
        for split in ("train", "val", "test"):
            (dataset / "images" / split).mkdir(parents=True, exist_ok=True)
            (dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
            for _ in range(EXPECTED_SENSOR_COUNTS[sensor][split]):
                filename = f"{sensor.lower()}_r1_base_air_{sequence:06d}.png"
                image_content = f"image:{filename}\n".encode()
                label_content = b"0 0.5 0.5 0.25 0.25\n"
                (dataset / "images" / split / filename).write_bytes(image_content)
                (dataset / "labels" / split / Path(filename).with_suffix(".txt")).write_bytes(
                    label_content
                )
                rows.append(
                    {
                        "filename": filename,
                        "split": split,
                        "group": str(sequence // 10),
                        "sensor_type": sensor,
                        "scene_label": "air",
                        "image_sha256": _sha256_bytes(image_content),
                        "label_sha256": _sha256_bytes(label_content),
                    }
                )
                sequence += 1
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(reversed(rows))
    return dataset, manifest, output


def _generated_bytes(output: Path) -> dict[str, bytes]:
    return {
        path.relative_to(output).as_posix(): path.read_bytes()
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
```

增加行为测试：

```python
def test_builds_portable_pure_sensor_views(tmp_path: Path):
    dataset, manifest, output = _make_fixed_dataset(tmp_path)

    counts = build_sensor_yolo_views(dataset, manifest, output)

    assert counts == EXPECTED_SENSOR_COUNTS
    assert set(_generated_bytes(output)) == {
        f"{sensor}/{name}"
        for sensor in ("ir", "sar")
        for name in ("dataset.yaml", "train.txt", "val.txt", "test.txt")
    }
    for sensor in ("IR", "SAR"):
        view = output / sensor.lower()
        config = yaml.safe_load((view / "dataset.yaml").read_text(encoding="utf-8"))
        assert config == {
            "train": "train.txt",
            "val": "val.txt",
            "test": "test.txt",
            "names": {0: "soldier", 1: "small_aircraft", 2: "warship", 3: "tank"},
        }
        for split in ("train", "val", "test"):
            lines = (view / f"{split}.txt").read_text(encoding="utf-8").splitlines()
            assert len(lines) == EXPECTED_SENSOR_COUNTS[sensor][split]
            assert lines == sorted(lines)
            assert all(line.startswith(f"./../../images/{split}/{sensor.lower()}_") for line in lines)
            assert all("\\" not in line and str(tmp_path.resolve()) not in line for line in lines)
            for line in lines:
                image = (view / line).resolve()
                label = Path(
                    str(image).replace(
                        f"{os.sep}images{os.sep}",
                        f"{os.sep}labels{os.sep}",
                    )
                ).with_suffix(".txt")
                assert image.is_file()
                assert label.is_file()
                assert image.stem == label.stem
```

- [ ] **Step 2: 运行新测试并确认函数缺失**

Run: `& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q tests/test_sensor_yolo_views.py::test_builds_portable_pure_sensor_views`

Expected: collection 或执行失败，指出 `build_sensor_yolo_views` 尚未定义。

- [ ] **Step 3: 实现输入预检、类别读取和内存渲染**

在工具中增加 imports：

```python
import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Mapping

import yaml
```

增加记录计划、普通文件和 hash 校验：

```python
@dataclass(frozen=True)
class PlannedRecord:
    record: CanonicalRecord
    image_path: Path
    label_path: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_regular_file(path: Path, description: str) -> None:
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"{description} is missing: {path}") from exc
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    attributes = getattr(metadata, "st_file_attributes", 0)
    if stat.S_ISLNK(metadata.st_mode) or (reparse_flag and attributes & reparse_flag):
        raise ValueError(f"{description} must not be a link or reparse point: {path}")
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"{description} must be a regular file: {path}")


def _plan_records(dataset_root: Path, records: Sequence[CanonicalRecord]) -> list[PlannedRecord]:
    planned: list[PlannedRecord] = []
    for record in records:
        image = dataset_root / "images" / record.split / record.filename
        label = dataset_root / "labels" / record.split / Path(record.filename).with_suffix(".txt")
        _require_regular_file(image, "canonical image")
        _require_regular_file(label, "canonical label")
        if image.stem != label.stem:
            raise ValueError(f"image/label stems differ: {image.name} / {label.name}")
        if _sha256(image) != record.image_sha256:
            raise ValueError(f"canonical image hash mismatch: {record.filename}")
        if _sha256(label) != record.label_sha256:
            raise ValueError(f"canonical label hash mismatch: {label.name}")
        planned.append(PlannedRecord(record=record, image_path=image, label_path=label))
    return sorted(planned, key=lambda item: (SPLITS.index(item.record.split), item.record.filename))
```

增加类别读取和八文件渲染：

```python
def _load_names(dataset_root: Path) -> dict[int, str]:
    dataset_yaml = dataset_root / "dataset.yaml"
    _require_regular_file(dataset_yaml, "canonical dataset.yaml")
    try:
        loaded = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{dataset_yaml}: invalid YAML: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"{dataset_yaml}: root must be an object")
    source = loaded.get("names")
    if isinstance(source, list):
        names = {index: value for index, value in enumerate(source)}
    elif isinstance(source, Mapping):
        try:
            names = {int(key): value for key, value in source.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{dataset_yaml}: names keys must be integers") from exc
    else:
        raise ValueError(f"{dataset_yaml}: names must be a list or object")
    if sorted(names) != list(range(len(names))) or not names:
        raise ValueError(f"{dataset_yaml}: names keys must be contiguous from 0")
    if any(not isinstance(value, str) or not value for value in names.values()):
        raise ValueError(f"{dataset_yaml}: names values must be nonempty strings")
    return dict(sorted(names.items()))


def _render_view_files(
    planned: Sequence[PlannedRecord],
    names: Mapping[int, str],
) -> dict[str, bytes]:
    rendered: dict[str, bytes] = {}
    yaml_content = yaml.safe_dump(
        {
            "train": "train.txt",
            "val": "val.txt",
            "test": "test.txt",
            "names": dict(names),
        },
        allow_unicode=True,
        sort_keys=False,
    ).encode("utf-8")
    for sensor in SENSORS:
        directory = sensor.lower()
        rendered[f"{directory}/dataset.yaml"] = yaml_content
        for split in SPLITS:
            filenames = [
                item.record.filename
                for item in planned
                if item.record.sensor_type == sensor and item.record.split == split
            ]
            lines = [f"./../../images/{split}/{filename}" for filename in filenames]
            rendered[f"{directory}/{split}.txt"] = ("\n".join(lines) + "\n").encode("utf-8")
    return rendered
```

增加初始发布和公共函数：

```python
def _write_new_output(output: Path, rendered: Mapping[str, bytes]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging.", dir=output.parent))
    try:
        for relative, content in rendered.items():
            target = stage / PurePosixPath(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        for relative, content in rendered.items():
            if (stage / PurePosixPath(relative)).read_bytes() != content:
                raise OSError(f"staged sensor view changed while writing: {relative}")
        stage.replace(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def build_sensor_yolo_views(
    input_root: str | Path,
    manifest_path: str | Path,
    output_root: str | Path,
) -> dict[str, dict[str, int]]:
    dataset = Path(input_root).resolve()
    manifest = Path(manifest_path).resolve()
    output = Path(output_root).resolve()
    if not dataset.is_dir():
        raise ValueError(f"canonical dataset directory is missing: {dataset}")
    if output.parent != dataset or output.name in {"images", "labels"}:
        raise ValueError(f"output must be a direct metadata child of the canonical dataset: {output}")
    records = _read_canonical_manifest(manifest)
    _validate_fixed_counts(records)
    names = _load_names(dataset)
    planned = _plan_records(dataset, records)
    rendered = _render_view_files(planned, names)
    _write_new_output(output, rendered)
    return {
        sensor: dict(EXPECTED_SENSOR_COUNTS[sensor])
        for sensor in SENSORS
    }
```

- [ ] **Step 4: 运行测试并确认通过**

Run: `& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q tests/test_sensor_yolo_views.py`

Expected: manifest 测试和视图生成测试全部通过。

- [ ] **Step 5: 提交核心生成行为**

```powershell
git add tools/build_sensor_yolo_views.py tests/test_sensor_yolo_views.py
git commit -m "feat(data): build portable IR and SAR YOLO views"
```

### Task 3: 确定性、拒绝篡改和失败原子性

**Files:**
- Modify: `tools/build_sensor_yolo_views.py`
- Modify: `tests/test_sensor_yolo_views.py`

- [ ] **Step 1: 写入重复运行和失败保护测试**

向测试文件增加：

```python
def test_repeated_run_is_byte_identical_and_does_not_touch_source(tmp_path: Path):
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    manifest_before = manifest.read_bytes()
    source_before = {
        path.relative_to(dataset).as_posix(): path.read_bytes()
        for root in (dataset / "images", dataset / "labels")
        for path in root.rglob("*")
        if path.is_file()
    }

    build_sensor_yolo_views(dataset, manifest, output)
    first = _generated_bytes(output)
    build_sensor_yolo_views(dataset, manifest, output)

    assert _generated_bytes(output) == first
    source_after = {
        path.relative_to(dataset).as_posix(): path.read_bytes()
        for root in (dataset / "images", dataset / "labels")
        for path in root.rglob("*")
        if path.is_file()
    }
    assert source_after == source_before
    assert manifest.read_bytes() == manifest_before


def test_existing_divergent_output_is_rejected_without_overwrite(tmp_path: Path):
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    build_sensor_yolo_views(dataset, manifest, output)
    tampered = output / "ir" / "train.txt"
    tampered.write_text("foreign-content\n", encoding="utf-8")
    before = _generated_bytes(output)

    with pytest.raises(ValueError, match="existing output differs"):
        build_sensor_yolo_views(dataset, manifest, output)

    assert _generated_bytes(output) == before


@pytest.mark.parametrize("target", ["image", "label"])
def test_hash_mismatch_fails_before_output_is_published(tmp_path: Path, target: str):
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    directory = "images" if target == "image" else "labels"
    suffix = ".png" if target == "image" else ".txt"
    victim = next((dataset / directory / "train").glob(f"*{suffix}"))
    victim.write_bytes(b"tampered")

    with pytest.raises(ValueError, match=f"canonical {target} hash mismatch"):
        build_sensor_yolo_views(dataset, manifest, output)

    assert not output.exists()


def test_missing_label_fails_before_output_is_published(tmp_path: Path):
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    next((dataset / "labels" / "val").glob("*.txt")).unlink()

    with pytest.raises(ValueError, match="canonical label is missing"):
        build_sensor_yolo_views(dataset, manifest, output)

    assert not output.exists()


def test_output_must_be_directly_under_canonical_dataset(tmp_path: Path):
    dataset, manifest, _ = _make_fixed_dataset(tmp_path)
    outside = tmp_path / "outside" / "views"

    with pytest.raises(ValueError, match="direct metadata child"):
        build_sensor_yolo_views(dataset, manifest, outside)

    assert not outside.exists()
```

- [ ] **Step 2: 运行新测试并确认已有输出失败**

Run: `& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q tests/test_sensor_yolo_views.py -k "repeated or divergent or mismatch"`

Expected: 首次重复运行因 `FileExistsError` 失败，篡改输出不能得到约定的类型化拒绝。

- [ ] **Step 3: 实现精确文件集合比较和无写入幂等返回**

在工具中增加：

```python
def _read_output_files(output: Path) -> dict[str, bytes]:
    try:
        metadata = output.lstat()
    except FileNotFoundError:
        return {}
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    attributes = getattr(metadata, "st_file_attributes", 0)
    if stat.S_ISLNK(metadata.st_mode) or (reparse_flag and attributes & reparse_flag):
        raise ValueError(f"output must not be a link or reparse point: {output}")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"output must be a directory: {output}")
    files: dict[str, bytes] = {}
    for path in output.rglob("*"):
        if path.is_dir():
            continue
        _require_regular_file(path, "sensor view output member")
        files[path.relative_to(output).as_posix()] = path.read_bytes()
    return files


def _publish_output(output: Path, rendered: Mapping[str, bytes]) -> None:
    if output.exists() or output.is_symlink():
        actual = _read_output_files(output)
        if actual != dict(rendered):
            raise ValueError(f"existing output differs from canonical sensor view plan: {output}")
        return
    _write_new_output(output, rendered)
    if _read_output_files(output) != dict(rendered):
        raise OSError(f"published sensor views failed final verification: {output}")
```

将公共函数中的 `_write_new_output(output, rendered)` 替换为：

```python
    _publish_output(output, rendered)
```

- [ ] **Step 4: 运行全部新工具测试并确认通过**

Run: `& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q tests/test_sensor_yolo_views.py`

Expected: 全部通过，且无 staging 目录残留。

- [ ] **Step 5: 提交安全发布行为**

```powershell
git add tools/build_sensor_yolo_views.py tests/test_sensor_yolo_views.py
git commit -m "fix(data): make sensor view publication deterministic"
```

### Task 4: 公共 CLI 和类型化错误接口

**Files:**
- Modify: `tools/build_sensor_yolo_views.py`
- Modify: `tests/test_sensor_yolo_views.py`

- [ ] **Step 1: 写入模块式/脚本式入口测试**

向测试文件增加 imports：

```python
import json
import subprocess
import sys
```

增加测试：

```python
@pytest.mark.parametrize(
    "prefix",
    [
        [sys.executable, "-m", "tools.build_sensor_yolo_views"],
        [sys.executable, str(ROOT / "tools" / "build_sensor_yolo_views.py")],
    ],
)
def test_cli_help_works_for_module_and_script(prefix: list[str]):
    completed = subprocess.run(
        [*prefix, "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "usage:" in completed.stdout.lower()


def test_cli_reports_typed_json_error_for_missing_input(tmp_path: Path):
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.build_sensor_yolo_views",
            "--input",
            str(tmp_path / "missing"),
            "--manifest",
            str(tmp_path / "manifest.csv"),
            "--output",
            str(tmp_path / "views"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert completed.stderr == ""
    payload = json.loads(completed.stdout)
    assert payload["ok"] is False
    assert "canonical dataset directory is missing" in payload["error"]
```

- [ ] **Step 2: 运行入口测试并确认无 `main` 而失败**

Run: `& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q tests/test_sensor_yolo_views.py -k cli`

Expected: help 测试没有 `usage:`，错误测试返回码不是 2。

- [ ] **Step 3: 实现 CLI**

在工具中增加 `argparse` import，并在文件末尾增加：

```python
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build portable IR and SAR YOLO views from the canonical split"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        counts = build_sensor_yolo_views(args.input, args.manifest, args.output)
    except (OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(
        json.dumps(
            {"ok": True, "output": str(args.output), "counts": counts},
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: 运行 CLI 与完整工具测试**

Run: `& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q tests/test_sensor_yolo_views.py`

Expected: 所有测试通过；已知错误 stdout 为单个 JSON 对象且 stderr 为空。

- [ ] **Step 5: 提交 CLI**

```powershell
git add tools/build_sensor_yolo_views.py tests/test_sensor_yolo_views.py
git commit -m "feat(data): expose sensor YOLO view CLI"
```

### Task 5: 数据工程 README 与本机验收

**Files:**
- Modify: `data_pipeline/README.md`
- Test: `tests/test_sensor_yolo_views.py`
- Test: `tests/test_dataset_split.py`
- Test: `tests/test_data_bootstrap.py`

- [ ] **Step 1: 先写 README 内容断言测试**

向 `tests/test_sensor_yolo_views.py` 增加：

```python
def test_data_pipeline_readme_documents_sensor_view_handoff():
    readme = (ROOT / "data_pipeline" / "README.md").read_text(encoding="utf-8")

    required = [
        "python -m tools.build_sensor_yolo_views",
        "artifacts/yolo_dataset/views/ir/dataset.yaml",
        "artifacts/yolo_dataset/views/sar/dataset.yaml",
        "380 / 77 / 83",
        "160 / 27 / 23",
        "不复制图像或标签",
        "#17",
        "#18",
    ]
    assert not [term for term in required if term not in readme]
```

- [ ] **Step 2: 运行 README 测试并确认失败**

Run: `& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q tests/test_sensor_yolo_views.py::test_data_pipeline_readme_documents_sensor_view_handoff`

Expected: FAIL，列出尚未写入 README 的命令、产物和计数。

- [ ] **Step 3: 更新 README 的状态、命令和交接说明**

在 `data_pipeline/README.md` 的“当前代码与实际作用”增加：

```markdown
- `tools/build_sensor_yolo_views.py`：从冻结的 `base_split_v1` 生成可移植的 IR/SAR YOLO YAML/TXT 训练视图；只筛选 canonical 路径，不复制图像或标签。
```

把“负责人接下来要完成的事项”中的 #16 待办改为已完成，并在“如何单独运行”代码块后增加：

```markdown
### 生成 IR/SAR 检测训练视图

先完成 `bootstrap_local_data`，再从仓库根目录运行：

```powershell
python -m tools.build_sensor_yolo_views `
  --input artifacts\yolo_dataset `
  --manifest docs\base_split_manifest.csv `
  --output artifacts\yolo_dataset\views
```

本机生成但不提交：

- `artifacts/yolo_dataset/views/ir/dataset.yaml`：IR 380 / 77 / 83，交给 #17；
- `artifacts/yolo_dataset/views/sar/dataset.yaml`：SAR 160 / 27 / 23，交给 #18；
- 每个目录同时包含 `train.txt`、`val.txt`、`test.txt`。

与上一版统一 raw `dataset.yaml` 相比，新入口只按传感器筛选已有 canonical
路径；类别映射、图像、标签、split 和训练流程均不改变。下游不得重新筛选、
复制或随机划分。
```

- [ ] **Step 4: 运行文档与定向测试**

Run:

```powershell
& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q `
  tests/test_sensor_yolo_views.py `
  tests/test_dataset_split.py `
  tests/test_data_bootstrap.py
```

Expected: 全部通过。

- [ ] **Step 5: 使用真实本机 canonical 数据执行命令**

从隔离工作树运行代码，但把输入和忽略的输出都指向主仓库本机数据：

```powershell
& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m tools.build_sensor_yolo_views `
  --input 'D:\Documents\LH\PyTorch\plan\artifacts\yolo_dataset' `
  --manifest 'D:\Documents\LH\PyTorch\plan\.worktrees\issue-16-sensor-yolo-views\docs\base_split_manifest.csv' `
  --output 'D:\Documents\LH\PyTorch\plan\artifacts\yolo_dataset\views'
```

Expected: code 0；JSON 中 IR 为 380/77/83、SAR 为 160/27/23；Git 状态不包含 `artifacts/`。

- [ ] **Step 6: 运行全量测试和静态差异检查**

Run:

```powershell
& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q
git diff --check
git diff --cached --check
git status --short
```

Expected: 全量 pytest 通过；`git diff --check` 无输出；状态只包含当前尚未提交的 README/测试改动。

- [ ] **Step 7: 提交文档并复核最终差异**

```powershell
git add data_pipeline/README.md tests/test_sensor_yolo_views.py
git commit -m "docs(data): document canonical sensor view handoff"
git diff --stat develop...HEAD
git diff --name-only develop...HEAD
```

Expected: Issue 代码范围只包含新工具、新测试、数据工程 README 和两份 superpowers 文档；没有 `detection/`、模型、原始数据、标签或生成 artifacts。

### Task 6: 完成前审查

**Files:**
- Review: `tools/build_sensor_yolo_views.py`
- Review: `tests/test_sensor_yolo_views.py`
- Review: `data_pipeline/README.md`

- [ ] **Step 1: 使用 requesting-code-review skill 检查 Issue 验收与修改边界**

审查必须逐项核对：固定数量、sensor purity、canonical hash、stem、一致字节、无绝对路径、无数据写入、CLI 错误契约和只改数据工程范围。

- [ ] **Step 2: 使用 verification-before-completion skill 重跑验收**

Run:

```powershell
& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q `
  tests/test_sensor_yolo_views.py `
  tests/test_dataset_split.py `
  tests/test_data_bootstrap.py
& 'D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe' -m pytest -q
git diff --check develop...HEAD
git status --short --branch
```

Expected: 两轮 pytest 均通过，差异检查无输出，工作树干净。

- [ ] **Step 3: 核对最终文件边界**

```powershell
git diff --name-only develop...HEAD
```

Expected: 只列出 `tools/build_sensor_yolo_views.py`、`tests/test_sensor_yolo_views.py`、`data_pipeline/README.md`、设计文档和实施计划。

- [ ] **Step 4: 使用 finishing-a-development-branch skill 交付分支**

最终分支为 `codex/issue-16-sensor-yolo-views`，PR 基线为 `develop`，PR body 必须包含 `Closes #16`。除非用户明确要求，停止在已验证的本地提交，不自行推送或创建 PR。
