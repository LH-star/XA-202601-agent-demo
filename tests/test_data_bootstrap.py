import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import tools.bootstrap_local_data as bootstrap_module
from tools.bootstrap_local_data import bootstrap_local_data, build_parser
from tools.prepare_yolo_dataset import DatasetRecord, split_records


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_source_and_config(tmp_path: Path) -> tuple[Path, Path, Path]:
    source = tmp_path / "source"
    source.mkdir()
    (source / "classes.txt").write_text("vehicle\n", encoding="utf-8")
    records = []
    for sensor, scene in (("ir", "air"), ("sar", "sea")):
        for index in range(12):
            stem = f"{sensor}_r1_base_{scene}_{index:06d}"
            image = source / f"{stem}.png"
            label = source / f"{stem}.txt"
            Image.fromarray(np.full((8, 8), index, dtype=np.uint8)).save(image)
            label.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
            records.append(DatasetRecord(stem, image, label, sensor, scene, index))

    split = split_records(records, seed=13, group_span=2)
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / "docs").mkdir()
    canonical = repo / "docs" / "base_split_manifest.csv"
    with canonical.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "filename", "split", "group", "sensor_type", "scene_label", "image_sha256", "label_sha256"
        ])
        writer.writeheader()
        for split_name, values in (("train", split.train), ("val", split.val), ("test", split.test)):
            for record in values:
                writer.writerow({
                    "filename": record.image.name,
                    "split": split_name,
                    "group": record.numeric_id // 2,
                    "sensor_type": record.sensor.upper(),
                    "scene_label": record.scene,
                    "image_sha256": sha256(record.image),
                    "label_sha256": sha256(record.label),
                })

    config = repo / "configs" / "data_split_v1.yaml"
    config.write_text(yaml.safe_dump({
        "version": "test_split_v1",
        "canonical_manifest": "docs/base_split_manifest.csv",
        "seed": 13,
        "group_span": 2,
        "expected_counts": {
            "train": len(split.train), "val": len(split.val), "test": len(split.test)
        },
        "classes": ["vehicle"],
    }, sort_keys=False), encoding="utf-8")
    return source, config, records[0].label


def test_bootstrap_materializes_canonical_split_and_portable_manifests(tmp_path: Path):
    source, config, _ = make_source_and_config(tmp_path)
    output = tmp_path / "local" / "artifacts" / "yolo_dataset"
    scene = tmp_path / "local" / "docs" / "scene.csv"
    incremental = tmp_path / "local" / "docs" / "incremental.csv"

    result = bootstrap_local_data(source, config, output, scene, incremental)

    assert result["ok"] is True
    assert result["split_version"] == "test_split_v1"
    assert sum(result["counts"].values()) == 24
    assert result["hashes_verified"] == 24
    assert (output / "dataset.yaml").is_file()
    assert scene.is_file()
    assert incremental.is_file()
    assert not Path(next(csv.DictReader(scene.open(newline="", encoding="utf-8")))["image_path"]).is_absolute()


def test_bootstrap_rejects_changed_source_label(tmp_path: Path):
    source, config, changed_label = make_source_and_config(tmp_path)
    changed_label.write_text("0 0.4 0.4 0.25 0.25\n", encoding="utf-8")

    try:
        bootstrap_local_data(
            source,
            config,
            tmp_path / "artifacts" / "yolo_dataset",
            tmp_path / "docs" / "scene.csv",
            tmp_path / "docs" / "incremental.csv",
        )
    except ValueError as exc:
        assert changed_label.with_suffix(".png").name in str(exc)
        assert "label_sha256 mismatch" in str(exc)
    else:
        raise AssertionError("bootstrap accepted a changed source label")


def test_bootstrap_cli_does_not_expose_random_split_parameters():
    destinations = {action.dest for action in build_parser()._actions}

    assert "seed" not in destinations
    assert "group_span" not in destinations


@pytest.mark.parametrize(
    ("field", "mutate"),
    [
        ("seed", lambda config: config.__setitem__("seed", True)),
        ("group_span", lambda config: config.__setitem__("group_span", True)),
        (
            "expected_counts",
            lambda config: config["expected_counts"].__setitem__("train", True),
        ),
    ],
)
def test_bootstrap_config_rejects_boolean_integer_fields(
    tmp_path: Path,
    field: str,
    mutate,
):
    _, config_path, _ = make_source_and_config(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mutate(config)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        bootstrap_module._load_config(config_path)


def test_bootstrap_rejects_stale_materialized_file_with_same_name(tmp_path: Path):
    source, config, _ = make_source_and_config(tmp_path)
    repository_root = config.parent.parent
    with (repository_root / "docs" / "base_split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    output = tmp_path / "artifacts" / "yolo_dataset"
    stale = output / "images" / row["split"] / row["filename"]
    stale.parent.mkdir(parents=True)
    Image.fromarray(np.full((8, 8), 255, dtype=np.uint8)).save(stale)

    try:
        bootstrap_local_data(
            source,
            config,
            output,
            tmp_path / "docs" / "scene.csv",
            tmp_path / "docs" / "incremental.csv",
        )
    except ValueError as exc:
        assert row["filename"] in str(exc)
        assert "materialized image hash mismatch" in str(exc)
    else:
        raise AssertionError("stale materialized image was accepted")


def test_bootstrap_rejects_source_output_overlap_before_writes(tmp_path: Path):
    source, config, _ = make_source_and_config(tmp_path)
    before = sorted(path.relative_to(source) for path in source.rglob("*"))

    with pytest.raises(ValueError, match="source.*output|output.*source|overlap"):
        bootstrap_local_data(
            source,
            config,
            source,
            tmp_path / "docs" / "scene.csv",
            tmp_path / "docs" / "incremental.csv",
        )

    assert sorted(path.relative_to(source) for path in source.rglob("*")) == before


@pytest.mark.parametrize(
    "collision",
    ["scene_config", "incremental_canonical", "same_downstream", "scene_in_output"],
)
def test_bootstrap_rejects_manifest_path_collisions_before_writes(
    tmp_path: Path,
    collision: str,
):
    source, config, _ = make_source_and_config(tmp_path)
    canonical = config.parent.parent / "docs" / "base_split_manifest.csv"
    output = tmp_path / "artifacts" / "yolo_dataset"
    scene = tmp_path / "docs" / "scene.csv"
    incremental = tmp_path / "docs" / "incremental.csv"
    if collision == "scene_config":
        scene = config
    elif collision == "incremental_canonical":
        incremental = canonical
    elif collision == "same_downstream":
        incremental = scene
    elif collision == "scene_in_output":
        scene = output / "dataset.yaml"
    config_before = config.read_bytes()
    canonical_before = canonical.read_bytes()

    with pytest.raises(ValueError, match="manifest.*overlap|path.*conflict|overlap"):
        bootstrap_local_data(source, config, output, scene, incremental)

    assert config.read_bytes() == config_before
    assert canonical.read_bytes() == canonical_before
    assert not output.exists()


def test_bootstrap_rejects_downstream_hardlink_to_input_manifest_before_writes(tmp_path: Path):
    source, config, _ = make_source_and_config(tmp_path)
    scene = tmp_path / "scene.csv"
    try:
        scene.hardlink_to(config)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"hard links are not supported on this platform: {exc}")
    config_before = config.read_bytes()
    output = tmp_path / "artifacts" / "yolo_dataset"

    with pytest.raises(ValueError, match="manifest.*overlap|path.*conflict|overlap"):
        bootstrap_local_data(
            source,
            config,
            output,
            scene,
            tmp_path / "incremental.csv",
        )

    assert config.read_bytes() == config_before
    assert not output.exists()


def test_bootstrap_rejects_downstream_hardlink_to_output_tree_member_before_writes(tmp_path: Path):
    source, config, _ = make_source_and_config(tmp_path)
    output = tmp_path / "artifacts" / "yolo_dataset"
    bootstrap_local_data(
        source,
        config,
        output,
        tmp_path / "docs" / "initial-scene.csv",
        tmp_path / "docs" / "initial-incremental.csv",
    )
    output_member = next((output / "images").glob("*/*"))
    output_before = output_member.read_bytes()
    metadata_before = (output / "dataset.yaml").read_bytes()
    scene = tmp_path / "scene-hardlink.csv"
    try:
        scene.hardlink_to(output_member)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"hard links are not supported on this platform: {exc}")

    with pytest.raises(ValueError, match="manifest.*overlap|output.*tree|overlap"):
        bootstrap_local_data(
            source,
            config,
            output,
            scene,
            tmp_path / "incremental.csv",
        )

    assert output_member.read_bytes() == output_before
    assert (output / "dataset.yaml").read_bytes() == metadata_before


@pytest.mark.parametrize(
    ("target_role", "protected_role"),
    [
        ("scene", "source_image"),
        ("incremental", "source_label"),
        ("audit_manifest", "classes"),
        ("audit_report", "canonical"),
    ],
)
def test_bootstrap_preflights_all_write_targets_against_protected_file_identities(
    tmp_path: Path,
    target_role: str,
    protected_role: str,
):
    source, config, _ = make_source_and_config(tmp_path)
    canonical = config.parent.parent / "docs" / "base_split_manifest.csv"
    output = tmp_path / "local" / "artifacts" / "yolo_dataset"
    targets = {
        "scene": tmp_path / "local" / "docs" / "scene.csv",
        "incremental": tmp_path / "local" / "docs" / "incremental.csv",
        "audit_manifest": output.parent / "data_manifest.csv",
        "audit_report": output.parent / "label_check_report.md",
    }
    protected = {
        "source_image": next(source.glob("*.png")),
        "source_label": next(
            path for path in source.glob("*.txt") if path.name.lower() != "classes.txt"
        ),
        "classes": source / "classes.txt",
        "canonical": canonical,
    }[protected_role]
    target = targets[target_role]
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.hardlink_to(protected)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"hard links are not supported on this platform: {exc}")
    protected_before = protected.read_bytes()

    with pytest.raises(ValueError, match="write target.*overlap|path overlap|aliases"):
        bootstrap_local_data(
            source,
            config,
            output,
            targets["scene"],
            targets["incremental"],
        )

    assert protected.read_bytes() == protected_before
    assert not output.exists()


@pytest.mark.parametrize(
    ("left_role", "right_role"),
    [
        ("scene", "audit_manifest"),
        ("incremental", "audit_report"),
        ("audit_manifest", "audit_report"),
    ],
)
def test_bootstrap_preflights_all_write_targets_pairwise_by_file_identity(
    tmp_path: Path,
    left_role: str,
    right_role: str,
):
    source, config, _ = make_source_and_config(tmp_path)
    output = tmp_path / "local" / "artifacts" / "yolo_dataset"
    targets = {
        "scene": tmp_path / "local" / "docs" / "scene.csv",
        "incremental": tmp_path / "local" / "docs" / "incremental.csv",
        "audit_manifest": output.parent / "data_manifest.csv",
        "audit_report": output.parent / "label_check_report.md",
    }
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_bytes(b"caller-owned sentinel")
    for role in (left_role, right_role):
        target = targets[role]
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.hardlink_to(sentinel)
        except (NotImplementedError, OSError) as exc:
            pytest.skip(f"hard links are not supported on this platform: {exc}")

    with pytest.raises(ValueError, match="write target.*overlap|path overlap|aliases"):
        bootstrap_local_data(
            source,
            config,
            output,
            targets["scene"],
            targets["incremental"],
        )

    assert sentinel.read_bytes() == b"caller-owned sentinel"
    assert not output.exists()


@pytest.mark.parametrize("failing_validator", ["_validate_materialized", "_validate_dataset_reads"])
def test_bootstrap_downstream_failure_invalidates_success_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_validator: str,
):
    source, config, _ = make_source_and_config(tmp_path)
    output = tmp_path / "artifacts" / "yolo_dataset"

    def fail_validation(*args, **kwargs):
        raise ValueError("forced downstream validation failure")

    monkeypatch.setattr(bootstrap_module, failing_validator, fail_validation)

    with pytest.raises(ValueError, match="forced downstream validation failure"):
        bootstrap_local_data(
            source,
            config,
            output,
            tmp_path / "docs" / "scene.csv",
            tmp_path / "docs" / "incremental.csv",
        )

    for name in ("dataset.yaml", "split_manifest.json", "split_manifest.csv"):
        assert not (output / name).exists()


@pytest.mark.parametrize("failing_builder", ["scene", "incremental"])
def test_bootstrap_downstream_builder_failure_does_not_truncate_final_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_builder: str,
):
    source, config, _ = make_source_and_config(tmp_path)
    output = tmp_path / "artifacts" / "yolo_dataset"
    scene = tmp_path / "docs" / "scene.csv"
    incremental = tmp_path / "docs" / "incremental.csv"
    scene.parent.mkdir(parents=True)
    scene.write_bytes(b"prior scene")
    incremental.write_bytes(b"prior incremental")

    def fail_after_partial_write(*args, **kwargs):
        destination = Path(args[1])
        destination.write_bytes(b"partial generated manifest")
        raise ValueError(f"injected {failing_builder} builder failure")

    monkeypatch.setattr(
        bootstrap_module,
        "build_scene_manifest" if failing_builder == "scene" else "build_incremental_manifest",
        fail_after_partial_write,
    )

    with pytest.raises(ValueError, match=f"injected {failing_builder} builder failure"):
        bootstrap_local_data(source, config, output, scene, incremental)

    assert scene.read_bytes() == b"prior scene"
    assert incremental.read_bytes() == b"prior incremental"
    for name in ("dataset.yaml", "split_manifest.json", "split_manifest.csv"):
        assert not (output / name).exists()


@pytest.mark.parametrize("original_state", ["present", "absent"])
@pytest.mark.parametrize("failure_point", ["second_replace", "published_validation"])
def test_bootstrap_manifest_pair_rolls_back_without_mixed_generations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original_state: str,
    failure_point: str,
):
    source, config, _ = make_source_and_config(tmp_path)
    output = tmp_path / "artifacts" / "yolo_dataset"
    scene = (tmp_path / "docs" / "scene.csv").absolute()
    incremental = (tmp_path / "docs" / "incremental.csv").absolute()
    prior_scene = b"prior scene generation\n"
    prior_incremental = b"prior incremental generation\n"
    if original_state == "present":
        scene.parent.mkdir(parents=True)
        scene.write_bytes(prior_scene)
        incremental.write_bytes(prior_incremental)

    if failure_point == "second_replace":
        real_replace = Path.replace

        def fail_incremental_publication(source_path: Path, destination: Path):
            source_path = Path(source_path)
            destination = Path(destination)
            if (
                destination == incremental
                and source_path.name.startswith(f".{incremental.name}.")
                and ".backup." not in source_path.name
            ):
                raise PermissionError("injected second manifest replace failure")
            return real_replace(source_path, destination)

        monkeypatch.setattr(Path, "replace", fail_incremental_publication)
        expected_error = "injected second manifest replace failure"
    else:
        real_validate = bootstrap_module._validate_dataset_reads

        def fail_published_pair_validation(
            scene_candidate: Path,
            incremental_candidate: Path,
        ):
            real_validate(scene_candidate, incremental_candidate)
            if (
                Path(scene_candidate) == scene
                and Path(incremental_candidate) == incremental
            ):
                raise ValueError("injected published manifest validation failure")

        monkeypatch.setattr(
            bootstrap_module,
            "_validate_dataset_reads",
            fail_published_pair_validation,
        )
        expected_error = "injected published manifest validation failure"

    with pytest.raises((PermissionError, ValueError), match=expected_error):
        bootstrap_local_data(source, config, output, scene, incremental)

    if original_state == "present":
        assert scene.read_bytes() == prior_scene
        assert incremental.read_bytes() == prior_incremental
    else:
        assert not scene.exists()
        assert not incremental.exists()
    assert not list(scene.parent.glob(f".{scene.name}.backup.*"))
    assert not list(incremental.parent.glob(f".{incremental.name}.backup.*"))
    for name in ("dataset.yaml", "split_manifest.json", "split_manifest.csv"):
        assert not (output / name).exists()
