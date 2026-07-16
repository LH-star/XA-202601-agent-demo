from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import tools.audit_dataset as audit_module
from tools.audit_dataset import audit_dataset, read_yolo_label, write_audit_outputs


def make_dataset(
    root: Path,
    label: str = "0 0.5 0.5 0.2 0.2",
    stems: tuple[str, ...] | None = None,
) -> Path:
    root.mkdir()
    (root / "classes.txt").write_text("soldier\ntank\n", encoding="utf-8")
    if stems is None:
        stems = tuple(f"ir_r1_base_air_{index:06d}" for index in (1, 2))
    for stem in stems:
        Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(root / f"{stem}.png")
        (root / f"{stem}.txt").write_text(label + "\n", encoding="utf-8")
    return root


def test_audit_counts_valid_yolo_dataset(tmp_path: Path):
    report = audit_dataset(make_dataset(tmp_path / "data"))

    assert report.valid
    assert report.image_count == 2
    assert report.label_count == 2
    assert report.box_count == 2
    assert report.class_count == 2
    assert report.image_sizes == {"640x512": 2}


def test_audit_rejects_duplicate_image_stem_across_extensions(tmp_path: Path):
    root = make_dataset(tmp_path / "data")
    stem = "ir_r1_base_air_000001"
    Image.fromarray(np.ones((512, 640), dtype=np.uint8)).save(root / f"{stem}.jpg")

    report = audit_dataset(root)

    issues = [issue for issue in report.issues if issue.code == "duplicate_image_stem"]
    assert not report.valid
    assert len(issues) == 1
    assert f"{stem}.png" in issues[0].detail
    assert f"{stem}.jpg" in issues[0].detail


def test_audit_rejects_case_mismatched_image_and_label_stems(tmp_path: Path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "classes.txt").write_text("soldier\n", encoding="utf-8")
    image_stem = "IR_r1_base_air_000001"
    label_stem = "ir_r1_base_air_000001"
    Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(root / f"{image_stem}.png")
    (root / f"{label_stem}.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    report = audit_dataset(root)

    issues = [issue for issue in report.issues if issue.code == "case_mismatched_label"]
    assert not report.valid
    assert len(issues) == 1
    assert image_stem in issues[0].detail
    assert label_stem in issues[0].detail


def test_audit_rejects_unknown_sensor_prefix(tmp_path: Path):
    stem = "rgb_r1_base_air_000001"
    report = audit_dataset(make_dataset(tmp_path / "data", stems=(stem,)))

    issues = [issue for issue in report.issues if issue.code == "unknown_sensor"]
    assert not report.valid
    assert len(issues) == 1
    assert issues[0].fatal
    assert issues[0].path == f"{stem}.png"
    assert "IR or SAR" in issues[0].detail
    assert report.sensors == {"unknown": 1}
    assert report.scenes == {"air": 1}


def test_audit_rejects_unsupported_scene_token_for_known_sensor(tmp_path: Path):
    stem = "sar_r1_base_desert_000001"
    report = audit_dataset(make_dataset(tmp_path / "data", stems=(stem,)))

    issues = [issue for issue in report.issues if issue.code == "unknown_scene"]
    assert not report.valid
    assert len(issues) == 1
    assert issues[0].fatal
    assert issues[0].path == f"{stem}.png"
    assert "supported scene" in issues[0].detail
    assert report.sensors == {"sar": 1}
    assert report.scenes == {"unknown": 1}


def test_audit_reports_each_unknown_filename_field_once_per_image(tmp_path: Path):
    stem = "rgb_r1_base_desert_000001"
    report = audit_dataset(make_dataset(tmp_path / "data", stems=(stem,)))

    image_issue_codes = [issue.code for issue in report.issues if issue.path == f"{stem}.png"]
    assert not report.valid
    assert sorted(image_issue_codes) == ["unknown_scene", "unknown_sensor"]
    assert report.sensors == {"unknown": 1}
    assert report.scenes == {"unknown": 1}


def test_audit_accepts_supported_sensor_and_scene_filename_metadata(tmp_path: Path):
    stems = (
        "ir_r1_base_air_000001",
        "sar_r1_base_sea_000002",
        "ir_r1_base_urban_000003",
        "sar_r1_base_forest_000004",
    )
    report = audit_dataset(make_dataset(tmp_path / "data", stems=stems))

    assert report.valid
    assert not {"unknown_sensor", "unknown_scene"} & {issue.code for issue in report.issues}
    assert report.sensors == {"ir": 2, "sar": 2}
    assert report.scenes == {"air": 1, "forest": 1, "sea": 1, "urban": 1}


def test_audit_rejects_class_outside_classes_file(tmp_path: Path):
    report = audit_dataset(make_dataset(tmp_path / "data", "2 0.5 0.5 0.2 0.2"))

    assert not report.valid
    assert any(issue.code == "invalid_class_id" for issue in report.issues)


def test_audit_rejects_out_of_range_box(tmp_path: Path):
    report = audit_dataset(make_dataset(tmp_path / "data", "0 1.2 0.5 0.2 0.2"))

    assert not report.valid
    assert any(issue.code == "invalid_box" for issue in report.issues)


def test_audit_allows_tiny_bbox_rounding_at_image_edge(tmp_path: Path):
    report = audit_dataset(make_dataset(tmp_path / "data", "0 0.382031 0.985352 0.039062 0.029297"))

    assert report.valid


def test_read_yolo_label_maps_first_parser_error_to_one_audit_issue(tmp_path: Path):
    label = tmp_path / "bad.txt"
    label.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "x 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    class_ids, issues = read_yolo_label(label, class_count=1)

    assert class_ids == []
    assert len(issues) == 1
    assert issues[0].code == "invalid_class_id"
    assert issues[0].path == label.name
    assert issues[0].detail == "line 2: class id must be an integer"


def test_read_yolo_label_reports_present_empty_file_as_nonfatal(tmp_path: Path):
    label = tmp_path / "empty.txt"
    label.write_text("\n  \n", encoding="utf-8")

    class_ids, issues = read_yolo_label(label)

    assert class_ids == []
    assert len(issues) == 1
    assert issues[0].code == "empty_label"
    assert not issues[0].fatal


def test_audit_writes_manifest_and_markdown_report(tmp_path: Path):
    report = audit_dataset(make_dataset(tmp_path / "data"))
    manifest_path = tmp_path / "artifacts" / "data_manifest.csv"
    report_path = tmp_path / "docs" / "label_check_report.md"

    write_audit_outputs(report, manifest_path, report_path)

    manifest_text = manifest_path.read_text(encoding="utf-8")
    report_text = report_path.read_text(encoding="utf-8")
    assert "image_path,label_path,filename,sensor_type,scene_label,width,height,sha256,has_label,num_boxes" in manifest_text
    assert "ir_r1_base_air_000001.png" in manifest_text
    assert "# Dataset Label Check Report" in report_text
    assert "Image count: 2" in report_text


def test_audit_writer_render_failure_does_not_truncate_existing_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    report = audit_dataset(make_dataset(tmp_path / "data"))
    manifest_path = tmp_path / "artifacts" / "data_manifest.csv"
    report_path = tmp_path / "docs" / "label_check_report.md"
    manifest_path.parent.mkdir(parents=True)
    report_path.parent.mkdir(parents=True)
    manifest_path.write_bytes(b"prior manifest")
    report_path.write_bytes(b"prior report")

    def fail_writerow(self, row):
        raise OSError("injected audit render failure")

    monkeypatch.setattr(audit_module.csv.DictWriter, "writerow", fail_writerow)

    with pytest.raises(OSError, match="injected audit render failure"):
        write_audit_outputs(report, manifest_path, report_path)

    assert manifest_path.read_bytes() == b"prior manifest"
    assert report_path.read_bytes() == b"prior report"
