from pathlib import Path

import numpy as np
from PIL import Image

from tools.audit_dataset import audit_dataset, read_yolo_label, write_audit_outputs


def make_dataset(root: Path, label: str = "0 0.5 0.5 0.2 0.2") -> Path:
    root.mkdir()
    (root / "classes.txt").write_text("soldier\ntank\n", encoding="utf-8")
    for index in (1, 2):
        stem = f"ir_r1_base_air_{index:06d}"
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
