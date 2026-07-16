import errno
from pathlib import Path

import pytest

from data_pipeline.yolo_labels import YoloLabelError, parse_yolo_label


def test_parse_yolo_label_wraps_probe_oserror_with_path_and_cause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    label = tmp_path / "probe-denied.txt"
    label.write_text("", encoding="utf-8")
    original_stat = Path.stat
    probe_error = OSError(errno.ELOOP, "too many symbolic links")

    def fail_for_label(path: Path, *args, **kwargs):
        if path == label:
            raise probe_error
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fail_for_label)

    with pytest.raises(YoloLabelError) as exc_info:
        parse_yolo_label(label)

    error = exc_info.value
    assert error.code == "unreadable_label"
    assert error.path == label
    assert error.line_number is None
    assert error.detail.startswith("unable to inspect label file:")
    assert str(label) in str(error)
    assert error.__cause__ is probe_error


def test_parse_yolo_label_reports_missing_when_probe_returns_false(tmp_path: Path):
    label = tmp_path / "missing.txt"

    with pytest.raises(YoloLabelError) as exc_info:
        parse_yolo_label(label)

    assert exc_info.value.code == "missing_label"
    assert exc_info.value.path == label
    assert exc_info.value.__cause__ is None


def test_parse_yolo_label_does_not_wrap_probe_programming_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    label = tmp_path / "label.txt"
    label.write_text("", encoding="utf-8")

    def fail_with_programming_error(path: Path, *args, **kwargs):
        raise RuntimeError("unexpected probe bug")

    monkeypatch.setattr(Path, "stat", fail_with_programming_error)

    with pytest.raises(RuntimeError, match="unexpected probe bug"):
        parse_yolo_label(label)


def test_parse_yolo_label_wraps_invalid_utf8_with_path_context(tmp_path: Path):
    label = tmp_path / "invalid-utf8.txt"
    label.write_bytes(b"\xff")

    with pytest.raises(YoloLabelError) as exc_info:
        parse_yolo_label(label)

    error = exc_info.value
    assert error.code == "invalid_encoding"
    assert error.path == label
    assert error.line_number is None
    assert error.detail == "label file is not valid UTF-8"
    assert str(label) in str(error)


def test_parse_yolo_label_wraps_read_oserror_without_hiding_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    label = tmp_path / "unreadable.txt"
    label.write_text("", encoding="utf-8")
    original_read_text = Path.read_text

    def fail_for_label(path: Path, *args, **kwargs):
        if path == label:
            raise PermissionError("access denied")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_for_label)

    with pytest.raises(YoloLabelError) as exc_info:
        parse_yolo_label(label)

    error = exc_info.value
    assert error.code == "unreadable_label"
    assert error.path == label
    assert error.line_number is None
    assert error.detail == "unable to read label file: access denied"
    assert str(label) in str(error)


@pytest.mark.parametrize("content", [b"", b"\xef\xbb\xbf"])
def test_parse_yolo_label_accepts_empty_files_with_or_without_utf8_bom(
    tmp_path: Path,
    content: bytes,
):
    label = tmp_path / "empty.txt"
    label.write_bytes(content)

    assert parse_yolo_label(label) == ()


def test_parse_yolo_label_does_not_wrap_programming_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    label = tmp_path / "label.txt"
    label.write_text("", encoding="utf-8")

    def fail_with_programming_error(path: Path, *args, **kwargs):
        raise RuntimeError("unexpected bug")

    monkeypatch.setattr(Path, "read_text", fail_with_programming_error)

    with pytest.raises(RuntimeError, match="unexpected bug"):
        parse_yolo_label(label)
