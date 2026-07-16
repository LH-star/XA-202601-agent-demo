"""Strict shared parsing for normalized YOLO label files."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import stat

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
    try:
        label_metadata = label_path.stat()
    except FileNotFoundError:
        raise YoloLabelError("missing_label", label_path, None, "label file does not exist")
    except OSError as exc:
        raise YoloLabelError(
            "unreadable_label",
            label_path,
            None,
            f"unable to inspect label file: {exc}",
        ) from exc
    if not stat.S_ISREG(label_metadata.st_mode):
        raise YoloLabelError("missing_label", label_path, None, "label file does not exist")

    try:
        content = label_path.read_text(encoding="utf-8-sig")
    except UnicodeError as exc:
        raise YoloLabelError(
            "invalid_encoding",
            label_path,
            None,
            "label file is not valid UTF-8",
        ) from exc
    except OSError as exc:
        raise YoloLabelError(
            "unreadable_label",
            label_path,
            None,
            f"unable to read label file: {exc}",
        ) from exc

    boxes: list[YoloBox] = []
    for line_number, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise YoloLabelError("invalid_columns", label_path, line_number, "expected 5 columns")
        try:
            class_id = int(fields[0])
        except ValueError as exc:
            raise YoloLabelError(
                "invalid_class_id",
                label_path,
                line_number,
                "class id must be an integer",
            ) from exc
        try:
            x_center, y_center, width, height = (float(value) for value in fields[1:])
        except ValueError as exc:
            raise YoloLabelError(
                "invalid_number",
                label_path,
                line_number,
                "coordinates must be numeric",
            ) from exc
        coordinates = (x_center, y_center, width, height)
        if not all(math.isfinite(value) for value in coordinates):
            raise YoloLabelError(
                "invalid_number",
                label_path,
                line_number,
                "coordinates must be finite",
            )
        if class_id < 0 or (class_count is not None and class_id >= class_count):
            raise YoloLabelError(
                "invalid_class_id",
                label_path,
                line_number,
                f"class id {class_id} is out of range",
            )

        epsilon = 1e-6
        in_range = (
            -epsilon <= x_center <= 1 + epsilon
            and -epsilon <= y_center <= 1 + epsilon
            and 0 < width <= 1 + epsilon
            and 0 < height <= 1 + epsilon
            and -epsilon <= x_center - width / 2
            and x_center + width / 2 <= 1 + epsilon
            and -epsilon <= y_center - height / 2
            and y_center + height / 2 <= 1 + epsilon
        )
        if not in_range:
            raise YoloLabelError(
                "invalid_box",
                label_path,
                line_number,
                "box is outside image bounds",
            )
        boxes.append(YoloBox(class_id, x_center, y_center, width, height))
    return tuple(boxes)
