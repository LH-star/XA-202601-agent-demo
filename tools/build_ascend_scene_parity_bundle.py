"""Build a deterministic, tensor-only scene-model parity bundle for Ascend."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from deployment.onnx_runtime_backend import ONNXRuntimeBackend
from scene_understanding.numpy_preprocessing import scene_to_nchw_float32


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _select_rows(manifest_path: Path, *, per_group: int) -> list[dict[str, str]]:
    if per_group < 1:
        raise ValueError("per_group must be at least one")
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"image_path", "split", "scene_label", "sensor_type"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"scene manifest must include columns: {sorted(required)}")
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("split") == "test":
            groups[(row["sensor_type"], row["scene_label"])].append(row)
    selected: list[dict[str, str]] = []
    for key in sorted(groups, key=lambda item: (item[0].lower(), item[1])):
        selected.extend(sorted(groups[key], key=lambda item: item["image_path"])[:per_group])
    if not selected:
        raise ValueError("scene manifest has no test-split rows")
    return selected


def build_scene_parity_bundle(
    *,
    manifest_path: str | Path,
    model_path: str | Path,
    output_path: str | Path,
    metadata_path: str | Path,
    per_group: int = 2,
    infer: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Create fixed CPU references without copying any raw images into the bundle."""

    manifest = Path(manifest_path)
    model = Path(model_path)
    output = Path(output_path)
    metadata = Path(metadata_path)
    if not manifest.is_file():
        raise FileNotFoundError(f"scene manifest does not exist: {manifest}")
    if not model.is_file():
        raise FileNotFoundError(f"scene ONNX model does not exist: {model}")
    selected = _select_rows(manifest, per_group=per_group)
    if infer is None:
        backend = ONNXRuntimeBackend(model)
        infer = lambda value: backend.run(value)[0]

    inputs: list[np.ndarray] = []
    expected_logits: list[np.ndarray] = []
    metadata_samples: list[dict[str, Any]] = []
    for index, row in enumerate(selected):
        image_path = (manifest.parent / row["image_path"]).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"manifest image does not exist: {image_path}")
        with Image.open(image_path) as image:
            value = scene_to_nchw_float32(np.asarray(image))
        logits = np.asarray(infer(value), dtype=np.float32)
        if logits.shape != (1, 4) or not np.isfinite(logits).all():
            raise ValueError(f"CPU scene output must be finite float32 (1, 4), got {logits.shape}")
        inputs.append(value)
        expected_logits.append(logits)
        metadata_samples.append(
            {
                "sample_index": index,
                "image_path": row["image_path"].replace("\\", "/"),
                "split": row["split"],
                "sensor_type": row["sensor_type"],
                "scene_label": row["scene_label"],
                "input_sha256": _array_sha256(value),
                "expected_logits_sha256": _array_sha256(logits),
            }
        )

    input_array = np.ascontiguousarray(np.stack(inputs), dtype=np.float32)
    output_array = np.ascontiguousarray(np.stack(expected_logits), dtype=np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, inputs=input_array, expected_logits=output_array)
    payload = {
        "bundle_version": "scene_semantic_parity_v1",
        "model_sha256": _sha256(model),
        "sample_count": len(metadata_samples),
        "selection": {"split": "test", "per_sensor_scene_group": per_group},
        "samples": metadata_samples,
    }
    metadata.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"ok": True, "sample_count": len(metadata_samples), "output": str(output), "metadata": str(metadata)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="docs/scene_manifest.csv")
    parser.add_argument("--model", default="artifacts/models/scene/scene_v1/scene_v1.onnx")
    parser.add_argument(
        "--output",
        default="artifacts/deployment/ascend310b4/scene_v1/scene_semantic_parity_bundle.npz",
    )
    parser.add_argument(
        "--metadata",
        default="artifacts/deployment/ascend310b4/scene_v1/scene_semantic_parity_manifest.json",
    )
    parser.add_argument("--per-group", type=int, default=2)
    args = parser.parse_args()
    print(
        json.dumps(
            build_scene_parity_bundle(
                manifest_path=args.manifest,
                model_path=args.model,
                output_path=args.output,
                metadata_path=args.metadata,
                per_group=args.per_group,
            ),
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
