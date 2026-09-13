"""Prepare, run and evaluate fixed four-class ONNX/OM conversion evidence.

The board receives frozen tensors and no labels. Sensor selection here is an
explicit conversion-test fixture, not AUTO routing or a competition FPS run.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

import numpy as np

from common.contracts import DetectionRequest, DetectionResult
from deployment.acceptance import load_acceptance_profile
from deployment.ascend.parity import compare_tensor, compare_yolo_detection_semantics
from deployment.ascend.runtime import AscendModelSession, AscendRuntime
from deployment.submission import render_yolo_predictions
from detection.onnx_backend import decode_yolo_output, restore_yolo_original_coordinates


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest_stream(handle)


def _digest_stream(handle) -> str:
    result = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def empty_output(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"output must be empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def write_predictions(path: Path, raw: np.ndarray, size: tuple[int, int]) -> None:
    if raw.ndim != 3 or raw.shape[:2] != (1, 8) or not np.isfinite(raw).all():
        raise ValueError("expected finite [1, 8, candidates] output")
    request = DetectionRequest(frame_id=path.stem, trace_id="base_batch", input_size=size,
                               conf_threshold=.25, nms_threshold=.45)
    boxes, scores, labels = decode_yolo_output(raw, request, class_count=4)
    boxes = restore_yolo_original_coordinates(boxes, request, model_input_size=640)
    result = DetectionResult(frame_id=path.stem, trace_id="base_batch",
                             boxes=tuple(tuple(float(x) for x in box) for box in boxes),
                             scores=tuple(float(x) for x in scores), labels=tuple(int(x) for x in labels),
                             coordinate_format="xyxy_pixels", model_version="base_batch", inference_time_ms=0.)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_yolo_predictions(result, width=size[0], height=size[1], class_count=4),
                    encoding="utf-8", newline="\n")


def load_bundle(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "base_batch_v1" or not manifest.get("samples"):
        raise ValueError("invalid or empty batch manifest")
    seen = set()
    for sample in manifest["samples"]:
        key = sample["id"]
        if not re.fullmatch(r"frame_[0-9]{6}", key) or key in seen:
            raise ValueError("invalid or duplicate sample id")
        seen.add(key)
        if sample["sensor"] not in {"IR", "SAR"} or len(sample["size"]) != 2 or any(
            not isinstance(x, int) or x <= 0 for x in sample["size"]
        ):
            raise ValueError("invalid sample sensor/size")
        if digest(root / f"{key}.npz") != sample["file_sha256"]:
            raise ValueError(f"sample hash mismatch: {key}")
    return manifest


def prepare(dataset: Path, models: dict[str, Path], profile_path: Path, output: Path) -> dict:
    import onnxruntime as ort
    from PIL import Image
    from detection.preprocessing import letterbox_bgr_to_rgb_chw_float32

    profile = load_acceptance_profile(profile_path)
    images = sorted((dataset / "images/test").glob("*.png"))
    if len(images) != 106:
        raise ValueError("expected the canonical R1 test split: 106 PNG images")
    empty_output(output)
    bundle = output / "board_bundle"
    bundle.mkdir()
    sessions = {}
    identities = {}
    for sensor in ("IR", "SAR"):
        identities[sensor] = {"onnx_sha256": digest(models[sensor]),
                              "om_sha256": profile.states["base"]["detectors"][sensor]["sha256"]}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        sessions[sensor] = ort.InferenceSession(str(models[sensor]), sess_options=opts,
                                              providers=["CPUExecutionProvider"])
    samples = []
    for index, image_path in enumerate(images, 1):
        sensor = image_path.name.split("_", 1)[0].upper()
        if sensor not in sessions:
            raise ValueError(f"canonical image has unknown sensor: {image_path}")
        key = f"frame_{index:06d}"
        with Image.open(image_path) as image:
            size = image.size
            tensor = letterbox_bgr_to_rgb_chw_float32(np.asarray(image.convert("L")), 640)
        session = sessions[sensor]
        expected = session.run(None, {session.get_inputs()[0].name: tensor})[0]
        archive = bundle / f"{key}.npz"
        np.savez_compressed(archive, input=tensor, expected=expected)
        write_predictions(output / "expected_predictions" / f"{key}.txt", expected, size)
        label = dataset / "labels/test" / f"{image_path.stem}.txt"
        destination = output / "ground_truth" / f"{key}.txt"
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(label, destination)
        samples.append({"id": key, "sensor": sensor, "size": list(size), "source_name": image_path.name,
                        "image_sha256": digest(image_path), "label_sha256": digest(label),
                        "file_sha256": digest(archive)})
        if index % 10 == 0:
            print(f"prepared {index}/{len(images)}", flush=True)
    manifest = {"schema": "base_batch_v1", "scope": "R1 test conversion audit only; no training or model selection",
                "profile_sha256": profile.sha256, "models": identities, "samples": samples,
                "settings": {"process_mode": "raw", "confidence": .25, "nms": .45, "class_count": 4}}
    write_json(bundle / "manifest.json", manifest)
    package = output / "base-batch-106.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(bundle.iterdir()):
            archive.write(path, path.name)
    package.with_suffix(".zip.sha256.txt").write_bytes(f"{digest(package)}  {package.name}\n".encode("ascii"))
    return {"prepared": len(samples), "archive": str(package), "sha256": digest(package)}


def run_batch(bundle: Path, output: Path, models: dict[str, Path], *, session_factory=AscendModelSession,
              runtime_factory=AscendRuntime) -> dict:
    manifest = load_bundle(bundle)
    for sensor in ("IR", "SAR"):
        if digest(models[sensor]) != manifest["models"][sensor]["om_sha256"]:
            raise ValueError(f"{sensor} model hash mismatch")
    empty_output(output)
    (output / "actual").mkdir()
    samples = []
    with ExitStack() as stack:
        runtime = runtime_factory()
        stack.callback(runtime.close)
        sessions = {}
        for sample in manifest["samples"]:
            key, sensor = sample["id"], sample["sensor"]
            if sensor not in sessions:
                sessions[sensor] = stack.enter_context(session_factory(models[sensor], runtime=runtime))
            with np.load(bundle / f"{key}.npz", allow_pickle=False) as arrays:
                value, expected = arrays["input"], arrays["expected"]
            if value.shape != (1, 3, 640, 640) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"invalid frozen input: {key}")
            outputs = sessions[sensor].run(value)
            if len(outputs) != 1:
                raise ValueError("base model must return one output")
            actual = np.array(outputs[0], copy=True)
            strict = compare_tensor(expected, actual)
            actual_path = output / "actual" / f"{key}.npy"
            np.save(actual_path, actual, allow_pickle=False)
            semantic = compare_yolo_detection_semantics(expected, actual, input_size=tuple(sample["size"]), class_count=4)
            write_predictions(output / "predictions" / f"{key}.txt", actual, tuple(sample["size"]))
            samples.append({"id": key, "sensor": sensor, "actual_sha256": digest(actual_path),
                            "strict": strict, "semantic": semantic})
            if len(samples) % 10 == 0:
                print(f"processed {len(samples)}/{len(manifest['samples'])}", flush=True)
    report = {"status": "collected_pending_local_map_review", "sample_count": len(samples),
              "competition_fps_eligible": False, "bundle_manifest_sha256": digest(bundle / "manifest.json"),
              "models": manifest["models"], "samples": samples,
              "strict_pass_count": sum(x["strict"]["status"] == "pass" for x in samples),
              "semantic_pass_count": sum(x["semantic"]["status"] == "pass" for x in samples)}
    write_json(output / "report.json", report)
    return report


def evaluate(local: Path, returned: Path, script: Path, output: Path) -> dict:
    from deployment.official_evaluation import _load_evaluator, validate_prediction_directory

    manifest = load_bundle(local / "board_bundle")
    report = json.loads((returned / "report.json").read_text(encoding="utf-8"))
    if report["bundle_manifest_sha256"] != digest(local / "board_bundle/manifest.json") or report["models"] != manifest["models"]:
        raise ValueError("returned report belongs to another bundle/model")
    by_id = {x["id"]: x for x in report["samples"]}
    if len(by_id) != len(report["samples"]) or set(by_id) != {x["id"] for x in manifest["samples"]}:
        raise ValueError("returned sample inventory mismatch")
    validate_prediction_directory(returned / "predictions", expected_stems=by_id, class_count=4)
    evaluator = _load_evaluator(script)
    gt, expected, actual = {}, {}, {}
    semantic_pass_count = 0
    for sample in manifest["samples"]:
        key = sample["id"]
        gt_path = local / "ground_truth" / f"{key}.txt"
        actual_path = returned / "actual" / f"{key}.npy"
        if digest(gt_path) != sample["label_sha256"] or digest(actual_path) != by_id[key]["actual_sha256"]:
            raise ValueError(f"returned tensor or GT hash mismatch: {key}")
        with np.load(local / "board_bundle" / f"{key}.npz", allow_pickle=False) as arrays:
            reference = arrays["expected"]
        observed = np.load(actual_path, allow_pickle=False)
        semantic = compare_yolo_detection_semantics(reference, observed,
                                                    input_size=tuple(sample["size"]), class_count=4)
        semantic_pass_count += semantic["status"] == "pass"
        # Reconstruct predictions from tensors so edited result files cannot mask drift.
        for folder, raw in (("expected", reference), ("actual", observed)):
            write_predictions(local / "review_predictions" / folder / f"{key}.txt", raw, tuple(sample["size"]))
        regenerated = local / "review_predictions/actual" / f"{key}.txt"
        if regenerated.read_bytes() != (returned / "predictions" / f"{key}.txt").read_bytes():
            raise ValueError(f"prediction/tensor mismatch: {key}")
        gt[key] = evaluator.load_yolo_file(gt_path, False)
        expected[key] = evaluator.load_yolo_file(local / "review_predictions/expected" / f"{key}.txt", True)
        actual[key] = evaluator.load_yolo_file(regenerated, True)
    groups = {}
    for group in ("all", "IR", "SAR"):
        keys = [x["id"] for x in manifest["samples"] if group == "all" or x["sensor"] == group]
        before = evaluator.evaluate_detection({k: gt[k] for k in keys}, {k: expected[k] for k in keys}, 4)
        after = evaluator.evaluate_detection({k: gt[k] for k in keys}, {k: actual[k] for k in keys}, 4)
        def finite(values):
            return [float(x) if np.isfinite(x) else None for x in values]
        groups[group] = {"sample_count": len(keys), "onnx_map50": before.map50, "om_map50": after.map50,
                         "delta": after.map50 - before.map50, "onnx_ap50": finite(before.ap50), "om_ap50": finite(after.ap50)}
    result = {"status": "review_required", "official_score": False, "groups": groups,
              "scope": "deployment conversion audit; do not use for incremental training or hyperparameter selection",
              "evaluator_sha256": digest(script), "report_sha256": digest(returned / "report.json"),
              "bundle_manifest_sha256": report["bundle_manifest_sha256"], "models": manifest["models"],
              "semantic_pass_count": semantic_pass_count, "sample_count": len(by_id)}
    write_json(output, result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--dataset", type=Path, required=True)
    prep.add_argument("--profile", type=Path, required=True)
    for command in (prep, sub.add_parser("run")):
        command.add_argument("--ir-model", type=Path, required=True)
        command.add_argument("--sar-model", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    sub.choices["run"].add_argument("--bundle", type=Path, required=True)
    review = sub.add_parser("evaluate")
    review.add_argument("--local", type=Path, required=True)
    review.add_argument("--returned", type=Path, required=True)
    review.add_argument("--official-script", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args.dataset, {"IR": args.ir_model, "SAR": args.sar_model}, args.profile, args.output)
        elif args.command == "run":
            result = run_batch(args.bundle, args.output, {"IR": args.ir_model, "SAR": args.sar_model})
        else:
            result = evaluate(args.local, args.returned, args.official_script, args.output)
    except (ValueError, OSError, KeyError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}))
        return 2
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
