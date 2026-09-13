from pathlib import Path
import json

import numpy as np
import pytest

from tools.check_base_batch import load_bundle, run_batch, write_predictions


def bundle(tmp_path):
    from tools.check_base_batch import digest

    root = tmp_path / "bundle"
    root.mkdir()
    raw = np.zeros((1, 8, 1), dtype=np.float32)
    raw[0, :4, 0] = [320, 320, 20, 20]
    raw[0, 4, 0] = .9
    np.savez_compressed(root / "frame_000001.npz", input=np.zeros((1, 3, 640, 640), dtype=np.float32), expected=raw)
    model = tmp_path / "model.om"
    model.write_bytes(b"om")
    manifest = {
        "schema": "base_batch_v1", "models": {sensor: {"om_sha256": digest(model)} for sensor in ("IR", "SAR")},
        "samples": [{"id": "frame_000001", "sensor": "SAR", "size": [640, 512],
                     "file_sha256": digest(root / "frame_000001.npz")}],
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root, model, raw


def test_batch_preserves_strict_fail_and_saves_actual_evidence(tmp_path):
    root, model, raw = bundle(tmp_path)
    actual = raw.copy()
    actual[0, 0, 0] += .4

    class Session:
        closed = 0
        def __init__(self, path, runtime): assert isinstance(runtime, Runtime)
        def __enter__(self): return self
        def __exit__(self, *args): Session.closed += 1
        def run(self, value): return [actual]

    class Runtime:
        closed = 0
        def close(self): Runtime.closed += 1

    report = run_batch(root, tmp_path / "out", {"IR": model, "SAR": model}, session_factory=Session, runtime_factory=Runtime)
    assert report["sample_count"] == 1
    assert report["samples"][0]["semantic"]["status"] == "pass"
    assert report["samples"][0]["strict"]["status"] == "fail"
    assert (tmp_path / "out/actual/frame_000001.npy").is_file()
    assert (tmp_path / "out/predictions/frame_000001.txt").is_file()
    assert Session.closed == 1
    assert Runtime.closed == 1
    with pytest.raises(ValueError, match="empty"):
        run_batch(root, tmp_path / "out", {"IR": model, "SAR": model}, session_factory=Session)


def test_corrupt_bundle_and_wrong_model_rejected_before_inference(tmp_path):
    root, model, _ = bundle(tmp_path)
    model.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="model hash"):
        run_batch(root, tmp_path / "out", {"IR": model, "SAR": model})
    (root / "frame_000001.npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="sample hash"):
        load_bundle(root)


def test_duplicate_or_escaping_sample_rejected(tmp_path):
    root, _, _ = bundle(tmp_path)
    path = root / "manifest.json"
    data = json.loads(path.read_text())
    data["samples"][0]["id"] = "../escape"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="sample id"):
        load_bundle(root)


def test_empty_predictions_are_present_and_nonfinite_rejected(tmp_path):
    path = tmp_path / "empty.txt"
    raw = np.zeros((1, 8, 1), dtype=np.float32)
    write_predictions(path, raw, (640, 512))
    assert path.read_text() == ""
    raw[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        write_predictions(path, raw, (640, 512))
