import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
TOOLS = [
    "audit_dataset",
    "bootstrap_local_data",
    "build_incremental_manifest",
    "build_scene_manifest",
    "make_processed_yolo_dataset",
    "prepare_yolo_dataset",
    "run_demo",
    "run_pipeline_v1",
]


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("style", ["module", "script"])
def test_public_tool_help_works_from_repository_root(tool: str, style: str):
    command = (
        [sys.executable, "-m", f"tools.{tool}", "--help"]
        if style == "module"
        else [sys.executable, str(ROOT / "tools" / f"{tool}.py"), "--help"]
    )

    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout.lower()


def assert_typed_cli_error(completed: subprocess.CompletedProcess[str]) -> None:
    assert completed.returncode == 2, completed.stderr
    assert "Traceback" not in completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["ok"] is False
    assert isinstance(payload["error"], str) and payload["error"]


def test_incremental_manifest_cli_reports_input_error_as_json(tmp_path: Path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "split_manifest.csv").write_text(
        "image_path,label_path,filename,split,sensor_type,scene_label\n"
        "missing.png,missing.txt,missing.png,train,IR,air\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.build_incremental_manifest",
            "--input",
            str(dataset),
            "--output",
            str(tmp_path / "incremental.csv"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert_typed_cli_error(completed)


def test_scene_manifest_cli_reports_value_error_as_json(tmp_path: Path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "split_manifest.json").write_text("{", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.build_scene_manifest",
            "--input",
            str(dataset),
            "--output",
            str(tmp_path / "scene.csv"),
            "--process-version",
            "raw",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert_typed_cli_error(completed)
