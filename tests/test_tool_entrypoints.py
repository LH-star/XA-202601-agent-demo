import json
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
TOOLS = [
    "audit_dataset",
    "bootstrap_local_data",
    "build_incremental_manifest",
    "build_scene_manifest",
    "check_project_readiness",
    "check_training_environment",
    "make_processed_yolo_dataset",
    "prepare_yolo_dataset",
    "evaluate_strategy_ablation",
    "run_demo",
    "run_formal_pipeline",
    "run_pipeline_v1",
]


def tool_command(tool: str, style: str, *args: str) -> list[str]:
    prefix = (
        [sys.executable, "-m", f"tools.{tool}"]
        if style == "module"
        else [sys.executable, str(ROOT / "tools" / f"{tool}.py")]
    )
    return [*prefix, *args]


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("style", ["module", "script"])
def test_public_tool_help_works_from_repository_root(tool: str, style: str):
    command = tool_command(tool, style, "--help")

    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout.lower()


@pytest.mark.parametrize("style", ["module", "script"])
def test_training_environment_cli_emits_one_parseable_json_line(style: str):
    completed = subprocess.run(
        tool_command("check_training_environment", style),
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stderr == ""
    assert len(completed.stdout.splitlines()) == 1
    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
    assert set(payload["modules"]) == {"torch", "ultralytics", "opencv"}


def assert_typed_cli_error(completed: subprocess.CompletedProcess[str]) -> dict[str, object]:
    assert completed.returncode == 2, completed.stderr
    assert completed.stderr == ""
    payload = json.loads(completed.stdout)
    assert payload["ok"] is False
    assert isinstance(payload["error"], str) and payload["error"]
    return payload


@pytest.mark.parametrize("style", ["module", "script"])
def test_bootstrap_cli_reports_malformed_yaml_as_json(tmp_path: Path, style: str):
    config = tmp_path / "malformed.yaml"
    config.write_text("version: [", encoding="utf-8")

    completed = subprocess.run(
        tool_command(
            "bootstrap_local_data",
            style,
            "--source",
            str(tmp_path / "missing-source"),
            "--config",
            str(config),
        ),
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    payload = assert_typed_cli_error(completed)
    assert "data split config" in str(payload["error"])


@pytest.mark.parametrize("style", ["module", "script"])
def test_pipeline_cli_reports_output_directory_error_as_json(tmp_path: Path, style: str):
    image = tmp_path / "ir_r1_base_air_000001.png"
    Image.new("L", (32, 32)).save(image)
    output_directory = tmp_path / "existing-output"
    output_directory.mkdir()

    completed = subprocess.run(
        tool_command(
            "run_pipeline_v1",
            style,
            "--image",
            str(image),
            "--output-json",
            str(output_directory),
        ),
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert_typed_cli_error(completed)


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
