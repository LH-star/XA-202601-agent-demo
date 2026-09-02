from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from deployment.ascend.environment import PROBES, ProbeExecutionError, collect_environment
from tools.audit_ascend_environment import main


class FakeRunner:
    def __init__(self, responses: dict[tuple[str, ...], tuple[int, str, str]]):
        self.responses = responses
        self.commands: list[tuple[str, ...]] = []

    def __call__(self, command: tuple[str, ...], **kwargs: object) -> SimpleNamespace:
        assert kwargs == {"capture_output": True, "text": True, "shell": False, "check": False}
        command = tuple(command)
        self.commands.append(command)
        returncode, stdout, stderr = self.responses.get(command, (0, "", ""))
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    @classmethod
    def minimal(cls, *, architecture: str = "aarch64") -> "FakeRunner":
        python = "python3.10"
        return cls(
            {
                ("uname", "-m"): (0, f"{architecture}\n", ""),
                (python, "--version"): (0, "Python 3.10.12\n", ""),
                ("npu-smi", "info"): (0, "310B4 Health OK\n", ""),
                ("atc", "--help"): (0, "usage: atc\n", ""),
                (python, "-c", "import acl; print(acl.__file__)"): (0, "/usr/local/acl.py\n", ""),
                (python, "-c", "import numpy; print(numpy.__version__)"): (0, "2.0.0\n", ""),
                (python, "-c", "import PIL; print(PIL.__version__)"): (0, "10.0.0\n", ""),
                (python, "-c", "import cv2; print(cv2.__version__)"): (0, "4.10.0\n", ""),
                (python, "-m", "venv", "--help"): (0, "usage: venv\n", ""),
                (python, "-m", "ensurepip", "--version"): (0, "pip 24.0\n", ""),
            }
        )


def test_inventory_reports_board_identity_without_mutation() -> None:
    responses = {
        ("uname", "-m"): (0, "aarch64\n", ""),
        ("python3.10", "--version"): (0, "Python 3.10.12\n", ""),
        ("npu-smi", "info"): (0, "310B4 Health OK\n", ""),
        ("atc", "--help"): (127, "", "not found"),
    }
    runner = FakeRunner(responses)

    report = collect_environment(run=runner)

    assert report["architecture"] == "aarch64"
    assert report["npu_available"] is True
    assert report["npu_health_ok"] is True
    assert report["atc_available"] is False
    assert all(item["mutating"] is False for item in report["probes"])
    assert runner.commands == [command for _, command in PROBES]


def test_inventory_retains_every_command_result_and_requires_acl_import() -> None:
    runner = FakeRunner.minimal()
    runner.responses[("python3.10", "-c", "import acl; print(acl.__file__)")] = (
        1,
        "",
        "No module named acl",
    )

    report = collect_environment(run=runner)

    assert len(report["probes"]) == len(PROBES)
    assert report["probes"][0] == {
        "name": "architecture",
        "command": ["uname", "-m"],
        "returncode": 0,
        "stdout": "aarch64\n",
        "stderr": "",
        "mutating": False,
    }
    assert report["acl_available"] is False
    assert report["ready_for_board_runtime"] is False
    assert "acl_unavailable" in report["blocking_reasons"]


def test_inventory_requires_aarch64_for_board_runtime() -> None:
    report = collect_environment(run=FakeRunner.minimal(architecture="x86_64"))

    assert report["ready_for_board_runtime"] is False
    assert "architecture_not_aarch64" in report["blocking_reasons"]


def test_inventory_uses_selected_python_and_atc_help_for_310b4_toolkit() -> None:
    python = "python3.10"
    runner = FakeRunner(
        {
            ("uname", "-m"): (0, "aarch64\n", ""),
            (python, "--version"): (0, "Python 3.10.13\n", ""),
            ("npu-smi", "info"): (0, "310B4\nHealth OK\n", ""),
            ("atc", "--help"): (0, "usage: atc <args>\n", ""),
            (python, "-c", "import acl; print(acl.__file__)"): (0, "/opt/acl.so\n", ""),
            (python, "-c", "import numpy; print(numpy.__version__)"): (0, "1.26.4\n", ""),
            (python, "-c", "import PIL; print(PIL.__version__)"): (0, "10.4.0\n", ""),
            (python, "-c", "import cv2; print(cv2.__version__)"): (0, "4.10.0\n", ""),
            (python, "-m", "venv", "--help"): (0, "usage: venv\n", ""),
            (python, "-m", "ensurepip", "--version"): (1, "", "No module named ensurepip"),
        }
    )

    report = collect_environment(run=runner, python_executable=python)

    assert report["python_executable"] == python
    assert report["python_supported"] is True
    assert report["atc_available"] is True
    assert report["venv_available"] is True
    assert report["ensurepip_available"] is False
    assert report["ready_for_board_runtime"] is True
    assert ("atc", "--version") not in runner.commands
    assert ("atc", "--help") in runner.commands
    assert (python, "-c", "import cv2; print(cv2.__version__)") in runner.commands


def test_cli_prints_and_writes_identical_json_payload(tmp_path: Path, capsys) -> None:
    output = tmp_path / "environment.json"
    report = {"architecture": "x86_64", "blocking_reasons": ("architecture_not_aarch64",)}

    exit_code = main(["--output", str(output)], collector=lambda **_: report)

    assert exit_code == 0
    printed = capsys.readouterr().out
    assert json.loads(printed) == {"architecture": "x86_64", "blocking_reasons": ["architecture_not_aarch64"]}
    assert output.read_text(encoding="utf-8") == printed


def test_cli_returns_two_only_when_inventory_cannot_complete(capsys) -> None:
    def failing_collector(**_: object) -> dict[str, object]:
        raise ProbeExecutionError("uname probe could not be executed")

    assert main([], collector=failing_collector) == 2
    assert json.loads(capsys.readouterr().out) == {
        "ok": False,
        "error": "uname probe could not be executed",
    }
