"""Read-only inventory helpers for an Ascend board runtime."""

from __future__ import annotations

from dataclasses import dataclass
import re
import subprocess
from typing import Any, Callable, Protocol


@dataclass(frozen=True, slots=True)
class ProbeResult:
    name: str
    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    mutating: bool = False


PROBES = (
    ("architecture", ("uname", "-m")),
    ("kernel", ("uname", "-a")),
    ("os_release", ("cat", "/etc/os-release")),
    ("python", ("python3", "--version")),
    ("disk", ("df", "-h", "/")),
    ("clock", ("date", "--iso-8601=seconds")),
    ("npu", ("npu-smi", "info")),
    ("npu_health", ("npu-smi", "info", "-t", "health", "-i", "0")),
    ("atc", ("atc", "--version")),
    (
        "cann_tree",
        (
            "find",
            "/usr/local/Ascend",
            "-maxdepth",
            "3",
            "-type",
            "f",
            "-name",
            "ascend_toolkit_install.info",
        ),
    ),
    ("acl_import", ("python3", "-c", "import acl; print(acl.__file__)")),
    ("numpy_import", ("python3", "-c", "import numpy; print(numpy.__version__)")),
    ("pillow_import", ("python3", "-c", "import PIL; print(PIL.__version__)")),
    ("opencv_import", ("python3", "-c", "import cv2; print(cv2.__version__)")),
)


class ProbeExecutionError(RuntimeError):
    """Raised when the inventory itself cannot execute a probe."""


class CommandRunner(Protocol):
    def __call__(self, command: tuple[str, ...], **kwargs: Any) -> subprocess.CompletedProcess[str]: ...


def _run_probe(name: str, command: tuple[str, ...], run: CommandRunner) -> ProbeResult:
    try:
        completed = run(
            command,
            capture_output=True,
            text=True,
            shell=False,
            check=False,
        )
    except FileNotFoundError as exc:
        return ProbeResult(
            name=name,
            command=command,
            returncode=127,
            stdout="",
            stderr=str(exc),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProbeExecutionError(f"{name} probe could not be executed: {exc}") from exc
    return ProbeResult(
        name=name,
        command=command,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _succeeded(results: dict[str, ProbeResult], name: str) -> bool:
    return results[name].returncode == 0


def _python_supported(result: ProbeResult) -> bool:
    if result.returncode != 0:
        return False
    match = re.search(r"Python\s+(\d+)\.(\d+)", result.stdout)
    return match is not None and (int(match.group(1)), int(match.group(2))) >= (3, 10)


def _npu_health_ok(result: ProbeResult) -> bool:
    output = f"{result.stdout}\n{result.stderr}".lower()
    return result.returncode == 0 and "health" in output and "ok" in output


def _probe_payload(result: ProbeResult) -> dict[str, object]:
    return {
        "name": result.name,
        "command": list(result.command),
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "mutating": result.mutating,
    }


def collect_environment(*, run: CommandRunner = subprocess.run) -> dict[str, object]:
    """Run the fixed read-only probe set and derive board-runtime capabilities."""

    probe_results = tuple(_run_probe(name, command, run) for name, command in PROBES)
    results = {result.name: result for result in probe_results}

    architecture = results["architecture"].stdout.strip() if _succeeded(results, "architecture") else ""
    python_supported = _python_supported(results["python"])
    npu_available = _succeeded(results, "npu")
    npu_health_ok = _npu_health_ok(results["npu_health"])
    atc_available = _succeeded(results, "atc")
    acl_available = _succeeded(results, "acl_import")
    numpy_available = _succeeded(results, "numpy_import")
    pillow_available = _succeeded(results, "pillow_import")
    opencv_available = _succeeded(results, "opencv_import")

    blocking_reasons = tuple(
        reason
        for condition, reason in (
            (architecture != "aarch64", "architecture_not_aarch64"),
            (not python_supported, "python_unsupported"),
            (not npu_health_ok, "npu_health_unavailable"),
            (not acl_available, "acl_unavailable"),
            (not numpy_available, "numpy_unavailable"),
            (not pillow_available, "pillow_unavailable"),
            (not opencv_available, "opencv_unavailable"),
        )
        if condition
    )

    return {
        "architecture": architecture,
        "npu_available": npu_available,
        "npu_health_ok": npu_health_ok,
        "atc_available": atc_available,
        "acl_available": acl_available,
        "python_supported": python_supported,
        "ready_for_board_runtime": not blocking_reasons,
        "blocking_reasons": blocking_reasons,
        "probes": [_probe_payload(result) for result in probe_results],
    }
