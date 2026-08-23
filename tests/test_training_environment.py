from __future__ import annotations

from types import SimpleNamespace

import pytest

from tools.check_training_environment import inspect_training_environment, main


def test_inspect_training_environment_reports_missing_training_dependency() -> None:
    def loader(module_name: str):
        if module_name == "ultralytics":
            raise ModuleNotFoundError("No module named 'ultralytics'", name="ultralytics")
        if module_name == "torch":
            return SimpleNamespace(__version__="2.5.1+cpu", cuda=SimpleNamespace(is_available=lambda: False))
        if module_name == "cv2":
            return SimpleNamespace(__version__="4.10.0")
        raise AssertionError(f"unexpected module probe: {module_name}")

    report = inspect_training_environment(
        module_loader=loader,
        package_distributions=lambda: {"cv2": ["opencv-python"]},
    )

    assert report["ok"] is False
    assert report["modules"]["torch"] == {
        "available": True,
        "version": "2.5.1+cpu",
    }
    assert report["modules"]["ultralytics"] == {
        "available": False,
        "error": "not_installed",
    }
    assert report["accelerator"] == {"cuda_available": False}


def test_inspect_training_environment_suppresses_dependency_import_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def loader(module_name: str):
        print(f"third-party output from {module_name}")
        if module_name == "torch":
            return SimpleNamespace(__version__="2.5.1+cpu", cuda=SimpleNamespace(is_available=lambda: False))
        return SimpleNamespace(__version__="1.0.0")

    report = inspect_training_environment(
        module_loader=loader,
        package_distributions=lambda: {"cv2": ["opencv-python"]},
    )

    assert report["ok"] is True
    assert capsys.readouterr().out == ""


def test_nested_module_not_found_is_reported_as_import_failure() -> None:
    def loader(module_name: str):
        if module_name == "ultralytics":
            raise ModuleNotFoundError("No module named 'torchvision'", name="torchvision")
        if module_name == "torch":
            return SimpleNamespace(__version__="2.5.1+cpu", cuda=SimpleNamespace(is_available=lambda: False))
        return SimpleNamespace(__version__="4.10.0")

    report = inspect_training_environment(
        module_loader=loader,
        package_distributions=lambda: {"cv2": ["opencv-python"]},
    )

    assert report["modules"]["ultralytics"] == {
        "available": False,
        "error": "missing_dependency",
        "missing_module": "torchvision",
    }


def test_conflicting_cv2_providers_fail_the_training_gate() -> None:
    def loader(module_name: str):
        if module_name == "torch":
            return SimpleNamespace(__version__="2.5.1+cpu", cuda=SimpleNamespace(is_available=lambda: False))
        return SimpleNamespace(__version__="1.0.0")

    report = inspect_training_environment(
        module_loader=loader,
        package_distributions=lambda: {
            "cv2": ["opencv-python", "opencv-python-headless"]
        },
    )

    assert report["ok"] is False
    assert report["modules"]["opencv"] == {
        "available": False,
        "error": "conflicting_cv2_providers",
        "providers": ["opencv-python", "opencv-python-headless"],
    }


def test_main_fails_by_default_when_training_dependencies_are_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "tools.check_training_environment.inspect_training_environment",
        lambda: {
            "ok": False,
            "python_version": "3.11.9",
            "accelerator": {"cuda_available": False},
            "modules": {
                "torch": {"available": True, "version": "2.5.1+cpu"},
                "ultralytics": {"available": False, "error": "not_installed"},
                "opencv": {"available": False, "error": "not_installed"},
            },
        },
    )

    exit_code = main([])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert '"ok": false' in captured.out
    assert '"status": "training_dependencies_missing"' in captured.out


def test_main_report_only_is_explicit_non_blocking_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "tools.check_training_environment.inspect_training_environment",
        lambda: {
            "ok": False,
            "python_version": "3.11.9",
            "accelerator": {"cuda_available": False},
            "modules": {"torch": {"available": False, "error": "not_installed"}},
        },
    )

    assert main(["--report-only"]) == 0
    assert '"ok": false' in capsys.readouterr().out


def test_main_require_cuda_fails_when_dependencies_are_available_on_cpu_only(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "tools.check_training_environment.inspect_training_environment",
        lambda: {
            "ok": True,
            "python_version": "3.11.9",
            "accelerator": {"cuda_available": False},
            "modules": {
                "torch": {"available": True, "version": "2.5.1+cpu"},
                "ultralytics": {"available": True, "version": "8.4.120"},
                "opencv": {"available": True, "version": "4.10.0"},
            },
        },
    )

    assert main(["--require-cuda"]) == 2
    output = capsys.readouterr().out
    assert '"status": "cuda_unavailable"' in output
    assert '"cuda_available": false' in output


def test_main_require_cuda_accepts_available_cuda(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "tools.check_training_environment.inspect_training_environment",
        lambda: {
            "ok": True,
            "python_version": "3.11.9",
            "accelerator": {"cuda_available": True},
            "modules": {
                "torch": {"available": True, "version": "2.5.1+cu124"},
                "ultralytics": {"available": True, "version": "8.4.120"},
                "opencv": {"available": True, "version": "4.10.0"},
            },
        },
    )

    assert main(["--require-cuda"]) == 0
    assert '"cuda_available": true' in capsys.readouterr().out
