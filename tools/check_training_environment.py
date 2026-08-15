"""Report whether the local environment can run formal YOLO training."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import sys
from collections.abc import Callable, Sequence
from typing import Any


ModuleLoader = Callable[[str], Any]
_MODULES = {
    "torch": "torch",
    "ultralytics": "ultralytics",
    "opencv": "cv2",
}


def _probe_module(module_name: str, module_loader: ModuleLoader) -> tuple[dict[str, object], Any | None]:
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            module = module_loader(module_name)
    except ModuleNotFoundError:
        return {"available": False, "error": "not_installed"}, None
    except ImportError:
        return {"available": False, "error": "import_failed"}, None
    except Exception as exc:
        return {"available": False, "error": f"import_error:{type(exc).__name__}"}, None

    version = getattr(module, "__version__", "unknown")
    return {"available": True, "version": str(version)}, module


def inspect_training_environment(
    *,
    module_loader: ModuleLoader = importlib.import_module,
) -> dict[str, object]:
    """Return a JSON-safe report for the detection training dependencies."""

    modules: dict[str, dict[str, object]] = {}
    loaded: dict[str, Any | None] = {}
    for report_name, import_name in _MODULES.items():
        probe, module = _probe_module(import_name, module_loader)
        modules[report_name] = probe
        loaded[report_name] = module

    cuda_available = False
    torch_module = loaded["torch"]
    if torch_module is not None:
        try:
            cuda_available = bool(torch_module.cuda.is_available())
        except Exception:
            cuda_available = False

    return {
        "ok": all(bool(probe["available"]) for probe in modules.values()),
        "python_version": sys.version.split()[0],
        "accelerator": {"cuda_available": cuda_available},
        "modules": modules,
    }


def _missing_training_dependencies(report: dict[str, object]) -> list[str]:
    modules = report["modules"]
    assert isinstance(modules, dict)
    return [
        name
        for name, probe in modules.items()
        if isinstance(probe, dict) and probe.get("available") is False
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check XA-202601 YOLO training dependencies")
    parser.add_argument(
        "--require-training",
        action="store_true",
        help="exit 2 when torch, ultralytics, or OpenCV is unavailable",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = inspect_training_environment()
    if args.require_training and not report["ok"]:
        print(
            json.dumps(
                {
                    "ok": False,
                    "status": "training_dependencies_missing",
                    "missing": _missing_training_dependencies(report),
                    "environment": report,
                },
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 2

    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
