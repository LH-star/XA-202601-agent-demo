"""Report whether the local environment can run formal YOLO training."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import sys
from collections.abc import Callable, Sequence
from importlib.metadata import packages_distributions
from typing import Any


ModuleLoader = Callable[[str], Any]
PackageDistributions = Callable[[], dict[str, list[str]]]
_MODULES = {
    "torch": "torch",
    "ultralytics": "ultralytics",
    "opencv": "cv2",
}


def _probe_module(module_name: str, module_loader: ModuleLoader) -> tuple[dict[str, object], Any | None]:
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            module = module_loader(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            return {"available": False, "error": "not_installed"}, None
        return {
            "available": False,
            "error": "missing_dependency",
            "missing_module": exc.name or "unknown",
        }, None
    except ImportError:
        return {"available": False, "error": "import_failed"}, None
    except Exception as exc:
        return {"available": False, "error": f"import_error:{type(exc).__name__}"}, None

    version = getattr(module, "__version__", "unknown")
    return {"available": True, "version": str(version)}, module


def _validate_cv2_provider(
    probe: dict[str, object], package_distributions: PackageDistributions
) -> dict[str, object]:
    """Reject environments where two distributions claim the same cv2 package."""
    if probe.get("available") is not True:
        return probe
    try:
        providers = sorted(
            {
                provider
                for provider in package_distributions().get("cv2", [])
                if provider.startswith("opencv-")
            }
        )
    except Exception as exc:
        return {
            "available": False,
            "error": f"provider_metadata_error:{type(exc).__name__}",
        }
    if len(providers) > 1:
        return {
            "available": False,
            "error": "conflicting_cv2_providers",
            "providers": providers,
        }
    return probe


def inspect_training_environment(
    *,
    module_loader: ModuleLoader = importlib.import_module,
    package_distributions: PackageDistributions = packages_distributions,
) -> dict[str, object]:
    """Return a JSON-safe report for the detection training dependencies."""

    modules: dict[str, dict[str, object]] = {}
    loaded: dict[str, Any | None] = {}
    for report_name, import_name in _MODULES.items():
        probe, module = _probe_module(import_name, module_loader)
        modules[report_name] = probe
        loaded[report_name] = module

    modules["opencv"] = _validate_cv2_provider(
        modules["opencv"], package_distributions
    )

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
        help="legacy alias; the default already exits 2 when training is unavailable",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="emit the diagnostic report without failing on unavailable dependencies",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="exit 2 unless a CUDA accelerator is available",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = inspect_training_environment()
    cuda_available = bool(report["accelerator"]["cuda_available"])
    if not args.report_only and (not report["ok"] or (args.require_cuda and not cuda_available)):
        status = "training_dependencies_missing" if not report["ok"] else "cuda_unavailable"
        print(
            json.dumps(
                {
                    "ok": False,
                    "status": status,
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
