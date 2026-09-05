"""Run the validation-only detector optimization workflow."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys
from typing import Mapping, Sequence

import yaml

from detection.optimization import (
    DetectionOptimizationError,
    build_execution_plan,
    compare_candidates,
    load_optimization_matrix,
    train_candidate,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = Path("artifacts/experiments/detection_optimization_v1")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)

    plan = operations.add_parser("plan")
    plan.add_argument("--matrix", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--skip-dataset-check", action="store_true")
    plan.add_argument("--overwrite-artifacts", action="store_true")

    train = operations.add_parser("train")
    train.add_argument("--matrix", type=Path, required=True)
    train.add_argument("--candidate", required=True)
    train.add_argument("--device")
    train.add_argument("--batch", type=int)
    train.add_argument("--workers", type=int)

    compare = operations.add_parser("compare")
    compare.add_argument("--matrix", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--overwrite-artifacts", action="store_true")
    return parser


def _lstat_if_exists(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _is_link_or_reparse(metadata: object) -> bool:
    mode = metadata.st_mode  # type: ignore[attr-defined]
    if stat.S_ISLNK(mode):
        return True
    attributes = getattr(metadata, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(reparse_flag and attributes & reparse_flag)


def _require_directory(path: Path, name: str) -> os.stat_result:
    metadata = _lstat_if_exists(path)
    if metadata is None:
        try:
            path.mkdir()
        except FileExistsError:
            pass
        metadata = _lstat_if_exists(path)
    if metadata is None:
        raise OSError(f"cannot create {name}: {path}")
    if _is_link_or_reparse(metadata):
        raise DetectionOptimizationError(
            f"output path must not contain a link or reparse point: {path}"
        )
    if not stat.S_ISDIR(metadata.st_mode):
        raise DetectionOptimizationError(f"output parent is not a directory: {path}")
    return metadata


def _absolute_output_path(requested: Path) -> tuple[Path, Path]:
    repository = Path(os.path.abspath(REPOSITORY_ROOT))
    report_root = repository / REPORT_ROOT
    candidate = requested if requested.is_absolute() else repository / requested
    output = Path(os.path.abspath(candidate))
    try:
        relative = output.relative_to(report_root)
    except ValueError as exc:
        raise DetectionOptimizationError(
            f"output must be a JSON report strictly below {REPORT_ROOT.as_posix()}/"
        ) from exc
    if not relative.parts or output.suffix != ".json":
        raise DetectionOptimizationError(
            f"output must be a JSON report strictly below {REPORT_ROOT.as_posix()}/"
        )
    return output, report_root


def _ensure_safe_parent(output: Path, report_root: Path) -> None:
    repository = Path(os.path.abspath(REPOSITORY_ROOT))
    repository_metadata = _lstat_if_exists(repository)
    if repository_metadata is None:
        raise DetectionOptimizationError(
            f"repository root is not a directory: {repository}"
        )
    if _is_link_or_reparse(repository_metadata):
        raise DetectionOptimizationError(
            f"repository root must not be a link or reparse point: {repository}"
        )
    if not stat.S_ISDIR(repository_metadata.st_mode):
        raise DetectionOptimizationError(
            f"repository root is not a directory: {repository}"
        )

    current = repository
    for part in REPORT_ROOT.parts:
        current = current / part
        _require_directory(current, "fixed report root")

    relative_parent = output.parent.relative_to(report_root)
    for part in relative_parent.parts:
        current = current / part
        _require_directory(current, "output parent")

    resolved_report_root = report_root.resolve(strict=True)
    resolved_parent = output.parent.resolve(strict=True)
    if resolved_parent != resolved_report_root and not resolved_parent.is_relative_to(
        resolved_report_root
    ):
        raise DetectionOptimizationError(
            f"output parent escapes {REPORT_ROOT.as_posix()}/"
        )


def _same_file(metadata: os.stat_result, current: os.stat_result) -> bool:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
    ) == (
        current.st_dev,
        current.st_ino,
        current.st_mode,
    )


def _directory_chain(output: Path, report_root: Path) -> tuple[Path, ...]:
    repository = Path(os.path.abspath(REPOSITORY_ROOT))
    paths = [repository]
    current = repository
    for part in REPORT_ROOT.parts:
        current = current / part
        paths.append(current)
    for part in output.parent.relative_to(report_root).parts:
        current = current / part
        paths.append(current)
    return tuple(paths)


def _open_windows_directory(path: Path) -> int:
    import ctypes
    from ctypes import wintypes

    create_file = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create_file.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create_file.restype = wintypes.HANDLE
    handle = create_file(
        str(path),
        0x80000000,
        0x00000001 | 0x00000002 | 0x00000004,
        None,
        3,
        0x02000000 | 0x00200000,
        None,
    )
    invalid = ctypes.c_void_p(-1).value
    if handle == invalid:
        raise ctypes.WinError(ctypes.get_last_error())
    return int(handle)


def _open_windows_entry(path: Path) -> int:
    import ctypes
    from ctypes import wintypes

    create_file = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create_file.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create_file.restype = wintypes.HANDLE
    handle = create_file(
        str(path),
        0x00010000 | 0x80000000,
        0x00000001 | 0x00000002 | 0x00000004,
        None,
        3,
        0x00200000,
        None,
    )
    invalid = ctypes.c_void_p(-1).value
    if handle == invalid:
        raise ctypes.WinError(ctypes.get_last_error())
    return int(handle)


def _raise_windows_status(status: int) -> None:
    if status == 0:
        return
    import ctypes
    from ctypes import wintypes

    convert = ctypes.WinDLL("ntdll").RtlNtStatusToDosError
    convert.argtypes = (wintypes.LONG,)
    convert.restype = wintypes.ULONG
    raise ctypes.WinError(convert(status))


def _rename_windows_entry(handle: int, parent_handle: int, target: str) -> None:
    import ctypes
    from ctypes import wintypes

    class IoStatusBlock(ctypes.Structure):
        _fields_ = [
            ("status", ctypes.c_void_p),
            ("information", ctypes.c_size_t),
        ]

    class FileRenameInformation(ctypes.Structure):
        _fields_ = [
            ("replace_if_exists", ctypes.c_ubyte),
            ("root_directory", wintypes.HANDLE),
            ("file_name_length", wintypes.DWORD),
            ("file_name", wintypes.WCHAR * 1),
        ]

    encoded = target.encode("utf-16-le")
    size = max(
        ctypes.sizeof(FileRenameInformation),
        FileRenameInformation.file_name.offset + len(encoded),
    )
    buffer = ctypes.create_string_buffer(size)
    information = ctypes.cast(
        buffer,
        ctypes.POINTER(FileRenameInformation),
    ).contents
    information.replace_if_exists = 1
    information.root_directory = parent_handle
    information.file_name_length = len(encoded)
    ctypes.memmove(
        ctypes.addressof(buffer) + FileRenameInformation.file_name.offset,
        encoded,
        len(encoded),
    )
    io_status = IoStatusBlock()
    rename = ctypes.WinDLL("ntdll").NtSetInformationFile
    rename.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(IoStatusBlock),
        ctypes.c_void_p,
        wintypes.ULONG,
        ctypes.c_int,
    )
    rename.restype = wintypes.LONG
    _raise_windows_status(
        rename(handle, ctypes.byref(io_status), buffer, size, 10)
    )


def _delete_windows_entry(handle: int) -> None:
    import ctypes
    from ctypes import wintypes

    class IoStatusBlock(ctypes.Structure):
        _fields_ = [
            ("status", ctypes.c_void_p),
            ("information", ctypes.c_size_t),
        ]

    class FileDispositionInformation(ctypes.Structure):
        _fields_ = [("delete_file", ctypes.c_ubyte)]

    io_status = IoStatusBlock()
    information = FileDispositionInformation(1)
    dispose = ctypes.WinDLL("ntdll").NtSetInformationFile
    dispose.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(IoStatusBlock),
        ctypes.c_void_p,
        wintypes.ULONG,
        ctypes.c_int,
    )
    dispose.restype = wintypes.LONG
    _raise_windows_status(
        dispose(
            handle,
            ctypes.byref(io_status),
            ctypes.byref(information),
            ctypes.sizeof(information),
            13,
        )
    )


def _read_windows_entry(handle: int) -> str:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_size = kernel32.GetFileSizeEx
    get_size.argtypes = (wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong))
    get_size.restype = wintypes.BOOL
    size = ctypes.c_longlong()
    if not get_size(handle, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())

    set_pointer = kernel32.SetFilePointerEx
    set_pointer.argtypes = (
        wintypes.HANDLE,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_longlong),
        wintypes.DWORD,
    )
    set_pointer.restype = wintypes.BOOL
    if not set_pointer(handle, 0, None, 0):
        raise ctypes.WinError(ctypes.get_last_error())

    buffer = ctypes.create_string_buffer(size.value)
    read = wintypes.DWORD()
    read_file = kernel32.ReadFile
    read_file.argtypes = (
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    )
    read_file.restype = wintypes.BOOL
    if not read_file(handle, buffer, size.value, ctypes.byref(read), None):
        raise ctypes.WinError(ctypes.get_last_error())
    if read.value != size.value:
        raise OSError("short read while verifying promoted report")
    return buffer.raw.decode("utf-8")


def _close_windows_handle(handle: int) -> None:
    import ctypes
    from ctypes import wintypes

    close_handle = ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL
    if not close_handle(handle):
        raise ctypes.WinError(ctypes.get_last_error())


class _ParentGuard:
    """Keep report parents stable and anchor entry operations to the final parent."""

    def __init__(self, output: Path, report_root: Path) -> None:
        self.output = output
        self.report_root = report_root
        self.paths = _directory_chain(output, report_root)
        self.identities: list[os.stat_result] = []
        self.descriptors: list[int] = []
        self.handles: list[int] = []
        self.entry_handles: list[int] = []

    @property
    def parent_descriptor(self) -> int | None:
        return self.descriptors[-1] if self.descriptors else None

    def __enter__(self) -> "_ParentGuard":
        try:
            if os.name == "nt":
                self._acquire_windows()
            else:
                self._acquire_posix()
            self.verify()
            return self
        except BaseException:
            self._close()
            raise

    def __exit__(
        self,
        _exc_type: object,
        _exc: object,
        _traceback: object,
    ) -> None:
        self._close()

    def _acquire_windows(self) -> None:
        for path in self.paths:
            before = _lstat_if_exists(path)
            if before is None or _is_link_or_reparse(before) or not stat.S_ISDIR(
                before.st_mode
            ):
                raise DetectionOptimizationError(
                    f"report parent is not a safe directory: {path}"
                )
            handle = _open_windows_directory(path)
            self.handles.append(handle)
            current = _lstat_if_exists(path)
            if current is None or not _same_file(before, current):
                raise DetectionOptimizationError(
                    f"report parent changed while acquiring identity: {path}"
                )
            self.identities.append(current)

    def _acquire_posix(self) -> None:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        previous: int | None = None
        for path in self.paths:
            before = _lstat_if_exists(path)
            if before is None or _is_link_or_reparse(before) or not stat.S_ISDIR(
                before.st_mode
            ):
                raise DetectionOptimizationError(
                    f"report parent is not a safe directory: {path}"
                )
            descriptor = (
                os.open(path, flags)
                if previous is None
                else os.open(path.name, flags, dir_fd=previous)
            )
            self.descriptors.append(descriptor)
            opened = os.fstat(descriptor)
            current = _lstat_if_exists(path)
            if (
                current is None
                or not _same_file(before, current)
                or not _same_file(current, opened)
            ):
                raise DetectionOptimizationError(
                    f"report parent changed while acquiring identity: {path}"
                )
            self.identities.append(current)
            previous = descriptor

    def _close(self) -> None:
        failures: list[OSError] = []
        while self.entry_handles:
            try:
                _close_windows_handle(self.entry_handles.pop())
            except OSError as exc:
                failures.append(exc)
        while self.descriptors:
            try:
                os.close(self.descriptors.pop())
            except OSError as exc:
                failures.append(exc)
        while self.handles:
            try:
                _close_windows_handle(self.handles.pop())
            except OSError as exc:
                failures.append(exc)
        if failures:
            raise failures[0]

    def verify(self) -> None:
        for path, identity in zip(self.paths, self.identities, strict=True):
            current = _lstat_if_exists(path)
            if (
                current is None
                or _is_link_or_reparse(current)
                or not stat.S_ISDIR(current.st_mode)
                or not _same_file(identity, current)
            ):
                raise DetectionOptimizationError(
                    f"report parent identity changed: {path}"
                )
        resolved_root = self.report_root.resolve(strict=True)
        resolved_parent = self.output.parent.resolve(strict=True)
        if resolved_parent != resolved_root and not resolved_parent.is_relative_to(
            resolved_root
        ):
            raise DetectionOptimizationError("report parent escaped its approved root")

    def stat(self, name: str) -> os.stat_result | None:
        descriptor = self.parent_descriptor
        if descriptor is None:
            return _lstat_if_exists(self.output.parent / name)
        try:
            return os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return None

    def open_new(self, name: str) -> int:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        descriptor = self.parent_descriptor
        if descriptor is None:
            return os.open(self.output.parent / name, flags, 0o600)
        return os.open(name, flags, 0o600, dir_fd=descriptor)

    def open_for_update(self, name: str) -> int | None:
        if self.parent_descriptor is not None:
            return None
        self.verify()
        handle = _open_windows_entry(self.output.parent / name)
        self.entry_handles.append(handle)
        try:
            self.verify()
        except BaseException:
            self.entry_handles.remove(handle)
            _close_windows_handle(handle)
            raise
        return handle

    def close_entry(self, handle: int) -> None:
        self.entry_handles.remove(handle)
        _close_windows_handle(handle)

    def read_text(self, name: str, handle: int | None = None) -> str:
        descriptor = self.parent_descriptor
        if descriptor is None:
            if handle is not None:
                return _read_windows_entry(handle)
            return (self.output.parent / name).read_text(encoding="utf-8")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        file_descriptor = os.open(name, flags, dir_fd=descriptor)
        with os.fdopen(file_descriptor, mode="r", encoding="utf-8") as stream:
            return stream.read()

    def replace(self, source: str, target: str, source_handle: int | None) -> None:
        descriptor = self.parent_descriptor
        if descriptor is None:
            if source_handle is None:
                raise DetectionOptimizationError(
                    "Windows report replacement requires an anchored source handle"
                )
            _rename_windows_entry(source_handle, self.handles[-1], target)
            return
        os.replace(
            source,
            target,
            src_dir_fd=descriptor,
            dst_dir_fd=descriptor,
        )

    def unlink(self, name: str, handle: int | None = None) -> None:
        descriptor = self.parent_descriptor
        if descriptor is None and handle is not None:
            _delete_windows_entry(handle)
            return
        try:
            if descriptor is None:
                (self.output.parent / name).unlink()
            else:
                os.unlink(name, dir_fd=descriptor)
        except FileNotFoundError:
            pass


def _replace_entry(
    guard: _ParentGuard,
    source: str,
    target: str,
    source_handle: int | None,
) -> None:
    guard.replace(source, target, source_handle)


def _prepare_output(
    requested: Path,
    *,
    overwrite: bool,
) -> tuple[Path, Path, os.stat_result | None]:
    output, report_root = _absolute_output_path(requested)
    _ensure_safe_parent(output, report_root)
    metadata = _lstat_if_exists(output)
    if metadata is not None:
        if _is_link_or_reparse(metadata) or not stat.S_ISREG(metadata.st_mode):
            raise DetectionOptimizationError(
                f"output must be a regular non-link report file: {output}"
            )
        if not overwrite:
            raise DetectionOptimizationError(
                f"refusing existing report without --overwrite-artifacts: {output}"
            )
    return output, report_root, metadata


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-standard JSON constant: {value}")


def _serialize_json(payload: Mapping[str, object], *, indent: int | None) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
        separators=(",", ":") if indent is None else None,
    ) + "\n"


def _verify_promoted_report(
    guard: _ParentGuard,
    output: Path,
    payload: Mapping[str, object],
    handle: int | None,
) -> None:
    guard.verify()
    promoted = guard.stat(output.name)
    if promoted is None or _is_link_or_reparse(promoted) or not stat.S_ISREG(
        promoted.st_mode
    ):
        raise DetectionOptimizationError(
            f"atomic promotion did not create a regular report: {output}"
        )
    promoted_report = json.loads(
        guard.read_text(output.name, handle),
        object_pairs_hook=_strict_object,
        parse_constant=_reject_constant,
    )
    if promoted_report != payload:
        raise DetectionOptimizationError(
            "promoted report does not match the operation result"
        )


def _write_report(
    output: Path,
    report_root: Path,
    original: os.stat_result | None,
    payload: Mapping[str, object],
) -> None:
    serialized = _serialize_json(payload, indent=2)
    nonce = secrets.token_hex(16)
    temporary = f".{output.name}.{nonce}.tmp"
    backup = f".{output.name}.{nonce}.bak" if original is not None else None
    old_staged = False
    promotion_attempted = False
    temporary_handle: int | None = None
    original_handle: int | None = None

    with _ParentGuard(output, report_root) as guard:
        try:
            descriptor = guard.open_new(temporary)
            with os.fdopen(descriptor, mode="w", encoding="utf-8") as stream:
                stream.write(serialized)
                stream.flush()
                os.fsync(stream.fileno())

            read_back = json.loads(
                guard.read_text(temporary),
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
            if read_back != payload:
                raise DetectionOptimizationError(
                    "temporary report does not match the operation result"
                )

            temporary_handle = guard.open_for_update(temporary)
            guard.verify()
            current = guard.stat(output.name)
            if original is None:
                if current is not None:
                    raise DetectionOptimizationError(
                        f"output appeared before atomic promotion: {output}"
                    )
            elif current is None or not _same_file(original, current):
                raise DetectionOptimizationError(
                    f"existing report changed before atomic promotion: {output}"
                )
            if current is not None and (
                _is_link_or_reparse(current) or not stat.S_ISREG(current.st_mode)
            ):
                raise DetectionOptimizationError(
                    f"output is no longer a regular non-link report file: {output}"
                )

            if backup is not None:
                original_handle = guard.open_for_update(output.name)
                _replace_entry(guard, output.name, backup, original_handle)
                old_staged = True
            promotion_attempted = True
            _replace_entry(guard, temporary, output.name, temporary_handle)
            temporary = ""

            _verify_promoted_report(guard, output, payload, temporary_handle)
            if backup is not None:
                guard.unlink(backup, original_handle)
                old_staged = False
        except BaseException as original_error:
            rollback_error: BaseException | None = None
            try:
                if old_staged and backup is not None:
                    if promotion_attempted:
                        guard.unlink(output.name, temporary_handle)
                        if temporary_handle is not None:
                            guard.close_entry(temporary_handle)
                            temporary_handle = None
                            temporary = ""
                    _replace_entry(guard, backup, output.name, original_handle)
                    old_staged = False
                elif promotion_attempted:
                    guard.unlink(output.name, temporary_handle)
            except BaseException as exc:
                rollback_error = exc
            if rollback_error is not None:
                raise DetectionOptimizationError(
                    f"report publication failed: {original_error}; "
                    f"rollback failed: {rollback_error}"
                ) from original_error
            raise
        finally:
            if temporary:
                guard.unlink(temporary, temporary_handle)


def _display_path(value: object) -> str:
    path = Path(value)  # type: ignore[arg-type]
    repository = Path(os.path.abspath(REPOSITORY_ROOT))
    absolute = path if path.is_absolute() else repository / path
    absolute = Path(os.path.abspath(absolute))
    try:
        return absolute.relative_to(repository).as_posix()
    except ValueError:
        name = path.name
        return f"<external-path>/{name}" if name else "<external-path>"


def _replace_path_variant(message: str, variant: str, replacement: str) -> str:
    if not variant:
        return message
    return re.sub(re.escape(variant), lambda _match: replacement, message, flags=re.I)


def _input_path_variants(path: Path) -> set[str]:
    repository = Path(os.path.abspath(REPOSITORY_ROOT))
    absolute = path if path.is_absolute() else repository / path
    absolute = Path(os.path.abspath(absolute))
    return {
        str(path),
        path.as_posix(),
        str(absolute),
        absolute.as_posix(),
    }


_WINDOWS_ABSOLUTE_PATH = re.compile(
    r"(?<![A-Za-z0-9_.:/<>-])[A-Za-z]:/(?:[^\s\"'<>]+)"
)
_UNC_ABSOLUTE_PATH = re.compile(
    r"(?<![A-Za-z0-9_.:/<>-])//(?:[^\s\"'<>]+)"
)
_POSIX_ABSOLUTE_PATH = re.compile(
    r"(?<![A-Za-z0-9_.:/<>-])/(?![/.])(?:[^\s\"'<>]+)"
)


def _sanitize_arbitrary_absolute_paths(message: str) -> str:
    for pattern in (
        _WINDOWS_ABSOLUTE_PATH,
        _UNC_ABSOLUTE_PATH,
        _POSIX_ABSOLUTE_PATH,
    ):
        message = pattern.sub("<external-path>", message)
    return message


def _sanitize_error(exc: BaseException, args: argparse.Namespace) -> str:
    message = str(exc)
    repository = Path(os.path.abspath(REPOSITORY_ROOT))
    for variant in sorted(
        {str(repository), repository.as_posix()},
        key=len,
        reverse=True,
    ):
        message = _replace_path_variant(message, variant, ".")

    for name in ("matrix", "output"):
        value = getattr(args, name, None)
        if value is None:
            continue
        path = Path(value)
        replacement = _display_path(path)
        if not replacement.startswith("<external-path>"):
            continue
        for variant in sorted(_input_path_variants(path), key=len, reverse=True):
            message = _replace_path_variant(message, variant, replacement)
    message = message.replace("\\", "/")
    return _sanitize_arbitrary_absolute_paths(message)


def _run(args: argparse.Namespace) -> dict[str, object]:
    matrix = load_optimization_matrix(args.matrix)
    if args.operation == "plan":
        output, report_root, original = _prepare_output(
            args.output,
            overwrite=args.overwrite_artifacts,
        )
        with redirect_stdout(sys.stderr):
            summary = build_execution_plan(
                matrix,
                require_datasets=not args.skip_dataset_check,
            )
        _write_report(output, report_root, original, summary)
        return {
            "ok": True,
            "operation": "plan",
            "output": _display_path(output),
            "summary": summary,
        }
    if args.operation == "train":
        with redirect_stdout(sys.stderr):
            result = train_candidate(
                matrix,
                args.candidate,
                device=args.device,
                batch=args.batch,
                workers=args.workers,
            )
        effective_execution = result.report["optimization"]["effective_execution"]
        return {
            "ok": True,
            "operation": "train",
            "candidate_id": args.candidate,
            "weight_path": _display_path(result.weight_path),
            "metrics_path": _display_path(result.metrics_path),
            "selection_split": "val",
            "test_used": False,
            "effective_execution": effective_execution,
        }
    output, report_root, original = _prepare_output(
        args.output,
        overwrite=args.overwrite_artifacts,
    )
    with redirect_stdout(sys.stderr):
        summary = compare_candidates(matrix)
    _write_report(output, report_root, original, summary)
    return {
        "ok": True,
        "operation": "compare",
        "output": _display_path(output),
        "summary": summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run one optimization operation and emit exactly one JSON result object."""
    args = _parser().parse_args(argv)
    try:
        result = _run(args)
        output = _serialize_json(result, indent=None)
    except (
        DetectionOptimizationError,
        OSError,
        UnicodeError,
        yaml.YAMLError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        output = _serialize_json(
            {
                "ok": False,
                "operation": args.operation,
                "error": _sanitize_error(exc, args),
            },
            indent=None,
        )
        sys.stdout.write(output)
        return 2
    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
