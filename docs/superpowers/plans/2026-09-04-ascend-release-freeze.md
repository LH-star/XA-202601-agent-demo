# Ascend 310B4 Release Freeze Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Build a portable, read-only release package that verifies the board-side AUTO Pipeline runtime and five declared OM files without copying models into Git.

**Architecture:** tools.package_ascend_release_freeze receives declared board paths and hashes, validates tracked AUTO evidence, and writes a deterministic ZIP under ignored artifacts. The ZIP contains one JSON manifest plus one standalone Python verifier; that verifier checks the selected board environment, runtime directory, OM paths, and hashes without inference or mutation.

**Tech Stack:** Python 3.10+, standard library argparse/hashlib/json/pathlib/subprocess/zipfile, pytest.

---

### Task 1: Lock package behavior with tests

**Files:**
- Create: tests/test_ascend_release_freeze.py
- Test: tests/test_ascend_release_freeze.py

- [x] **Step 1: Define the fixed model fixture and test helpers**

~~~python
MODEL_FIXTURE = (
    ReleaseModel("sensor_v1", "/board/om/sensor_v1.om", "a" * 64, "sensor_v1@1.0.0"),
    ReleaseModel("scene_v1", "/board/om/scene_v1.om", "b" * 64, "scene_v1@1.0.0"),
    ReleaseModel("decision_v1", "/board/om/decision_v1.om", "c" * 64, "decision_v1@1.0.0"),
    ReleaseModel("det_ir_v1_inc_r2_round_1_candidate", "/board/om/det_ir.om", "d" * 64, "det_ir@candidate"),
    ReleaseModel("det_sar_v1_inc_r2_round_1_candidate", "/board/om/det_sar.om", "e" * 64, "det_sar@candidate"),
)
BAD_SHA_MODELS = MODEL_FIXTURE[:-1] + (ReleaseModel("det_sar_v1_inc_r2_round_1_candidate", "/board/om/det_sar.om", "bad", "det_sar@candidate"),)
DUPLICATE_ID_MODELS = MODEL_FIXTURE[:-1] + (ReleaseModel("sensor_v1", "/board/om/det_sar.om", "e" * 64, "det_sar@candidate"),)

def _run_verifier(directory: Path, manifest: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(directory / "verify_ascend_release.py"), "--manifest", str(manifest), *flags],
        check=False, capture_output=True, text=True,
    )
~~~

- [x] **Step 2: Write a successful package test**

~~~python
def test_package_contains_only_manifest_and_standalone_verifier(tmp_path: Path) -> None:
    from tools.package_ascend_release_freeze import build_release_package

    result = build_release_package(
        evidence_path=REPOSITORY_ROOT / "docs/metrics/ascend_auto_v7.json",
        output_dir=tmp_path / "release",
        runtime_dir="/root/xa-202601/app/formal_pipeline_v7/runtime_code",
        cann_root="/usr/local/Ascend/ascend-toolkit/7.0.RC1",
        models=MODEL_FIXTURE,
        source_revision="8b1a32e",
    )

    with zipfile.ZipFile(result.archive_path) as archive:
        assert archive.namelist() == ["ascend_release_v1.json", "verify_ascend_release.py"]
        assert not any(name.endswith((".om", ".onnx", ".pt", ".png", ".npy")) for name in archive.namelist())
        manifest = json.loads(archive.read("ascend_release_v1.json"))
    assert manifest["candidate_status"] == "unpromoted_pending_official_new_map50_and_krr"
    assert [item["model_id"] for item in manifest["models"]] == [
        "sensor_v1", "scene_v1", "decision_v1", "det_ir_v1_inc_r2_round_1_candidate",
        "det_sar_v1_inc_r2_round_1_candidate",
    ]
    assert result.sha256_path.read_text(encoding="ascii").startswith(result.sha256)
~~~

- [x] **Step 3: Write malformed-input tests**

~~~python
@pytest.mark.parametrize("models", [BAD_SHA_MODELS, DUPLICATE_ID_MODELS])
def test_package_rejects_invalid_model_declarations(tmp_path: Path, models: tuple[ReleaseModel, ...]) -> None:
    from tools.package_ascend_release_freeze import ReleasePackageError, build_release_package

    with pytest.raises(ReleasePackageError):
        build_release_package(
            evidence_path=REPOSITORY_ROOT / "docs/metrics/ascend_auto_v7.json",
            output_dir=tmp_path / "release",
            runtime_dir="/root/runtime",
            cann_root="/root/cann",
            models=models,
            source_revision="8b1a32e",
        )
~~~

- [x] **Step 4: Write standalone verifier tests using a synthetic board tree**

~~~python
def test_standalone_verifier_passes_and_reports_hash_mismatch(tmp_path: Path) -> None:
    from tools.package_ascend_release_freeze import build_release_package

    package = build_release_package(
        evidence_path=REPOSITORY_ROOT / "docs/metrics/ascend_auto_v7.json",
        output_dir=tmp_path / "package",
        runtime_dir="/board/runtime",
        cann_root="/board/cann",
        models=MODEL_FIXTURE,
        source_revision="8b1a32e",
    )
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(package.archive_path) as archive:
        archive.extractall(unpacked)
    manifest_path = unpacked / "ascend_release_v1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    board = tmp_path / "board"
    manifest["runtime_dir"] = str(board / "runtime")
    manifest["cann_root"] = str(board / "cann")
    (board / "runtime").mkdir(parents=True)
    (board / "cann").mkdir(parents=True)
    for index, model in enumerate(manifest["models"]):
        path = board / "om" / f"{index}.om"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = bytes([index]) * (index + 1)
        path.write_bytes(payload)
        model["path"] = str(path)
        model["sha256"] = hashlib.sha256(payload).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    passed = _run_verifier(unpacked, manifest_path, "--skip-environment")
    assert passed.returncode == 0
    assert json.loads(passed.stdout)["status"] == "pass"

    Path(manifest["models"][0]["path"]).write_bytes(b"changed")
    failed = _run_verifier(unpacked, manifest_path, "--skip-environment")
    assert failed.returncode == 2
    assert json.loads(failed.stdout)["models"][0]["status"] == "sha256_mismatch"
~~~

- [x] **Step 5: Run the new test module and confirm it fails because the module is absent**

Run: & ".\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_ascend_release_freeze.py

Expected: collection failure mentioning tools.package_ascend_release_freeze.

- [x] **Step 6: Commit the tests**

~~~powershell
git add tests/test_ascend_release_freeze.py
git commit -m "test: define Ascend release freeze contract"
~~~

### Task 2: Implement deterministic local packaging

**Files:**
- Create: tools/package_ascend_release_freeze.py
- Modify: deployment/README.md
- Test: tests/test_ascend_release_freeze.py

- [x] **Step 1: Add typed declarations and strict validation**

~~~python
@dataclass(frozen=True, slots=True)
class ReleaseModel:
    model_id: str
    path: str
    sha256: str
    version: str

def _sha256_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ReleasePackageError(f"{field} must be a lowercase SHA256 digest")
    return value
~~~

Require exactly five unique models in the frozen order, non-empty absolute POSIX board paths, an existing xa_ascend310b4_auto_v7 evidence file with status candidate_auto_pipeline_verified, and incremental_candidate_promoted=false.

- [x] **Step 2: Build a deterministic no-model archive**

~~~python
entries = {
    "ascend_release_v1.json": (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
    "verify_ascend_release.py": _VERIFIER_SOURCE.encode("utf-8"),
}
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for name in sorted(entries):
        info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        archive.writestr(info, entries[name])
~~~

Write a sibling SHA256 file in ASCII. Refuse a non-empty output directory unless --overwrite was supplied; with overwrite, replace only the three package outputs owned by this command.

- [x] **Step 3: Add CLI declarations for the current frozen board release**

Use repeated values in the form MODEL_ID|/absolute/board/path|sha256|version:

~~~powershell
python -m tools.package_ascend_release_freeze --evidence docs/metrics/ascend_auto_v7.json --runtime-dir /root/xa-202601/app/formal_pipeline_v7/runtime_code --cann-root /usr/local/Ascend/ascend-toolkit/7.0.RC1 --model 'sensor_v1|/root/xa-202601/om/sensor_v1.om|f29e7cdd5d88a6eea83143972c689aef5ae6b44b932a919dd63e87c7f18b31fa|sensor_v1@1.0.0' --output artifacts/deployment/ascend310b4/release_v1 --overwrite
~~~

The CLI prints strict JSON and returns 2 for expected declaration or filesystem failures.

- [x] **Step 4: Document only the operational command in the existing deployment README**

Add one short subsection after the full-path benchmark instructions. It must state that package creation is local and does not copy models; copying the ZIP to the board and running python verify_ascend_release.py --manifest ascend_release_v1.json is read-only; and a passing result does not promote the incremental candidate.

- [x] **Step 5: Run focused tests**

Run: & ".\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_ascend_release_freeze.py tests/test_ascend_runtime_bootstrap.py tests/test_incremental_candidate_deployment_package.py

Expected: all selected tests pass.

- [x] **Step 6: Commit packaging and documentation**

~~~powershell
git add tools/package_ascend_release_freeze.py deployment/README.md tests/test_ascend_release_freeze.py
git commit -m "feat: package Ascend release freeze verifier"
~~~

### Task 3: Implement and verify the standalone board checker

**Files:**
- Modify: tools/package_ascend_release_freeze.py
- Modify: tests/test_ascend_release_freeze.py
- Test: tests/test_ascend_release_freeze.py

- [x] **Step 1: Make the verifier write stable JSON reports**

The generated script accepts:

~~~text
python verify_ascend_release.py --manifest ascend_release_v1.json [--output report.json] [--skip-environment]
~~~

It hashes each declared model in chunks, checks runtime_dir exists, and produces this shape:

~~~json
{
  "schema_version": "xa_ascend_release_v1",
  "status": "pass",
  "environment": {"status": "pass", "checks": []},
  "runtime": {"path": "/root/xa-202601/app/formal_pipeline_v7/runtime_code", "status": "present"},
  "models": [{"model_id": "sensor_v1", "status": "matched"}]
}
~~~

When --skip-environment is set, report environment.status="skipped"; it must never report pass when a runtime or model check failed.

- [x] **Step 2: Implement default board environment checks**

The no-flag path checks platform.machine() == "aarch64", that the manifest CANN root directory exists, that npu-smi info returns success and includes both 310B4 and OK, and that the active interpreter imports acl. Record individual matched or failed checks without exposing credentials or environment variables.

- [x] **Step 3: Run the verifier test and package test**

Run: & ".\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_ascend_release_freeze.py

Expected: all tests pass, including matching and mismatched SHA256 subprocess cases.

- [x] **Step 4: Commit verifier completion**

~~~powershell
git add tools/package_ascend_release_freeze.py tests/test_ascend_release_freeze.py
git commit -m "feat: verify frozen Ascend board release"
~~~

### Task 4: Final regression and release evidence boundary

**Files:**
- Modify: tools/check_project_readiness.py
- Modify: docs/metrics/project_readiness_v1.json
- Modify: tests/test_project_readiness.py
- Test: tests/test_project_readiness.py

- [x] **Step 1: Add a readiness assertion that the tracked release packaging entry point exists**

Add tools/package_ascend_release_freeze.py to the ascend_auto_v7 gate required file list. Do not add the generated ZIP, board report, OM, ONNX, or weights as tracked prerequisites.

- [x] **Step 2: Regenerate the tracked readiness snapshot**

Run: & ".\\.venv\\Scripts\\python.exe" -m tools.check_project_readiness --repo-root . --output docs/metrics/project_readiness_v1.json

Expected: status remains ready_except_external_blockers, with ten internal passes and the same two external blockers.

- [x] **Step 3: Run full project verification**

Run: & ".\\.venv\\Scripts\\python.exe" -m pytest -q -p no:cacheprovider

Expected: all tests pass. If a test needs ignored local data, run tools.bootstrap_local_data only after verifying the local source dataset hashes; do not change the original dataset.

- [x] **Step 4: Commit final readiness wiring**

~~~powershell
git add tools/check_project_readiness.py docs/metrics/project_readiness_v1.json tests/test_project_readiness.py
git commit -m "test: require Ascend release freeze entry point"
~~~
