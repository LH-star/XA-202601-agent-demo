# Ascend 310B4 Release Freeze Design

## Goal

Create a portable, read-only release manifest and board verifier for the
currently validated Ascend310B4 AUTO pipeline. The release record lets the
team prove that the board still contains the intended runtime and OM files
before a benchmark or final inference run.

## Scope and Boundaries

The release covers five OM resources: `sensor_v1`, `scene_v1`, `decision_v1`,
the Round 1 IR detector candidate, and the Round 1 SAR detector candidate. It
also records the expected Ascend SoC, CANN version, Python version, runtime
code directory, and the existing AUTO-pipeline evidence identifier.

The generated package contains only a JSON release manifest, a Python verifier,
and a SHA256 sidecar. It does not contain OM files, ONNX files, PT weights,
images, labels, result files, ACL logs, or device credentials. Generated
packages remain under ignored `artifacts/deployment/ascend310b4/`.

The candidate detectors remain unpromoted. Passing a release check confirms
file identity and deployment readiness only; it cannot establish official
New-mAP50, KRR, or hidden-test performance.

## Design

### Local package builder

`tools.package_ascend_release_freeze` reads the tracked
`docs/metrics/ascend_auto_v7.json` evidence and uses explicit command-line
arguments for each board-side path and SHA256. It validates that all five
SHA256 values are lowercase 64-character hex digests, that model identifiers
are unique, and that the output directory is empty unless `--overwrite` is
set.

It writes `ascend_release_v1.json`, `verify_ascend_release.py`, and
`ascend-release-freeze-v1.zip` with a `.sha256.txt` sidecar. The JSON records
schema version, source Git commit, candidate status, runtime path, environment
requirements, known benchmark context, and an ordered list of required files.
The builder itself never opens or copies a model file.

### Board verifier

The verifier accepts `--manifest` and, optionally, `--skip-environment` for
file-only recovery checks. In its default mode it checks:

1. `npu-smi` is available and reports a healthy Ascend310B4 device.
2. Python can import `acl` after the caller has sourced CANN `set_env.sh`.
3. Each required runtime directory or OM path exists.
4. Each OM SHA256 exactly matches the frozen digest.

It prints and optionally writes a JSON report. Any missing path, hash mismatch,
or environment mismatch makes the report `status=fail` and exits non-zero.
The verifier performs no ATC conversion, inference, model loading, deletion,
or mutation.

### Evidence relationship

The release manifest references `xa_ascend310b4_auto_v7`; it does not duplicate
board measurements. The previously tracked evidence remains the source for the
AUTO smoke routes and full-disk `9.76 FPS` technical result. A future promoted
model requires a new evidence record and a newly generated release package.

## Error Handling

The package builder rejects malformed SHA256 values, duplicate model IDs,
unsafe output overlap with the repository source tree, and attempts to package
unknown evidence schema versions. The board verifier reports every failed item
in stable machine-readable fields: `environment`, `runtime`, or `models`.
It does not silently substitute a base detector for a missing candidate.

## Testing

Unit tests will cover successful manifest/package generation, omission of model
payloads, malformed hash rejection, and verifier results for a synthetic
runtime tree with matching versus mismatched files. Existing readiness testing
will assert that the builder and verifier remain present as a release-control
tool, without treating a generated package as official score evidence.

## Acceptance Criteria

- A package can be generated without any OM or weight file on the local machine.
- The package contains only the verifier, manifest, and archive checksum.
- The board verifier passes only when all five declared board OM digests match.
- A missing file or changed digest yields a clear non-zero failure report.
- Candidate status remains `unpromoted` throughout the generated manifest.
