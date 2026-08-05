# Issue #34 Competition Contract Alignment Implementation Plan

> **For Codex:** Execute this plan task-by-task with test-driven development. Keep all implementation inside the public contract and integration boundaries defined in the approved design.

**Goal:** Align KRR scoring semantics, add an auditable scene-description contract, and enforce a three-functional-model assembly gate without modifying teammates' model implementations.

**Architecture:** Extend Contracts v1 additively, keep `PipelineResult` unchanged, derive scene descriptions through a pure integration-layer function, and validate functional roles at `PipelineComponents` assembly time. JSON Schema, stable exports, serialization behavior, tests, and collaboration docs stay synchronized.

**Tech Stack:** Python 3.11+, frozen dataclasses, runtime-checkable Protocols, JSON Schema draft 2020-12, pytest.

---

## Task 1: Lock KRR scoring behavior with failing contract tests

**Files:**

- Modify: `tests/test_contracts_v1.py`
- Modify: `common/contracts_v1.py`
- Modify: `common/contracts.py`

1. Add tests proving `calculate_krr(0.8, 0.88)` returns approximately `1.1` and `IncrementalEvaluationResult.krr` accepts the value.
2. Add parameterized tests proving a zero denominator and non-finite inputs raise `ContractError` without producing NaN/Infinity.
3. Add a test proving a supplied `krr` inconsistent with `old_map_after / old_map_before` is rejected.
4. Run the new tests and confirm they fail for the expected missing function/current upper bound.
5. Implement `calculate_krr`, change `IncrementalEvaluationResult` validation to a positive denominator and unbounded finite KRR, and enforce formula consistency with documented floating-point tolerance.
6. Export `calculate_krr` from `common.contracts` and rerun the targeted tests until green.

## Task 2: Synchronize KRR JSON Schema and serialization

**Files:**

- Modify: `schemas/incremental_evaluation_result.schema.json`
- Modify: `tests/test_json_schemas.py`
- Modify: `tests/test_serialization_v1.py`

1. Add schema tests accepting `krr > 1` and rejecting `old_map_before == 0`.
2. Add serialization tests proving a KRR greater than 1 remains a standard finite JSON number.
3. Run the new tests and confirm the current schema fails them.
4. Change `old_map_before.minimum` to `exclusiveMinimum: 0` and remove `krr.maximum` while retaining `minimum: 0`.
5. Rerun the contract, schema, and serialization tests until green.

## Task 3: Add the auditable scene-description contract

**Files:**

- Modify: `common/contracts_v1.py`
- Modify: `common/contracts.py`
- Create: `pipeline/scene_description.py`
- Modify: `pipeline/__init__.py`
- Create: `schemas/scene_description_result.schema.json`
- Modify: `tests/test_contracts_v1.py`
- Modify: `tests/test_json_schemas.py`
- Modify: `tests/test_serialization_v1.py`
- Create: `tests/test_scene_description.py`

1. Add failing contract and schema inventory tests for `SceneDescriptionResult` and all audit fields from the approved design.
2. Add failing builder tests for deterministic content, fixed `weather == "unknown"`, warning order/de-duplication, and matching frame/trace identity.
3. Add a serialization test proving the result converts to strict JSON without losing enum/string/number semantics.
4. Run the new tests and confirm failure due to missing contract, schema, and builder.
5. Implement the frozen Contract with strict string, enum, score, warning, and fixed-weather validation.
6. Implement `build_scene_description(scene, quality)` using only the two structured inputs; reject identity mismatch and produce deterministic fixed-format text.
7. Add the Schema to the strict inventory, update stable exports, and rerun all affected tests until green.

## Task 4: Enforce the three-functional-model assembly gate

**Files:**

- Modify: `tests/test_pipeline_factory.py`
- Modify: `pipeline/factory.py`

1. Create lightweight test doubles that independently implement SceneAnalyzer, DecisionEngine, and Detector roles.
2. Add failing tests for missing/invalid Scene, missing/invalid Decision, and empty/invalid Detector roles.
3. Add a failing test showing two IR/SAR Detector instances do not compensate for a missing Decision model.
4. Add a failing test showing one object instance cannot be reused across functional roles.
5. Run the factory tests and confirm the new explicit gate behavior is absent.
6. Implement `validate_functional_model_assembly` with role-specific diagnostics, identity separation, and Detector-role counting independent of detector instance count.
7. Call the gate from `PipelineComponents.__post_init__` without changing the public Pipeline Protocol signatures, then rerun factory tests.

## Task 5: Update only the affected public/integration documentation

**Files:**

- Modify: `tests/test_collaboration_docs.py`
- Modify: `common/README.md`
- Modify: `pipeline/README.md`
- Modify: `docs/module_contracts.md`
- Modify: `docs/issue_backlog.md`

1. Add failing documentation assertions for KRR greater than 1, zero-denominator rejection, the three functional roles, IR/SAR Detector non-substitution, independent modalities, and `weather=unknown`.
2. Update the common and pipeline module migration sections with new APIs, errors, and owner actions.
3. Update module contracts and backlog status/acceptance wording without claiming that formal model weights, fusion, or Ascend deployment are complete.
4. Run `tests/test_collaboration_docs.py` and fix only documentation within the approved boundary.

## Task 6: Full verification, scope audit, and delivery commit

**Files:** All files changed by Tasks 1-5.

1. Run Issue #34's targeted suite using the repository's actual serialization filename:

   ```powershell
   & .\.venv\Scripts\python.exe -m pytest -q tests/test_contracts_v1.py tests/test_json_schemas.py tests/test_serialization_v1.py tests/test_pipeline_factory.py tests/test_scene_description.py tests/test_collaboration_docs.py
   ```

2. Run the full suite:

   ```powershell
   & .\.venv\Scripts\python.exe -m pytest -q
   ```

3. Run `git diff --check` and inspect `git diff --name-only origin/develop...HEAD` to confirm no teammate implementation directory was modified.
4. Review the final diff for public compatibility, error messages, schema parity, and accidental completion claims.
5. Commit the verified implementation with a message that includes `Closes #34`; do not push unless explicitly requested.
