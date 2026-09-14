# Submission-Ready Pending Official Scoring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create a truthful final-submission state for C0 that is eligible to package before organizer hidden-ground-truth metrics exist.

**Architecture:** Acceptance validation distinguishes readiness to deliver artifacts from organizer-owned metric scoring. The final bundler copies this declared state into the package manifest and validates it on extraction. A C0 profile binds the board-verified OM hashes and the fixed official prediction roles.

**Tech Stack:** Python 3.10+, PyYAML, pytest, ZIP/SHA256 packaging.

---

### Task 1: Define and validate the new submission state

**Files:**
- Modify: `deployment/acceptance.py`
- Modify: `tests/test_competition_acceptance.py`

- [x] Add a failing test that requires `submission_ready_pending_official_scoring` to satisfy final submission validation, while keeping pending profiles invalid.
- [x] Run the focused test and verify it fails because the new state is unknown.
- [x] Extend status validation with the new state and retain `candidate_ready_for_final_freeze` compatibility.
- [x] Re-run the focused acceptance tests.

### Task 2: Preserve the truthful status in final bundles

**Files:**
- Modify: `tools/build_submission_bundle.py`
- Modify: `tests/test_final_submission_bundle.py`

- [x] Add a failing test that builds a final archive from a submission-ready-pending profile and asserts that the manifest carries `official_metrics_status: pending_organizer_scoring`.
- [x] Run the targeted test and verify it fails under the old final-freeze-only rule.
- [x] Update the builder and validator to accept either final-freeze or submission-ready-pending profiles, with explicit package metadata for each state.
- [x] Re-run the final bundle tests.

### Task 3: Add the C0 acceptance profile and finalization template

**Files:**
- Create: `configs/competition_acceptance_c0_50_submission.yaml`
- Create: `configs/final_submission_inputs.c0_50.template.json`
- Modify: `tests/test_competition_acceptance.py`

- [x] Add a failing test that loads the C0 profile and checks the verified C0 IR/SAR model hashes and three required result roles.
- [x] Run the targeted test and verify it fails because the profile does not exist.
- [x] Add the profile and a final-input template with paths to C0 evidence, preserving placeholders only for user-supplied identity and external materials.
- [x] Re-run the focused tests.

### Task 4: Verify and package the source changes

**Files:**
- Verify: `tests/test_competition_acceptance.py`
- Verify: `tests/test_final_submission_bundle.py`
- Verify: `tests/test_submission_bundle.py`

- [x] Run the focused test suites.
- [x] Run the full test suite in a clean worktree with a physical artifact copy.
- [x] Commit the implementation on the isolated branch.
