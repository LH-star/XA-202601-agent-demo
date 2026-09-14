# Incremental Dual-Detector Rescue Design

## Context

The recovered official-test run is structurally valid: the three prediction directories contain exactly 240, 240, and 270 flat YOLO-confidence files, every filename matches one official image, and every non-empty row is syntactically valid. All three board reports are full-input, competition-FPS-eligible Ascend 310B4 runs at approximately 10.15-10.49 FPS.

The score-sprint incremental detector is not a viable final scoring candidate by itself. On the 240-image base test it emits 728 detections, but every emitted class is 4 or 5. It emits no old classes 0-3. This matches the earlier R1 diagnostic and the R2 validation evidence where `old_class_proxy_map50` was zero. PR #91 corrected the training implementation after these weights were produced; it did not retrain or replace the frozen score-sprint weights.

The current board archive remains an immutable technical fallback. This rescue work must never overwrite its prediction directories, reports, archive, or SHA256 evidence.

## Goals

- Produce one fixed post-increment system that can emit old classes 0-3 and new classes 4-5 for every anonymous IR/SAR image.
- Reuse the seven OM files already compiled and verified on Ascend 310B4.
- Preserve the existing pre-increment base-model path for the first official prediction set.
- Run the same post-increment fusion system, model identities, thresholds, and preprocessing for both post-increment prediction sets.
- Measure the fused system with the same full disk-to-result timing boundary used by the current official workflow.
- Keep corrected PR #91 GPU retraining as an independent candidate path. Official test images and predictions must not enter training, validation, early stopping, threshold selection, or candidate ranking.

## Non-Goals

- Do not modify, reconvert, or relabel any OM file.
- Do not infer IR/SAR or scene information from official filenames.
- Do not invent official mAP50, New-mAP50, or KRR without ground-truth labels and the organizer evaluator.
- Do not tune confidence or NMS thresholds against the unlabeled official test outputs.
- Do not replace the existing fallback archive until the fused path passes its own board acceptance.

## Considered Approaches

### Submit the current single-candidate system

This has the lowest operational risk and retains about 10.45 combined post-increment FPS, but the absence of every old class makes a zero KRR score likely. It remains the rollback package, not the preferred final system.

### Retrain only

PR #91 now preserves all legal R2 labels and supplies old-class output distillation. A corrected six-class detector is the cleanest long-term solution, but GPU training, export, ATC conversion, semantic parity, board inference, and full official reruns may not finish before the submission deadline. Retraining proceeds in parallel and may replace the fusion path only after evidence is complete.

### Fixed class-partition fusion

This is the selected rescue path. For each resolved sensor, the existing optimized four-class base detector supplies classes 0-3 and the existing six-class incremental detector supplies classes 4-5. The two outputs are filtered, merged, deterministically ordered, and class-aware NMS is applied. It requires no new weights and directly addresses the observed failure while remaining one fixed intelligent-agent system for all post-increment metrics.

## Architecture

### Detection Component

Add a focused detector implementing the existing `Detector` protocol. It owns two child detectors:

- `old_detector`: the verified four-class optimized base detector for the resolved sensor;
- `new_detector`: the verified six-class score-sprint detector for the same sensor.

For one `DetectionRequest`, the component runs both children on the same preprocessed `ImageInput`. It verifies matching frame ID, trace ID, and `xyxy_pixels` coordinates. It accepts only labels 0-3 from `old_detector` and labels 4-5 from `new_detector`. Any out-of-partition result is discarded and counted in a stable warning rather than silently reassigned.

The accepted boxes are concatenated and passed through the existing deterministic class-aware NMS implementation using the request's frozen `nms_threshold`. Results are sorted by descending confidence with stable source/index tie-breaking. The returned `DetectionResult` uses a composite model version that names both child versions, records wall-clock time for both inferences plus fusion, and carries a stable `class_partition_fusion` warning.

The component closes both children exactly once. A recoverable failure in either child fails the fused detector; it must not produce a partial old-only or new-only result that could masquerade as a complete post-increment prediction.

### Ascend Assembly

The base state continues to build one lazy detector per sensor. The fused post-increment state builds two lazy detectors per sensor and wraps them in the class-partition detector. All sessions share the existing `AscendRuntime`; lazy loading and route warmup load only the required IR and SAR paths before formal timing.

The command surface gains explicit old-detector model paths and versions for the fused state. They are not inferred from filenames or hidden global state. Direct non-fused commands remain backward compatible.

### Acceptance Profile

Introduce a new immutable acceptance profile derived from v3. Its base state is unchanged. Its incremental state declares:

- fusion mode `class_partition_v1`;
- old classes `[0, 1, 2, 3]` and new classes `[4, 5]`;
- the base state as the source of old-detector identities;
- the existing score-sprint detectors as new-detector identities.

Runtime acceptance requires seven model bindings for the fused state: sensor, scene, decision, old IR, old SAR, new IR, and new SAR. Every path, version, and SHA256 must match the profile before an OM is loaded. The generated acceptance manifest records the composite system identity and remains `candidate_pending_official_metrics` until organizer scores exist.

### Board Workflow

A new rescue runner leaves `run_fallback.sh` unchanged. It creates a fresh result root and generates:

1. base detector on the 240-image base test;
2. fused post-increment detector on the same 240-image base test;
3. the identical fused post-increment detector on the 270-image incremental test.

Each output remains a flat official directory containing one six-column TXT per image, including empty files. Each run writes a JSON report with model identities, input inventory, elapsed time, FPS, and acceptance evidence. The second and third reports must have identical model-version lists and profile hashes.

## Validation

Unit and integration tests must prove:

- old and new class partitions are enforced;
- identity and coordinate mismatches fail closed;
- deterministic ordering and class-aware NMS are preserved;
- child failures never create partial predictions;
- closing is idempotent;
- base-state CLI behavior is unchanged;
- fused acceptance rejects missing, swapped, mutated, or wrong-version models;
- package contents include the new runtime path but no new OM bytes.

Board acceptance requires:

- output counts of 240, 240, and 270 with exact image/prediction stem equality;
- valid six-column YOLO-confidence rows and class range 0-5;
- at least one old-class output in the fused base-test result and at least one new-class output in the fused incremental-test result;
- identical fused model identities for the second and third runs;
- `full_input_pass=true` and `competition_fps_eligible=true` for all three runs;
- a newly measured fused full-pipeline FPS, without reusing the faster single-candidate FPS claim.

Old-class presence is a safety gate, not a KRR claim. Official New-mAP50 and KRR remain pending organizer evaluation.

## GPU Retraining Track

The GPU machine must start from commit `857ba890173676c6ab0cc34521bc4e342070d05d`, use only the official R2 incremental train/validation data, and prepare a fresh full-label artifact. It first runs one five-epoch IR candidate and one five-epoch SAR candidate. Full training is allowed only if both old-class and new-class R2 validation AP are positive. Any corrected trained candidate must then pass handoff verification, ONNX export, ATC conversion, semantic parity, and all three official board runs before it can replace the fused rescue system.

## Rollback And Selection

The recovered `official_submission_run1_board_evidence.zip` is immutable rollback evidence. The fused result is selected only if all board gates pass. A corrected retrained candidate supersedes fusion only if its full evidence is complete and it offers a better score-risk trade-off before packaging. Otherwise the highest validated level is used in this order:

1. corrected retrained six-class system;
2. fixed class-partition fusion system;
3. current single-candidate technical fallback.
