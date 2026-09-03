# Incremental Candidate Real-Image Reference Design

## Goal

Replace the random tensor references in the Round 1 incremental detector candidate package with deterministic references derived from real R2 IR and SAR images, without modifying source datasets or promoting the candidate model.

## Boundary

The tool consumes one candidate PyTorch checkpoint, its exported ONNX file, and one source image per sensor. It writes only into a caller-selected directory under `artifacts/`. It does not train, evaluate New-mAP50 or KRR, alter datasets, or replace the four-class production detector.

## Data Flow

For each IR or SAR candidate, the tool loads one explicit image path, validates that its filename identifies the requested sensor, applies `Image.convert("L")` just as `pipeline.ascend_formal.load_ascend_image_input` does, then calls `detection.preprocessing.letterbox_bgr_to_rgb_chw_float32`. That is the existing frozen 640x640 grayscale-to-three-channel, padding-114, `/255`, NCHW contract. It runs the candidate PyTorch checkpoint and the ONNX model on exactly that tensor, rejects non-finite or mismatched results, then writes reference arrays and metadata.

Metadata records the source image path, image SHA256, checkpoint SHA256, ONNX SHA256, tensor shape, class table, and PyTorch/ONNX maximum absolute error. The tool also updates the adjacent `model_spec.yaml` only after all validations pass, adding the immutable `reference_source` provenance rather than leaving a formal runtime contract pointing at an undocumented random array.

A dedicated deterministic candidate packager validates the two six-class model specs and their reference metadata, then archives the two ONNX files, model specs, reference arrays, metadata, ONNX checks, a manifest, and board commands. The package has no PyTorch weights and does not contain source R2 images. Its board-side semantic verifier will be invoked with `--class-count 6`.

## Error Handling

The tool fails before writing outputs when the image is missing, its sensor prefix disagrees with `--sensor`, the model files are missing, the image cannot be decoded, the checkpoint/ONNX interfaces are invalid, output shape or dtype differs, or any tensor is non-finite. Existing outputs require `--overwrite`.

## Tests

Tests use a tiny generated grayscale image, a fake checkpoint model, and a generated identity ONNX model. They prove the array is derived from image pixels through the canonical preprocessing function, metadata includes source provenance, and an IR/SAR mismatch is rejected.

## Non-goals

Random tensors remain valid for toy smoke tests only. This work does not make the candidate promotable; official New-mAP50 and KRR remain the promotion gate.
