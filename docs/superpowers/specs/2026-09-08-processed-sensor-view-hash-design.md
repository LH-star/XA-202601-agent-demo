# Processed Sensor View Hash Validation Design

## Goal

Allow `tools.build_sensor_yolo_views` to create IR/SAR YOLO views from a
documented processed dataset such as `yolo_dataset_denoise_light`, without
weakening the frozen `base_split_v1` membership or label-integrity checks.

## Scope

The change is limited to `tools.build_sensor_yolo_views.py` and its tests.
It does not modify raw images, labels, canonical manifests, dataset splitting,
or training logic.

## Validation Policy

`raw` datasets keep the existing byte-level image SHA256 validation against
`docs/base_split_manifest.csv`.

A processed dataset is identified by a regular `augmentation_report.md` at its
root. It may have different image bytes, so image SHA256 equality with the raw
manifest is not required. It must still satisfy every existing containment,
regular-file, stem, split, sensor, class-name, and frozen label SHA256 check.
The existing training-side processed-manifest validation remains the second
layer that verifies the processing report, frozen membership, image dimensions,
and processed image evidence.

## Failure Behavior

Missing or non-regular `augmentation_report.md` means the dataset is treated
as raw and therefore fails if its image bytes differ from the frozen raw hash.
Changing a processed label still fails with the existing label SHA256 error.
Replacing a raw image still fails with the existing image SHA256 error.

## Verification

Tests will prove: a raw view accepts matching images; a processed view with an
augmentation report accepts changed image bytes; a processed view rejects a
changed label; and an undocumented changed-image dataset is rejected. The
targeted view tests and the detector-optimization tests will run after the
change.
