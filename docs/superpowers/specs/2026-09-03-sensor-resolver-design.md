# Sensor Resolver Design

## Goal

Allow the online pipeline to route an anonymously named 8-bit image to the IR or SAR detector without reading its filename.

## Decision

Add an independent binary `sensor_v1` classifier. It reuses the grayscale ResNet18 architecture, preprocessing, fixed split discipline, ONNX export convention and Ascend adapter pattern already used by `scene_v1`, but its labels are `IR` and `SAR` rather than scene classes. It is not a scene label and does not change the four-class scene model.

`SensorResolver` runs as an explicit first stage of `V1Pipeline`, before `SceneAnalyzer`. It returns a typed `SensorResolutionResult`; the controller, rather than the model adapter, creates the working `ImageInput` whose `meta.sensor_type` is replaced. The result is embedded in `PipelineResult`, and its model version, timing and warnings are retained for audit. This avoids a board-only wrapper changing routing invisibly. For explicit local debugging, callers may retain `sensor=IR` or `sensor=SAR`; for formal anonymous inference they use `sensor=auto`. The replacement preserves frame ID, source path, split, dimensions and SHA256. Existing Scene, Decision and Detector components then consume the resolved sensor through their current Contracts v1 fields.

## Boundaries

- Training labels may be derived from the frozen manifest's `sensor_type` column. Filename parsing is never used during inference.
- The resolver returns the highest-probability modality. A confidence below the configured threshold adds the stable warning `sensor_low_confidence`; it does not inspect the filename or silently call both detectors.
- The first change delivers the train/evaluate/export/CPU ONNX path and typed Pipeline assembly. OM conversion and real-board parity follow the established deployment flow after the trained artifact exists.
- No base detector, incremental candidate, class IDs, scene supervision, or model registry default is changed by this feature.

## Validation

- Unit tests prove pixels, not filenames, determine the route and that identity metadata remains unchanged.
- Split tests prove train/validation use the canonical manifest and exclude test images.
- ONNX tests verify `[1, 1, 224, 224] -> [1, 2]`, finite probabilities and IR/SAR mapping.
- Pipeline tests prove `auto` resolves a detector consistently and explicit `IR`/`SAR` bypasses the resolver.
