"""Tests for incremental/manifest.py — manifest loader and stage validator."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from common.contracts import SceneLabel, SensorType, Split
from common.errors import ContractError
from incremental.manifest import (
    IncrementalSample,
    load_incremental_manifest,
    validate_stage,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "docs" / "incremental_split_manifest.csv"


# ---------------------------------------------------------------------------
# validate_stage
# ---------------------------------------------------------------------------


class TestValidateStage:
    def test_base_train_is_allowed(self):
        assert validate_stage("base_train") == "base_train"

    def test_base_val_is_allowed(self):
        assert validate_stage("base_val") == "base_val"

    def test_base_test_is_allowed(self):
        assert validate_stage("base_test") == "base_test"

    def test_explicitly_registered_incremental_stage_is_allowed(self):
        assert (
            validate_stage("incremental_round_1", allowed_incremental_stages={"incremental_round_1"})
            == "incremental_round_1"
        )

    def test_prefix_match_without_registration_is_rejected(self):
        with pytest.raises(ContractError, match="Unknown stage"):
            validate_stage("incremental_round_1")

    def test_arbitrary_string_is_rejected(self):
        with pytest.raises(ContractError, match="Unknown stage"):
            validate_stage("unknown_stage")

    def test_empty_string_is_rejected(self):
        with pytest.raises(ContractError, match="non-empty"):
            validate_stage("")

    def test_whitespace_only_is_rejected(self):
        with pytest.raises(ContractError, match="non-empty"):
            validate_stage("   ")

    def test_non_string_is_rejected(self):
        with pytest.raises(ContractError, match="non-empty"):
            validate_stage(None)

    def test_registered_incremental_stages_take_precedence_over_prefix_heuristic(self):
        """incremental_round_1 is NOT automatically allowed — it must be registered."""
        with pytest.raises(ContractError, match="Unknown stage"):
            validate_stage("incremental_round_2", allowed_incremental_stages={"incremental_round_1"})


# ---------------------------------------------------------------------------
# load_incremental_manifest — canonical manifest
# ---------------------------------------------------------------------------


class TestLoadCanonicalManifest:
    @pytest.fixture
    def samples(self) -> list[IncrementalSample]:
        return load_incremental_manifest(MANIFEST_PATH)

    def test_loads_750_samples(self, samples):
        assert len(samples) == 750

    def test_all_samples_are_incremental_sample_instances(self, samples):
        assert all(isinstance(s, IncrementalSample) for s in samples)

    def test_image_paths_are_absolute(self, samples):
        assert all(s.image_path.is_absolute() for s in samples)

    def test_label_paths_are_absolute(self, samples):
        assert all(s.label_path.is_absolute() for s in samples)

    def test_all_splits_are_valid_enums(self, samples):
        assert all(isinstance(s.split, Split) for s in samples)

    def test_split_distribution(self, samples):
        from collections import Counter

        counts = Counter(s.split for s in samples)
        assert counts[Split.TRAIN] == 540
        assert counts[Split.VAL] == 104
        assert counts[Split.TEST] == 106

    def test_all_stages_are_base_stages(self, samples):
        assert {s.stage for s in samples} == {"base_train", "base_val", "base_test"}

    def test_stage_matches_split(self, samples):
        for s in samples:
            if s.split == Split.TRAIN:
                assert s.stage == "base_train"
            elif s.split == Split.VAL:
                assert s.stage == "base_val"
            elif s.split == Split.TEST:
                assert s.stage == "base_test"

    def test_class_ids_are_tuples_of_non_negative_ints(self, samples):
        for s in samples:
            assert isinstance(s.class_ids, tuple)
            for cid in s.class_ids:
                assert isinstance(cid, int)
                assert cid >= 0

    def test_class_ids_are_deduplicated_and_sorted(self, samples):
        for s in samples:
            assert s.class_ids == tuple(sorted(set(s.class_ids)))

    def test_sensor_types_are_valid(self, samples):
        assert {s.sensor_type for s in samples} <= {SensorType.IR, SensorType.SAR}

    def test_scene_labels_are_valid(self, samples):
        assert {s.scene_label for s in samples} <= {
            SceneLabel.AIR,
            SceneLabel.SEA,
            SceneLabel.URBAN,
            SceneLabel.FOREST,
        }

    def test_no_unknown_enums(self, samples):
        assert SensorType.UNKNOWN not in {s.sensor_type for s in samples}
        assert SceneLabel.UNKNOWN not in {s.scene_label for s in samples}

    def test_class_ids_span_expected_values(self, samples):
        all_ids = set()
        for s in samples:
            all_ids.update(s.class_ids)
        assert all_ids <= {0, 1, 2, 3}

    def test_manifest_loads_from_string_path(self):
        samples = load_incremental_manifest(str(MANIFEST_PATH))
        assert len(samples) == 750

    def test_paths_are_resolvable_from_different_cwd(self, samples, tmp_path, monkeypatch):
        """Relative paths resolve correctly even when cwd differs."""
        monkeypatch.chdir(tmp_path)
        reloaded = load_incremental_manifest(MANIFEST_PATH)
        # Path resolution should be independent of cwd
        for orig, reloaded_sample in zip(samples, reloaded):
            assert orig.image_path == reloaded_sample.image_path
            assert orig.label_path == reloaded_sample.label_path


# ---------------------------------------------------------------------------
# load_incremental_manifest — error cases
# ---------------------------------------------------------------------------


class TestManifestErrorCases:
    def test_missing_file_raises_file_not_found(self, tmp_path):
        missing = tmp_path / "nonexistent.csv"
        with pytest.raises(FileNotFoundError):
            load_incremental_manifest(missing)

    def test_empty_csv_without_header_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "empty.csv"
        manifest.write_text("", encoding="utf-8")
        with pytest.raises(ContractError, match="header"):
            load_incremental_manifest(manifest)

    def test_header_only_no_data_rows_is_valid(self, tmp_path):
        manifest = tmp_path / "header_only.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n",
            encoding="utf-8",
        )
        samples = load_incremental_manifest(manifest)
        assert samples == []

    def test_wrong_columns_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "wrong_cols.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="Unexpected manifest columns"):
            load_incremental_manifest(manifest)

    def test_missing_column_in_row_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "missing_col.csv"
        with manifest.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "image_path",
                    "label_path",
                    "split",
                    "stage",
                    "class_ids",
                    "sensor_type",
                    "scene_label",
                ],
            )
            writer.writeheader()
            # Omit scene_label column entirely from this row
            fh.write("../artifacts/x.png,../artifacts/x.txt,train,base_train,1,IR\n")
        with pytest.raises(ContractError, match="missing columns"):
            load_incremental_manifest(manifest)

    def test_empty_image_path_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "empty_image.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            ",../artifacts/x.txt,train,base_train,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="image_path"):
            load_incremental_manifest(manifest)

    def test_empty_label_path_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "empty_label.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,,train,base_train,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="label_path"):
            load_incremental_manifest(manifest)

    def test_empty_split_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "empty_split.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,,base_train,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="split"):
            load_incremental_manifest(manifest)

    def test_empty_stage_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "empty_stage.csv"
        manifest.write_text(
            "../artifacts/x.png,../artifacts/x.txt,train,,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="stage"):
            load_incremental_manifest(manifest)

    def test_empty_sensor_type_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "empty_sensor.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,1,,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="sensor_type"):
            load_incremental_manifest(manifest)

    def test_empty_scene_label_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "empty_scene.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,1,IR,\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="scene_label"):
            load_incremental_manifest(manifest)

    def test_unknown_split_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "bad_split.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,holdout,base_train,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="unknown split"):
            load_incremental_manifest(manifest)

    def test_unknown_stage_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "bad_stage.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,incremental_round_1,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="Unknown stage"):
            load_incremental_manifest(manifest)

    # --- registered incremental stage -----------------------------------------

    def test_loader_accepts_registered_incremental_stage(self, tmp_path):
        manifest = tmp_path / "reg_inc.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,incremental,incremental_round_1,1,IR,air\n",
            encoding="utf-8",
        )
        samples = load_incremental_manifest(
            manifest,
            allowed_incremental_stages={"incremental_round_1"},
        )
        assert len(samples) == 1
        assert samples[0].stage == "incremental_round_1"

    def test_loader_rejects_unregistered_incremental_stage(self, tmp_path):
        """incremental_round_2 is NOT registered → loader must reject it."""
        manifest = tmp_path / "unreg_inc.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,incremental,incremental_round_2,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="Unknown stage"):
            load_incremental_manifest(
                manifest,
                allowed_incremental_stages={"incremental_round_1"},
            )

    # --- split‑stage mismatch -------------------------------------------------

    def test_loader_rejects_split_stage_mismatch_train_with_base_test(self, tmp_path):
        manifest = tmp_path / "mismatch1.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_test,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="split.*pair"):
            load_incremental_manifest(manifest)

    def test_loader_rejects_split_stage_mismatch_val_with_base_train(self, tmp_path):
        manifest = tmp_path / "mismatch2.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,val,base_train,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="split.*pair"):
            load_incremental_manifest(manifest)

    def test_loader_rejects_split_stage_mismatch_test_with_base_val(self, tmp_path):
        manifest = tmp_path / "mismatch3.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,test,base_val,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="split.*pair"):
            load_incremental_manifest(manifest)

    # --- out‑of‑range class_ids -----------------------------------------------

    def test_loader_rejects_out_of_range_class_id(self, tmp_path):
        manifest = tmp_path / "oor_class.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,99,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="not in the allowed set"):
            load_incremental_manifest(
                manifest,
                allowed_class_ids={0, 1, 2, 3},
            )

    def test_loader_rejects_multiple_out_of_range_class_ids(self, tmp_path):
        manifest = tmp_path / "oor_multi.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,0|5|3,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="not in the allowed set"):
            load_incremental_manifest(
                manifest,
                allowed_class_ids={0, 1, 2, 3},
            )

    def test_allowed_class_ids_none_skips_range_check(self, tmp_path):
        """When allowed_class_ids is None, all non‑negative IDs are accepted."""
        manifest = tmp_path / "no_range.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,99,IR,air\n",
            encoding="utf-8",
        )
        samples = load_incremental_manifest(manifest)  # no allowed_class_ids
        assert samples[0].class_ids == (99,)

    # --- UNKNOWN sensor / scene -----------------------------------------------

    def test_loader_rejects_unknown_sensor(self, tmp_path):
        manifest = tmp_path / "unknown_sensor.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,1,UNKNOWN,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="sensor_type.*UNKNOWN"):
            load_incremental_manifest(manifest)

    def test_loader_rejects_unknown_scene(self, tmp_path):
        manifest = tmp_path / "unknown_scene.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,1,IR,unknown\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="scene_label.*UNKNOWN"):
            load_incremental_manifest(manifest)

    # --- absolute paths -------------------------------------------------------

    def test_loader_rejects_absolute_image_path(self, tmp_path):
        # Use a platform-native absolute path so Path.is_absolute() is True.
        abs_path = str(tmp_path / "abs_image.png")
        manifest = tmp_path / "abs_path.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            f"{abs_path},../artifacts/x.txt,train,base_train,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="absolute path"):
            load_incremental_manifest(manifest)

    def test_loader_rejects_absolute_label_path(self, tmp_path):
        abs_label = str(tmp_path / "abs_label.txt")
        manifest = tmp_path / "abs_label.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            f"../artifacts/x.png,{abs_label},train,base_train,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="absolute path"):
            load_incremental_manifest(manifest)

    def test_loader_rejects_empty_path(self, tmp_path):
        manifest = tmp_path / "empty_path.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            " ,../artifacts/x.txt,train,base_train,1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="image_path"):
            load_incremental_manifest(manifest)

    # --- extra CSV cells ------------------------------------------------------

    def test_loader_rejects_extra_csv_cells(self, tmp_path):
        manifest = tmp_path / "extra_cells.csv"
        with manifest.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "image_path",
                    "label_path",
                    "split",
                    "stage",
                    "class_ids",
                    "sensor_type",
                    "scene_label",
                ],
            )
            writer.writeheader()
            # Write a row with one extra trailing cell (8 cells for 7 columns).
            fh.write(
                "../artifacts/x.png,../artifacts/x.txt,train,base_train,1,IR,air,extra_field\n"
            )
        with pytest.raises(ContractError, match="extra cells"):
            load_incremental_manifest(manifest)

    def test_unknown_sensor_type_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "bad_sensor.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,1,RGB,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="sensor_type"):
            load_incremental_manifest(manifest)

    def test_unknown_scene_label_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "bad_scene.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,1,IR,desert\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="scene_label"):
            load_incremental_manifest(manifest)

    def test_illegal_class_ids_negative_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "neg_class.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,-1,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="class_ids"):
            load_incremental_manifest(manifest)

    def test_illegal_class_ids_non_integer_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "nonint_class.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,abc,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="class_ids"):
            load_incremental_manifest(manifest)

    def test_illegal_class_ids_trailing_separator_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "trailing_sep.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,1|,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="class_ids"):
            load_incremental_manifest(manifest)

    def test_illegal_class_ids_empty_segment_raises_contract_error(self, tmp_path):
        manifest = tmp_path / "empty_seg.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,1||3,IR,air\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="class_ids"):
            load_incremental_manifest(manifest)

    def test_empty_class_ids_is_valid(self, tmp_path):
        manifest = tmp_path / "empty_class.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,,IR,air\n",
            encoding="utf-8",
        )
        samples = load_incremental_manifest(manifest)
        assert samples[0].class_ids == ()

    def test_class_ids_deduplication(self, tmp_path):
        manifest = tmp_path / "dup_class.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,1|1|2|1,IR,air\n",
            encoding="utf-8",
        )
        samples = load_incremental_manifest(manifest)
        assert samples[0].class_ids == (1, 2)

    def test_class_ids_already_sorted_order_preserved(self, tmp_path):
        manifest = tmp_path / "sorted_class.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,3|0|2|1,IR,air\n",
            encoding="utf-8",
        )
        samples = load_incremental_manifest(manifest)
        assert samples[0].class_ids == (0, 1, 2, 3)

    def test_class_ids_spaces_around_values(self, tmp_path):
        manifest = tmp_path / "spaces_class.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train, 0 | 3 ,IR,air\n",
            encoding="utf-8",
        )
        samples = load_incremental_manifest(manifest)
        assert samples[0].class_ids == (0, 3)

    def test_case_insensitive_split(self, tmp_path):
        manifest = tmp_path / "case_split.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,TRAIN,base_train,1,IR,air\n",
            encoding="utf-8",
        )
        samples = load_incremental_manifest(manifest)
        assert samples[0].split == Split.TRAIN

    def test_case_insensitive_sensor_type(self, tmp_path):
        manifest = tmp_path / "case_sensor.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,1,ir,air\n",
            encoding="utf-8",
        )
        samples = load_incremental_manifest(manifest)
        assert samples[0].sensor_type == SensorType.IR

    def test_case_insensitive_scene_label(self, tmp_path):
        manifest = tmp_path / "case_scene.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "../artifacts/x.png,../artifacts/x.txt,train,base_train,1,IR,AIR\n",
            encoding="utf-8",
        )
        samples = load_incremental_manifest(manifest)
        assert samples[0].scene_label == SceneLabel.AIR


# ---------------------------------------------------------------------------
# IncrementalSample post_init validation
# ---------------------------------------------------------------------------


class TestIncrementalSampleValidation:
    def test_construction_with_valid_data(self):
        sample = IncrementalSample(
            image_path=Path("/a/b.png"),
            label_path=Path("/a/b.txt"),
            split=Split.TRAIN,
            stage="base_train",
            class_ids=(1, 2),
            sensor_type=SensorType.IR,
            scene_label=SceneLabel.AIR,
        )
        assert sample.image_path == Path("/a/b.png")
        assert sample.class_ids == (1, 2)

    def test_non_path_image_path_raises_contract_error(self):
        with pytest.raises(ContractError, match="image_path"):
            IncrementalSample(
                image_path="/a/b.png",  # type: ignore[arg-type]
                label_path=Path("/a/b.txt"),
                split=Split.TRAIN,
                stage="base_train",
                class_ids=(),
                sensor_type=SensorType.IR,
                scene_label=SceneLabel.AIR,
            )

    def test_non_path_label_path_raises_contract_error(self):
        with pytest.raises(ContractError, match="label_path"):
            IncrementalSample(
                image_path=Path("/a/b.png"),
                label_path="/a/b.txt",  # type: ignore[arg-type]
                split=Split.TRAIN,
                stage="base_train",
                class_ids=(),
                sensor_type=SensorType.IR,
                scene_label=SceneLabel.AIR,
            )

    def test_non_enum_split_raises_contract_error(self):
        with pytest.raises(ContractError, match="split"):
            IncrementalSample(
                image_path=Path("/a/b.png"),
                label_path=Path("/a/b.txt"),
                split="train",  # type: ignore[arg-type]
                stage="base_train",
                class_ids=(),
                sensor_type=SensorType.IR,
                scene_label=SceneLabel.AIR,
            )

    def test_non_tuple_class_ids_raises_contract_error(self):
        with pytest.raises(ContractError, match="class_ids"):
            IncrementalSample(
                image_path=Path("/a/b.png"),
                label_path=Path("/a/b.txt"),
                split=Split.TRAIN,
                stage="base_train",
                class_ids=[1, 2],  # type: ignore[arg-type]
                sensor_type=SensorType.IR,
                scene_label=SceneLabel.AIR,
            )

    def test_negative_class_id_raises_contract_error(self):
        with pytest.raises(ContractError, match="class_ids"):
            IncrementalSample(
                image_path=Path("/a/b.png"),
                label_path=Path("/a/b.txt"),
                split=Split.TRAIN,
                stage="base_train",
                class_ids=(1, -1),
                sensor_type=SensorType.IR,
                scene_label=SceneLabel.AIR,
            )

    def test_boolean_class_id_raises_contract_error(self):
        with pytest.raises(ContractError, match="class_ids"):
            IncrementalSample(
                image_path=Path("/a/b.png"),
                label_path=Path("/a/b.txt"),
                split=Split.TRAIN,
                stage="base_train",
                class_ids=(True,),  # type: ignore[arg-type]
                sensor_type=SensorType.IR,
                scene_label=SceneLabel.AIR,
            )

    def test_non_enum_sensor_type_raises_contract_error(self):
        with pytest.raises(ContractError, match="sensor_type"):
            IncrementalSample(
                image_path=Path("/a/b.png"),
                label_path=Path("/a/b.txt"),
                split=Split.TRAIN,
                stage="base_train",
                class_ids=(),
                sensor_type="IR",  # type: ignore[arg-type]
                scene_label=SceneLabel.AIR,
            )

    def test_non_enum_scene_label_raises_contract_error(self):
        with pytest.raises(ContractError, match="scene_label"):
            IncrementalSample(
                image_path=Path("/a/b.png"),
                label_path=Path("/a/b.txt"),
                split=Split.TRAIN,
                stage="base_train",
                class_ids=(),
                sensor_type=SensorType.IR,
                scene_label="air",  # type: ignore[arg-type]
            )

    def test_empty_stage_raises_contract_error(self):
        with pytest.raises(ContractError, match="stage"):
            IncrementalSample(
                image_path=Path("/a/b.png"),
                label_path=Path("/a/b.txt"),
                split=Split.TRAIN,
                stage="",
                class_ids=(),
                sensor_type=SensorType.IR,
                scene_label=SceneLabel.AIR,
            )


