"""Tests for incremental/distillation.py — head extension, KD loss, training wrapper.

All tests skip gracefully when PyTorch is not installed.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from incremental.distillation import (
    IncrementalTrainingWrapper,
    KDLoss,
    LwFLoss,
    _extend_conv2d_out_channels,
    _find_detect_module,
    clone_model_for_teacher,
    extend_yolo_head,
    freeze_model,
)


# ---------------------------------------------------------------------------
# Mock model factories
# ---------------------------------------------------------------------------


class _MockDetect(nn.Module):
    """A minimal Detect‑like module with a classification Conv2d."""

    def __init__(self, num_classes: int = 4, hidden: int = 16):
        super().__init__()
        self.cls_conv = nn.Conv2d(hidden, num_classes, kernel_size=1)
        self.reg_conv = nn.Conv2d(hidden, 64, kernel_size=1)  # box regression

    def forward(self, x):
        return self.cls_conv(x), self.reg_conv(x)


class _MockYOLO(nn.Module):
    """A stripped‑down YOLO model with backbone + Detect head."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
        )
        self.detect = _MockDetect(num_classes=num_classes)

    def forward(self, x):
        feat = self.backbone(x)
        cls_out, reg_out = self.detect(feat)
        # Pack outputs so _extract helpers can find them.
        return {"logits": cls_out, "boxes": reg_out}


class _MockYOLONestedDetect(nn.Module):
    """A YOLO model where the Detect module is deeply nested."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.ReLU(),
            _MockDetect(num_classes=num_classes),
        )

    def forward(self, x):
        return self.model(x)


# ---------------------------------------------------------------------------
# _find_detect_module
# ---------------------------------------------------------------------------


class TestFindDetectModule:
    def test_finds_detect_in_flat_model(self):
        model = _MockYOLO(num_classes=4)
        found = _find_detect_module(model)
        assert isinstance(found, _MockDetect)

    def test_finds_detect_in_nested_model(self):
        model = _MockYOLONestedDetect(num_classes=4)
        found = _find_detect_module(model)
        assert isinstance(found, _MockDetect)

    def test_fallback_to_last_child_when_no_detect(self):
        model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
        found = _find_detect_module(model)
        assert isinstance(found, nn.Linear)


# ---------------------------------------------------------------------------
# _extend_conv2d_out_channels
# ---------------------------------------------------------------------------


class TestExtendConv2d:
    def test_output_channels_increased(self):
        conv = nn.Conv2d(16, 4, kernel_size=1)
        new_conv = _extend_conv2d_out_channels(conv, old_class_count=4, added_class_count=2)
        assert new_conv.out_channels == 6

    def test_old_weights_preserved(self):
        conv = nn.Conv2d(16, 4, kernel_size=1)
        old_weight = conv.weight.clone()
        new_conv = _extend_conv2d_out_channels(conv, old_class_count=4, added_class_count=2)
        assert torch.allclose(new_conv.weight[:4], old_weight)

    def test_new_class_biases_inherit_old_class_prior(self):
        conv = nn.Conv2d(16, 4, kernel_size=1)
        with torch.no_grad():
            conv.bias.copy_(torch.tensor([-8.6, -8.5, -8.4, -8.3]))
        old_bias = conv.bias.clone()

        new_conv = _extend_conv2d_out_channels(
            conv,
            old_class_count=4,
            added_class_count=2,
        )

        assert torch.equal(new_conv.bias[:4], old_bias)
        assert torch.equal(
            new_conv.bias[4:],
            old_bias.mean().expand(2),
        )

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
    def test_extended_conv_preserves_dtype(self, dtype):
        conv = nn.Conv2d(16, 4, kernel_size=1).to(dtype=dtype)

        new_conv = _extend_conv2d_out_channels(
            conv,
            old_class_count=4,
            added_class_count=2,
        )

        assert new_conv.weight.dtype is dtype
        assert new_conv.bias.dtype is dtype

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
    def test_extended_conv_preserves_cuda_device(self):
        conv = nn.Conv2d(16, 4, kernel_size=1).cuda()

        new_conv = _extend_conv2d_out_channels(
            conv,
            old_class_count=4,
            added_class_count=2,
        )

        assert new_conv.weight.device == conv.weight.device
        assert new_conv.bias.device == conv.bias.device

    def test_new_weights_initialised(self):
        conv = nn.Conv2d(16, 4, kernel_size=1)
        new_conv = _extend_conv2d_out_channels(conv, old_class_count=4, added_class_count=2)
        # New channels should not be all zero.
        assert not torch.allclose(new_conv.weight[4:], torch.zeros_like(new_conv.weight[4:]))


# ---------------------------------------------------------------------------
# extend_yolo_head
# ---------------------------------------------------------------------------


class TestExtendYoloHead:
    def test_extends_head_in_place(self):
        model = _MockYOLO(num_classes=4)
        original_cls_out = model.detect.cls_conv.out_channels
        result = extend_yolo_head(model, old_class_count=4, added_class_count=2)
        assert result is model
        assert model.detect.cls_conv.out_channels == 6

    def test_preserves_old_class_weights(self):
        model = _MockYOLO(num_classes=4)
        old_weight = model.detect.cls_conv.weight.clone()
        extend_yolo_head(model, old_class_count=4, added_class_count=2)
        new_weight = model.detect.cls_conv.weight
        assert torch.allclose(new_weight[:4], old_weight)

    def test_raises_on_zero_added_classes(self):
        model = _MockYOLO(num_classes=4)
        with pytest.raises(ValueError, match="positive"):
            extend_yolo_head(model, old_class_count=4, added_class_count=0)

    def test_raises_on_negative_added_classes(self):
        model = _MockYOLO(num_classes=4)
        with pytest.raises(ValueError, match="positive"):
            extend_yolo_head(model, old_class_count=4, added_class_count=-1)

    def test_raises_when_no_matching_conv_found(self):
        model = _MockYOLO(num_classes=4)
        with pytest.raises(ValueError, match="No Conv2d layers"):
            extend_yolo_head(model, old_class_count=999, added_class_count=1)

    def test_updates_detect_nc_when_present(self):
        """Detect.nc must be updated to reflect extended class count."""
        model = _MockYOLO(num_classes=4)
        # Simulate a real Detect head by adding nc/no attributes
        model.detect.nc = 4
        model.detect.no = 4 + 64  # nc + reg_max*4 (for reg_max=16)
        extend_yolo_head(model, old_class_count=4, added_class_count=2)
        assert model.detect.nc == 6
        # no should increase by added_class_count
        assert model.detect.no == 6 + 64

    def test_updates_detect_nc_when_only_nc_present(self):
        """When only nc is present (no no), nc is still updated."""
        model = _MockYOLO(num_classes=4)
        model.detect.nc = 4
        extend_yolo_head(model, old_class_count=4, added_class_count=3)
        assert model.detect.nc == 7

    def test_detect_without_nc_still_works(self):
        """Head extension must not crash when Detect has no nc/no attrs."""
        model = _MockYOLO(num_classes=4)
        # No nc, no no — extension should still succeed
        extend_yolo_head(model, old_class_count=4, added_class_count=1)
        assert model.detect.cls_conv.out_channels == 5

    def test_detect_nc_equals_new_total_after_extension(self):
        """Regression: nc must always equal old_class_count + added_class_count."""
        for old, add in [(4, 1), (4, 3), (10, 5)]:
            model = _MockYOLO(num_classes=old)
            model.detect.nc = old
            extend_yolo_head(model, old_class_count=old, added_class_count=add)
            assert model.detect.nc == old + add
            assert model.detect.cls_conv.out_channels == old + add


# ---------------------------------------------------------------------------
# KDLoss
# ---------------------------------------------------------------------------


class TestKDLoss:
    def test_loss_is_positive(self):
        kd = KDLoss(old_class_count=4, temperature=3.0)
        student_logits = torch.randn(8, 6)  # 4 old + 2 new classes
        teacher_logits = torch.randn(8, 4)
        loss = kd(student_logits, teacher_logits)
        assert loss.item() > 0

    def test_loss_zero_when_identical(self):
        kd = KDLoss(old_class_count=4, temperature=1.0)
        teacher = torch.randn(8, 4)
        student = torch.cat([teacher, torch.randn(8, 2)], dim=1)
        # With T=1, KL(log_softmax(x), softmax(x)) should be minimal
        # but not exactly zero due to numerical precision.
        loss = kd(student, teacher)
        assert loss.item() < 1e-4  # Very small when logits are identical for old part

    def test_temperature_softens_distribution(self):
        teacher = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
        student = torch.tensor([[0.0, 10.0, 0.0, 0.0, 0.0, 0.0]])

        kd_high_t = KDLoss(old_class_count=4, temperature=10.0)
        kd_low_t = KDLoss(old_class_count=4, temperature=1.0)

        loss_high = kd_high_t(student, teacher)
        loss_low = kd_low_t(student, teacher)

        # At higher T the teacher distribution is softer, so the raw
        # (unscaled) KL divergence is smaller.  The T² scaling factor
        # (standard in KD literature) means the *scaled* loss can be
        # larger at higher T.  We verify that the unscaled KL follows
        # the expected direction.
        kl_high_unscaled = loss_high / (10.0 * 10.0)
        kl_low_unscaled = loss_low / (1.0 * 1.0)
        assert kl_high_unscaled.item() < kl_low_unscaled.item(), (
            f"Higher T should produce smaller unscaled KL: "
            f"T=10 KL={kl_high_unscaled:.4f}, T=1 KL={kl_low_unscaled:.4f}"
        )
        # The total KD loss with T² scaling is non-zero in both cases.
        assert loss_high.item() > 0
        assert loss_low.item() > 0

    def test_raises_on_invalid_old_class_count(self):
        with pytest.raises(ValueError):
            KDLoss(old_class_count=0)

    def test_raises_on_non_positive_temperature(self):
        with pytest.raises(ValueError):
            KDLoss(old_class_count=4, temperature=0.0)
        with pytest.raises(ValueError):
            KDLoss(old_class_count=4, temperature=-1.0)


# ---------------------------------------------------------------------------
# LwFLoss
# ---------------------------------------------------------------------------


class TestLwFLoss:
    def test_total_is_sum_of_detection_and_weighted_kd(self):
        lwf = LwFLoss(old_class_count=4, alpha=0.5, temperature=3.0)
        det_loss = torch.tensor(2.0)
        student = torch.randn(8, 6)
        teacher = torch.randn(8, 4)

        losses = lwf(det_loss, student, teacher)
        assert "detection" in losses
        assert "kd" in losses
        assert "total" in losses
        assert torch.allclose(losses["total"], det_loss + 0.5 * losses["kd"])

    def test_alpha_zero_disables_kd(self):
        lwf = LwFLoss(old_class_count=4, alpha=0.0, temperature=3.0)
        det_loss = torch.tensor(2.0)
        student = torch.randn(8, 6)
        teacher = torch.randn(8, 4)

        losses = lwf(det_loss, student, teacher)
        assert losses["kd"] > 0  # KD is still computed
        assert torch.allclose(losses["total"], det_loss)  # but not added


# ---------------------------------------------------------------------------
# freeze_model / clone_model_for_teacher
# ---------------------------------------------------------------------------


class TestFreezeModel:
    def test_all_params_frozen(self):
        model = _MockYOLO(num_classes=4)
        freeze_model(model)
        for p in model.parameters():
            assert not p.requires_grad

    def test_clone_is_independent(self):
        model = _MockYOLO(num_classes=4)
        teacher = clone_model_for_teacher(model)
        # Teacher params must be frozen.
        for p in teacher.parameters():
            assert not p.requires_grad
        # Original model params must still be trainable.
        for p in model.parameters():
            assert p.requires_grad

    def test_clone_weights_equal(self):
        model = _MockYOLO(num_classes=4)
        teacher = clone_model_for_teacher(model)
        for p_orig, p_teacher in zip(model.parameters(), teacher.parameters()):
            assert torch.allclose(p_orig, p_teacher)


# ---------------------------------------------------------------------------
# IncrementalTrainingWrapper
# ---------------------------------------------------------------------------


class TestTrainingWrapper:
    @pytest.fixture
    def wrapper(self) -> IncrementalTrainingWrapper:
        student = _MockYOLO(num_classes=6)  # already extended: 4 old + 2 new
        teacher = _MockYOLO(num_classes=4)
        freeze_model(teacher)
        lwf = LwFLoss(old_class_count=4, alpha=0.5, temperature=3.0)
        return IncrementalTrainingWrapper(
            student=student,
            teacher=teacher,
            loss_fn=lwf,
            old_class_count=4,
        )

    def test_train_step_runs(self, wrapper):
        batch = torch.randn(2, 3, 64, 64)
        optimizer = torch.optim.SGD(wrapper.student.parameters(), lr=0.01)

        result = wrapper.train_step(batch, optimizer)

        assert "detection" in result
        assert "kd" in result
        assert "total" in result
        assert result["iteration"] == 1

    def test_iteration_counter_increments(self, wrapper):
        batch = torch.randn(2, 3, 64, 64)
        optimizer = torch.optim.SGD(wrapper.student.parameters(), lr=0.01)

        for i in range(3):
            result = wrapper.train_step(batch, optimizer)
            assert result["iteration"] == i + 1

    def test_teacher_weights_unchanged_after_step(self, wrapper):
        teacher_params_before = [p.clone() for p in wrapper.teacher.parameters()]
        batch = torch.randn(2, 3, 64, 64)
        optimizer = torch.optim.SGD(wrapper.student.parameters(), lr=0.01)
        wrapper.train_step(batch, optimizer)

        for before, after in zip(teacher_params_before, wrapper.teacher.parameters()):
            assert torch.allclose(before, after)


# ---------------------------------------------------------------------------
# Input/output helpers (no base data)
# ---------------------------------------------------------------------------


class TestNoBaseDataGuards:
    """Verify that the training wrapper does not read base images/labels."""

    def test_wrapper_only_touches_tensors(self):
        """train_step only operates on tensors, never file paths."""
        student = _MockYOLO(num_classes=6)
        teacher = _MockYOLO(num_classes=4)
        freeze_model(teacher)
        lwf = LwFLoss(old_class_count=4)

        wrapper = IncrementalTrainingWrapper(
            student=student,
            teacher=teacher,
            loss_fn=lwf,
            old_class_count=4,
        )

        batch = torch.randn(4, 3, 64, 64)
        opt = torch.optim.SGD(student.parameters(), lr=0.01)
        result = wrapper.train_step(batch, opt)
        # Must complete without touching filesystem.
        assert result["iteration"] == 1


# ---------------------------------------------------------------------------
# Config guard tests (train_incremental._assert_no_base_train_references)
# ---------------------------------------------------------------------------


class TestConfigGuards:
    """Verify config validation rejects base-data leakage."""

    @pytest.mark.parametrize("stage", ["base_train", "base_val", "base_test", "val", "test"])
    def test_official_full_class_filter_cannot_allow_base_stages(self, stage):
        from incremental.train_incremental import _assert_no_base_train_references

        config = {
            "official_round": {"stage": "incremental_round_1", "sensor_type": "IR"},
            "experiment": {"proxy_split": {"old_class_ids": [0, 1, 2, 3], "new_class_ids": [4, 5]}},
            "incremental_data": {"class_filter": list(range(6)), "stage_filter": [stage]},
        }
        with pytest.raises(SystemExit, match="forbidden"):
            _assert_no_base_train_references(config)

    def test_rejects_old_class_ids_in_class_filter(self):
        from incremental.train_incremental import _assert_no_base_train_references

        config = {
            "experiment": {"proxy_split": {"old_class_ids": [0, 1, 2], "new_class_ids": [3]}},
            "incremental_data": {"class_filter": [0, 3], "stage_filter": ["incremental_round_1"]},
        }
        with pytest.raises(SystemExit, match="old class IDs"):
            _assert_no_base_train_references(config)

    def test_allows_only_new_class_ids(self):
        from incremental.train_incremental import _assert_no_base_train_references

        config = {
            "experiment": {"proxy_split": {"old_class_ids": [0, 1, 2], "new_class_ids": [3]}},
            "incremental_data": {
                "class_filter": [3],
                "stage_filter": ["incremental_round_1"],
            },
        }
        _assert_no_base_train_references(config)  # No exception

    def test_allows_empty_class_filter(self):
        from incremental.train_incremental import _assert_no_base_train_references

        config = {
            "experiment": {"proxy_split": {"old_class_ids": [0, 1], "new_class_ids": [2, 3]}},
            "incremental_data": {
                "class_filter": [],
                "stage_filter": ["incremental_round_1"],
            },
        }
        _assert_no_base_train_references(config)

    def test_rejects_base_stage_during_config_validation(self):
        """Even --dry-run must reject base data before a trainer is created."""
        from incremental.train_incremental import _assert_no_base_train_references

        config = {
            "experiment": {"proxy_split": {"old_class_ids": [0, 1, 2]}},
            "incremental_data": {
                "class_filter": [3],
                "stage_filter": ["base_train"],
            },
        }

        with pytest.raises(SystemExit, match="base_train"):
            _assert_no_base_train_references(config)

    def test_loads_future_class_names_from_the_configured_official_file(self, tmp_path):
        from incremental.train_incremental import _configured_class_names

        classes = tmp_path / "classes.txt"
        classes.write_text("old_a\nold_b\nnew_c\n", encoding="utf-8")

        assert _configured_class_names({"classes_path": str(classes)}) == {
            0: "old_a",
            1: "old_b",
            2: "new_c",
        }


# ---------------------------------------------------------------------------
# data_config tests (build_proxy_data_yaml)
# ---------------------------------------------------------------------------


class TestBuildProxyDataYAML:
    def test_builds_yaml_with_official_incremental_manifest(self, tmp_path):
        """Only an incremental round can produce an isolated YOLO training view."""
        import yaml as _yaml

        from incremental.data_config import build_proxy_data_yaml

        # Create a minimal manifest with one new-class sample
        manifest = tmp_path / "manifest.csv"
        img = tmp_path / "images" / "train"
        img.mkdir(parents=True)
        lbl = tmp_path / "labels" / "train"
        lbl.mkdir(parents=True)

        # Create an actual image file so it passes existence check
        test_img = img / "test001.png"
        test_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

        test_label = lbl / "test001.txt"
        test_label.write_text("3 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            f"{test_img},{test_label},incremental,incremental_round_1,3,IR,air\n",
            encoding="utf-8",
        )

        output = tmp_path / "proxy_data.yaml"
        result = build_proxy_data_yaml(
            manifest_path=manifest,
            output_path=output,
            new_class_ids={3},
            old_class_ids={0, 1, 2},
            stage_filter={"incremental_round_1"},
        )

        assert result["train_images"] == 1
        assert result["total_classes"] == 4
        assert result["old_class_count"] == 3
        assert result["new_class_count"] == 1
        assert output.is_file()

        # Verify YAML content
        data = _yaml.safe_load(output.read_text(encoding="utf-8"))
        assert data["nc"] == 4
        assert data["source_is_official_incremental_round"] is True
        assert data["old_class_ids"] == [0, 1, 2]
        assert data["new_class_ids"] == [3]
        isolated_image = tmp_path / "proxy_dataset" / "images" / "train" / "test001.png"
        isolated_label = tmp_path / "proxy_dataset" / "labels" / "train" / "test001.txt"
        assert isolated_image.is_file()
        assert isolated_label.read_text(encoding="utf-8") == "3 0.5 0.5 0.1 0.1\n"
        assert isolated_image.as_posix() in (tmp_path / "proxy_dataset" / "train_list.txt").read_text(encoding="utf-8")

    def test_skips_wrong_stage(self, tmp_path):
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        img = tmp_path / "images" / "train"
        img.mkdir(parents=True)
        lbl = tmp_path / "labels" / "train"
        lbl.mkdir(parents=True)
        test_img = img / "test001.png"
        test_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            f"{test_img},{lbl / 'test001.txt'},train,base_val,3,IR,air\n",  # base_val — not in filter
            encoding="utf-8",
        )

        output = tmp_path / "proxy_data.yaml"
        result = build_proxy_data_yaml(
            manifest_path=manifest,
            output_path=output,
            new_class_ids={3},
            stage_filter={"incremental_round_1"},
        )
        assert result["train_images"] == 0

    def test_skips_wrong_class(self, tmp_path):
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        img = tmp_path / "images" / "train"
        img.mkdir(parents=True)
        lbl = tmp_path / "labels" / "train"
        lbl.mkdir(parents=True)
        test_img = img / "test001.png"
        test_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            f"{test_img},{lbl / 'test001.txt'},train,base_train,0,IR,air\n",  # class 0, not 3
            encoding="utf-8",
        )

        output = tmp_path / "proxy_data.yaml"
        result = build_proxy_data_yaml(
            manifest_path=manifest,
            output_path=output,
            new_class_ids={3},
            stage_filter={"incremental_round_1"},
        )
        assert result["train_images"] == 0

    def test_raises_on_empty_new_class_ids(self, tmp_path):
        from incremental.data_config import build_proxy_data_yaml

        output = tmp_path / "proxy_data.yaml"
        with pytest.raises(ValueError, match="must not be empty"):
            build_proxy_data_yaml(
                manifest_path=tmp_path / "nonexistent.csv",
                output_path=output,
                new_class_ids=set(),
            )

    def test_reports_missing_files(self, tmp_path):
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        # Reference a file that doesn't exist
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            "/nonexistent/path/img.png,/nonexistent/path/label.txt,incremental,incremental_round_1,3,IR,air\n",
            encoding="utf-8",
        )

        output = tmp_path / "proxy_data.yaml"
        result = build_proxy_data_yaml(
            manifest_path=manifest,
            output_path=output,
            new_class_ids={3},
            stage_filter={"incremental_round_1"},
        )
        assert result["train_images"] == 0
        assert len(result["missing"]) == 1

    # ---- Stage guard tests --------------------------------------------------

    def test_rejects_base_test_in_stage_filter(self, tmp_path):
        """base_test must not be used as a training stage."""
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n",
            encoding="utf-8",
        )
        output = tmp_path / "proxy_data.yaml"
        with pytest.raises(SystemExit):
            build_proxy_data_yaml(
                manifest_path=manifest,
                output_path=output,
                new_class_ids={3},
                stage_filter={"base_test"},
            )

    def test_rejects_test_in_stage_filter(self, tmp_path):
        """'test' must not be used as a training stage."""
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n",
            encoding="utf-8",
        )
        output = tmp_path / "proxy_data.yaml"
        with pytest.raises(SystemExit):
            build_proxy_data_yaml(
                manifest_path=manifest,
                output_path=output,
                new_class_ids={3},
                stage_filter={"test"},
            )

    def test_rejects_base_val_in_stage_filter(self, tmp_path):
        """base_val must not be used as a training stage."""
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n",
            encoding="utf-8",
        )
        output = tmp_path / "proxy_data.yaml"
        with pytest.raises(SystemExit):
            build_proxy_data_yaml(
                manifest_path=manifest,
                output_path=output,
                new_class_ids={3},
                stage_filter={"base_val"},
            )

    def test_rejects_val_in_stage_filter(self, tmp_path):
        """'val' must not be used as a training stage."""
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n",
            encoding="utf-8",
        )
        output = tmp_path / "proxy_data.yaml"
        with pytest.raises(SystemExit):
            build_proxy_data_yaml(
                manifest_path=manifest,
                output_path=output,
                new_class_ids={3},
                stage_filter={"val"},
            )

    def test_rejects_unregistered_incremental_stage(self, tmp_path):
        """Unregistered stages that don't start with 'incremental' are rejected."""
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n",
            encoding="utf-8",
        )
        output = tmp_path / "proxy_data.yaml"
        with pytest.raises(SystemExit):
            build_proxy_data_yaml(
                manifest_path=manifest,
                output_path=output,
                new_class_ids={3},
                stage_filter={"random_unknown_stage"},
            )

    def test_allows_incremental_round_stages(self, tmp_path):
        """incremental_round_N stages are allowed (future official rounds)."""
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n",
            encoding="utf-8",
        )
        output = tmp_path / "proxy_data.yaml"
        # Should NOT raise (starts with 'incremental')
        result = build_proxy_data_yaml(
            manifest_path=manifest,
            output_path=output,
            new_class_ids={3},
            stage_filter={"incremental_round_1"},
        )
        assert result["train_images"] == 0

    def test_rejects_mixed_forbidden_and_allowed_stages(self, tmp_path):
        """A mix of allowed + forbidden stages in stage_filter is rejected."""
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n",
            encoding="utf-8",
        )
        output = tmp_path / "proxy_data.yaml"
        with pytest.raises(SystemExit):
            build_proxy_data_yaml(
                manifest_path=manifest,
                output_path=output,
                new_class_ids={3},
                stage_filter={"base_train", "base_test"},
            )

    def test_rejects_base_train_even_with_explicit_proxy_opt_in(self, tmp_path):
        """Competition training may never consume base training samples."""
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n",
            encoding="utf-8",
        )
        output = tmp_path / "proxy_data.yaml"
        with pytest.raises(SystemExit, match="base_train"):
            build_proxy_data_yaml(
                manifest_path=manifest,
                output_path=output,
                new_class_ids={3},
                stage_filter={"base_train"},
                allow_base_train=True,
            )

    # ---- Label filtering tests ----------------------------------------------

    def test_filters_old_class_ids_from_labels(self, tmp_path):
        """YOLO labels must have old-class lines removed."""
        from incremental.data_config import build_proxy_data_yaml

        manifest = tmp_path / "manifest.csv"
        img_dir = tmp_path / "images" / "train"
        img_dir.mkdir(parents=True)
        lbl_dir = tmp_path / "labels" / "train"
        lbl_dir.mkdir(parents=True)

        test_img = img_dir / "test001.png"
        test_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
        test_lbl = lbl_dir / "test001.txt"
        # Mixed label: class 0 (old), class 3 (new)
        test_lbl.write_text("0 0.5 0.5 0.1 0.1\n3 0.3 0.3 0.2 0.2\n", encoding="utf-8")

        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            f"{test_img},{test_lbl},incremental,incremental_round_1,3,IR,air\n",
            encoding="utf-8",
        )

        output = tmp_path / "proxy_data.yaml"
        result = build_proxy_data_yaml(
            manifest_path=manifest,
            output_path=output,
            new_class_ids={3},
            old_class_ids={0, 1, 2},
            stage_filter={"incremental_round_1"},
        )

        assert result["train_images"] == 1

        # Check that proxy label file was created and only has class 3
        proxy_dir = tmp_path / "proxy_dataset" / "labels" / "train"
        assert proxy_dir.is_dir()
        proxy_labels = list(proxy_dir.glob("*.txt"))
        assert len(proxy_labels) == 1
        content = proxy_labels[0].read_text(encoding="utf-8")
        lines = [l.strip() for l in content.splitlines() if l.strip()]
        assert len(lines) == 1
        assert lines[0].startswith("3 ")

        isolated_image = tmp_path / "proxy_dataset" / "images" / "train" / "test001.png"
        assert isolated_image.is_file()
        assert isolated_image.as_posix() in (tmp_path / "proxy_dataset" / "train_list.txt").read_text(encoding="utf-8")

    def test_rejects_malformed_or_undeclared_label_classes(self, tmp_path):
        """Official incremental data must fail closed on unusable YOLO labels."""
        from incremental.data_config import build_proxy_data_yaml

        image_dir = tmp_path / "images" / "incremental"
        label_dir = tmp_path / "labels" / "incremental"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        image_path = image_dir / "sample.png"
        image_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
        label_path = label_dir / "sample.txt"
        label_path.write_text("9 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        manifest = tmp_path / "manifest.csv"
        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            f"{image_path},{label_path},incremental,incremental_round_1,3,IR,air\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="not declared"):
            build_proxy_data_yaml(
                manifest_path=manifest,
                output_path=tmp_path / "data.yaml",
                old_class_ids={0, 1, 2},
                new_class_ids={3},
                stage_filter={"incremental_round_1"},
            )


# ---------------------------------------------------------------------------
# train_incremental CLI — dry-run and error paths
# ---------------------------------------------------------------------------


class TestTrainIncrementalCLI:
    def test_dry_run_with_valid_config(self, tmp_path, monkeypatch):
        """--dry-run validates config without loading model."""
        import yaml as _yaml

        # Switch CWD to tmp_path so relative paths don't leak
        monkeypatch.chdir(tmp_path)

        config_dir = tmp_path / "incremental" / "configs"
        config_dir.mkdir(parents=True)
        config_path = config_dir / "test_config.yaml"
        config = {
            "experiment": {
                "name": "test",
                "method": "kd_lwf",
                "seed": 42,
                "data_version": "proxy_v1",
                "proxy_split": {
                    "old_class_ids": [0, 1, 2],
                    "new_class_ids": [3],
                },
            },
            "training": {
                "epochs": 1,
                "batch_size": 2,
                "learning_rate": 0.001,
                "weight_decay": 0.0005,
                "kd_temperature": 3.0,
                "kd_alpha": 0.5,
                "device": "cpu",
                "imgsz": 640,
            },
            "incremental_data": {
                "manifest": "docs/incremental_split_manifest.csv",
                "class_filter": [3],
                "stage_filter": ["incremental_round_1"],
            },
            "base_model": {
                "checkpoint": None,
                "detector_id": "det_ir",
                "model_version": "det_ir_v1",
                "class_count": 4,
            },
            "output": {"dir": str(tmp_path / "output")},
        }
        config_path.write_text(_yaml.safe_dump(config), encoding="utf-8")

        from incremental.train_incremental import main

        main(["--config", str(config_path), "--dry-run"])
        # Should complete without error

    def test_missing_config_file_raises(self):
        from incremental.train_incremental import main

        with pytest.raises(SystemExit):
            main(["--config", "/nonexistent/config.yaml"])

    def test_class_filter_contains_old_ids_raises(self, tmp_path, monkeypatch):
        import yaml as _yaml

        monkeypatch.chdir(tmp_path)

        config_dir = tmp_path / "incremental" / "configs"
        config_dir.mkdir(parents=True)
        config_path = config_dir / "bad_config.yaml"
        config = {
            "experiment": {
                "name": "test",
                "method": "kd_lwf",
                "seed": 42,
                "data_version": "proxy_v1",
                "proxy_split": {
                    "old_class_ids": [0, 1],
                    "new_class_ids": [2],
                },
            },
            "incremental_data": {"class_filter": [0]},  # old class!
            "base_model": {},
            "output": {"dir": str(tmp_path / "output")},
        }
        config_path.write_text(_yaml.safe_dump(config), encoding="utf-8")

        from incremental.train_incremental import main

        with pytest.raises(SystemExit):
            main(["--config", str(config_path), "--dry-run"])

    def test_missing_base_checkpoint_raises(self, tmp_path, monkeypatch):
        import yaml as _yaml

        monkeypatch.chdir(tmp_path)

        config_dir = tmp_path / "incremental" / "configs"
        config_dir.mkdir(parents=True)
        config_path = config_dir / "test_config.yaml"
        config = {
            "experiment": {
                "name": "test",
                "method": "kd_lwf",
                "seed": 42,
                "data_version": "proxy_v1",
                "proxy_split": {
                    "old_class_ids": [0, 1],
                    "new_class_ids": [2],
                },
            },
            "incremental_data": {"class_filter": [2]},
            "base_model": {"checkpoint": None},
            "output": {"dir": str(tmp_path / "output")},
        }
        config_path.write_text(_yaml.safe_dump(config), encoding="utf-8")

        from incremental.train_incremental import main

        with pytest.raises(SystemExit):
            main(["--config", str(config_path)])

    def test_synthetic_smoke_flag_accepted(self, tmp_path, monkeypatch):
        """--synthetic-smoke flag is accepted at CLI parse time."""
        import yaml as _yaml

        monkeypatch.chdir(tmp_path)

        config_dir = tmp_path / "incremental" / "configs"
        config_dir.mkdir(parents=True)
        config_path = config_dir / "test_config.yaml"
        config = {
            "experiment": {
                "name": "test",
                "method": "kd_lwf",
                "seed": 42,
                "data_version": "proxy_v1",
                "proxy_split": {
                    "old_class_ids": [0, 1, 2],
                    "new_class_ids": [3],
                },
            },
            "training": {
                "epochs": 1,
                "batch_size": 2,
                "learning_rate": 0.001,
                "weight_decay": 0.0005,
                "kd_temperature": 3.0,
                "kd_alpha": 0.5,
                "device": "cpu",
                "imgsz": 640,
            },
            "incremental_data": {
                "manifest": "docs/incremental_split_manifest.csv",
                "class_filter": [3],
                "stage_filter": ["incremental_round_1"],
            },
            "base_model": {
                "checkpoint": None,
                "detector_id": "det_ir",
                "model_version": "det_ir_v1",
                "class_count": 4,
            },
            "output": {"dir": str(tmp_path / "output")},
        }
        config_path.write_text(_yaml.safe_dump(config), encoding="utf-8")

        from incremental.train_incremental import main

        # --dry-run --synthetic-smoke should validate config and return
        # without trying to load the model
        main(["--config", str(config_path), "--dry-run", "--synthetic-smoke"])

    def test_real_training_without_checkpoint_fails(self, tmp_path, monkeypatch):
        """Without --synthetic-smoke, missing checkpoint raises SystemExit."""
        import yaml as _yaml

        monkeypatch.chdir(tmp_path)

        config_dir = tmp_path / "incremental" / "configs"
        config_dir.mkdir(parents=True)
        config_path = config_dir / "test_config.yaml"
        config = {
            "experiment": {
                "name": "test",
                "method": "kd_lwf",
                "seed": 42,
                "data_version": "proxy_v1",
                "proxy_split": {
                    "old_class_ids": [0, 1, 2],
                    "new_class_ids": [3],
                },
            },
            "incremental_data": {"class_filter": [3]},
            "base_model": {"checkpoint": None},
            "output": {"dir": str(tmp_path / "output")},
        }
        config_path.write_text(_yaml.safe_dump(config), encoding="utf-8")

        from incremental.train_incremental import main

        with pytest.raises(SystemExit):
            main(["--config", str(config_path)])  # no --synthetic-smoke → fails


# ---------------------------------------------------------------------------
# _sha256_hex helper
# ---------------------------------------------------------------------------


class TestSHA256Helper:
    def test_sha256_of_file(self, tmp_path):
        from incremental.train_incremental import _sha256_hex

        f = tmp_path / "test.bin"
        f.write_bytes(b"hello world")
        h = _sha256_hex(f)
        assert len(h) == 64
        # Known SHA256 of "hello world"
        assert h == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"

    def test_sha256_empty_file(self, tmp_path):
        from incremental.train_incremental import _sha256_hex

        f = tmp_path / "empty.bin"
        f.write_bytes(b"")
        h = _sha256_hex(f)
        assert len(h) == 64
        # Known SHA256 of empty file
        assert h == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


# ---------------------------------------------------------------------------
# Real Ultralytics Detect head smoke test
# ---------------------------------------------------------------------------


class TestRealUltralyticsDetectHead:
    """Verify head extension against a real Ultralytics Detect module.

    These tests require ``ultralytics`` to be installed; they skip
    gracefully when it is not available (CI / lightweight envs).

    In YOLOv8 Detect:
    * ``cv2`` = bbox/DFL regression head (output = 4 * reg_max).
    * ``cv3`` = classification head (output = nc).
    * ``cv3[i][-1]`` is the last ``Conv2d`` in the Sequential whose
      ``out_channels`` equals ``nc`` — this is what we extend.
    """

    @pytest.fixture
    def real_detect(self):
        """Build a real Ultralytics YOLOv8 Detect head."""
        ultralytics = pytest.importorskip("ultralytics")
        from ultralytics.nn.modules import Detect

        detect = Detect(nc=4, ch=(64,))
        return detect

    @staticmethod
    def _last_class_conv(detect) -> torch.Tensor:
        """Return the weight tensor of the last Conv2d in cv3[0]."""
        # cv3[0] is a Sequential whose last child is nn.Conv2d(nc, kernel=1).
        seq = detect.cv3[0]
        # Find the last Conv2d in the Sequential
        for mod in reversed(list(seq.children())):
            if isinstance(mod, nn.Conv2d):
                return mod.weight
        raise AssertionError("No Conv2d found in cv3[0]")

    def test_real_detect_nc_updated(self, real_detect):
        """Detect.nc must be updated to old+new after extension."""
        old_nc = real_detect.nc
        old_no = real_detect.no
        assert old_nc == 4

        class _Wrapper(nn.Module):
            def __init__(self, detect):
                super().__init__()
                self.detect = detect

        wrapper = _Wrapper(real_detect)
        extend_yolo_head(wrapper, old_class_count=4, added_class_count=2)

        assert real_detect.nc == 6
        # no = nc + reg_portion; reg_portion = old_no - old_nc (unchanged).
        expected_no = old_no + 2  # +added_class_count
        assert real_detect.no == expected_no, (
            f"no should be {expected_no} (old_no={old_no} + 2 new classes), "
            f"got {real_detect.no}"
        )

    def test_real_detect_cv3_out_channels_increased(self, real_detect):
        """cv3 classification conv out_channels must increase by added_class_count."""
        old_nc = real_detect.nc

        # Find last Conv2d in cv3[0] and check its out_channels
        seq = real_detect.cv3[0]
        last_conv = [m for m in seq.children() if isinstance(m, nn.Conv2d)][-1]
        old_out = last_conv.out_channels
        assert old_out == old_nc

        class _Wrapper(nn.Module):
            def __init__(self, detect):
                super().__init__()
                self.detect = detect

        wrapper = _Wrapper(real_detect)
        extend_yolo_head(wrapper, old_class_count=old_nc, added_class_count=2)

        # Find the new last Conv2d (it was replaced by _extend_conv2d_out_channels)
        seq = real_detect.cv3[0]
        new_last_conv = [m for m in seq.children() if isinstance(m, nn.Conv2d)][-1]
        assert new_last_conv.out_channels == old_out + 2
        assert real_detect.nc == old_nc + 2

    def test_real_detect_new_weights_not_all_zero(self, real_detect):
        """New class channels must be initialised (not all zeros)."""
        old_nc = real_detect.nc
        old_weight = self._last_class_conv(real_detect).clone()

        class _Wrapper(nn.Module):
            def __init__(self, detect):
                super().__init__()
                self.detect = detect

        wrapper = _Wrapper(real_detect)
        extend_yolo_head(wrapper, old_class_count=old_nc, added_class_count=2)

        new_weight = self._last_class_conv(real_detect)
        new_channels = new_weight[old_nc:]
        assert not torch.allclose(
            new_channels, torch.zeros_like(new_channels)
        ), "New class channels should be initialised, not zero"

    def test_real_detect_old_weights_unchanged(self, real_detect):
        """Old class weights must be preserved exactly."""
        old_nc = real_detect.nc
        old_weight = self._last_class_conv(real_detect).clone()

        class _Wrapper(nn.Module):
            def __init__(self, detect):
                super().__init__()
                self.detect = detect

        wrapper = _Wrapper(real_detect)
        extend_yolo_head(wrapper, old_class_count=old_nc, added_class_count=2)

        new_weight = self._last_class_conv(real_detect)
        new_old_channels = new_weight[:old_nc]
        assert torch.allclose(old_weight[:old_nc], new_old_channels)


# ---------------------------------------------------------------------------
# KD loss channel selection tests
# ---------------------------------------------------------------------------


class TestKDChannelSelection:
    """Verify that _compute_yolo_kd_loss uses classification channels only."""

    def test_bbox_channels_do_not_affect_kd(self):
        """Changing bbox/DFL regression channels must not change KD loss."""
        from incremental.train_incremental import _compute_yolo_kd_loss

        old_c = 3
        reg = 64  # pseudonym for 4*reg_max

        # Student: (B, reg + old_c + new_c, H, W)
        sp = [torch.randn(2, reg + old_c + 1, 8, 8)]
        tp = [torch.randn(2, reg + old_c, 8, 8)]

        kd1 = _compute_yolo_kd_loss(sp, tp, old_c, temperature=3.0)

        # Mutate only bbox channels [0:reg], keep class channels identical.
        sp2 = [sp[0].clone()]
        sp2[0][:, :reg] = torch.randn(2, reg, 8, 8)
        tp2 = [tp[0].clone()]

        kd2 = _compute_yolo_kd_loss(sp2, tp2, old_c, temperature=3.0)
        # Because classification channels are unchanged, KD should match.
        # We use a small tolerance since float order may differ slightly.
        assert torch.allclose(kd1, kd2, atol=1e-5), (
            f"KD changed when only bbox channels were modified: {kd1} vs {kd2}"
        )

    def test_old_class_logits_change_affects_kd(self):
        """Changing old-class logits must change the KD loss."""
        from incremental.train_incremental import _compute_yolo_kd_loss

        old_c = 3
        reg = 64

        sp = [torch.randn(2, reg + old_c + 1, 8, 8)]
        tp = [torch.randn(2, reg + old_c, 8, 8)]

        kd1 = _compute_yolo_kd_loss(sp, tp, old_c, temperature=3.0)

        # Mutate old-class channels (last old_c channels of teacher = last old_c channels)
        sp2 = [sp[0].clone()]
        new_c = 1
        # Student old-class channels: [-(old_c+new_c):-new_c]
        sp2[0][:, -(old_c + new_c) : -new_c] = torch.randn(
            2, old_c, 8, 8
        )
        tp2 = [tp[0].clone()]

        kd2 = _compute_yolo_kd_loss(sp2, tp2, old_c, temperature=3.0)
        assert not torch.allclose(kd1, kd2, atol=1e-5), (
            "KD should change when old-class logits are modified"
        )

    def test_new_class_logits_do_not_enter_kd(self):
        """New-class logits must not affect old-class KD loss."""
        from incremental.train_incremental import _compute_yolo_kd_loss

        old_c = 3
        new_c = 2
        reg = 64

        sp = [torch.randn(2, reg + old_c + new_c, 8, 8)]
        tp = [torch.randn(2, reg + old_c, 8, 8)]

        kd1 = _compute_yolo_kd_loss(sp, tp, old_c, temperature=3.0)

        # Mutate only new-class channels (last new_c channels of student)
        sp2 = [sp[0].clone()]
        sp2[0][:, -new_c:] = torch.randn(2, new_c, 8, 8)

        kd2 = _compute_yolo_kd_loss(sp2, tp, old_c, temperature=3.0)
        assert torch.allclose(kd1, kd2, atol=1e-5), (
            f"KD changed when only new-class channels were modified: {kd1} vs {kd2}"
        )

    def test_no_valid_scales_returns_zero_loss(self):
        """When no 4-D prediction pairs exist, return a zero scalar tensor."""
        from incremental.train_incremental import _compute_yolo_kd_loss

        # 2-D tensors are not 4-D → should be skipped → count==0 → return 0.
        sp = [torch.randn(2, 8)]  # not 4-D
        tp = [torch.randn(2, 8)]  # not 4-D
        kd = _compute_yolo_kd_loss(sp, tp, old_class_count=3, temperature=3.0)
        assert kd.ndim == 0
        assert kd.item() == 0.0

    def test_empty_prediction_list_returns_zero_loss(self):
        """Empty prediction list returns scalar zero without error."""
        from incremental.train_incremental import _compute_yolo_kd_loss

        kd = _compute_yolo_kd_loss([], [], old_class_count=3, temperature=3.0)
        assert kd.ndim == 0
        assert kd.item() == 0.0

    def test_teacher_only_has_old_classes_produces_valid_kd(self):
        """Teacher with exactly old_class_count classification channels works."""
        from incremental.train_incremental import _compute_yolo_kd_loss

        old_c = 4
        new_c = 2
        reg = 64

        # Proper YOLO shapes
        sp = [torch.randn(2, reg + old_c + new_c, 8, 8)]
        tp = [torch.randn(2, reg + old_c, 8, 8)]

        kd = _compute_yolo_kd_loss(sp, tp, old_class_count=old_c, temperature=3.0)
        assert kd.ndim == 0
        assert kd.item() > 0

    def test_two_scales_averaged(self):
        """With multiple detection scales, KD is averaged across valid scales."""
        from incremental.train_incremental import _compute_yolo_kd_loss

        old_c = 3
        reg = 64

        sp = [
            torch.randn(2, reg + old_c + 1, 8, 8),
            torch.randn(2, reg + old_c + 1, 16, 16),
        ]
        tp = [
            torch.randn(2, reg + old_c, 8, 8),
            torch.randn(2, reg + old_c, 16, 16),
        ]

        kd = _compute_yolo_kd_loss(sp, tp, old_class_count=old_c, temperature=3.0)
        assert kd.ndim == 0
        assert kd.item() > 0
