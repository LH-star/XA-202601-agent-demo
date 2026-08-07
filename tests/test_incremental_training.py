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

        # Higher temperature → softer distribution → lower KL divergence
        assert loss_high.item() < loss_low.item()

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

    def test_rejects_old_class_ids_in_class_filter(self):
        from incremental.train_incremental import _assert_no_base_train_references

        config = {
            "experiment": {"proxy_split": {"old_class_ids": [0, 1, 2], "new_class_ids": [3]}},
            "incremental_data": {"class_filter": [0, 3]},  # 0 is old!
        }
        with pytest.raises(SystemExit):
            _assert_no_base_train_references(config)

    def test_allows_only_new_class_ids(self):
        from incremental.train_incremental import _assert_no_base_train_references

        config = {
            "experiment": {"proxy_split": {"old_class_ids": [0, 1, 2], "new_class_ids": [3]}},
            "incremental_data": {"class_filter": [3]},
        }
        _assert_no_base_train_references(config)  # No exception

    def test_allows_empty_class_filter(self):
        from incremental.train_incremental import _assert_no_base_train_references

        config = {
            "experiment": {"proxy_split": {"old_class_ids": [0, 1], "new_class_ids": [2, 3]}},
            "incremental_data": {"class_filter": []},
        }
        _assert_no_base_train_references(config)


# ---------------------------------------------------------------------------
# data_config tests (build_proxy_data_yaml)
# ---------------------------------------------------------------------------


class TestBuildProxyDataYAML:
    def test_builds_yaml_with_mock_manifest(self, tmp_path):
        """build_proxy_data_yaml writes a valid YAML for a synthetic manifest."""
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

        manifest.write_text(
            "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
            f"{test_img},{lbl / 'test001.txt'},train,base_train,3,IR,air\n",
            encoding="utf-8",
        )

        output = tmp_path / "proxy_data.yaml"
        result = build_proxy_data_yaml(
            manifest_path=manifest,
            output_path=output,
            new_class_ids={3},
            old_class_ids={0, 1, 2},
            stage_filter={"base_train"},
        )

        assert result["train_images"] == 1
        assert result["total_classes"] == 4
        assert result["old_class_count"] == 3
        assert result["new_class_count"] == 1
        assert output.is_file()

        # Verify YAML content
        data = _yaml.safe_load(output.read_text(encoding="utf-8"))
        assert data["nc"] == 4
        assert data["proxy_experiment"] is True
        assert data["old_class_ids"] == [0, 1, 2]
        assert data["new_class_ids"] == [3]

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
            stage_filter={"base_train"},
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
            stage_filter={"base_train"},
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
            "/nonexistent/path/img.png,/nonexistent/path/label.txt,train,base_train,3,IR,air\n",
            encoding="utf-8",
        )

        output = tmp_path / "proxy_data.yaml"
        result = build_proxy_data_yaml(
            manifest_path=manifest,
            output_path=output,
            new_class_ids={3},
            stage_filter={"base_train"},
        )
        assert result["train_images"] == 0
        assert len(result["missing"]) == 1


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
                "stage_filter": ["base_train"],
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
