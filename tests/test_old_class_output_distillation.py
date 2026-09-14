"""The formal KD path must directly protect old classifier outputs."""
import copy

import pytest
import torch


def test_old_output_loss_updates_student_not_teacher():
    from incremental.output_distillation import old_class_output_loss

    teacher = torch.tensor([[[3.0, -5.0], [1.0, -5.0]]], requires_grad=True)
    student = torch.zeros(1, 4, 2, requires_grad=True)
    loss, anchors = old_class_output_loss(student, teacher)
    loss.backward()
    assert anchors == 1
    assert loss.item() > 0
    assert teacher.grad is None
    assert torch.all(student.grad[:, :2, 0] < 0)
    assert torch.count_nonzero(student.grad[:, 2:]) == 0
    assert torch.count_nonzero(student.grad[:, :, 1]) == 0


def test_matching_logits_and_empty_foreground_are_safe():
    from incremental.output_distillation import old_class_output_loss

    teacher = torch.full((1, 2, 3), -20.0)
    student = torch.zeros(1, 4, 3, requires_grad=True)
    loss, anchors = old_class_output_loss(student, teacher)
    assert anchors == 0
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(student.grad) == 0
    teacher.fill_(2.0)
    same = teacher.clone().requires_grad_()
    loss, anchors = old_class_output_loss(same, teacher)
    assert anchors == 3
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_invalid_alignment_fails_closed():
    from incremental.output_distillation import old_class_output_loss

    with pytest.raises(ValueError, match="aligned"):
        old_class_output_loss(torch.zeros(1, 6, 2), torch.zeros(1, 4, 3))
    with pytest.raises(ValueError, match="finite"):
        old_class_output_loss(torch.full((1, 6, 2), float('nan')), torch.zeros(1, 4, 2))


def test_real_wrapper_protects_old_head_and_freezes_teacher():
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    from incremental.distillation import extend_yolo_head
    from incremental.output_distillation import OldClassDistillationModel

    torch.set_num_threads(2)
    torch.manual_seed(7)
    teacher = DetectionModel('yolov8n.yaml', nc=4, verbose=False).float()
    for branch in teacher.model[-1].cv3:
        branch[-1].bias.data.fill_(2.0)
    student = copy.deepcopy(teacher)
    extend_yolo_head(student, 4, 2)
    for branch in student.model[-1].cv3:
        branch[-1].bias.data[:4].sub_(1.0)
    student.args = get_cfg(overrides={'imgsz': 64, 'dis': 0.5})
    wrapper = OldClassDistillationModel(teacher, student).train()
    batch = {'img': torch.rand(2, 3, 64, 64), 'batch_idx': torch.tensor([0, 1]),
             'cls': torch.tensor([[5.0], [4.0]]),
             'bboxes': torch.tensor([[0.5, 0.5, 0.2, 0.2]] * 2)}
    before = {k: v.clone() for k, v in teacher.state_dict().items()}
    losses, items = wrapper.loss(batch)
    assert items['old_cls_loss'].item() > 0
    assert wrapper.old_class_active_anchors > 0
    biases = [branch[-1].bias for branch in student.model[-1].cv3]
    gradients = torch.autograd.grad(losses[-1], biases, retain_graph=True)
    assert any(torch.count_nonzero(g[:4]) for g in gradients)
    assert all(torch.count_nonzero(g[4:]) == 0 for g in gradients)
    losses.sum().backward()
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    assert all(torch.equal(before[k], v) for k, v in teacher.state_dict().items())


def test_trainer_normalizes_imgsz_before_wrapping(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ultralytics.cfg import get_cfg
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.nn.tasks import DetectionModel
    from incremental.distillation import extend_yolo_head
    from incremental.ultralytics_kd import build_incremental_trainer, DistillationEvidence

    model = DetectionModel('yolov8n.yaml', nc=4, verbose=False)
    teacher = tmp_path / 'teacher.pt'
    torch.save({'model': copy.deepcopy(model)}, teacher)
    extend_yolo_head(model, 4, 2)
    trainer = object.__new__(build_incremental_trainer(model, DistillationEvidence()))
    trainer.model = model
    trainer.args = get_cfg(overrides={'imgsz': 65, 'dis': 0.5, 'distill_model': str(teacher)})
    def set_attributes(self):
        self.model.args = self.args
    monkeypatch.setattr(DetectionTrainer, 'set_model_attributes', set_attributes)
    trainer.set_model_attributes()
    assert trainer.args.imgsz == 96
    assert trainer.model.student_model is model
