"""Shared pixel preprocessing for formal scene training and inference."""

from __future__ import annotations

from torchvision import transforms


FORMAL_SCENE_INPUT_SIZE = (224, 224)


def build_scene_evaluation_transform() -> transforms.Compose:
    """Return the deterministic grayscale tensor contract used outside training."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize(FORMAL_SCENE_INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )


def build_scene_train_transform() -> transforms.Compose:
    """Return the train-only augmentation followed by the formal tensor contract."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize(FORMAL_SCENE_INPUT_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
