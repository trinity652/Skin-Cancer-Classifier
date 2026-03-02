"""Tests for data pipeline components."""

import numpy as np
import pytest
import torch

from src.data.augmentation import get_train_transforms, get_val_transforms
from src.data.sampler import get_class_weights, get_weighted_sampler


class TestAugmentations:
    """Test augmentation pipelines."""

    def test_train_transforms_output_shape(self):
        """Training transforms should produce correct tensor shape."""
        transform = get_train_transforms(image_size=224)
        dummy_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        result = transform(image=dummy_image)
        assert result["image"].shape == (3, 224, 224)

    def test_val_transforms_output_shape(self):
        """Validation transforms should produce correct tensor shape."""
        transform = get_val_transforms(image_size=224)
        dummy_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        result = transform(image=dummy_image)
        assert result["image"].shape == (3, 224, 224)

    def test_transforms_different_sizes(self):
        """Transforms should work with different image sizes."""
        for size in [128, 224, 384]:
            transform = get_val_transforms(image_size=size)
            dummy_image = np.random.randint(0, 255, (500, 500, 3), dtype=np.uint8)
            result = transform(image=dummy_image)
            assert result["image"].shape == (3, size, size)

    def test_transforms_output_type(self):
        """Transforms should output PyTorch tensors."""
        transform = get_val_transforms(image_size=224)
        dummy_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        result = transform(image=dummy_image)
        assert isinstance(result["image"], torch.Tensor)


class TestSampler:
    """Test class-balanced sampling."""

    def test_weighted_sampler_length(self):
        """Sampler should have same length as dataset."""
        labels = [0, 0, 0, 0, 0, 1, 1, 2]
        sampler = get_weighted_sampler(labels, num_classes=3)
        assert len(sampler) == len(labels)

    def test_class_weights_shape(self):
        """Class weights should have correct shape."""
        labels = [0, 0, 0, 1, 1, 2]
        weights = get_class_weights(labels, num_classes=3)
        assert weights.shape == (3,)

    def test_class_weights_inverse_frequency(self):
        """Minority classes should have higher weights."""
        labels = [0] * 100 + [1] * 10 + [2] * 1
        weights = get_class_weights(labels, num_classes=3)
        assert weights[2] > weights[1] > weights[0]

    def test_class_weights_dtype(self):
        """Weights should be float32."""
        labels = [0, 1, 2]
        weights = get_class_weights(labels, num_classes=3)
        assert weights.dtype == torch.float32
