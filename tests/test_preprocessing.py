"""Tests for image preprocessing components."""

import numpy as np
import pytest

from src.preprocessing.hair_removal import remove_hair
from src.preprocessing.normalization import apply_clahe, histogram_equalization_lab, shades_of_gray


class TestHairRemoval:
    """Test DullRazor hair removal algorithm."""

    def test_output_shape_matches_input(self):
        """Hair removal should preserve image dimensions."""
        image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        result = remove_hair(image)
        assert result.shape == image.shape

    def test_output_dtype(self):
        """Output should be uint8."""
        image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        result = remove_hair(image)
        assert result.dtype == np.uint8

    def test_custom_kernel_sizes(self):
        """Should work with custom kernel sizes."""
        image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        result = remove_hair(image, kernel_sizes=[5, 11])
        assert result.shape == image.shape

    def test_does_not_modify_input(self):
        """Input image should not be modified."""
        image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        original = image.copy()
        remove_hair(image)
        np.testing.assert_array_equal(image, original)


class TestColorNormalization:
    """Test color normalization methods."""

    def test_shades_of_gray_output_shape(self):
        """Color constancy should preserve shape."""
        image = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        result = shades_of_gray(image)
        assert result.shape == image.shape

    def test_shades_of_gray_output_range(self):
        """Output should be in valid uint8 range."""
        image = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        result = shades_of_gray(image)
        assert result.min() >= 0
        assert result.max() <= 255

    def test_clahe_output_shape(self):
        """CLAHE should preserve shape."""
        image = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        result = apply_clahe(image)
        assert result.shape == image.shape

    def test_clahe_output_dtype(self):
        """CLAHE output should be uint8."""
        image = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        result = apply_clahe(image)
        assert result.dtype == np.uint8

    def test_histogram_equalization_shape(self):
        """Histogram equalization should preserve shape."""
        image = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        result = histogram_equalization_lab(image)
        assert result.shape == image.shape

    def test_clahe_enhances_contrast(self):
        """CLAHE should increase image contrast (std dev)."""
        # Create a low-contrast image
        image = np.full((200, 200, 3), 128, dtype=np.uint8)
        image[:100, :, :] = 120
        image[100:, :, :] = 136

        result = apply_clahe(image)
        assert np.std(result) >= np.std(image) - 1  # Allow small tolerance
