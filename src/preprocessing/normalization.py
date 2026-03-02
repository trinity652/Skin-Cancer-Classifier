"""Color normalization and image enhancement for dermoscopic images."""

import cv2
import numpy as np


def shades_of_gray(image: np.ndarray, p: float = 6.0) -> np.ndarray:
    """Apply Shades of Gray color constancy algorithm.

    Generalizes the Gray World assumption using Minkowski norm.
    With p=1: Gray World, p=inf: Max-RGB, p=6: good empirical choice.

    Args:
        image: Input BGR image (uint8).
        p: Minkowski norm parameter.

    Returns:
        Color-corrected image.
    """
    img_float = image.astype(np.float64)

    # Compute Minkowski mean for each channel
    norm = np.power(np.mean(np.power(img_float, p), axis=(0, 1)), 1.0 / p)
    norm = np.maximum(norm, 1e-8)

    # Scale to gray world target
    target = np.mean(norm)
    scale = target / norm

    result = img_float * scale[np.newaxis, np.newaxis, :]
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Operates on the L channel of LAB color space to enhance contrast
    without distorting colors.

    Args:
        image: Input BGR image.
        clip_limit: Threshold for contrast limiting.
        tile_size: Size of grid for local histogram equalization.

    Returns:
        Contrast-enhanced image.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    result = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    return result


def histogram_equalization_lab(image: np.ndarray) -> np.ndarray:
    """Apply histogram equalization on the L channel in LAB space.

    Args:
        image: Input BGR image.

    Returns:
        Enhanced image.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_eq = cv2.equalizeHist(l_channel)
    lab_eq = cv2.merge([l_eq, a_channel, b_channel])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def preprocess_image(
    image: np.ndarray,
    hair_removal: bool = True,
    color_normalization: bool = True,
    contrast_enhancement: bool = True,
) -> np.ndarray:
    """Apply the full preprocessing pipeline to a dermoscopic image.

    Args:
        image: Input BGR image.
        hair_removal: Whether to apply DullRazor hair removal.
        color_normalization: Whether to apply color constancy.
        contrast_enhancement: Whether to apply CLAHE.

    Returns:
        Preprocessed image.
    """
    from src.preprocessing.hair_removal import remove_hair

    result = image.copy()

    if hair_removal:
        result = remove_hair(result)

    if color_normalization:
        result = shades_of_gray(result)

    if contrast_enhancement:
        result = apply_clahe(result)

    return result
