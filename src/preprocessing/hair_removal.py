"""DullRazor algorithm for hair artifact removal in dermoscopic images."""

import cv2
import numpy as np


def remove_hair(image: np.ndarray, kernel_sizes: list[int] | None = None) -> np.ndarray:
    """Remove hair artifacts from dermoscopic images using DullRazor algorithm.

    The algorithm works by:
    1. Converting to grayscale
    2. Applying blackhat morphological filter to detect dark hair-like structures
    3. Thresholding to create a binary hair mask
    4. Inpainting the masked regions to restore the underlying skin

    Args:
        image: Input BGR image as numpy array.
        kernel_sizes: List of kernel sizes for morphological operations.
            Larger kernels detect thicker hair. Default: [9, 15, 25].

    Returns:
        Image with hair artifacts removed.
    """
    if kernel_sizes is None:
        kernel_sizes = [9, 15, 25]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Combine masks from multiple kernel sizes to detect hair of varying thickness
    combined_mask = np.zeros_like(gray)

    for ksize in kernel_sizes:
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (ksize, ksize))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

        _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
        combined_mask = cv2.bitwise_or(combined_mask, mask)

    # Clean up the mask with morphological closing
    close_kernel = cv2.getStructuringElement(cv2.MORPH_DILATE, (3, 3))
    combined_mask = cv2.dilate(combined_mask, close_kernel, iterations=1)

    # Inpaint the hair regions
    result = cv2.inpaint(image, combined_mask, inpaintRadius=6, flags=cv2.INPAINT_TELEA)

    return result


def batch_remove_hair(images: list[np.ndarray]) -> list[np.ndarray]:
    """Apply hair removal to a batch of images.

    Args:
        images: List of BGR images.

    Returns:
        List of processed images with hair removed.
    """
    return [remove_hair(img) for img in images]
