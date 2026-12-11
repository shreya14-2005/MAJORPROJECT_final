"""OpenCV foreground segmentation for single-leaf images.

GrabCut uses foreground/background color models and image boundaries rather
than assuming that leaves are always green. Results are experimental and
should be inspected before interpreting activation-area measurements.
"""

from pathlib import Path

import cv2
import numpy as np


class LeafSegmentationError(ValueError):
    """Raised when a usable single-leaf mask cannot be estimated."""


def _validate_rgb_image(image_rgb):
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3).")
    if image.shape[0] < 16 or image.shape[1] < 16:
        raise ValueError("Image is too small for leaf segmentation.")
    if not np.issubdtype(image.dtype, np.number):
        raise ValueError("Image pixels must be numeric.")
    if not np.all(np.isfinite(image)):
        raise ValueError("Image contains NaN or infinite pixel values.")
    if np.min(image) < 0 or np.max(image) > 255:
        raise ValueError("RGB pixel values must be within [0, 255].")
    return np.asarray(np.rint(image), dtype=np.uint8)


def _largest_filled_component(binary_mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=8,
    )
    if count <= 1:
        raise LeafSegmentationError("Segmentation found no leaf foreground.")

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = np.uint8(labels == largest_label) * 255
    contours, _ = cv2.findContours(
        component,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        raise LeafSegmentationError("Segmentation produced no leaf boundary.")

    filled = np.zeros_like(binary_mask)
    cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    return filled


def segment_leaf(image_rgb, iterations=5, max_dimension=1024):
    """Return a single-leaf binary mask (255=leaf, 0=background).

    GrabCut starts with a small probable-background border and models the
    foreground and background colors from the image. Large inputs are
    downscaled for segmentation and restored with nearest-neighbor sampling.
    """
    image = _validate_rgb_image(image_rgb)
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer.")
    if (
        isinstance(max_dimension, bool)
        or not isinstance(max_dimension, int)
        or max_dimension < 16
    ):
        raise ValueError("max_dimension must be an integer of at least 16.")
    if float(np.std(image)) < 1.0:
        raise LeafSegmentationError(
            "Image has insufficient visual contrast to identify a leaf boundary."
        )

    original_height, original_width = image.shape[:2]
    scale = min(1.0, max_dimension / max(original_height, original_width))
    if scale < 1.0:
        working_width = max(16, int(round(original_width * scale)))
        working_height = max(16, int(round(original_height * scale)))
        working_image = cv2.resize(
            image,
            (working_width, working_height),
            interpolation=cv2.INTER_AREA,
        )
    else:
        working_image = image.copy()

    height, width = working_image.shape[:2]
    margin_x = max(1, int(round(width * 0.025)))
    margin_y = max(1, int(round(height * 0.025)))
    rectangle_width = width - 2 * margin_x
    rectangle_height = height - 2 * margin_y
    if rectangle_width < 2 or rectangle_height < 2:
        raise LeafSegmentationError("Image does not contain a usable foreground region.")

    mask = np.zeros((height, width), dtype=np.uint8)
    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(
            working_image,
            mask,
            (margin_x, margin_y, rectangle_width, rectangle_height),
            background_model,
            foreground_model,
            iterations,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error as error:
        raise LeafSegmentationError(
            f"OpenCV could not estimate the leaf boundary: {error}"
        ) from error

    foreground = np.uint8(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    ) * 255
    if min(height, width) >= 5:
        foreground = cv2.morphologyEx(
            foreground,
            cv2.MORPH_CLOSE,
            np.ones((3, 3), dtype=np.uint8),
        )
        foreground = cv2.morphologyEx(
            foreground,
            cv2.MORPH_OPEN,
            np.ones((3, 3), dtype=np.uint8),
        )

    leaf_mask = _largest_filled_component(foreground)
    leaf_ratio = float(np.count_nonzero(leaf_mask)) / leaf_mask.size
    if leaf_ratio < 0.01:
        raise LeafSegmentationError(
            "Estimated leaf region is too small to measure reliably."
        )
    if leaf_ratio > 0.95:
        raise LeafSegmentationError(
            "Segmentation could not distinguish the leaf from the image background."
        )

    if scale < 1.0:
        leaf_mask = cv2.resize(
            leaf_mask,
            (original_width, original_height),
            interpolation=cv2.INTER_NEAREST,
        )
    return np.uint8(leaf_mask > 0) * 255


def save_leaf_mask(mask, output_path):
    """Save a validated binary leaf mask as an 8-bit grayscale PNG."""
    binary = np.asarray(mask)
    if binary.ndim != 2 or binary.size == 0:
        raise ValueError("Leaf mask must be a non-empty 2D array.")
    if not np.all(np.isfinite(binary)):
        raise ValueError("Leaf mask contains NaN or infinite values.")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mask_image = np.uint8(binary > 0) * 255
    if not cv2.imwrite(str(path), mask_image):
        raise OSError(f"Could not save leaf mask to {path}.")
    return path
