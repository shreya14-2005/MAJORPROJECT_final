"""Threshold existing Grad-CAM heatmaps for experimental area calculations."""

import numpy as np


DEFAULT_THRESHOLDS = (0.3, 0.4, 0.5, 0.6)


def normalize_heatmap(heatmap):
    """Validate and min-max normalize a 2D heatmap to [0, 1]."""
    values = np.asarray(heatmap, dtype=np.float32)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("Grad-CAM heatmap must be a non-empty 2D array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Grad-CAM heatmap contains NaN or infinite values.")

    minimum = float(np.min(values))
    maximum = float(np.max(values))
    value_range = maximum - minimum
    if value_range <= 1e-12:
        raise ValueError("Grad-CAM heatmap is constant and cannot be normalized.")
    normalized = (values - minimum) / value_range
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def validate_threshold(threshold):
    """Return a valid activation threshold in the inclusive range [0, 1]."""
    if isinstance(threshold, bool):
        raise ValueError("Grad-CAM threshold must be a number in [0, 1].")
    try:
        value = float(threshold)
    except (TypeError, ValueError) as error:
        raise ValueError("Grad-CAM threshold must be a number in [0, 1].") from error
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Grad-CAM threshold must be a finite number in [0, 1].")
    return value


def create_activation_mask(normalized_heatmap, threshold):
    """Create a binary mask of heatmap pixels at or above the threshold."""
    values = np.asarray(normalized_heatmap, dtype=np.float32)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("Normalized heatmap must be a non-empty 2D array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Normalized heatmap contains NaN or infinite values.")
    if np.min(values) < 0.0 or np.max(values) > 1.0:
        raise ValueError("Normalized heatmap values must be within [0, 1].")
    threshold_value = validate_threshold(threshold)
    return np.uint8(values >= threshold_value) * 255


def intersect_with_leaf(activation_mask, leaf_mask):
    """Keep activated pixels only where the estimated leaf mask is present."""
    activation = np.asarray(activation_mask)
    leaf = np.asarray(leaf_mask)
    if activation.ndim != 2 or leaf.ndim != 2:
        raise ValueError("Activation and leaf masks must both be 2D arrays.")
    if activation.shape != leaf.shape:
        raise ValueError("Activation and leaf masks must have matching dimensions.")
    if activation.size == 0:
        raise ValueError("Activation and leaf masks must not be empty.")
    if not np.all(np.isfinite(activation)) or not np.all(np.isfinite(leaf)):
        raise ValueError("Masks contain NaN or infinite values.")
    return np.uint8((activation > 0) & (leaf > 0)) * 255


def threshold_sweep(normalized_heatmap, leaf_mask, thresholds=DEFAULT_THRESHOLDS):
    """Measure highlighted leaf pixels at several configurable thresholds."""
    values = tuple(validate_threshold(item) for item in thresholds)
    if not values:
        raise ValueError("At least one threshold is required.")
    if len(set(values)) != len(values):
        raise ValueError("Threshold sweep values must be unique.")

    leaf = np.asarray(leaf_mask)
    if leaf.ndim != 2 or leaf.size == 0:
        raise ValueError("Leaf mask must be a non-empty 2D array.")
    total_leaf_pixels = int(np.count_nonzero(leaf))
    if total_leaf_pixels == 0:
        raise ValueError("Cannot sweep thresholds for an empty leaf mask.")

    results = []
    for threshold in values:
        activation = create_activation_mask(normalized_heatmap, threshold)
        highlighted = intersect_with_leaf(activation, leaf)
        highlighted_pixels = int(np.count_nonzero(highlighted))
        results.append(
            {
                "threshold": threshold,
                "highlighted_leaf_pixels": highlighted_pixels,
                "activation_area_percentage": (
                    highlighted_pixels / total_leaf_pixels
                )
                * 100.0,
            }
        )
    return results
