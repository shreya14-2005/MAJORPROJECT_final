"""Experimental activation-area calculations and category labels."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExperimentalCategories:
    """Configurable percentage boundaries, not validated disease severities."""

    low_max_percentage: float = 10.0
    moderate_max_percentage: float = 30.0

    def __post_init__(self):
        low = float(self.low_max_percentage)
        moderate = float(self.moderate_max_percentage)
        if (
            not np.isfinite(low)
            or not np.isfinite(moderate)
            or low < 0.0
            or moderate <= low
            or moderate > 100.0
        ):
            raise ValueError(
                "Category boundaries must satisfy 0 <= low < moderate <= 100."
            )


DEFAULT_CATEGORIES = ExperimentalCategories()
CATEGORY_NOTICE = (
    "Experimental Grad-CAM activation-area category; not a validated "
    "disease or nutrient-severity category."
)


def calculate_activation_area(leaf_mask, highlighted_leaf_mask):
    """Return leaf pixels, activated leaf pixels, and their percentage."""
    leaf = np.asarray(leaf_mask)
    highlighted = np.asarray(highlighted_leaf_mask)
    if leaf.ndim != 2 or highlighted.ndim != 2:
        raise ValueError("Leaf and activation masks must both be 2D arrays.")
    if leaf.shape != highlighted.shape:
        raise ValueError("Leaf and activation masks must have matching dimensions.")
    if leaf.size == 0:
        raise ValueError("Leaf and activation masks must not be empty.")
    if not np.all(np.isfinite(leaf)) or not np.all(np.isfinite(highlighted)):
        raise ValueError("Masks contain NaN or infinite values.")

    leaf_pixels = leaf > 0
    total_leaf_pixels = int(np.count_nonzero(leaf_pixels))
    if total_leaf_pixels == 0:
        raise ValueError("Cannot calculate activation area from an empty leaf mask.")
    highlighted_leaf_pixels = int(
        np.count_nonzero(leaf_pixels & (highlighted > 0))
    )
    percentage = (highlighted_leaf_pixels / total_leaf_pixels) * 100.0
    return total_leaf_pixels, highlighted_leaf_pixels, percentage


def classify_experimental_activation_area(
    percentage,
    categories=DEFAULT_CATEGORIES,
):
    """Assign configurable Low/Moderate/High experimental area labels."""
    if isinstance(percentage, bool):
        raise ValueError("Activation area percentage must be within [0, 100].")
    try:
        value = float(percentage)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Activation area percentage must be within [0, 100]."
        ) from error
    if not np.isfinite(value) or not 0.0 <= value <= 100.0:
        raise ValueError("Activation area percentage must be within [0, 100].")
    if not isinstance(categories, ExperimentalCategories):
        raise TypeError("categories must be an ExperimentalCategories value.")

    if value <= categories.low_max_percentage:
        return "Low"
    if value <= categories.moderate_max_percentage:
        return "Moderate"
    return "High"
