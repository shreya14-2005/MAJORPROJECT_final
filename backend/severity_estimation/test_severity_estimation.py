"""Unit tests using generated fixtures, not biological disease validation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from severity_estimation.gradcam_thresholding import (
    DEFAULT_THRESHOLDS,
    create_activation_mask,
    intersect_with_leaf,
    normalize_heatmap,
    threshold_sweep,
)
from severity_estimation.leaf_segmentation import (
    LeafSegmentationError,
    segment_leaf,
)
from severity_estimation.severity_calculator import (
    ExperimentalCategories,
    calculate_activation_area,
    classify_experimental_activation_area,
)
from severity_estimation.severity_pipeline import (
    run_nutrient_severity_pipeline,
    run_severity_pipeline,
)


def synthetic_leaf(background, leaf_color, brightness=1.0, seed=10):
    """Create a textured background and a non-green single-leaf fixture."""
    height, width = 240, 320
    rng = np.random.default_rng(seed)
    base = np.empty((height, width, 3), dtype=np.float32)
    vertical = np.linspace(0.82, 1.12, height, dtype=np.float32)[:, None, None]
    base[:] = np.asarray(background, dtype=np.float32)[None, None, :] * vertical
    noise = rng.normal(0.0, 3.0, base.shape).astype(np.float32)
    image = np.uint8(np.clip(base * brightness + noise, 0, 255))

    polygon = np.asarray(
        [
            [28, 132],
            [78, 105],
            [136, 82],
            [194, 73],
            [252, 92],
            [294, 119],
            [249, 143],
            [191, 165],
            [130, 180],
            [75, 159],
        ],
        dtype=np.int32,
    )
    leaf = np.uint8(np.clip(np.asarray(leaf_color) * brightness, 0, 255))
    cv2.fillPoly(image, [polygon], color=tuple(int(value) for value in leaf))
    vein = np.uint8(np.clip(leaf.astype(np.int16) + 35, 0, 255))
    cv2.polylines(
        image,
        [polygon[[0, 2, 4, 6, 8]]],
        False,
        color=tuple(int(value) for value in vein),
        thickness=2,
    )
    return image


class LeafSegmentationTests(unittest.TestCase):
    def test_segmentation_handles_leaf_colors_backgrounds_and_lighting(self):
        fixtures = (
            ((205, 205, 205), (42, 138, 50), 1.0),
            ((86, 70, 50), (174, 145, 58), 0.8),
            ((148, 166, 183), (137, 95, 62), 1.1),
            ((43, 52, 48), (181, 165, 121), 0.65),
        )
        for index, (background, leaf_color, brightness) in enumerate(fixtures):
            with self.subTest(fixture=index):
                image = synthetic_leaf(
                    background,
                    leaf_color,
                    brightness=brightness,
                    seed=index,
                )
                mask = segment_leaf(image)
                self.assertEqual(mask.shape, image.shape[:2])
                self.assertTrue(set(np.unique(mask)).issubset({0, 255}))
                ratio = np.count_nonzero(mask) / mask.size
                self.assertGreater(ratio, 0.05)
                self.assertLess(ratio, 0.8)

    def test_rejects_empty_contrast_and_invalid_images(self):
        with self.assertRaises(LeafSegmentationError):
            segment_leaf(np.full((100, 120, 3), 90, dtype=np.uint8))
        with self.assertRaises(ValueError):
            segment_leaf(np.zeros((100, 120), dtype=np.uint8))
        with self.assertRaises(ValueError):
            segment_leaf(np.full((12, 12, 3), 90, dtype=np.uint8))


class ThresholdAndAreaTests(unittest.TestCase):
    def test_threshold_sweep_is_monotone_for_requested_thresholds(self):
        heatmap = np.tile(np.linspace(0.0, 1.0, 100, dtype=np.float32), (80, 1))
        leaf = np.ones(heatmap.shape, dtype=np.uint8) * 255
        normalized = normalize_heatmap(heatmap)
        result = threshold_sweep(normalized, leaf, DEFAULT_THRESHOLDS)
        self.assertEqual(
            [item["threshold"] for item in result],
            [0.3, 0.4, 0.5, 0.6],
        )
        areas = [item["activation_area_percentage"] for item in result]
        self.assertEqual(areas, sorted(areas, reverse=True))
        self.assertEqual(set(np.unique(create_activation_mask(normalized, 0.4))), {0, 255})

    def test_intersection_and_area_use_only_leaf_pixels(self):
        leaf = np.zeros((4, 4), dtype=np.uint8)
        leaf[:2, :2] = 255
        activation = np.zeros_like(leaf)
        activation[:3, :3] = 255
        intersection = intersect_with_leaf(activation, leaf)
        total, highlighted, percentage = calculate_activation_area(leaf, intersection)
        self.assertEqual((total, highlighted), (4, 4))
        self.assertEqual(percentage, 100.0)
        self.assertEqual(np.count_nonzero(intersection), 4)

    def test_empty_masks_and_invalid_heatmaps_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_activation_area(np.zeros((3, 3)), np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            normalize_heatmap(np.ones((4, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            normalize_heatmap(np.asarray([[0.0, np.nan]], dtype=np.float32))
        with self.assertRaises(ValueError):
            create_activation_mask(np.zeros((2, 2)), 1.1)

    def test_experimental_category_boundaries_and_customization(self):
        self.assertEqual(classify_experimental_activation_area(0), "Low")
        self.assertEqual(classify_experimental_activation_area(10), "Low")
        self.assertEqual(classify_experimental_activation_area(10.01), "Moderate")
        self.assertEqual(classify_experimental_activation_area(30), "Moderate")
        self.assertEqual(classify_experimental_activation_area(30.01), "High")
        custom = ExperimentalCategories(5, 20)
        self.assertEqual(classify_experimental_activation_area(6, custom), "Moderate")
        with self.assertRaises(ValueError):
            ExperimentalCategories(30, 10)


class PipelineTests(unittest.TestCase):
    def _run_pipeline(self, temporary_root, fail_segmentation=False):
        image = synthetic_leaf((205, 205, 205), (42, 138, 50))
        image_path = Path(temporary_root) / "fixture.jpg"
        Image.fromarray(image).save(image_path)
        original = Image.fromarray(image)
        heatmap = np.zeros((28, 28), dtype=np.float32)
        heatmap[6:23, 8:21] = np.linspace(
            0.2,
            1.0,
            num=17 * 13,
            dtype=np.float32,
        ).reshape(17, 13)

        class FakeBundle:
            class_names = ("Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy")
            class_to_index = {name: index for index, name in enumerate(class_names)}
            model = object()

        context = {"tensorflow": object(), "gradcam_model": object()}
        prediction = {
            "status": "success",
            "error": None,
            "predicted_class": "Gray_Leaf_Spot",
            "confidence": 0.82,
        }
        patches = [
            patch("severity_estimation.severity_pipeline.load_config", return_value={}),
            patch(
                "severity_estimation.severity_pipeline.predict_image",
                return_value=prediction,
            ),
            patch(
                "severity_estimation.severity_pipeline.read_rgb_input",
                return_value=(original, np.zeros((224, 224, 3), dtype=np.float32)),
            ),
            patch(
                "severity_estimation.severity_pipeline.build_explanation_context",
                return_value=context,
            ),
            patch(
                "severity_estimation.severity_pipeline.generate_gradcam",
                return_value=(heatmap, 2, 0.82),
            ),
        ]
        if fail_segmentation:
            patches.append(
                patch(
                    "severity_estimation.severity_pipeline.segment_leaf",
                    side_effect=LeafSegmentationError("fixture segmentation failure"),
                )
            )

        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            if fail_segmentation:
                with patches[5]:
                    return run_severity_pipeline(
                        image_path,
                        output_root=Path(temporary_root) / "results",
                        model_bundle=FakeBundle(),
                    )
            return run_severity_pipeline(
                image_path,
                output_root=Path(temporary_root) / "results",
                model_bundle=FakeBundle(),
            )

    def test_pipeline_saves_all_requested_artifacts_and_report(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            report = self._run_pipeline(temporary_root)
            self.assertEqual(report["processing_status"], "success")
            self.assertEqual(report["predicted_disease"], "Gray_Leaf_Spot")
            self.assertAlmostEqual(
                report["activation_area_percentage"],
                report["highlighted_leaf_pixels"]
                / report["total_leaf_pixels"]
                * 100.0,
            )
            self.assertEqual(len(report["threshold_comparison"]), 4)
            self.assertTrue(
                all(Path(path).is_file() for path in report["output_files"].values())
            )
            saved_report = json.loads(Path(report["report_path"]).read_text())
            self.assertIn(
                "not exact lesion or symptom boundaries",
                saved_report["scientific_limitations"],
            )

    def test_pipeline_reports_failed_segmentation_without_claiming_category(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            report = self._run_pipeline(temporary_root, fail_segmentation=True)
            self.assertEqual(report["processing_status"], "failed_segmentation")
            self.assertIsNone(report["activation_area_percentage"])
            self.assertIsNone(report["experimental_category"])
            self.assertTrue(
                all(Path(path).is_file() for path in report["output_files"].values())
            )

    def test_nutrient_pipeline_uses_nutrient_class_and_saves_report(self):
        image = synthetic_leaf((205, 205, 205), (42, 138, 50))
        heatmap = np.zeros((28, 28), dtype=np.float32)
        heatmap[5:22, 7:20] = np.linspace(
            0.2,
            1.0,
            num=17 * 13,
            dtype=np.float32,
        ).reshape(17, 13)
        class_names = ["Healthy", "Magnesium", "Nitrogen", "Phosphorus", "Potassium"]
        probabilities = np.asarray([0.8, 0.1, 0.04, 0.03, 0.03], dtype=np.float32)
        prediction = {
            "predicted_class": "Healthy",
            "confidence": 0.8,
            "class_probabilities": dict(zip(class_names, probabilities)),
        }

        with tempfile.TemporaryDirectory() as temporary_root:
            image_path = Path(temporary_root) / "nutrient_fixture.png"
            Image.fromarray(image).save(image_path)
            original = Image.fromarray(image)
            context_patches = (
                patch(
                    "severity_estimation.severity_pipeline.read_nutrient_model_input",
                    return_value=(original, np.zeros((224, 224, 3), dtype=np.float32)),
                ),
                patch(
                    "severity_estimation.severity_pipeline.compute_nutrient_gradcam",
                    return_value=(heatmap, probabilities),
                ),
            )
            with context_patches[0], context_patches[1]:
                report = run_nutrient_severity_pipeline(
                    image_path,
                    output_root=Path(temporary_root) / "results",
                    model=object(),
                    class_names=class_names,
                    explanation_context={
                        "gradcam_model": object(),
                        "class_names": class_names,
                    },
                    prediction_result=prediction,
                )

            self.assertEqual(report["prediction_type"], "nutrient")
            self.assertEqual(report["predicted_nutrient_condition"], "Healthy")
            self.assertEqual(report["processing_status"], "success")
            self.assertTrue(
                all(Path(path).is_file() for path in report["output_files"].values())
            )
            saved_report = json.loads(Path(report["report_path"]).read_text())
            self.assertIn("Healthy prediction", saved_report["scientific_limitations"])


if __name__ == "__main__":
    unittest.main()
