"""Standalone experimental Grad-CAM activation-area pipeline.

This module reuses the disease classifier's existing preprocessing and
Grad-CAM implementation. Activation area is a model-attention measurement,
not lesion area or validated disease severity.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from explainability.gradcam import generate_gradcam, resize_heatmap
from severity_estimation.gradcam_thresholding import (
    DEFAULT_THRESHOLDS,
    create_activation_mask,
    intersect_with_leaf,
    normalize_heatmap,
    threshold_sweep,
    validate_threshold,
)
from severity_estimation.leaf_segmentation import (
    LeafSegmentationError,
    save_leaf_mask,
    segment_leaf,
)
from severity_estimation.severity_calculator import (
    CATEGORY_NOTICE,
    DEFAULT_CATEGORIES,
    ExperimentalCategories,
    calculate_activation_area,
    classify_experimental_activation_area,
)
from explainability.nutrient_gradcam.gradcam_nutrient import (
    build_gradcam_model as build_nutrient_gradcam_model,
    compute_gradcam as compute_nutrient_gradcam,
    read_model_input as read_nutrient_model_input,
)
from predictions.nutrient_detection.predict_nutrient import (
    load_model_and_classes as load_nutrient_model_and_classes,
)
from testing.disease_inference import (
    build_explanation_context,
    load_config,
    load_model_bundle,
    predict_image,
    read_rgb_input,
)


RESULTS_DIRECTORY = Path(__file__).resolve().parent / "results"
SCIENTIFIC_LIMITATIONS = (
    "Grad-CAM shows model attention, not exact lesion or symptom boundaries "
    "or actual diseased/deficient leaf area. These activation-area categories "
    "are experimental and not validated biological severity categories. A "
    "Healthy prediction does not prove that the leaf has zero disease or "
    "nutrient deficiency."
)


def _safe_stem(image_path):
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(image_path).stem).strip("._")
    return stem or "leaf_image"


def _save_rgb_image(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(path, format="PNG")


def _save_json(report, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _masked_overlay(original_rgb, colored_heatmap, highlighted_mask):
    original = np.asarray(original_rgb, dtype=np.uint8)
    heatmap = np.asarray(colored_heatmap, dtype=np.uint8)
    highlighted = np.asarray(highlighted_mask) > 0
    if original.shape != heatmap.shape or original.shape[:2] != highlighted.shape:
        raise ValueError("Overlay inputs have mismatched image dimensions.")

    overlay = original.copy()
    overlay[highlighted] = cv2.addWeighted(
        original[highlighted],
        0.55,
        heatmap[highlighted],
        0.45,
        0.0,
    )
    return overlay


def _empty_result_files(original_rgb, colored_heatmap, output_directory):
    height, width = np.asarray(original_rgb).shape[:2]
    empty_mask = np.zeros((height, width), dtype=np.uint8)
    paths = {
        "original_image": output_directory / "original.png",
        "leaf_mask": output_directory / "leaf_mask.png",
        "gradcam_heatmap": output_directory / "gradcam_heatmap.png",
        "binary_activation_mask": output_directory / "binary_activation_mask.png",
        "final_overlay": output_directory / "final_overlay.png",
    }
    _save_rgb_image(original_rgb, paths["original_image"])
    save_leaf_mask(empty_mask, paths["leaf_mask"])
    _save_rgb_image(colored_heatmap, paths["gradcam_heatmap"])
    save_leaf_mask(empty_mask, paths["binary_activation_mask"])
    _save_rgb_image(original_rgb, paths["final_overlay"])
    return paths, empty_mask


def _process_explanation(
    image_path,
    original_rgb,
    heatmap,
    predicted_class,
    confidence,
    threshold,
    output_root,
    categories,
    prediction_type,
):
    resized_heatmap, _ = resize_heatmap(
        heatmap,
        original_rgb.width,
        original_rgb.height,
    )
    normalized_heatmap = normalize_heatmap(resized_heatmap)
    colored_bgr = cv2.applyColorMap(
        np.uint8(np.round(normalized_heatmap * 255.0)),
        cv2.COLORMAP_JET,
    )
    colored_heatmap = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    output_base = Path(output_root)
    if prediction_type == "nutrient":
        output_base = output_base / "nutrient"
    output_directory = (
        output_base
        / _safe_stem(image_path)
        / f"threshold_{threshold:.2f}"
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    paths, _ = _empty_result_files(
        original_rgb,
        colored_heatmap,
        output_directory,
    )
    prediction_field = (
        "predicted_disease"
        if prediction_type == "disease"
        else "predicted_nutrient_condition"
    )

    try:
        if prediction_type == "nutrient":
            leaf_mask = segment_leaf(
                np.asarray(original_rgb),
                iterations=3,
                max_dimension=512,
            )
        else:
            leaf_mask = segment_leaf(np.asarray(original_rgb))
    except LeafSegmentationError as error:
        report = {
            "prediction_type": prediction_type,
            prediction_field: predicted_class,
            "model_confidence": float(confidence),
            "total_leaf_pixels": 0,
            "highlighted_leaf_pixels": 0,
            "activation_area_percentage": None,
            "threshold_used": threshold,
            "experimental_category": None,
            "experimental_category_notice": CATEGORY_NOTICE,
            "threshold_comparison": [],
            "processing_status": "failed_segmentation",
            "failure_reason": str(error),
            "scientific_limitations": SCIENTIFIC_LIMITATIONS,
            "output_files": {
                key: str(path) for key, path in paths.items()
            },
        }
        report_path = output_directory / "report.json"
        _save_json(report, report_path)
        report["report_path"] = str(report_path)
        return report

    binary_activation_mask = create_activation_mask(
        normalized_heatmap,
        threshold,
    )
    highlighted_leaf_mask = intersect_with_leaf(
        binary_activation_mask,
        leaf_mask,
    )
    total_leaf_pixels, highlighted_leaf_pixels, area_percentage = (
        calculate_activation_area(leaf_mask, highlighted_leaf_mask)
    )
    experimental_category = classify_experimental_activation_area(
        area_percentage,
        categories,
    )
    threshold_results = threshold_sweep(
        normalized_heatmap,
        leaf_mask,
        DEFAULT_THRESHOLDS,
    )
    save_leaf_mask(leaf_mask, paths["leaf_mask"])
    save_leaf_mask(highlighted_leaf_mask, paths["binary_activation_mask"])
    _save_rgb_image(
        _masked_overlay(original_rgb, colored_heatmap, highlighted_leaf_mask),
        paths["final_overlay"],
    )

    report = {
        "prediction_type": prediction_type,
        prediction_field: predicted_class,
        "model_confidence": float(confidence),
        "total_leaf_pixels": total_leaf_pixels,
        "highlighted_leaf_pixels": highlighted_leaf_pixels,
        "activation_area_percentage": area_percentage,
        "threshold_used": threshold,
        "experimental_category": experimental_category,
        "experimental_category_notice": CATEGORY_NOTICE,
        "threshold_comparison": threshold_results,
        "processing_status": "success",
        "scientific_limitations": SCIENTIFIC_LIMITATIONS,
        "output_files": {
            key: str(path) for key, path in paths.items()
        },
    }
    report_path = output_directory / "report.json"
    _save_json(report, report_path)
    report["report_path"] = str(report_path)
    return report


def run_severity_pipeline(
    image_path,
    threshold=0.4,
    output_root=RESULTS_DIRECTORY,
    categories=DEFAULT_CATEGORIES,
    model_bundle=None,
    explanation_context=None,
    prediction_result=None,
):
    """Run one predicted-class Grad-CAM area estimate and save its artifacts."""
    threshold = validate_threshold(threshold)
    if not isinstance(categories, ExperimentalCategories):
        raise TypeError("categories must be an ExperimentalCategories value.")
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    bundle = load_model_bundle() if model_bundle is None else model_bundle
    if prediction_result is None:
        prediction = predict_image(
            image_path,
            bundle=bundle,
            config=load_config(),
            explanation_context=None,
        )
    else:
        prediction = prediction_result
    if prediction["status"] != "success":
        raise ValueError(f"Prediction rejected the image: {prediction['error']}")

    original_rgb, image_pixels = read_rgb_input(image_path)
    context = (
        build_explanation_context(bundle.model)
        if explanation_context is None
        else explanation_context
    )
    heatmap, predicted_index, cam_confidence = generate_gradcam(
        context["tensorflow"],
        context["gradcam_model"],
        image_pixels,
    )
    expected_index = bundle.class_to_index[prediction["predicted_class"]]
    if predicted_index != expected_index:
        raise ValueError("Grad-CAM did not explain the predicted disease class.")
    if not np.isclose(cam_confidence, prediction["confidence"], rtol=1e-5, atol=1e-6):
        raise ValueError("Grad-CAM confidence does not match the prediction response.")

    return _process_explanation(
        image_path,
        original_rgb,
        heatmap,
        prediction["predicted_class"],
        prediction["confidence"],
        threshold,
        output_root,
        categories,
        "disease",
    )


def run_nutrient_severity_pipeline(
    image_path,
    threshold=0.4,
    output_root=RESULTS_DIRECTORY,
    categories=DEFAULT_CATEGORIES,
    model=None,
    class_names=None,
    explanation_context=None,
    prediction_result=None,
    gradcam_result=None,
):
    """Run the same experimental area analysis with nutrient Grad-CAM."""
    threshold = validate_threshold(threshold)
    if not isinstance(categories, ExperimentalCategories):
        raise TypeError("categories must be an ExperimentalCategories value.")
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    if model is None or class_names is None:
        loaded_model, loaded_class_names = load_nutrient_model_and_classes()
        model = loaded_model if model is None else model
        class_names = loaded_class_names if class_names is None else class_names
    original_rgb, image_pixels = read_nutrient_model_input(image_path)
    if prediction_result is None:
        probabilities = model(
            image_pixels[np.newaxis, ...],
            training=False,
        ).numpy()[0]
        if (
            probabilities.shape != (len(class_names),)
            or not np.all(np.isfinite(probabilities))
        ):
            raise ValueError("Nutrient model returned invalid class scores.")
        predicted_index = int(np.argmax(probabilities))
        prediction = {
            "predicted_class": class_names[predicted_index],
            "confidence": float(probabilities[predicted_index]),
            "class_probabilities": {
                name: float(probabilities[index])
                for index, name in enumerate(class_names)
            },
        }
    else:
        prediction = prediction_result
        if prediction.get("status", "success") != "success":
            raise ValueError("Nutrient prediction did not complete successfully.")

    predicted_index = class_names.index(prediction["predicted_class"])
    if gradcam_result is None:
        if explanation_context is None:
            gradcam_model, _ = build_nutrient_gradcam_model(model)
        else:
            gradcam_model = explanation_context["gradcam_model"]
            context_classes = explanation_context.get("class_names")
            if context_classes is not None and list(context_classes) != list(class_names):
                raise ValueError(
                    "Nutrient Grad-CAM context uses a different class mapping."
                )
        heatmap, cam_probabilities = compute_nutrient_gradcam(
            gradcam_model,
            image_pixels,
            predicted_index,
        )
    else:
        if explanation_context is not None:
            context_classes = explanation_context.get("class_names")
            if context_classes is not None and list(context_classes) != list(class_names):
                raise ValueError(
                    "Nutrient Grad-CAM context uses a different class mapping."
                )
        heatmap, cam_probabilities = gradcam_result
        heatmap = np.asarray(heatmap, dtype=np.float32)
        cam_probabilities = np.asarray(cam_probabilities, dtype=np.float32)

    expected_probabilities = np.asarray(
        [prediction["class_probabilities"][name] for name in class_names],
        dtype=np.float32,
    )
    if (
        cam_probabilities.shape != expected_probabilities.shape
        or not np.all(np.isfinite(cam_probabilities))
        or not np.allclose(
            cam_probabilities,
            expected_probabilities,
            rtol=1e-5,
            atol=1e-6,
        )
    ):
        raise ValueError(
            "Nutrient Grad-CAM scores differ from the prediction scores."
        )
    if int(np.argmax(cam_probabilities)) != predicted_index:
        raise ValueError("Nutrient Grad-CAM did not explain the predicted class.")
    if not np.isclose(
        float(cam_probabilities[predicted_index]),
        float(prediction["confidence"]),
        rtol=1e-5,
        atol=1e-6,
    ):
        raise ValueError("Nutrient Grad-CAM confidence differs from the prediction.")

    return _process_explanation(
        image_path,
        original_rgb,
        heatmap,
        prediction["predicted_class"],
        prediction["confidence"],
        threshold,
        output_root,
        categories,
        "nutrient",
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Estimate experimental Grad-CAM activation area within a "
            "segmented leaf. This is not a validated biological severity measure."
        )
    )
    parser.add_argument("--image", required=True, help="Path to one maize leaf image.")
    parser.add_argument(
        "--module",
        choices=("disease", "nutrient"),
        default="disease",
        help="Prediction module to explain (default: disease).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Normalized heatmap threshold in [0, 1] (default: 0.4).",
    )
    parser.add_argument(
        "--output-root",
        default=str(RESULTS_DIRECTORY),
        help=f"Artifact directory (default: {RESULTS_DIRECTORY}).",
    )
    parser.add_argument(
        "--low-max",
        type=float,
        default=10.0,
        help="Upper percentage boundary for the experimental Low category.",
    )
    parser.add_argument(
        "--moderate-max",
        type=float,
        default=30.0,
        help="Upper percentage boundary for the experimental Moderate category.",
    )
    arguments = parser.parse_args()

    try:
        category_config = ExperimentalCategories(
            low_max_percentage=arguments.low_max,
            moderate_max_percentage=arguments.moderate_max,
        )
        pipeline = (
            run_severity_pipeline
            if arguments.module == "disease"
            else run_nutrient_severity_pipeline
        )
        report = pipeline(
            arguments.image,
            threshold=arguments.threshold,
            output_root=arguments.output_root,
            categories=category_config,
        )
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"Severity estimation failed: {error}\n")

    prediction_field = (
        "predicted_disease"
        if arguments.module == "disease"
        else "predicted_nutrient_condition"
    )
    print(f"Predicted {arguments.module} class: {report[prediction_field]}")
    print(f"Model confidence: {report['model_confidence']:.4f}")
    print(f"Processing status: {report['processing_status']}")
    if report["activation_area_percentage"] is not None:
        print(
            "Experimental activation-area category: "
            f"{report['experimental_category']} "
            f"({report['activation_area_percentage']:.2f}%)"
        )
    print(f"Report: {report['report_path']}")
    print(SCIENTIFIC_LIMITATIONS)
    return 0 if report["processing_status"] == "success" else 2


if __name__ == "__main__":
    raise SystemExit(main())
