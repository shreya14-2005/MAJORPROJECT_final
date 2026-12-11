"""API-level contract tests for optional disease/nutrient severity analysis."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException, UploadFile
from PIL import Image

from api.app import (
    add_severity_analysis,
    app,
    disease_prediction,
    nutrient_prediction,
)


class SeverityApiTests(unittest.TestCase):
    def setUp(self):
        app.state.models_ready = True
        app.state.disease_bundle = object()
        app.state.disease_config = {"confidence_threshold": 0.7}
        app.state.disease_explanation_context = {"class_names": ("Blight",)}
        app.state.nutrient_model = object()
        app.state.nutrient_classes = ["Healthy", "Magnesium"]
        app.state.nutrient_explanation_context = {
            "class_names": app.state.nutrient_classes,
            "gradcam_model": object(),
        }

    @staticmethod
    def make_upload():
        buffer = io.BytesIO()
        Image.new("RGB", (32, 24), (35, 120, 55)).save(buffer, format="PNG")
        buffer.seek(0)
        return UploadFile(filename="leaf.png", file=buffer)

    @staticmethod
    def save_artifacts(root):
        paths = {}
        for name in (
            "leaf_mask",
            "gradcam_heatmap",
            "binary_activation_mask",
            "final_overlay",
        ):
            path = root / f"{name}.png"
            Image.new("RGB", (8, 8), (120, 80, 40)).save(path)
            paths[name] = str(path)
        return {
            "processing_status": "success",
            "activation_area_percentage": 22.5,
            "experimental_category": "Moderate",
            "threshold_used": 0.4,
            "output_files": paths,
        }

    def test_disease_endpoint_reuses_loaded_model_and_returns_safe_artifacts(self):
        prediction = {
            "status": "success",
            "error": None,
            "predicted_class": "Blight",
            "confidence": 0.91,
            "class_probabilities": {"Blight": 0.91},
            "quality": {"warnings": []},
        }
        with tempfile.TemporaryDirectory() as temporary_root:
            root = Path(temporary_root)
            report = self.save_artifacts(root)
            with (
                patch("api.app.SEVERITY_RESULTS_DIRECTORY", root),
                patch("api.app.predict_image", return_value=prediction) as predict,
                patch(
                    "api.app.add_disease_explanations",
                    side_effect=lambda result, *_args: result,
                ),
                patch(
                    "api.app.run_severity_pipeline",
                    return_value=report,
                ) as severity,
            ):
                response = disease_prediction(self.make_upload())

        self.assertEqual(response["predicted_class"], "Blight")
        self.assertEqual(response["confidence"], 0.91)
        self.assertEqual(response["class_probabilities"], {"Blight": 0.91})
        predict.assert_called_once()
        self.assertIs(predict.call_args.kwargs["bundle"], app.state.disease_bundle)
        self.assertIs(
            severity.call_args.kwargs["model_bundle"],
            app.state.disease_bundle,
        )
        self.assertIs(
            severity.call_args.kwargs["explanation_context"],
            app.state.disease_explanation_context,
        )
        analysis = response["severity_analysis"]
        self.assertEqual(analysis["status"], "success")
        self.assertEqual(analysis["activation_area_percentage"], 22.5)
        self.assertEqual(analysis["experimental_activation_category"], "Moderate")
        self.assertTrue(analysis["leaf_mask"].startswith("data:image/png;base64,"))
        self.assertTrue(
            analysis["gradcam_heatmap"].startswith("data:image/png;base64,")
        )
        self.assertTrue(
            analysis["binary_activation_mask"].startswith("data:image/png;base64,")
        )
        self.assertTrue(analysis["overlay"].startswith("data:image/png;base64,"))
        self.assertNotIn("output_files", analysis)

    def test_nutrient_endpoint_uses_loaded_nutrient_model_and_schema(self):
        prediction = {
            "predicted_class": "Magnesium",
            "confidence": 0.88,
            "class_probabilities": {"Healthy": 0.12, "Magnesium": 0.88},
            "disclaimer": "Existing nutrient notice",
        }
        with tempfile.TemporaryDirectory() as temporary_root:
            root = Path(temporary_root)
            report = self.save_artifacts(root)
            with (
                patch("api.app.SEVERITY_RESULTS_DIRECTORY", root),
                patch(
                    "api.app.predict_nutrient_deficiency",
                    return_value=prediction,
                ) as predict,
                patch(
                    "api.app.add_nutrient_explanations",
                    side_effect=lambda result, *_args: result,
                ),
                patch(
                    "api.app.run_nutrient_severity_pipeline",
                    return_value=report,
                ) as severity,
            ):
                response = nutrient_prediction(self.make_upload())

        self.assertEqual(response["predicted_class"], "Magnesium")
        self.assertEqual(response["confidence"], 0.88)
        self.assertEqual(response["class_probabilities"], prediction["class_probabilities"])
        self.assertEqual(response["disclaimer"], prediction["disclaimer"])
        predict.assert_called_once()
        self.assertIs(severity.call_args.kwargs["model"], app.state.nutrient_model)
        self.assertEqual(
            severity.call_args.kwargs["class_names"],
            app.state.nutrient_classes,
        )
        self.assertIs(
            severity.call_args.kwargs["explanation_context"],
            app.state.nutrient_explanation_context,
        )
        self.assertEqual(response["severity_analysis"]["status"], "success")

    def test_severity_exceptions_do_not_fail_either_prediction_endpoint(self):
        disease_result = {
            "status": "success",
            "error": None,
            "predicted_class": "Blight",
            "confidence": 0.91,
            "class_probabilities": {"Blight": 0.91},
            "quality": {"warnings": []},
        }
        nutrient_result = {
            "predicted_class": "Magnesium",
            "confidence": 0.88,
            "class_probabilities": {"Magnesium": 0.88},
            "disclaimer": "Existing nutrient notice",
        }
        with (
            patch("api.app.predict_image", return_value=disease_result),
            patch(
                "api.app.add_disease_explanations",
                side_effect=lambda result, *_args: result,
            ),
            patch(
                "api.app.run_severity_pipeline",
                side_effect=RuntimeError("test-only failure"),
            ),
        ):
            disease_response = disease_prediction(self.make_upload())
        with (
            patch("api.app.predict_nutrient_deficiency", return_value=nutrient_result),
            patch(
                "api.app.add_nutrient_explanations",
                side_effect=lambda result, *_args: result,
            ),
            patch(
                "api.app.run_nutrient_severity_pipeline",
                side_effect=RuntimeError("test-only failure"),
            ),
        ):
            nutrient_response = nutrient_prediction(self.make_upload())

        self.assertEqual(disease_response["predicted_class"], "Blight")
        self.assertEqual(disease_response["confidence"], 0.91)
        self.assertEqual(disease_response["severity_analysis"]["status"], "failed")
        self.assertIsNone(
            disease_response["severity_analysis"]["activation_area_percentage"]
        )
        self.assertEqual(nutrient_response["predicted_class"], "Magnesium")
        self.assertEqual(nutrient_response["confidence"], 0.88)
        self.assertEqual(nutrient_response["severity_analysis"]["status"], "failed")
        self.assertIsNone(
            nutrient_response["severity_analysis"]["activation_area_percentage"]
        )

    def test_invalid_uploads_are_rejected_before_severity_analysis(self):
        with patch("api.app.run_severity_pipeline") as disease_severity:
            with self.assertRaises(HTTPException) as unsupported:
                disease_prediction(
                    UploadFile(
                        filename="leaf.txt",
                        file=io.BytesIO(b"not an image"),
                    )
                )
            self.assertEqual(unsupported.exception.status_code, 415)

            with self.assertRaises(HTTPException) as empty:
                nutrient_prediction(
                    UploadFile(filename="leaf.png", file=io.BytesIO(b""))
                )
            self.assertEqual(empty.exception.status_code, 400)

        disease_severity.assert_not_called()

    def test_artifact_loading_failure_does_not_discard_prediction(self):
        prediction = {
            "status": "success",
            "error": None,
            "predicted_class": "Blight",
            "confidence": 0.91,
            "class_probabilities": {"Blight": 0.91},
        }
        report = {
            "processing_status": "success",
            "activation_area_percentage": 22.5,
            "experimental_category": "Moderate",
            "threshold_used": 0.4,
            "output_files": {
                "leaf_mask": "unreadable",
                "gradcam_heatmap": "unreadable",
                "binary_activation_mask": "unreadable",
                "final_overlay": "unreadable",
            },
        }
        with (
            patch("api.app.run_severity_pipeline", return_value=report),
            patch(
                "api.app._severity_artifact_data_url",
                side_effect=RuntimeError("test-only artifact failure"),
            ),
        ):
            response = prediction.copy()
            response = add_severity_analysis(response, "leaf.png", "disease")

        self.assertEqual(response["status"], prediction["status"])
        self.assertEqual(response["predicted_class"], "Blight")
        self.assertEqual(response["confidence"], 0.91)
        self.assertEqual(response["severity_analysis"]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
