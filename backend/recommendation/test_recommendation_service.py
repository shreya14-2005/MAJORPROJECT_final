import asyncio
import json
import unittest
from urllib.parse import urlencode

from fastapi import FastAPI
from pydantic import ValidationError

from api.recommendation_routes import router as recommendation_router
from recommendation.recommendation_service import (
    RecommendationRequest,
    generate_recommendations,
)


def forecast_day(date, rain=0.0, probability=0, maximum=28):
    return {
        "date": date,
        "weather_code": 2,
        "condition": "Partly cloudy",
        "temperature_min": 18,
        "temperature_max": maximum,
        "precipitation_sum": rain,
        "precipitation_probability_max": probability,
    }


def payload(**updates):
    data = {
        "module": "disease",
        "predicted_class": "Gray_Leaf_Spot",
        "confidence": 0.91,
        "class_probabilities": {"Gray_Leaf_Spot": 0.91, "Healthy": 0.09},
        "confidence_status": "accepted",
        "gradcam_activation_percentage": 18.5,
        "experimental_activation_category": "Moderate",
        "growth_stage": "Tasseling",
        "location": "Pune, Maharashtra, India",
        "weather": {
            "current": {
                "time": "2026-12-13T12:00",
                "temperature": 36,
                "feels_like": 37,
                "relative_humidity": 85,
                "rainfall": 0.2,
                "precipitation_probability": 55,
                "wind_speed": 30,
                "weather_code": 61,
                "condition": "Slight rain",
            },
            "forecast": [
                forecast_day("2026-12-13", rain=2.1, probability=70, maximum=36),
                forecast_day("2026-12-14"),
            ],
            "units": {
                "temperature": "°C",
                "feels_like": "°C",
                "relative_humidity": "%",
                "rainfall": "mm",
                "wind_speed": "km/h",
                "precipitation_probability": "%",
            },
            "timezone": "Asia/Kolkata",
        },
    }
    data.update(updates)
    return data


async def call_asgi(app, body):
    messages = []
    request_sent = False
    content = json.dumps(body).encode("utf-8")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/v1/recommendations/generate",
        "raw_path": b"/api/v1/recommendations/generate",
        "query_string": urlencode({}).encode("ascii"),
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(content)).encode("ascii")),
        ],
        "client": ("test-client", 12345),
        "server": ("test-server", 80),
        "app": app,
    }

    async def receive():
        nonlocal request_sent
        if request_sent:
            await asyncio.sleep(0)
            return {"type": "http.disconnect"}
        request_sent = True
        return {"type": "http.request", "body": content, "more_body": False}

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)
    status = next(
        message["status"]
        for message in messages
        if message["type"] == "http.response.start"
    )
    response_body = b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )
    return status, json.loads(response_body)


class RecommendationServiceTests(unittest.TestCase):
    def test_disease_weather_and_low_confidence_guidance(self):
        result = generate_recommendations(
            RecommendationRequest.model_validate(
                payload(confidence=0.42, confidence_status="needs_review")
            )
        )
        categories = {item["category"] for item in result["recommendations"]}
        titles = {item["title"] for item in result["recommendations"]}
        labels = {item["label"] for item in result["observations"]}

        self.assertIn("verification", categories)
        self.assertIn("weather", categories)
        self.assertIn("Prepare for forecast precipitation", titles)
        self.assertIn("Monitor for heat stress", titles)
        self.assertIn("Increase fungal-symptom monitoring", titles)
        self.assertIn("Check wind conditions before spraying", titles)
        self.assertIn("Grad-CAM Activation Area (%)", labels)
        self.assertIn("Experimental Activation Category", labels)
        self.assertTrue(
            any("not a scientifically validated" in item["note"].casefold()
                for item in result["observations"]
                if item["label"] == "Experimental Activation Category")
        )
        self.assertEqual(result["explanation_mode"], "agronomic_rules")

    def test_nutrient_class_and_healthy_prediction(self):
        nutrient = generate_recommendations(
            RecommendationRequest.model_validate(
                payload(
                    module="nutrient",
                    predicted_class="Magnesium deficiency",
                    confidence=0.88,
                    class_probabilities={"Magnesium": 0.88},
                    weather=None,
                )
            )
        )
        healthy = generate_recommendations(
            RecommendationRequest.model_validate(
                payload(module="disease", predicted_class="Healthy", weather=None)
            )
        )

        self.assertIn("testing", {item["category"] for item in nutrient["recommendations"]})
        self.assertTrue(
            any("soil and plant-tissue" in item["action"]
                for item in nutrient["recommendations"])
        )
        self.assertTrue(healthy["missing_information"])
        self.assertFalse(any(item["category"] == "weather"
                             for item in healthy["recommendations"]))

    def test_unavailable_weather_does_not_block_recommendations(self):
        result = generate_recommendations(
            RecommendationRequest.model_validate(payload(weather=None))
        )
        self.assertGreater(len(result["recommendations"]), 0)
        self.assertTrue(
            any("Weather data was unavailable" in item
                for item in result["missing_information"])
        )

    def test_unknown_class_and_invalid_probability_are_rejected(self):
        with self.assertRaises(ValueError):
            generate_recommendations(
                RecommendationRequest.model_validate(
                    payload(predicted_class="Unknown class")
                )
            )
        with self.assertRaises(ValidationError):
            RecommendationRequest.model_validate(
                payload(class_probabilities={"Blight": 1.2})
            )

    def test_all_supported_disease_and_nutrient_classes_generate_guidance(self):
        cases = (
            ("disease", "Blight"),
            ("disease", "Common_Rust"),
            ("disease", "Gray_Leaf_Spot"),
            ("disease", "Healthy"),
            ("nutrient", "Healthy"),
            ("nutrient", "Magnesium deficiency"),
            ("nutrient", "Nitrogen deficiency"),
            ("nutrient", "Phosphorus deficiency"),
            ("nutrient", "Potassium deficiency"),
        )
        for module, predicted_class in cases:
            with self.subTest(module=module, predicted_class=predicted_class):
                result = generate_recommendations(
                    RecommendationRequest.model_validate(
                        payload(
                            module=module,
                            predicted_class=predicted_class,
                            weather=None,
                        )
                    )
                )
                self.assertGreater(len(result["recommendations"]), 0)

    def test_recommendation_endpoint_accepts_weather_response_shape(self):
        app = FastAPI()
        app.include_router(recommendation_router)
        status, response = asyncio.run(call_asgi(app, payload()))

        self.assertEqual(status, 200)
        self.assertEqual(response["predicted_class"], "Gray_Leaf_Spot")
        self.assertEqual(len(response["recommendations"]), 8)


if __name__ == "__main__":
    unittest.main()
