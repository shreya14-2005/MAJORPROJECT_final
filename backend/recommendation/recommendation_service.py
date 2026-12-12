import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from recommendation.agronomic_rules import (
    DISEASE_GUIDANCE,
    NUTRIENT_GUIDANCE,
    disease_recommendations,
    nutrient_recommendations,
    weather_recommendations,
)


LOW_CONFIDENCE_REVIEW_THRESHOLD = 0.6


class WeatherCurrentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time: str | None = Field(default=None, max_length=40)
    temperature: float | None = None
    feels_like: float | None = None
    relative_humidity: float | None = Field(default=None, ge=0, le=100)
    rainfall: float | None = Field(default=None, ge=0)
    precipitation_probability: float | None = Field(default=None, ge=0, le=100)
    wind_speed: float | None = Field(default=None, ge=0)
    weather_code: int | None = None
    condition: str | None = Field(default=None, max_length=100)


class WeatherForecastDayInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: str = Field(min_length=1, max_length=30)
    weather_code: int | None = None
    condition: str | None = Field(default=None, max_length=100)
    temperature_min: float | None = None
    temperature_max: float | None = None
    precipitation_sum: float | None = Field(default=None, ge=0)
    precipitation_probability_max: float | None = Field(default=None, ge=0, le=100)


class WeatherUnitsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: str | None = Field(default=None, max_length=20)
    feels_like: str | None = Field(default=None, max_length=20)
    relative_humidity: str | None = Field(default=None, max_length=20)
    rainfall: str | None = Field(default=None, max_length=20)
    wind_speed: str | None = Field(default=None, max_length=20)
    precipitation_probability: str | None = Field(default=None, max_length=20)


class WeatherInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current: WeatherCurrentInput | None = None
    forecast: list[WeatherForecastDayInput] = Field(default_factory=list, max_length=7)
    units: WeatherUnitsInput | None = None
    timezone: str | None = Field(default=None, max_length=100)


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    module: Literal["disease", "nutrient"]
    predicted_class: str = Field(min_length=1, max_length=100)
    confidence: float = Field(ge=0, le=1)
    class_probabilities: dict[str, float] | None = None
    confidence_status: str | None = Field(default=None, max_length=50)
    gradcam_activation_percentage: float | None = Field(default=None, ge=0, le=100)
    experimental_activation_category: str | None = Field(default=None, max_length=100)
    growth_stage: str | None = Field(default=None, max_length=100)
    location: str | None = Field(default=None, max_length=200)
    weather: WeatherInput | None = None

    @field_validator("predicted_class")
    @classmethod
    def predicted_class_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Predicted class must not be blank.")
        return cleaned

    @field_validator("class_probabilities")
    @classmethod
    def probabilities_must_be_finite_and_valid(
        cls,
        value: dict[str, float] | None,
    ) -> dict[str, float] | None:
        if value is not None and any(
            not math.isfinite(probability) or not 0 <= probability <= 1
            for probability in value.values()
        ):
            raise ValueError("Class probabilities must be finite values from 0 to 1.")
        return value


def _normalized_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _condition_key(module: str, predicted_class: str) -> str:
    normalized = _normalized_label(predicted_class)
    if module == "nutrient" and normalized.endswith(" deficiency"):
        normalized = normalized[: -len(" deficiency")].strip()

    supported = DISEASE_GUIDANCE if module == "disease" else NUTRIENT_GUIDANCE
    if normalized not in supported:
        labels = ", ".join(sorted(supported))
        raise ValueError(
            f"Unsupported {module} class '{predicted_class}'. Expected one of: {labels}."
        )
    return normalized


def _observation(
    label: str,
    value: Any,
    source: str,
    note: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {"label": label, "value": value, "source": source}
    if note:
        item["note"] = note
    return item


def _weather_observations(weather: WeatherInput | None) -> list[dict[str, Any]]:
    if weather is None:
        return []
    observations: list[dict[str, Any]] = []
    current = weather.current
    units = weather.units
    if current is not None:
        values = (
            ("Current temperature", current.temperature, units.temperature if units else None),
            ("Feels-like temperature", current.feels_like, units.temperature if units else None),
            ("Relative humidity", current.relative_humidity, "%"),
            ("Current rainfall", current.rainfall, units.rainfall if units else None),
            (
                "Current precipitation probability",
                current.precipitation_probability,
                units.precipitation_probability if units else "%",
            ),
            ("Wind speed", current.wind_speed, units.wind_speed if units else None),
            ("Current condition", current.condition, None),
        )
        for label, value, unit in values:
            if value is not None:
                observations.append(
                    _observation(
                        label,
                        value,
                        "Open-Meteo current weather",
                        f"Unit: {unit}" if unit else None,
                    )
                )
    for day in weather.forecast:
        forecast_values = {
            key: value
            for key, value in {
                "minimum_temperature": day.temperature_min,
                "maximum_temperature": day.temperature_max,
                "precipitation": day.precipitation_sum,
                "precipitation_probability_max": day.precipitation_probability_max,
            }.items()
            if value is not None
        }
        if forecast_values:
            observations.append(
                _observation(
                    f"Forecast for {day.date}",
                    forecast_values,
                    "Open-Meteo seven-day forecast",
                )
            )
    return observations


def generate_recommendations(payload: RecommendationRequest) -> dict[str, Any]:
    condition = _condition_key(payload.module, payload.predicted_class)
    if payload.module == "disease":
        recommendations = disease_recommendations(condition)
        monitoring_checklist = [
            DISEASE_GUIDANCE[condition]["symptoms"],
            "Inspect multiple plants and record where symptoms occur.",
            "Recheck affected areas and note any change over time.",
        ]
    else:
        recommendations = nutrient_recommendations(condition)
        monitoring_checklist = [
            NUTRIENT_GUIDANCE[condition]["symptoms"],
            "Record crop growth stage and where symptoms appear.",
            "Use soil or tissue test results for follow-up decisions.",
        ]

    observations = [
        _observation(
            "Predicted class",
            payload.predicted_class,
            f"{payload.module} visual classification",
            "Experimental visual classification; not a confirmed diagnosis.",
        ),
        _observation(
            "Model confidence",
            payload.confidence,
            f"{payload.module} prediction response",
            "Confidence is a model output, not a probability of biological diagnosis.",
        ),
    ]
    if payload.class_probabilities:
        observations.extend(
            _observation(
                f"Class probability: {label}",
                probability,
                f"{payload.module} prediction response",
            )
            for label, probability in sorted(
                payload.class_probabilities.items(),
                key=lambda item: item[1],
                reverse=True,
            )
        )
    if payload.gradcam_activation_percentage is not None:
        observations.append(
            _observation(
                "Grad-CAM Activation Area (%)",
                payload.gradcam_activation_percentage,
                "Experimental severity analysis response",
                "Model attention area only; not the percentage of infected or "
                "nutrient-deficient tissue.",
            )
        )
    if payload.experimental_activation_category:
        observations.append(
            _observation(
                "Experimental Activation Category",
                payload.experimental_activation_category,
                "Experimental severity analysis response",
                "Not a scientifically validated measure of biological severity.",
            )
        )
    if payload.growth_stage:
        observations.append(
            _observation("Farmer-reported crop growth stage", payload.growth_stage, "User input")
        )
    if payload.location:
        observations.append(_observation("Location", payload.location, "User input"))
    observations.extend(_weather_observations(payload.weather))

    low_confidence = (
        payload.confidence_status == "needs_review"
        or payload.confidence < LOW_CONFIDENCE_REVIEW_THRESHOLD
    )
    if low_confidence:
        recommendations.insert(
            0,
            {
                "category": "verification",
                "title": "Treat the model result cautiously",
                "action": "Check the image quality and compare the predicted "
                "pattern with symptoms observed in the field before making "
                "crop-management decisions.",
                "reason": (
                    "The model confidence is below the 60% review threshold "
                    "used by this advisory workflow or the prediction API "
                    "marked it for review. This threshold is a caution flag, "
                    "not a validated diagnostic cutoff."
                ),
                "evidence": [
                    {
                        "confidence": payload.confidence,
                        "confidence_status": payload.confidence_status,
                    }
                ],
            },
        )

    weather_items = weather_recommendations(payload.weather)
    recommendations.extend(weather_items)
    for weather_item in weather_items:
        monitoring_checklist.append(weather_item["action"])

    missing_information = []
    if not payload.class_probabilities:
        missing_information.append("Class probabilities were not provided.")
    if payload.growth_stage is None:
        missing_information.append("Crop growth stage was not provided.")
    if payload.location is None:
        missing_information.append("Location was not provided.")
    if payload.gradcam_activation_percentage is None:
        missing_information.append("Grad-CAM activation area was not available.")
    if payload.experimental_activation_category is None:
        missing_information.append("Experimental activation category was not available.")
    if payload.weather is None:
        missing_information.append(
            "Weather data was unavailable; weather-specific advice was omitted."
        )
    else:
        if not payload.weather.forecast:
            missing_information.append("Seven-day weather forecast was not provided.")
        if payload.weather.current is None or not any(
            value is not None
            for value in (
                payload.weather.current.temperature,
                payload.weather.current.relative_humidity,
                payload.weather.current.rainfall,
                payload.weather.current.precipitation_probability,
                payload.weather.current.wind_speed,
            )
        ):
            missing_information.append("Current weather measurements were not provided.")

    return {
        "module": payload.module,
        "predicted_class": payload.predicted_class,
        "confidence": payload.confidence,
        "explanation_mode": "agronomic_rules",
        "observations": observations,
        "recommendations": recommendations,
        "monitoring_checklist": monitoring_checklist,
        "missing_information": missing_information,
        "disclaimer": (
            "Educational guidance only. Disease and nutrient outputs are "
            "experimental visual classifications, not confirmed diagnoses. "
            "Grad-CAM Activation Area (%) and Experimental Activation "
            "Category describe model attention and are not validated "
            "biological severity measurements. Confirm concerns with "
            "appropriate field inspection, soil or tissue testing, and local "
            "agricultural professionals. No pesticide prescription or "
            "fertilizer dose is provided."
        ),
    }
