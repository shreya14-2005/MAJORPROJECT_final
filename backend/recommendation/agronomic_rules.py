from typing import Any


DISEASE_GUIDANCE = {
    "blight": {
        "symptoms": (
            "Inspect lower leaves for long, cigar-shaped gray-green lesions "
            "that may become tan as they age."
        ),
        "field_action": (
            "Scout several plants across the field and note whether lesions "
            "are spreading from lower leaves to newer growth."
        ),
        "management": (
            "Review crop-residue and rotation practices with a local "
            "agricultural adviser; use locally adapted resistant varieties "
            "when planning future crops."
        ),
    },
    "common rust": {
        "symptoms": (
            "Inspect both leaf surfaces for small raised orange-brown "
            "pustules and check whether new leaves are affected."
        ),
        "field_action": (
            "Record where pustules appear and revisit the same plants during "
            "routine scouting."
        ),
        "management": (
            "Use locally adapted tolerant varieties when planning future "
            "plantings and discuss widespread symptoms with an agricultural "
            "adviser."
        ),
    },
    "gray leaf spot": {
        "symptoms": (
            "Inspect lower leaves for rectangular gray-tan lesions that "
            "appear bounded by leaf veins."
        ),
        "field_action": (
            "Scout the lower canopy and note whether lesions are increasing "
            "or moving onto newer leaves."
        ),
        "management": (
            "Review residue management and crop rotation with a local "
            "agricultural adviser; consider locally adapted resistant "
            "varieties for future crops."
        ),
    },
    "healthy": {
        "symptoms": (
            "The model selected Healthy. Continue checking for lesions, "
            "unusual discoloration, distortion, or stunting."
        ),
        "field_action": (
            "Continue routine field scouting because a visual model result "
            "cannot rule out emerging or non-visible problems."
        ),
        "management": (
            "Maintain normal crop monitoring and seek local advice if "
            "concerning symptoms appear."
        ),
    },
}

NUTRIENT_GUIDANCE = {
    "healthy": {
        "symptoms": (
            "The model selected Healthy. Continue checking for unusual "
            "yellowing, interveinal discoloration, leaf-edge injury, or "
            "stunting."
        ),
        "management": (
            "Continue routine soil-fertility monitoring; a Healthy visual "
            "classification does not establish nutrient sufficiency."
        ),
    },
    "magnesium": {
        "symptoms": (
            "Check older leaves for interveinal yellowing while veins remain "
            "greener."
        ),
        "management": (
            "Confirm suspected magnesium issues with soil and plant-tissue "
            "testing, and review soil pH and nutrient balance with a local "
            "agricultural adviser."
        ),
    },
    "nitrogen": {
        "symptoms": (
            "Check older leaves for generalized yellowing, including a "
            "yellowing pattern that may extend from the leaf tip."
        ),
        "management": (
            "Use soil or plant-tissue test results and local guidance to "
            "review nitrogen availability and management; do not infer a "
            "fertilizer dose from this image."
        ),
    },
    "phosphorus": {
        "symptoms": (
            "Check for slow growth or purplish coloration, noting that "
            "color can also be influenced by variety, temperature, and other "
            "conditions."
        ),
        "management": (
            "Confirm suspected phosphorus issues with soil testing and local "
            "advice, including consideration of soil pH and crop stage."
        ),
    },
    "potassium": {
        "symptoms": (
            "Check older leaves for yellowing or browning along the margins."
        ),
        "management": (
            "Confirm suspected potassium issues with soil and plant-tissue "
            "testing, then review locally appropriate management with an "
            "agricultural adviser."
        ),
    },
}


def _recommendation(
    category: str,
    title: str,
    action: str,
    reason: str,
    evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "category": category,
        "title": title,
        "action": action,
        "reason": reason,
        "evidence": evidence or [],
    }


def disease_recommendations(condition: str) -> list[dict[str, Any]]:
    guidance = DISEASE_GUIDANCE[condition]
    return [
        _recommendation(
            "inspection",
            "Inspect for relevant symptoms",
            guidance["symptoms"],
            f"The visual classifier predicted {condition.title()}; confirm "
            "the pattern by inspecting plants in the field.",
        ),
        _recommendation(
            "monitoring",
            "Monitor the field",
            guidance["field_action"],
            "Repeated field observations help determine whether symptoms "
            "are present and changing.",
        ),
        _recommendation(
            "general_management",
            "Review general disease management",
            guidance["management"],
            "Management depends on field confirmation, local conditions, and "
            "locally appropriate agricultural guidance.",
        ),
        _recommendation(
            "expert_consultation",
            "When to consult an agricultural expert",
            "Seek local agricultural advice if symptoms are spreading, "
            "widespread, difficult to identify, or affecting crop growth.",
            "Image classification is an experimental visual screening result, "
            "not a confirmed diagnosis.",
        ),
    ]


def nutrient_recommendations(condition: str) -> list[dict[str, Any]]:
    guidance = NUTRIENT_GUIDANCE[condition]
    return [
        _recommendation(
            "inspection",
            "Inspect for relevant symptoms",
            guidance["symptoms"],
            f"The visual classifier predicted {condition.title()}; "
            "appearance alone cannot confirm a biological deficiency.",
        ),
        _recommendation(
            "testing",
            "Confirm with soil and plant-tissue tests",
            "Consider representative soil testing and, where locally "
            "recommended, plant-tissue analysis. Ask an agricultural "
            "professional to interpret the results for the field and crop "
            "stage.",
            "Testing is needed to distinguish nutrient availability issues "
            "from other causes of similar visual symptoms.",
        ),
        _recommendation(
            "general_management",
            "Use locally informed nutrient management",
            guidance["management"],
            "No fertilizer quantity or confirmed deficiency can be inferred "
            "from the classifier output alone.",
        ),
        _recommendation(
            "monitoring",
            "Monitor changes over time",
            "Photograph and revisit affected plants, noting leaf age, "
            "symptom distribution, and crop growth stage.",
            "Follow-up observations can help an adviser assess whether "
            "symptoms persist or progress.",
        ),
    ]


def weather_recommendations(weather: Any) -> list[dict[str, Any]]:
    if weather is None:
        return []

    recommendations: list[dict[str, Any]] = []
    forecast = weather.forecast
    current = weather.current
    current_rain_expected = (
        current is not None
        and (
            (current.rainfall is not None and current.rainfall > 0)
            or (
                current.precipitation_probability is not None
                and current.precipitation_probability >= 50
            )
        )
    )
    wet_days = [
        day
        for day in forecast
        if (day.precipitation_sum is not None and day.precipitation_sum > 0)
        or (
            day.precipitation_probability_max is not None
            and day.precipitation_probability_max >= 50
        )
    ]
    if wet_days or current_rain_expected:
        evidence = [
            {
                "date": day.date,
                "rainfall": day.precipitation_sum,
                "rain_probability": day.precipitation_probability_max,
            }
            for day in wet_days
        ]
        if current_rain_expected and current is not None:
            evidence.insert(
                0,
                {
                    "current_rainfall": current.rainfall,
                    "current_rain_probability": current.precipitation_probability,
                },
            )
        recommendations.append(
            _recommendation(
                "weather",
                "Prepare for forecast precipitation",
                "Check field drainage and soil moisture, and consider field "
                "conditions before planned operations.",
                "The supplied current conditions or seven-day forecast "
                "include rainfall or a precipitation probability of at least 50%.",
                evidence,
            )
        )

    temperatures = [
        day.temperature_max
        for day in forecast
        if day.temperature_max is not None
    ]
    temperature_unit = (
        weather.units.temperature.casefold()
        if weather.units and weather.units.temperature
        else ""
    )
    if "c" in temperature_unit and temperatures:
        maximum_temperature = max(temperatures)
        if maximum_temperature >= 35:
            recommendations.append(
                _recommendation(
                    "weather",
                    "Monitor for heat stress",
                    "Monitor crop water stress during hot periods and follow "
                    "local irrigation and crop-management guidance.",
                    "A daily maximum of at least 35 °C is present in the "
                    "supplied forecast.",
                    [{"forecast_maximum_temperature": maximum_temperature,
                      "unit": weather.units.temperature}],
                )
            )

    wet_forecast = any(
        (day.precipitation_sum is not None and day.precipitation_sum >= 1)
        or (
            day.precipitation_probability_max is not None
            and day.precipitation_probability_max >= 50
        )
        for day in forecast
    )
    if (
        current is not None
        and current.relative_humidity is not None
        and current.relative_humidity >= 80
        and wet_forecast
    ):
        recommendations.append(
            _recommendation(
                "weather",
                "Increase fungal-symptom monitoring",
                "Monitor leaves for fungal symptoms during humid, wet "
                "conditions. Weather does not confirm a disease outbreak.",
                "The supplied current relative humidity is at least 80% and "
                "the forecast includes wet conditions.",
                [{"relative_humidity": current.relative_humidity, "unit": "%"}],
            )
        )

    wind_unit = (
        weather.units.wind_speed.casefold()
        if weather.units and weather.units.wind_speed
        else ""
    )
    wind_limit = 25 if "km/h" in wind_unit or "kmh" in wind_unit else None
    if (
        current is not None
        and current.wind_speed is not None
        and wind_limit is not None
        and current.wind_speed >= wind_limit
    ):
        recommendations.append(
            _recommendation(
                "weather",
                "Check wind conditions before spraying",
                "Consider current field conditions and local product-label "
                "guidance before any spraying; this advisory is not a "
                "pesticide recommendation.",
                "The supplied wind speed is at least 25 km/h.",
                [{"wind_speed": current.wind_speed, "unit": weather.units.wind_speed}],
            )
        )

    return recommendations
