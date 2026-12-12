import asyncio
import json
from io import BytesIO
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

from fastapi import FastAPI

from api.weather_routes import router as weather_router
from services.weather_service import WeatherProviderError, WeatherService


def forecast_payload():
    return {
        "latitude": 18.52,
        "longitude": 73.85,
        "timezone": "Asia/Kolkata",
        "timezone_abbreviation": "IST",
        "current_units": {
            "temperature_2m": "°C",
            "apparent_temperature": "°C",
            "relative_humidity_2m": "%",
            "precipitation": "mm",
            "wind_speed_10m": "km/h",
        },
        "hourly_units": {"precipitation_probability": "%"},
        "hourly": {
            "time": ["2026-12-12T12:00"],
            "precipitation_probability": [30],
        },
        "current": {
            "time": "2026-12-12T12:00",
            "temperature_2m": 27.1,
            "apparent_temperature": 28.5,
            "relative_humidity_2m": 62,
            "precipitation": 0.2,
            "weather_code": 2,
            "wind_speed_10m": 11.4,
        },
        "daily_units": {
            "temperature_2m_min": "°C",
            "temperature_2m_max": "°C",
            "precipitation_sum": "mm",
            "precipitation_probability_max": "%",
        },
        "daily": {
            "time": [
                "2026-12-12",
                "2026-12-13",
                "2026-12-14",
                "2026-12-15",
                "2026-12-16",
                "2026-12-17",
                "2026-12-18",
            ],
            "weather_code": [2, 3, 61, 0, 1, 2, 3],
            "temperature_2m_min": [18, 19, 20, 18, 17, 18, 19],
            "temperature_2m_max": [28, 29, 27, 30, 31, 29, 28],
            "precipitation_sum": [0, 0, 4.2, 0, 0, 1.1, 0],
            "precipitation_probability_max": [0, 0, 80, 5, 0, 35, 10],
        },
    }


def response_for(payload):
    return BytesIO(json.dumps(payload).encode("utf-8"))


class StubWeatherService:
    def __init__(self):
        self.fail_requests = False

    def _check_failure(self):
        if self.fail_requests:
            raise WeatherProviderError("test provider outage")

    async def get_current(self, latitude, longitude):
        self._check_failure()
        return {"current": {"temperature": 21}, "source": "Open-Meteo"}

    async def get_forecast(self, latitude, longitude):
        self._check_failure()
        return {"forecast": [{"date": "2026-12-12"}] * 7, "source": "Open-Meteo"}

    async def search_locations(self, query):
        self._check_failure()
        if len(query.strip()) < 2:
            raise ValueError("Enter at least two characters to search for a location.")
        return [
            {
                "name": "Pune",
                "display_name": "Pune, Maharashtra, India",
                "latitude": 18.52,
                "longitude": 73.85,
            }
        ]

    async def reverse_geocode(self, latitude, longitude):
        self._check_failure()
        return {
            "name": "Pune",
            "display_name": "Pune, Maharashtra, India",
            "latitude": latitude,
            "longitude": longitude,
        }


async def call_asgi(app, path, params=None):
    query_string = urlencode(params or {}).encode("utf-8")
    messages = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string,
        "headers": [],
        "client": ("test-client", 12345),
        "server": ("test-server", 80),
        "app": app,
    }
    request_sent = False

    async def receive():
        nonlocal request_sent
        if request_sent:
            await asyncio.sleep(0)
            return {"type": "http.disconnect"}
        request_sent = True
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)
    status = next(message["status"] for message in messages if message["type"] == "http.response.start")
    body = b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )
    return status, json.loads(body)


class WeatherServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_current_and_forecast_reuse_seven_day_provider_response(self):
        service = WeatherService()
        with patch(
            "services.weather_service.urlopen",
            return_value=response_for(forecast_payload()),
        ) as urlopen:
            current = await service.get_current(18.52, 73.85)
            forecast = await service.get_forecast(18.52, 73.85)

        self.assertEqual(urlopen.call_count, 1)
        self.assertEqual(current["current"]["temperature"], 27.1)
        self.assertEqual(current["current"]["feels_like"], 28.5)
        self.assertEqual(current["current"]["relative_humidity"], 62)
        self.assertEqual(current["current"]["rainfall"], 0.2)
        self.assertEqual(current["current"]["precipitation_probability"], 30)
        self.assertEqual(len(forecast["forecast"]), 7)
        self.assertEqual(forecast["forecast"][2]["precipitation_sum"], 4.2)
        self.assertEqual(
            forecast["forecast"][2]["precipitation_probability_max"],
            80,
        )
        self.assertEqual(forecast["forecast"][2]["condition"], "Slight rain")
        self.assertEqual(forecast["units"]["wind_speed"], "km/h")

    async def test_global_location_search_returns_provider_locations_and_caches(self):
        service = WeatherService()
        geocoding_payload = {
            "results": [
                {
                    "name": "Pune",
                    "admin1": "Maharashtra",
                    "country": "India",
                    "country_code": "IN",
                    "latitude": 18.52,
                    "longitude": 73.85,
                    "timezone": "Asia/Kolkata",
                }
            ]
        }
        with patch(
            "services.weather_service.urlopen",
            return_value=response_for(geocoding_payload),
        ) as urlopen:
            first = await service.search_locations(" Pune ")
            second = await service.search_locations("Pune")

        self.assertEqual(urlopen.call_count, 1)
        self.assertEqual(first, second)
        self.assertEqual(first[0]["display_name"], "Pune, Maharashtra, India")
        self.assertEqual(first[0]["latitude"], 18.52)

    async def test_coordinate_validation_rejects_out_of_range_and_non_finite(self):
        service = WeatherService()
        for latitude, longitude in (
            (91, 0),
            (0, 181),
            (float("nan"), 0),
            (0, float("inf")),
        ):
            with self.subTest(latitude=latitude, longitude=longitude):
                with self.assertRaises(ValueError):
                    await service.get_current(latitude, longitude)

    async def test_short_location_query_is_rejected_without_provider_call(self):
        service = WeatherService()
        with patch("services.weather_service.urlopen") as urlopen:
            with self.assertRaises(ValueError):
                await service.search_locations("  ")
        urlopen.assert_not_called()

    async def test_provider_timeout_is_reported_as_unavailable(self):
        service = WeatherService(timeout_seconds=0.01)
        with patch(
            "services.weather_service.urlopen",
            side_effect=TimeoutError("provider timed out"),
        ):
            with self.assertRaises(WeatherProviderError):
                await service.get_current(18.52, 73.85)

    async def test_reverse_geocode_uses_configured_user_agent(self):
        service = WeatherService()
        payload = {
            "name": "Pune",
            "display_name": "Pune, Maharashtra, India",
            "address": {"country": "India", "country_code": "in"},
        }
        with patch(
            "services.weather_service.urlopen",
            return_value=response_for(payload),
        ) as urlopen:
            result = await service.reverse_geocode(18.52, 73.85)

        request = urlopen.call_args.args[0]
        self.assertEqual(result["display_name"], "Pune, Maharashtra, India")
        self.assertEqual(request.get_header("User-agent"), service.reverse_user_agent)

    async def test_reverse_geocode_caches_locations_without_a_display_name(self):
        service = WeatherService()
        with patch(
            "services.weather_service.urlopen",
            return_value=response_for({"place_id": 1}),
        ) as urlopen:
            first = await service.reverse_geocode(18.52, 73.85)
            second = await service.reverse_geocode(18.52, 73.85)

        self.assertIsNone(first)
        self.assertIsNone(second)
        self.assertEqual(urlopen.call_count, 1)


class WeatherRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = FastAPI()
        self.service = StubWeatherService()
        self.app.state.weather_service = self.service
        self.app.include_router(weather_router)

    async def test_weather_routes_return_current_and_seven_day_forecast(self):
        current_status, current = await call_asgi(
            self.app,
            "/api/v1/weather/current",
            {"latitude": "18.52", "longitude": "73.85"},
        )
        forecast_status, forecast = await call_asgi(
            self.app,
            "/api/v1/weather/forecast",
            {"latitude": "18.52", "longitude": "73.85"},
        )

        self.assertEqual(current_status, 200)
        self.assertEqual(current["current"]["temperature"], 21)
        self.assertEqual(forecast_status, 200)
        self.assertEqual(len(forecast["forecast"]), 7)

    async def test_location_route_supports_search_and_reverse_geocoding(self):
        search_status, search = await call_asgi(
            self.app,
            "/api/v1/weather/geocode",
            {"query": "Pune"},
        )
        reverse_status, reverse = await call_asgi(
            self.app,
            "/api/v1/weather/geocode",
            {"latitude": "18.52", "longitude": "73.85"},
        )

        self.assertEqual(search_status, 200)
        self.assertEqual(search["results"][0]["display_name"], "Pune, Maharashtra, India")
        self.assertEqual(reverse_status, 200)
        self.assertEqual(reverse["result"]["name"], "Pune")

    async def test_invalid_coordinate_query_returns_unprocessable_entity(self):
        status, _ = await call_asgi(
            self.app,
            "/api/v1/weather/current",
            {"latitude": "90.1", "longitude": "0"},
        )
        self.assertEqual(status, 422)

    async def test_provider_failure_returns_retryable_service_unavailable(self):
        self.service.fail_requests = True
        status, payload = await call_asgi(
            self.app,
            "/api/v1/weather/current",
            {"latitude": "18.52", "longitude": "73.85"},
        )

        self.assertEqual(status, 503)
        self.assertIn("temporarily unavailable", payload["detail"])


if __name__ == "__main__":
    unittest.main()
