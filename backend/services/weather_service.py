import asyncio
from copy import deepcopy
from json import JSONDecodeError, loads
import logging
import math
import os
from time import monotonic
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


logger = logging.getLogger("planthealthai.weather")

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
DEFAULT_REVERSE_GEOCODING_URL = (
    "https://nominatim.openstreetmap.org/reverse"
)
_CACHE_MISS = object()

WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


class WeatherProviderError(Exception):
    """Raised when an external weather or geocoding provider is unavailable."""


class WeatherService:
    def __init__(self, timeout_seconds: float = 8.0) -> None:
        self.timeout_seconds = timeout_seconds
        self.reverse_geocoding_url = os.environ.get(
            "PLANTHEALTHAI_REVERSE_GEOCODER_URL",
            DEFAULT_REVERSE_GEOCODING_URL,
        )
        self.reverse_user_agent = os.environ.get(
            "PLANTHEALTHAI_REVERSE_GEOCODER_USER_AGENT",
            "PlantHealthAI/1.0 (weather dashboard)",
        )
        self._weather_cache: dict[tuple[float, float], tuple[float, Any]] = {}
        self._geocoding_cache: dict[str, tuple[float, Any]] = {}
        self._reverse_cache: dict[tuple[float, float], tuple[float, Any]] = {}
        self._weather_lock = asyncio.Lock()
        self._geocoding_lock = asyncio.Lock()
        self._reverse_lock = asyncio.Lock()
        self._last_reverse_request = 0.0

    @staticmethod
    def _validate_coordinates(latitude: float, longitude: float) -> None:
        if (
            not math.isfinite(latitude)
            or not math.isfinite(longitude)
            or not -90 <= latitude <= 90
            or not -180 <= longitude <= 180
        ):
            raise ValueError("Latitude or longitude is outside the valid range.")

    @staticmethod
    def _cache_get(cache: dict, key: Any) -> Any:
        entry = cache.get(key, _CACHE_MISS)
        if entry is _CACHE_MISS:
            return _CACHE_MISS
        expires_at, value = entry
        if expires_at <= monotonic():
            cache.pop(key, None)
            return _CACHE_MISS
        return deepcopy(value)

    @staticmethod
    def _cache_set(cache: dict, key: Any, value: Any, ttl_seconds: float) -> None:
        if len(cache) >= 256 and key not in cache:
            cache.pop(next(iter(cache)))
        cache[key] = (monotonic() + ttl_seconds, deepcopy(value))

    @staticmethod
    def _request_json(
        url: str,
        params: dict[str, str | int | float],
        timeout_seconds: float,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        request = Request(
            f"{url}?{urlencode(params)}",
            headers=headers or {},
        )
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                payload = loads(response.read().decode("utf-8"))
        except (URLError, TimeoutError, OSError, UnicodeDecodeError, JSONDecodeError) as error:
            raise WeatherProviderError("Weather provider request failed.") from error

        if not isinstance(payload, dict) or payload.get("error"):
            message = payload.get("reason") if isinstance(payload, dict) else None
            logger.warning("Weather provider returned an invalid response: %s", message)
            raise WeatherProviderError("Weather provider returned invalid data.")
        return payload

    async def _fetch_json(
        self,
        url: str,
        params: dict[str, str | int | float],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._request_json,
            url,
            params,
            self.timeout_seconds,
            headers,
        )

    async def _get_weather_bundle(
        self,
        latitude: float,
        longitude: float,
    ) -> dict[str, Any]:
        self._validate_coordinates(latitude, longitude)
        key = (round(latitude, 4), round(longitude, 4))

        cached = self._cache_get(self._weather_cache, key)
        if cached is not _CACHE_MISS:
            return cached

        async with self._weather_lock:
            cached = self._cache_get(self._weather_cache, key)
            if cached is not _CACHE_MISS:
                return cached

            payload = await self._fetch_json(
                FORECAST_URL,
                {
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": (
                        "temperature_2m,relative_humidity_2m,"
                        "apparent_temperature,precipitation,weather_code,"
                        "wind_speed_10m"
                    ),
                    "hourly": "precipitation_probability",
                    "daily": (
                        "weather_code,temperature_2m_min,temperature_2m_max,"
                        "precipitation_sum,precipitation_probability_max"
                    ),
                    "forecast_days": 7,
                    "timezone": "auto",
                    "temperature_unit": "celsius",
                    "wind_speed_unit": "kmh",
                    "precipitation_unit": "mm",
                },
            )
            bundle = self._normalize_weather(payload, latitude, longitude)
            self._cache_set(self._weather_cache, key, bundle, 600)
            return deepcopy(bundle)

    async def get_current(self, latitude: float, longitude: float) -> dict[str, Any]:
        bundle = await self._get_weather_bundle(latitude, longitude)
        return {
            "location": bundle["location"],
            "current": bundle["current"],
            "units": bundle["units"],
            "source": "Open-Meteo",
        }

    async def get_forecast(self, latitude: float, longitude: float) -> dict[str, Any]:
        bundle = await self._get_weather_bundle(latitude, longitude)
        return {
            "location": bundle["location"],
            "forecast": bundle["forecast"],
            "units": bundle["units"],
            "source": "Open-Meteo",
        }

    async def search_locations(self, query: str) -> list[dict[str, Any]]:
        cleaned_query = query.strip()
        if len(cleaned_query) < 2:
            raise ValueError("Enter at least two characters to search for a location.")
        if len(cleaned_query) > 100:
            raise ValueError("Location search must be 100 characters or fewer.")

        cache_key = cleaned_query.casefold()
        cached = self._cache_get(self._geocoding_cache, cache_key)
        if cached is not _CACHE_MISS:
            return cached

        async with self._geocoding_lock:
            cached = self._cache_get(self._geocoding_cache, cache_key)
            if cached is not _CACHE_MISS:
                return cached

            payload = await self._fetch_json(
                GEOCODING_URL,
                {
                    "name": cleaned_query,
                    "count": 6,
                    "language": "en",
                    "format": "json",
                },
            )
            results = []
            provider_results = payload.get("results", [])
            if not isinstance(provider_results, list):
                raise WeatherProviderError(
                    "Location provider returned invalid search results."
                )
            for item in provider_results:
                if not isinstance(item, dict):
                    continue
                latitude = self._number(item.get("latitude"))
                longitude = self._number(item.get("longitude"))
                name = item.get("name")
                if latitude is None or longitude is None or not isinstance(name, str):
                    continue
                result = {
                    "name": name,
                    "admin1": item.get("admin1"),
                    "admin2": item.get("admin2"),
                    "country": item.get("country"),
                    "country_code": item.get("country_code"),
                    "latitude": latitude,
                    "longitude": longitude,
                    "timezone": item.get("timezone"),
                    "source": "Open-Meteo Geocoding API",
                }
                result["display_name"] = ", ".join(
                    dict.fromkeys(
                        part
                        for part in (
                            name,
                            result["admin2"],
                            result["admin1"],
                            result["country"],
                        )
                        if isinstance(part, str) and part
                    )
                )
                results.append(result)

            self._cache_set(self._geocoding_cache, cache_key, results, 86400)
            return deepcopy(results)

    async def reverse_geocode(
        self,
        latitude: float,
        longitude: float,
    ) -> dict[str, Any] | None:
        self._validate_coordinates(latitude, longitude)
        key = (round(latitude, 4), round(longitude, 4))
        cached = self._cache_get(self._reverse_cache, key)
        if cached is not _CACHE_MISS:
            return cached

        async with self._reverse_lock:
            cached = self._cache_get(self._reverse_cache, key)
            if cached is not _CACHE_MISS:
                return cached

            wait_seconds = 1.0 - (monotonic() - self._last_reverse_request)
            if wait_seconds > 0:
                await asyncio.sleep(wait_seconds)
            self._last_reverse_request = monotonic()

            payload = await self._fetch_json(
                self.reverse_geocoding_url,
                {
                    "lat": latitude,
                    "lon": longitude,
                    "format": "jsonv2",
                    "addressdetails": 1,
                    "zoom": 10,
                },
                headers={
                    "User-Agent": self.reverse_user_agent,
                    "Accept-Language": "en",
                },
            )
            display_name = payload.get("display_name")
            address = payload.get("address")
            if not isinstance(display_name, str) or not display_name.strip():
                self._cache_set(self._reverse_cache, key, None, 86400)
                return None

            name = payload.get("name")
            result = {
                "name": (
                    name.strip()
                    if isinstance(name, str) and name.strip()
                    else display_name.split(",")[0].strip()
                ),
                "display_name": display_name,
                "country": address.get("country") if isinstance(address, dict) else None,
                "country_code": (
                    address.get("country_code")
                    if isinstance(address, dict)
                    else None
                ),
                "latitude": latitude,
                "longitude": longitude,
                "source": "OpenStreetMap Nominatim",
            }
            self._cache_set(self._reverse_cache, key, result, 86400)
            return result

    @staticmethod
    def _number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    @staticmethod
    def _weather_code(value: Any) -> int | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(value) or not float(value).is_integer():
            return None
        code = int(value)
        return code if code in WEATHER_CODES else code

    @classmethod
    def _normalize_weather(
        cls,
        payload: dict[str, Any],
        latitude: float,
        longitude: float,
    ) -> dict[str, Any]:
        current = payload.get("current")
        daily = payload.get("daily")
        if not isinstance(current, dict) or not isinstance(daily, dict):
            raise WeatherProviderError("Weather provider response is incomplete.")

        dates = daily.get("time")
        if not isinstance(dates, list) or len(dates) != 7:
            raise WeatherProviderError("Weather provider did not return seven forecast days.")

        def daily_value(key: str, index: int) -> Any:
            values = daily.get(key)
            if not isinstance(values, list) or index >= len(values):
                return None
            return values[index]

        current_code = cls._weather_code(current.get("weather_code"))
        forecast = []
        for index, forecast_date in enumerate(dates):
            if not isinstance(forecast_date, str):
                raise WeatherProviderError(
                    "Weather provider returned an invalid forecast date."
                )
            code = cls._weather_code(daily_value("weather_code", index))
            forecast.append(
                {
                    "date": forecast_date,
                    "weather_code": code,
                    "condition": WEATHER_CODES.get(code) if code is not None else None,
                    "temperature_min": cls._number(
                        daily_value("temperature_2m_min", index)
                    ),
                    "temperature_max": cls._number(
                        daily_value("temperature_2m_max", index)
                    ),
                    "precipitation_sum": cls._number(
                        daily_value("precipitation_sum", index)
                    ),
                    "precipitation_probability_max": cls._number(
                        daily_value("precipitation_probability_max", index)
                    ),
                }
            )

        current_units = payload.get("current_units")
        hourly = payload.get("hourly")
        hourly_units = payload.get("hourly_units")
        daily_units = payload.get("daily_units")
        current_units = current_units if isinstance(current_units, dict) else {}
        hourly = hourly if isinstance(hourly, dict) else {}
        hourly_units = hourly_units if isinstance(hourly_units, dict) else {}
        daily_units = daily_units if isinstance(daily_units, dict) else {}
        current_time = current.get("time")
        hourly_times = hourly.get("time")
        hourly_probabilities = hourly.get("precipitation_probability")
        current_probability = None
        if (
            isinstance(current_time, str)
            and len(current_time) >= 13
            and isinstance(hourly_times, list)
            and isinstance(hourly_probabilities, list)
        ):
            for index, hourly_time in enumerate(hourly_times):
                if (
                    isinstance(hourly_time, str)
                    and hourly_time[:13] == current_time[:13]
                    and index < len(hourly_probabilities)
                ):
                    current_probability = cls._number(hourly_probabilities[index])
                    break
        actual_latitude = cls._number(payload.get("latitude"))
        actual_longitude = cls._number(payload.get("longitude"))

        return {
            "location": {
                "latitude": (
                    actual_latitude if actual_latitude is not None else latitude
                ),
                "longitude": (
                    actual_longitude if actual_longitude is not None else longitude
                ),
                "timezone": payload.get("timezone"),
                "timezone_abbreviation": payload.get("timezone_abbreviation"),
            },
            "current": {
                "time": current_time,
                "temperature": cls._number(current.get("temperature_2m")),
                "feels_like": cls._number(current.get("apparent_temperature")),
                "relative_humidity": cls._number(
                    current.get("relative_humidity_2m")
                ),
                "rainfall": cls._number(current.get("precipitation")),
                "precipitation_probability": current_probability,
                "wind_speed": cls._number(current.get("wind_speed_10m")),
                "weather_code": current_code,
                "condition": (
                    WEATHER_CODES.get(current_code)
                    if current_code is not None
                    else None
                ),
            },
            "forecast": forecast,
            "units": {
                "temperature": current_units.get("temperature_2m", "°C"),
                "feels_like": current_units.get("apparent_temperature", "°C"),
                "relative_humidity": current_units.get(
                    "relative_humidity_2m", "%"
                ),
                "rainfall": current_units.get("precipitation", "mm"),
                "wind_speed": current_units.get("wind_speed_10m", "km/h"),
                "precipitation_probability": daily_units.get(
                    "precipitation_probability_max",
                    hourly_units.get("precipitation_probability", "%"),
                ),
            },
        }
