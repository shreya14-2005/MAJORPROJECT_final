import logging

from fastapi import APIRouter, HTTPException, Query, Request

from services.weather_service import WeatherProviderError, WeatherService


logger = logging.getLogger("planthealthai.weather")
router = APIRouter(prefix="/api/v1/weather", tags=["weather"])


def _service(request: Request) -> WeatherService:
    service = getattr(request.app.state, "weather_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Weather service is not ready.")
    return service


def _provider_error(action: str, error: WeatherProviderError) -> HTTPException:
    logger.warning("Weather %s request failed: %s", action, error)
    return HTTPException(
        status_code=503,
        detail="Weather data is temporarily unavailable. Please try again.",
    )


@router.get("/current")
async def current_weather(
    request: Request,
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
):
    try:
        return await _service(request).get_current(latitude, longitude)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except WeatherProviderError as error:
        raise _provider_error("current", error) from error


@router.get("/forecast")
async def weather_forecast(
    request: Request,
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
):
    try:
        return await _service(request).get_forecast(latitude, longitude)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except WeatherProviderError as error:
        raise _provider_error("forecast", error) from error


@router.get("/geocode")
async def geocode_location(
    request: Request,
    query: str | None = Query(default=None, max_length=100),
    latitude: float | None = Query(default=None, ge=-90, le=90),
    longitude: float | None = Query(default=None, ge=-180, le=180),
):
    service = _service(request)
    if query is not None:
        if latitude is not None or longitude is not None:
            raise HTTPException(
                status_code=422,
                detail="Provide a search query or coordinates, not both.",
            )
        try:
            results = await service.search_locations(query)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except WeatherProviderError as error:
            raise _provider_error("location search", error) from error
        return {"results": results, "source": "Open-Meteo Geocoding API"}

    if latitude is None or longitude is None:
        raise HTTPException(
            status_code=422,
            detail="Provide a location query or both latitude and longitude.",
        )

    try:
        result = await service.reverse_geocode(latitude, longitude)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except WeatherProviderError as error:
        raise _provider_error("reverse geocoding", error) from error

    if result is None:
        raise HTTPException(status_code=404, detail="No readable location was found.")
    return {"result": result}
