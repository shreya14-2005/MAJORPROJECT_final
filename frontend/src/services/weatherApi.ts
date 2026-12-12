export type WeatherLocation = {
  name: string;
  display_name: string;
  admin1?: string | null;
  admin2?: string | null;
  country?: string | null;
  country_code?: string | null;
  latitude: number;
  longitude: number;
  timezone?: string | null;
  source?: string;
};

export type CurrentWeather = {
  time: string | null;
  temperature: number | null;
  feels_like: number | null;
  relative_humidity: number | null;
  rainfall: number | null;
  precipitation_probability: number | null;
  wind_speed: number | null;
  weather_code: number | null;
  condition: string | null;
};

export type ForecastDay = {
  date: string;
  weather_code: number | null;
  condition: string | null;
  temperature_min: number | null;
  temperature_max: number | null;
  precipitation_sum: number | null;
  precipitation_probability_max: number | null;
};

export type WeatherUnits = {
  temperature: string;
  feels_like: string;
  relative_humidity: string;
  rainfall: string;
  wind_speed: string;
  precipitation_probability: string;
};

export type WeatherData = {
  current: CurrentWeather;
  forecast: ForecastDay[];
  units: WeatherUnits;
  timezone: string | null;
};

const WEATHER_API_BASE_URL = (
  import.meta.env.VITE_WEATHER_API_BASE_URL ?? "http://127.0.0.1:8001"
)
  .trim()
  .replace(/\/+$/, "");

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

async function getJson<T>(
  path: string,
  signal?: AbortSignal
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${WEATHER_API_BASE_URL}${path}`, { signal });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw error;
    }
    throw new Error(
      "Could not reach the PlantHealthAI API. Check that the backend is running.",
      { cause: error }
    );
  }

  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const detail =
      isRecord(payload) && typeof payload.detail === "string"
        ? payload.detail
        : `Weather request failed (HTTP ${response.status}).`;
    throw new Error(detail);
  }
  if (!isRecord(payload)) {
    throw new Error("The weather service returned an invalid response.");
  }
  return payload as T;
}

function coordinateQuery(location: WeatherLocation): string {
  const params = new URLSearchParams({
    latitude: String(location.latitude),
    longitude: String(location.longitude),
  });
  return params.toString();
}

export async function searchWeatherLocations(
  query: string,
  signal?: AbortSignal
): Promise<WeatherLocation[]> {
  const params = new URLSearchParams({ query });
  const payload = await getJson<{ results: WeatherLocation[] }>(
    `/api/v1/weather/geocode?${params.toString()}`,
    signal
  );
  return Array.isArray(payload.results) ? payload.results : [];
}

export async function reverseGeocodeWeatherLocation(
  latitude: number,
  longitude: number,
  signal?: AbortSignal
): Promise<WeatherLocation> {
  const params = new URLSearchParams({
    latitude: String(latitude),
    longitude: String(longitude),
  });
  const payload = await getJson<{ result: WeatherLocation }>(
    `/api/v1/weather/geocode?${params.toString()}`,
    signal
  );
  return payload.result;
}

export async function fetchCurrentWeather(
  location: WeatherLocation,
  signal?: AbortSignal
): Promise<{
  current: CurrentWeather;
  units: WeatherUnits;
  timezone: string | null;
}> {
  const payload = await getJson<{
    current: CurrentWeather;
    units: WeatherUnits;
    location: { timezone?: string | null };
  }>(
    `/api/v1/weather/current?${coordinateQuery(location)}`,
    signal
  );
  return {
    current: payload.current,
    units: payload.units,
    timezone: payload.location?.timezone ?? null,
  };
}

export async function fetchWeatherForecast(
  location: WeatherLocation,
  signal?: AbortSignal
): Promise<{
  forecast: ForecastDay[];
  units: WeatherUnits;
}> {
  const payload = await getJson<{
    forecast: ForecastDay[];
    units: WeatherUnits;
  }>(
    `/api/v1/weather/forecast?${coordinateQuery(location)}`,
    signal
  );
  return { forecast: payload.forecast, units: payload.units };
}
