import { useEffect, useRef, useState } from "react";
import {
  fetchCurrentWeather,
  fetchWeatherForecast,
  reverseGeocodeWeatherLocation,
  searchWeatherLocations,
  type ForecastDay,
  type WeatherData,
  type WeatherLocation,
} from "../services/weatherApi";
import "./WeatherDashboard.css";

type WeatherDashboardProps = {
  onBack: () => void;
  onLocationSelected: (location: WeatherLocation | null) => void;
};

function weatherIcon(code: number | null): string {
  if (code === null) return "🌡️";
  if (code === 0 || code === 1) return "☀️";
  if (code === 2 || code === 3) return "☁️";
  if (code === 45 || code === 48) return "🌫️";
  if (code >= 51 && code <= 67) return "🌧️";
  if ((code >= 71 && code <= 77) || code === 85 || code === 86) return "❄️";
  if (code >= 80 && code <= 82) return "🌦️";
  if (code >= 95) return "⛈️";
  return "🌡️";
}

function displayNumber(value: number | null, digits = 0): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "Not available";
}

function formatForecastDate(date: string): { weekday: string; date: string } {
  const parsed = new Date(`${date}T12:00:00`);
  if (Number.isNaN(parsed.getTime())) return { weekday: date, date: "" };
  return {
    weekday: new Intl.DateTimeFormat(undefined, { weekday: "short" }).format(
      parsed
    ),
    date: new Intl.DateTimeFormat(undefined, {
      month: "short",
      day: "numeric",
    }).format(parsed),
  };
}

function TemperatureChart({
  forecast,
  unit,
}: {
  forecast: ForecastDay[];
  unit: string;
}) {
  const values = forecast.flatMap((day) =>
    [day.temperature_min, day.temperature_max].filter(
      (value): value is number =>
        typeof value === "number" && Number.isFinite(value)
    )
  );
  if (values.length === 0) {
    return <p className="weather-chart-empty">Temperature data is unavailable.</p>;
  }

  const min = Math.floor(Math.min(...values));
  const max = Math.ceil(Math.max(...values));
  const range = max - min || 1;
  const x = (index: number) => 54 + index * 100;
  const y = (value: number) => 176 - ((value - min) / range) * 132;
  const minPoints = forecast
    .map((day, index) =>
      day.temperature_min === null ? null : `${x(index)},${y(day.temperature_min)}`
    )
    .filter((point): point is string => point !== null)
    .join(" ");
  const maxPoints = forecast
    .map((day, index) =>
      day.temperature_max === null ? null : `${x(index)},${y(day.temperature_max)}`
    )
    .filter((point): point is string => point !== null)
    .join(" ");

  return (
    <div className="weather-chart-scroll">
      <svg
        className="weather-chart-svg"
        viewBox="0 0 720 235"
        role="img"
        aria-label="Seven-day daily minimum and maximum temperature chart"
      >
        {[0, 1, 2, 3].map((step) => {
          const value = min + (range * step) / 3;
          const chartY = 176 - (step / 3) * 132;
          return (
            <g key={step}>
              <line x1="44" x2="680" y1={chartY} y2={chartY} className="chart-grid" />
              <text x="4" y={chartY + 4} className="chart-axis-label">
                {value.toFixed(0)}°
              </text>
            </g>
          );
        })}
        <polyline points={maxPoints} className="temperature-line temperature-high" />
        <polyline points={minPoints} className="temperature-line temperature-low" />
        {forecast.map((day, index) => {
          const label = formatForecastDate(day.date).weekday;
          return (
            <g key={day.date}>
              {day.temperature_max !== null && (
                <circle
                  cx={x(index)}
                  cy={y(day.temperature_max)}
                  r="4"
                  className="temperature-dot temperature-high-dot"
                />
              )}
              {day.temperature_min !== null && (
                <circle
                  cx={x(index)}
                  cy={y(day.temperature_min)}
                  r="4"
                  className="temperature-dot temperature-low-dot"
                />
              )}
              <text x={x(index)} y="207" textAnchor="middle" className="chart-day-label">
                {label}
              </text>
            </g>
          );
        })}
        <text x="680" y="20" textAnchor="end" className="chart-axis-label">
          {unit}
        </text>
      </svg>
    </div>
  );
}

function RainfallChart({
  forecast,
  unit,
}: {
  forecast: ForecastDay[];
  unit: string;
}) {
  const values = forecast.map((day) => day.precipitation_sum);
  if (!values.some((value) => typeof value === "number")) {
    return <p className="weather-chart-empty">Rainfall data is unavailable.</p>;
  }

  const max = Math.max(
    1,
    ...values.filter((value): value is number => typeof value === "number")
  );
  const barWidth = 48;

  return (
    <div className="weather-chart-scroll">
      <svg
        className="weather-chart-svg"
        viewBox="0 0 720 235"
        role="img"
        aria-label="Seven-day daily precipitation forecast chart"
      >
        {[0, 1, 2, 3].map((step) => {
          const value = (max * step) / 3;
          const chartY = 176 - (step / 3) * 132;
          return (
            <g key={step}>
              <line x1="44" x2="680" y1={chartY} y2={chartY} className="chart-grid" />
              <text x="4" y={chartY + 4} className="chart-axis-label">
                {value.toFixed(value < 10 ? 1 : 0)}
              </text>
            </g>
          );
        })}
        {forecast.map((day, index) => {
          const rainfall = day.precipitation_sum;
          const barHeight =
            rainfall === null ? 0 : (rainfall / max) * 132;
          const { weekday } = formatForecastDate(day.date);
          return (
            <g key={day.date}>
              <rect
                x={54 + index * 100 - barWidth / 2}
                y={176 - barHeight}
                width={barWidth}
                height={barHeight}
                rx="5"
                className="rainfall-bar"
              />
              <text
                x={54 + index * 100}
                y="207"
                textAnchor="middle"
                className="chart-day-label"
              >
                {weekday}
              </text>
            </g>
          );
        })}
        <text x="680" y="20" textAnchor="end" className="chart-axis-label">
          {unit}
        </text>
      </svg>
    </div>
  );
}

function WeatherInsights({ data }: { data: WeatherData | null }) {
  if (!data) {
    return (
      <section className="weather-card weather-insights">
        <h2>Weather Insights for Maize</h2>
        <p>Select a location to see educational messages based on its weather.</p>
      </section>
    );
  }

  const rainfallDays = data.forecast.filter(
    (day) =>
      typeof day.precipitation_sum === "number" &&
      day.precipitation_sum > 0
  );
  const totalRainfall = data.forecast.reduce(
    (total, day) => total + (day.precipitation_sum ?? 0),
    0
  );
  const allRainfallKnown = data.forecast.every(
    (day) => typeof day.precipitation_sum === "number"
  );
  const maxTemperature = Math.max(
    ...data.forecast
      .map((day) => day.temperature_max)
      .filter((value): value is number => typeof value === "number"),
    -Infinity
  );
  const hasWarmWetConditions =
    data.current.relative_humidity !== null &&
    data.current.relative_humidity >= 80 &&
    rainfallDays.some((day) => (day.precipitation_sum ?? 0) >= 1);
  const insights: string[] = [];

  if (rainfallDays.length > 0) {
    insights.push(
      allRainfallKnown
        ? `${totalRainfall.toFixed(1)} ${data.units.rainfall} of precipitation is forecast across the next seven days. Check field drainage and avoid waterlogging.`
        : `Precipitation is forecast on ${rainfallDays.length} day${rainfallDays.length === 1 ? "" : "s"} with rainfall data available. Check field drainage and avoid waterlogging.`
    );
  }
  if (maxTemperature >= 35) {
    insights.push(
      `A daily maximum of ${maxTemperature.toFixed(1)}${data.units.temperature} is forecast. Monitor the crop for heat stress and follow local agronomic guidance.`
    );
  }
  if (hasWarmWetConditions) {
    insights.push(
      `Current relative humidity is ${data.current.relative_humidity}% and rain is forecast. Consider monitoring leaves for fungal symptoms; weather alone cannot diagnose disease.`
    );
  }
  if (data.current.wind_speed !== null && data.current.wind_speed >= 25) {
    insights.push(
      `Current wind speed is ${data.current.wind_speed} ${data.units.wind_speed}. Check field conditions and local product guidance before spraying.`
    );
  }
  if (insights.length === 0) {
    const hasWeatherInputs =
      data.current.relative_humidity !== null ||
      data.current.wind_speed !== null ||
      data.forecast.some(
        (day) =>
          day.temperature_max !== null || day.precipitation_sum !== null
      );
    insights.push(
      hasWeatherInputs
        ? "No threshold-based advisory is triggered by the available forecast. Continue routine field monitoring."
        : "There is not enough weather data available to calculate an advisory. Check again later."
    );
  }

  return (
    <section className="weather-card weather-insights">
      <div className="weather-section-heading">
        <div>
          <span className="weather-kicker">ADVISORY MESSAGES</span>
          <h2>Weather Insights for Maize</h2>
        </div>
      </div>
      <p className="weather-insight-source">
        General educational alerts derived from the measurements and forecast
        shown above. These are not disease predictions or diagnoses.
      </p>
      <ul className="weather-insight-list">
        {insights.map((insight) => (
          <li key={insight}>
            <span aria-hidden="true">🌱</span>
            <p>{insight}</p>
          </li>
        ))}
      </ul>
    </section>
  );
}

function WeatherDashboard({ onBack, onLocationSelected }: WeatherDashboardProps) {
  const [query, setQuery] = useState("");
  const [suggestions, setSuggestions] = useState<WeatherLocation[]>([]);
  const [selectedLocation, setSelectedLocation] =
    useState<WeatherLocation | null>(null);
  const [weather, setWeather] = useState<WeatherData | null>(null);
  const [loadingWeather, setLoadingWeather] = useState(false);
  const [searching, setSearching] = useState(false);
  const [locating, setLocating] = useState(false);
  const [weatherError, setWeatherError] = useState("");
  const [searchError, setSearchError] = useState("");
  const [locationMessage, setLocationMessage] = useState("");
  const weatherController = useRef<AbortController | null>(null);
  const reverseController = useRef<AbortController | null>(null);
  const searchController = useRef<AbortController | null>(null);
  const locationRequestId = useRef(0);
  const selectedSearchQuery = useRef<string | null>(null);

  useEffect(() => {
    const cleanedQuery = query.trim();
    if (cleanedQuery === selectedSearchQuery.current) return;
    if (cleanedQuery.length < 2) return;

    const controller = new AbortController();
    searchController.current?.abort();
    searchController.current = controller;
    const timer = window.setTimeout(async () => {
      setSearching(true);
      setSearchError("");
      try {
        const results = await searchWeatherLocations(
          cleanedQuery,
          controller.signal
        );
        if (!controller.signal.aborted) {
          setSuggestions(results);
        }
      } catch (error) {
        if (!controller.signal.aborted) {
          setSuggestions([]);
          setSearchError(
            error instanceof Error
              ? error.message
              : "Location search is temporarily unavailable."
          );
        }
      } finally {
        if (!controller.signal.aborted) setSearching(false);
      }
    }, 350);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
      if (searchController.current === controller) {
        searchController.current = null;
      }
    };
  }, [query]);

  useEffect(
    () => () => {
      weatherController.current?.abort();
      reverseController.current?.abort();
      searchController.current?.abort();
    },
    []
  );

  const loadWeather = (location: WeatherLocation, clearResults = true) => {
    locationRequestId.current += 1;
    const requestId = locationRequestId.current;
    weatherController.current?.abort();
    reverseController.current?.abort();
    const controller = new AbortController();
    weatherController.current = controller;
    setSelectedLocation(location);
    onLocationSelected(location);
    setLocationMessage("");
    setWeatherError("");
    if (clearResults) setWeather(null);
    setLoadingWeather(true);

    void (async () => {
      try {
        const [current, forecast] = await Promise.all([
          fetchCurrentWeather(location, controller.signal),
          fetchWeatherForecast(location, controller.signal),
        ]);
        if (!controller.signal.aborted && requestId === locationRequestId.current) {
          setWeather({
            current: current.current,
            forecast: forecast.forecast,
            units: current.units,
            timezone: current.timezone,
          });
        }
      } catch (error) {
        if (!controller.signal.aborted && requestId === locationRequestId.current) {
          setWeatherError(
            error instanceof Error
              ? error.message
              : "Weather data could not be loaded."
          );
        }
      } finally {
        if (requestId === locationRequestId.current) setLoadingWeather(false);
      }
    })();

    return requestId;
  };

  const selectLocation = (location: WeatherLocation) => {
    selectedSearchQuery.current = location.display_name;
    searchController.current?.abort();
    setSearching(false);
    setQuery(location.display_name);
    setSuggestions([]);
    setSearchError("");
    setLocating(false);
    loadWeather(location);
  };

  const useCurrentLocation = () => {
    setLocationMessage("");
    setWeatherError("");
    setSearchError("");
    if (!navigator.geolocation) {
      setLocationMessage(
        "Location services are unavailable in this browser. Search for a location instead."
      );
      return;
    }

    setLocating(true);
    setLocationMessage("Waiting for location permission and GPS…");
    navigator.geolocation.getCurrentPosition(
      (position) => {
        const latitude = position.coords.latitude;
        const longitude = position.coords.longitude;
        const displayName = `${latitude.toFixed(4)}, ${longitude.toFixed(4)}`;
        const location: WeatherLocation = {
          name: "Current location",
          display_name: displayName,
          latitude,
          longitude,
        };
        const requestId = loadWeather(location);
        selectedSearchQuery.current = displayName;
        searchController.current?.abort();
        setSuggestions([]);
        setSearching(false);
        setQuery(displayName);
        setLocating(false);

        const controller = new AbortController();
        reverseController.current = controller;
        void reverseGeocodeWeatherLocation(latitude, longitude, controller.signal)
          .then((resolvedLocation) => {
            if (
              !controller.signal.aborted &&
              requestId === locationRequestId.current
            ) {
              setSelectedLocation(resolvedLocation);
              onLocationSelected(resolvedLocation);
              selectedSearchQuery.current = resolvedLocation.display_name;
              setQuery(resolvedLocation.display_name);
            }
          })
          .catch(() => {
            if (!controller.signal.aborted && requestId === locationRequestId.current) {
              setLocationMessage(
                "Weather is available for your GPS coordinates, but a place name could not be found."
              );
            }
          });
      },
      (error) => {
        setLocating(false);
        if (error.code === error.PERMISSION_DENIED) {
          setLocationMessage(
            "Location permission was denied. Allow location access in your browser settings or search for a place."
          );
        } else if (error.code === error.POSITION_UNAVAILABLE) {
          setLocationMessage(
            "Your current location is unavailable. Check GPS settings or search for a place."
          );
        } else {
          setLocationMessage(
            "Getting your location timed out. Try again or search for a place."
          );
        }
      },
      { enableHighAccuracy: false, maximumAge: 60_000, timeout: 12_000 }
    );
  };

  const formattedCurrentTime = weather?.current.time
    ? `${weather.current.time}${weather.timezone ? ` (${weather.timezone})` : ""}`
    : null;

  return (
    <section className="weather-page">
      <button className="back-btn weather-back" onClick={onBack}>
        ← Back to Dashboard
      </button>

      <div className="weather-page-heading">
        <span className="weather-kicker">LOCAL CONDITIONS & OUTLOOK</span>
        <h1>Weather Forecast</h1>
        <p>Current conditions and a seven-day forecast for your selected location.</p>
      </div>

      <section className="weather-card weather-location-card">
        <div className="weather-section-heading">
          <div>
            <span className="weather-kicker">LOCATION</span>
            <h2>Choose a place</h2>
          </div>
        </div>
        <div className="weather-location-controls">
          <div className="weather-search-wrap">
            <label htmlFor="weather-location-search">Search village, town, city or district</label>
            <input
              id="weather-location-search"
              type="search"
              value={query}
              autoComplete="off"
              placeholder="For example, Pune or Nairobi"
              onChange={(event) => {
                selectedSearchQuery.current = null;
                searchController.current?.abort();
                setSuggestions([]);
                setSearchError("");
                setSearching(false);
                setQuery(event.target.value);
                setSelectedLocation(null);
                onLocationSelected(null);
                setWeather(null);
              }}
            />
            {searching && <span className="weather-search-status">Searching locations…</span>}
            {suggestions.length > 0 && (
              <ul className="weather-suggestions" role="listbox">
                {suggestions.map((location) => (
                  <li key={`${location.latitude}-${location.longitude}-${location.display_name}`}>
                    <button
                      type="button"
                      role="option"
                      aria-selected={false}
                      onClick={() => selectLocation(location)}
                    >
                      <strong>{location.name}</strong>
                      <span>
                        {[location.admin2, location.admin1, location.country]
                          .filter(Boolean)
                          .join(", ")}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
            {query.trim().length >= 2 &&
              (!selectedLocation ||
                query.trim() !== selectedLocation.display_name) &&
              !searching &&
              suggestions.length === 0 &&
              !searchError && (
                <span className="weather-search-status">
                  No matching locations found.
                </span>
              )}
            {searchError && <p className="weather-inline-error">{searchError}</p>}
          </div>
          <button
            className="weather-secondary-button"
            type="button"
            onClick={useCurrentLocation}
            disabled={locating}
          >
            {locating ? "Finding location…" : "Use My Current Location"}
          </button>
        </div>
        {locationMessage && (
          <p className="weather-location-message" role="status">
            {locationMessage}
          </p>
        )}
        {selectedLocation && (
          <div className="weather-selected-location">
            <span>Selected location</span>
            <strong>{selectedLocation.display_name}</strong>
            <span>
              {selectedLocation.latitude.toFixed(4)},{" "}
              {selectedLocation.longitude.toFixed(4)}
            </span>
          </div>
        )}
        {selectedLocation && (
          <button
            className="weather-refresh-button"
            type="button"
            onClick={() => loadWeather(selectedLocation, false)}
            disabled={loadingWeather}
          >
            {loadingWeather ? "Refreshing…" : "↻ Refresh weather"}
          </button>
        )}
      </section>

      {loadingWeather && (
        <div className="weather-loading" role="status">
          <span className="weather-spinner" />
          <span>Loading current conditions and the seven-day forecast…</span>
        </div>
      )}

      {weatherError && (
        <div className="weather-error" role="alert">
          <strong>Weather data is unavailable</strong>
          <p>{weatherError}</p>
          {selectedLocation && (
            <button
              className="weather-secondary-button"
              type="button"
              onClick={() => loadWeather(selectedLocation, false)}
              disabled={loadingWeather}
            >
              Retry
            </button>
          )}
        </div>
      )}

      {weather && selectedLocation && (
        <>
          <section className="weather-current-card">
            <div className="weather-current-main">
              <div>
                <span className="weather-kicker">CURRENT WEATHER</span>
                <h2>{selectedLocation.display_name}</h2>
                {formattedCurrentTime && <p>Provider local time: {formattedCurrentTime}</p>}
              </div>
              <div className="weather-current-reading">
                <span className="weather-current-icon" aria-hidden="true">
                  {weatherIcon(weather.current.weather_code)}
                </span>
                <strong>
                  {displayNumber(weather.current.temperature, 1)}
                  {weather.current.temperature !== null
                    ? weather.units.temperature
                    : ""}
                </strong>
                <span>{weather.current.condition ?? "Conditions unavailable"}</span>
                {weather.current.feels_like !== null && (
                  <span>
                    Feels like {displayNumber(weather.current.feels_like, 1)}
                    {weather.units.feels_like}
                  </span>
                )}
              </div>
            </div>
            <div className="weather-current-metrics">
              <div>
                <span>Relative humidity</span>
                <strong>
                  {weather.current.relative_humidity === null
                    ? "Not available"
                    : `${displayNumber(weather.current.relative_humidity)}${weather.units.relative_humidity}`}
                </strong>
              </div>
              <div>
                <span>Current rainfall</span>
                <strong>
                  {weather.current.rainfall === null
                    ? "Not available"
                    : `${displayNumber(weather.current.rainfall, 1)} ${weather.units.rainfall}`}
                </strong>
              </div>
              <div>
                <span>Current-hour precipitation probability</span>
                <strong>
                  {weather.current.precipitation_probability === null
                    ? "Not provided for current conditions"
                    : `${displayNumber(weather.current.precipitation_probability)}${weather.units.precipitation_probability}`}
                </strong>
              </div>
              <div>
                <span>Wind speed</span>
                <strong>
                  {weather.current.wind_speed === null
                    ? "Not available"
                    : `${displayNumber(weather.current.wind_speed, 1)} ${weather.units.wind_speed}`}
                </strong>
              </div>
            </div>
          </section>

          <section className="weather-card">
            <div className="weather-section-heading">
              <div>
                <span className="weather-kicker">NEXT SEVEN DAYS</span>
                <h2>Daily forecast</h2>
              </div>
            </div>
            {weather.forecast.length === 0 ? (
              <p className="weather-chart-empty">No daily forecast data was returned.</p>
            ) : (
              <div className="weather-forecast-grid">
                {weather.forecast.map((day, index) => {
                  const date = formatForecastDate(day.date);
                  return (
                    <article className="weather-day-card" key={day.date}>
                      <span className="weather-day-name">
                        {index === 0 ? "Today" : date.weekday}
                      </span>
                      <span className="weather-day-date">{date.date}</span>
                      <span className="weather-day-icon" aria-hidden="true">
                        {weatherIcon(day.weather_code)}
                      </span>
                      <span className="weather-day-condition">
                        {day.condition ?? "Conditions unavailable"}
                      </span>
                      <strong>
                        {displayNumber(day.temperature_max)}
                        {day.temperature_max === null ? "" : weather.units.temperature}
                        {" / "}
                        {displayNumber(day.temperature_min)}
                        {day.temperature_min === null ? "" : weather.units.temperature}
                      </strong>
                      <span>
                        Rain{" "}
                        {day.precipitation_sum === null
                          ? "not available"
                          : `${displayNumber(day.precipitation_sum, 1)} ${weather.units.rainfall}`}
                      </span>
                      <span>
                        Probability{" "}
                        {day.precipitation_probability_max === null
                          ? "not available"
                          : `${displayNumber(day.precipitation_probability_max)}${weather.units.precipitation_probability}`}
                      </span>
                    </article>
                  );
                })}
              </div>
            )}
          </section>

          <section className="weather-chart-grid">
            <article className="weather-card weather-chart-card">
              <div className="weather-section-heading">
                <div>
                  <span className="weather-kicker">TEMPERATURE</span>
                  <h2>Seven-day temperature variation</h2>
                </div>
              </div>
              <div className="weather-chart-legend">
                <span><i className="legend-high" /> Daily maximum</span>
                <span><i className="legend-low" /> Daily minimum</span>
              </div>
              <TemperatureChart
                forecast={weather.forecast}
                unit={weather.units.temperature}
              />
            </article>
            <article className="weather-card weather-chart-card">
              <div className="weather-section-heading">
                <div>
                  <span className="weather-kicker">PRECIPITATION</span>
                  <h2>Seven-day rainfall forecast</h2>
                </div>
              </div>
              <div className="weather-chart-legend">
                <span><i className="legend-rain" /> Daily precipitation</span>
              </div>
              <RainfallChart
                forecast={weather.forecast}
                unit={weather.units.rainfall}
              />
            </article>
          </section>

          <WeatherInsights data={weather} />
          <p className="weather-attribution">
            Weather forecast:{" "}
            <a href="https://open-meteo.com/" target="_blank" rel="noreferrer">
              Open-Meteo
            </a>
            . Place names: GeoNames via Open-Meteo Geocoding and{" "}
            <a
              href="https://www.openstreetmap.org/copyright"
              target="_blank"
              rel="noreferrer"
            >
              OpenStreetMap contributors
            </a>
            .
          </p>
        </>
      )}

      {!selectedLocation && !weatherError && (
        <div className="weather-empty-state">
          <span aria-hidden="true">🌦️</span>
          <h2>Choose a location to view local weather</h2>
          <p>Search for a place or use your current location.</p>
        </div>
      )}
    </section>
  );
}

export default WeatherDashboard;
