import { useEffect, useRef, useState } from "react";
import {
  fetchRecommendationWeather,
  generateCropRecommendations,
  type RecommendationResponse,
} from "../services/recommendationApi";
import type { PredictionModule, PredictionResult } from "../services/predictionApi";
import type { WeatherData, WeatherLocation } from "../services/weatherApi";
import "./CropAdvisor.css";

type CropAdvisorProps = {
  analysis: { module: PredictionModule; result: PredictionResult } | null;
  weatherLocation: WeatherLocation | null;
  onBack: () => void;
  onChooseWeatherLocation: () => void;
};

const growthStages = [
  "Emergence / seedling",
  "Vegetative growth",
  "Tasseling",
  "Silking",
  "Grain filling",
  "Maturity",
];

function displayObservationValue(value: unknown): string {
  if (typeof value === "string" || typeof value === "number") return String(value);
  if (value === null || value === undefined) return "Not available";
  return JSON.stringify(value);
}

function CropAdvisor({
  analysis,
  weatherLocation,
  onBack,
  onChooseWeatherLocation,
}: CropAdvisorProps) {
  const [growthStage, setGrowthStage] = useState("");
  const [weatherLoading, setWeatherLoading] = useState(false);
  const [weatherError, setWeatherError] = useState("");
  const weatherLocationKey = weatherLocation
    ? `${weatherLocation.latitude},${weatherLocation.longitude}`
    : null;
  const [cachedWeather, setCachedWeather] = useState<{
    locationKey: string;
    data: WeatherData;
  } | null>(null);
  const [recommendation, setRecommendation] =
    useState<RecommendationResponse | null>(null);
  const [recommendationLoading, setRecommendationLoading] = useState(false);
  const [error, setError] = useState("");
  const requestController = useRef<AbortController | null>(null);

  const selectedWeather =
    weatherLocationKey &&
    cachedWeather?.locationKey === weatherLocationKey
      ? cachedWeather.data
      : null;

  useEffect(
    () => () => requestController.current?.abort(),
    []
  );

  const generate = async () => {
    if (!analysis || recommendationLoading || weatherLoading) return;
    requestController.current?.abort();
    const controller = new AbortController();
    requestController.current = controller;
    setRecommendationLoading(true);
    setRecommendation(null);
    setError("");
    setWeatherError("");
    let availableWeather = selectedWeather;
    try {
      if (weatherLocation && !availableWeather) {
        setWeatherLoading(true);
        try {
          availableWeather = await fetchRecommendationWeather(
            weatherLocation,
            controller.signal
          );
          setCachedWeather({
            locationKey: `${weatherLocation.latitude},${weatherLocation.longitude}`,
            data: availableWeather,
          });
        } catch (cause) {
          if (controller.signal.aborted) return;
          setWeatherError(
            cause instanceof Error
              ? cause.message
              : "Weather is unavailable; recommendations can still be generated."
          );
          availableWeather = null;
        } finally {
          if (!controller.signal.aborted) setWeatherLoading(false);
        }
      }
      const result = await generateCropRecommendations(
        analysis,
        {
          growthStage,
          location: weatherLocation,
          weather: availableWeather,
        },
        controller.signal
      );
      if (!controller.signal.aborted) setRecommendation(result);
    } catch (cause) {
      if (!controller.signal.aborted) {
        setError(
          cause instanceof Error
            ? cause.message
            : "Recommendations could not be generated."
        );
      }
    } finally {
      if (!controller.signal.aborted) {
        setWeatherLoading(false);
        setRecommendationLoading(false);
        requestController.current = null;
      }
    }
  };

  return (
    <section className="crop-advisor-page">
      <button className="back-btn" onClick={onBack}>
        ← Back
      </button>
      <div className="crop-advisor-heading">
        <span className="eyebrow">FIELD GUIDANCE</span>
        <h1>AI Crop Advisor</h1>
        <p>
          Educational, rule-based suggestions from your latest image analysis
          and available local weather. They are not a diagnosis.
        </p>
      </div>

      {!analysis ? (
        <section className="advisor-panel advisor-empty">
          <h2>No recent crop analysis</h2>
          <p>
            Run a disease or nutrient image analysis first. Its prediction and
            confidence will be used automatically here.
          </p>
          <button className="primary-btn" onClick={onBack}>
            Return to detection modules
          </button>
        </section>
      ) : (
        <>
          <section className="advisor-panel advisor-inputs">
            <div>
              <span className="eyebrow">LATEST MODEL OBSERVATION</span>
              <h2>
                {analysis.module === "disease" ? "Disease" : "Nutrient"}:{" "}
                {analysis.result.predicted_class}
              </h2>
              <p>
                Model confidence:{" "}
                {(analysis.result.confidence * 100).toFixed(1)}%
              </p>
              {weatherLocation ? (
                <p>Weather location: {weatherLocation.display_name}</p>
              ) : (
                <p>No weather location selected. Recommendations still work without weather.</p>
              )}
            </div>
            <label>
              Crop growth stage (optional)
              <select
                value={growthStage}
                onChange={(event) => {
                  setGrowthStage(event.target.value);
                  setRecommendation(null);
                }}
              >
                <option value="">Not provided</option>
                {growthStages.map((stage) => (
                  <option value={stage} key={stage}>
                    {stage}
                  </option>
                ))}
              </select>
            </label>
            <div className="advisor-actions">
              <button
                className="advisor-secondary-button"
                type="button"
                onClick={onChooseWeatherLocation}
              >
                {weatherLocation ? "Change weather location" : "Choose weather location"}
              </button>
              <button
                className="primary-btn"
                type="button"
                disabled={recommendationLoading || weatherLoading}
                onClick={generate}
              >
                {weatherLoading
                  ? "Loading available weather…"
                  : recommendationLoading
                    ? "Preparing advice…"
                    : "Generate Recommendations"}
              </button>
            </div>
            {weatherError && (
              <p className="advisor-weather-note" role="status">
                {weatherError} Weather-specific advice will be omitted.
              </p>
            )}
          </section>

          {error && (
            <div className="advisor-error" role="alert">
              <strong>Could not generate recommendations</strong>
              <p>{error}</p>
              <button className="advisor-secondary-button" onClick={generate}>
                Retry
              </button>
            </div>
          )}

          {recommendation && (
            <div className="advisor-results">
              <section className="advisor-panel">
                <span className="eyebrow">MODEL AND WEATHER OBSERVATIONS</span>
                <h2>What the inputs show</h2>
                <div className="advisor-observation-grid">
                  {recommendation.observations.map((observation, index) => (
                    <article className="advisor-observation" key={`${observation.label}-${index}`}>
                      <strong>{observation.label}</strong>
                      <span>{displayObservationValue(observation.value)}</span>
                      <small>{observation.source}</small>
                      {observation.note && <p>{observation.note}</p>}
                    </article>
                  ))}
                </div>
              </section>

              <section className="advisor-panel">
                <span className="eyebrow">EDUCATIONAL SUGGESTIONS</span>
                <h2>Recommendations</h2>
                <div className="advisor-recommendation-grid">
                  {recommendation.recommendations.map((item, index) => (
                    <article className="advisor-recommendation" key={`${item.category}-${index}`}>
                      <span>{item.category.replaceAll("_", " ")}</span>
                      <h3>{item.title}</h3>
                      <p>{item.action}</p>
                      <small>Why: {item.reason}</small>
                    </article>
                  ))}
                </div>
              </section>

              <section className="advisor-panel">
                <span className="eyebrow">FOLLOW-UP</span>
                <h2>Monitoring checklist</h2>
                <ul className="advisor-checklist">
                  {recommendation.monitoring_checklist.map((item, index) => (
                    <li key={`${item}-${index}`}>
                      <input type="checkbox" aria-label={`Mark checklist item ${index + 1} complete`} />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </section>

              {recommendation.missing_information.length > 0 && (
                <section className="advisor-panel advisor-missing">
                  <h2>Information not provided</h2>
                  <ul>
                    {recommendation.missing_information.map((item) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>
                </section>
              )}

              <p className="advisor-disclaimer">{recommendation.disclaimer}</p>
            </div>
          )}
        </>
      )}
    </section>
  );
}

export default CropAdvisor;
