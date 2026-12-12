import {
  fetchCurrentWeather,
  fetchWeatherForecast,
  type WeatherData,
  type WeatherLocation,
} from "./weatherApi";
import type { PredictionModule, PredictionResult } from "./predictionApi";

export type RecommendationRequest = {
  module: PredictionModule;
  predicted_class: string;
  confidence: number;
  class_probabilities?: Record<string, number>;
  confidence_status?: string;
  gradcam_activation_percentage?: number;
  experimental_activation_category?: string;
  growth_stage?: string;
  location?: string;
  weather?: WeatherData;
};

export type RecommendationObservation = {
  label: string;
  value: unknown;
  source: string;
  note?: string;
};

export type CropRecommendation = {
  category: string;
  title: string;
  action: string;
  reason: string;
  evidence: Array<Record<string, unknown>>;
};

export type RecommendationResponse = {
  module: PredictionModule;
  predicted_class: string;
  confidence: number;
  explanation_mode: string;
  observations: RecommendationObservation[];
  recommendations: CropRecommendation[];
  monitoring_checklist: string[];
  missing_information: string[];
  disclaimer: string;
};

const RECOMMENDATION_API_BASE_URL = (
  import.meta.env.VITE_RECOMMENDATION_API_BASE_URL ?? "http://127.0.0.1:8002"
)
  .trim()
  .replace(/\/+$/, "");

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export async function fetchRecommendationWeather(
  location: WeatherLocation,
  signal: AbortSignal
): Promise<WeatherData> {
  const [current, forecast] = await Promise.all([
    fetchCurrentWeather(location, signal),
    fetchWeatherForecast(location, signal),
  ]);
  return {
    current: current.current,
    forecast: forecast.forecast,
    units: current.units,
    timezone: current.timezone,
  };
}

export async function generateCropRecommendations(
  analysis: { module: PredictionModule; result: PredictionResult },
  options: {
    growthStage: string;
    location: WeatherLocation | null;
    weather: WeatherData | null;
  },
  signal?: AbortSignal
): Promise<RecommendationResponse> {
  const severity = analysis.result.severity_analysis;
  const payload: RecommendationRequest = {
    module: analysis.module,
    predicted_class: analysis.result.predicted_class,
    confidence: analysis.result.confidence,
    class_probabilities: analysis.result.class_probabilities,
    confidence_status: analysis.result.confidence_status,
    gradcam_activation_percentage:
      typeof severity?.activation_area_percentage === "number"
        ? severity.activation_area_percentage
        : undefined,
    experimental_activation_category:
      typeof severity?.experimental_activation_category === "string"
        ? severity.experimental_activation_category
        : undefined,
    growth_stage: options.growthStage || undefined,
    location: options.location?.display_name,
    weather: options.weather ?? undefined,
  };

  let response: Response;
  try {
    response = await fetch(
      `${RECOMMENDATION_API_BASE_URL}/api/v1/recommendations/generate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
      }
    );
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw error;
    }
    throw new Error(
      "Could not reach the PlantHealthAI recommendation API. Check that its backend is running.",
      { cause: error }
    );
  }

  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const detail =
      isRecord(body) && typeof body.detail === "string"
        ? body.detail
        : `Recommendation request failed (HTTP ${response.status}).`;
    throw new Error(detail);
  }
  if (
    !isRecord(body) ||
    !Array.isArray(body.observations) ||
    !Array.isArray(body.recommendations) ||
    !Array.isArray(body.monitoring_checklist) ||
    !Array.isArray(body.missing_information) ||
    typeof body.disclaimer !== "string"
  ) {
    throw new Error("The recommendation service returned an invalid response.");
  }
  return body as RecommendationResponse;
}
