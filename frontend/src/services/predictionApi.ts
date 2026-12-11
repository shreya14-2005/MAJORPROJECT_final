export type PredictionModule = "disease" | "nutrient";

export type SeverityAnalysis = {
  status?: string;
  activation_area_percentage?: number | null;
  experimental_activation_category?: string | null;
  threshold?: number | null;
  leaf_mask?: string | null;
  gradcam_heatmap?: string | null;
  binary_activation_mask?: string | null;
  overlay?: string | null;
  explanation?: string | null;
};

export type PredictionResult = {
  predicted_class: string;
  confidence: number;
  class_probabilities?: Record<string, number>;
  confidence_status?: string;
  out_of_distribution_status?: string;
  status?: string;
  error?: string | null;
  disclaimer?: string;
  quality?: {
    warnings?: string[];
    width?: number;
    height?: number;
  };
  original_image?: string | null;
  explanations?: {
    gradcam?: {
      heatmap?: string;
      overlay?: string;
    };
    gradcam_plus_plus?: {
      heatmap?: string;
      overlay?: string;
    };
  };
  explanation_errors?: Record<string, string>;
  severity_analysis?: SeverityAnalysis;
  [key: string]: unknown;
};

const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL ?? "").trim().replace(/\/+$/, "");

const predictionEndpoints: Record<PredictionModule, string> = {
  disease: "/api/v1/disease/predict",
  nutrient: "/api/v1/nutrients/predict",
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function responseError(payload: unknown, status: number): string {
  if (isRecord(payload) && typeof payload.detail === "string") {
    return payload.detail;
  }

  if (isRecord(payload) && Array.isArray(payload.detail)) {
    const messages = payload.detail
      .map((item) =>
        isRecord(item) && typeof item.msg === "string" ? item.msg : null
      )
      .filter((message): message is string => message !== null);
    if (messages.length > 0) return messages.join("; ");
  }

  return `Prediction failed (HTTP ${status}). Please try again.`;
}

export async function predictImage(
  module: PredictionModule,
  file: File,
  signal?: AbortSignal
): Promise<PredictionResult> {
  const formData = new FormData();
  formData.append("file", file);

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${predictionEndpoints[module]}`, {
      method: "POST",
      body: formData,
      signal,
    });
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
    throw new Error(responseError(payload, response.status));
  }

  if (
    !isRecord(payload) ||
    typeof payload.predicted_class !== "string" ||
    payload.predicted_class.trim() === "" ||
    typeof payload.confidence !== "number" ||
    !Number.isFinite(payload.confidence) ||
    payload.confidence < 0 ||
    payload.confidence > 1
  ) {
    throw new Error(
      "The prediction service returned an incomplete classification response."
    );
  }

  return payload as PredictionResult;
}
