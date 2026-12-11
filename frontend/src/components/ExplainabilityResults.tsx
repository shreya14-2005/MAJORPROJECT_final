import { useState } from "react";

type ExplanationMethod = "gradcam" | "gradcam_plus_plus";
type ImageView = "original" | "heatmap" | "overlay";

type ExplanationVisuals = {
  heatmap?: string;
  overlay?: string;
};

type ExplainabilityResultsProps = {
  originalImage?: string | null;
  explanations?: Partial<Record<ExplanationMethod, ExplanationVisuals>>;
  errors?: Record<string, string>;
  predictedClass?: string;
  confidence?: number;
  loading?: boolean;
};

const methodLabels: Record<ExplanationMethod, string> = {
  gradcam: "Grad-CAM",
  gradcam_plus_plus: "Grad-CAM++",
};

const viewLabels: Record<ImageView, string> = {
  original: "Original",
  heatmap: "Heatmap",
  overlay: "Overlay",
};

function ExplainabilityResults({
  originalImage,
  explanations = {},
  errors = {},
  predictedClass,
  confidence,
  loading = false,
}: ExplainabilityResultsProps) {
  const [method, setMethod] = useState<ExplanationMethod>("gradcam");
  const [view, setView] = useState<ImageView>("original");
  const [failedSource, setFailedSource] = useState<string | null>(null);

  const visuals = explanations[method];
  const source =
    view === "original"
      ? originalImage
      : visuals?.[view];
  const explanationError =
    view === "original" ? errors.original : errors[method];
  const methodError = errors[method];

  const confidenceText =
    typeof confidence === "number"
      ? `${(confidence * 100).toFixed(2)}%`
      : "Unavailable";

  return (
    <section className="explainability-results" aria-live="polite">
      <div className="explainability-heading">
        <div>
          <span className="eyebrow">MODEL EXPLANATION</span>
          <h2>Understand the Prediction</h2>
        </div>
        <div className="explainability-prediction">
          <span>Predicted class</span>
          <strong>{predictedClass ?? "Pending"}</strong>
          <span>Confidence: {confidenceText}</span>
        </div>
      </div>

      <div className="explainability-controls">
        <label>
          Explanation method
          <select
            value={method}
            onChange={(event) =>
              setMethod(event.target.value as ExplanationMethod)
            }
            disabled={loading}
          >
            {Object.entries(methodLabels).map(([value, label]) => (
              <option value={value} key={value}>
                {label}
              </option>
            ))}
          </select>
        </label>

        <label>
          Image view
          <select
            value={view}
            onChange={(event) => setView(event.target.value as ImageView)}
            disabled={loading}
          >
            {Object.entries(viewLabels).map(([value, label]) => (
              <option value={value} key={value}>
                {label}
              </option>
            ))}
          </select>
        </label>
      </div>

      {!loading && view === "original" && methodError && (
        <p className="explainability-error">
          {methodLabels[method]} is unavailable: {methodError}
        </p>
      )}

      <div className="explainability-image-frame">
        {loading && (
          <div className="explainability-loading" role="status">
            <span className="loading-spinner" />
            <span>Generating explanation visualizations...</span>
          </div>
        )}

        {source && failedSource !== source ? (
          <img
            src={source}
            alt={`${viewLabels[view]} image using ${methodLabels[method]}`}
            onError={() => setFailedSource(source)}
          />
        ) : !loading && explanationError ? (
          <p className="explainability-error">
            {view === "original"
              ? "The original image could not be displayed."
              : `${methodLabels[method]} is unavailable: ${explanationError}`}
          </p>
        ) : !loading ? (
          <p className="explainability-unavailable">
            {source && failedSource === source
              ? "This visualization could not be loaded."
              : "This visualization is not available."}
          </p>
        ) : null}
      </div>

      <p className="explainability-note">
        Heatmaps highlight image regions that influenced the model. They do
        not estimate disease or deficiency severity.
      </p>
    </section>
  );
}

export default ExplainabilityResults;
