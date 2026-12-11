import { useState } from "react";
import type { SeverityAnalysis } from "../services/predictionApi";

type SeverityAnalysisResultsProps = {
  analysis?: SeverityAnalysis;
};

const scientificDisclaimer =
  "Grad-CAM activation area represents regions highlighted by the model within the estimated leaf region. It does not measure the actual infected or nutrient-deficient tissue area. The activation category is experimental and has not been independently validated.";

const visualizations = [
  { key: "leaf_mask", label: "Leaf Segmentation Mask" },
  { key: "gradcam_heatmap", label: "Grad-CAM Heatmap" },
  { key: "binary_activation_mask", label: "Binary Activation Mask" },
  { key: "overlay", label: "Grad-CAM Overlay" },
] as const;

type SeverityImageProps = {
  label: string;
  source?: string | null;
};

function SeverityImage({ label, source }: SeverityImageProps) {
  const [failedSource, setFailedSource] = useState<string | null>(null);

  if (
    typeof source !== "string" ||
    !source.startsWith("data:image/") ||
    source === failedSource
  ) {
    return (
      <p className="severity-image-unavailable">
        This visualization is unavailable.
      </p>
    );
  }

  return (
    <img
      src={source}
      alt={label}
      loading="lazy"
      onError={() => setFailedSource(source)}
    />
  );
}

function formatNumber(value: unknown, suffix = ""): string {
  return typeof value === "number" && Number.isFinite(value)
    ? `${value.toFixed(2)}${suffix}`
    : "Unavailable";
}

function SeverityAnalysisResults({
  analysis,
}: SeverityAnalysisResultsProps) {
  const isSuccessful = analysis?.status === "success";

  return (
    <section
      className="severity-analysis"
      aria-live="polite"
      aria-labelledby="severity-analysis-title"
    >
      <span className="eyebrow">EXPERIMENTAL ANALYSIS</span>
      <h2 id="severity-analysis-title">
        Experimental Activation-Area Analysis
      </h2>

      {isSuccessful ? (
        <>
          <div className="severity-metrics">
            <div className="severity-metric">
              <span>Grad-CAM Activation Area (%)</span>
              <strong>
                {formatNumber(analysis.activation_area_percentage, "%")}
              </strong>
            </div>
            <div className="severity-metric">
              <span>Experimental Activation Category</span>
              <strong>
                {typeof analysis.experimental_activation_category ===
                "string"
                  ? analysis.experimental_activation_category
                  : "Unavailable"}
              </strong>
            </div>
            <div className="severity-metric">
              <span>Threshold Used</span>
              <strong>{formatNumber(analysis.threshold)}</strong>
            </div>
          </div>

          <div className="severity-image-grid">
            {visualizations.map(({ key, label }) => {
              const source = analysis[key];

              return (
                <figure className="severity-image-card" key={key}>
                  <figcaption>{label}</figcaption>
                  <SeverityImage label={label} source={source} />
                </figure>
              );
            })}
          </div>

          {typeof analysis.explanation === "string" &&
            analysis.explanation.length > 0 && (
            <p className="severity-explanation">{analysis.explanation}</p>
          )}
        </>
      ) : (
        <div className="severity-unavailable" role="status">
          <strong>Severity analysis is unavailable.</strong>
          <p>
            The successful classification result is still available. No
            activation-area estimate or severity visualizations are shown.
          </p>
          {typeof analysis?.explanation === "string" &&
            analysis.explanation.length > 0 && <p>{analysis.explanation}</p>}
        </div>
      )}

      <p className="severity-disclaimer">{scientificDisclaimer}</p>
    </section>
  );
}

export default SeverityAnalysisResults;
