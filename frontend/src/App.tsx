
import { useEffect, useRef, useState } from "react";
import ExplainabilityResults from "./components/ExplainabilityResults";
import CropAdvisor from "./components/CropAdvisor";
import SeverityAnalysisResults from "./components/SeverityAnalysisResults";
import WeatherDashboard from "./components/WeatherDashboard";
import {
  predictImage,
  type PredictionModule,
  type PredictionResult,
} from "./services/predictionApi";
import type { WeatherLocation } from "./services/weatherApi";
import "./App.css";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const allowedExtensions = /\.(jpe?g|png|webp)$/i;
const allowedMimeTypes = new Set(["image/jpeg", "image/png", "image/webp"]);

function validateImage(file: File): string | null {
  if (file.size === 0) return "The selected file is empty.";
  if (file.size > MAX_UPLOAD_BYTES) {
    return "The image exceeds the 10 MB upload limit.";
  }
  if (!allowedExtensions.test(file.name)) {
    return "Unsupported image format. Please choose a JPG, PNG or WEBP image.";
  }
  if (file.type && !allowedMimeTypes.has(file.type)) {
    return "The selected file is not a supported image format.";
  }
  return null;
}

function App() {
  const [activeModule, setActiveModule] = useState<PredictionModule | null>(null);
  const [showWeather, setShowWeather] = useState(false);
  const [showAdvisor, setShowAdvisor] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [latestAnalysis, setLatestAnalysis] = useState<{
    module: PredictionModule;
    result: PredictionResult;
  } | null>(null);
  const [weatherLocation, setWeatherLocation] =
    useState<WeatherLocation | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const requestController = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(
    () => () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    },
    [previewUrl]
  );

  useEffect(
    () => () => {
      requestController.current?.abort();
    },
    []
  );

  const goHome = () => {
    requestController.current?.abort();
    requestController.current = null;
    setActiveModule(null);
    setShowWeather(false);
    setShowAdvisor(false);
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError("");
    setLoading(false);
  };

  const openModule = (module: PredictionModule) => {
    requestController.current?.abort();
    requestController.current = null;
    setShowWeather(false);
    setShowAdvisor(false);
    setActiveModule(module);
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setLatestAnalysis(null);
    setError("");
  };

  const openWeather = () => {
    requestController.current?.abort();
    requestController.current = null;
    setActiveModule(null);
    setShowWeather(true);
    setShowAdvisor(false);
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError("");
    setLoading(false);
  };

  const openAdvisor = () => {
    requestController.current?.abort();
    requestController.current = null;
    setShowWeather(false);
    setShowAdvisor(true);
    setLoading(false);
  };

  const handlePrediction = async () => {
    if (!selectedFile || !activeModule || loading) return;

    const controller = new AbortController();
    requestController.current = controller;
    setLoading(true);
    setError("");
    setResult(null);
    setLatestAnalysis(null);

    try {
      const prediction = await predictImage(
        activeModule,
        selectedFile,
        controller.signal
      );
      if (!controller.signal.aborted) {
        setResult(prediction);
        setLatestAnalysis({ module: activeModule, result: prediction });
      }
    } catch (err) {
      if (!controller.signal.aborted) {
        setError(
          err instanceof Error
            ? err.message
            : "The prediction request could not be completed."
        );
      }
    } finally {
      if (requestController.current === controller) {
        requestController.current = null;
        setLoading(false);
      }
    }
  };

  const formatConfidence = (value?: number) =>
    typeof value === "number" && Number.isFinite(value)
      ? `${(value * 100).toFixed(2)}%`
      : "Unavailable";

  const rawProbabilities = result?.class_probabilities;
  const isProbabilityObject =
    typeof rawProbabilities === "object" &&
    rawProbabilities !== null &&
    !Array.isArray(rawProbabilities);
  const probabilityEntries = Object.entries(
    isProbabilityObject ? rawProbabilities : {}
  )
    .filter(
      ([, probability]) =>
        typeof probability === "number" &&
        Number.isFinite(probability) &&
        probability >= 0 &&
        probability <= 1
    )
    .sort((a, b) => b[1] - a[1]);
  const hasIncompleteProbabilities =
    rawProbabilities !== undefined &&
    rawProbabilities !== null &&
    (!isProbabilityObject ||
      probabilityEntries.length < Object.keys(rawProbabilities).length);
  const qualityWarnings = Array.isArray(result?.quality?.warnings)
    ? result.quality.warnings.filter(
        (warning): warning is string => typeof warning === "string"
      )
    : [];
  const confidenceStatus =
    typeof result?.confidence_status === "string"
      ? result.confidence_status
      : undefined;
  const outOfDistributionStatus =
    typeof result?.out_of_distribution_status === "string"
      ? result.out_of_distribution_status
      : undefined;

  return (
    <div className="app">
      <header className="navbar">
        <div className="brand" onClick={goHome}>
          🌱 PlantHealthAI
        </div>

        <nav>
          <button onClick={goHome}>Home</button>
          <a href="#modules">Detection Modules</a>
          <button onClick={openWeather}>Weather Forecast</button>
          <button onClick={openAdvisor}>AI Crop Advisor</button>
          <a href="#about">About</a>
        </nav>
      </header>

      <main>
        {showWeather ? (
          <WeatherDashboard
            onBack={goHome}
            onLocationSelected={setWeatherLocation}
          />
        ) : showAdvisor ? (
          <CropAdvisor
            analysis={latestAnalysis}
            weatherLocation={weatherLocation}
            onBack={() => setShowAdvisor(false)}
            onChooseWeatherLocation={openWeather}
          />
        ) : !activeModule ? (
          <>
            <section className="hero">
              <span className="eyebrow">AI-POWERED AGRICULTURE</span>
              <h1>Smart Maize Plant Health Detection</h1>
              <p>
                An intelligent system for identifying maize leaf
                diseases and nutrient deficiencies using deep learning.
              </p>
              <a className="primary-btn" href="#modules">
                Explore Detection Modules →
              </a>
            </section>

            <section className="modules" id="modules">
              <div className="section-heading">
                <span className="eyebrow">OUR TECHNOLOGY</span>
                <h2>Plant Health Detection</h2>
                <p>Choose a module to analyse your maize leaf image.</p>
              </div>

              <div className="module-grid">
                <article className="module-card">
                  <div className="module-icon">🔬</div>
                  <span className="module-tag">MODULE 01</span>
                  <h3>Maize Disease Detection</h3>
                  <p>
                    Identify maize leaf diseases using a trained
                    deep learning classification model.
                  </p>
                  <button
                    className="primary-btn"
                    onClick={() => openModule("disease")}
                  >
                    Open Disease Detection →
                  </button>
                </article>

                <article className="module-card">
                  <div className="module-icon">🌿</div>
                  <span className="module-tag">MODULE 02</span>
                  <h3>Nutrient Deficiency Detection</h3>
                  <p>
                    Identify visual symptoms associated with five
                    maize nutrient categories.
                  </p>
                  <button
                    className="primary-btn"
                    onClick={() => openModule("nutrient")}
                  >
                    Open Nutrient Detection →
                  </button>
                </article>

                <article className="module-card">
                  <div className="module-icon">🌦️</div>
                  <span className="module-tag">MODULE 03</span>
                  <h3>Weather Forecast</h3>
                  <p>
                    Check local conditions, a seven-day forecast and
                    educational weather insights for maize.
                  </p>
                  <button className="primary-btn" onClick={openWeather}>
                    Open Weather Forecast →
                  </button>
                </article>

                <article className="module-card">
                  <div className="module-icon">🌽</div>
                  <span className="module-tag">MODULE 04</span>
                  <h3>AI Crop Advisor</h3>
                  <p>
                    Get educational field recommendations based on your latest
                    disease or nutrient result and selected local weather.
                  </p>
                  <button className="primary-btn" onClick={openAdvisor}>
                    Open AI Crop Advisor →
                  </button>
                </article>
              </div>
            </section>

            <section className="about" id="about">
              <span className="eyebrow">ABOUT THE PROJECT</span>
              <h2>Making Plant Health Analysis Smarter</h2>
              <p>
                PlantHealthAI combines deep learning and explainable
                AI techniques to support maize leaf analysis.
                It provides separate disease and nutrient detection
                capabilities.
              </p>
            </section>
          </>
        ) : (
          <section className="upload-section">
            <button className="back-btn" onClick={goHome}>
              ← Back to Dashboard
            </button>

            <span className="eyebrow">
              {activeModule === "disease"
                ? "DISEASE ANALYSIS"
                : "NUTRIENT ANALYSIS"}
            </span>

            <h1>
              {activeModule === "disease"
                ? "Maize Disease Detection"
                : "Maize Nutrient Deficiency Detection"}
            </h1>

            <p>Upload a clear maize leaf image to begin the analysis.</p>

            <div className="upload-box">
              <div className="upload-icon">📷</div>
              <h3>Upload Maize Leaf Image</h3>
              <p>Choose an image from your device.</p>

              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                disabled={loading}
                onChange={(event) => {
                  const input = event.currentTarget;
                  const file = input.files?.[0] ?? null;
                  setResult(null);
                  if (!file) {
                    setSelectedFile(null);
                    setPreviewUrl(null);
                    setError("");
                    setLatestAnalysis(null);
                    return;
                  }

                  const validationError = validateImage(file);
                  if (validationError) {
                    input.value = "";
                    setSelectedFile(null);
                    setPreviewUrl(null);
                    setError(validationError);
                    setLatestAnalysis(null);
                    return;
                  }

                  setSelectedFile(file);
                  setPreviewUrl(URL.createObjectURL(file));
                  setError("");
                  setLatestAnalysis(null);
                  setResult(null);
                }}
              />

              {selectedFile && (
                <p className="file-name">
                  Selected: {selectedFile.name}
                </p>
              )}

              <p className="upload-note">
                Supported formats: JPG, PNG and WEBP. Maximum file size: 10 MB.
              </p>

              <button
                className="primary-btn analyze-btn"
                onClick={handlePrediction}
                disabled={!selectedFile || loading}
              >
                {loading ? "Analysing Image..." : "Analyse Image →"}
              </button>
            </div>

            {loading && (
              <p className="notice">
                Please wait while the AI model analyses your image.
              </p>
            )}

            {error && (
              <div className="error-box">
                <strong>Prediction Error</strong>
                <p>{error}</p>
              </div>
            )}

            {result && (
              <section className="result-card">
                <span className="eyebrow">ANALYSIS COMPLETE</span>
                <h2>Prediction Result</h2>

                <div className="prediction-highlight">
                  <span>Predicted Category</span>
                  <h3>{result.predicted_class ?? "Unavailable"}</h3>
                </div>

                <div className="result-stat">
                  <span>Model Confidence</span>
                  <strong>{formatConfidence(result.confidence)}</strong>
                </div>

                {result.confidence_status === "needs_review" && (
                  <p className="warning-box">
                    Low-confidence prediction. Please review the result
                    and consider uploading a clearer image.
                  </p>
                )}

                <div className="probabilities">
                  <h3>Class Probabilities</h3>
                  {probabilityEntries.length > 0 ? (
                    probabilityEntries.map(([name, probability]) => (
                      <div className="probability-row" key={name}>
                        <div className="probability-label">
                          <span>{name.replaceAll("_", " ")}</span>
                          <strong>{formatConfidence(probability)}</strong>
                        </div>
                        <div className="probability-track">
                          <div
                            className="probability-fill"
                            style={{
                              width: `${Math.max(
                                0,
                                Math.min(100, probability * 100)
                              )}%`,
                            }}
                          />
                        </div>
                      </div>
                    ))
                  ) : (
                    <p className="diagnostic-info">
                      Class probabilities were not included in the response.
                    </p>
                  )}
                  {hasIncompleteProbabilities && (
                    <p className="diagnostic-info">
                      Some class probability values were missing or invalid.
                    </p>
                  )}
                </div>

                {qualityWarnings.length > 0 && (
                  <div className="warning-box">
                    <strong>Image Quality Warnings</strong>
                    {qualityWarnings.map((warning, index) => (
                      <p key={index}>{warning}</p>
                    ))}
                  </div>
                )}

                {(confidenceStatus ||
                  outOfDistributionStatus ||
                  result.quality?.width ||
                  result.quality?.height) && (
                  <div className="diagnostic-info">
                    <strong>Prediction diagnostics</strong>
                    {confidenceStatus && (
                      <p>
                        Confidence status:{" "}
                        {confidenceStatus.replaceAll("_", " ")}
                      </p>
                    )}
                    {outOfDistributionStatus && (
                      <p>
                        Out-of-distribution status:{" "}
                        {outOfDistributionStatus.replaceAll("_", " ")}
                      </p>
                    )}
                    {result.quality?.width && result.quality.height && (
                      <p>
                        Uploaded image dimensions: {result.quality.width} ×{" "}
                        {result.quality.height} px
                      </p>
                    )}
                  </div>
                )}

                {Array.isArray(result.quality?.warnings) &&
                  qualityWarnings.length === 0 && (
                    <p className="diagnostic-info">
                      No image-quality warnings were reported.
                    </p>
                  )}

                {activeModule === "nutrient" && (
                  <p className="notice">
                    {typeof result.disclaimer === "string" &&
                    result.disclaimer.length > 0
                      ? result.disclaimer
                      : "Predictions reflect visual dataset labels and are not laboratory-confirmed nutrient diagnoses."}
                  </p>
                )}

                <button className="primary-btn" onClick={openAdvisor}>
                  Get AI Crop Advice →
                </button>

                <button
                  className="back-btn"
                  onClick={() => {
                    if (fileInputRef.current) fileInputRef.current.value = "";
                    setSelectedFile(null);
                    setPreviewUrl(null);
                    setResult(null);
                    setError("");
                  }}
                >
                  Analyse Another Image
                </button>
              </section>
            )}

            {result && (
              <SeverityAnalysisResults analysis={result.severity_analysis} />
            )}

            {(loading || result) && (
              <ExplainabilityResults
                originalImage={
                  result ? result.original_image ?? null : previewUrl
                }
                explanations={result?.explanations}
                errors={result?.explanation_errors}
                predictedClass={result?.predicted_class}
                confidence={result?.confidence}
                loading={loading}
              />
            )}
          </section>
        )}
      </main>

      <footer>
        <strong>PlantHealthAI</strong>
        <p>AI-based Maize Disease and Nutrient Deficiency Detection</p>
        <p>Academic Major Project · 2026</p>
      </footer>
    </div>
  );
}

export default App;
