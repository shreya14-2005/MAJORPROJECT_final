# PlantHealthAI
### AI-Powered Maize Health and Weather Dashboard

PlantHealthAI is a machine-learning-based application designed to assist
in identifying visible maize leaf diseases and nutrient deficiency symptoms
using uploaded leaf images, alongside location-based weather forecasts.

The project contains three independent modules:
1. Maize Disease Detection
2. Maize Nutrient Deficiency Detection
3. Weather Forecasting

---

## Project Objectives

- Identify maize leaf disease categories from images.
- Identify visual nutrient deficiency categories.
- Provide prediction confidence and class probabilities.
- Explore model explainability using Grad-CAM.
- Develop a user-friendly web interface for image submission
  and prediction results.
- Provide current weather, seven-day forecasts and general weather
  insights for a farmer-selected location.

## Main Features

### 1. Maize Disease Detection

- Model architecture: MobileNetV2
- Input image size: 224 x 224 RGB
- Number of output classes: 4
- Test accuracy: 95.22% (598/628)
- Explainability: Grad-CAM and Grad-CAM++

### 2. Maize Nutrient Deficiency Detection

- Model architecture: EfficientNetB0
- Input image size: 224 x 224 RGB
- Number of output classes: 5
- Test accuracy: 92.96% (66/71)
- Explainability: Nutrient Grad-CAM

Nutrient classes:
- Healthy
- Magnesium
- Nitrogen
- Phosphorus
- Potassium

### 3. Weather Forecasting

- Current conditions and a seven-day forecast from Open-Meteo.
- Global location search and browser-based GPS selection.
- Rule-based maize weather advisories; these are educational messages,
  not disease predictions or diagnoses.

## Model Evaluation

| Module | Architecture | Test Accuracy |
|---|---|---:|
| Disease Detection | MobileNetV2 | 95.22% |
| Nutrient Detection | EfficientNetB0 | 92.96% |

These results refer to the respective held-out test datasets.
They should not be interpreted as guaranteed real-world accuracy.

## Technology Stack

### Machine Learning and Backend
- Python
- FastAPI
- Open-Meteo Weather and Geocoding APIs
- TensorFlow
- Keras
- OpenCV
- NumPy
- Pillow
- Scikit-learn

### Frontend
- React
- TypeScript
- Vite
- HTML
- CSS

### Explainability
- Grad-CAM
- Grad-CAM++

## Project Structure

```text
PlantHealthAI/
|
|-- frontend/
|   |-- src/
|   |-- public/
|   |-- package.json
|   |-- package-lock.json
|   |-- vite.config.ts
|   `-- README.md
|
|-- backend/
|   |-- api/
|   |-- services/
|   |-- datasets/
|   |-- models/
|   |-- training/
|   |-- predictions/
|   |-- explainability/
|   |-- evaluation/
|   |-- testing/
|   |-- outputs/
|   |-- .venv/
|   `-- .dist/
|
|-- docs/
|   `-- reports/
|
|-- .gitignore
`-- README.md
```

## Running the Frontend

Open a terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL displayed by Vite, usually:

http://localhost:5173/

## Backend APIs

Run the weather API independently from the machine-learning API. It uses the
existing weather router and service and does not load disease or nutrient
models.

In a terminal from the project root:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m uvicorn weather_app:app --reload --port 8001
```

The weather API documentation is available at:

http://127.0.0.1:8001/docs

The weather API provides:

- `GET /api/v1/weather/current?latitude=...&longitude=...`
- `GET /api/v1/weather/forecast?latitude=...&longitude=...`
- `GET /api/v1/weather/geocode?query=...`
- `GET /api/v1/weather/geocode?latitude=...&longitude=...` for GPS reverse
  geocoding.

Run the crop recommendation API independently in another terminal:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m uvicorn recommendation_app:app --reload --port 8002
```

Its documentation is available at `http://127.0.0.1:8002/docs`. It reuses the
same recommendation router as the main API and does not initialize ML models.

To run disease and nutrient prediction separately, open another terminal:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.app:app --reload --port 8000
```

The main API loads disease and nutrient models during startup. The model
archives must be available as real files; Git LFS pointer text files are not
loadable models.

The Vite `/api` proxy and prediction API client continue to target this
machine-learning backend on port 8000. Weather requests use port 8001 and crop
recommendation requests use port 8002 by default; set
`VITE_WEATHER_API_BASE_URL` or `VITE_RECOMMENDATION_API_BASE_URL` to override
those URLs. Start the frontend in another terminal with `cd frontend` followed
by `npm run dev`.

Both APIs expose `POST /api/v1/recommendations/generate`. It accepts a latest
disease or nutrient classification and optional confidence details, growth
stage, location, Grad-CAM metadata, and current/seven-day weather. Its
rule-based educational guidance works without weather data or an external AI
provider.

Weather requests are made on the backend, use bounded network timeouts, and
cache provider responses briefly. Open-Meteo does not require an API key.
Current-hour precipitation probability is taken from Open-Meteo's hourly
forecast for the provider's current local hour. Daily probability comes from
Open-Meteo's daily forecast response; unavailable provider values remain null.
GPS place names use OpenStreetMap Nominatim reverse geocoding, with cached
results and a one-request-per-second limit. Its endpoint and identifying
User-Agent can be configured with `PLANTHEALTHAI_REVERSE_GEOCODER_URL` and
`PLANTHEALTHAI_REVERSE_GEOCODER_USER_AGENT`.

## Dataset Information and Limitations

The nutrient deficiency dataset contains five visually labelled
categories. These labels are based on image-folder annotations and
are not laboratory-confirmed nutrient measurements.

Therefore, nutrient predictions should be treated as visual
classification results and not as definitive agronomic diagnoses.

Model performance may vary with lighting, image quality, leaf
orientation, camera conditions, and real-world field variation.

PlantHealthAI is an academic project and should not replace
professional agricultural or laboratory assessment.

## Project Documentation

Detailed development and verification reports are available in:

`docs/reports/`

## Future Development

- Review weather-based advisory thresholds with local agricultural guidance.
- Continue end-to-end testing across supported browsers and deployment environments.

## Project Status

Machine-learning development: Completed

Frontend dashboard: Disease, nutrient and weather modules integrated

Backend API integration: Implemented

End-to-end web application: In progress

---

**PlantHealthAI — Supporting smarter maize plant health assessment through AI.**
