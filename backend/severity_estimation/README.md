# Experimental Grad-CAM Activation-Area Estimation

This standalone module estimates the fraction of a segmented leaf that
exceeds a configurable threshold in the predicted-class Grad-CAM heatmap
from either the disease or nutrient model. The disease path reuses its
existing Grad-CAM implementation; the nutrient path reuses its existing
nutrient Grad-CAM implementation and model preprocessing. It does not modify
model weights, training code, class
mappings, prediction behavior, datasets, or the existing Grad-CAM algorithm.

## Run

From `backend/` with the project's Python environment:

```powershell
.\venv\Scripts\python.exe -m severity_estimation.severity_pipeline --image path\to\leaf.jpg --threshold 0.4
```

The disease model is selected by default. To use the nutrient deficiency
model and its separate outputs, pass `--module nutrient`:

```powershell
.\venv\Scripts\python.exe -m severity_estimation.severity_pipeline --module nutrient --image path\to\leaf.jpg --threshold 0.4
```

The pipeline writes the original RGB image, leaf mask, resized Grad-CAM
heatmap, leaf-intersected binary activation mask, final overlay, and JSON
report under `severity_estimation/results/<image-name>/threshold_<value>/`
for disease, or `severity_estimation/results/nutrient/<image-name>/threshold_<value>/`
for nutrient analysis.
Try thresholds `0.3`, `0.4`, `0.5`, and `0.6`; the JSON includes a comparison
for all four values on each successful run.

## Interpretation limits

The percentage is a **Grad-CAM activation-area estimate**, not actual
infected leaf area. Grad-CAM depicts approximate model attention and does not
mark exact lesion boundaries. The default Low (0–10%), Moderate (>10–30%), and
High (>30%) labels are experimental activation-area categories, not validated
disease-severity categories. A Healthy prediction does not prove that a leaf
has zero disease or nutrient deficiency. The nutrient predictions likewise
are not laboratory-confirmed diagnoses. GrabCut segmentation is an estimate intended for a single
prominent leaf; inspect the saved mask, especially with cluttered backgrounds,
overlapping leaves, shadows, or low contrast.

The repository checkout used during development does not contain the disease
test dataset or real-world disease images. The module's unit tests therefore
use generated leaf-shaped fixtures for segmentation and mocked Grad-CAM
outputs for artifact/report checks; those tests are not biological validation.
