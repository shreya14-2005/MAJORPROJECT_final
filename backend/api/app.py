from contextlib import asynccontextmanager, contextmanager
import base64
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image

from testing.disease_inference import (
    build_explanation_context,
    load_model_bundle,
    load_config,
    make_overlay,
    predict_image,
    read_rgb_input,
)
from predictions.nutrient_detection.predict_nutrient import (
    load_model_and_classes,
    preprocess_image,
    predict_nutrient_deficiency,
)
from explainability.gradcam import generate_gradcam
from explainability.gradcam_plus_plus import gradcam_plus_plus_heatmap
from explainability.nutrient_gradcam.gradcam_nutrient import (
    build_gradcam_model as build_nutrient_gradcam_model,
    compute_gradcam as compute_nutrient_gradcam,
)
from severity_estimation.severity_calculator import DEFAULT_CATEGORIES
from severity_estimation.severity_pipeline import (
    RESULTS_DIRECTORY as SEVERITY_RESULTS_DIRECTORY,
    run_nutrient_severity_pipeline,
    run_severity_pipeline,
)
from api.weather_routes import router as weather_router
from api.recommendation_routes import router as recommendation_router
from services.weather_service import WeatherService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("planthealthai")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"
}

disease_lock = Lock()
nutrient_lock = Lock()
SEVERITY_THRESHOLD = 0.4


def image_data_url(image):
    """Encode an image or RGB array as a browser-safe PNG data URL."""
    if isinstance(image, Image.Image):
        pil_image = image.convert("RGB")
    else:
        pixels = np.asarray(image)
        if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.size == 0:
            raise ValueError("Explanation image must be a non-empty RGB image.")
        pil_image = Image.fromarray(np.asarray(pixels, dtype=np.uint8), mode="RGB")

    encoded = BytesIO()
    pil_image.save(encoded, format="PNG")
    return "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")


def build_explanation_images(original_rgb, heatmap):
    """Return a colored heatmap and overlay at the uploaded image dimensions."""
    resized, colored_heatmap, overlay = make_overlay(original_rgb, heatmap)
    if resized.shape != (original_rgb.height, original_rgb.width):
        raise ValueError("Explanation heatmap dimensions do not match the source image.")
    return {
        "heatmap": image_data_url(colored_heatmap),
        "overlay": image_data_url(overlay),
    }


def add_disease_explanations(result, image_path, context):
    """Attach independent, best-effort disease explanations without failing prediction."""
    explanations = {}
    errors = {}
    try:
        original_rgb, image_pixels = read_rgb_input(image_path)
        result["original_image"] = image_data_url(original_rgb)
    except Exception as error:
        logger.exception("Could not encode the disease source image.")
        result["original_image"] = None
        result["explanations"] = explanations
        errors["original"] = str(error)
        result["explanation_errors"] = errors
        return result

    if context is None:
        errors["gradcam"] = "Disease explanation model is unavailable."
        errors["gradcam_plus_plus"] = "Disease explanation model is unavailable."
    else:
        try:
            predicted_index = context["class_names"].index(result["predicted_class"])
            heatmap, class_index, _ = generate_gradcam(
                context["tensorflow"],
                context["gradcam_model"],
                image_pixels,
            )
            if class_index != predicted_index:
                raise ValueError("Grad-CAM targeted a different class than the prediction.")
            explanations["gradcam"] = build_explanation_images(original_rgb, heatmap)
        except Exception as error:
            logger.exception("Disease Grad-CAM generation failed.")
            errors["gradcam"] = str(error)

        try:
            heatmap, class_index, _ = context["gradcam_plus_plus"](
                context["tensorflow"],
                context["gradcam_model"],
                image_pixels,
            )
            if class_index != context["class_names"].index(result["predicted_class"]):
                raise ValueError("Grad-CAM++ targeted a different class than the prediction.")
            explanations["gradcam_plus_plus"] = build_explanation_images(
                original_rgb,
                heatmap,
            )
        except Exception as error:
            logger.exception("Disease Grad-CAM++ generation failed.")
            errors["gradcam_plus_plus"] = str(error)

    result["explanations"] = explanations
    result["explanation_errors"] = errors
    return result


def add_nutrient_explanations(result, image_path, context):
    """Attach independent, best-effort nutrient explanations without failing prediction."""
    explanations = {}
    errors = {}
    gradcam_result = None
    try:
        with Image.open(image_path) as source:
            original_rgb = source.convert("RGB")
        image_pixels = preprocess_image(image_path)[0]
        result["original_image"] = image_data_url(original_rgb)
    except Exception as error:
        logger.exception("Could not prepare the nutrient source image for explanations.")
        result["original_image"] = None
        result["explanations"] = explanations
        result["explanation_errors"] = {"original": str(error)}
        return result, gradcam_result

    if context is None:
        errors["gradcam"] = "Nutrient explanation model is unavailable."
        errors["gradcam_plus_plus"] = "Nutrient explanation model is unavailable."
    else:
        try:
            class_index = context["class_names"].index(result["predicted_class"])
            heatmap, probabilities = compute_nutrient_gradcam(
                context["gradcam_model"],
                image_pixels,
                class_index,
            )
            if int(np.argmax(probabilities)) != class_index:
                raise ValueError("Grad-CAM targeted a different class than the prediction.")
            gradcam_result = (heatmap, probabilities)
            explanations["gradcam"] = build_explanation_images(original_rgb, heatmap)
        except Exception as error:
            logger.exception("Nutrient Grad-CAM generation failed.")
            errors["gradcam"] = str(error)

        try:
            class_index = context["class_names"].index(result["predicted_class"])
            heatmap, explained_index, _ = gradcam_plus_plus_heatmap(
                context["tensorflow"],
                context["gradcam_model"],
                image_pixels,
            )
            if explained_index != class_index:
                raise ValueError("Grad-CAM++ targeted a different class than the prediction.")
            explanations["gradcam_plus_plus"] = build_explanation_images(
                original_rgb,
                heatmap,
            )
        except Exception as error:
            logger.exception("Nutrient Grad-CAM++ generation failed.")
            errors["gradcam_plus_plus"] = str(error)

    result["explanations"] = explanations
    result["explanation_errors"] = errors
    return result, gradcam_result


def failed_severity_analysis(explanation):
    """Return a stable failure schema without changing the prediction result."""
    return {
        "status": "failed",
        "activation_area_percentage": None,
        "experimental_activation_category": None,
        "threshold": SEVERITY_THRESHOLD,
        "leaf_mask": None,
        "gradcam_heatmap": None,
        "binary_activation_mask": None,
        "overlay": None,
        "explanation": explanation,
    }


def _severity_artifact_data_url(artifact_path):
    path = Path(artifact_path).resolve(strict=True)
    results_root = SEVERITY_RESULTS_DIRECTORY.resolve()
    try:
        path.relative_to(results_root)
    except ValueError as error:
        raise ValueError("Severity artifact is outside the configured results folder.") from error
    if path.suffix.casefold() != ".png" or not path.is_file():
        raise ValueError("Severity artifact is not a readable PNG image.")
    with Image.open(path) as image:
        image.load()
        return image_data_url(image)


def add_severity_analysis(
    result,
    image_path,
    module,
    nutrient_gradcam_result=None,
):
    """Attach severity artifacts as data URLs while keeping prediction failures isolated."""
    if module == "nutrient" and nutrient_gradcam_result is None:
        result["severity_analysis"] = failed_severity_analysis(
            "Nutrient Grad-CAM was unavailable, so severity analysis could not "
            "be calculated. The classification result is still available."
        )
        return result

    try:
        if module == "disease":
            report = run_severity_pipeline(
                image_path,
                threshold=SEVERITY_THRESHOLD,
                output_root=SEVERITY_RESULTS_DIRECTORY,
                categories=DEFAULT_CATEGORIES,
                model_bundle=app.state.disease_bundle,
                explanation_context=getattr(
                    app.state,
                    "disease_explanation_context",
                    None,
                ),
                prediction_result=result,
            )
        elif module == "nutrient":
            report = run_nutrient_severity_pipeline(
                image_path,
                threshold=SEVERITY_THRESHOLD,
                output_root=SEVERITY_RESULTS_DIRECTORY,
                categories=DEFAULT_CATEGORIES,
                model=app.state.nutrient_model,
                class_names=app.state.nutrient_classes,
                explanation_context=getattr(
                    app.state,
                    "nutrient_explanation_context",
                    None,
                ),
                prediction_result=result,
                gradcam_result=nutrient_gradcam_result,
            )
        else:
            raise ValueError("Unsupported severity-analysis module.")
    except Exception as error:
        logger.exception("%s severity analysis failed.", module.capitalize())
        result["severity_analysis"] = failed_severity_analysis(
            "Severity analysis failed "
            f"({type(error).__name__}); the classification result is unaffected "
            "and no activation-area estimate is reported."
        )
        return result

    if report.get("processing_status") != "success":
        if report.get("processing_status") == "failed_segmentation":
            explanation = (
                "Leaf segmentation failed; no Grad-CAM Activation Area (%) "
                "was calculated. The classification result is still available."
            )
        else:
            explanation = (
                "Severity analysis did not complete successfully; no "
                "activation-area estimate is reported. The classification "
                "result is still available."
            )
        result["severity_analysis"] = failed_severity_analysis(explanation)
        return result

    try:
        paths = report["output_files"]
        artifacts = {
            "leaf_mask": _severity_artifact_data_url(paths["leaf_mask"]),
            "gradcam_heatmap": _severity_artifact_data_url(
                paths["gradcam_heatmap"]
            ),
            "binary_activation_mask": _severity_artifact_data_url(
                paths["binary_activation_mask"]
            ),
            "overlay": _severity_artifact_data_url(paths["final_overlay"]),
        }
        area = float(report["activation_area_percentage"])
        category = report["experimental_category"]
        threshold = float(report["threshold_used"])
        if category is None:
            raise ValueError("Severity report has no experimental category.")
    except Exception as error:
        logger.exception("%s severity artifacts could not be returned.", module.capitalize())
        result["severity_analysis"] = failed_severity_analysis(
            "Severity artifacts could not be generated or loaded "
            f"({type(error).__name__}); the classification result is unaffected."
        )
        return result

    condition_text = (
        "disease" if module == "disease" else "nutrient-deficiency"
    )
    result["severity_analysis"] = {
        "status": "success",
        "activation_area_percentage": area,
        "experimental_activation_category": category,
        "threshold": threshold,
        **artifacts,
        "explanation": (
            "Grad-CAM Activation Area (%) is the proportion of the estimated "
            "leaf mask above the threshold. It represents model attention, not "
            f"actual infected or {condition_text} tissue. The Experimental "
            "Activation Category is not a validated biological severity "
            "measure. A Healthy prediction does not prove zero disease or "
            "nutrient deficiency."
        ),
    }
    return result


@contextmanager
def temporary_upload(upload: UploadFile):
    filename = upload.filename or "image.jpg"
    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image format."
        )

    contents = upload.file.read(MAX_UPLOAD_BYTES + 1)

    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB upload limit."
        )

    temp_path = None

    try:
        with NamedTemporaryFile(
            suffix=suffix,
            prefix="planthealthai_",
            delete=False
        ) as temp:
            temp.write(contents)
            temp_path = Path(temp.name)

        yield temp_path

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading PlantHealthAI models...")

    # Load each model once during application startup.
    app.state.disease_bundle = load_model_bundle()
    app.state.disease_config = load_config()

    app.state.nutrient_model, app.state.nutrient_classes = (
        load_model_and_classes()
    )

    try:
        app.state.disease_explanation_context = build_explanation_context(
            app.state.disease_bundle.model
        )
        app.state.disease_explanation_context["class_names"] = (
            app.state.disease_bundle.class_names
        )
    except Exception:
        app.state.disease_explanation_context = None
        logger.exception("Disease explainability is unavailable.")

    try:
        import tensorflow as tf

        nutrient_gradcam_model, nutrient_layer = build_nutrient_gradcam_model(
            app.state.nutrient_model
        )
        app.state.nutrient_explanation_context = {
            "tensorflow": tf,
            "gradcam_model": nutrient_gradcam_model,
            "gradcam_layer": nutrient_layer,
            "class_names": app.state.nutrient_classes,
        }
    except Exception:
        app.state.nutrient_explanation_context = None
        logger.exception("Nutrient explainability is unavailable.")

    app.state.models_ready = True
    logger.info("Both prediction models are ready.")

    app.state.weather_service = WeatherService()
    try:
        yield
    finally:
        app.state.models_ready = False


app = FastAPI(
    title="PlantHealthAI API",
    description=(
        "Maize disease classification, visual nutrient deficiency prediction, "
        "and weather forecasts."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(weather_router)
app.include_router(recommendation_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "PlantHealthAI API",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


@app.get("/api/v1/health")
def health():
    ready = getattr(app.state, "models_ready", False)

    return {
        "status": "healthy" if ready else "starting",
        "models": {
            "disease": "loaded" if ready else "not_ready",
            "nutrient": "loaded" if ready else "not_ready",
        },
    }


@app.post("/api/v1/disease/predict")
def disease_prediction(file: UploadFile = File(...)):
    if not getattr(app.state, "models_ready", False):
        raise HTTPException(status_code=503, detail="Models are not ready.")

    with temporary_upload(file) as image_path:
        try:
            with disease_lock:
                result = predict_image(
                    image_path,
                    bundle=app.state.disease_bundle,
                    config=app.state.disease_config,
                    explanation_context=None,
                )

                if result["status"] == "rejected":
                    raise HTTPException(status_code=400, detail=result["error"])

                result = add_disease_explanations(
                    result,
                    image_path,
                    getattr(app.state, "disease_explanation_context", None),
                )
                return add_severity_analysis(result, image_path, "disease")

        except HTTPException:
            raise
        except Exception:
            logger.exception("Disease prediction failed.")
            raise HTTPException(
                status_code=500,
                detail="Disease prediction failed. Check the backend logs.",
            )


@app.post("/api/v1/nutrients/predict")
def nutrient_prediction(file: UploadFile = File(...)):
    if not getattr(app.state, "models_ready", False):
        raise HTTPException(status_code=503, detail="Models are not ready.")

    with temporary_upload(file) as image_path:
        try:
            with nutrient_lock:
                result = predict_nutrient_deficiency(image_path)
                result, gradcam_result = add_nutrient_explanations(
                    result,
                    image_path,
                    getattr(app.state, "nutrient_explanation_context", None),
                )
                result = add_severity_analysis(
                    result,
                    image_path,
                    "nutrient",
                    gradcam_result,
                )

            return result

        except (ValueError, TypeError, FileNotFoundError) as error:
            raise HTTPException(status_code=400, detail=str(error))

        except Exception:
            logger.exception("Nutrient prediction failed.")
            raise HTTPException(
                status_code=500,
                detail="Nutrient prediction failed. Check the backend logs.",
            )
