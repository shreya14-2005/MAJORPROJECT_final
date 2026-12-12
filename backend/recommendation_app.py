from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.recommendation_routes import router as recommendation_router


app = FastAPI(
    title="PlantHealthAI Crop Recommendation API",
    description=(
        "Educational maize recommendations based on model observations "
        "and optional weather."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
    ],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)
app.include_router(recommendation_router)
