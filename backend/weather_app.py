from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.weather_routes import router as weather_router
from services.weather_service import WeatherService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.weather_service = WeatherService()
    yield


app = FastAPI(
    title="PlantHealthAI Weather API",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_methods=["GET"],
    allow_headers=["*"],
)
app.include_router(weather_router)
