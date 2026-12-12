from fastapi import APIRouter, HTTPException

from recommendation.recommendation_service import (
    RecommendationRequest,
    generate_recommendations,
)


router = APIRouter(prefix="/api/v1/recommendations", tags=["recommendations"])


@router.post("/generate")
def generate_crop_recommendations(payload: RecommendationRequest):
    try:
        return generate_recommendations(payload)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
