
"""
This file defines the health check endpoint of NEXUS.
It allows clients and monitoring systems to verify
whether the FastAPI backend is running successfully.
"""

from fastapi import APIRouter

from app.config import settings
from app.schemas import HealthResponse


# Create a router for health-related endpoints
router = APIRouter(
    tags=["Health"]
)


@router.get(
    "/health",
    response_model=HealthResponse
)
def health_check() -> HealthResponse:
    """Return the current backend health status."""

    return HealthResponse(
        status="healthy",
        environment=settings.APP_ENV
    )
