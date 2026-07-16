"""Health check endpoint."""

from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
async def health_check():
    """Basic health check for the API."""
    return {
        "status": "healthy",
        "service": "Trustworthy Medical FL",
        "version": "1.0.0",
    }
