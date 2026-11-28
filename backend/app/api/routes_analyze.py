from fastapi import APIRouter

from app.core.errors import AppError
from app.schemas.request import AnalyzePageRequest

router = APIRouter()


@router.post("/api/analyze-page")
async def analyze_page(payload: AnalyzePageRequest):
    """Step 1: only validates the request. Orchestrator arrives in Steps 2-6."""
    raise AppError(501, "NOT_IMPLEMENTED", "analyze-page is not implemented yet")
