import time

from fastapi import APIRouter, Request

from app.core.config import get_settings

router = APIRouter()


@router.get("/health")
async def health(request: Request):
    """Used by the keep-alive pinger and the frontend. Must be fast and never call the LLM."""
    s, st = get_settings(), request.app.state
    return {
        "status": "ok",
        "models_loaded": st.models_loaded,
        "llm_available": bool(s.groq_api_key),
        "mock_mode": s.mock_mode,
        "version": s.app_version,
        "uptime_s": int(time.time() - st.started_at),
    }
