import time

from fastapi import APIRouter, Request

from app.core.config import get_settings

router = APIRouter()


@router.get("/health")
async def health(request: Request):
    """Shape follows design spec 5.3. Fast; never calls the LLM. `mock_mode` and `version` are additive."""
    s, st = get_settings(), request.app.state
    loaded = st.ml.models_loaded
    return {
        "status": "ok" if (s.mock_mode or all(loaded.values())) else "degraded",
        "models_loaded": loaded,
        "llm_provider": st.explainer.active_provider() if getattr(st, "explainer", None) else "template",
        "uptime_seconds": int(time.time() - st.started_at),
        "mock_mode": s.mock_mode,
        "version": s.app_version,
    }
