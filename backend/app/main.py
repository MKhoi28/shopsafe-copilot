import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes_analyze, routes_health
from app.core.config import get_settings
from app.core.errors import error_response, register_error_handlers
from app.core.rate_limit import RateLimiter
from app.services.llm.factory import build_explainer
from app.services.ml.loader import MLEngine
from app.services.prewarm import prewarm
from app.services.orchestrator import AnalysisService
from app.services.security.engine import SecurityEngine

log = logging.getLogger("shopsafe")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    app.state.started_at = time.time()
    app.state.ml = MLEngine()
    app.state.explainer = None if s.mock_mode else build_explainer(s)      # None = template-only wording
    app.state.service = AnalysisService(app.state.ml, SecurityEngine(), s, app.state.explainer)
    prewarm_task = None
    if s.mock_mode:
        log.warning("MOCK_MODE is ON: serving canned responses, ONNX models are not loaded")
    elif s.load_models:
        await asyncio.to_thread(app.state.ml.load, s)      # ~5-40 s; keeps the event loop free
        if s.prewarm_cache and app.state.explainer is not None:
            prewarm_task = asyncio.create_task(prewarm(app.state.service))   # fills the cache for the 4 demo scenarios
    yield
    if prewarm_task is not None:
        prewarm_task.cancel()
    if app.state.explainer is not None:
        await app.state.explainer.aclose()


def create_app() -> FastAPI:
    s = get_settings()
    logging.basicConfig(level=s.log_level)
    app = FastAPI(title=s.app_name, version=s.app_version, lifespan=lifespan)
    limiter = RateLimiter(s.rate_limit_per_minute) if s.rate_limit_per_minute > 0 else None

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = str(uuid.uuid4())
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > s.max_body_bytes:
            return error_response(request, 413, "PAYLOAD_TOO_LARGE", "Request body too large")
        # client.host is the real visitor: uvicorn runs with --proxy-headers behind Caddy (see Dockerfile)
        if limiter and request.url.path.startswith("/api/") and request.method == "POST":
            wait = limiter.check(request.client.host if request.client else "unknown")
            if wait is not None:
                response = error_response(request, 429, "RATE_LIMITED", "Bạn gửi quá nhiều yêu cầu, vui lòng thử lại sau ít phút.")
                response.headers["Retry-After"] = str(int(wait))
                return response
        try:
            response = await call_next(request)
        except Exception:                      # answer here so the 500 still passes through CORS (browsers need its headers)
            log.exception("unhandled error")
            response = error_response(request, 500, "INTERNAL", "Internal server error")
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    # added AFTER the http middleware so CORS is the outermost layer
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origins,
        allow_origin_regex=s.cors_allow_origin_regex,
        allow_credentials=False,          # no cookies are used
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    register_error_handlers(app)
    app.include_router(routes_health.router)
    app.include_router(routes_analyze.router)
    return app


app = create_app()
