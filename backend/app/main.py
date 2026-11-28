import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes_analyze, routes_health
from app.core.config import get_settings
from app.core.errors import error_response, register_error_handlers


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.started_at = time.time()
    app.state.models_loaded = False      # Step 3: load ONNX models + warm-up here
    yield


def create_app() -> FastAPI:
    s = get_settings()
    logging.basicConfig(level=s.log_level)
    app = FastAPI(title=s.app_name, version=s.app_version, lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = str(uuid.uuid4())
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > s.max_body_bytes:
            return error_response(request, 413, "PAYLOAD_TOO_LARGE", "Request body too large")
        response = await call_next(request)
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
