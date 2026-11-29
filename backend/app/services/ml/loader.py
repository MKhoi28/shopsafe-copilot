"""Loads Person 1's two ONNX classifiers once at startup and exposes async, thread-safe helpers.
Never run inference on the event loop: everything goes through asyncio.to_thread."""
import asyncio
import logging
import time
from pathlib import Path

from app.core.config import Settings
from app.core.errors import AppError
from app.services.ml.batching import predict_reviews_chunked
from app.services.ml.inference import ScamDetectorONNX, SeedingDetectorONNX
from app.services.ml.ml_schemas import ONNX_FILENAMES, ScamPrediction

log = logging.getLogger("shopsafe.ml")


class MLEngine:
    def __init__(self) -> None:
        self.seeding: SeedingDetectorONNX | None = None
        self.scam: ScamDetectorONNX | None = None
        self.errors: dict[str, str] = {}
        self.load_seconds: float = 0.0
        self._sem: asyncio.Semaphore | None = None
        self._chunk: int = 8

    @property
    def models_loaded(self) -> dict[str, bool]:
        return {"seeding_detector": self.seeding is not None, "scam_detector": self.scam is not None}

    # ---- startup ----
    def load(self, s: Settings) -> None:
        d: Path = s.model_path
        self._chunk = s.seeding_chunk_size
        t0 = time.perf_counter()
        try:
            self.seeding = SeedingDetectorONNX(d / ONNX_FILENAMES["seeding"], d, max_length=s.seeding_max_len)
            self.seeding.predict_reviews([{"comment": "Giao hàng nhanh, đóng gói cẩn thận"}])   # warm-up
        except Exception as exc:
            log.exception("seeding model failed to load")
            self.seeding, self.errors["seeding_detector"] = None, str(exc)
        try:
            self.scam = ScamDetectorONNX(d / ONNX_FILENAMES["scam"], d, max_length=s.scam_max_len)
            self.scam.predict_text("chuyển khoản cọc trước")                                    # warm-up
        except Exception as exc:
            log.exception("scam model failed to load")
            self.scam, self.errors["scam_detector"] = None, str(exc)
        self._sem = asyncio.Semaphore(max(1, s.ml_concurrency))
        self.load_seconds = round(time.perf_counter() - t0, 1)
        log.info("ML load finished in %ss: %s", self.load_seconds, self.models_loaded)

    # ---- inference helpers (async) ----
    def _semaphore(self) -> asyncio.Semaphore:
        if self._sem is None:
            self._sem = asyncio.Semaphore(2)
        return self._sem

    def predict_reviews_sync(self, reviews: list[dict], threshold: float, chunk_size: int | None = None) -> dict:
        """Dedupe + length-sorted small chunks. Same output format as SeedingDetectorONNX.predict_reviews."""
        if self.seeding is None:
            raise AppError(503, "MODEL_UNAVAILABLE", "Seeding model is not loaded")
        return predict_reviews_chunked(self.seeding._predict_probs, reviews, threshold, chunk_size or self._chunk)

    async def analyze_reviews(self, reviews: list[dict], threshold: float) -> dict:
        async with self._semaphore():
            return await asyncio.to_thread(self.predict_reviews_sync, reviews, threshold)

    async def predict_scam(self, text: str) -> ScamPrediction:
        if self.scam is None:
            raise AppError(503, "MODEL_UNAVAILABLE", "Scam model is not loaded")
        async with self._semaphore():
            return await asyncio.to_thread(self.scam.predict_text, text)
