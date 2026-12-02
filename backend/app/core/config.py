"""All settings in one place. Override any value with an env var or .env (see .env.example)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- app ---
    app_name: str = "ShopSafe Copilot Backend"
    app_version: str = "0.2.0"
    log_level: str = "INFO"
    mock_mode: bool = False          # serve canned responses for the 4 verified scenarios
    load_models: bool = True         # tests set this to false so they don't load 1 GB of ONNX

    # --- request limits (design spec section 6) ---
    max_body_bytes: int = 1_000_000
    rate_limit_per_minute: int = 60            # per client IP on /api/*; 0 = off. Generous: judges may share one venue IP

    # --- CORS (agreed with Person 1 + 3) ---
    cors_allow_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    cors_allow_origin_regex: str = (
        r"^https://shopsafe-[a-z0-9-]+\.vercel\.app$|^chrome-extension://[a-p]{32}$|^http://localhost(:\d+)?$"
    )

    # --- ML models (Person 1) ---
    hf_repo_id: str = "dfuc1302/shopsafe-copilot-xlmr-onnx"
    model_dir: str = "models/shopsafe-xlmr-onnx"
    # Reviews are short: 128 kept exact parity on all 4 verified scenarios (checked on your laptop) and trims padding.
    seeding_max_len: int = 128
    scam_max_len: int = 512
    ml_concurrency: int = 2          # concurrent ONNX calls (HF Space has 2 vCPU)
    seeding_chunk_size: int = 8      # reviews per ONNX call after sorting by length

    # --- thresholds (Person 1 defaults; YOU own the final values) ---
    seeding_review_threshold: float = 0.50     # P(seeding) >= this -> review flagged
    seeding_page_percent_threshold: float = 40.0   # % flagged -> SUSPICIOUS_SEEDING
    scam_high_score: int = 70                  # risk_score >= -> HIGH
    scam_medium_score: int = 40                # risk_score >= -> MEDIUM
    price_anomaly_discount: float = 0.60       # discount > 60% -> PRICE_ANOMALY_DEEP_DISCOUNT

    # --- LLM (Step 7) ---
    llm_providers: str = "groq,template"       # dev with Ollama: "local,template". Tests use "template"
    llm_total_budget_s: float = 8.0            # hard cap for the whole chain per request
    llm_provider_timeout_s: float = 5.0        # per provider (design spec section 6)
    llm_max_tokens: int = 1200                 # gpt-oss counts reasoning tokens too, keep headroom
    llm_reasoning_effort: str = "low"          # gpt-oss only: this task needs no deep reasoning
    llm_cache_ttl_s: int = 3600
    llm_cache_size: int = 256
    llm_breaker_failures: int = 3              # consecutive failures that open a provider's breaker
    llm_breaker_cooldown_s: float = 60.0
    prewarm_cache: bool = True                 # run the 4 demo scenarios at startup so judges hit the cache
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_fallback_model: str = ""              # optional 2nd Groq model (own rate limits), e.g. openai/gpt-oss-20b
    local_base_url: str = "http://localhost:11434/v1"
    local_model: str = "qwen2.5:7b"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]

    @property
    def model_path(self) -> Path:
        p = Path(self.model_dir)
        return p if p.is_absolute() else BACKEND_ROOT / p

    @property
    def active_llm_provider(self) -> str:
        chain = [p.strip() for p in self.llm_providers.split(",") if p.strip()]
        if "groq" in chain and self.groq_api_key and self.groq_model:
            return "groq"
        if "local" in chain:
            return "local"
        return "template"


@lru_cache
def get_settings() -> Settings:
    return Settings()
