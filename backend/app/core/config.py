"""All settings in one place. Override any value with an env var or .env (see .env.example)."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- app ---
    app_name: str = "ShopSafe Copilot Backend"
    app_version: str = "0.1.0"
    log_level: str = "INFO"
    mock_mode: bool = False          # Step 2: serve canned responses from the 4 verified scenarios

    # --- request limits ---
    max_body_bytes: int = 1_000_000
    max_reviews: int = 100
    max_text_chars: int = 10_000

    # --- CORS (agreed with Person 1 + 3) ---
    cors_allow_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    cors_allow_origin_regex: str = (
        r"^https://.*\.vercel\.app$|^chrome-extension://[a-p]{32}$|^http://localhost(:\d+)?$"
    )

    # --- ML models (Person 1) ---
    hf_repo_id: str = "dfuc1302/shopsafe-copilot-xlmr-onnx"
    model_dir: str = "models/shopsafe-xlmr-onnx"
    seeding_max_len: int = 128       # TODO confirm with Person 1 (model supports up to 512)
    scam_max_len: int = 256          # TODO confirm with Person 1
    ort_threads: int = 2

    # --- thresholds (Person 1 defaults; YOU own the final values) ---
    seeding_review_threshold: float = 0.50     # P(seeding) >= this -> review flagged
    seeding_page_percent_threshold: float = 40.0   # % flagged -> SUSPICIOUS_SEEDING
    scam_high_score: int = 70                  # risk_score >= -> HIGH
    scam_medium_score: int = 40                # risk_score >= -> MEDIUM
    price_anomaly_discount: float = 0.60       # discount > 60% -> PRICE_ANOMALY_DEEP_DISCOUNT

    # --- LLM (Step 7) ---
    llm_providers: str = "groq,template"       # dev: "local,template"
    llm_total_budget_s: float = 8.0
    llm_provider_timeout_s: float = 5.0
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_api_key: str = ""
    groq_model: str = ""                       # set from the Groq console (model IDs change)
    local_base_url: str = "http://localhost:11434/v1"
    local_model: str = "qwen2.5:7b"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
