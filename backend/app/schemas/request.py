"""Request models. Source of truth: docs/superpowers/specs/2026-11-28-shopsafe-copilot-design.md section 5.
Rule: be tolerant. Clip oversize text and extra reviews instead of rejecting (design spec section 6.4)."""
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

MAX_REVIEWS = 50
MAX_PAGE_TEXT = 4_000
MAX_HTML = 20_000
MAX_TITLE = 500
MAX_CONTENT = 4_000

_TEXT_LIMITS = {"title": MAX_TITLE, "page_text": MAX_PAGE_TEXT, "html_snippet": MAX_HTML}


class ReviewIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    author: str = "anonymous"
    rating: int | None = None
    comment: str = Field(default="", validation_alias=AliasChoices("comment", "text"))

    @field_validator("author", mode="before")
    @classmethod
    def _author(cls, v):
        return "anonymous" if v in (None, "") else str(v)

    @field_validator("rating", mode="before")
    @classmethod
    def _rating(cls, v):
        try:
            r = int(round(float(v)))
        except (TypeError, ValueError):
            return None
        return r if 1 <= r <= 5 else None

    @field_validator("comment", mode="before")
    @classmethod
    def _comment(cls, v):
        return "" if v is None else str(v)


class AnalyzePageRequest(BaseModel):
    """POST /api/analyze-page"""
    model_config = ConfigDict(extra="ignore")

    url: str = Field(min_length=1, max_length=2048)
    title: str = ""
    page_text: str = ""
    price: float | None = None
    market_ref_price: float | None = Field(
        default=None,
        validation_alias=AliasChoices("market_ref_price", "market_price_ref"),
    )
    html_snippet: str = ""
    reviews: list[ReviewIn] = Field(default_factory=list)

    @field_validator("title", "page_text", "html_snippet", mode="before")
    @classmethod
    def _clip_text(cls, v, info):
        return ("" if v is None else str(v))[: _TEXT_LIMITS[info.field_name]]

    @field_validator("reviews", mode="before")
    @classmethod
    def _clip_reviews(cls, v):
        if v is None:
            return []
        return v[:MAX_REVIEWS] if isinstance(v, list) else v


class AnalyzeTextRequest(BaseModel):
    """POST /api/analyze-text"""
    model_config = ConfigDict(extra="ignore")

    content: str = Field(min_length=1)
    context: str = ""

    @field_validator("content", mode="before")
    @classmethod
    def _clip_content(cls, v):
        return ("" if v is None else str(v))[:MAX_CONTENT]
