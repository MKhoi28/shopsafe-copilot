"""Response models. Source of truth: design spec section 5.
Additive field (agreed to tell Person 3): AnalyzePageResponse.reason_codes = all public reason codes
for badges/icons (see app/core/reason_codes.py)."""
from typing import Literal

from pydantic import BaseModel, Field

OverallStatus = Literal["SAFE", "SUSPICIOUS_SEEDING", "HIGH_RISK_SCAM", "CRITICAL_PHISHING"]
ScamCategory = Literal["clean", "deposit_scam", "off_platform_lure", "impersonation"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
ActionType = Literal["BLOCK_AND_RETURN", "COPY_SELLER_INQUIRY", "COPY_REFUSAL_SCRIPT", "REPORT_SCAM"]


class PriceAnomaly(BaseModel):
    is_anomalous: bool
    discount_percent: float | None = None


class SecurityEvaluation(BaseModel):
    is_typosquatting: bool
    target_brand: str | None = None
    suspicious_fields: list[str] = Field(default_factory=list)
    price_anomaly: PriceAnomaly
    soft_shield_active: bool
    reasons: list[str] = Field(default_factory=list)


class ScamEvaluation(BaseModel):
    scam_category: ScamCategory
    risk_score: int = Field(ge=0, le=100)
    detected_patterns: list[str] = Field(default_factory=list)


class ReviewBreakdownItem(BaseModel):
    index: int
    author: str
    rating: int
    comment: str
    is_seeding: bool
    confidence: float


class ReviewEvaluation(BaseModel):
    total_reviews: int
    authentic_count: int
    seeding_count: int
    seeding_percentage: float
    authentic_summary: str = ""
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)
    reviews_breakdown: list[ReviewBreakdownItem] = Field(default_factory=list)


class SuggestedAction(BaseModel):
    type: ActionType
    label: str
    payload: str | None = None


class AnalyzePageResponse(BaseModel):
    overall_status: OverallStatus
    trust_score: int = Field(ge=0, le=100)
    llm_fallback: bool
    explanation: str
    security_evaluation: SecurityEvaluation
    scam_evaluation: ScamEvaluation
    review_evaluation: ReviewEvaluation
    suggested_actions: list[SuggestedAction] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)      # additive


class AnalyzeTextResponse(BaseModel):
    overall_status: OverallStatus
    risk_score: int = Field(ge=0, le=100)
    risk_level: RiskLevel
    scam_category: ScamCategory
    llm_fallback: bool
    detected_patterns: list[str] = Field(default_factory=list)
    explanation: str
    counter_action_script: str | None = None
