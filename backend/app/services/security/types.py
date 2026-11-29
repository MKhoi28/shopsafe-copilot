from dataclasses import dataclass, field


@dataclass(frozen=True)
class Signal:
    code: str                       # internal code, e.g. BRAND_IN_DOMAIN
    severity: str                   # low | medium | high | critical
    points: int
    reason_vi: str                  # Vietnamese sentence shown to the user
    public_code: str | None = None  # one of REASON_CODE_MESSAGES_VI, or None if internal only
    evidence: dict = field(default_factory=dict)
