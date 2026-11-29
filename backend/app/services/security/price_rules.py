from dataclasses import dataclass


@dataclass(frozen=True)
class PriceResult:
    is_anomalous: bool
    discount_percent: float | None
    risk: int                      # 0-100, used by fusion


def analyze_price(price: float | None, market_ref: float | None, anomaly_discount: float = 0.60) -> PriceResult:
    """Discount strictly above 60% is anomalous (agreed with Person 1). Never guesses a missing reference."""
    if not price or not market_ref or price <= 0 or market_ref <= 0:
        return PriceResult(False, None, 0)
    disc = max(0.0, (market_ref - price) / market_ref)
    pct = round(disc * 100, 1)
    risk = 100 if disc > 0.70 else 70 if disc > anomaly_discount else 30 if disc > 0.40 else 0
    return PriceResult(disc > anomaly_discount, pct, risk)
