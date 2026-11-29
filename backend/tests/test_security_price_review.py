from app.services.security.price_rules import analyze_price
from app.services.security.review_heuristics import analyze_reviews


def test_price_discount_and_threshold():
    r = analyze_price(199000, 850000)
    assert r.is_anomalous and r.discount_percent == 76.6 and r.risk == 100
    r = analyze_price(8_000_000, 29_500_000)
    assert r.discount_percent == 72.9 and r.is_anomalous
    r = analyze_price(6_890_000, 7_490_000)
    assert not r.is_anomalous and r.discount_percent == 8.0 and r.risk == 0
    assert not analyze_price(400, 1000).is_anomalous            # exactly 60%: not "above"
    assert analyze_price(399, 1000).is_anomalous


def test_price_missing_or_bad_values_never_guess():
    for p, ref in [(None, 100), (100, None), (0, 100), (100, 0), (-5, 100)]:
        r = analyze_price(p, ref)
        assert not r.is_anomalous and r.discount_percent is None
    assert analyze_price(500, 100).discount_percent == 0.0       # more expensive than reference


def test_review_duplicates_and_generic_praise():
    comments = ["Giao hàng nhanh 10/10 nhận xu", "giao hang nhanh 10/10 nhan xu!", "Pin dùng được 26 tiếng, đệm tai hơi nóng",
                "tốt", "Sản phẩm ok, đóng gói cẩn thận"]
    h = analyze_reviews(comments)
    assert h.duplicate_indices == {0, 1}
    assert h.generic_indices == {3}
    assert h.duplicate_ratio(5) == 0.4
    assert analyze_reviews([]).duplicate_ratio(0) == 0.0
