import pytest
from pydantic import ValidationError

from app.schemas.request import AnalyzePageRequest, AnalyzeTextRequest


def test_limits_are_clipped_not_rejected():
    req = AnalyzePageRequest(
        url="https://x.vn", page_text="a" * 5000, html_snippet="b" * 30000, reviews=[{"comment": "c"}] * 60
    )
    assert len(req.page_text) == 4000
    assert len(req.html_snippet) == 20000
    assert len(req.reviews) == 50


@pytest.mark.parametrize("alias", ["market_ref_price", "market_price_ref"])
def test_price_aliases(alias):
    assert AnalyzePageRequest(url="u", **{alias: 5.0}).market_ref_price == 5.0


def test_reviews_are_tolerant():
    req = AnalyzePageRequest(
        url="u",
        reviews=[{"author": None, "rating": 9, "text": "ok"}, {"rating": "4", "comment": None}, {"rating": 3.0}],
    )
    r0, r1, r2 = req.reviews
    assert r0.author == "anonymous" and r0.rating is None and r0.comment == "ok"
    assert r1.rating == 4 and r1.comment == ""
    assert r2.rating == 3


def test_url_required_and_text_content_required():
    with pytest.raises(ValidationError):
        AnalyzePageRequest(title="x")
    with pytest.raises(ValidationError):
        AnalyzeTextRequest(content="")
