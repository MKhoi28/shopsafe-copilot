import pytest


@pytest.mark.parametrize("alias", ["market_ref_price", "market_price_ref"])
def test_both_price_aliases_accepted(client, alias):
    r = client.post("/api/analyze-page", json={"url": "https://shopee.vn/x", "price": 100, alias: 200})
    assert r.status_code == 200                      # validated OK; models are off in tests so rules-only mode answers
    assert r.json()["overall_status"] in {"SAFE", "SUSPICIOUS_SEEDING", "HIGH_RISK_SCAM", "CRITICAL_PHISHING"}


def test_missing_url_is_422_with_standard_error(client):
    r = client.post("/api/analyze-page", json={"title": "x"})
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "INVALID_INPUT" and err["request_id"]


def test_oversized_body_is_413(client):
    r = client.post(
        "/api/analyze-page",
        content="x" * 1_100_000,
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
