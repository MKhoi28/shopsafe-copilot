"""HTTP-level check of the real (non-mock) pipeline. Models are replaced by replayed verified outputs."""
import pytest
from types import SimpleNamespace

from app.core.config import get_settings
from app.schemas.response import AnalyzePageResponse, AnalyzeTextResponse
from app.services.orchestrator import AnalysisService
from app.services.security.engine import SecurityEngine
from tests.replay import SCENARIOS, ReplayML, payload


@pytest.fixture()
def api(client):
    client.app.state.service = AnalysisService(ReplayML(), SecurityEngine(), get_settings())
    return client


@pytest.mark.parametrize("sid", list(SCENARIOS))
def test_analyze_page_scenarios(api, sid):
    r = api.post("/api/analyze-page", json=payload(sid))
    assert r.status_code == 200
    body = r.json()
    AnalyzePageResponse.model_validate(body)
    assert body["overall_status"] == SCENARIOS[sid]["expected_overall_status"]


def test_url_only_playground_input(api):
    r = api.post("/api/analyze-page", json={"url": "https://momo-pay-vn.xyz", "html_snippet": "", "reviews": []})
    assert r.status_code == 200 and r.json()["overall_status"] == "HIGH_RISK_SCAM"


def test_alias_and_extra_fields_are_accepted(api):
    p = payload("scenario-2-seeded-reviews")
    p["market_price_ref"] = p.pop("market_ref_price")
    p["something_new"] = "ignored"
    assert api.post("/api/analyze-page", json=p).status_code == 200


def test_analyze_text(api):
    r = api.post("/api/analyze-text", json={"content": "Bạn chuyển cọc trước 500k vào STK cá nhân, đang có 3 người hỏi", "context": "social_chat"})
    assert r.status_code == 200
    AnalyzeTextResponse.model_validate(r.json())
    assert r.json()["overall_status"] == "HIGH_RISK_SCAM"


def test_service_failure_is_a_clean_500_with_error_body(api):
    class Boom:
        async def analyze_page_data(self, **kw):
            raise RuntimeError("boom")

    api.app.state.service = Boom()
    origin = "http://localhost:3000"
    r = api.post("/api/analyze-page", json={"url": "https://example.com"}, headers={"Origin": origin})
    assert r.status_code == 500 and r.json()["error"]["code"] == "INTERNAL"
    assert r.json()["error"]["request_id"]
    assert r.headers.get("access-control-allow-origin") == origin      # the browser must be able to read the 500


def test_llm_rate_limit_still_returns_200_with_template_text(api):
    from app.services.llm.cache import TTLCache
    from app.services.llm.chain import LLMChain
    from app.services.llm.explainer import Explainer
    from tests.fakes import CHAIN_CFG, FakeClient, rate_limit

    ex = Explainer(LLMChain([FakeClient([rate_limit(30)])], CHAIN_CFG), TTLCache())
    api.app.state.service = AnalysisService(ReplayML(), SecurityEngine(), get_settings(), ex)
    r = api.post("/api/analyze-page", json=payload("scenario-2-seeded-reviews"))
    assert r.status_code == 200
    body = r.json()
    AnalyzePageResponse.model_validate(body)
    assert body["llm_fallback"] is True and "bình luận" in body["explanation"]
    assert api.get("/health").json()["llm_provider"] in {"groq", "template"}
