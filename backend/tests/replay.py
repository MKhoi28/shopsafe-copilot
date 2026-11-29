"""Test helpers: an ML engine that replays Person 1's VERIFIED Tier-1 outputs, so the whole pipeline can be tested
without loading the 1 GB models."""
import json
from pathlib import Path
from types import SimpleNamespace

FIXTURE = Path(__file__).parent / "fixtures" / "demo-scenarios-verified.json"
FX = json.loads(FIXTURE.read_text(encoding="utf-8"))
SCENARIOS = {s["id"]: s for s in FX["scenarios"]}
CFG = SimpleNamespace(
    seeding_review_threshold=0.5, seeding_page_percent_threshold=40.0,
    scam_high_score=70, scam_medium_score=40, price_anomaly_discount=0.60)


class ReplayML:
    def __init__(self) -> None:
        self._reviews, self._scam = {}, {}
        for sc in FX["scenarios"]:
            rp, ver = sc["request_payload"], sc["verified_tier1_onnx_output"]
            comments = tuple(r["comment"] for r in rp["reviews"])
            if comments:
                self._reviews[comments] = ver["seeding_detector"]
            self._scam[rp["page_text"].strip()] = ver["scam_detector"]

    async def analyze_reviews(self, reviews, threshold):
        return self._reviews[tuple(r.get("comment", "") for r in reviews)]

    async def predict_scam(self, text):
        return self._scam[text.strip()]           # unknown text -> KeyError -> pipeline degrades to rules


class FailingML:
    async def analyze_reviews(self, reviews, threshold):
        raise RuntimeError("model not loaded")

    async def predict_scam(self, text):
        raise RuntimeError("model not loaded")


def payload(scenario_id: str) -> dict:
    p = dict(SCENARIOS[scenario_id]["request_payload"])
    p["market_ref_price"] = p.pop("market_ref_price", None) or p.pop("market_price_ref", None)
    return p
