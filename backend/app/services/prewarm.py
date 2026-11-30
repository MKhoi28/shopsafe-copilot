"""Runs the 4 verified demo scenarios once at startup (in the background): warms ONNX and fills the LLM cache,
so judges clicking the Sandbox tabs get instant answers and spend no Groq quota."""
import asyncio
import json
import logging
from pathlib import Path

log = logging.getLogger("shopsafe.prewarm")
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "demo-scenarios-verified.json"


async def prewarm(service, path: Path = FIXTURE) -> None:
    try:
        scenarios = json.loads(path.read_text(encoding="utf-8"))["scenarios"]
        for sc in scenarios:
            p = sc["request_payload"]
            await service.analyze_page_data(
                url=p["url"], title=p.get("title", ""), page_text=p.get("page_text", ""), price=p.get("price"),
                market_ref_price=p.get("market_ref_price") or p.get("market_price_ref"),
                html_snippet=p.get("html_snippet", ""), reviews=p.get("reviews", []))
        log.info("prewarm done: %d scenarios", len(scenarios))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.warning("prewarm skipped: %s", exc)
