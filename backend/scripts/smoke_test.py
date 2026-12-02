r"""Smoke test for a running backend (local or deployed). Exit code 0 = all good.
Usage:
    python scripts\smoke_test.py https://your-backend.example.com
    python scripts\smoke_test.py http://localhost:8000 --wait 120
Checks: health (waits for models), the 4 verified scenarios (status + timing, 2nd call shows the cache),
CORS preflight for Vercel and Chrome-extension origins, and the standard error format."""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "demo-scenarios-verified.json"
EXT_ORIGIN = "chrome-extension://" + "abcdefghijklmnop" * 2
results: list[tuple[bool, str]] = []


def check(ok: bool, msg: str) -> None:
    results.append((ok, msg))
    print(("PASS  " if ok else "FAIL  ") + msg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--wait", type=int, default=90, help="seconds to wait for models to load (cold start)")
    a = ap.parse_args()
    base = a.base.rstrip("/")
    client = httpx.Client(timeout=60)

    # 1. health (poll: a sleeping host needs time to wake and load models)
    deadline, health = time.time() + a.wait, None
    while time.time() < deadline:
        try:
            r = client.get(f"{base}/health")
            health = r.json() if r.status_code == 200 else None
            if health and all(health["models_loaded"].values()):
                break
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(3)
    check(bool(health) and all(health["models_loaded"].values()), f"/health models loaded: {health}")
    if not health:
        sys.exit(1)
    check(health.get("llm_provider") in {"groq", "local"}, f"LLM provider active: {health.get('llm_provider')} (template = LLM key missing/blocked)")

    # 2. scenarios
    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for sc in fx["scenarios"]:
        times, body = [], None
        for _ in range(2):
            t = time.perf_counter()
            r = client.post(f"{base}/api/analyze-page", json=sc["request_payload"])
            times.append((time.perf_counter() - t) * 1000)
            body = r.json() if r.status_code == 200 else {}
        ok = body.get("overall_status") == sc["expected_overall_status"]
        check(ok, f"{sc['id']}: {body.get('overall_status')} (expected {sc['expected_overall_status']}) | "
                  f"1st {times[0]:.0f} ms, 2nd {times[1]:.0f} ms | llm_fallback={body.get('llm_fallback')}")
    t = client.post(f"{base}/api/analyze-text", json={"content": "Bạn chuyển cọc trước 500k vào STK cá nhân, đang có 3 người hỏi"})
    check(t.status_code == 200 and t.json().get("overall_status") == "HIGH_RISK_SCAM", f"/api/analyze-text deposit scam -> {t.json().get('overall_status')}")

    # 3. CORS
    for origin in ("https://shopsafe-demo.vercel.app", EXT_ORIGIN):
        r = client.options(f"{base}/api/analyze-page", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"})
        check(r.headers.get("access-control-allow-origin") == origin, f"CORS preflight allows {origin[:40]}")
    r = client.options(f"{base}/api/analyze-page", headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "POST"})
    check("access-control-allow-origin" not in r.headers, "CORS blocks an unknown origin")

    # 4. error format
    r = client.post(f"{base}/api/analyze-page", json={"title": "no url"})
    check(r.status_code == 422 and r.json().get("error", {}).get("code") == "INVALID_INPUT", "bad input -> 422 INVALID_INPUT")
    try:   # behind Caddy the backend may refuse before reading the body and drop the connection: also a refusal
        r = client.post(f"{base}/api/analyze-page", content="x" * 1_100_000, headers={"Content-Type": "application/json"})
        ok, how = r.status_code == 413, str(r.status_code)
    except httpx.RemoteProtocolError:
        ok, how = True, "connection closed"
    check(ok, f"oversized body refused ({how})")

    failed = [m for ok, m in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
