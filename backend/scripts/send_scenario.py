r"""Send one of the 4 verified scenarios to a running backend and print a short summary.
Usage (server running, venv active):
    python scripts\send_scenario.py 3                     # scenario number 1-4
    python scripts\send_scenario.py 3 --full              # print the full JSON response
    python scripts\send_scenario.py 3 --url http://localhost:8000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "demo-scenarios-verified.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int, choices=[1, 2, 3, 4])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()

    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    sc = fx["scenarios"][a.n - 1]
    t = time.perf_counter()
    r = httpx.post(f"{a.url}/api/analyze-page", json=sc["request_payload"], timeout=60)
    ms = (time.perf_counter() - t) * 1000
    print(f"{sc['id']}  ->  HTTP {r.status_code} in {ms:.0f} ms  (expected {sc['expected_overall_status']})")
    if r.status_code != 200:
        print(r.text)
        sys.exit(1)
    body = r.json()
    if a.full:
        print(json.dumps(body, ensure_ascii=False, indent=2))
        return
    print("status:", body["overall_status"], "| trust:", body["trust_score"], "| llm_fallback:", body["llm_fallback"])
    print("reason codes:", body["reason_codes"])
    print("soft shield:", body["security_evaluation"]["soft_shield_active"],
          "| suspicious fields:", body["security_evaluation"]["suspicious_fields"])
    print("explanation:", body["explanation"])
    print("actions:", [x["type"] for x in body["suggested_actions"]])


if __name__ == "__main__":
    main()
