"""Step 3 check: load both ONNX models, compare with Person 1's verified outputs, time batches.
Usage (from backend/, venv active):  python scripts\\check_ml.py
Paste the whole output back to the chat."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings          # noqa: E402
from app.services.ml.loader import MLEngine       # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "demo-scenarios-verified.json"


def variants(rp: dict) -> dict[str, str]:
    return {
        "page_text": rp["page_text"],
        "title + '. ' + page_text": f'{rp["title"]}. {rp["page_text"]}',
        "title + ' ' + page_text": f'{rp["title"]} {rp["page_text"]}',
    }


def avg_ms(fn, runs: int = 3) -> float:
    fn()  # warm
    t = time.perf_counter()
    for _ in range(runs):
        fn()
    return (time.perf_counter() - t) / runs * 1000


def main() -> None:
    s = get_settings()
    print(f"model_dir = {s.model_path}")
    eng = MLEngine()
    eng.load(s)
    print(f"loaded: {eng.models_loaded} in {eng.load_seconds}s   errors: {eng.errors or 'none'}")
    if not all(eng.models_loaded.values()):
        sys.exit(1)

    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for sc in fx["scenarios"]:
        rp, ver = sc["request_payload"], sc["verified_tier1_onnx_output"]
        print(f"\n=== {sc['id']} (expected {sc['expected_overall_status']}) ===")
        out = eng.predict_reviews_sync(rp["reviews"], s.seeding_review_threshold)
        vs = ver["seeding_detector"]
        flags_ok = [b["is_seeding"] for b in out["reviews_breakdown"]] == [b["is_seeding"] for b in vs["reviews_breakdown"]]
        diffs = [abs(a["confidence"] - b["confidence"]) for a, b in zip(out["reviews_breakdown"], vs["reviews_breakdown"])]
        print(f"seeding: {out['seeding_count']}/{out['total_reviews']} flagged (verified {vs['seeding_count']}), "
              f"flags match: {flags_ok}, max confidence diff: {max(diffs, default=0):.4f}")
        vsc = ver["scam_detector"]
        for name, text in variants(rp).items():
            p = eng.scam.predict_text(text)
            pdiff = max(abs(p.probabilities[k] - vsc["probabilities"][k]) for k in vsc["probabilities"])
            tag = "MATCH" if (p.scam_category == vsc["scam_category"] and pdiff < 0.01) else "diff"
            print(f"scam [{name}]: {p.scam_category} risk={p.risk_score} (verified {vsc['scam_category']} {vsc['risk_score']}) "
                  f"max prob diff {pdiff:.4f}  {tag}")

    print(f"\n=== timing (CPU, avg of 3 runs; seeding_max_len={s.seeding_max_len}, chunk={s.seeding_chunk_size}) ===")
    base = fx["scenarios"][1]["request_payload"]["reviews"] + fx["scenarios"][0]["request_payload"]["reviews"]

    def unique_reviews(n: int) -> list[dict]:
        return [{**base[i % len(base)], "comment": f'{base[i % len(base)]["comment"]} (#{i})'} for i in range(n)]

    for n in (1, 20, 40, 50):
        revs = unique_reviews(n)
        raw = avg_ms(lambda: eng.seeding.predict_reviews(revs, 0.5))
        fast = avg_ms(lambda: eng.predict_reviews_sync(revs, 0.5))
        print(f"{n:>2} unique reviews: wrapper {raw:6.0f} ms | chunked {fast:6.0f} ms")
    dup = [base[7]] * 40
    print(f"40 identical reviews:  chunked {avg_ms(lambda: eng.predict_reviews_sync(dup, 0.5)):6.0f} ms")
    txt = fx["scenarios"][3]["request_payload"]["page_text"]
    print(f"scam single text:           {avg_ms(lambda: eng.scam.predict_text(txt)):7.0f} ms")
    try:
        import psutil
        print(f"process memory (RSS): {psutil.Process().memory_info().rss / 1e9:.2f} GB")
    except ImportError:
        print("process memory: install psutil (pip install psutil) or read it from Task Manager")


if __name__ == "__main__":
    main()
