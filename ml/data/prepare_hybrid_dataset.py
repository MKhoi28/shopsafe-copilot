"""Hybrid real + targeted synthetic Vietnamese dataset builder for ShopSafe Copilot.

Combines lawfully licensed real Vietnamese datasets with controlled synthetic
augmentation to fill domain gaps:
  1. Seeding / Spam Review Detection (`seeding`):
     - Real core: UIT-ViSpamReviews (19,870 real VN e-commerce reviews;
       `sonlam1102/vispamdetection2` MIT / `visolex/ViSpamReviews`).
     - Official `test` split (3,974 real reviews) is preserved untouched for
       unbiased Slide benchmark reporting.
     - Train split is augmented with targeted synthetic SPAM-1 (modern repetitive
       5-star seeding/buff-đơn) and hard-negative authentic reviews.
  2. Shopping Scam & Phishing Text Detection (`scam`):
     - Real core: `trannguyenthaituan/vietnamese_sms_dataset` (CC-BY-4.0,
       100% PII-anonymized real VN SMS, Aug 2026) mapped to `clean` (HAM) and
       `impersonation` (filtered financial/account/link phishing).
     - Targeted synthetic augmentation fills the two open-data gaps:
       `deposit_scam` and `off_platform_lure` (plus e-commerce phrasing for
       `clean` and `impersonation`) with leak-free template-group splitting.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from ml.data.generate_dataset import (
    _write_jsonl,
    build_all_datasets,
    generate_scam_records,
    generate_seeding_records,
    split_by_template_group,
    strip_vn_accents,
)
from ml.src.schemas import SCAM_ID2LABEL, SCAM_LABEL2ID, SEEDING_ID2LABEL, SEEDING_LABEL2ID

VISPAM_CSV_URL = (
    "https://huggingface.co/datasets/visolex/ViSpamReviews/resolve/main/ViSpamReviews.csv"
)
SMS_TRAIN_CSV_URL = (
    "https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset/resolve/main/train.csv"
)
SMS_TEST_CSV_URL = (
    "https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset/resolve/main/test.csv"
)

PHISHING_KEYWORDS: tuple[str, ...] = (
    "http://",
    "https://",
    ".top",
    ".xyz",
    ".vip",
    ".click",
    ".site",
    ".online",
    "otp",
    "mat khau",
    "tai khoan",
    "dang nhap",
    "xac thuc",
    "bi khoa",
    "ngan hang",
    "vietcombank",
    "vietinbank",
    "vietinbamk",
    "techcombank",
    "bidv",
    "agribank",
    "mbbank",
    "vpbank",
    "tpbank",
    "sacombank",
    "acb",
    "momo",
    "zalopay",
    "vnpay",
    "shopee",
    "trung thuong",
    "nhan qua",
    "li xi",
    "han muc",
    "the tin dung",
    "chuyen khoan",
    "hoan tien",
    "cccd",
    "sinh trac",
    "vay",
    "giai ngan",
    "shipper",
    "don hang",
)

NON_FINANCIAL_SPAM_EXCLUSIONS: tuple[str, ...] = (
    "phap luan cong",
    "tu luyen",
    "thuoc dac tri",
    "chua benh",
    "thien dinh",
)

SYNTHETIC_PII_REPLACEMENTS: dict[str, tuple[str, ...]] = {
    "[MONEY]": ("500.000đ", "1.500.000đ", "300k", "2 triệu", "850.000 VND"),
    "[BANK_ACC]": ("STK 1903xxx889", "TK 0071xxx421", "MB Bank 0888xxx123"),
    "[PHONE]": ("0912xxx889", "0865xxx221", "0977xxx403"),
    "[NUMBER]": ("482910", "639201", "852147"),
    "[DATE]": ("28/11/2026", "01/12/2026", "hôm nay"),
    "[TIME]": ("15 phút", "24 giờ", "10 phút"),
}


def is_financial_phishing_sms(text: str) -> bool:
    """Return True if a spam SMS matches financial/account/link phishing signals."""
    norm = strip_vn_accents(text).lower()
    if any(excl in norm for excl in NON_FINANCIAL_SPAM_EXCLUSIONS):
        return False
    return any(kw in norm for kw in PHISHING_KEYWORDS)


def deartifact_pii_tokens(
    text: str, rng: random.Random, replace_prob: float = 0.5
) -> str:
    """Optionally replace anonymized `[TOKEN]` markers with masked synthetic values.

    Prevents XLM-RoBERTa from overfitting to square-bracket anonymization markers
    while keeping 100% zero real PII.
    """
    if replace_prob <= 0.0 or rng.random() >= replace_prob:
        return text
    out = text
    for token, choices in SYNTHETIC_PII_REPLACEMENTS.items():
        if token in out:
            out = out.replace(token, rng.choice(choices))
    return out


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "ShopSafe-Copilot/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        dest.write_bytes(resp.read())
    return dest


def load_vispamreviews_csv(
    csv_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load UIT-ViSpamReviews CSV preserving official train (+dev) vs test splits."""
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            comment = (row.get("Comment") or "").strip()
            raw_label = (row.get("Label") or "").strip()
            split_type = (row.get("type") or "train").strip().lower()
            if not comment or raw_label not in {"0", "1"}:
                continue
            label_id = int(raw_label)
            rec = {
                "text": comment,
                "label": label_id,
                "label_name": SEEDING_ID2LABEL[label_id],
                "group_id": f"vispam_{split_type}_{row.get('SpamLabel', raw_label)}",
                "source": "uit_vispamreviews",
            }
            if split_type == "test":
                test_rows.append(rec)
            else:
                train_rows.append(rec)
    return train_rows, test_rows


def load_vietnamese_sms_csv(
    csv_path: Path, seed: int = 42, replace_pii_prob: float = 0.5
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Load CC-BY-4.0 Vietnamese SMS CSV (handling UTF-8 BOM) into clean & impersonation."""
    rng = random.Random(seed)
    clean_rows: list[dict[str, Any]] = []
    impersonation_rows: list[dict[str, Any]] = []
    dropped_non_financial = 0

    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            msg = (row.get("message") or "").strip()
            raw_label = (row.get("label") or "").strip()
            if not msg or raw_label not in {"0", "1"}:
                continue
            msg = deartifact_pii_tokens(msg, rng, replace_prob=replace_pii_prob)
            if raw_label == "0":
                clean_rows.append(
                    {
                        "text": msg,
                        "label": SCAM_LABEL2ID["clean"],
                        "label_name": "clean",
                        "group_id": f"vn_sms_clean_{idx}",
                        "source": "vn_sms_cc_by_4",
                    }
                )
            elif is_financial_phishing_sms(msg):
                impersonation_rows.append(
                    {
                        "text": msg,
                        "label": SCAM_LABEL2ID["impersonation"],
                        "label_name": "impersonation",
                        "group_id": f"vn_sms_phish_{idx}",
                        "source": "vn_sms_cc_by_4",
                    }
                )
            else:
                dropped_non_financial += 1

    return clean_rows, impersonation_rows, dropped_non_financial


def _tag_source(rows: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    return [{**r, "source": source} for r in rows]


def build_hybrid_datasets(
    output_dir: Path,
    vispam_csv: Path,
    sms_train_csv: Path,
    sms_test_csv: Path,
    syn_seeding_fake: int = 1200,
    syn_seeding_auth: int = 400,
    syn_scam_per_class: int = 800,
    max_real_sms_clean_train: int = 800,
    max_real_sms_clean_test: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Build hybrid real + targeted synthetic JSONL splits for both tasks."""
    rng = random.Random(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Seeding Task: Real UIT-ViSpamReviews + Targeted Synthetic SPAM-1 ---
    real_seed_train, real_seed_test = load_vispamreviews_csv(vispam_csv)
    syn_seed_all = _tag_source(
        generate_seeding_records(
            n_per_class=max(syn_seeding_fake, syn_seeding_auth), seed=seed
        ),
        "synthetic",
    )
    syn_seed_train_all, syn_seed_test_all = split_by_template_group(
        syn_seed_all, test_ratio=0.2, seed=seed
    )
    syn_seed_train_fake = [
        r for r in syn_seed_train_all if r["label"] == SEEDING_LABEL2ID["seeding"]
    ][:syn_seeding_fake]
    syn_seed_train_auth = [
        r for r in syn_seed_train_all if r["label"] == SEEDING_LABEL2ID["authentic"]
    ][:syn_seeding_auth]

    seeding_train = real_seed_train + syn_seed_train_fake + syn_seed_train_auth
    rng.shuffle(seeding_train)
    # Keep official UIT-ViSpamReviews test split 100% pure for honest benchmark F1
    seeding_test = list(real_seed_test)

    _write_jsonl(output_dir / "seeding" / "train.jsonl", seeding_train)
    _write_jsonl(output_dir / "seeding" / "test.jsonl", seeding_test)
    _write_jsonl(output_dir / "seeding" / "synthetic_test.jsonl", syn_seed_test_all)

    # --- 2. Scam Task: Real VN SMS Phishing (CC-BY-4.0) + Targeted Synthetic ---
    sms_clean_tr, sms_imp_tr, dropped_tr = load_vietnamese_sms_csv(
        sms_train_csv, seed=seed
    )
    sms_clean_te, sms_imp_te, dropped_te = load_vietnamese_sms_csv(
        sms_test_csv, seed=seed + 1
    )
    rng.shuffle(sms_clean_tr)
    rng.shuffle(sms_clean_te)
    sms_clean_tr = sms_clean_tr[:max_real_sms_clean_train]
    sms_clean_te = sms_clean_te[:max_real_sms_clean_test]

    syn_scam_all = _tag_source(
        generate_scam_records(n_per_class=syn_scam_per_class, seed=seed),
        "synthetic",
    )
    syn_scam_tr, syn_scam_te = split_by_template_group(
        syn_scam_all, test_ratio=0.2, seed=seed
    )

    scam_train = sms_clean_tr + sms_imp_tr + syn_scam_tr
    scam_test = sms_clean_te + sms_imp_te + syn_scam_te
    rng.shuffle(scam_train)
    rng.shuffle(scam_test)

    _write_jsonl(output_dir / "scam" / "train.jsonl", scam_train)
    _write_jsonl(output_dir / "scam" / "test.jsonl", scam_test)

    def _dist(rows: list[dict[str, Any]], id2lbl: dict[int, str]) -> dict[str, int]:
        counts = Counter(id2lbl[r["label"]] for r in rows)
        return dict(sorted(counts.items()))

    def _sources(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(Counter(r["source"] for r in rows).items()))

    stats = {
        "mode": "hybrid_real_plus_synthetic",
        "seed": seed,
        "seeding": {
            "train_total": len(seeding_train),
            "test_total_real_only": len(seeding_test),
            "synthetic_test_total": len(syn_seed_test_all),
            "train_class_dist": _dist(seeding_train, SEEDING_ID2LABEL),
            "test_class_dist": _dist(seeding_test, SEEDING_ID2LABEL),
            "train_sources": _sources(seeding_train),
            "test_sources": _sources(seeding_test),
        },
        "scam": {
            "train_total": len(scam_train),
            "test_total": len(scam_test),
            "dropped_non_financial_sms": dropped_tr + dropped_te,
            "train_class_dist": _dist(scam_train, SCAM_ID2LABEL),
            "test_class_dist": _dist(scam_test, SCAM_ID2LABEL),
            "train_sources": _sources(scam_train),
            "test_sources": _sources(scam_test),
        },
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build hybrid real + synthetic Vietnamese datasets for ShopSafe Copilot."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("ml/data/processed"))
    parser.add_argument("--raw-cache-dir", type=Path, default=Path("ml/data/raw"))
    parser.add_argument("--syn-seeding-fake", type=int, default=1200)
    parser.add_argument("--syn-seeding-auth", type=int, default=400)
    parser.add_argument("--syn-scam-per-class", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-synthetic-fallback",
        action="store_true",
        help="Fall back to pure synthetic generator if Hugging Face downloads fail.",
    )
    args = parser.parse_args()

    try:
        vispam_csv = _download_file(
            VISPAM_CSV_URL, args.raw_cache_dir / "ViSpamReviews.csv"
        )
        sms_train_csv = _download_file(
            SMS_TRAIN_CSV_URL, args.raw_cache_dir / "vietnamese_sms_train.csv"
        )
        sms_test_csv = _download_file(
            SMS_TEST_CSV_URL, args.raw_cache_dir / "vietnamese_sms_test.csv"
        )
        stats = build_hybrid_datasets(
            output_dir=args.output_dir,
            vispam_csv=vispam_csv,
            sms_train_csv=sms_train_csv,
            sms_test_csv=sms_test_csv,
            syn_seeding_fake=args.syn_seeding_fake,
            syn_seeding_auth=args.syn_seeding_auth,
            syn_scam_per_class=args.syn_scam_per_class,
            seed=args.seed,
        )
    except Exception as exc:
        if not args.allow_synthetic_fallback:
            raise
        print(
            f"[WARN] Real dataset download failed ({exc}); falling back to synthetic-only."
        )
        stats = build_all_datasets(output_dir=args.output_dir, seed=args.seed)

    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
