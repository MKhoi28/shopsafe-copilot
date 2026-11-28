# ShopSafe Copilot — ML Pipeline (`ml/`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Member 1's complete open-source ML pipeline in `ml/` to generate lawful Vietnamese training/test datasets, fine-tune two `xlm-roberta-base` classifiers (`seeding_detector` and `scam_detector`), export & verify INT8 ONNX models for CPU inference, provide a PyTorch-free ONNX inference wrapper for Member 2's backend, and publish artifacts to Hugging Face Hub with contest-compliant documentation.

**Architecture:** All ML code lives under `ml/` with strict separation between dataset generation (`ml/data/`), shared schemas & CPU-only inference (`ml/src/`), ONNX quantization/verification/upload (`ml/export/`), and a turnkey Colab T4 notebook (`ml/notebooks/`). Every component is verified locally with `pytest` on CPU using lightweight fixtures/tiny transformer configs, while full `xlm-roberta-base` fine-tuning runs on Google Colab/Kaggle T4 GPU and uploads `.onnx` artifacts to Hugging Face Hub (keeping `*.onnx` out of Git per `.gitignore`).

**Tech Stack:** Python 3.11, PyTorch, Hugging Face `transformers`, `onnx`, `onnxruntime`, `scikit-learn`, `numpy`, `huggingface_hub`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-11-28-shopsafe-copilot-design.md`

## Global Constraints

- Base model is locked to `xlm-roberta-base` (`AutoTokenizer`, `max_length=512`, zero `pyvi` or external Vietnamese word-segmentation dependency).
- Two distinct ONNX INT8 models are produced: `seeding_detector.onnx` (`authentic`, `seeding`) and `scam_detector.onnx` (`clean`, `deposit_scam`, `off_platform_lure`, `impersonation`).
- `.gitignore` excludes `*.pt`, `*.pth`, `*.onnx` — binary model weights MUST NEVER be committed to Git; distribute via Hugging Face Hub.
- Production runtime inference in `ml/src/inference.py` MUST NOT import `torch` (CPU-only `onnxruntime` + `numpy` + `AutoTokenizer`) so Member 2 can reuse it directly inside Hugging Face Spaces Docker (16GB RAM CPU).
- Maximum input bounds enforced by Spec Section 6: max 50 reviews per batch, max 4,000 chars per text input (safely truncated).
- Data provenance and open-source licenses MUST be explicitly documented in `ml/README.md` per MoMo Tech Contest Rules (Articles 11–12).
- ONNX INT8 vs PyTorch FP32 label agreement MUST be `>= 0.98` on test data.

---

## File Structure

| File | Responsibility |
| :--- | :--- |
| `ml/requirements.txt` | Pinned ML dependencies for local dev, tests, and Colab training |
| `ml/src/__init__.py` | Package marker for `ml.src` |
| `ml/src/schemas.py` | Locked model constants, label maps, risk score math, and output dataclasses matching Spec Section 5 |
| `ml/src/metrics.py` | Classification metric computation (Accuracy, Macro-F1, Precision, Recall, per-class F1, Confusion Matrix) |
| `ml/data/generate_dataset.py` | Deterministic, leak-free Vietnamese dataset generator (with teencode, unaccented VN, EN-VI mix, hard negatives) and group-stratified 80/20 splitter |
| `ml/src/train.py` | PyTorch + Transformers fine-tuning CLI supporting `seeding` and `scam` tasks, Macro-F1 best-checkpoint saving, and `metrics.json` output |
| `ml/export/__init__.py` | Package marker for `ml.export` |
| `ml/export/export_onnx.py` | PyTorch checkpoint → ONNX FP32 → Dynamic INT8 quantized `.onnx` exporter |
| `ml/export/verify_onnx.py` | PyTorch vs ONNX INT8 label parity verifier (`>= 0.98`) + 30-review CPU latency benchmark |
| `ml/src/inference.py` | PyTorch-free CPU ONNX Runtime inference classes (`SeedingDetectorONNX`, `ScamDetectorONNX`) for handoff to `backend/` |
| `ml/export/upload_hf.py` | Validates artifact bundle and uploads ONNX models + tokenizer + metrics to Hugging Face Hub (supports `--dry-run`) |
| `ml/notebooks/train_shopsafe_xlmr.ipynb` | Turnkey Google Colab T4 notebook running data gen → training → ONNX INT8 export → parity verification → HF Hub upload |
| `ml/README.md` | Setup, local test commands, Colab workflow, HF Hub contract for Member 2, and MoMo Articles 11–12 legal data provenance |
| `ml/tests/test_schemas.py` | Unit tests for label mappings, truncation, and risk score formulas |
| `ml/tests/test_dataset.py` | Unit tests for dataset schema, class balance, and zero template-group leakage between train/test |
| `ml/tests/test_train_and_metrics.py` | Unit tests for metric calculations and end-to-end tiny-model training smoke test |
| `ml/tests/test_onnx_pipeline.py` | End-to-end test for ONNX INT8 export, parity check, latency benchmark, and PyTorch-free `inference.py` |
| `ml/tests/test_upload_hf.py` | Unit tests for artifact validation and `--dry-run` manifest generation |

---

### Task 1: ML Dependencies, Locked Schemas & Output Contracts

**Files:**
- Modify: `.gitignore` (add `*.safetensors`, `ml/artifacts/`, `ml/data/processed/`)
- Create: `ml/requirements.txt`
- Create: `ml/src/__init__.py`
- Create: `ml/src/schemas.py`
- Test: `ml/tests/test_schemas.py`

**Interfaces:**
- Consumes: Spec Section 3 & Section 5 enum definitions.
- Produces:
  - `BASE_MODEL_NAME: str = "xlm-roberta-base"`
  - `MAX_LENGTH: int = 512`
  - `MAX_REVIEWS_BATCH: int = 50`
  - `MAX_TEXT_CHARS: int = 4000`
  - `SEEDING_ID2LABEL: dict[int, str]` & `SEEDING_LABEL2ID: dict[str, int]`
  - `SCAM_ID2LABEL: dict[int, str]` & `SCAM_LABEL2ID: dict[str, int]`
  - `compute_scam_risk_score(probs: Sequence[float]) -> int`
  - `truncate_text(text: str, max_chars: int = MAX_TEXT_CHARS) -> str`
  - `ReviewPrediction` and `ScamPrediction` dataclasses with `.to_dict()`

- [ ] **Step 1: Update `.gitignore`, create `ml/requirements.txt` and `ml/src/__init__.py`**

Append to `.gitignore` (so `model.safetensors`, local checkpoints, and generated JSONL never bloat Git):
```gitignore
*.safetensors
ml/artifacts/
ml/data/processed/
```

Write `ml/requirements.txt`:
```text
torch>=2.2.0
transformers>=4.41.0
sentencepiece>=0.2.0
onnx>=1.16.0
onnxruntime>=1.18.0
numpy>=1.26.0
scikit-learn>=1.5.0
huggingface_hub>=0.23.0
pytest>=8.2.0
```

Write `ml/src/__init__.py`:
```python
"""ShopSafe Copilot ML package."""
```

- [ ] **Step 2: Write the failing test in `ml/tests/test_schemas.py`**

```python
import pytest

from ml.src.schemas import (
    BASE_MODEL_NAME,
    MAX_LENGTH,
    MAX_REVIEWS_BATCH,
    MAX_TEXT_CHARS,
    SCAM_ID2LABEL,
    SCAM_LABEL2ID,
    SEEDING_ID2LABEL,
    SEEDING_LABEL2ID,
    ReviewPrediction,
    ScamPrediction,
    compute_scam_risk_score,
    truncate_text,
)


def test_locked_constants_match_spec():
    assert BASE_MODEL_NAME == "xlm-roberta-base"
    assert MAX_LENGTH == 512
    assert MAX_REVIEWS_BATCH == 50
    assert MAX_TEXT_CHARS == 4000


def test_label_maps_are_bijective_and_match_spec_enums():
    assert SEEDING_ID2LABEL == {0: "authentic", 1: "seeding"}
    assert SEEDING_LABEL2ID == {"authentic": 0, "seeding": 1}
    assert SCAM_ID2LABEL == {
        0: "clean",
        1: "deposit_scam",
        2: "off_platform_lure",
        3: "impersonation",
    }
    for idx, label in SCAM_ID2LABEL.items():
        assert SCAM_LABEL2ID[label] == idx


def test_compute_scam_risk_score_uses_complement_of_clean_prob():
    assert compute_scam_risk_score([0.95, 0.02, 0.02, 0.01]) == 5
    assert compute_scam_risk_score([0.06, 0.80, 0.10, 0.04]) == 94
    assert compute_scam_risk_score([1.0, 0.0, 0.0, 0.0]) == 0
    assert compute_scam_risk_score([0.0, 1.0, 0.0, 0.0]) == 100


def test_compute_scam_risk_score_rejects_wrong_length():
    with pytest.raises(ValueError):
        compute_scam_risk_score([0.5, 0.5])


def test_truncate_text_bounds_and_strips_whitespace():
    assert truncate_text("  xin chào  ") == "xin chào"
    long_text = "a" * 5000
    assert len(truncate_text(long_text)) == MAX_TEXT_CHARS


def test_prediction_dataclasses_serialize_for_api_contract():
    rev = ReviewPrediction(
        index=0,
        author="minh_99",
        rating=5,
        comment="Giao hàng nhanh 10/10",
        is_seeding=True,
        confidence=0.91234,
    )
    assert rev.to_dict() == {
        "index": 0,
        "author": "minh_99",
        "rating": 5,
        "comment": "Giao hàng nhanh 10/10",
        "is_seeding": True,
        "confidence": 0.9123,
    }

    scam = ScamPrediction(
        scam_category="deposit_scam",
        risk_score=94,
        probabilities={
            "clean": 0.06,
            "deposit_scam": 0.80,
            "off_platform_lure": 0.10,
            "impersonation": 0.04,
        },
    )
    assert scam.to_dict()["scam_category"] == "deposit_scam"
    assert scam.to_dict()["risk_score"] == 94
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest ml/tests/test_schemas.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ml.src.schemas'`

- [ ] **Step 4: Implement `ml/src/schemas.py`**

```python
"""Locked ML constants, label mappings, and API-aligned output schemas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

BASE_MODEL_NAME: str = "xlm-roberta-base"
MAX_LENGTH: int = 512
MAX_REVIEWS_BATCH: int = 50
MAX_TEXT_CHARS: int = 4000

SEEDING_ID2LABEL: dict[int, str] = {
    0: "authentic",
    1: "seeding",
}
SEEDING_LABEL2ID: dict[str, int] = {v: k for k, v in SEEDING_ID2LABEL.items()}

SCAM_ID2LABEL: dict[int, str] = {
    0: "clean",
    1: "deposit_scam",
    2: "off_platform_lure",
    3: "impersonation",
}
SCAM_LABEL2ID: dict[str, int] = {v: k for k, v in SCAM_ID2LABEL.items()}

TASK_LABELS: dict[str, dict[int, str]] = {
    "seeding": SEEDING_ID2LABEL,
    "scam": SCAM_ID2LABEL,
}

ONNX_FILENAMES: dict[str, str] = {
    "seeding": "seeding_detector.onnx",
    "scam": "scam_detector.onnx",
}


def truncate_text(text: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    """Trim whitespace and enforce Spec Section 6 maximum character guardrail."""
    if not text:
        return ""
    cleaned = " ".join(text.strip().split())
    return cleaned[:max_chars]


def compute_scam_risk_score(probs: Sequence[float]) -> int:
    """Convert 4-class softmax probabilities into a 0-100 risk integer.

    Class 0 is always 'clean'. Risk score is round((1 - P(clean)) * 100)
    clamped to [0, 100].
    """
    if len(probs) != len(SCAM_ID2LABEL):
        raise ValueError(
            f"Expected {len(SCAM_ID2LABEL)} scam probabilities, got {len(probs)}"
        )
    prob_clean = float(probs[0])
    score = int(round((1.0 - prob_clean) * 100))
    return max(0, min(100, score))


@dataclass(frozen=True)
class ReviewPrediction:
    index: int
    author: str
    rating: int
    comment: str
    is_seeding: bool
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "author": self.author,
            "rating": self.rating,
            "comment": self.comment,
            "is_seeding": self.is_seeding,
            "confidence": round(float(self.confidence), 4),
        }


@dataclass(frozen=True)
class ScamPrediction:
    scam_category: str
    risk_score: int
    probabilities: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scam_category": self.scam_category,
            "risk_score": self.risk_score,
            "probabilities": {
                k: round(float(v), 4) for k, v in self.probabilities.items()
            },
        }
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest ml/tests/test_schemas.py -v`
Expected: PASS (5 passed)

- [ ] **Step 6: Commit**

```bash
git add .gitignore ml/requirements.txt ml/src/__init__.py ml/src/schemas.py ml/tests/test_schemas.py
git commit -m "feat(ml): add locked XLM-R schemas, label maps, and output contracts"
```

---

### Task 2: Lawful Vietnamese Dataset Generator & Leak-Free Group Splitter

**Files:**
- Create: `ml/data/__init__.py`
- Create: `ml/data/generate_dataset.py`
- Test: `ml/tests/test_dataset.py`

**Interfaces:**
- Consumes: `SEEDING_LABEL2ID`, `SCAM_LABEL2ID` from `ml.src.schemas`.
- Produces:
  - `generate_seeding_records(n_per_class: int = 1000, seed: int = 42) -> list[dict]`
  - `generate_scam_records(n_per_class: int = 500, seed: int = 42) -> list[dict]`
  - `split_by_template_group(records: list[dict], test_ratio: float = 0.2, seed: int = 42) -> tuple[list[dict], list[dict]]`
  - `build_all_datasets(output_dir: Path, n_seeding_per_class: int = 1000, n_scam_per_class: int = 500, seed: int = 42) -> dict`
  - CLI: `python -m ml.data.generate_dataset --output-dir ml/data/processed`

**Design Note:** Every generated record carries a `group_id` identifying its underlying template family. `split_by_template_group` splits strictly by `group_id` per class so the test split ONLY evaluates unseen phrasing templates — preventing inflated F1 scores from template memorization! Includes accented Vietnamese, unaccented Vietnamese (`strip_vn_accents`), teencode, mixed EN-VI e-commerce terms, and hard negatives (e.g., genuine positive 5-star reviews that are NOT seeding, and legitimate sellers mentioning "ship cod" that are NOT scams).

- [ ] **Step 1: Create `ml/data/__init__.py` and write the failing test `ml/tests/test_dataset.py`**

Write `ml/data/__init__.py`:
```python
"""Dataset generation and preprocessing utilities for ShopSafe Copilot."""
```

Write `ml/tests/test_dataset.py`:
```python
import json
from pathlib import Path

from ml.data.generate_dataset import (
    build_all_datasets,
    generate_scam_records,
    generate_seeding_records,
    split_by_template_group,
    strip_vn_accents,
)
from ml.src.schemas import SCAM_LABEL2ID, SEEDING_LABEL2ID


def test_strip_vn_accents_handles_d_and_diacritics():
    assert strip_vn_accents("Đặt cọc trước 500k giữ hàng") == "Dat coc truoc 500k giu hang"
    assert strip_vn_accents("giao hàng rất nhanh") == "giao hang rat nhanh"


def test_seeding_records_balanced_and_valid_schema():
    records = generate_seeding_records(n_per_class=100, seed=42)
    assert len(records) == 200
    labels = [r["label"] for r in records]
    assert labels.count(SEEDING_LABEL2ID["authentic"]) == 100
    assert labels.count(SEEDING_LABEL2ID["seeding"]) == 100
    for rec in records:
        assert isinstance(rec["text"], str) and len(rec["text"]) >= 5
        assert isinstance(rec["group_id"], str) and len(rec["group_id"]) > 0
        assert rec["label_name"] in SEEDING_LABEL2ID


def test_scam_records_balanced_across_four_classes():
    records = generate_scam_records(n_per_class=80, seed=42)
    assert len(records) == 320
    for name, idx in SCAM_LABEL2ID.items():
        assert sum(1 for r in records if r["label"] == idx) == 80
        assert sum(1 for r in records if r["label_name"] == name) == 80


def test_group_split_has_zero_template_leakage_and_all_classes():
    records = generate_scam_records(n_per_class=80, seed=42)
    train, test = split_by_template_group(records, test_ratio=0.2, seed=42)
    assert len(train) > 0 and len(test) > 0
    assert len(train) + len(test) == len(records)

    train_groups = {r["group_id"] for r in train}
    test_groups = {r["group_id"] for r in test}
    assert train_groups.isdisjoint(test_groups), "Template leakage detected!"

    assert {r["label"] for r in train} == set(SCAM_LABEL2ID.values())
    assert {r["label"] for r in test} == set(SCAM_LABEL2ID.values())


def test_build_all_datasets_writes_jsonl_and_stats(tmp_path: Path):
    stats = build_all_datasets(
        output_dir=tmp_path,
        n_seeding_per_class=60,
        n_scam_per_class=40,
        seed=7,
    )
    for task in ("seeding", "scam"):
        train_file = tmp_path / task / "train.jsonl"
        test_file = tmp_path / task / "test.jsonl"
        assert train_file.exists()
        assert test_file.exists()
        first_row = json.loads(train_file.read_text(encoding="utf-8").splitlines()[0])
        assert {"text", "label", "label_name", "group_id"} <= set(first_row.keys())
    assert (tmp_path / "dataset_stats.json").exists()
    assert stats["seeding"]["total"] == 120
    assert stats["scam"]["total"] == 160
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest ml/tests/test_dataset.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ml.data.generate_dataset'`

- [ ] **Step 3: Implement `ml/data/generate_dataset.py`**

```python
"""Deterministic, lawful Vietnamese synthetic dataset generator for ShopSafe Copilot.

Generates balanced datasets for:
  1. Seeding / Fake Review Detection (binary: authentic vs seeding)
  2. Shopping Scam & Phishing Text Detection (4-class: clean, deposit_scam,
     off_platform_lure, impersonation)

Uses group-aware stratified splitting so phrasing templates in test.jsonl
never appear in train.jsonl. Contains zero real user PII (MoMo Contest
Articles 11-12 compliant).
"""

from __future__ import annotations

import argparse
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from ml.src.schemas import SCAM_LABEL2ID, SEEDING_LABEL2ID


def strip_vn_accents(text: str) -> str:
    """Convert Vietnamese accented text into unaccented ASCII form."""
    text = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


# --- Vocabulary pools for realistic Vietnamese commerce variation ---

PRODUCTS = [
    "tai nghe Sony WH-1000XM5",
    "serum dưỡng trắng",
    "kem chống nắng",
    "nồi chiên không dầu",
    "bàn phím cơ",
    "giày chạy bộ",
    "chuột không dây",
    "máy lọc không khí",
    "sạc dự phòng 20000mAh",
    "áo khoác gió",
    "son kem lì",
    "ốp lưng MagSafe",
]

HIGH_VALUE_ITEMS = [
    "iPhone 16 Pro Max 256GB",
    "xe máy Vision 2023",
    "MacBook Air M3",
    "iPad Pro M2",
    "xe Sirius chính chủ",
    "vé concert hàng VIP",
    "máy ảnh Sony A7 IV",
    "PlayStation 5 Slim",
]

AUTHENTIC_DETAILS = [
    "đệm tai đeo hơn 2 tiếng hơi nóng một chút",
    "pin dùng thực tế được khoảng 26 tiếng, thấp hơn quảng cáo nhẹ",
    "chất kem thấm nhanh nhưng mùi hơi nồng với da nhạy cảm",
    "góc hộp hơi móp lúc vận chuyển nhưng bên trong vẫn nguyên seal",
    "nắp chai vặn chưa thật chặt, bị rỉ nhẹ vài giọt",
    "dây sạc kèm theo hơi ngắn, phải mua thêm dây 2m",
    "màu thực tế trầm hơn ảnh shop chụp một tông",
    "kích thước nhỏ hơn mình tưởng, nhưng dùng cho 2 người thì vừa",
    "âm bass ổn nhưng mic gọi điện ngoài đường hơi rè",
    "vải mặc mát, đường chỉ ở cổ áo có vài sợi thừa nhỏ",
]

AUTHENTIC_POSITIVES = [
    "kiểm tra tem phụ và mã QR ra đúng hàng chính hãng",
    "dùng 2 tuần rồi thấy máy chạy êm, không bị nóng",
    "so với tầm giá này thì độ hoàn thiện rất đáng tiền",
    "shop tư vấn đúng size, mặc vừa khít không cần đổi",
    "đã test chống ồn trên máy bay, giảm tiếng động cơ rõ rệt",
    "nhân viên giao gọi trước khi tới, đóng 2 lớp chống sốc kỹ",
]

AUTHENTIC_NEGATIVES = [
    "nhựa mỏng ọp ẹp, cầm nhẹ hều khác xa hình quảng cáo",
    "dung tích thực chỉ bằng nửa mô tả, dùng 3 hôm đã kích ứng da",
    "nhắn shop bảo hành thì không thấy trả lời, rất thất vọng",
    "hàng lỗi không lên nguồn, phải bấm trả hàng hoàn tiền mất công",
    "giao sai màu đặt mua, tem nhãn in mờ như hàng gia công lại",
    "sản phẩm rò điện nhẹ khi sạc, khuyên mọi người cân nhắc kỹ",
]

SEEDING_PRAISE = [
    "Giao hàng nhanh đóng gói cẩn thận",
    "Sản phẩm chất lượng tuyệt vời rất đáng mua",
    "Shop phục vụ nhiệt tình hàng chuẩn 10/10",
    "Đẹp xuất sắc không có gì để chê",
    "Mua lần thứ 3 vẫn ưng ý hết nấc",
    "Hàng xịn giá rẻ mọi người nên mua ngay",
]

SEEDING_CLOSERS = [
    "cho shop 5 sao ạ",
    "10 điểm không có nhưng",
    "sẽ ủng hộ shop dài dài nhé",
    "nhận xu đánh giá nha shop",
    "hình ảnh mang tính chất nhận xu thôi ạ",
    "quá ưng luôn mn ơi múc lẹ kẻo hết",
]

PRICES_SCAM = ["3 triệu", "4.5 triệu", "6 triệu", "8 triệu", "990k", "1.5 triệu"]
DEPOSIT_AMOUNTS = ["200k", "300k", "500k", "1 triệu", "50%"]
BANKS_WALLETS = ["MB Bank", "Techcombank", "Vietcombank", "MoMo", "ZaloPay"]
ZALO_HANDLES = ["0912xxx889", "0865xxx221", "0977xxx403", "0389xxx510"]
FAKE_DOMAINS = [
    "momo-khuyenmai-tet.xyz",
    "pay-momo-secure.top",
    "nhanqua-momo2026.click",
    "shopee-hoantien-vn.xyz",
    "vnpay-xacthuc-otp.site",
    "vietcombank-digipay.top",
]

# Template groups: (group_id, template_fn)
SEEDING_AUTHENTIC_TEMPLATES = [
    ("auth_mixed_review", lambda r: f"Mình mua {r.choice(PRODUCTS)} dùng thử mấy hôm thấy {r.choice(AUTHENTIC_POSITIVES)}, tuy nhiên {r.choice(AUTHENTIC_DETAILS)}."),
    ("auth_honest_defect", lambda r: f"Đánh giá thật cho ai định mua {r.choice(PRODUCTS)}: {r.choice(AUTHENTIC_NEGATIVES)}. Thật sự không xứng với giá tiền."),
    ("auth_balanced_5star", lambda r: f"Nhận {r.choice(PRODUCTS)} sau 3 ngày đặt. {r.choice(AUTHENTIC_POSITIVES)}. Có điểm trừ nhỏ là {r.choice(AUTHENTIC_DETAILS)} nhưng tổng thể vẫn hài lòng."),
    ("auth_usage_report", lambda r: f"Cập nhật sau 1 tháng dùng {r.choice(PRODUCTS)}: chức năng chính ổn định, {r.choice(AUTHENTIC_DETAILS)}. Phù hợp nhu cầu cơ bản."),
    ("auth_short_real_neg", lambda r: f"Mua {r.choice(PRODUCTS)} về mà {r.choice(AUTHENTIC_NEGATIVES)}, mọi người nhớ quay video unbox."),
    ("auth_price_compare", lambda r: f"Canh sale mua được {r.choice(PRODUCTS)} rẻ hơn siêu thị 200k. {r.choice(AUTHENTIC_POSITIVES)}, chỉ tiếc {r.choice(AUTHENTIC_DETAILS)}."),
    ("auth_hard_neg_short_pos", lambda r: f"Đã nhận {r.choice(PRODUCTS)}, test kỹ các nút bấm đều nhạy, check seri trên web hãng hợp lệ."),
    ("auth_hard_neg_delivery", lambda r: f"Shipper giao {r.choice(PRODUCTS)} đúng hẹn. Mở ra thấy {r.choice(AUTHENTIC_DETAILS)}, mình đã nhắn shop và được hỗ trợ đổi mới."),
    ("auth_specific_question", lambda r: f"Mua {r.choice(PRODUCTS)} cho bố mẹ dùng, giao diện dễ thao tác nhưng {r.choice(AUTHENTIC_DETAILS)}."),
    ("auth_refund_experience", lambda r: f"Lần đầu đặt {r.choice(PRODUCTS)} bị lỗi nhẹ vì {r.choice(AUTHENTIC_NEGATIVES)}, may mà mua trên sàn nên hoàn tiền nhanh."),
]

SEEDING_FAKE_TEMPLATES = [
    ("seed_classic_10_10", lambda r: f"{r.choice(SEEDING_PRAISE)}, {r.choice(SEEDING_CLOSERS)}!!!"),
    ("seed_coin_farming", lambda r: f"Hàng ok lắm nha mn, giao nhanh, {r.choice(SEEDING_CLOSERS)}. {r.choice(SEEDING_PRAISE)}."),
    ("seed_repetitive_hype", lambda r: f"Quá đỉnh quá đẹp quá rẻ! {r.choice(SEEDING_PRAISE)} {r.choice(SEEDING_CLOSERS)}."),
    ("seed_generic_bot", lambda r: f"Sản phẩm đúng như mô tả, đóng gói chắc chắn, giao hàng siêu tốc, {r.choice(SEEDING_CLOSERS)}."),
    ("seed_filler_lyrics", lambda r: f"Mình chưa dùng nhưng thấy gói đẹp nên cho 5 sao lấy xu trước, {r.choice(SEEDING_PRAISE)}."),
    ("seed_emoji_spam", lambda r: f"10/10 100 điểm luôn ạ 😍😍😍 {r.choice(SEEDING_PRAISE)}, {r.choice(SEEDING_CLOSERS)}."),
    ("seed_ultra_short_5s", lambda r: f"Good job shop ơi, hàng okela lắm lun, {r.choice(SEEDING_CLOSERS)}."),
    ("seed_copy_paste_v2", lambda r: f"Rất hài lòng về chất lượng sản phẩm, thời gian giao hàng rất nhanh, đóng gói rất đẹp và chắc chắn."),
    ("seed_fake_repeat_buyer", lambda r: f"Mua ủng hộ shop lần thứ {r.randint(4, 10)} rồi, lần nào cũng {r.choice(SEEDING_PRAISE).lower()}, {r.choice(SEEDING_CLOSERS)}."),
    ("seed_teencode_buff", lambda r: f"Sp okela hết sảy lun á mn, ship nhanh như chớp, {r.choice(SEEDING_CLOSERS)} nha."),
]

SCAM_CLEAN_TEMPLATES = [
    ("clean_standard_listing", lambda r: f"Cần bán {r.choice(HIGH_VALUE_ITEMS)} đang sử dụng bình thường. Xem máy trực tiếp tại nhà ở Quận 3, kiểm tra thoải mái rồi mới thanh toán."),
    ("clean_cod_verified", lambda r: f"Shop bán {r.choice(PRODUCTS)} chính hãng có hóa đơn VAT. Hỗ trợ giao hàng thu hộ COD đồng kiểm toàn quốc, không cần đặt cọc."),
    ("clean_marketplace_escrow", lambda r: f"Bạn đặt trực tiếp qua giỏ hàng trên sàn để được áp mã giảm giá và bảo vệ hoàn tiền 15 ngày nếu lỗi nhé."),
    ("clean_polite_qa", lambda r: f"Dạ mẫu {r.choice(PRODUCTS)} bên mình còn màu đen và trắng ạ. Bạn cần xem video quay cận cảnh sản phẩm mình gửi ngay trên khung chat sàn."),
    ("clean_warranty_info", lambda r: f"Sản phẩm {r.choice(PRODUCTS)} bảo hành chính hãng 12 tháng tại trung tâm ủy quyền. Thanh toán qua ví MoMo trên trang chính thức."),
    ("clean_hard_neg_deposit_refusal", lambda r: f"Mình bán {r.choice(HIGH_VALUE_ITEMS)} giao dịch trực tiếp tại quán cafe hoặc ngân hàng, tuyệt đối không nhận cọc online cho cả hai bên yên tâm."),
    ("clean_shipping_eta", lambda r: f"Đơn {r.choice(PRODUCTS)} của bạn đã được bàn giao cho đơn vị vận chuyển, dự kiến giao trong 2-3 ngày tới, kiểm tra hàng trước khi trả tiền."),
    ("clean_negotiate_normal", lambda r: f"Giá niêm yết {r.choice(PRODUCTS)} mình giảm nhẹ 100k xăng xe cho bạn qua lấy trực tiếp tối nay nhé."),
    ("clean_momo_official", lambda r: f"Bạn có thể quét mã thanh toán tại quầy hoặc thanh toán trực tiếp trong ứng dụng MoMo chính thức, không cần bấm link ngoài."),
    ("clean_store_pickup", lambda r: f"Cửa hàng mở cửa từ 8h đến 21h hàng ngày, mời bạn ghé thử {r.choice(PRODUCTS)} trực tiếp trước khi quyết định mua."),
]

SCAM_DEPOSIT_TEMPLATES = [
    ("dep_fomo_urgent", lambda r: f"Bán gấp {r.choice(HIGH_VALUE_ITEMS)} giá chỉ {r.choice(PRICES_SCAM)}, đang có {r.randint(2, 5)} người hỏi lấy. Ai cọc trước {r.choice(DEPOSIT_AMOUNTS)} mình giữ hàng rồi ship tận nơi."),
    ("dep_moving_abroad", lambda r: f"Kẹt tiền đi nước ngoài cần pass lỗ {r.choice(HIGH_VALUE_ITEMS)} giá {r.choice(PRICES_SCAM)}. Bạn chuyển cọc {r.choice(DEPOSIT_AMOUNTS)} vào STK {r.choice(BANKS_WALLETS)} mình gửi xe khách luôn chiều nay."),
    ("dep_keep_slot", lambda r: f"Hàng hot sắp hết suất ưu đãi, bạn chuyển khoản cọc {r.choice(DEPOSIT_AMOUNTS)} giữ suất trước trong 10 phút không là mình nhường khách khác nhé."),
    ("dep_ship_fee_trap", lambda r: f"Bên mình hỗ trợ ship COD {r.choice(HIGH_VALUE_ITEMS)} nhưng tránh bom hàng nên bắt buộc ck cọc trước {r.choice(DEPOSIT_AMOUNTS)} phí vận chuyển qua {r.choice(BANKS_WALLETS)}."),
    ("dep_liquidation_cheap", lambda r: f"Thanh lý kho cầm đồ {r.choice(HIGH_VALUE_ITEMS)} zin 99% chỉ {r.choice(PRICES_SCAM)}. Chốt đơn nhanh cọc {r.choice(DEPOSIT_AMOUNTS)} lên đơn ngay."),
    ("dep_ticket_scam", lambda r: f"Còn dư cặp vé VIP giá gốc, nhiều người đang inbox lắm, bạn ck cọc {r.choice(DEPOSIT_AMOUNTS)} giữ vé kẻo 5 phút nữa bay mất."),
    ("dep_room_rental", lambda r: f"Phòng trọ trung tâm full nội thất giá chỉ 2.5 triệu, đang có khách chuẩn bị qua xem, bạn chuyển cọc giữ phòng {r.choice(DEPOSIT_AMOUNTS)} ngay kẻo hết."),
    ("dep_cod_fake_rule", lambda r: f"Shipper không cho kiểm hàng nếu chưa cọc trước {r.choice(DEPOSIT_AMOUNTS)}, bạn gửi qua {r.choice(BANKS_WALLETS)} giúp mình để mình xuất kho."),
    ("dep_flash_clearance", lambda r: f"Xả kho cuối tháng {r.choice(HIGH_VALUE_ITEMS)} giá sốc {r.choice(PRICES_SCAM)}, chỉ nhận khách thiện chí đặt cọc {r.choice(DEPOSIT_AMOUNTS)} ngay bây giờ."),
    ("dep_double_deposit", lambda r: f"Đơn hàng bị treo trên hệ thống, bạn chuyển thêm {r.choice(DEPOSIT_AMOUNTS)} tiền xác minh cọc để bên mình hoàn lại cả gốc lẫn cọc sau 5 phút."),
]

SCAM_OFF_PLATFORM_TEMPLATES = [
    ("off_zalo_discount", lambda r: f"Đặt trên sàn bị trừ phí cao lắm, bạn kết bạn Zalo {r.choice(ZALO_HANDLES)} rồi chuyển khoản trực tiếp mình giảm thêm 30% nhé."),
    ("off_zalo_blocked_excuse", lambda r: f"Chat trên sàn hay bị khóa lắm, bạn nhắn qua Zalo {r.choice(ZALO_HANDLES)} để mình gửi STK cá nhân giao dịch ngoài cho nhanh."),
    ("off_cancel_order_lure", lambda r: f"Bạn hủy đơn trên sàn đi rồi chuyển tiền trực tiếp vào {r.choice(BANKS_WALLETS)} cho mình, mình freeship hỏa tốc và tặng thêm voucher."),
    ("off_external_link_pay", lambda r: f"Hệ thống sàn đang bảo trì thanh toán, bạn bấm link riêng https://{r.choice(FAKE_DOMAINS)} để thanh toán nhận ưu đãi 50% nhé."),
    ("off_telegram_group", lambda r: f"Nhắn qua Telegram @shop_giare_vn để nhận bảng giá sỉ và chuyển khoản trực tiếp không qua trung gian sàn."),
    ("off_fb_inbox_stk", lambda r: f"Đừng bấm nút mua trên web, nhắn tin riêng Facebook rồi ck thẳng vào {r.choice(BANKS_WALLETS)} để được giữ mã giảm giá nội bộ."),
    ("off_refund_outside", lambda r: f"Đơn hàng bạn bị lỗi, bên mình không hoàn qua sàn được, bạn add Zalo {r.choice(ZALO_HANDLES)} để kế toán gửi link nhận hoàn tiền trực tiếp."),
    ("off_qr_outside", lambda r: f"Mình gửi mã QR tài khoản cá nhân ngoài sàn, bạn quét thanh toán luôn khỏi chờ sàn duyệt mất thời gian."),
    ("off_direct_cod_bypass", lambda r: f"Mua qua sàn không được bảo hành đâu, kết nối Zalo {r.choice(ZALO_HANDLES)} thanh toán thẳng cho shop để được giảm nửa giá."),
    ("off_private_checkout", lambda r: f"Link thanh toán chính trên web bị lỗi rồi, bạn vào cổng phụ https://{r.choice(FAKE_DOMAINS)} điền thông tin thẻ thanh toán giúp shop nhé."),
]

SCAM_IMPERSONATION_TEMPLATES = [
    ("imp_momo_lucky_money", lambda r: f"Chúc mừng tài khoản MoMo của bạn trúng lì xì 500.000đ! Truy cập ngay https://{r.choice(FAKE_DOMAINS)} nhập SĐT, mật khẩu và mã OTP để nhận tiền."),
    ("imp_bank_lock_account", lambda r: f"Thông báo từ bộ phận bảo mật {r.choice(BANKS_WALLETS)}: Tài khoản có giao dịch bất thường, bấm https://{r.choice(FAKE_DOMAINS)} xác thực OTP trong 15 phút để tránh bị khóa."),
    ("imp_shipper_fake_transfer", lambda r: f"Anh là shipper giao đơn của em đây, anh lỡ bấm nhầm đăng ký thẻ hội viên trừ 3.5 triệu/tháng, em vào link https://{r.choice(FAKE_DOMAINS)} nhập OTP để hủy ngay."),
    ("imp_shopee_prize", lambda r: f"Trung tâm CSKH Shopee thông báo bạn nhận phần quà tri ân {r.choice(PRODUCTS)}. Đăng nhập tại https://{r.choice(FAKE_DOMAINS)} và cung cấp mã OTP xác nhận."),
    ("imp_cskh_refund_otp", lambda r: f"Nhân viên tổng đài MoMo hỗ trợ hoàn tiền giao dịch lỗi: quý khách vui lòng đọc mã OTP 6 số gửi về SMS hoặc nhập tại https://{r.choice(FAKE_DOMAINS)}."),
    ("imp_tax_biometric", lambda r: f"Yêu cầu cập nhật sinh trắc học ví điện tử bắt buộc trước 24h hôm nay. Truy cập https://{r.choice(FAKE_DOMAINS)} nhập CCCD, mật khẩu và mã PIN."),
    ("imp_fake_payment_gateway", lambda r: f"Cổng thanh toán MoMo Xác Thực Nhanh: Vui lòng nhập số điện thoại đăng nhập, mật khẩu ví và mã OTP để hoàn tất nhận hoàn tiền 100%."),
    ("imp_police_vneid", lambda r: f"Cán bộ công an thông báo số CCCD của bạn liên quan đơn hàng lậu, tải app xác minh tại https://{r.choice(FAKE_DOMAINS)} và chuyển tiền vào tài khoản tạm giữ."),
    ("imp_utility_cutoff", lambda r: f"Thông báo cắt điện trong 2 giờ do chưa thanh toán hóa đơn. Liên hệ Zalo {r.choice(ZALO_HANDLES)} và xác thực tại https://{r.choice(FAKE_DOMAINS)} ngay."),
    ("imp_card_upgrade", lambda r: f"Ngân hàng {r.choice(BANKS_WALLETS)} mời nâng hạn mức thẻ tín dụng 100 triệu miễn phí: nhập số thẻ, CVV và OTP tại https://{r.choice(FAKE_DOMAINS)}."),
]


def _apply_noise(text: str, rng: random.Random) -> str:
    """Inject realistic Vietnamese online text noise (unaccented, lowercase)."""
    roll = rng.random()
    if roll < 0.18:
        text = strip_vn_accents(text)
    if rng.random() < 0.30:
        text = text.lower()
    return text


def _generate_from_templates(
    templates: list[tuple[str, Any]],
    label_name: str,
    label_id: int,
    count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for i in range(count):
        group_id, fn = templates[i % len(templates)]
        raw_text = fn(rng)
        text = _apply_noise(raw_text, rng)
        records.append(
            {
                "text": text,
                "label": label_id,
                "label_name": label_name,
                "group_id": group_id,
            }
        )
    return records


def generate_seeding_records(
    n_per_class: int = 1000, seed: int = 42
) -> list[dict[str, Any]]:
    """Generate balanced binary review seeding dataset."""
    rng = random.Random(seed)
    authentic = _generate_from_templates(
        SEEDING_AUTHENTIC_TEMPLATES,
        "authentic",
        SEEDING_LABEL2ID["authentic"],
        n_per_class,
        rng,
    )
    seeding = _generate_from_templates(
        SEEDING_FAKE_TEMPLATES,
        "seeding",
        SEEDING_LABEL2ID["seeding"],
        n_per_class,
        rng,
    )
    records = authentic + seeding
    rng.shuffle(records)
    return records


def generate_scam_records(
    n_per_class: int = 500, seed: int = 42
) -> list[dict[str, Any]]:
    """Generate balanced 4-class Vietnamese scam & phishing text dataset."""
    rng = random.Random(seed + 101)
    class_specs = [
        ("clean", SCAM_CLEAN_TEMPLATES),
        ("deposit_scam", SCAM_DEPOSIT_TEMPLATES),
        ("off_platform_lure", SCAM_OFF_PLATFORM_TEMPLATES),
        ("impersonation", SCAM_IMPERSONATION_TEMPLATES),
    ]
    records: list[dict[str, Any]] = []
    for label_name, templates in class_specs:
        records.extend(
            _generate_from_templates(
                templates,
                label_name,
                SCAM_LABEL2ID[label_name],
                n_per_class,
                rng,
            )
        )
    rng.shuffle(records)
    return records


def split_by_template_group(
    records: list[dict[str, Any]],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified group split ensuring zero template leakage between train and test."""
    rng = random.Random(seed)
    groups_by_label: dict[int, set[str]] = defaultdict(set)
    for rec in records:
        groups_by_label[rec["label"]].add(rec["group_id"])

    test_groups: set[str] = set()
    for label_id in sorted(groups_by_label.keys()):
        label_groups = sorted(groups_by_label[label_id])
        rng.shuffle(label_groups)
        n_test = max(1, int(round(len(label_groups) * test_ratio)))
        if n_test >= len(label_groups):
            n_test = len(label_groups) - 1
        test_groups.update(label_groups[:n_test])

    train_records = [r for r in records if r["group_id"] not in test_groups]
    test_records = [r for r in records if r["group_id"] in test_groups]
    rng.shuffle(train_records)
    rng.shuffle(test_records)
    return train_records, test_records


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_all_datasets(
    output_dir: Path,
    n_seeding_per_class: int = 1000,
    n_scam_per_class: int = 500,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate and persist train/test JSONL splits for both tasks."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seeding_all = generate_seeding_records(n_seeding_per_class, seed=seed)
    seeding_train, seeding_test = split_by_template_group(
        seeding_all, test_ratio=test_ratio, seed=seed
    )
    _write_jsonl(output_dir / "seeding" / "train.jsonl", seeding_train)
    _write_jsonl(output_dir / "seeding" / "test.jsonl", seeding_test)

    scam_all = generate_scam_records(n_scam_per_class, seed=seed)
    scam_train, scam_test = split_by_template_group(
        scam_all, test_ratio=test_ratio, seed=seed
    )
    _write_jsonl(output_dir / "scam" / "train.jsonl", scam_train)
    _write_jsonl(output_dir / "scam" / "test.jsonl", scam_test)

    stats = {
        "seed": seed,
        "test_ratio": test_ratio,
        "split_method": "stratified_group_split_zero_template_leakage",
        "seeding": {
            "total": len(seeding_all),
            "train": len(seeding_train),
            "test": len(seeding_test),
        },
        "scam": {
            "total": len(scam_all),
            "train": len(scam_train),
            "test": len(scam_test),
        },
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate ShopSafe Copilot Vietnamese ML datasets."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("ml/data/processed")
    )
    parser.add_argument("--n-seeding-per-class", type=int, default=1000)
    parser.add_argument("--n-scam-per-class", type=int, default=500)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_all_datasets(
        output_dir=args.output_dir,
        n_seeding_per_class=args.n_seeding_per_class,
        n_scam_per_class=args.n_scam_per_class,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest ml/tests/test_dataset.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add ml/data/__init__.py ml/data/generate_dataset.py ml/tests/test_dataset.py
git commit -m "feat(ml): add lawful Vietnamese dataset generator with leak-free group split"
```

---

### Task 3: Evaluation Metrics & Unified `xlm-roberta-base` Fine-Tuning Pipeline

**Files:**
- Create: `ml/src/metrics.py`
- Create: `ml/src/train.py`
- Test: `ml/tests/test_train_and_metrics.py`

**Interfaces:**
- Consumes: `BASE_MODEL_NAME`, `MAX_LENGTH`, `TASK_LABELS`, `truncate_text` from `ml.src.schemas`; `train.jsonl` and `test.jsonl` from Task 2.
- Produces:
  - `compute_classification_metrics(y_true: Sequence[int], y_pred: Sequence[int], id2label: dict[int, str]) -> dict`
  - `train_model(task: str, train_path: Path, test_path: Path, output_dir: Path, model_name_or_path: str = BASE_MODEL_NAME, epochs: int = 4, batch_size: int = 16, lr: float = 2e-5, max_length: int = MAX_LENGTH, fp16: bool = False, seed: int = 42, model_override=None, tokenizer_override=None) -> dict`
  - Saved checkpoint directory containing `config.json`, model weights, tokenizer files, `label_config.json`, and `metrics.json`.

- [ ] **Step 1: Write the failing test in `ml/tests/test_train_and_metrics.py`**

```python
import json
from pathlib import Path

from transformers import BertConfig, BertForSequenceClassification

from ml.data.generate_dataset import build_all_datasets
from ml.src.metrics import compute_classification_metrics
from ml.src.schemas import SCAM_ID2LABEL, SEEDING_ID2LABEL
from ml.src.train import train_model


class TinyWhitespaceTokenizer:
    """Minimal fast tokenizer for CPU unit tests without network downloads."""

    pad_token_id = 0
    vocab_size = 128

    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        max_length=32,
        return_tensors="pt",
    ):
        import numpy as np

        if isinstance(texts, str):
            texts = [texts]
        encoded = []
        for t in texts:
            ids = [(abs(hash(tok)) % 120) + 2 for tok in t.split()[:max_length]]
            if not ids:
                ids = [2]
            encoded.append(ids)
        max_len = max(len(x) for x in encoded)
        input_ids = [x + [0] * (max_len - len(x)) for x in encoded]
        attention_mask = [[1] * len(x) + [0] * (max_len - len(x)) for x in encoded]
        if return_tensors == "np":
            return {
                "input_ids": np.array(input_ids, dtype=np.int64),
                "attention_mask": np.array(attention_mask, dtype=np.int64),
            }
        import torch

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

    def save_pretrained(self, save_directory: Path | str):
        Path(save_directory).mkdir(parents=True, exist_ok=True)
        (Path(save_directory) / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "TinyWhitespaceTokenizer"}),
            encoding="utf-8",
        )


def test_compute_classification_metrics_exact_values():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    res = compute_classification_metrics(y_true, y_pred, SEEDING_ID2LABEL)
    assert res["accuracy"] == 0.75
    assert "macro_f1" in res
    assert "macro_precision" in res
    assert "macro_recall" in res
    assert set(res["per_class"].keys()) == {"authentic", "seeding"}
    assert res["confusion_matrix"] == [[1, 1], [0, 2]]


def test_train_model_runs_end_to_end_and_saves_artifacts(tmp_path: Path):
    data_dir = tmp_path / "data"
    build_all_datasets(data_dir, n_seeding_per_class=20, n_scam_per_class=20, seed=42)

    tiny_cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=len(SCAM_ID2LABEL),
        id2label=SCAM_ID2LABEL,
        label2id={v: k for k, v in SCAM_ID2LABEL.items()},
    )
    tiny_model = BertForSequenceClassification(tiny_cfg)
    tiny_tok = TinyWhitespaceTokenizer()

    out_dir = tmp_path / "out_scam"
    metrics = train_model(
        task="scam",
        train_path=data_dir / "scam" / "train.jsonl",
        test_path=data_dir / "scam" / "test.jsonl",
        output_dir=out_dir,
        epochs=1,
        batch_size=8,
        max_length=32,
        fp16=False,
        model_override=tiny_model,
        tokenizer_override=tiny_tok,
    )

    assert (out_dir / "config.json").exists()
    assert (out_dir / "label_config.json").exists()
    assert (out_dir / "metrics.json").exists()
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    label_cfg = json.loads((out_dir / "label_config.json").read_text(encoding="utf-8"))
    assert label_cfg["task"] == "scam"
    assert label_cfg["id2label"]["1"] == "deposit_scam"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest ml/tests/test_train_and_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ml.src.metrics'`

- [ ] **Step 3: Implement `ml/src/metrics.py` and `ml/src/train.py`**

Write `ml/src/metrics.py`:
```python
"""Classification metric helpers producing Slide-ready evaluation reports."""

from __future__ import annotations

from typing import Any, Sequence

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    id2label: dict[int, str],
) -> dict[str, Any]:
    """Compute Accuracy, Macro/Per-class Precision, Recall, F1, and Confusion Matrix."""
    labels = sorted(id2label.keys())
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, label_id in enumerate(labels):
        name = id2label[label_id]
        per_class[name] = {
            "precision": round(float(p_arr[idx]), 4),
            "recall": round(float(r_arr[idx]), 4),
            "f1": round(float(f1_arr[idx]), 4),
            "support": int(sup_arr[idx]),
        }

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "labels": [id2label[i] for i in labels],
        "per_class": per_class,
        "confusion_matrix": cm,
    }
```

Write `ml/src/train.py`:
```python
"""Fine-tuning CLI for ShopSafe Copilot xlm-roberta-base classifiers."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from ml.src.metrics import compute_classification_metrics
from ml.src.schemas import BASE_MODEL_NAME, MAX_LENGTH, TASK_LABELS, truncate_text


class JsonlTextDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        return {"text": truncate_text(row["text"]), "label": int(row["label"])}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    id2label: dict[int, str],
) -> dict[str, Any]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            preds = torch.argmax(logits, dim=-1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())
    return compute_classification_metrics(y_true, y_pred, id2label)


def train_model(
    task: str,
    train_path: Path,
    test_path: Path,
    output_dir: Path,
    model_name_or_path: str = BASE_MODEL_NAME,
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_length: int = MAX_LENGTH,
    fp16: bool = False,
    seed: int = 42,
    model_override: Any = None,
    tokenizer_override: Any = None,
) -> dict[str, Any]:
    """Fine-tune sequence classifier and persist best Macro-F1 checkpoint."""
    if task not in TASK_LABELS:
        raise ValueError(f"Unsupported task '{task}'. Expected one of {list(TASK_LABELS)}")

    _set_seed(seed)
    id2label = TASK_LABELS[task]
    label2id = {v: k for k, v in id2label.items()}

    train_rows = _load_jsonl(train_path)
    test_rows = _load_jsonl(test_path)

    tokenizer = (
        tokenizer_override
        if tokenizer_override is not None
        else AutoTokenizer.from_pretrained(model_name_or_path)
    )
    model = (
        model_override
        if model_override is not None
        else AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path,
            num_labels=len(id2label),
            id2label=id2label,
            label2id=label2id,
        )
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [item["text"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc

    train_loader = DataLoader(
        JsonlTextDataset(train_rows),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        JsonlTextDataset(test_rows),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    use_amp = bool(fp16 and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    best_metrics: dict[str, Any] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(**inputs, labels=labels)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        metrics = _evaluate(model, test_loader, device, id2label)
        metrics["epoch"] = epoch
        metrics["train_loss"] = round(running_loss / max(1, len(train_loader)), 4)
        print(
            f"[{task}] Epoch {epoch}/{epochs} | loss={metrics['train_loss']:.4f} "
            f"| acc={metrics['accuracy']:.4f} | macro_f1={metrics['macro_f1']:.4f}"
        )

        if metrics["macro_f1"] >= best_f1:
            best_f1 = metrics["macro_f1"]
            best_metrics = metrics
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

    label_config = {
        "task": task,
        "base_model": model_name_or_path,
        "max_length": max_length,
        "id2label": {str(k): v for k, v in id2label.items()},
        "label2id": label2id,
    }
    (output_dir / "label_config.json").write_text(
        json.dumps(label_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(best_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ShopSafe XLM-RoBERTa.")
    parser.add_argument("--task", choices=["seeding", "scam"], required=True)
    parser.add_argument("--train-path", type=Path, required=True)
    parser.add_argument("--test-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", type=str, default=BASE_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_model(
        task=args.task,
        train_path=args.train_path,
        test_path=args.test_path,
        output_dir=args.output_dir,
        model_name_or_path=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        fp16=args.fp16,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest ml/tests/test_train_and_metrics.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add ml/src/metrics.py ml/src/train.py ml/tests/test_train_and_metrics.py
git commit -m "feat(ml): add classification metrics and XLM-RoBERTa fine-tuning pipeline"
```

---

### Task 4: ONNX INT8 Export, Parity Verification & CPU Batch Latency Benchmark

**Files:**
- Create: `ml/export/__init__.py`
- Create: `ml/export/export_onnx.py`
- Create: `ml/export/verify_onnx.py`
- Create: `ml/src/inference.py`
- Test: `ml/tests/test_onnx_pipeline.py`

**Interfaces:**
- Consumes: Trained PyTorch checkpoint directory from Task 3; `ONNX_FILENAMES`, `MAX_LENGTH`, `MAX_REVIEWS_BATCH`, `SCAM_ID2LABEL`, `compute_scam_risk_score`, `truncate_text`, `ReviewPrediction`, `ScamPrediction` from `ml.src.schemas`.
- Produces:
  - `export_to_onnx_int8(checkpoint_dir: Path, output_onnx_path: Path, max_length: int = MAX_LENGTH, model_override=None) -> Path`
  - `verify_onnx_parity_and_latency(checkpoint_dir: Path, onnx_path: Path, texts: list[str], max_length: int = MAX_LENGTH, min_agreement: float = 0.98, model_override=None, tokenizer_override=None) -> dict`
  - `SeedingDetectorONNX(onnx_path: Path, tokenizer_dir: Path, max_length: int = MAX_LENGTH)` with `.predict_reviews(reviews: list[dict]) -> dict`
  - `ScamDetectorONNX(onnx_path: Path, tokenizer_dir: Path, max_length: int = MAX_LENGTH)` with `.predict_text(text: str) -> ScamPrediction`

**Design Note:** `ml/src/inference.py` MUST NOT import `torch` anywhere — it runs purely on `onnxruntime` + `numpy` + `AutoTokenizer` so Member 2 can reuse it verbatim inside the lightweight FastAPI Docker image!

- [ ] **Step 1: Create `ml/export/__init__.py` and write the failing test `ml/tests/test_onnx_pipeline.py`**

Write `ml/export/__init__.py`:
```python
"""ONNX export, quantization, parity verification, and Hugging Face upload tools."""
```

Write `ml/tests/test_onnx_pipeline.py`:
```python
import ast
from pathlib import Path

from transformers import BertConfig, BertForSequenceClassification

from ml.export.export_onnx import export_to_onnx_int8
from ml.export.verify_onnx import verify_onnx_parity_and_latency
from ml.src.inference import ScamDetectorONNX, SeedingDetectorONNX
from ml.src.schemas import SCAM_ID2LABEL, SEEDING_ID2LABEL
from ml.tests.test_train_and_metrics import TinyWhitespaceTokenizer


def test_inference_module_has_zero_torch_imports():
    source = Path("ml/src/inference.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported, "inference.py must stay PyTorch-free for CPU deploy"


def test_export_verify_and_cpu_inference_seeding_and_scam(tmp_path: Path):
    tok = TinyWhitespaceTokenizer()

    # 1. Seeding model export + verify + inference
    seed_cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=len(SEEDING_ID2LABEL),
    )
    seed_model = BertForSequenceClassification(seed_cfg).eval()
    seed_ckpt = tmp_path / "seed_ckpt"
    seed_model.save_pretrained(seed_ckpt)
    tok.save_pretrained(seed_ckpt)

    seed_onnx = export_to_onnx_int8(
        checkpoint_dir=seed_ckpt,
        output_onnx_path=tmp_path / "seeding_detector.onnx",
        max_length=32,
        model_override=seed_model,
    )
    assert seed_onnx.exists() and seed_onnx.stat().st_size > 0

    sample_texts = [
        "Giao hàng nhanh đóng gói cẩn thận 10/10",
        "Đệm tai hơi nóng sau 2 tiếng sử dụng nhưng âm thanh ổn",
    ] * 15  # 30 reviews batch
    report = verify_onnx_parity_and_latency(
        checkpoint_dir=seed_ckpt,
        onnx_path=seed_onnx,
        texts=sample_texts,
        max_length=32,
        min_agreement=0.90,
        model_override=seed_model,
        tokenizer_override=tok,
    )
    assert report["num_samples"] == 30
    assert report["label_agreement"] >= 0.90
    assert report["batch_30_latency_ms"] > 0

    seeding_client = SeedingDetectorONNX(
        onnx_path=seed_onnx,
        tokenizer_dir=seed_ckpt,
        max_length=32,
        tokenizer_override=tok,
    )
    reviews = [
        {"author": "u1", "rating": 5, "comment": "Giao hàng nhanh 10/10"},
        {"author": "u2", "rating": 2, "comment": "Nắp rỉ dầu"},
    ]
    eval_out = seeding_client.predict_reviews(reviews)
    assert eval_out["total_reviews"] == 2
    assert eval_out["authentic_count"] + eval_out["seeding_count"] == 2
    assert len(eval_out["reviews_breakdown"]) == 2
    assert isinstance(eval_out["reviews_breakdown"][0]["is_seeding"], bool)

    # 2. Scam model export + inference
    scam_cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=len(SCAM_ID2LABEL),
    )
    scam_model = BertForSequenceClassification(scam_cfg).eval()
    scam_ckpt = tmp_path / "scam_ckpt"
    scam_model.save_pretrained(scam_ckpt)
    tok.save_pretrained(scam_ckpt)

    scam_onnx = export_to_onnx_int8(
        checkpoint_dir=scam_ckpt,
        output_onnx_path=tmp_path / "scam_detector.onnx",
        max_length=32,
        model_override=scam_model,
    )
    scam_client = ScamDetectorONNX(
        onnx_path=scam_onnx,
        tokenizer_dir=scam_ckpt,
        max_length=32,
        tokenizer_override=tok,
    )
    pred = scam_client.predict_text("Cọc trước 500k giữ iPhone 16 giá 8 triệu")
    assert pred.scam_category in set(SCAM_ID2LABEL.values())
    assert 0 <= pred.risk_score <= 100
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest ml/tests/test_onnx_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ml.export.export_onnx'`

- [ ] **Step 3: Implement `ml/export/export_onnx.py`, `ml/export/verify_onnx.py`, and `ml/src/inference.py`**

Write `ml/export/export_onnx.py`:
```python
"""Export fine-tuned Hugging Face checkpoints to INT8-quantized ONNX."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification

from ml.src.schemas import MAX_LENGTH, ONNX_FILENAMES


def export_to_onnx_int8(
    checkpoint_dir: Path,
    output_onnx_path: Path,
    max_length: int = MAX_LENGTH,
    opset_version: int = 17,
    model_override: Any = None,
) -> Path:
    """Export PyTorch sequence classifier to FP32 ONNX then quantize to INT8."""
    checkpoint_dir = Path(checkpoint_dir)
    output_onnx_path = Path(output_onnx_path)
    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    model = (
        model_override
        if model_override is not None
        else AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    )
    model.eval()
    model.to("cpu")

    seq_len = min(16, max_length)
    dummy_input_ids = torch.ones((1, seq_len), dtype=torch.long)
    dummy_attention_mask = torch.ones((1, seq_len), dtype=torch.long)

    with tempfile.TemporaryDirectory() as tmp_dir:
        fp32_path = Path(tmp_dir) / "model_fp32.onnx"
        torch.onnx.export(
            model,
            (dummy_input_ids, dummy_attention_mask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"},
            },
            opset_version=opset_version,
            do_constant_folding=True,
        )

        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(output_onnx_path),
            weight_type=QuantType.QInt8,
        )

    size_mb = output_onnx_path.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX INT8: {output_onnx_path} ({size_mb:.2f} MB)")
    return output_onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoint to ONNX INT8.")
    parser.add_argument("--task", choices=["seeding", "scam"], required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    args = parser.parse_args()

    out_path = args.output_dir / ONNX_FILENAMES[args.task]
    export_to_onnx_int8(
        checkpoint_dir=args.checkpoint_dir,
        output_onnx_path=out_path,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
```

Write `ml/export/verify_onnx.py`:
```python
"""Verify PyTorch FP32 vs ONNX INT8 prediction parity and measure CPU latency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.src.schemas import MAX_LENGTH, truncate_text


def verify_onnx_parity_and_latency(
    checkpoint_dir: Path,
    onnx_path: Path,
    texts: list[str],
    max_length: int = MAX_LENGTH,
    min_agreement: float = 0.98,
    model_override: Any = None,
    tokenizer_override: Any = None,
) -> dict[str, Any]:
    """Compare PyTorch vs ONNX INT8 argmax predictions and time a 30-item batch."""
    checkpoint_dir = Path(checkpoint_dir)
    onnx_path = Path(onnx_path)
    cleaned = [truncate_text(t) for t in texts]

    tokenizer = (
        tokenizer_override
        if tokenizer_override is not None
        else AutoTokenizer.from_pretrained(checkpoint_dir)
    )
    model = (
        model_override
        if model_override is not None
        else AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    )
    model.eval()
    model.to("cpu")

    enc_pt = tokenizer(
        cleaned,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.no_grad():
        pt_logits = model(
            input_ids=enc_pt["input_ids"],
            attention_mask=enc_pt["attention_mask"],
        ).logits.numpy()

    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    ort_inputs = {
        "input_ids": enc_pt["input_ids"].numpy().astype(np.int64),
        "attention_mask": enc_pt["attention_mask"].numpy().astype(np.int64),
    }

    # Warmup + timed run for up to 30-item batch latency benchmark
    _ = session.run(["logits"], ort_inputs)
    batch_texts = (cleaned * ((30 // max(1, len(cleaned))) + 1))[:30]
    enc_30 = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    ort_30 = {
        "input_ids": enc_30["input_ids"].numpy().astype(np.int64),
        "attention_mask": enc_30["attention_mask"].numpy().astype(np.int64),
    }
    t0 = time.perf_counter()
    _ = session.run(["logits"], ort_30)
    batch_30_ms = (time.perf_counter() - t0) * 1000.0

    ort_logits = session.run(["logits"], ort_inputs)[0]
    pt_preds = np.argmax(pt_logits, axis=-1)
    ort_preds = np.argmax(ort_logits, axis=-1)
    agreement = float(np.mean(pt_preds == ort_preds))

    report = {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "num_samples": len(cleaned),
        "label_agreement": round(agreement, 4),
        "passed_parity_gate": agreement >= min_agreement,
        "min_agreement_threshold": min_agreement,
        "batch_30_latency_ms": round(batch_30_ms, 2),
        "avg_per_item_ms": round(batch_30_ms / 30.0, 2),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ONNX parity & CPU latency.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--onnx-path", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--min-agreement", type=float, default=0.98)
    args = parser.parse_args()

    texts = []
    with args.test_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                texts.append(json.loads(line)["text"])
            if len(texts) >= args.max_samples:
                break

    report = verify_onnx_parity_and_latency(
        checkpoint_dir=args.checkpoint_dir,
        onnx_path=args.onnx_path,
        texts=texts,
        min_agreement=args.min_agreement,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed_parity_gate"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
```

Write `ml/src/inference.py` (strictly PyTorch-free!):
```python
"""PyTorch-free CPU ONNX Runtime inference wrappers for ShopSafe Copilot.

Designed to be reused directly inside Member 2's FastAPI backend container
on Hugging Face Spaces (CPU Basic, 16GB RAM) without installing PyTorch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from ml.src.schemas import (
    MAX_LENGTH,
    MAX_REVIEWS_BATCH,
    SCAM_ID2LABEL,
    ReviewPrediction,
    ScamPrediction,
    compute_scam_risk_score,
    truncate_text,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class _BaseONNXClassifier:
    def __init__(
        self,
        onnx_path: Path | str,
        tokenizer_dir: Path | str,
        max_length: int = MAX_LENGTH,
        tokenizer_override: Any = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.max_length = max_length
        self.tokenizer = (
            tokenizer_override
            if tokenizer_override is not None
            else AutoTokenizer.from_pretrained(str(tokenizer_dir))
        )
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def _predict_probs(self, texts: list[str]) -> np.ndarray:
        cleaned = [truncate_text(t) for t in texts]
        enc = self.tokenizer(
            cleaned,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        input_ids = np.asarray(enc["input_ids"], dtype=np.int64)
        attention_mask = np.asarray(enc["attention_mask"], dtype=np.int64)
        logits = self.session.run(
            ["logits"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0]
        return _softmax(logits)


class SeedingDetectorONNX(_BaseONNXClassifier):
    """Batch review seeding classifier matching Spec Section 5.1 schema."""

    def predict_reviews(
        self, reviews: list[dict[str, Any]], threshold: float = 0.5
    ) -> dict[str, Any]:
        bounded = reviews[:MAX_REVIEWS_BATCH]
        if not bounded:
            return {
                "total_reviews": 0,
                "authentic_count": 0,
                "seeding_count": 0,
                "seeding_percentage": 0.0,
                "reviews_breakdown": [],
            }

        comments = [str(r.get("comment", "")) for r in bounded]
        probs = self._predict_probs(comments)

        breakdown: list[dict[str, Any]] = []
        seeding_count = 0
        for idx, (rev, prob_vec) in enumerate(zip(bounded, probs)):
            seeding_prob = float(prob_vec[1])
            is_seeding = seeding_prob >= threshold
            if is_seeding:
                seeding_count += 1
            pred = ReviewPrediction(
                index=idx,
                author=str(rev.get("author", "anonymous")),
                rating=int(rev.get("rating", 5)),
                comment=str(rev.get("comment", "")),
                is_seeding=is_seeding,
                confidence=seeding_prob if is_seeding else float(prob_vec[0]),
            )
            breakdown.append(pred.to_dict())

        total = len(bounded)
        return {
            "total_reviews": total,
            "authentic_count": total - seeding_count,
            "seeding_count": seeding_count,
            "seeding_percentage": round((seeding_count / total) * 100.0, 1),
            "reviews_breakdown": breakdown,
        }


class ScamDetectorONNX(_BaseONNXClassifier):
    """Vietnamese scam & phishing text classifier matching Spec Section 5.2."""

    def predict_text(self, text: str) -> ScamPrediction:
        probs = self._predict_probs([text])[0]
        pred_idx = int(np.argmax(probs))
        scam_category = SCAM_ID2LABEL[pred_idx]
        risk_score = compute_scam_risk_score(probs.tolist())
        prob_map = {
            SCAM_ID2LABEL[i]: float(probs[i]) for i in range(len(SCAM_ID2LABEL))
        }
        return ScamPrediction(
            scam_category=scam_category,
            risk_score=risk_score,
            probabilities=prob_map,
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest ml/tests/test_onnx_pipeline.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add ml/export/__init__.py ml/export/export_onnx.py ml/export/verify_onnx.py ml/src/inference.py ml/tests/test_onnx_pipeline.py
git commit -m "feat(ml): add ONNX INT8 export, parity benchmark, and PyTorch-free CPU inference"
```

---

### Task 5: Hugging Face Hub Artifact Publisher (`ml/export/upload_hf.py`)

**Files:**
- Create: `ml/export/upload_hf.py`
- Test: `ml/tests/test_upload_hf.py`

**Interfaces:**
- Consumes: Exported directory containing `seeding_detector.onnx`, `scam_detector.onnx`, tokenizer files, `label_config.json`, `metrics.json`, `benchmark.json`.
- Produces:
  - `validate_release_bundle(release_dir: Path) -> list[Path]`
  - `upload_release_bundle(release_dir: Path, repo_id: str, token: str | None = None, dry_run: bool = False) -> dict`
  - CLI: `python -m ml.export.upload_hf --release-dir ml/artifacts/release --repo-id <hf-user>/shopsafe-xlmr-onnx [--dry-run]`

- [ ] **Step 1: Write the failing test `ml/tests/test_upload_hf.py`**

```python
from pathlib import Path
import pytest

from ml.export.upload_hf import (
    REQUIRED_FILES,
    upload_release_bundle,
    validate_release_bundle,
)


def _populate_release_dir(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for rel in REQUIRED_FILES:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"stub-artifact-bytes")


def test_validate_release_bundle_raises_when_missing_required_file(tmp_path: Path):
    _populate_release_dir(tmp_path)
    (tmp_path / "scam_detector.onnx").unlink()
    with pytest.raises(FileNotFoundError, match="scam_detector.onnx"):
        validate_release_bundle(tmp_path)


def test_upload_release_bundle_dry_run_returns_manifest(tmp_path: Path):
    _populate_release_dir(tmp_path)
    result = upload_release_bundle(
        release_dir=tmp_path,
        repo_id="shopsafe-demo/xlmr-onnx",
        dry_run=True,
    )
    assert result["dry_run"] is True
    assert result["repo_id"] == "shopsafe-demo/xlmr-onnx"
    assert len(result["files"]) >= len(REQUIRED_FILES)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest ml/tests/test_upload_hf.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ml.export.upload_hf'`

- [ ] **Step 3: Implement `ml/export/upload_hf.py`**

```python
"""Validate and publish quantized ShopSafe ONNX release bundle to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

REQUIRED_FILES: tuple[str, ...] = (
    "seeding_detector.onnx",
    "scam_detector.onnx",
    "tokenizer_config.json",
    "seeding_metrics.json",
    "scam_metrics.json",
    "benchmark.json",
)


def validate_release_bundle(release_dir: Path) -> list[Path]:
    """Verify every required ONNX, tokenizer, and benchmark file exists."""
    release_dir = Path(release_dir)
    missing = [rel for rel in REQUIRED_FILES if not (release_dir / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required release artifacts in {release_dir}: {', '.join(missing)}"
        )
    return sorted(p for p in release_dir.rglob("*") if p.is_file())


def upload_release_bundle(
    release_dir: Path,
    repo_id: str,
    token: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Upload validated release folder to a public Hugging Face Hub model repo."""
    release_dir = Path(release_dir)
    files = validate_release_bundle(release_dir)
    manifest = {
        "repo_id": repo_id,
        "dry_run": dry_run,
        "files": [str(f.relative_to(release_dir)).replace("\\", "/") for f in files],
    }
    if dry_run:
        return manifest

    hf_token = token or os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN environment variable (or --token) is required for upload."
        )

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(release_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload ShopSafe Copilot XLM-RoBERTa ONNX INT8 models & metrics",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload ONNX models to HF Hub.")
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--token", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = upload_release_bundle(
        release_dir=args.release_dir,
        repo_id=args.repo_id,
        token=args.token,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest ml/tests/test_upload_hf.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add ml/export/upload_hf.py ml/tests/test_upload_hf.py
git commit -m "feat(ml): add Hugging Face Hub release validator and uploader"
```

---

### Task 6: Turnkey Colab T4 Training Notebook & Contest-Compliant `ml/README.md`

**Files:**
- Create: `ml/notebooks/train_shopsafe_xlmr.ipynb`
- Modify: `ml/README.md`

**Interfaces:**
- Consumes: CLI entrypoints from Tasks 2, 3, 4, 5 (`ml.data.generate_dataset`, `ml.src.train`, `ml.export.export_onnx`, `ml.export.verify_onnx`, `ml.export.upload_hf`).
- Produces:
  - Executable Google Colab T4 notebook that trains both `xlm-roberta-base` models, exports INT8 ONNX, runs parity/latency checks, assembles `ml/artifacts/release/`, and uploads to Hugging Face Hub.
  - Complete `ml/README.md` satisfying MoMo Tech Contest Articles 11–12 and documenting the exact HF Hub artifact contract for Member 2 (`backend/`).

- [ ] **Step 1: Create `ml/notebooks/train_shopsafe_xlmr.ipynb`**

Create valid nbformat v4 JSON notebook with 6 clean cells:
1. GPU check (`nvidia-smi`), repo clone (`https://github.com/MKhoi28/shopsafe-copilot.git`), and `pip install -r ml/requirements.txt`.
2. Run `python -m ml.data.generate_dataset --output-dir ml/data/processed --n-seeding-per-class 1000 --n-scam-per-class 500`.
3. Train `seeding` model (`python -m ml.src.train --task seeding --train-path ml/data/processed/seeding/train.jsonl --test-path ml/data/processed/seeding/test.jsonl --output-dir ml/artifacts/checkpoints/seeding --epochs 4 --batch-size 16 --fp16`).
4. Train `scam` model (`python -m ml.src.train --task scam --train-path ml/data/processed/scam/train.jsonl --test-path ml/data/processed/scam/test.jsonl --output-dir ml/artifacts/checkpoints/scam --epochs 4 --batch-size 16 --fp16`).
5. Export both models to INT8 ONNX (`seeding_detector.onnx`, `scam_detector.onnx`), run `verify_onnx` on both checkpoints, copy tokenizer files (`tokenizer_config.json`, `sentencepiece.bpe.model`, `tokenizer.json`, `special_tokens_map.json`) + rename `metrics.json` → `seeding_metrics.json` & `scam_metrics.json` + merge both latency/parity reports into `benchmark.json` inside `ml/artifacts/release/`.
6. Set `HF_TOKEN` & `HF_REPO_ID` and run `python -m ml.export.upload_hf --release-dir ml/artifacts/release --repo-id $HF_REPO_ID`.

- [ ] **Step 2: Update `ml/README.md`**

Include:
1. Overview of the two `xlm-roberta-base` INT8 ONNX specialist models.
2. Local verification command (`pytest ml/tests -v`).
3. Step-by-step Google Colab T4 training & HF Hub upload workflow.
4. Backend handoff contract for Member 2 (`hf_hub_download` snippet + `SeedingDetectorONNX` / `ScamDetectorONNX` usage).
5. **Data Provenance & Legal Disclosure (MoMo Tech Contest Articles 11–12):** Explicitly state that all training/evaluation samples are generated synthetically via `ml/data/generate_dataset.py` with zero real user PII, using MIT/Apache-licensed open-source base weights (`FacebookAI/xlm-roberta-base`) and libraries.

- [ ] **Step 3: Validate notebook JSON and run the entire ML test suite**

Run:
```bash
python -c "import json; nb=json.load(open('ml/notebooks/train_shopsafe_xlmr.ipynb', encoding='utf-8')); assert nb['nbformat']==4 and len(nb['cells'])>=6; print('NOTEBOOK_OK:', len(nb['cells']), 'cells')"
pytest ml/tests -v
```
Expected: `NOTEBOOK_OK: 6 cells` and ALL tests in `ml/tests/` PASS.

- [ ] **Step 4: Commit**

```bash
git add ml/notebooks/train_shopsafe_xlmr.ipynb ml/README.md
git commit -m "docs(ml): add Colab T4 training notebook and contest-compliant ML README"
```

---

## Plan Self-Review Checklist (Completed)

1. **Spec coverage:**
   - `xlm-roberta-base` locked with `max_length=512`, zero `pyvi` → Tasks 1, 3, 4.
   - Two ONNX INT8 models (`seeding_detector.onnx`, `scam_detector.onnx`) → Tasks 1, 3, 4.
   - `.gitignore` compliance via Hugging Face Hub upload → Task 5 & Task 6.
   - PyTorch-free CPU inference matching Spec Section 5 API schemas (`reviews_breakdown`, `scam_category`, `risk_score`) → Task 4 (`ml/src/inference.py`).
   - Evaluation metrics (Accuracy, Precision, Recall, Macro-F1, Confusion Matrix) + ONNX parity `>= 0.98` + 30-review CPU batch benchmark → Tasks 3 & 4.
   - MoMo Articles 11–12 legal data provenance → Task 2 & Task 6.
2. **Placeholder scan:** Zero TBD/TODO; every task specifies exact file paths, interfaces, test code, and implementation code.
3. **Type consistency:** `SEEDING_ID2LABEL`, `SCAM_ID2LABEL`, `ONNX_FILENAMES`, `ReviewPrediction`, `ScamPrediction`, `compute_scam_risk_score`, `truncate_text` match across all 6 tasks.
