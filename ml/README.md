# ShopSafe Copilot — Machine Learning Pipeline (`ml/`)

Vietnamese e-commerce trust & safety NLP models built for **ShopSafe Copilot**, fine-tuned from [`xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base) and quantized to **INT8 ONNX** for fast, PyTorch-free CPU inference in production (`backend/`).

---

## 1. Specialist Models Overview

Both models share the locked `xlm-roberta-base` SentencePiece tokenizer (`AutoTokenizer`, `max_length=512`, `MAX_TEXT_CHARS=4000`, `MAX_REVIEWS_BATCH=50`) with **zero external Vietnamese word-segmentation dependencies** (no `pyvi` or `underthesea`).

| Model Artifact | Task | Label Mapping (`ml/src/schemas.py`) | Output Contract |
| :--- | :--- | :--- | :--- |
| `seeding_detector.onnx` | Binary fake/seeding review detection | `0: authentic`, `1: seeding` | Batch review verdict (`total_reviews`, `authentic_count`, `seeding_count`, `seeding_percentage`, `reviews_breakdown`) |
| `scam_detector.onnx` | 4-class Vietnamese scam & phishing text detection | `0: clean`, `1: deposit_scam`, `2: off_platform_lure`, `3: impersonation` | `ScamPrediction` (`scam_category`, `risk_score = round((1 - P(clean)) * 100)`, `probabilities`) |

### Directory Structure

```text
ml/
├── data/
│   ├── generate_dataset.py       # Lawful synthetic Vietnamese dataset generator (group-split, zero PII)
│   └── prepare_hybrid_dataset.py # Hybrid builder: real UIT-ViSpamReviews + VN SMS Phishing (CC-BY-4.0) + synthetic
├── export/
│   ├── export_onnx.py            # FP32 ONNX -> INT8 dynamic quantization (QuantType.QInt8)
│   ├── verify_onnx.py            # PyTorch FP32 vs ONNX INT8 parity (>= 0.98) & 30-item CPU latency check
│   └── upload_hf.py              # Release bundle validator & Hugging Face Hub uploader
├── notebooks/
│   └── train_shopsafe_xlmr.ipynb # Turnkey 6-cell Google Colab T4 training & release notebook
├── src/
│   ├── schemas.py                # Locked constants, label maps, truncation & API output dataclasses
│   ├── metrics.py                # Accuracy, Macro-F1, per-class F1, confusion matrix
│   ├── train.py                  # XLM-RoBERTa fine-tuning CLI (--fp16, cosine warmup, best Macro-F1)
│   └── inference.py              # PyTorch-free CPU inference wrappers (SeedingDetectorONNX, ScamDetectorONNX)
├── tests/                        # CPU unit & integration tests (pytest)
└── requirements.txt
```

> **Note:** Model weights and downloaded/generated data (`*.pt`, `*.pth`, `*.onnx`, `*.safetensors`, `ml/artifacts/`, `ml/data/raw/`, `ml/data/processed/`) are excluded from Git via `.gitignore` and distributed exclusively through Hugging Face Hub.

---

## 2. Local Verification (`pytest`)

All ML modules are covered by CPU-friendly unit and integration tests using lightweight fixtures so contributors can verify the entire pipeline locally without a GPU:

```bash
pip install -r ml/requirements.txt
python -m pytest ml/tests -v
```

---

## 3. Google Colab T4 Training & Hugging Face Hub Workflow

Use [`ml/notebooks/train_shopsafe_xlmr.ipynb`](notebooks/train_shopsafe_xlmr.ipynb) on a **Google Colab T4 GPU** runtime (`Runtime -> Change runtime type -> T4 GPU`), or run the equivalent 6 steps:

1. **Environment Setup & GPU Check**
   ```bash
   nvidia-smi
   git clone https://github.com/MKhoi28/shopsafe-copilot.git
   cd shopsafe-copilot
   pip install -q -r ml/requirements.txt
   ```

2. **Build Hybrid Real + Targeted Synthetic Datasets**
   ```bash
   python -m ml.data.prepare_hybrid_dataset \
     --output-dir ml/data/processed \
     --allow-synthetic-fallback
   ```
   *(Produces `17,256` train / `3,974` pure real UIT-ViSpamReviews test rows for `seeding`, and `3,803` train / `944` test rows across all 4 classes for `scam`.)*

3. **Fine-Tune `seeding` Classifier**
   ```bash
   python -m ml.src.train \
     --task seeding \
     --train-path ml/data/processed/seeding/train.jsonl \
     --test-path ml/data/processed/seeding/test.jsonl \
     --output-dir ml/artifacts/checkpoints/seeding \
     --epochs 3 \
     --batch-size 16 \
     --fp16
   ```

4. **Fine-Tune `scam` Classifier**
   ```bash
   python -m ml.src.train \
     --task scam \
     --train-path ml/data/processed/scam/train.jsonl \
     --test-path ml/data/processed/scam/test.jsonl \
     --output-dir ml/artifacts/checkpoints/scam \
     --epochs 4 \
     --batch-size 16 \
     --fp16
   ```

5. **Export INT8 ONNX, Verify Parity (`>= 0.98`), and Assemble `ml/artifacts/release/`**
   ```bash
   python -m ml.export.export_onnx --task seeding --checkpoint-dir ml/artifacts/checkpoints/seeding --output-dir ml/artifacts/release
   python -m ml.export.export_onnx --task scam --checkpoint-dir ml/artifacts/checkpoints/scam --output-dir ml/artifacts/release

   python -m ml.export.verify_onnx --checkpoint-dir ml/artifacts/checkpoints/seeding --onnx-path ml/artifacts/release/seeding_detector.onnx --test-jsonl ml/data/processed/seeding/test.jsonl --output-json ml/artifacts/checkpoints/seeding/verify_report.json --min-agreement 0.98
   python -m ml.export.verify_onnx --checkpoint-dir ml/artifacts/checkpoints/scam --onnx-path ml/artifacts/release/scam_detector.onnx --test-jsonl ml/data/processed/scam/test.jsonl --output-json ml/artifacts/checkpoints/scam/verify_report.json --min-agreement 0.98
   ```
   Copy tokenizer assets (`tokenizer_config.json`, `sentencepiece.bpe.model`, `tokenizer.json`, `special_tokens_map.json`) from the checkpoint, copy `metrics.json` to `seeding_metrics.json` & `scam_metrics.json`, and merge both verification reports into `benchmark.json` inside `ml/artifacts/release/`.

6. **Upload Release Bundle to Hugging Face Hub**
   ```bash
   export HF_TOKEN="hf_..."
   export HF_REPO_ID="dfuc1302/shopsafe-copilot-xlmr-onnx"
   python -m ml.export.upload_hf --release-dir ml/artifacts/release --repo-id "$HF_REPO_ID"
   ```

---

## 4. Backend Handoff Contract (Member 2 — `backend/`)

`ml/src/inference.py` is **100% PyTorch-free** (`onnxruntime` + `numpy` + `transformers` tokenizer only) so `backend/` can run inside a lightweight CPU-only container (e.g., Google Cloud `e2-standard-2`, 8 GB RAM, `--workers 1`).

### Required Release Files on Hugging Face Hub

Validated by `ml/export/upload_hf.py` (`REQUIRED_FILES`) plus SentencePiece tokenizer artifacts for offline `AutoTokenizer.from_pretrained`:
- `seeding_detector.onnx`
- `scam_detector.onnx`
- `tokenizer_config.json`
- `sentencepiece.bpe.model`
- `tokenizer.json`
- `special_tokens_map.json` *(optional, emitted depending on `transformers` version)*
- `seeding_metrics.json`
- `scam_metrics.json`
- `benchmark.json`

### Download & Inference Snippet for `backend/`

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from ml.src.inference import ScamDetectorONNX, SeedingDetectorONNX

HF_REPO_ID = "dfuc1302/shopsafe-copilot-xlmr-onnx"
MODEL_DIR = Path("models/shopsafe-xlmr-onnx")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

snapshot_download(
    repo_id=HF_REPO_ID,
    local_dir=str(MODEL_DIR),
    allow_patterns=["*.onnx", "*.json", "*.model"],
)

seeding_detector = SeedingDetectorONNX(
    onnx_path=MODEL_DIR / "seeding_detector.onnx",
    tokenizer_dir=MODEL_DIR,
)
scam_detector = ScamDetectorONNX(
    onnx_path=MODEL_DIR / "scam_detector.onnx",
    tokenizer_dir=MODEL_DIR,
)

# 1. Batch review seeding classification (bounded to MAX_REVIEWS_BATCH=50)
seeding_result = seeding_detector.predict_reviews(
    [
        {"author": "minh_anh", "rating": 5, "comment": "Hàng okela lắm lun cho shop 5 sao lấy xu ạ"},
        {"author": "quoc_bao", "rating": 4, "comment": "Pin thực tế khoảng 26 tiếng, đệm tai hơi nóng nhẹ."},
    ]
)

# 2. Listing / chat scam classification (bounded to MAX_TEXT_CHARS=4000)
scam_result = scam_detector.predict_text(
    "Bạn kết bạn Zalo 0912xxx889 rồi chuyển cọc 300k giữ hàng nhé."
).to_dict()
```

---

## 5. Data Provenance & Legal Disclosure (MoMo Tech Contest Articles 11–12)

In full compliance with **MoMo Tech Contest Rules (Articles 11–12 — Data Lawfulness, Privacy, and Open-Source Licensing)**, ShopSafe Copilot uses a **Hybrid Real Open Data + Targeted Synthetic Augmentation** strategy built by [`ml/data/prepare_hybrid_dataset.py`](data/prepare_hybrid_dataset.py):

1. **Public Open-License Real Vietnamese Datasets (Zero Raw PII):**
   - **UIT-ViSpamReviews / ViSpamDetection v2** (Son T. Luu et al., University of Information Technology, VNU-HCM; papers `arXiv:2207.14636` & `arXiv:2405.13292`):
     - Official HF repo: `sonlam1102/vispamdetection2` (**MIT License**); ungated CSV mirror used for frictionless reproduction: `visolex/ViSpamReviews` (`19,870` real Vietnamese e-commerce reviews).
     - Scope: Official `train` + `dev` (`15,896` rows) form the core training set for `seeding_detector.onnx`; official `test` (`3,974` real reviews) is preserved untouched as the primary evaluation benchmark.
   - **Quality-Assured Vietnamese SMS Phishing Dataset (Official Release, Aug 2026)** (Tran Nguyen Thai Tuan & Le Hoang Khang):
     - Official HF repo: `trannguyenthaituan/vietnamese_sms_dataset` (**CC-BY-4.0 License**).
     - Privacy & Scope: `2,991` real Vietnamese SMS messages (`2,394 train` + `597 test`) collected with donor consent and **100% PII-anonymized** (`[PHONE]`, `[BANK_ACC]`, `[MONEY]`, `[NUMBER]`, `[DATE]`, `[TIME]`). Clean HAM messages augment `clean`, and filtered financial/account/link phishing messages augment `impersonation` (251 non-financial spam messages are excluded).

2. **Targeted Synthetic Augmentation (Gap Filling & Zero PII):**
   - Because no open-licensed Vietnamese dataset currently covers social-commerce deposit scams (`deposit_scam`) or off-platform bank-transfer lures (`off_platform_lure`), [`ml/data/generate_dataset.py`](data/generate_dataset.py) deterministically synthesizes those classes plus modern SPAM-1 repetitive seeding examples.
   - All synthetic phone numbers, accounts, and URLs are masked placeholders (`0912xxx889`, `momo-khuyenmai-tet.xyz`) with **zero real user PII**.
   - Synthetic splits strictly enforce `split_by_template_group` to guarantee **zero template leakage** between `train.jsonl` and `test.jsonl`.

3. **Open-Source Base Weights & Dependencies:**
   - **Base Model:** `FacebookAI/xlm-roberta-base` — licensed under the **MIT License**.
   - **Python Stack (`ml/requirements.txt`):**
     - `transformers`, `huggingface_hub`, `sentencepiece`, `onnx` — **Apache-2.0 License**
     - `onnxruntime`, `pytest` — **MIT License**
     - `torch`, `numpy`, `scikit-learn` — **BSD-3-Clause License**
