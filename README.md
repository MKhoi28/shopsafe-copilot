# ShopSafe Copilot

> **MoMo Tech Contest 2026** — *Imagine the Future Workspace (Human Centered. AI Powered)*
> **Tracks:** Topic 1 (AI Assistants — Shopping Assistant) + Topic 3 (Anti-Fraud)

**ShopSafe Copilot** is an in-browser AI shopping co-pilot and real-time anti-fraud shield for Vietnamese e-commerce and digital payments. It filters fake/seeding reviews, summarizes honest buyer feedback, drafts proactive verification or deposit-refusal messages on the user's behalf, and activates a **Soft Shield** overlay on phishing payment pages before money or OTPs are stolen.

---

## 1. Live Links & Resources

- **Web Live Sandbox (Primary Judging Link):** `<TODO: Paste Vercel URL before submission>`
- **Backend API (Azure VM B2s — Docker Compose + Caddy HTTPS, 4GB RAM):** `<TODO: Paste Azure DuckDNS HTTPS URL before submission>`
- **Published ONNX Models (Public Hugging Face Hub):** [`dfuc1302/shopsafe-copilot-xlmr-onnx`](https://huggingface.co/dfuc1302/shopsafe-copilot-xlmr-onnx)
- **System Design Specification:** [`docs/superpowers/specs/2026-11-28-shopsafe-copilot-design.md`](docs/superpowers/specs/2026-11-28-shopsafe-copilot-design.md)
- **Dataset Deep Research Report:** [`docs/02-research/2026-11-28-vietnamese-datasets-research.md`](docs/02-research/2026-11-28-vietnamese-datasets-research.md)

---

## 2. Two-Tier Open-Source AI Architecture

1. **Tier 1 — Fine-Tuned `xlm-roberta-base` Specialist Models (CPU-Only ONNX Runtime, Zero PyTorch at Runtime):**
   - **`seeding_detector.onnx`** (`510.51 MB`, Selective Embedding-Only `QUInt8`): Binary fake/seeding review detector — **91.67% Accuracy · 0.8931 Macro-F1** on **3,974 real UIT-ViSpamReviews**, **100.0% PyTorch parity**, **33.5 ms/review** on CPU.
   - **`scam_detector.onnx`** (`510.52 MB`, Selective Embedding-Only `QUInt8`): 4-class Vietnamese scam & phishing detector (`clean`, `deposit_scam`, `off_platform_lure`, `impersonation`) — **98.31% Accuracy · 0.9869 Macro-F1 · 99.14% overall scam recall**, **100.0% PyTorch parity**, **28.9 ms/text** on CPU.
2. **Tier 2 — Deterministic Security Engine + Open-Source LLM Agent:**
   - Heuristic domain typosquatting detector, DOM OTP/password form inspector, and price anomaly detector (`>60%` below market reference).
   - Open-weights LLM (**`openai/gpt-oss-120b`**, Apache-2.0 via Groq Free Tier) synthesizes plain-Vietnamese explanations, unbiased pros/cons from authentic reviews only, and 1-click reply scripts — with automatic deterministic fallback (`llm_fallback: true`) guaranteeing **zero HTTP 500 errors**.

---

## 3. Repository Structure

```text
shopsafe-copilot/
├── ml/          # [Member 1] Hybrid dataset builder, XLM-R fine-tuning, ONNX export & PyTorch-free inference
├── backend/     # [Member 2] FastAPI service (ONNX Tier 1 + Security Engine + Open LLM Agent)
├── web/         # [Member 3] Next.js 14 Web Live Sandbox (4 scenarios + custom playground) & Side Panel UI
├── extension/   # [Member 3] Chrome Extension (Manifest V3 Side Panel + Content Script Soft Shield)
└── docs/        # Architecture spec, dataset research, verified demo payloads, charts, slide blueprint & guides
```

---

## 4. Quickstart (Local Run Instructions)

### A. Machine Learning (`ml/`)
```bash
pip install -r ml/requirements.txt
# Run all 31 offline unit & ONNX pipeline tests (CPU)
python -m pytest ml/tests -v

# Rebuild hybrid real + synthetic datasets (saved to gitignored ml/data/processed/)
python -m ml.data.prepare_hybrid_dataset --output-dir ml/data/processed --allow-synthetic-fallback
```
See [`ml/README.md`](ml/README.md) for GPU fine-tuning, ONNX export, and Member 2 `snapshot_download` integration instructions.

### B. Backend API (`backend/`)
> *Section to be finalized by Member 2 once `backend/` is merged.*
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### C. Web Live Sandbox (`web/`) & Chrome Extension (`extension/`)
> *Section to be finalized by Member 3 once `web/` and `extension/` are merged.*
```bash
cd web
npm install
npm run dev
```
For Chrome Extension: open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select `extension/`.

---

## 5. Data Provenance, Open-Source Libraries & AI Tools Disclosure (MoMo Tech Contest Articles 11–12)

### A. Datasets & Legal Basis (Zero Real User PII)
1. **UIT-ViSpamReviews / ViSpamDetection v2** (Son T. Luu et al., UIT VNU-HCM; `arXiv:2207.14636`, `arXiv:2405.13292`)
   - **Source & License:** `sonlam1102/vispamdetection2` (**MIT License**) / ungated mirror `visolex/ViSpamReviews` (`19,870` real Vietnamese e-commerce reviews).
   - **Usage:** `15,896` train/dev rows for `seeding_detector.onnx` training; `3,974` official test rows preserved untouched for evaluation.
2. **Quality-Assured Vietnamese SMS Phishing Dataset (Official Release, Aug 2026)** (Tran Nguyen Thai Tuan & Le Hoang Khang)
   - **Source & License:** `trannguyenthaituan/vietnamese_sms_dataset` (**CC-BY-4.0 License**).
   - **Privacy & Usage:** `2,991` real Vietnamese SMS messages collected with donor consent and **100% PII-anonymized** (`[PHONE]`, `[BANK_ACC]`, `[MONEY]`). Mapped to `clean` and filtered financial `impersonation`.
3. **Controlled Synthetic Augmentation (`ml/data/generate_dataset.py`)**
   - **Basis:** Original team-authored generator with **zero real PII** (all phones, bank accounts, and URLs are synthetic masked placeholders) filling open-data gaps for `deposit_scam`, `off_platform_lure`, and modern SPAM-1 seeding, strictly split by `split_by_template_group` to prevent leakage.
4. **ChongLuaDao Phishing Blocklist (Optional Security Engine Feed)**
   - **Source & License:** `elliotwutingfeng/ChongLuaDao-Phishing-Blocklist` (**BSD-3-Clause License**).

### B. Pre-Existing Open-Source Models & Libraries
- **Base Weights:** `FacebookAI/xlm-roberta-base` (**MIT License**); hosted open-weights LLM inference (`openai/gpt-oss-120b`, **Apache-2.0 License**, via Groq).
- **ML & Backend Libraries:** `transformers`, `huggingface_hub`, `sentencepiece`, `onnx` (**Apache-2.0**); `onnxruntime`, `pytest`, `fastapi`, `pydantic` (**MIT**); `torch`, `numpy`, `scikit-learn`, `matplotlib` (**BSD-3-Clause**).
- **Frontend Libraries:** Next.js, React, Tailwind CSS (**MIT**).

### C. AI Coding & Productivity Tools Used
- Antigravity AI coding assistant (used for architecture brainstorming, TDD scaffolding, test verification, and documentation review; all code, model training, ONNX quantization tuning, and evaluation results were verified and owned by the team).
