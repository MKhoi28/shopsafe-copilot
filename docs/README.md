# ShopSafe Copilot — Documentation (`docs/`)

Central index of system architecture, dataset research, verified ML/API fixtures, and evaluation charts for **ShopSafe Copilot** (*MoMo Tech Contest 2026 — Topic 1: AI Shopping Assistant + Topic 3: Anti-Fraud*).

---

## Core Documents

| Document | Purpose |
| :--- | :--- |
| [System Design Specification](superpowers/specs/2026-11-28-shopsafe-copilot-design.md) | End-to-end architecture, API contracts (`POST /api/analyze-page`, `POST /api/analyze-text`, `GET /health`), fusion rules, and security boundaries. |
| [Vietnamese Datasets Research Report](02-research/2026-11-28-vietnamese-datasets-research.md) | Provenance, licensing (`MIT`, `CC-BY-4.0`), PII compliance (MoMo Articles 11–12), and hybrid real + synthetic dataset design. |
| [ML Implementation Plan](superpowers/plans/2026-11-28-ml-pipeline.md) | Step-by-step TDD engineering plan for training, ONNX quantization, verification, and Hugging Face Hub publishing. |
| [Verified Demo Scenarios JSON](demo-scenarios-verified.json) | Canonical 4 demo scenarios verified directly against the published ONNX models (`dfuc1302/shopsafe-copilot-xlmr-onnx`). |

---

## Component Guides

- **Root Overview & Compliance Disclosure:** [`README.md`](../README.md)
- **ML Pipeline (`xlm-roberta-base` + ONNX):** [`ml/README.md`](../ml/README.md)
- **Backend API & Cloud Deployment:** [`backend/README.md`](../backend/README.md) · [`backend/deploy/DEPLOY.md`](../backend/deploy/DEPLOY.md)
- **Web Live Sandbox (Vercel):** [`web/README.md`](../web/README.md)
- **Chrome Extension (Manifest V3):** [`extension/README.md`](../extension/README.md)

---

## Evaluation & Benchmark Charts (`docs/assets/`, 300 DPI)

| Chart | Summary |
| :--- | :--- |
| [Seeding Confusion Matrix](assets/seeding_confusion_matrix.png) | `seeding_detector.onnx` on **3,974 real UIT-ViSpamReviews**: **91.67% Acc · 0.8931 Macro-F1**. |
| [Scam Confusion Matrix](assets/scam_confusion_matrix.png) | `scam_detector.onnx` on **944 hybrid test samples**: **98.31% Acc · 0.9869 Macro-F1 · 99.14% overall scam recall**. |
| [ONNX Quantization Benchmark](assets/onnx_quantization_benchmark.png) | FP32 (`1,062 MB`) vs. Full QInt8 (`266 MB`, `94%` parity) vs. **Selective Embedding-Only QUInt8 (`510.5 MB`, `100.0%` parity, ~29–34 ms CPU)**. |
