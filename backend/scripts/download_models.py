"""Download the ONNX models + tokenizer from Hugging Face. Used locally and in the Docker build.
Usage: python scripts/download_models.py
Env: HF_REPO_ID, MODEL_DIR"""
import os
import sys

from huggingface_hub import snapshot_download

repo_id = os.getenv("HF_REPO_ID", "dfuc1302/shopsafe-copilot-xlmr-onnx")
model_dir = os.getenv("MODEL_DIR", "models/shopsafe-xlmr-onnx")

try:
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=model_dir,
        allow_patterns=["*.onnx", "*.json", "*.model"],
    )
except Exception as exc:                      # fail the build loudly
    print(f"Model download failed: {exc}", file=sys.stderr)
    sys.exit(1)
print(f"Models ready in {path}")
