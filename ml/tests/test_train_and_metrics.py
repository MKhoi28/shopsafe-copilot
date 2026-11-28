from __future__ import annotations

import json
from pathlib import Path

import pytest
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
    assert res["labels"] == ["authentic", "seeding"]
    assert set(res["per_class"].keys()) == {"authentic", "seeding"}
    assert res["per_class"]["authentic"]["support"] == 2
    assert res["per_class"]["seeding"]["support"] == 2
    assert res["confusion_matrix"] == [[1, 1], [0, 2]]


def test_compute_classification_metrics_zero_division_four_class():
    y_true = [0, 1, 2, 3]
    y_pred = [0, 0, 0, 0]
    res = compute_classification_metrics(y_true, y_pred, SCAM_ID2LABEL)
    assert res["accuracy"] == 0.25
    assert res["labels"] == [
        "clean",
        "deposit_scam",
        "off_platform_lure",
        "impersonation",
    ]
    assert set(res["per_class"].keys()) == set(SCAM_ID2LABEL.values())
    assert res["per_class"]["deposit_scam"]["precision"] == 0.0
    assert res["per_class"]["deposit_scam"]["f1"] == 0.0
    assert len(res["confusion_matrix"]) == 4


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
    assert (out_dir / "tokenizer_config.json").exists()
    assert (out_dir / "label_config.json").exists()
    assert (out_dir / "metrics.json").exists()
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert metrics["epoch"] == 1
    assert "train_loss" in metrics
    label_cfg = json.loads((out_dir / "label_config.json").read_text(encoding="utf-8"))
    assert label_cfg["task"] == "scam"
    assert label_cfg["id2label"]["1"] == "deposit_scam"
    saved_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics == metrics


def test_train_model_seeding_and_fp16_flag_cpu_safe(tmp_path: Path):
    data_dir = tmp_path / "data"
    build_all_datasets(data_dir, n_seeding_per_class=20, n_scam_per_class=20, seed=42)

    tiny_cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=len(SEEDING_ID2LABEL),
        id2label=SEEDING_ID2LABEL,
        label2id={v: k for k, v in SEEDING_ID2LABEL.items()},
    )
    tiny_model = BertForSequenceClassification(tiny_cfg)
    tiny_tok = TinyWhitespaceTokenizer()

    out_dir = tmp_path / "out_seeding"
    metrics = train_model(
        task="seeding",
        train_path=data_dir / "seeding" / "train.jsonl",
        test_path=data_dir / "seeding" / "test.jsonl",
        output_dir=out_dir,
        epochs=2,
        batch_size=8,
        max_length=32,
        fp16=True,  # Must safely fall back to FP32 on CPU with zero warnings
        model_override=tiny_model,
        tokenizer_override=tiny_tok,
    )

    assert (out_dir / "config.json").exists()
    assert (out_dir / "label_config.json").exists()
    assert (out_dir / "metrics.json").exists()
    assert metrics["epoch"] in {1, 2}
    label_cfg = json.loads((out_dir / "label_config.json").read_text(encoding="utf-8"))
    assert label_cfg["task"] == "seeding"
    assert label_cfg["id2label"] == {"0": "authentic", "1": "seeding"}


def test_train_model_rejects_unsupported_task(tmp_path: Path):
    with pytest.raises(ValueError, match="Unsupported task"):
        train_model(
            task="unknown_task",
            train_path=tmp_path / "train.jsonl",
            test_path=tmp_path / "test.jsonl",
            output_dir=tmp_path / "out",
        )
