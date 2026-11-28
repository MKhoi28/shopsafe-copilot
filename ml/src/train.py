"""Fine-tuning CLI for ShopSafe Copilot xlm-roberta-base classifiers."""

from __future__ import annotations

import argparse
import contextlib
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
    """Map-style dataset wrapping JSONL classification rows with safe text truncation."""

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
        raise ValueError(
            f"Unsupported task '{task}'. Expected one of {list(TASK_LABELS)}"
        )
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")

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
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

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
            autocast_ctx = (
                torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()
            )
            with autocast_ctx:
                outputs = model(**inputs, labels=labels)
                loss = outputs.loss
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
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
    """CLI entrypoint for fine-tuning ShopSafe Copilot XLM-RoBERTa classifiers."""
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
