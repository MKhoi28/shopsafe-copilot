"""Export fine-tuned Hugging Face checkpoints to INT8-quantized ONNX."""

from __future__ import annotations

import argparse
import tempfile
import warnings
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
    quant_mode: str = "embedding_int8",
    model_override: Any = None,
) -> Path:
    """Export PyTorch sequence classifier to FP32 ONNX then quantize to INT8.

    quant_mode:
      - 'embedding_int8' (default): Quantizes the 250k-vocab Gather embedding table
        (70% of XLM-RoBERTa weights) to per-channel QUInt8 while keeping Transformer
        layers FP32 -> 2.1x smaller (~510MB) with ~100% PyTorch parity.
      - 'full_int8': Dynamic QInt8 across all ops (~266MB, slightly lower parity).
    """
    if quant_mode not in {"embedding_int8", "full_int8"}:
        raise ValueError(f"Unsupported quant_mode '{quant_mode}'")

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
        with warnings.catch_warnings():
            # Legacy TorchScript exporter is intentionally selected via dynamo=False
            # for dynamic_axes + onnxruntime.quantization.quantize_dynamic compatibility.
            warnings.filterwarnings(
                "ignore",
                category=DeprecationWarning,
                message=r".*(legacy TorchScript-based ONNX export|feature will be removed).*",
            )
            warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                message=r"Exporting aten::index operator of advanced indexing.*",
            )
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
                dynamo=False,
            )

        if quant_mode == "embedding_int8":
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(output_onnx_path),
                weight_type=QuantType.QUInt8,
                per_channel=True,
                op_types_to_quantize=["Gather"],
            )
        else:
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(output_onnx_path),
                weight_type=QuantType.QInt8,
            )

    size_mb = output_onnx_path.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX ({quant_mode}): {output_onnx_path} ({size_mb:.2f} MB)")
    return output_onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoint to ONNX INT8.")
    parser.add_argument("--task", choices=["seeding", "scam"], required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument(
        "--quant-mode",
        choices=["embedding_int8", "full_int8"],
        default="embedding_int8",
    )
    args = parser.parse_args()

    out_path = args.output_dir / ONNX_FILENAMES[args.task]
    export_to_onnx_int8(
        checkpoint_dir=args.checkpoint_dir,
        output_onnx_path=out_path,
        max_length=args.max_length,
        quant_mode=args.quant_mode,
    )


if __name__ == "__main__":
    main()
