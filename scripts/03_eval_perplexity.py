import argparse
import csv
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from awq import AutoAWQForCausalLM
from datasets import load_dataset
from gptqmodel import GPTQModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate perplexity with sliding windows.")
    parser.add_argument("--model-path", required=True, help="Model folder path.")
    parser.add_argument(
        "--backend",
        choices=["gptq", "awq", "fp16"],
        default=None,
        help="Inference backend. Defaults to auto-detect from model config.",
    )
    parser.add_argument(
        "--quantized",
        action="store_true",
        help="Compatibility flag. If set, uses quantized backend (auto-detected or gptq).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["wikitext2", "c4"],
        default=["wikitext2", "c4"],
    )
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument(
        "--stride",
        type=int,
        default=2048,
        help="Sliding stride (GPTQ paper setup uses full non-overlapping windows).",
    )
    return parser.parse_args()


def parse_bits_from_model_path(model_path: str, quantized: bool) -> str:
    if not quantized:
        return "fp16"
    match = re.search(r"(\d)bit", model_path.lower())
    if match:
        return match.group(1)
    return "unknown"


def detect_backend(model_path: Path) -> str:
    config_path = model_path / "config.json"
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            qcfg = config.get("quantization_config", {})
            quant_method = str(qcfg.get("quant_method", "")).lower()
            if "awq" in quant_method:
                return "awq"
            if "gptq" in quant_method:
                return "gptq"
        except (json.JSONDecodeError, OSError):
            pass

    lower = model_path.name.lower()
    if "awq" in lower:
        return "awq"
    if "gptq" in lower:
        return "gptq"
    return "fp16"


def resolve_backend(args: argparse.Namespace, model_path: Path) -> str:
    if args.backend is not None:
        return args.backend
    detected = detect_backend(model_path)
    if args.quantized and detected == "fp16":
        return "gptq"
    return detected


def load_eval_text(dataset_name: str) -> str:
    if dataset_name == "wikitext2":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        texts = [t for t in ds["text"] if isinstance(t, str) and t.strip()]
        return "\n\n".join(texts)

    if dataset_name == "c4":
        ds = load_dataset("allenai/c4", "en", split="validation")
        texts = []
        for i, row in enumerate(ds):
            if i >= 256:
                break
            text = row.get("text", "")
            if isinstance(text, str) and text.strip():
                texts.append(text)
        return "\n\n".join(texts)

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def resolve_forward_model(model_obj):
    return model_obj.model if hasattr(model_obj, "model") else model_obj


def compute_perplexity(
    forward_model,
    tokenizer,
    full_text: str,
    seq_len: int,
    stride: int,
    device: str,
) -> float:
    encodings = tokenizer(full_text, return_tensors="pt")
    input_ids_all = encodings["input_ids"]
    total_tokens = input_ids_all.size(1)
    if total_tokens < 2:
        raise RuntimeError("Tokenized evaluation corpus is too short for perplexity calculation.")

    nll_sum = torch.tensor(0.0, device=device)
    n_tokens = 0
    prev_end = 0

    with torch.no_grad():
        for begin in range(0, total_tokens, stride):
            end = min(begin + seq_len, total_tokens)
            target_len = end - prev_end
            if target_len <= 0:
                break

            input_ids = input_ids_all[:, begin:end].to(device)
            labels = input_ids.clone()
            labels[:, :-target_len] = -100

            outputs = forward_model(input_ids=input_ids, labels=labels)
            neg_log_likelihood = outputs.loss * target_len
            nll_sum += neg_log_likelihood
            n_tokens += target_len

            prev_end = end
            if end == total_tokens:
                break

    if n_tokens == 0:
        raise RuntimeError("No tokens were evaluated. Check seq_len/stride configuration.")

    avg_nll = nll_sum / n_tokens
    ppl = torch.exp(avg_nll).item()
    if not math.isfinite(ppl):
        raise RuntimeError("Perplexity is non-finite.")
    return ppl


def append_result_csv(row: Dict[str, str], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_path",
        "quantized",
        "bits",
        "dataset",
        "seq_len",
        "perplexity",
        "eval_time_seconds",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def print_results_table(rows: List[Dict[str, str]]) -> None:
    display_fields = ["dataset", "perplexity", "eval_time_seconds", "bits", "quantized"]
    widths = {
        field: max(len(field), max(len(str(r[field])) for r in rows))
        for field in display_fields
    }
    line = "+-" + "-+-".join("-" * widths[f] for f in display_fields) + "-+"

    print("\nPerplexity Results")
    print(line)
    print(
        "| "
        + " | ".join(field.ljust(widths[field]) for field in display_fields)
        + " |"
    )
    print(line)
    for row in rows:
        print("| " + " | ".join(str(row[f]).ljust(widths[f]) for f in display_fields) + " |")
    print(line)


def main() -> int:
    args = parse_args()
    device = get_device()
    model_path = Path(args.model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)
    backend = resolve_backend(args, model_path)
    is_quantized = backend in {"gptq", "awq"}
    print(f"Using backend: {backend}")

    if backend == "gptq":
        model_obj = GPTQModel.load(str(model_path))
    elif backend == "awq":
        model_obj = AutoAWQForCausalLM.from_quantized(
            str(model_path),
            fuse_layers=False,
            safetensors=True,
        )
    elif backend == "fp16":
        model_obj = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    forward_model = resolve_forward_model(model_obj)
    forward_model.to(device)
    forward_model.eval()

    bits = parse_bits_from_model_path(str(model_path), is_quantized)
    csv_path = PROJECT_ROOT / "results" / "perplexity_results.csv"
    output_rows: List[Dict[str, str]] = []

    for dataset_name in args.datasets:
        print(f"Evaluating dataset: {dataset_name}")
        text = load_eval_text(dataset_name)
        start = time.perf_counter()
        ppl = compute_perplexity(
            forward_model=forward_model,
            tokenizer=tokenizer,
            full_text=text,
            seq_len=args.seq_len,
            stride=args.stride,
            device=device,
        )
        elapsed = time.perf_counter() - start

        row = {
            "model_path": str(model_path),
            "quantized": str(bool(is_quantized)),
            "bits": bits,
            "dataset": dataset_name,
            "seq_len": str(args.seq_len),
            "perplexity": f"{ppl:.6f}",
            "eval_time_seconds": f"{elapsed:.3f}",
        }
        append_result_csv(row, csv_path)
        output_rows.append(row)

    print_results_table(output_rows)
    print(f"Appended results to: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

