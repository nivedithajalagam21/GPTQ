import argparse
import csv
import json
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from awq import AutoAWQForCausalLM
from gptqmodel import GPTQModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import format_size_gb, get_device

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark model generation speed on GPU.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--backend",
        choices=["gptq", "awq", "fp16"],
        default=None,
        help="Inference backend. Defaults to auto-detect from model config.",
    )
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-warmup", type=int, default=3)
    parser.add_argument("--n-runs", type=int, default=10)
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


def resolve_forward_model(model_obj):
    return model_obj.model if hasattr(model_obj, "model") else model_obj


def append_result_csv(row: Dict[str, str], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_path",
        "quantized",
        "bits",
        "prompt_len",
        "gen_len",
        "batch_size",
        "mean_time_s",
        "std_time_s",
        "tokens_per_sec",
        "ttft_ms",
        "peak_vram_gb",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def print_summary(row: Dict[str, str]) -> None:
    fields = [
        "model_path",
        "quantized",
        "bits",
        "prompt_len",
        "gen_len",
        "batch_size",
        "mean_time_s",
        "std_time_s",
        "tokens_per_sec",
        "ttft_ms",
        "peak_vram_gb",
    ]
    width_key = max(len(k) for k in fields)
    width_val = max(len(str(row[k])) for k in fields)
    line = f"+-{'-' * width_key}-+-{'-' * width_val}-+"
    print("\nSpeed Benchmark Summary")
    print(line)
    for key in fields:
        print(f"| {key.ljust(width_key)} | {str(row[key]).ljust(width_val)} |")
    print(line)


def main() -> int:
    args = parse_args()
    device = get_device()
    model_path = Path(args.model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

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

    model = resolve_forward_model(model_obj)
    model.to(device)
    model.eval()

    vocab_size = int(model.config.vocab_size)
    if vocab_size <= 1:
        raise RuntimeError("Invalid vocabulary size in model config.")

    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(args.batch_size, args.prompt_len),
        device=device,
        dtype=torch.long,
    )
    attention_mask = torch.ones_like(input_ids, device=device)

    generation_times_s: List[float] = []
    peak_vram_bytes = 0

    total_runs = args.n_warmup + args.n_runs
    with torch.no_grad():
        for run_idx in range(total_runs):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            start_event.record()
            _ = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                max_new_tokens=args.gen_len,
                min_new_tokens=args.gen_len,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
            end_event.record()
            torch.cuda.synchronize()

            elapsed_ms = start_event.elapsed_time(end_event)
            run_peak = int(torch.cuda.max_memory_allocated())
            if run_peak > peak_vram_bytes:
                peak_vram_bytes = run_peak

            if run_idx >= args.n_warmup:
                generation_times_s.append(elapsed_ms / 1000.0)

        # TTFT approximation using one prompt-only forward pass.
        torch.cuda.synchronize()
        ttft_start = torch.cuda.Event(enable_timing=True)
        ttft_end = torch.cuda.Event(enable_timing=True)
        ttft_start.record()
        _ = model(input_ids=input_ids, attention_mask=attention_mask)
        ttft_end.record()
        torch.cuda.synchronize()
        ttft_ms = ttft_start.elapsed_time(ttft_end)

    if len(generation_times_s) != args.n_runs:
        raise RuntimeError(
            f"Expected {args.n_runs} timed runs, got {len(generation_times_s)}."
        )

    mean_time_s = statistics.mean(generation_times_s)
    std_time_s = statistics.stdev(generation_times_s) if len(generation_times_s) > 1 else 0.0
    tokens_per_sec = (args.gen_len * args.batch_size) / mean_time_s

    bits = parse_bits_from_model_path(str(model_path), is_quantized)
    row = {
        "model_path": str(model_path),
        "quantized": str(bool(is_quantized)),
        "bits": bits,
        "prompt_len": str(args.prompt_len),
        "gen_len": str(args.gen_len),
        "batch_size": str(args.batch_size),
        "mean_time_s": f"{mean_time_s:.6f}",
        "std_time_s": f"{std_time_s:.6f}",
        "tokens_per_sec": f"{tokens_per_sec:.3f}",
        "ttft_ms": f"{ttft_ms:.3f}",
        "peak_vram_gb": format_size_gb(peak_vram_bytes).replace(" GB", ""),
    }

    csv_path = PROJECT_ROOT / "results" / "speed_results.csv"
    append_result_csv(row, csv_path)
    print_summary(row)
    print(f"Appended results to: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

