import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import format_size_gb, get_device, load_calibration_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize a model with AWQ for comparison.")
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to FP16 base model directory.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where AWQ-quantized model will be saved.",
    )
    return parser.parse_args()


def folder_size_bytes(path: Path) -> int:
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total


def append_quantization_log(log_path: Path, entry: Dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    data: Any = []
    if log_path.exists():
        try:
            data = json.loads(log_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = []

    if isinstance(data, list):
        data.append(entry)
    else:
        data = [data, entry]

    log_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def quantize_awq_model(model, tokenizer, calibration_data, quant_config: Dict[str, Any]) -> None:
    quantize_sig = inspect.signature(model.quantize)
    kwargs: Dict[str, Any] = {"quant_config": quant_config}

    if "tokenizer" in quantize_sig.parameters:
        kwargs["tokenizer"] = tokenizer
    if "calib_data" in quantize_sig.parameters:
        kwargs["calib_data"] = calibration_data
    elif "calibration_data" in quantize_sig.parameters:
        kwargs["calibration_data"] = calibration_data
    elif "samples" in quantize_sig.parameters:
        kwargs["samples"] = calibration_data

    model.quantize(**kwargs)


def print_summary(summary: Dict[str, Any]) -> None:
    rows = [
        ("Model", summary["model_name"]),
        ("Backend", summary["backend"]),
        ("Bits", str(summary["bits"])),
        ("Group Size", str(summary["group_size"])),
        ("Calibration Dataset", summary["calib_dataset"]),
        ("N Samples", str(summary["n_samples"])),
        ("Quantization Time", f"{summary['wall_clock_time_sec']:.2f} s"),
        ("Peak VRAM", summary["peak_vram_human"]),
        ("Input Size", summary["input_model_size_human"]),
        ("Output Size", summary["output_model_size_human"]),
        ("Output Dir", summary["output_dir"]),
    ]
    col1 = max(len(k) for k, _ in rows)
    col2 = max(len(v) for _, v in rows)
    line = f"+-{'-' * col1}-+-{'-' * col2}-+"
    print("\nAWQ Quantization Summary")
    print(line)
    for key, value in rows:
        print(f"| {key.ljust(col1)} | {value.ljust(col2)} |")
    print(line)


def main() -> int:
    args = parse_args()
    get_device()

    model_path = Path(args.model_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)

    print("Preparing AWQ calibration data from C4 (n_samples=128, seq_len=2048)...")
    calibration_data = load_calibration_data(
        tokenizer=tokenizer,
        n_samples=128,
        seq_len=2048,
        dataset="c4",
    )

    print("Loading model with AutoAWQForCausalLM.from_pretrained(..., safetensors=True)")
    model = AutoAWQForCausalLM.from_pretrained(
        str(model_path),
        safetensors=True,
    )

    quant_config = {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM",
    }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    print("Running AWQ quantization...")
    quantize_awq_model(model, tokenizer, calibration_data, quant_config)
    elapsed = time.perf_counter() - start
    peak_vram = int(torch.cuda.max_memory_allocated())

    print(f"Saving AWQ quantized model to: {output_dir}")
    model.save_quantized(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    input_size = folder_size_bytes(model_path)
    output_size = folder_size_bytes(output_dir)
    summary: Dict[str, Any] = {
        "model_name": model_path.name,
        "backend": "awq",
        "bits": 4,
        "group_size": 128,
        "calib_dataset": "c4",
        "n_samples": 128,
        "wall_clock_time_sec": round(elapsed, 3),
        "peak_vram_bytes": peak_vram,
        "peak_vram_human": format_size_gb(peak_vram),
        "input_model_size_bytes": input_size,
        "input_model_size_human": format_size_gb(input_size),
        "output_model_size_bytes": output_size,
        "output_model_size_human": format_size_gb(output_size),
        "output_dir": str(output_dir),
    }

    log_path = PROJECT_ROOT / "results" / "quantization_log.json"
    append_quantization_log(log_path, summary)
    print(f"Logged run to: {log_path}")
    print_summary(summary)

    print("\nNext steps:")
    print(f"python scripts/03_eval_perplexity.py --model-path {output_dir} --quantized")
    print(f"python scripts/04_benchmark_speed.py --model-path {output_dir} --quantized")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

