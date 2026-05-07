import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from gptqmodel import GPTQModel, QuantizeConfig
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import format_size_gb, get_device, load_calibration_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize a model with GPTQModel.")
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to downloaded FP16 model, e.g. ./models/llama2-7b",
    )
    parser.add_argument("--bits", type=int, choices=[3, 4], default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--calib-dataset", choices=["c4", "wikitext2"], default="c4")
    parser.add_argument("--n-samples", type=int, default=128)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output path. Defaults to ./models/<model_name>-gptq-<bits>bit",
    )
    return parser.parse_args()


def folder_size_bytes(path: Path) -> int:
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total


def upsert_log(log_path: Path, entry: Dict[str, Any]) -> None:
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


def print_summary(summary: Dict[str, Any]) -> None:
    rows = [
        ("Model", summary["model_name"]),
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
    print("\nQuantization Summary")
    print(line)
    for key, value in rows:
        print(f"| {key.ljust(col1)} | {value.ljust(col2)} |")
    print(line)


def main() -> int:
    args = parse_args()
    get_device()

    model_path = Path(args.model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    model_name = model_path.name
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (PROJECT_ROOT / "models" / f"{model_name}-gptq-{args.bits}bit").resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)

    print(
        f"Preparing calibration data: dataset={args.calib_dataset}, "
        f"n_samples={args.n_samples}, seq_len=2048"
    )
    calibration_data = load_calibration_data(
        tokenizer=tokenizer,
        n_samples=args.n_samples,
        seq_len=2048,
        dataset=args.calib_dataset,
    )

    quant_config = QuantizeConfig(
        bits=args.bits,
        group_size=args.group_size,
        desc_act=True,
        sym=True,
    )

    print("Loading model for GPTQ quantization...")
    model = GPTQModel.load(str(model_path), quant_config)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    print("Running quantization...")
    model.quantize(calibration_data)
    elapsed = time.perf_counter() - start

    peak_vram = int(torch.cuda.max_memory_allocated())
    print(f"Saving quantized model to: {output_dir}")
    model.save(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    input_size = folder_size_bytes(model_path)
    output_size = folder_size_bytes(output_dir)

    summary: Dict[str, Any] = {
        "model_name": model_name,
        "bits": args.bits,
        "group_size": args.group_size,
        "calib_dataset": args.calib_dataset,
        "n_samples": args.n_samples,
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
    upsert_log(log_path, summary)
    print(f"Logged run to: {log_path}")
    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

