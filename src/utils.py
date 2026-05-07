import random
from typing import Dict, List

import numpy as np
import torch
from datasets import load_dataset

# Reproducible calibration sampling across runs.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def format_size_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GB"


def get_device() -> str:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This project requires a CUDA-capable GPU.")
    return "cuda"


def _tokenize_to_fixed_length(tokenizer, text: str, seq_len: int):
    encoded = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=False,
    )
    if encoded["input_ids"].shape[1] < seq_len:
        return None

    return {
        "input_ids": encoded["input_ids"][:, :seq_len],
        "attention_mask": encoded["attention_mask"][:, :seq_len],
    }


def load_calibration_data(
    tokenizer,
    n_samples: int = 128,
    seq_len: int = 2048,
    dataset: str = "c4",
) -> List[Dict[str, torch.Tensor]]:
    if dataset not in {"c4", "wikitext2"}:
        raise ValueError("dataset must be one of: 'c4', 'wikitext2'")

    calibration_batches: List[Dict[str, torch.Tensor]] = []

    if dataset == "c4":
        ds_iter = load_dataset(
            "allenai/c4",
            "en",
            split="train",
            streaming=True,
        )
        for sample in ds_iter:
            text = sample.get("text", "")
            if not text or not text.strip():
                continue

            encoded = _tokenize_to_fixed_length(tokenizer, text, seq_len)
            if encoded is None:
                continue

            calibration_batches.append(encoded)
            if len(calibration_batches) >= n_samples:
                break

    else:  # wikitext2
        ds = load_dataset(
            "wikitext",
            "wikitext-2-raw-v1",
            split="train",
        )
        texts = [t for t in ds["text"] if isinstance(t, str) and t.strip()]
        if not texts:
            raise RuntimeError("No non-empty text samples found in wikitext2 train split.")

        max_attempts = max(n_samples * 50, 1000)
        attempts = 0
        while len(calibration_batches) < n_samples and attempts < max_attempts:
            attempts += 1
            text = random.choice(texts)
            encoded = _tokenize_to_fixed_length(tokenizer, text, seq_len)
            if encoded is None:
                continue
            calibration_batches.append(encoded)

    if len(calibration_batches) < n_samples:
        raise RuntimeError(
            f"Collected {len(calibration_batches)} samples, fewer than requested n_samples={n_samples}. "
            "Try reducing seq_len, reducing n_samples, or changing dataset."
        )

    return calibration_batches

