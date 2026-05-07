import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

try:
    from huggingface_hub.utils import HfHubHTTPError
except ImportError:  # pragma: no cover
    HfHubHTTPError = Exception


MODEL_REPOS = {
    "llama2-7b": "meta-llama/Llama-2-7b-hf",
    "llama3-8b": "meta-llama/Meta-Llama-3-8B",
}

MODEL_GATED_PAGES = {
    "llama2-7b": "https://huggingface.co/meta-llama/Llama-2-7b-hf",
    "llama3-8b": "https://huggingface.co/meta-llama/Meta-Llama-3-8B",
}


def format_bytes(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def folder_size_bytes(folder: Path) -> int:
    total = 0
    for root, _, files in os.walk(folder):
        for filename in files:
            file_path = Path(root) / filename
            try:
                total += file_path.stat().st_size
            except OSError:
                continue
    return total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download gated LLaMA model/tokenizer from Hugging Face."
    )
    parser.add_argument(
        "--model",
        choices=["llama2-7b", "llama3-8b"],
        default="llama2-7b",
        help="Model alias to download.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        print("ERROR: HF_TOKEN is missing.")
        print("Create a token at https://huggingface.co/settings/tokens (read permission).")
        print("Then add it to .env as: HF_TOKEN=hf_...")
        return 1

    model_name = args.model
    repo_id = MODEL_REPOS[model_name]
    gated_page = MODEL_GATED_PAGES[model_name]
    local_dir = Path("models") / model_name
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading '{repo_id}' to '{local_dir}'...")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            token=hf_token,
            local_dir_use_symlinks=False,
        )
    except HfHubHTTPError as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code in (401, 403):
            print("ERROR: Access denied for this gated model repository.")
            print(f"Request access here: {gated_page}")
            print("Make sure your HF_TOKEN has read permission and belongs to an approved account.")
            return 1
        print(f"ERROR: Hugging Face download failed: {exc}")
        return 1
    except Exception as exc:
        print(f"ERROR: Download failed: {exc}")
        return 1

    total_size = folder_size_bytes(local_dir)
    print("Download complete.")
    print(f"Disk usage for '{local_dir}': {format_bytes(total_size)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

