import importlib


def format_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GB"


def check_import(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
        return True
    except Exception:
        return False


def main() -> None:
    import torch

    print("=== Environment Check ===")
    print(f"torch version: {torch.__version__}")

    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    print(f"CUDA version: {torch.version.cuda}")

    if cuda_available:
        device_index = 0
        device_name = torch.cuda.get_device_name(device_index)
        total_vram = torch.cuda.get_device_properties(device_index).total_memory
        print(f"GPU name: {device_name}")
        print(f"VRAM total: {format_gb(total_vram)}")
    else:
        print("GPU name: N/A")
        print("VRAM total: N/A")

    gptqmodel_ok = check_import("gptqmodel")
    autoawq_ok = check_import("awq")
    print(f"gptqmodel import: {'OK' if gptqmodel_ok else 'FAILED'}")
    print(f"autoawq import: {'OK' if autoawq_ok else 'FAILED'}")


if __name__ == "__main__":
    main()
