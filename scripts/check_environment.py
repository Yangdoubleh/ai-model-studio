
import platform
import sys

import psutil
import torch


def main():
    print("=== AI Model Studio Environment ===")

    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")

    print(f"CPU Cores: {psutil.cpu_count(logical=False)}")
    print(f"CPU Threads: {psutil.cpu_count(logical=True)}")
    print(f"RAM: {psutil.virtual_memory().total / 1024**3:.2f} GB")

    print(f"CUDA Available: {torch.cuda.is_available()}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Selected Device: {device}")

    print("\n=== Tensor Test ===")

    x = torch.tensor([1.0, 2.0, 3.0], device=device)
    y = x * 2

    print(f"Input: {x}")
    print(f"Output: {y}")

    assert torch.equal(y, x + x)

    print("\nEnvironment check passed!")


if __name__ == "__main__":
    main()
