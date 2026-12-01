import torch


def ex1():
    x = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
    w = torch.arange(0.1, 1.3, 0.1, dtype=torch.float32).reshape(4, 3)
    b = torch.arange(0.5, 2, 0.5, dtype=torch.float32)
    y = x@w
    output = y + b

    print(f"Input Shape  : {x.shape}")
    print(f"Weight Shape : {w.shape}")
    print(f"Bias Shape   : {b.shape}")
    print(f"Output Shape : {output.shape}")

    print(f"\nBefore Bias:\n{y}")
    print(f"\nAfter Bias:\n{output}")

    print(f"\nWeight Parameters: {w.numel()}")
    print(f"Bias Parameters: {b.numel()}")
    print(f"Total Parameters: {w.numel() + b.numel()}")
    print(f"Parameter Memory: {w.numel() * w.element_size() + b.numel() * b.element_size()} bytes")


def main():
    ex1()


if __name__ == "__main__":
    main()