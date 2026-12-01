import torch

def ex1():
    x = torch.rand([8, 16], dtype=torch.float32)
    y = x.unsqueeze(0)
    z = y.unsqueeze(-1)
    a = z.squeeze(-1)
    b = a.squeeze(0)

    print(f"Original Shape : {x.shape}")
    print(f"Batch Added    : {y.shape}")
    print(f"Last Dim Added : {z.shape}")
    print(f"Last Removed   : {a.shape}")
    print(f"Batch Removed  : {b.shape}")

    print(f"\nOriginal Elements : {x.numel()}")
    print(f"Y Elements        : {y.numel()}")
    print(f"Z Elements        : {z.numel()}")
    print(f"A Elements        : {a.numel()}")
    print(f"B Elements        : {b.numel()}")

    print(f"\nOriginal Memory : {x.numel() * x.element_size()} bytes")
    print(f"Y Memory        : {y.numel() * y.element_size()} bytes")
    print(f"Z Memory        : {z.numel() * z.element_size()} bytes")
    print(f"A Memory        : {a.numel() * a.element_size()} bytes")
    print(f"B Memory        : {b.numel() * b.element_size()} bytes")

def ex2():
    x = torch.arange(1, 25, dtype=torch.float32).reshape(2, 3, 4)
    b = torch.arange(10, 40, 10, dtype=torch.float32)
    p = b.unsqueeze(-1)
    y = x+p

    print(f"Input Shape             : {x.shape}")
    print(f"Original Position Shape : {b.shape}")
    print(f"Modified Position Shape : {p.shape}")

    print(f"\nOutput:\n {y}")

    print(f"\nOutput Shape: {y.shape}")

    print(f"\nOriginal Position Elements : {b.numel()}")
    print(f"Modified Position Elements : {p.numel()}")

    print(f"\nOriginal Position Memory : {b.numel() * b.element_size()} bytes")
    print(f"Modified Position Memory : {p.numel() * p.element_size()} bytes")

def main():
    ex2()

if __name__ == "__main__":
    main()