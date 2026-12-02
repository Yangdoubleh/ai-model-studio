import torch


def print_info(name, tensor):
    print(f"\n=== {name} ===")
    print(tensor)
    print(f"Shape      : {tensor.shape}")
    print(f"Stride     : {tensor.stride()}")
    print(f"Contiguous : {tensor.is_contiguous()}")
    print(f"Elements   : {tensor.numel()}")
    print(f"Memory     : {tensor.numel() * tensor.element_size()} bytes")


def main():
    x = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)
    y = x.transpose(0, 1)
    z = y.contiguous()

    print_info("Original", x)
    print_info("Transposed", y)
    print_info("Contiguous", z)

    print("\n=== View ===")
    print(x.view(6))
    print(z.view(6))

    print("\n=== Reshape ===")
    print(y.reshape(6))

    print("\n=== View Error ===")
    try:
        print(y.view(6))
    except RuntimeError as e:
        print(e)


if __name__ == "__main__":
    main()