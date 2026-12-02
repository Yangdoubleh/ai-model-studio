import torch

def print_info(name, tensor):
    print(f"\n=== {name} ===")
    print(f"Shape      : {tensor.shape}")
    print(f"Stride     : {tensor.stride()}")
    print(f"Contiguous : {tensor.is_contiguous()}")
    print(f"Elements   : {tensor.numel()}")
    print(f"Memory     : {tensor.numel() * tensor.element_size()} bytes")

def ex1():
    x = torch.arange(1, 25, dtype=torch.float32).reshape(2, 3, 4)
    y = torch.transpose(x, 1, 2)
    z = y.contiguous()

    print_info('Original Tensor', x)
    print_info('Transposed Tensor', y)
    print_info('Contiguous Tensor', z)

    a = z.view(24)
    b = y.reshape(24)

    print(f"\n=== Flattened Tensor ===")
    print(f"A shape : {a.shape}")
    print(f"B shape : {b.shape}")

    print(f"\nA and B Equal : {a.equal(b)}")


def ex2():
    batch_size = 2
    sequence_length = 3
    hidden_dimension = 8
    num_heads = 2

    x = torch.arange(1, 49, dtype=torch.float32).reshape(batch_size, sequence_length, hidden_dimension)
    head_dimension = hidden_dimension // num_heads
    print(f"Head Dimension: {head_dimension}")
    print_info("Original Tensor", x)

    a = x.view(batch_size, sequence_length, num_heads, head_dimension)
    print_info("Split Tensor", a)

    b = a.transpose(1, 2)
    print_info("Transposed Heads", b)

    print(f"\nFirst batch - Head 0:\n{b[0, 0]}")
    print(f"\nFirst batch - Head 1:\n{b[0, 1]}")

    c = b.transpose(2, 1)
    d= c.contiguous().view(batch_size, sequence_length, hidden_dimension)

    print_info("Restored Dimensions", c)
    print_info("Merged Heads", d)
    print(f"\nOriginal and Merged Equal: {torch.equal(x, d)}")


def main():
    ex2()


if __name__ == "__main__":
    main()