import torch


def linear_forward(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None = None
) -> torch.Tensor:
    if x.shape[-1] != w.shape[0]:
        raise ValueError("Invalid input dimension")
    
    if b is not None:
        if b.shape != (w.shape[1],):
            raise ValueError("Invalid bias dimension")
        return x @ w + b

    return x @ w


def ex1():
    batch_size = 2
    sequence_length = 3
    input_dimension = 4
    output_dimension = 3

    x = torch.arange(1, 25, dtype=torch.float32).reshape(batch_size, sequence_length, input_dimension)
    w = torch.arange(0.1, 1.3, 0.1, dtype=torch.float32).reshape(input_dimension, output_dimension)
    b = torch.arange(0.5, 2, 0.5, dtype=torch.float32)

    no_bias = linear_forward(x, w)
    bias = linear_forward(x, w, b)

    print(f"Input Shape: {x.shape}")
    print(f"Weight Shape: {w.shape}")
    print(f"Bias Shape: {b.shape}")

    print(f"\nWithout Bias:\n{no_bias}")
    print(f"\n With Bias:\n{bias}")

    print(f"\nOutput Shape: {bias.shape}")
    print(f"\nWeight Parameters : {w.numel()}")
    print(f"Bias Parameters   : {b.numel()}")
    print(f"Total Parameters  : {w.numel() + b.numel()}")
    print(f"Parameter Memory  : {w.numel() * w.element_size() + b.numel() * b.element_size()} bytes")

    print(f"\n=== New Input Test ===")
    new = torch.rand(4, 8, 4)
    y = linear_forward(new, w, b)
    print(f"New Input Shape:  {new.shape}")
    print(f"New Output Shape: {y.shape}")
    print(f"Total Parameter:  {w.numel() + b.numel()}")


def main():
    ex1()


if __name__ == "__main__":
    main()