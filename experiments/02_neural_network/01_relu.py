import torch


def relu_forward(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, x, 0.0)


def relu_backward(
    x: torch.Tensor,
    upstream_grad: torch.Tensor
) -> torch.Tensor:
    return torch.where(x > 0, upstream_grad, 0.0)


def main():
    x = torch.tensor(
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        dtype=torch.float32,
        requires_grad=True
    )

    # Forward
    y = relu_forward(x)
    loss = y.sum()

    print("=== Forward ===")
    print(f"Input  : {x}")
    print(f"Output : {y}")
    print(f"Loss   : {loss}")

    # Autograd Backward
    loss.backward()

    print("\n=== Autograd ===")
    print(f"Gradient : {x.grad}")

    # Manual Backward
    upstream_grad = torch.tensor([
        1.0, 1.0, 1.0, 1.0, 1.0
    ])

    manual_grad = relu_backward(x, upstream_grad)

    print("\n=== Manual Backward ===")
    print(f"Gradient : {manual_grad}")
    print(f"Equal    : {torch.equal(x.grad, manual_grad)}")


if __name__ == "__main__":
    main()