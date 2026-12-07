import torch


def sigmoid_forward(x: torch.Tensor) -> torch.Tensor:
    return 1 / (1 + torch.exp(-x))


def sigmoid_backward(
    output: torch.Tensor,
    upstream_grad: torch.Tensor
) -> torch.Tensor:
    local_grad = output * (1 - output)

    return upstream_grad * local_grad


def main():
    x = torch.tensor(
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        dtype=torch.float32,
        requires_grad=True
    )

    weight = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0]
    )

    # Forward
    s = sigmoid_forward(x)
    z = s * weight
    loss = z.sum()

    s.retain_grad()

    # Autograd Backward
    loss.backward()

    # Manual Backward
    manual_grad = sigmoid_backward(s, s.grad)

    print(f"Input:\n{x}")
    print(f"Output:\n{s}")
    print(f"Upstream Gradient:\n{s.grad}")

    print(f"\nAutograd:\n{x.grad}")
    print(f"Manual Gradient:\n{manual_grad}")

    print(
        f"Gradient Equal: "
        f"{torch.allclose(x.grad, manual_grad)}"
    )

    print(
        f"Forward Equal: "
        f"{torch.allclose(s, torch.sigmoid(x))}"
    )


if __name__ == "__main__":
    main()