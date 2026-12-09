import torch
import torch.nn.functional as F


def leaky_relu_forward(
    x: torch.Tensor,
    alpha: float = 0.01
) -> torch.Tensor:
    return torch.where(x > 0, x, alpha * x)


def leaky_relu_backward(
    x: torch.Tensor,
    upstream_grad: torch.Tensor,
    alpha: float = 0.01
) -> torch.Tensor:
    return torch.where(
        x > 0,
        upstream_grad,
        alpha * upstream_grad
    )


def main():
    x = torch.tensor(
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        dtype=torch.float32,
        requires_grad=True
    )

    weight = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0]
    )

    alpha = 0.01

    a = leaky_relu_forward(x, alpha)
    a.retain_grad()

    loss = (a * weight).sum()

    loss.backward()

    manual_grad = leaky_relu_backward(
        x, a.grad, alpha
    )

    print(f"Input: {x}")
    print(f"Output: {a}")
    print(f"Loss: {loss}")

    print(f"Auto Gradient: {x.grad}")
    print(f"Manual Gradient: {manual_grad}")

    print(
        f"Forward Equal: "
        f"{torch.allclose(a, F.leaky_relu(x, alpha))}"
    )

    print(
        f"Backward Equal: "
        f"{torch.allclose(x.grad, manual_grad)}"
    )


if __name__ == "__main__":
    main()