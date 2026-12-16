import torch
import torch.nn as nn


class ResidualLinear(nn.Module):

    def __init__(self):
        super().__init__()

        self.linear = nn.Linear(
            2, 2, bias=False
        )

    def forward(self, x):
        return x + self.linear(x)


def main():
    model = ResidualLinear()

    with torch.no_grad():
        model.linear.weight.copy_(
            torch.tensor([
                [0.1, 0.2],
                [0.3, 0.4]
            ])
        )

    x = torch.tensor(
        [[1.0, 2.0]],
        requires_grad=True
    )

    y = model(x)

    loss = y.sum()
    loss.backward()

    print(f"Input: {x}")
    print(f"Output: {y}")
    print(f"Input Gradient: {x.grad}")

    # Manual Backward
    upstream_grad = torch.ones_like(y)

    identity_grad = upstream_grad

    linear_grad = (
        upstream_grad @ model.linear.weight
    )

    manual_grad = identity_grad + linear_grad

    print(f"Identity Gradient: {identity_grad}")
    print(f"Linear Gradient: {linear_grad}")
    print(f"Manual Gradient: {manual_grad}")

    print(
        "Gradient Equal:",
        torch.allclose(x.grad, manual_grad)
    )


if __name__ == "__main__":
    main()