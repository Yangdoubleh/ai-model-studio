import torch
import torch.nn as nn


def main():
    model = nn.Module()

    model.w1 = torch.tensor(
        2.0, requires_grad=True
    )

    model.w2 = nn.Parameter(
        torch.tensor(3.0)
    )

    loss = model.w1 ** 2 + model.w2 ** 2

    loss.backward()

    print("=== Tensor Gradients ===")
    print(f"w1 Gradient: {model.w1.grad}")
    print(f"w2 Gradient: {model.w2.grad}")

    print("\n=== Registered Parameters ===")

    for name, param in model.named_parameters():
        print(f"{name}: {param}")

    learning_rate = 0.1

    with torch.no_grad():
        for param in model.parameters():
            param -= learning_rate * param.grad
            param.grad.zero_()

    print("\n=== Updated Values ===")
    print(f"w1: {model.w1}")
    print(f"w2: {model.w2}")


if __name__ == "__main__":
    main()