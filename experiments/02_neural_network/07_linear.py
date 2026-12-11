import torch
import torch.nn as nn
import torch.nn.functional as F


def main():
    x = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    w = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0]
    ])

    b = torch.tensor([0.1, 0.2, 0.3])

    linear = nn.Linear(2, 3)

    with torch.no_grad():
        linear.weight.copy_(w)
        linear.bias.copy_(b)

    # 직접 행렬 연산
    y1 = x @ w.T + b

    # Functional 연산
    y2 = F.linear(x, w, b)

    # Module 연산
    y3 = linear(x)

    print("=== Manual Linear ===")
    print(y1)

    print("\n=== Functional Linear ===")
    print(y2)

    print("\n=== nn.Linear ===")
    print(y3)

    print("\n=== Verification ===")
    print(torch.allclose(y1, y2))
    print(torch.allclose(y2, y3))

    print("\n=== Parameters ===")

    for name, param in linear.named_parameters():
        print(name, param.shape)


if __name__ == "__main__":
    main()