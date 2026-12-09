import math

import torch
import torch.nn.functional as F


def normal_cdf(
    x: torch.Tensor
) -> torch.Tensor:
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


def normal_pdf(
    x: torch.Tensor
) -> torch.Tensor:
    return 1 / math.sqrt(2 * math.pi) * torch.exp(-0.5 * x ** 2)


def gelu_forward(
    x: torch.Tensor
) -> torch.Tensor:
    return x * normal_cdf(x)


def gelu_backward(
    x: torch.Tensor,
    upstream_grad: torch.Tensor
) -> torch.Tensor:
    df = normal_cdf(x) + x * normal_pdf(x)

    return upstream_grad * df

def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 1 / (1 + torch.exp(-x))


def silu_forward(
    x: torch.Tensor
) -> torch.Tensor:
    return x * sigmoid(x)

def silu_backward(
    x: torch.Tensor,
    upstream_grad: torch.Tensor
) -> torch.Tensor:
    s = sigmoid(x)
    df = s + x * s * (1-s)

    return upstream_grad * df


def ex1():
    x = torch.tensor([
        [-3.0, -1.0, 0.0, 2.0],
        [4.0, -2.0, 1.0, 0.0],
        [-1.0, 3.0, 2.0, -4.0]
    ], dtype=torch.float32, requires_grad=True)

    weight = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0]
    ], dtype=torch.float32)

    a = gelu_forward(x)
    a.retain_grad()
    z = a * weight
    loss = z.sum()

    loss.backward()

    manual_grad = gelu_backward(x, a.grad)

    print(f"=== GELU ===")

    print(f"Input: {x}")
    print(f"Output: {a}")
    print(f"Loss: {loss}")

    print(f"Auto Gradient: {x.grad}")
    print(f"Manual Gradient: {manual_grad}")

    print(
        f"Forward Equal: "
        f"{torch.allclose(a, F.gelu(x, approximate='none'))}"
    )

    print(
        f"Backward Equal: "
        f"{torch.allclose(x.grad, manual_grad)}"
    )

    print(f"Gradient Norm    : {torch.norm(x.grad, p=2)}")

    x.grad.zero_()

    a = silu_forward(x)
    z = a * weight
    loss = z.sum()

    a.retain_grad()
    loss.backward()

    manual_grad = silu_backward(x, a.grad)

    print(f"=== SILU ===")

    print(f"Input: {x}")
    print(f"Output: {a}")
    print(f"Loss: {loss}")

    print(f"Auto Gradient: {x.grad}")
    print(f"Manual Gradient: {manual_grad}")

    print(
        f"Forward Equal: "
        f"{torch.allclose(a, F.silu(x))}"
    )

    print(
        f"Backward Equal: "
        f"{torch.allclose(x.grad, manual_grad)}"
    )

    print(f"Gradient Norm    : {torch.norm(x.grad, p=2)}")

def ex2_forward(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, activation_type: str):
    h = x * w + b

    if(activation_type == 'relu'): z = torch.relu(h)
    elif(activation_type == 'leaky_relu'): z = F.leaky_relu(h, negative_slope=0.1)
    elif(activation_type == 'gelu'): z = F.gelu(h)
    elif(activation_type == 'silu'): z = F.silu(h)
    else: raise ValueError(f"Unknown activation type: {activation_type}")
    return z

def ex2():
    x = torch.tensor([
        [-2.0],
        [-1.0],
        [1.0],
        [2.0]
    ])

    target = torch.tensor([
        [1.0],
        [2.0],
        [3.0],
        [4.0]
    ])

    learning_rate = 0.1
    count = 200

    activation_types = [
        "relu",
        "leaky_relu",
        "gelu",
        "silu"
    ]

    for activation_type in activation_types:
        print(f"=== {activation_type} ===")
        w = torch.tensor(1.0, requires_grad=True)
        b = torch.tensor(-3.0, requires_grad=True)
        for i in range(count):
                z = ex2_forward(x, w, b, activation_type)
                loss = torch.mean((z - target) ** 2)
        
                loss.backward()

                if(i == 0):
                    print(f"First Weight Gradient  : {w.grad}")
                    print(f"First Bias Gradient    : {b.grad}")

                if((i+1) % 20 == 0):
                    print(f"=== Step {i+1} ===")
                    print(f"Weight Gradient  : {w.grad}")
                    print(f"Bias Gradient    : {b.grad}")
                    print(f"loss             : {loss}")
        
                with torch.no_grad():
                    w -= learning_rate * w.grad
                    b -= learning_rate * b.grad
                    w.grad.zero_()
                    b.grad.zero_()

        with torch.no_grad():
            prediction = ex2_forward(x, w, b, activation_type)
            final_loss = ((prediction - target) ** 2).mean()

            print(f"Final Weight     : {w}")
            print(f"Final Bias       : {b}")
            print(f"Final Loss       : {final_loss}")
            print(f"Final Prediction : {prediction}")

def main():
    ex1()
    ex2()


if __name__ == "__main__":
    main()