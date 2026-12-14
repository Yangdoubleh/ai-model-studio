import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_forward(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor
) -> torch.Tensor:

    return x @ w.T + b


def linear_backward(
    x: torch.Tensor,
    w: torch.Tensor,
    upstream_grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    dx = upstream_grad @ w

    dw = upstream_grad.T @ x

    db = upstream_grad.sum(dim=0)

    return dx, dw, db


def ex1():
    x = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0],
        [-1.0, 2.0],
        [2.0, -3.0]
    ], dtype=torch.float32, requires_grad=True)

    w = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0]
    ], dtype=torch.float32)

    b = torch.tensor([
        0.1, 0.2, 0.3
    ], dtype=torch.float32)

    target = torch.tensor([
        [5.0, 10.0, 15.0],
        [10.0, 20.0, 30.0],
        [2.0, 4.0, 6.0],
        [-3.0, -6.0, -9.0]
    ], dtype=torch.float32)

    linear = nn.Linear(2, 3)
    with torch.no_grad():
        linear.weight.copy_(w)
        linear.bias.copy_(b)

    z1 = linear_forward(x, w, b)
    w.requires_grad_(True)
    b.requires_grad_(True)
    w.retain_grad()
    b.retain_grad()
    z2 = F.linear(x, w, b)
    z3 = linear(x)

    print(f"Opeartion     : {z1}")
    print(f"Function      : {z2}")
    print(f"Module        : {z3}")

    print(f"Opeartion == Function : {torch.allclose(z1, z2)}")
    print(f"Function == Modue     : {torch.allclose(z2, z3)}")

    upstream_grad = 2 / z1.numel() * (z1 - target)

    dx, dw, db = linear_backward(x, w, upstream_grad)
    print(f"Opeartion x Gradient : {dx}")
    print(f"Opeartion weight Gradient : {dw}")
    print(f"Opeartion bias Gradient : {db}")

    loss = torch.mean((z2 - target) ** 2)
    loss.backward()
    with torch.no_grad():
        print(f"Function x Gradient : {x.grad}")
        print(f"Function weight Gradient : {w.grad}")
        print(f"Function bias Gradient : {b.grad}")
        x.grad.zero_()

    loss = torch.mean((z3 - target) ** 2)
    with torch.no_grad():
        loss.backward()
        print(f"Module x Gradient : {x.grad}")
        for name, param in linear.named_parameters():
            print(f"Module {name} Gradient : {param.grad}")

    params = 0
    memory = 0
    for param in linear.parameters():
        params += param.numel()
        memory += param.numel() * param.element_size()

    print(f"parameter : {params}")
    print(f"memeory : {memory} bytes")

def ex2():
    torch.manual_seed(42)

    batch_size = 2
    sequence_length = 4
    hidden_dim = 8
    intermediate_dim = 32

    x = torch.rand(
        batch_size,
        sequence_length,
        hidden_dim
    )

    up_projection = nn.Linear(hidden_dim, intermediate_dim)

    h1 = up_projection(x)

    gelu = F.gelu(h1)

    down_projection = nn.Linear(intermediate_dim, hidden_dim)

    h2 = down_projection(gelu)

    print(f"Up Projection Shape   : {h1.shape}")
    print(f"GELU Shape            : {gelu.shape}")
    print(f"Down Projection Shape : {h2.shape}")

    # TODO: 전체 Parameter 개수 및 메모리
    Params = 0
    Memory = 0
    for param in up_projection.parameters():
        Params += param.numel()
        Memory += param.numel() * param.element_size()

    for param in down_projection.parameters():
        Params += param.numel()
        Memory += param.numel() * param.element_size()
    
    print(f"Total Parameter : {Params}")
    print(f"Total Memory    : {Memory} bytes")


def main():
    ex1()
    ex2()


if __name__ == "__main__":
    main()