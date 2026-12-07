import torch


def relu_forward(
    x: torch.Tensor
) -> torch.Tensor:
    return torch.where(x > 0, x, 0.0)


def relu_backward(
    x: torch.Tensor,
    upstream_grad: torch.Tensor
) -> torch.Tensor:
    return torch.where(x > 0, upstream_grad, 0.0)


def print_info(
    name: str,
    tensor: torch.Tensor
):
    print(f"\n=== {name} ===")
    print(f"Value :\n{tensor}")
    print(f"Shape : {tensor.shape}")
    print(f"Grad  :\n{tensor.grad}")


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

    a = relu_forward(x)
    z = a * weight
    loss = z.sum()

    a.retain_grad()
    z.retain_grad()
    loss.backward()

    print(f"===Auto Gradien===")
    print_info("x", x)
    print_info("a", a)
    print_info("z", z)
    
    print(f"Same : {torch.allclose(x.grad, relu_backward(x, a.grad))}")
    print(f"Same : {torch.allclose(torch.relu(x) * weight, z)}")

def ex2():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=torch.float32, requires_grad=True)

    a = torch.clamp(x, min=0)
    y = a.sum()
    y.backward()
    print(f"clamp      : {a}")
    print(f"clamp grad : {x.grad}")

    x.grad.zero_()

    b = torch.where(x > 0, x, 0.0)
    y = b.sum()
    y.backward()
    print(f"where      : {b}")
    print(f"where grad : {x.grad}")

    x.grad.zero_()

    c = torch.relu(x)
    y = c.sum()
    y.backward()
    print(f"relu      : {c}")
    print(f"relu grad : {x.grad}")

def main():
    #ex1()
    ex2()


if __name__ == "__main__":
    main()