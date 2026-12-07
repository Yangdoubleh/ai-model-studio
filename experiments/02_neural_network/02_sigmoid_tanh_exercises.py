import torch


def sigmoid_forward(
    x: torch.Tensor
) -> torch.Tensor:
    return 1 / (1 + torch.exp(-x))


def sigmoid_backward(
    output: torch.Tensor,
    upstream_grad: torch.Tensor
) -> torch.Tensor:
    local_grad = output * (1 - output)
    return upstream_grad * local_grad


def tanh_forward(
    x: torch.Tensor
) -> torch.Tensor:
    return (torch.exp(x) - torch.exp(-x)) / (torch.exp(x) + torch.exp(-x))


def tanh_backward(
    output: torch.Tensor,
    upstream_grad: torch.Tensor
) -> torch.Tensor:
    local_grad = 1 - (output ** 2)
    return upstream_grad * local_grad


def print_info(name: str, tensor: torch.Tensor):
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

    print(f"=== Function : sigmoid ===")

    a = sigmoid_forward(x)
    y = a * weight
    loss = y.sum()

    a.retain_grad()
    loss.backward()

    print(f"\n=== Auto Gradient ===")
    print(f"Input Gradient        : {x.grad}")
    print(f"Activation Gradient   : {a.grad}")
    print(f"Diff Output  : {torch.allclose(a, torch.sigmoid(x))}")
    print(f"Diff Gradient: {torch.allclose(x.grad, sigmoid_backward(a, a.grad))}")

    print(f"=== Function : tanh ===")

    x.grad.zero_()

    a = tanh_forward(x)
    y = a * weight
    loss = y.sum()

    a.retain_grad()
    loss.backward()

    print(f"\n=== Auto Gradient ===")
    print(f"Input Gradient        : {x.grad}")
    print(f"Activation Gradient   : {a.grad}")
    print(tanh_backward(a, a.grad))

    print(f"Diff Output  : {torch.allclose(a, torch.tanh(x))}")
    print(f"Diff Gradient: {torch.allclose(x.grad, tanh_backward(a, a.grad))}")

def ex2():
    x = torch.tensor([
        -1000.0,
        -100.0,
        -10.0,
        0.0,
        10.0,
        100.0,
        1000.0
    ], dtype=torch.float32)

    s_user = sigmoid_forward(x)
    s_func = torch.sigmoid(x)

    print(s_user)
    print(s_func)
    print(f"Sigmoid Same : {torch.allclose(s_user, s_func)}")

    t_user = tanh_forward(x)
    t_func = torch.tanh(x)
    print(t_user)
    print(t_func)
    print(f"Tanh Same : {torch.allclose(t_user, t_func)}")

def main():
    #ex1()
    ex2()


if __name__ == "__main__":
    main()