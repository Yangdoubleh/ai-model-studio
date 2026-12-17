import torch

def softmax_forward(
    x: torch.Tensor,
    dim: int = -1,
    stable: bool = True
) -> torch.Tensor:
    if(stable): x = x - x.amax(dim=dim, keepdim=True)
    
    x = x.exp()

    return x / x.sum(dim=dim, keepdim=True)

def softmax_jacobian(
    output: torch.Tensor
) -> torch.Tensor:

    if output.ndim != 1:
        raise ValueError(
            "Expected a 1-dimensional tensor."
        )
    
    diag = output.diag()
    outer = torch.outer(output, output)

    return diag - outer

def softmax_backward_jacobian(
    output: torch.Tensor,
    upstream_grad: torch.Tensor
) -> torch.Tensor:

    jacobian = softmax_jacobian(output)
    return jacobian.T @ upstream_grad

def softmax_backward(
    output: torch.Tensor,
    upstream_grad: torch.Tensor,
    dim: int = -1
) -> torch.Tensor:

    if output.shape != upstream_grad.shape:
        raise ValueError(
            f"Shape mismatch: "
            f"{output.shape} != {upstream_grad.shape}"
        )
    
    dot = (output * upstream_grad).sum(dim=dim, keepdim=True)
    return output * (upstream_grad - dot)

def ex1():
    x = torch.tensor([
        -2.0, -1.0, 0.0, 1.0, 2.0
    ], dtype=torch.float32, requires_grad=True)

    weight = torch.tensor([
        1.0, 2.0, 3.0, 4.0, 5.0
    ])

    manuam_softmax = softmax_forward(x)
    pytorch_softmax = torch.softmax(x, dim=-1)

    print(f"Softmax forward is equal : {torch.allclose(manuam_softmax, pytorch_softmax)}")
    print(f"Softmax Sum : {manuam_softmax.sum()}")

    jacobian = softmax_jacobian(manuam_softmax)

    print(f"Jacobian : {jacobian}")

    builtin_loss = (pytorch_softmax * weight).sum()
    builtin_loss.backward()

    jacobian_backward = softmax_backward_jacobian(manuam_softmax, weight)
    efficient_backward = softmax_backward(manuam_softmax, weight)

    print(f"Built in Gradient  : {x.grad}")
    print(f"Jacobian Gradient  : {jacobian_backward}")
    print(f"Efficient Gradient : {efficient_backward}")

    pass

def ex2():
    # 2차원 Softmax 검증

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

    manual_softmax = softmax_forward(x, dim=-1, stable=True)

    probability_sum = manual_softmax.sum(dim=-1)
    print(f"sum : {probability_sum}")

    pytorch_softmax = torch.softmax(x, dim=-1)
    print(f"Softmax forward is equal : {torch.allclose(manual_softmax, pytorch_softmax)}")

    loss = (pytorch_softmax * weight).sum()
    loss.backward()

    efficient_backward = softmax_backward(manual_softmax, weight, dim=-1)

    print(f"Built in Gradient  : {x.grad}")
    print(f"Efficient Gradient : {efficient_backward}")

def ex3():
    # Transformer 형태의 3차원 Softmax

    torch.manual_seed(42)

    batch_size = 2
    sequence_length = 4
    vocab_size = 8

    logits = torch.randn(
        batch_size,
        sequence_length,
        vocab_size,
        requires_grad=True
    )

    weight = torch.rand(
        batch_size,
        sequence_length,
        vocab_size
    )

    manual_softmax = softmax_forward(logits, dim=-1, stable=True)
    probability_sum = manual_softmax.sum(dim=-1)
    print(f"sum : {probability_sum}")

    pytorch_softmax = torch.softmax(logits, dim=-1)
    print(f"Softmax forward is equal : {torch.allclose(manual_softmax, pytorch_softmax)}")

    loss = (pytorch_softmax * weight).sum()
    loss.backward()

    efficient_backward = softmax_backward(manual_softmax, weight, dim=-1)

    print(f"Built in Gradient  : {logits.grad}")
    print(f"Efficient Gradient : {efficient_backward}")
    print(f"Gradient Norm : {torch.norm(logits.grad, p=2)}")

def ex4():
    # 수치 안정성 검증

    x = torch.tensor([
        [1000.0, 1001.0, 1002.0],
        [-1000.0, -1001.0, -1002.0],
        [1.0, 2.0, 3.0]
    ], dtype=torch.float32)

    unstable_softmax = softmax_forward(x, dim=-1, stable=False)
    stable_softmax = softmax_forward(x, dim=-1, stable=True)
    pytorch_softmax = torch.softmax(x, dim=-1)

    print(f"unstable_softmax isfinite : {unstable_softmax.isfinite().all().item()}")
    print(f"stable_softmax isfinite   : {stable_softmax.isfinite().all().item()}")
    print(f"pytorch_softmax isfinite  : {pytorch_softmax.isfinite().all().item()}")

    print(f"stable_soft max and pytorch_softmax are equal : {torch.allclose(stable_softmax, pytorch_softmax)}")

def temperature_softmax(
    x: torch.Tensor,
    temperature: float = 1.0,
    dim: int = -1
) -> torch.Tensor:

    x = x / temperature

    return softmax_forward(x, dim=dim)

def ex5():

    x = torch.tensor([
        4.0, 3.0, 2.0, 1.0, 0.0
    ])

    temperatures = [
        0.1, 0.5, 1.0, 2.0, 5.0
    ]

    for temperature in temperatures:
        softmax = temperature_softmax(x, temperature)
        print(f"=== Temperature : {temperature} ===")
        print(f"Softmax : {softmax}")
        print(f"Max value : {softmax.max()}")
        print(f"Sum value : {softmax.sum()}")

def main():
    ex1()
    ex2()
    ex3()
    ex4()
    ex5()

if __name__ == "__main__":
    main()