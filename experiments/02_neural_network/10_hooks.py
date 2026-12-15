import torch
import torch.nn as nn


def forward_hook(module, inputs, output):
    print("\n=== Forward Hook ===")
    print(f"Module : {type(module).__name__}")
    print(f"Input  : {inputs[0]}")
    print(f"Output : {output}")


def backward_hook(module, grad_input, grad_output):
    print("\n=== Backward Hook ===")
    print(f"Module      : {type(module).__name__}")
    print(f"Input Grad  : {grad_input[0]}")
    print(f"Output Grad : {grad_output[0]}")


def main():
    linear = nn.Linear(2, 3)

    with torch.no_grad():
        linear.weight.copy_(torch.tensor([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0]
        ]))

        linear.bias.zero_()

    handles = [
        linear.register_forward_hook(forward_hook),
        linear.register_full_backward_hook(backward_hook)
    ]

    x = torch.tensor(
        [[1.0, 2.0]],
        requires_grad=True
    )

    try:
        y = linear(x)

        loss = y.sum()
        loss.backward()

        print("\n=== Parameter Gradients ===")
        print(linear.weight.grad)
        print(linear.bias.grad)

    finally:
        for handle in handles:
            handle.remove()

    print("\n=== After Hook Removal ===")

    with torch.no_grad():
        print(linear(x))


if __name__ == "__main__":
    main()