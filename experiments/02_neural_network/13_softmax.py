import torch

def main():

    x = torch.tensor([
        1.0, 2.0, 3.0
    ], requires_grad=True)

    weight = torch.tensor([
        1.0, 2.0, 3.0
    ])

    output = torch.softmax(x, dim=-1)

    loss = (output * weight).sum()

    loss.backward()

    with torch.no_grad():

        jacobian = (
            torch.diag(output)
            - torch.outer(output, output)
        )

        jacobian_grad = jacobian.T @ weight

        dot = (output * weight).sum()

        efficient_grad = output * (weight - dot)

    print("=== Forward ===")
    print(f"Input  : {x}")
    print(f"Output : {output}")
    print(f"Sum    : {output.sum()}")
    print(f"Loss   : {loss}")

    print("\n=== Jacobian ===")
    print(jacobian)

    print("\n=== Backward ===")
    print(f"Autograd  : {x.grad}")
    print(f"Jacobian  : {jacobian_grad}")
    print(f"Efficient : {efficient_grad}")

    print(
        "Jacobian Equal:",
        torch.allclose(x.grad, jacobian_grad)
    )

    print(
        "Efficient Equal:",
        torch.allclose(x.grad, efficient_grad)
    )

if __name__ == "__main__":
    main()