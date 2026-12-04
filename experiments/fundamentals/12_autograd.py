import torch


def main():
    x = torch.tensor(2.0, requires_grad=True)

    a = x ** 2
    b = 3 * x
    c = a * b
    loss = c ** 2

    a.retain_grad()
    b.retain_grad()
    c.retain_grad()

    print("=== Forward ===")
    print(f"X    : {x}")
    print(f"A    : {a}")
    print(f"B    : {b}")
    print(f"C    : {c}")
    print(f"Loss : {loss}")

    print("\n=== Computational Graph ===")
    print(f"X grad_fn    : {x.grad_fn}")
    print(f"A grad_fn    : {a.grad_fn}")
    print(f"B grad_fn    : {b.grad_fn}")
    print(f"C grad_fn    : {c.grad_fn}")
    print(f"Loss grad_fn : {loss.grad_fn}")

    print("\n=== Before Backward ===")
    print(f"X grad : {x.grad}")

    loss.backward()

    print("\n=== After Backward ===")
    print(f"C grad : {c.grad}")
    print(f"A grad : {a.grad}")
    print(f"B grad : {b.grad}")
    print(f"X grad : {x.grad}")


if __name__ == "__main__":
    main()