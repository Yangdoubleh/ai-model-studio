def forward(x: float):
    a = x * 2
    b = x * 3

    loss = a + b

    return a, b, loss


def backward():
    dl_da = 1.0
    dl_db = 1.0

    da_dx = 2.0
    db_dx = 3.0

    # 첫 번째 경로의 Gradient
    grad_a = dl_da * da_dx

    # 두 번째 경로의 Gradient
    grad_b = dl_db * db_dx

    # 두 경로의 Gradient 합산
    dl_dx = grad_a + grad_b

    return grad_a, grad_b, dl_dx


def main():
    x = 2.0

    a, b, loss = forward(x)
    grad_a, grad_b, gradient = backward()

    print("=== Forward ===")
    print(f"A    : {a}")
    print(f"B    : {b}")
    print(f"Loss : {loss}")

    print("\n=== Backward ===")
    print(f"Path A Gradient : {grad_a}")
    print(f"Path B Gradient : {grad_b}")
    print(f"Total Gradient  : {gradient}")


if __name__ == "__main__":
    main()