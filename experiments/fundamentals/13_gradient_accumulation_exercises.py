import torch

def forward(
    x: torch.Tensor,
    target: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor
):

    h = x * w1 + b1
    z = h * w2 + b2
    e = z - target
    loss = e ** 2
    
    return h, z, loss


def ex1(reset_gradient: bool = True):
    learning_rate = 0.01
    steps = 5

    x = torch.tensor(2, dtype=torch.float32)
    target = torch.tensor(6, dtype=torch.float32)

    w1 = torch.tensor(1, dtype=torch.float32, requires_grad=True)
    b1 = torch.tensor(0, dtype=torch.float32, requires_grad=True)
    w2 = torch.tensor(1, dtype=torch.float32, requires_grad=True)
    b2 = torch.tensor(0, dtype=torch.float32, requires_grad=True)

    for i in range(steps) :
        h, z, loss = forward(x, target, w1, b1, w2, b2)

        print(f"=== Step {i+1} ===")

        print(f"\nHidden     : {h}")
        print(f"Prediction : {z}")
        print(f"Loss       : {loss}")

        loss.backward()

        print(f"\n=== Gradients ===")
        print(f"dw1 : {w1.grad}")
        print(f"db1 : {b1.grad}")
        print(f"dw2 : {w2.grad}")
        print(f"db2 : {b2.grad}")
        
        with torch.no_grad():
            w1 -= learning_rate * w1.grad
            b1 -= learning_rate * b1.grad
            w2 -= learning_rate * w2.grad
            b2 -= learning_rate * b2.grad

            if reset_gradient:
                w1.grad.zero_()
                b1.grad.zero_()
                w2.grad.zero_()
                b2.grad.zero_()

        print(f"\n=== Updated Parameters ===")
        print(f"w1 : {w1}")
        print(f"b1 : {b1}")
        print(f"w2 : {w2}")
        print(f"b2 : {b2}")

        print(f"\n=== Reset Gradients ===")
        print(f"dw1 : {w1.grad}")
        print(f"db1 : {b1.grad}")
        print(f"dw2 : {w2.grad}")
        print(f"db2 : {b2.grad}")

    with torch.no_grad():
        h, z, loss = forward(x, target, w1, b1, w2, b2)

    print(f"===Final Execute===")
    print(f"\nHidden     : {h}")
    print(f"Prediction : {z}")
    print(f"Loss       : {loss}")

def main():
    print("=== With Gradient Reset ===")
    ex1(True)

    print("\n=== Without Gradient Reset ===")
    ex1(False)


if __name__ == "__main__":
    main()