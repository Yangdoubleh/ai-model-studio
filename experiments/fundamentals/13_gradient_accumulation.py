import torch


def main():
    x = torch.tensor(2.0)
    target = torch.tensor(6.0)

    w = torch.tensor(1.0, requires_grad=True)

    learning_rate = 0.1
    steps = 5

    for i in range(steps):

        # Forward
        prediction = x * w
        loss = (prediction - target) ** 2

        # Backward
        loss.backward()

        print(f"\n=== Step {i + 1} ===")
        print(f"Weight     : {w}")
        print(f"Prediction : {prediction}")
        print(f"Loss       : {loss}")
        print(f"Gradient   : {w.grad}")

        # Parameter Update
        with torch.no_grad():
            w -= learning_rate * w.grad

        print(f"Updated Weight : {w}")

        # Gradient Reset
        w.grad.zero_()

    with torch.no_grad():
        prediction = x * w
        loss = (prediction - target) ** 2

    print("\n=== Final Result ===")
    print(f"Weight     : {w}")
    print(f"Prediction : {prediction}")
    print(f"Loss       : {loss}")


if __name__ == "__main__":
    main()