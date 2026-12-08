import torch


def ex1():
    x = torch.tensor(
        0.5,
        dtype=torch.float32,
        requires_grad=True
    )

    hidden = x

    for i in range(5):
        hidden = torch.sigmoid(hidden)

        print(f"Layer {i + 1}: {hidden.item()}")

    loss = hidden
    loss.backward()

    print(f"\nInput Gradient: {x.grad.item()}")


def ex2():
    x = torch.tensor(0.5, requires_grad=True)

    hidden = x
    hidden_list = []

    for i in range(5):
        hidden = torch.sigmoid(hidden)
        hidden.retain_grad()

        hidden_list.append(hidden)

    hidden.backward()

    for i, h in enumerate(hidden_list):
        print(f"Layer {i + 1} Gradient: {h.grad.item()}")

    print(f"Input Gradient: {x.grad.item()}")


def main():
    ex1()
    ex2()


if __name__ == "__main__":
    main()