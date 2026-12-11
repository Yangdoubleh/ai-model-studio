import torch
import torch.nn as nn


def create_model(
    input_dim: int,
    hidden_dim: int,
    output_dim: int
) -> nn.Module:

    model = nn.Module()

    model.w1 = nn.Parameter(torch.rand(input_dim, hidden_dim, dtype=torch.float32))
    model.b1 = nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32))
    model.w2 = nn.Parameter(torch.rand(hidden_dim, output_dim, dtype=torch.float32))
    model.b2 = nn.Parameter(torch.zeros(output_dim, dtype=torch.float32))

    return model

def create_model2(
    input_dim: int,
    hidden_dim: int,
    output_dim: int
) -> nn.Module:

    model = nn.Module()

    model.w1 = torch.rand(input_dim, hidden_dim, dtype=torch.float32, requires_grad=True)
    model.b1 = nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32))
    model.w2 = nn.Parameter(torch.rand(hidden_dim, output_dim, dtype=torch.float32))
    model.b2 = nn.Parameter(torch.zeros(output_dim, dtype=torch.float32))

    return model


def forward(
    x: torch.Tensor,
    model: nn.Module
) -> torch.Tensor:

    h = x @ model.w1 + model.b1
    z = h @ model.w2 + model.b2

    return z


def print_parameters(model: nn.Module):
    numel = 0
    memory = 0
    for name, param in model.named_parameters():
        print(f"name          : {name}")
        print(f"shape         : {param.shape}")
        print(f"requires_grad : {param.requires_grad}")
        print(f"is_leaf       : {param.is_leaf}")
        numel += param.numel()
        memory += param.numel() * param.element_size()

    print(f"Total parameter    : {numel}")
    print(f"Total Memory       : {memory} bytes")

    pass


def update_parameters(
    model: nn.Module,
    learning_rate: float
):
    with torch.no_grad():
        for param in model.parameters():
            param -= learning_rate * param.grad
            param.grad.zero_()


def ex1():
    torch.manual_seed(42)

    learning_rate = 0.005
    steps = 200

    x = torch.tensor([
        [1.0, 2.0],
        [2.0, 1.0],
        [3.0, 4.0],
        [4.0, 3.0]
    ], dtype=torch.float32)

    target = torch.tensor([
        [9.0],
        [8.0],
        [19.0],
        [18.0]
    ], dtype=torch.float32)

    model = create_model(2, 3, 1)

    print_parameters(model)

    for i in range(steps):

        z = forward(x, model)

        loss = torch.mean((z - target) ** 2)

        loss.backward()

        update_parameters(model, learning_rate)

        if ((i+1) % 20 == 0):
            print(f"Step {i+1} loss     : {loss}")

    with torch.no_grad():
        prediction = forward(x, model)
        loss = torch.mean((prediction - target) ** 2)

        print(f"Prediction : {prediction}")
        print(f"loss       : {loss}")

        test = torch.tensor([
                [5.0, 6.0]
            ], dtype=torch.float32)
        prediction = forward(test, model)
        print(f"{test} Prediction : {prediction}")

def ex2():
    torch.manual_seed(42)

    learning_rate = 0.005
    steps = 200

    x = torch.tensor([
        [1.0, 2.0],
        [2.0, 1.0],
        [3.0, 4.0],
        [4.0, 3.0]
    ], dtype=torch.float32)

    target = torch.tensor([
        [9.0],
        [8.0],
        [19.0],
        [18.0]
    ], dtype=torch.float32)

    model = create_model2(2, 3, 1)

    print_parameters(model)

    for i in range(steps):

        z = forward(x, model)

        loss = torch.mean((z - target) ** 2)

        loss.backward()

        update_parameters(model, learning_rate)

        if ((i+1) % 20 == 0):
            print(f"Step {i+1} loss     : {loss}")

    with torch.no_grad():
        prediction = forward(x, model)
        loss = torch.mean((prediction - target) ** 2)

        print(f"Prediction : {prediction}")
        print(f"loss       : {loss}")

        test = torch.tensor([
                [5.0, 6.0]
            ], dtype=torch.float32)
        prediction = forward(test, model)
        print(f"{test} Prediction : {prediction}")


def main():
    ex1()
    ex2()


if __name__ == "__main__":
    main()