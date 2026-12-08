import torch


def activation_forward(
    x: torch.Tensor,
    activation_type: str
) -> torch.Tensor:
    if activation_type == 'sigmoid' : return torch.sigmoid(x)
    elif activation_type == 'tanh' : return torch.tanh(x)
    elif activation_type == 'relu' : return torch.relu(x)
    else : raise ValueError(f"Unknown activation type: {activation_type}")


def create_parameters(
    layer_count: int,
    hidden_dim: int
):
    weights = []
    biases = []

    for i in range(layer_count):
        w = torch.rand(hidden_dim, hidden_dim, dtype=torch.float32, requires_grad=True)
        b = torch.zeros(hidden_dim, dtype=torch.float32, requires_grad=True)
        weights.append(w)
        biases.append(b)

    return weights, biases


def forward(
    x: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    activation_type: str
):
    hidden = x
    activations = []

    for weight, bias in zip(weights, biases):
        hidden = hidden @ weight + bias
        hidden = activation_forward(hidden, activation_type)
        hidden.retain_grad()
        activations.append(hidden)

    return hidden, activations

def print_layer(activations: list[torch.Tensor], weights: list[torch.Tensor], biases: list[torch.Tensor], layer_count: int):
    for i in range(layer_count):
        print(f"Layer {i+1}")
        activation = activations[i]
        weight = weights[i]
        bias = biases[i]
        print(f"Activation Gradient Norm  : {torch.norm(activation.grad, p=2)}")
        print(f"Weight Gradient Norm      : {torch.norm(weight.grad, p=2)}")
        print(f"Bias Gradient Norm       : {torch.norm(bias.grad, p=2)}")

def ex1(
    layer_count: int,
    activation_type: str
):
    torch.manual_seed(42)

    hidden_dim = 4

    x = torch.tensor([
        [0.1, 0.2, 0.3, 0.4],
        [0.4, 0.3, 0.2, 0.1]
    ], dtype=torch.float32, requires_grad=True)

    weights, biases = create_parameters(layer_count, hidden_dim)
    hidden, activations = forward(x, weights, biases, activation_type)
    loss = hidden.sum()

    loss.backward()

    print_layer(activations, weights, biases, layer_count)

    input_grad_norm = torch.norm(x.grad, p=2).item()
    print(f"Input Gradient Norm: {input_grad_norm}")
    return input_grad_norm

def ex2():
    x = torch.tensor([
        [-2.0],
        [-1.0],
        [1.0],
        [2.0]
    ])

    target = torch.tensor([
        [1.0],
        [2.0],
        [3.0],
        [4.0]
    ])

    learning_rate = 0.1
    count = 5

    w = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(-3.0, requires_grad=True)

    for i in range(count):
        print(f"=== Study {i+1} time ===")
        h = x * w + b
        z = torch.relu(h)
        loss = torch.mean((z - target) ** 2)

        loss.backward()

        print(f"Weight Gradient  : {w.grad}")
        print(f"Bias Gradient    : {b.grad}")
        print(f"loss             : {loss}")

        with torch.no_grad():
            w -= learning_rate * w.grad
            b -= learning_rate * b.grad
            w.grad.zero_()
            b.grad.zero_()


def main():
    activation_types = [
        "sigmoid", "tanh", "relu"
    ]

    layer_counts = [5, 10, 20]

    for activation_type in activation_types:
        for layer_count in layer_counts:

            print(
                f"\n=== {activation_type} / "
                f"{layer_count} Layers ==="
            )

            ex1(layer_count, activation_type)

    ex2()


if __name__ == "__main__":
    main()