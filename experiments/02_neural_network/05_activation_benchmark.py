import time

import torch
import torch.nn.functional as F


def activation_forward(
    x: torch.Tensor,
    activation_type: str
) -> torch.Tensor:
    if(activation_type == 'identity'): return x
    elif(activation_type == 'relu'): return torch.relu(x)
    elif(activation_type == 'leaky_relu'): return F.leaky_relu(x, 0.1)
    elif(activation_type == 'sigmoid'): return torch.sigmoid(x)
    elif(activation_type == 'tanh'): return torch.tanh(x)
    elif(activation_type == 'gelu'): return F.gelu(x)
    elif(activation_type == 'silu'): return F.silu(x)
    else : raise ValueError(f"Unknown activation type: {activation_type}")


def create_parameters(
    input_dim: int,
    hidden_dim: int,
    output_dim: int
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:

    weights = []
    biases = []

    w1 = (torch.randn(input_dim, hidden_dim, dtype=torch.float32) * 0.5).requires_grad_(True)
    b1 = torch.zeros(hidden_dim, dtype=torch.float32, requires_grad=True)
    w2 = (torch.randn(hidden_dim, hidden_dim, dtype=torch.float32) * 0.5).requires_grad_(True)
    b2 = torch.zeros(hidden_dim, dtype=torch.float32, requires_grad=True)
    w3 = (torch.randn(hidden_dim, output_dim, dtype=torch.float32) * 0.5).requires_grad_(True)
    b3 = torch.zeros(output_dim, dtype=torch.float32, requires_grad=True)

    weights.append(w1)
    biases.append(b1)
    weights.append(w2)
    biases.append(b2)
    weights.append(w3)
    biases.append(b3)

    return weights, biases


def forward(
    x: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    activation_type: str
) -> torch.Tensor:

    h1= x @ weights[0] + biases[0]
    a1 = activation_forward(h1, activation_type)

    h2 = a1 @ weights[1] + biases[1]
    a2 = activation_forward(h2, activation_type)

    z = a2 @ weights[2] + biases[2]

    return z


def loss_function(
    prediction: torch.Tensor,
    target: torch.Tensor
) -> torch.Tensor:

    # TODO: Shape 검증

    loss = torch.mean((target - prediction) ** 2)
    return loss


def update_parameters(
    parameters: list[torch.Tensor],
    learning_rate: float
):
    with torch.no_grad():
        for p in parameters:
            p -= learning_rate * p.grad
            p.grad.zero_()


def train(
    x: torch.Tensor,
    target: torch.Tensor,
    activation_type: str,
    hidden_dim: int = 16,
    learning_rate: float = 0.001,
    steps: int = 2000
):

    torch.manual_seed(42)

    weights, biases = create_parameters(1, hidden_dim, 1)

    parameters = weights + biases

    history = {
        "loss": [],
        "w1_grad_norm": [],
        "w2_grad_norm": [],
        "w3_grad_norm": []
    }

    start_time = time.perf_counter()

    for i in range(steps):

        z = forward(x, weights, biases, activation_type)
        l = loss_function(z, target)
        l.backward()

        history["loss"].append(l.item())
        history["w1_grad_norm"].append(torch.norm(weights[0].grad, p=2).item())
        history["w2_grad_norm"].append(torch.norm(weights[1].grad, p=2).item())
        history["w3_grad_norm"].append(torch.norm(weights[2].grad, p=2).item())

        update_parameters(parameters, learning_rate)

        if((i+1) % 200 == 0):
            print(f"Stepn {i+1} Loss : {l}")

    elapsed_time = time.perf_counter() - start_time

    with torch.no_grad():
        z = forward(x, weights, biases, activation_type)
        final_loss = loss_function(z, target)

    return {
        "activation": activation_type,
        "weights": weights,
        "biases": biases,
        "history": history,
        "train_loss": final_loss,
        "training_time": elapsed_time
    }


def evaluate(
    x: torch.Tensor,
    target: torch.Tensor,
    result: dict
):
    with torch.no_grad():
        p = forward(x, result["weights"], result["biases"], result["activation"])
        loss = loss_function(p, target)

        result["test_prediction"] = p.item()
        result["test_loss"] = loss.item()

def main():

    train_x = torch.linspace(
        -3, 3, steps=121
    ).unsqueeze(1)

    train_y = train_x ** 2

    test_x = torch.tensor([
        [-4.5],
        [-3.5],
        [-1.25],
        [-0.25],
        [0.25],
        [1.25],
        [3.5],
        [4.5]
    ], dtype=torch.float32)

    test_y = test_x ** 2

    activation_types = [
        "identity",
        "relu",
        "leaky_relu",
        "sigmoid",
        "tanh",
        "gelu",
        "silu"
    ]

    results = []

    for activation_type in activation_types:

        print(f"\n=== {activation_type} ===")

        result = train(train_x, train_y, activation_type)
        evaluate(test_x, test_y, result)

        results.append(result)

    print(f"=== Benchmark Result ===")

    for result in results:
        print(f"\nActivation    : {result["activation"]}")
        print(f"Train Loss    : {result["train_loss"]}")
        print(f"Test Loss     : {result["test_loss"]}")
        print(f"Training Time : {result["training_time"]}s")

    hidden_dimensions = [4, 8, 16, 32, 64]
    for hidden_dimension in hidden_dimensions:
        print(f"\n=== SILU hidden dimension : {hidden_dimension}")

        result = train(train_x, train_y, "silu", hidden_dim = hidden_dimension)
        evaluate(test_x, test_y, result)

        print(f"\nActivation    : {result["activation"]}")
        print(f"Train Loss    : {result["train_loss"]}")
        print(f"Test Loss     : {result["test_loss"]}")
        print(f"Training Time : {result["training_time"]}s")


if __name__ == "__main__":
    main()