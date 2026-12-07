import torch


def forward(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor
):
    h = x @ w1 + b1
    z = h @ w2 + b2
    return h, z


def loss_function(
    prediction: torch.Tensor,
    target: torch.Tensor
) -> torch.Tensor:
    return ((prediction - target) ** 2).mean()


def update_parameters(
    parameters: list[torch.Tensor],
    learning_rate: float
):
    for parameter in parameters:
        with torch.no_grad():
            parameter -= learning_rate * parameter.grad
            parameter.grad.zero_()

def parameter_info(
    parameter: torch.Tensor,
    name: str
):
    print(f"==={name} Information===")
    print(f"Shape : {parameter.shape}")
    print(f"Gradient Shape: {parameter.grad.shape}")

def forward_new(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor
):
    w = w1 @ w2
    b = b1 @ w2 + b2
    return x @ w + b

def ex1():
    torch.manual_seed(42)

    learning_rate = 0.005
    steps = 200

    input_dimension = 2
    hidden_dimension = 3
    output_dimension = 1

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

    w1 = torch.rand(input_dimension, hidden_dimension, dtype=torch.float32, requires_grad=True)
    b1 = torch.zeros(hidden_dimension, dtype=torch.float32, requires_grad=True)
    w2 = torch.rand(hidden_dimension, output_dimension, dtype=torch.float32, requires_grad=True)
    b2 = torch.zeros(output_dimension, dtype=torch.float32, requires_grad=True)
    parameters = [w1, b1, w2, b2]

    with torch.no_grad():
        h, z = forward(x, w1, b1, w2, b2)
        loss = loss_function(z, target)

    print(f"=== Init Loss ===")
    print(f"Loss    : {loss}")

    for i in range(steps):
        h, z = forward(x, w1, b1, w2, b2)
        loss = loss_function(z, target)
        loss.backward()
        update_parameters(parameters, learning_rate)

        if (i+1) % 20 == 0:
            print(f"=== Step {i+1}===")
            print(f"Loss    : {loss}")

    with torch.no_grad():
        h, z = forward(x, w1, b1, w2, b2)
        loss = loss_function(z, target)

        print(f"=== Final Result ===")
        print(f"Hidden        :{h}")
        print(f"Prediction    :{z}")
        print(f"loss          :{loss}")

        print(f"Same Prediction : {torch.allclose(z, forward_new(x, w1, b1, w2, b2))}")

    new_input = torch.tensor([
        [5.0, 6.0]
    ], dtype=torch.float32)

    new_target = torch.tensor(
        [[29.0]], dtype=torch.float32
    )

    with torch.no_grad():
        h, z = forward(new_input, w1, b1, w2, b2)
        loss = loss_function(z, new_target)
    
        print(f"=== New Input Result ===")
        print(f"Prediction    :{z}")
        
        parameter_info(w1, "w1")
        parameter_info(b1, "b1")
        parameter_info(w2, "w2")
        parameter_info(b2, "b2")

def main():
    ex1()


if __name__ == "__main__":
    main()