import torch
import torch.nn as nn

class FeedForwardNetwork(nn.Module):

    def __init__(self, hidden_dim, intermediate_dim):
        super().__init__()

        self.up_projection = nn.Linear(hidden_dim, intermediate_dim)
        self.a = nn.GELU()
        self.down_projection = nn.Linear(intermediate_dim, hidden_dim)

    def forward(self, x):
        h1 = self.up_projection(x)
        a = self.a(h1)
        h2 = self.down_projection(a)

        return h2


class StackedFFN(nn.Module):

    def __init__(self):
        super().__init__()

        self.ffn1 = FeedForwardNetwork(8, 32)
        self.ffn2 = FeedForwardNetwork(8, 32)

    def forward(self, x):
        h1 = self.ffn1(x)
        h2 = self.ffn2(h1)

        return h2

class MLP(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int
    ):
        super().__init__()

        self.l1 = nn.Linear(input_dim, hidden_dim)
        self.a1 = nn.GELU()

        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.a2 = nn.GELU()

        self.l3 = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        h1 = self.l1(x)
        a1 = self.a1(h1)
        h2 = self.l2(a1)
        a2 = self.a2(h2)
        z = self.l3(a2)

        return z


def loss_function(
    prediction: torch.Tensor,
    target: torch.Tensor
) -> torch.Tensor:

    if (prediction.shape != target.shape): raise ValueError(f"Shape Error")

    loss = torch.mean((prediction - target) ** 2)

    return loss


def update_parameters(
    model: nn.Module,
    learning_rate: float
):
    with torch.no_grad():
        for p in model.parameters():
            p -= learning_rate * p.grad
            p.grad.zero_()


def print_model_info(model: nn.Module):
    print(f"===  Model Structure ===")
    print(model)

    print(f"=== named_modules() ===")
    for name, module in model.named_modules():
        print(f"{name} : {module}")

    print(f"=== named_parameters() ===")
    for name, p in model.named_parameters():
        print(f"{name} : {p.shape}")

    print(f"Total Parameter : {sum(p.numel() for p in model.parameters())}")
    print(f"Memory          : {sum(p.numel() * p.element_size() for p in model.parameters())} bytes")


def train(
    model: nn.Module,
    x: torch.Tensor,
    target: torch.Tensor,
    learning_rate: float,
    steps: int
):
    history = []

    for i in range(steps):
        prediction = model(x)
        loss = loss_function(prediction, target)
        loss.backward()
        history.append(loss.item())
        update_parameters(model, learning_rate)

        if((i+1) % 200 == 0):
            print(f"Step {i+1} loss : {loss}")

    return history


def evaluate(
    model: nn.Module,
    x: torch.Tensor,
    target: torch.Tensor
):

    with torch.no_grad():
        prediction = model(x)
        loss = loss_function(prediction, target)

    print(f"prediction : {prediction.shape}")
    print(f"Loss       : {loss}")

    return prediction, loss.item()


def main():
    torch.manual_seed(42)

    train_x = torch.linspace(
        -3, 3, steps=121
    ).unsqueeze(1)

    train_y = train_x ** 2

    interpolation_x = torch.tensor([
        [-1.275],
        [-0.275],
        [0.275],
        [1.275]
    ], dtype=torch.float32)

    interpolation_y = interpolation_x ** 2

    extrapolation_x = torch.tensor([
        [-4.5],
        [-3.5],
        [3.5],
        [4.5]
    ], dtype=torch.float32)

    extrapolation_y = extrapolation_x ** 2

    input_dim = 1
    hidden_dim = 16
    output_dim = 1

    learning_rate = 0.01
    steps = 2000

    model = MLP(input_dim, hidden_dim, output_dim)

    print_model_info(model)

    history = train(model, train_x, train_y, learning_rate, steps)
    print(f"History Length : {len(history)}")

    print(f"=== Train ===")
    evaluate(model, train_x, train_y)
    print(f"=== Interploation ===")
    evaluate(model, interpolation_x, interpolation_y)
    print(f"=== Extraploation ===")
    evaluate(model, extrapolation_x, extrapolation_y)

    model2 = StackedFFN()
    for named, module in model2.named_modules():
        print(f"{named} : {module}")

    for named, parameter in model2.named_parameters():
        print(f"{named} : {parameter.shape}")

    print(f"Model2 Parameter : {sum(p.numel() for p in model2.parameters())}")
    print(f"Model2 Memory    : {sum(p.numel() * p.element_size() for p in model2.parameters())} bytes")


if __name__ == "__main__":
    main()