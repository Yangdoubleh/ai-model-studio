import torch
import torch.nn as nn


class SimpleModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.linear1 = nn.Linear(2, 3)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(3, 1)

    def forward(self, x: torch.Tensor):
        h = self.linear1(x)
        a = self.activation(h)
        z = self.linear2(a)

        return z


def main():
    torch.manual_seed(42)

    model = SimpleModel()

    x = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    prediction = model(x)

    print("=== Model Structure ===")
    print(model)

    print("\n=== Parameters ===")
    for name, param in model.named_parameters():
        print(name, param.shape)

    print("\n=== Modules ===")
    for name, module in model.named_modules():
        print(name, type(module).__name__)

    print("\n=== Prediction ===")
    print(prediction)

    print("\n=== Total Parameters ===")
    print(sum(p.numel() for p in model.parameters()))

    loss = prediction.sum()
    loss.backward()

    print("\n=== Gradients ===")

    for name, param in model.named_parameters():
        print(name, param.grad.shape)

if __name__ == "__main__":
    main()