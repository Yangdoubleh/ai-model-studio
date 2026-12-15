import torch
import torch.nn as nn


class ListModel(nn.Module):

    def __init__(self, use_module_list: bool):
        super().__init__()

        layers = [
            nn.Linear(4, 4)
            for _ in range(3)
        ]

        if use_module_list:
            self.layers = nn.ModuleList(layers)
        else:
            self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)

        return x


def main():
    x = torch.rand(2, 4)

    for use_module_list in [False, True]:
        torch.manual_seed(42)

        model = ListModel(use_module_list)

        prediction = model(x)
        loss = prediction.sum()

        loss.backward()

        print(f"\n=== ModuleList: {use_module_list} ===")

        print(f"Output Shape: {prediction.shape}")

        total = sum(
            p.numel()
            for p in model.parameters()
        )

        print(f"Registered Parameters: {total}")

        for name, param in model.named_parameters():
            print(name, param.shape)

        print(
            "First Layer Gradient:",
            model.layers[0].weight.grad
        )


if __name__ == "__main__":
    main()