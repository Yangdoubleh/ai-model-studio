import torch
import torch.nn as nn

class ManualMLP(nn.Module):

    def __init__(
        self,
        dimensions: list[int]
    ):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.rand(dimensions[i], dimensions[i+1])) for i in range(len(dimensions) - 1)])
        self.biases = nn.ParameterList([nn.Parameter(torch.rand(dimensions[i+1])) for i in range(len(dimensions) - 1)])
        self.activation = nn.GELU()

    def forward(self, x):

        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            x = x @ weight + bias
            if (i < len(self.weights)) -1 : x = self.activation(x)

        return x

def ex2():
    dimensions = [1, 16, 16, 1]

    model = ManualMLP(dimensions)
    x = torch.rand(121, 1)

    print_model_info(model)

    output = model(x)

    print(f"Output Shape : {output.shape}")

class FeedForwardNetwork(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int
    ):
        super().__init__()

        self.up_projection = nn.Linear(hidden_dim, intermediate_dim)
        self.a = nn.GELU()
        self.down_projection = nn.Linear(intermediate_dim, hidden_dim)

    def forward(self, x):
        h1 = self.up_projection(x)
        a = self.a(h1)
        y = self.down_projection(a)

        return y


class ListFFN(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        layer_count: int
    ):
        super().__init__()

        self.layers = [FeedForwardNetwork(hidden_dim, intermediate_dim) for _ in range(layer_count)]

    def forward(self, x):
        for ffn in self.layers:
            x = ffn(x)
        
        return x


class ModuleListFFN(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        layer_count: int
    ):
        super().__init__()

        self.layers = nn.ModuleList([FeedForwardNetwork(hidden_dim, intermediate_dim) for _ in range(layer_count)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)

        return x

class SequentialFFN(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        layer_count: int
    ):
        super().__init__()

        self.layers = nn.Sequential(*[FeedForwardNetwork(hidden_dim, intermediate_dim) for _ in range(layer_count)])

    def forward(self, x):
        return self.layers(x)


def print_model_info(model: nn.Module):

    print(f"Model : {model}")

    for name, module in model.named_modules():
        print(f"{name or 'root'} : {type(module).__name__}")

    for name, parameter in model.named_parameters():
        print(f"{name} Parameter : {parameter.shape}")

    print(f"Total Parameter  : {sum(p.numel() for p in model.parameters())}")
    print(f"Parameter Tensor : {sum(1 for _ in model.parameters())}")
    print(f"Memory           : {sum(p.numel() * p.element_size() for p in model.parameters())} bytes")
    print(f"named_modules()  : {sum(1 for _ in model.named_modules())}")
    
    pass


def ex1():
    batch_size = 2
    sequence_length = 4
    hidden_dim = 8
    intermediate_dim = 32
    layer_count = 4

    torch.manual_seed(42)

    x = torch.rand(
        batch_size,
        sequence_length,
        hidden_dim
    )

    torch.manual_seed(42)

    list = ListFFN(hidden_dim, intermediate_dim, layer_count)

    torch.manual_seed(42)

    modulelist = ModuleListFFN(hidden_dim, intermediate_dim, layer_count)

    torch.manual_seed(42)

    sequence = SequentialFFN(hidden_dim, intermediate_dim, layer_count)

    y1 = list(x)
    y2 = modulelist(x)
    y3 = sequence(x)

    print(f"ListFFN Output Shape       : {y1.shape}")
    print(f"ModuleListFFN Output Shape : {y2.shape}")
    print(f"SequentialFFN Output Shape : {y3.shape}")

    print(f"List and ModuleList Result     : {torch.allclose(y1, y2)}")
    print(f"ModuleList and Sequence Result : {torch.allclose(y2, y3)}")

    print_model_info(list)
    print_model_info(modulelist)
    print_model_info(sequence)

    loss1 = y1.sum()
    loss2 = y2.sum()
    loss3 = y3.sum()

    loss1.backward()
    loss2.backward()
    loss3.backward()

    print(f"ListFFN First Weight Gradient : {list.layers[0].up_projection.weight.grad.shape}")
    print(f"ListFFN First Bias Gradient   : {list.layers[0].up_projection.bias.grad.shape}")
    print(f"ModelListFFN First Weight Gradient : {modulelist.layers[0].up_projection.weight.grad.shape}")
    print(f"ModelListFFN First Bias Gradient   : {modulelist.layers[0].up_projection.bias.grad.shape}")
    print(f"SequenceFFN First Weight Gradient  : {sequence.layers[0].up_projection.weight.grad.shape}")
    print(f"SequenceFFN First Bias Gradient    : {sequence.layers[0].up_projection.bias.grad.shape}")


def main():
    ex1()
    ex2()


if __name__ == "__main__":
    main()