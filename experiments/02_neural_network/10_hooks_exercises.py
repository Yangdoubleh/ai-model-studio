import torch
import torch.nn as nn
import json

class FeedForwardNetwork(nn.Module):

    def __init__(self, hidden_dim, intermediate_dim):
        super().__init__()

        self.up_projection = nn.Linear(hidden_dim, intermediate_dim)
        self.gelu = nn.GELU()
        self.down_projection = nn.Linear(intermediate_dim, hidden_dim)

    def forward(self, x):
        h1 = self.up_projection(x)
        a = self.gelu(h1)
        y = self.down_projection(a)

        return y


class ModuleListFFN(nn.Module):

    def __init__(
        self,
        hidden_dim,
        intermediate_dim,
        layer_count
    ):
        super().__init__()

        self.layers = nn.ModuleList([FeedForwardNetwork(hidden_dim, intermediate_dim) for _ in range(layer_count)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        
        return x


def tensor_stats(x: torch.Tensor) -> dict:

    detach = x.detach()

    return {
        "shape" : list(detach.shape),
        "mean" : detach.mean().item(),
        "std" : detach.std(unbiased=False).item(),
        "min" : detach.min().item(),
        "max" : detach.max().item(),
        "norm" : torch.norm(detach, p=2).item(),
        "zero_ratio" : (detach==0).float().mean().item()
    }


class ModelInspector:

    def __init__(self, model: nn.Module):
        self.model = model

        self.handles = []

        self.forward_metrics = {}
        self.backward_metrics = {}
        self.parameter_metrics = {}

    def create_forward_hook(self, name: str):

        def hook(module, inputs, output):
            input_info = tensor_stats(inputs[0])
            output_info = tensor_stats(output)

            self.forward_metrics[name] = {
                "input": input_info,
                "output": output_info
            }

        return hook

    def create_backward_hook(self, name: str):

        def hook(module, grad_input, grad_output):
            backward_info = {}
            if(grad_input[0] != None):
                grad_input_info = tensor_stats(grad_input[0])
                backward_info["grad_input"] = grad_input_info
            if(grad_output[0] != None):
                grad_output_info = tensor_stats(grad_output[0])
                backward_info["grad_output"] = grad_output_info

            self.backward_metrics[name] = backward_info
        return hook

    def register_hooks(self):
        for name, module in self.model.named_modules():
            if(isinstance(module, (nn.Linear, nn.GELU))):
                forward_handle = module.register_forward_hook(self.create_forward_hook(name))
                backward_handle = module.register_full_backward_hook(self.create_backward_hook(name))

                self.handles.append(forward_handle)
                self.handles.append(backward_handle)

    def collect_parameter_metrics(self):
        for name, parameter in self.model.named_parameters():
            parameter_info = {}
            value_info = tensor_stats(parameter)
            parameter_info["value"] = value_info
            if (parameter.grad != None):
                gradient_info = tensor_stats(parameter.grad)
                parameter_info["gradient"] = gradient_info
            self.parameter_metrics[name] = parameter_info
    def remove_hooks(self):

        for handle in self.handles:
            handle.remove()

        self.handles.clear()

    def print_metrics(self):
        print(self.forward_metrics)
        print(f"\n{self.backward_metrics}")
        print(f"\n{self.parameter_metrics}")

    def export_metrics(self, file_path: str):
        data = {
            "forward_metrics" : self.forward_metrics,
            "backward_metrics" : self.backward_metrics,
            "parameter_metrics" : self.parameter_metrics
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(
                data,
                f,
                indent=4,
                ensure_ascii=False
            )

def ex1():

    torch.manual_seed(42)

    x = torch.rand(
        2, 4, 8,
        requires_grad=True
    )

    model = ModuleListFFN(
        hidden_dim=8,
        intermediate_dim=32,
        layer_count=4
    )

    inspector = ModelInspector(model)

    inspector.register_hooks()

    try:
        y = model(x)
        loss = y.sum()
        loss.backward()
        inspector.collect_parameter_metrics()
        inspector.print_metrics()
        inspector.export_metrics("model_metrics.json")

    finally:
        inspector.remove_hooks()


def main():
    ex1()


if __name__ == "__main__":
    main()