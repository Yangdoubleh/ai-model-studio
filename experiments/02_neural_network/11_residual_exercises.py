import torch
import torch.nn as nn
import json

def tensor_stats(x: torch.Tensor) -> dict:

    detach = x.detach()

    return {
        "shape" : list(detach.shape),
        "mean" : detach.mean().item(),
        "std" : detach.std(unbiased=False).item(),
        "min" : detach.min().item(),
        "max" : detach.max().item(),
        "norm" : torch.norm(detach, p=2).item(),
        "zero_ratio" : (detach==0).float().mean().item(),
        "is_finite": torch.isfinite(detach).all().item()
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

class FeedForwardNetwork(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int
    ):
        super().__init__()

        self.up_projection = nn.Linear(hidden_dim, intermediate_dim)
        self.gelu = nn.GELU()
        self.down_projection = nn.Linear(intermediate_dim, hidden_dim)

    def forward(self, x):
        h1 = self.up_projection(x)
        a = self.gelu(h1)
        y = self.down_projection(a)

        return y

class ResidualFFN(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        use_residual: bool,
        scaling_factor: int
    ):
        super().__init__()

        self.use_residual = use_residual

        self.FFN = FeedForwardNetwork(hidden_dim, intermediate_dim)

        self.scaling_factor = scaling_factor

    def forward(self, x):

        y = self.FFN(x)

        if(self.use_residual): y = x + self.scaling_factor * y

        return y

class StackedFFN(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        layer_count: int,
        use_residual: bool,
        scaling_factor: float
    ):
        super().__init__()

        self.layers = nn.ModuleList([ResidualFFN(hidden_dim, intermediate_dim, use_residual, scaling_factor) for _ in range(layer_count)])

    def forward(self, x):

        for layer in self.layers:
            x = layer(x)

        return x

def run_experiment(
    layer_count: int,
    use_residual: bool,
    scaling_factor: float = 1.0
) -> dict:

    torch.manual_seed(42)

    x = torch.rand(
        2, 4, 8,
        requires_grad=True
    )

    FFN = StackedFFN(8, 32, layer_count, use_residual, scaling_factor)
    
    inspector = ModelInspector(FFN)

    try:
        inspector.register_hooks()

        y = FFN(x)

        loss = y.sum()

        loss.backward()

        inspector.collect_parameter_metrics()

        output_norm = torch.norm(y, p=2).item()
        intput_grad_norm = torch.norm(x.grad, p=2).item()

        first_weight_grad_norm = torch.norm(FFN.layers[0].FFN.up_projection.weight.grad, p=2).item()
        last_weight_grad_norm = torch.norm(FFN.layers[-1].FFN.up_projection.weight.grad, p=2).item()
        is_finite = True
        for parameter in FFN.layers.parameters():
            if(parameter.grad is not None):
                is_finite = is_finite & torch.isfinite(parameter.grad).all().item()

        return {
            "layer_count": layer_count,
            "use_residual": use_residual,
            "scaling_factor": scaling_factor,
            "parameter_count": sum(p.numel() for p in FFN.layers.parameters()),
            "output_norm": output_norm,
            "input_grad_norm": intput_grad_norm,
            "first_weight_grad_norm": first_weight_grad_norm,
            "last_weight_grad_norm": last_weight_grad_norm,
            "gradient_ratio": first_weight_grad_norm / last_weight_grad_norm if last_weight_grad_norm != 0 else None,
            "is_finite": is_finite,
            "forward_metrics": inspector.forward_metrics,
            "backward_metrics": inspector.backward_metrics,
            "parameter_metrics": inspector.parameter_metrics
        }

    finally:

        inspector.remove_hooks()


def main():

    layer_counts = [2, 4, 8, 16, 32]

    results = []

    for layer_count in layer_counts:
        for use_residual in [False, True]:
            result = run_experiment(layer_count, use_residual)

            results.append(result)

    scaling_factors = [0.01, 0.1, 0.5, 1.0, 2.0]
    scaling_results = []

    for scaling_factor in scaling_factors:
        result = run_experiment(32, True, scaling_factor)
        scaling_results.append(result)

    data = {
        "depth_experiments": results,
        "scaling_experiments": scaling_results
    }

    with open("residual_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    main()