import torch
import torch.nn as nn
import torch.nn.functional as F

def softmax_forward(
    x: torch.Tensor,
    dim: int = -1,
    stable: bool = True
) -> torch.Tensor:
    if(stable): x = x - x.amax(dim, keepdim=True)

    exp_x = x.exp()

    return exp_x / exp_x.sum(dim, keepdim=True)

def softmax_backward(
    output: torch.Tensor,
    upstream_grad: torch.Tensor,
    dim: int = -1
) -> torch.Tensor:

    if output.shape != upstream_grad.shape:
            raise ValueError(
                f"Shape mismatch: "
                f"{output.shape} != {upstream_grad.shape}"
            )
    
    dot = (output * upstream_grad).sum(dim=dim, keepdim=True)
    
    return output * (upstream_grad - dot)

def reduce_loss(
    loss: torch.Tensor,
    reduction: str
) -> torch.Tensor:
    if(reduction == 'none'): return loss
    elif(reduction == 'sum'): return loss.sum()
    elif(reduction == 'mean'): return loss.mean()
    else: raise ValueError(f'not valid reduction : {reduction}')


def cross_entropy_forward_one_hot(
    logits: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean"
) -> torch.Tensor:

    probability = softmax_forward(logits)

    one_hot = F.one_hot(target, logits[-1].numel()).float()

    cross_entropy = (one_hot * probability.log() * -1).sum(dim=-1)

    # TODO: Class Dimension 합산

    return reduce_loss(cross_entropy, reduction)


def cross_entropy_forward_index(
    logits: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean"
) -> torch.Tensor:

    probability = softmax_forward(logits)

    selected = torch.gather(probability, dim=-1, index=target.unsqueeze(-1))

    cross_entropy = -selected.squeeze(-1).log()

    return reduce_loss(cross_entropy, reduction)


def cross_entropy_backward_chain(
    logits: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean"
) -> torch.Tensor:

    probability = softmax_forward(logits, dim=-1)

    one_hot = F.one_hot(target, logits.shape[-1]).float()

    upstream_grad = (one_hot / probability * -1)

    grad = softmax_backward(probability, upstream_grad)

    if(reduction == 'mean'): grad /= logits.shape[0]

    return grad


def cross_entropy_backward(
    logits: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean"
) -> torch.Tensor:

    probability = torch.softmax(logits, dim=-1)

    y = F.one_hot(target, logits.shape[-1]).float()

    grad = probability - y

    if(reduction == 'mean'): grad /= logits.shape[0]
    
    return grad
    


def ex1():

    logits = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [-1.0, 2.0, 0.5, 1.0],
        [3.0, -2.0, 1.0, 0.0]
    ], dtype=torch.float32, requires_grad=True)

    target = torch.tensor([
        3, 1, 2
    ], dtype=torch.long)

    reductions = ["none", "sum", "mean"]

    for reduction in reductions:

        print(f"\n=== {reduction} ===")

        one_hot_forward = cross_entropy_forward_one_hot(logits, target, reduction)
        index_forward = cross_entropy_forward_index(logits, target, reduction)
        function_forward = F.cross_entropy(logits, target, reduction=reduction)

        print(f"one_hot and index is equal : {torch.allclose(one_hot_forward, index_forward)}")
        print(f"one_hot and function is equal : {torch.allclose(one_hot_forward, function_forward)}")

        if(reduction == 'none') : function_forward.backward(torch.ones_like(function_forward))
        else: function_forward.backward()

        with torch.no_grad():
            chain_grad = cross_entropy_backward_chain(logits, target, reduction)
            combined_grad = cross_entropy_backward(logits, target, reduction)

            print(f"chain_grad and function_grad is equal : {torch.allclose(chain_grad, logits.grad)}")
            print(f"combined_grad and function_grad is equal : {torch.allclose(combined_grad, logits.grad)}")

            print(f"chain_grad    : {chain_grad}")
            print(f"combined_grad : {combined_grad}")
            print(f"function_grad : {logits.grad}")

            print(f"chain_grad sum    : {chain_grad.sum(-1)}")
            print(f"combined_grad sum : {combined_grad.sum(-1)}")
            print(f"function_grad sum : {logits.grad.sum(-1)}")

            logits.grad.zero_()

def predict_result(forward: torch.Tensor):
    return torch.argmax(forward, dim=-1)

def ex2():

    torch.manual_seed(42)

    x0 = torch.randn(30, 2) * 0.3 + torch.tensor([
        -2.0, -1.0
    ])

    x1 = torch.randn(30, 2) * 0.3 + torch.tensor([
        2.0, -1.0
    ])

    x2 = torch.randn(30, 2) * 0.3 + torch.tensor([
        0.0, 2.0
    ])

    x = torch.cat([x0, x1, x2], dim=0)

    target = torch.tensor(
        [0] * 30 + [1] * 30 + [2] * 30,
        dtype=torch.long
    )

    model = nn.Linear(2, 3)

    learning_rate = 0.05
    steps = 500

    history = []

    for step in range(steps):
        forward = model(x)
        ce = cross_entropy_forward_index(forward, target)
        ce.backward()
        
        with torch.no_grad():
            for parameter in model.parameters():
                parameter -= learning_rate * parameter.grad
                parameter.grad.zero_()

        history.append(ce.item())

        predict = predict_result(forward)

        if((step + 1) % 50 == 0):
            print(f"=== Step {step+1}===")
            print(f"Loss     : {ce}")
            print(f"Accuracy : {(predict == target).float().mean().item()}")

    with torch.no_grad():
        forward = model(x)
        predict = predict_result(forward)

        print(f"Final Accuracy : {(predict == target).float().mean().item()}")

        test_x = torch.tensor([
            [-2.5, -1.2],
            [2.3, -0.8],
            [0.1, 2.2]
        ])

        forward = model(test_x)
        predict = predict_result(forward)

        print(f"{predict.float()}")

        pass



def main():
    ex1()
    ex2()

if __name__ == "__main__":
    main()