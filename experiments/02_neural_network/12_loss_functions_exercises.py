import torch
import torch.nn as nn
import torch.nn.functional as F


def reduce_loss(
    loss: torch.Tensor,
    reduction: str
) -> torch.Tensor:

    if(reduction == 'none'): return loss
    elif(reduction == 'sum'): return loss.sum()
    elif(reduction == 'mean'): return loss.mean()
    else: raise ValueError(f'not valid reduction : {reduction}')

def loss_forward(
    prediction: torch.Tensor,
    target: torch.Tensor,
    loss_type: str,
    reduction: str = "mean",
    delta: float = 1.0
) -> torch.Tensor:

    if(prediction.shape != target.shape): raise ValueError(f'not valid shape : {prediction.shape} and {target.shape}')

    error = prediction - target
    if(loss_type == 'mse'): loss = error ** 2
    elif(loss_type == 'mae'): loss = error.abs()
    elif(loss_type == 'huber'): loss = torch.where(error.abs() <= delta, error ** 2 / 2, delta * (error.abs() - 0.5 * delta))
    
    return reduce_loss(loss, reduction)


def loss_backward(
    prediction: torch.Tensor,
    target: torch.Tensor,
    loss_type: str,
    reduction: str = "mean",
    delta: float = 1.0
) -> torch.Tensor:

    error = prediction - target

    if(loss_type == 'mse'): grad = 2 * error 
    elif(loss_type == 'mae'): grad = torch.sign(error)
    elif(loss_type == 'huber'): grad = torch.where(error.abs() <= delta, error, delta * torch.sign(error))

    if(reduction == 'mean'): grad /= prediction.numel()
    return grad


def builtin_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    loss_type: str,
    reduction: str,
    delta: float
) -> torch.Tensor:

    if(loss_type=='mse'): return F.mse_loss(prediction, target, reduction=reduction)
    elif(loss_type=='mae'): return F.l1_loss(prediction, target, reduction=reduction)
    elif(loss_type=='huber'): return F.huber_loss(prediction, target, delta=delta, reduction=reduction)
    else: raise ValueError(f'not valid loss_type : {loss_type}')

def ex1():

    prediction = torch.tensor([
        [-5.0, -2.0, 0.0],
        [0.5, 2.0, 10.0]
    ], dtype=torch.float32, requires_grad=True)

    target = torch.zeros(2, 3)

    loss_types = ["mse", "mae", "huber"]

    reductions = ["none", "sum", "mean"]

    delta = 1.0

    for loss_type in loss_types:
        for reduction in reductions:

            print(
                f"\n=== {loss_type} / "
                f"{reduction} ==="
            )

            manual_loss = loss_forward(prediction, target, loss_type, reduction, delta)
            function_loss = builtin_loss(prediction, target, loss_type, reduction, delta)

            print(f"Forward result is equal : {torch.allclose(manual_loss, function_loss)}")

            manual_backward = loss_backward(prediction, target, loss_type, reduction, delta)
            if(reduction == 'none') : function_loss.backward(torch.ones_like(manual_loss))
            else: function_loss.backward()

            print(f"Gradient is Equal : {torch.allclose(prediction.grad, manual_backward)}")
            print(f"Gradient Norm : {torch.norm(prediction.grad, p=2)}")

            prediction.grad.zero_()

def ex2():

    x = torch.linspace(-4, 4, steps=41).unsqueeze(1)

    clean_target = 2 * x + 1

    target = clean_target.clone()

    target[5] += 20
    target[20] += 20
    target[35] += 20

    loss_types = ["mse", "mae", "huber"]

    learning_rate = 0.01
    steps = 1000

    for loss_type in loss_types:
        for _ in range(steps):
            torch.manual_seed(42)
            model = nn.Linear(1, 1)
            prediction = model(x)
            loss = loss_forward(prediction, target, loss_type)
            loss.backward()
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter -= learning_rate * parameter.grad
                    parameter.grad.zero_()

        with torch.no_grad():
            print(f"final weight : {model.weight.item()}")
            print(f"final bias : {model.bias.item()}")
            print(f"weight error : {model.weight.item() - 2}")
            print(f"bias error : {model.bias.item() - 1}")

            prediction = model(x)
            loss = loss_forward(prediction, target, loss_type)

            clean_mse = F.mse_loss(
                prediction,
                clean_target
            )

            print(f"clean mse : {clean_mse}")
            



    

def main():
    ex1()
    ex2()


if __name__ == "__main__":
    main()