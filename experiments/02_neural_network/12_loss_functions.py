import torch
import torch.nn.functional as F


def mse_forward(prediction, target):
    return ((prediction - target) ** 2).mean()


def mse_backward(prediction, target):
    return (
        2 * (prediction - target)
        / prediction.numel()
    )


def mae_forward(prediction, target):
    return (prediction - target).abs().mean()


def mae_backward(prediction, target):
    return (
        torch.sign(prediction - target)
        / prediction.numel()
    )


def main():
    prediction = torch.tensor(
        [-3.0, -1.0, 0.0, 1.0, 3.0],
        requires_grad=True
    )

    target = torch.zeros(5)

    mse = mse_forward(prediction, target)
    mse.backward()

    print("=== MSE ===")
    print("Loss:", mse.item())
    print("Autograd:", prediction.grad)
    print(
        "Manual Gradient:",
        mse_backward(prediction, target)
    )

    print(
        "Forward Equal:",
        torch.allclose(
            mse,
            F.mse_loss(prediction, target)
        )
    )

    prediction.grad.zero_()

    mae = mae_forward(prediction, target)
    mae.backward()

    print("\n=== MAE ===")
    print("Loss:", mae.item())
    print("Autograd:", prediction.grad)
    print(
        "Manual Gradient:",
        mae_backward(prediction, target)
    )

    print(
        "Forward Equal:",
        torch.allclose(
            mae,
            F.l1_loss(prediction, target)
        )
    )


if __name__ == "__main__":
    main()