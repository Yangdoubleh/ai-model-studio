import torch
import torch.nn.functional as F


def softmax_forward(x, dim=-1):
    shifted = x - x.amax(
        dim=dim,
        keepdim=True
    )

    exp_x = shifted.exp()

    return exp_x / exp_x.sum(
        dim=dim,
        keepdim=True
    )


def softmax_backward(output, upstream_grad, dim=-1):
    dot = (output * upstream_grad).sum(
        dim=dim,
        keepdim=True
    )

    return output * (upstream_grad - dot)


def main():

    logits = torch.tensor([
        [1.0, 2.0, 3.0]
    ], requires_grad=True)

    target = torch.tensor([1])

    one_hot = F.one_hot(
        target,
        num_classes=3
    ).float()

    probability = softmax_forward(logits)

    # Manual Forward
    manual_loss = -(
        one_hot * probability.log()
    ).sum(dim=-1).mean()

    # Built-in Cross Entropy
    builtin_loss = F.cross_entropy(
        logits,
        target
    )

    builtin_loss.backward()

    with torch.no_grad():

        # Cross Entropy의 Probability Gradient
        probability_grad = -one_hot / probability

        # Softmax를 통한 역전파
        chain_rule_grad = softmax_backward(
            probability,
            probability_grad
        )

        # 결합된 Backward 공식
        combined_grad = probability - one_hot

    print("=== Forward ===")
    print("Probability:", probability)
    print("One-hot:", one_hot)
    print("Manual Loss:", manual_loss.item())
    print("Built-in Loss:", builtin_loss.item())

    print("\n=== Backward ===")
    print("Probability Grad:", probability_grad)
    print("Chain Rule Grad:", chain_rule_grad)
    print("Combined Grad:", combined_grad)
    print("Autograd:", logits.grad)

    print("\n=== Verification ===")
    print(
        "Forward Equal:",
        torch.allclose(manual_loss, builtin_loss)
    )

    print(
        "Chain Rule Equal:",
        torch.allclose(chain_rule_grad, logits.grad)
    )

    print(
        "Combined Grad Equal:",
        torch.allclose(combined_grad, logits.grad)
    )


if __name__ == "__main__":
    main()