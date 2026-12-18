import torch
import torch.nn.functional as F

def logsumexp_forward(
    x: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
    stable: bool = True
) -> torch.Tensor:
    if(stable): 
        max_val = x.amax(dim=dim, keepdim=True)
        
        value = (x - max_val).exp().sum(dim=dim, keepdim=True).log() + max_val
        return value if keepdim else value.squeeze(dim)
    return torch.exp(x).sum(dim=dim, keepdim=keepdim).log()

def ex1():

    x = torch.tensor([
        [1.0, 2.0, 3.0],
        [1000.0, 1001.0, 1002.0],
        [-1000.0, -1001.0, -1002.0]
    ], dtype=torch.float32)
    dims = [0, -1]
    for dim in dims:
        keepdim=False
        print(f"=== dim = {dim} ===")
        unstable = logsumexp_forward(x, dim=dim, stable=False, keepdim=keepdim)

        print(f"=== Unstable LogSumExp ===")
        print(f"{unstable}")

        stable = logsumexp_forward(x, dim=dim, stable=True, keepdim=keepdim)
        
        print(f"\n=== Stable LogSumExp ===")
        print(f"{stable}")

        pytorch = torch.logsumexp(x, dim=dim, keepdim=keepdim)
        print(f"\n=== PyTorch LogSumExp ===")
        print(f"{pytorch}")
        
        print(f"\nForward Equal : {torch.allclose(stable, pytorch)}")
        print(f"Unstable Finite : {torch.isfinite(unstable)}")
        print(f"Stable Finite   : {torch.isfinite(stable)}")
        print(f"PyTorch Finite  : {torch.isfinite(pytorch)}")

def log_softmax_forward(
    x: torch.Tensor,
    dim: int = -1,
    stable: bool = True
) -> torch.Tensor:
    max_val = x.amax(dim=dim, keepdim=True)
    exp = (x - max_val).exp()
    if(stable): return x - max_val - exp.sum(dim=dim, keepdim=True).log()
    return (exp / exp.sum(dim=dim, keepdim=True)).log()

def ex2():

    x = torch.tensor([
        [1.0, 2.0, 3.0],
        [1000.0, 0.0, -1000.0],
        [-1000.0, -1001.0, -1002.0]
    ], dtype=torch.float32)

    dims = [0, -1]
    for dim in dims:
        print(f"=== dim = {dim} ===")
        unstable = log_softmax_forward(x, dim, False)
        print(f"=== Unstable Log Softmax ===")
        print(f"{unstable}")
        stable = log_softmax_forward(x, dim, True)
        print(f"\n=== Stable Log Softmax ===")
        print(f"{stable}")
        pytorch = F.log_softmax(x, dim)
        print(f"\n=== PyTorch LogSumExp ===")
        print(f"{pytorch}")
        print(f"Forward Equal : {torch.allclose(stable, pytorch)}")
        print(f"Unstable Finite : {torch.isfinite(unstable)}")
        print(f"Stable Finite   : {torch.isfinite(stable)})")
        print(f"PyTorch Finite  : {torch.isfinite(pytorch)}")
        print(f"Probability Sum : {stable.exp().sum(dim=dim)})")

def reduce_loss(
    loss: torch.Tensor,
    reduction: str
) -> torch.Tensor:
    if(reduction == 'none'): return loss
    elif(reduction == 'sum'): return loss.sum()
    elif(reduction == 'mean'): return loss.mean()
    else: raise ValueError(f'not valid reduction : {reduction}')

def cross_entropy_stable(
    logits: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean"
) -> torch.Tensor:

    ce = -torch.gather(log_softmax_forward(logits), dim=-1, index=target.unsqueeze(-1)).squeeze(-1)

    return reduce_loss(ce, reduction)

def cross_entropy_backward(
    logits: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean"
) -> torch.Tensor:

    probability = torch.softmax(logits, dim=-1)

    y = F.one_hot(target, logits.shape[-1]).to(logits.dtype)

    grad = probability - y

    if(reduction == 'mean'): grad /= logits.shape[0]
    
    return grad

def ex3():

    logits = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [1000.0, 0.0, -1000.0, -2000.0],
        [-1000.0, -1001.0, -1002.0, -1003.0]
    ], dtype=torch.float32, requires_grad=True)

    target = torch.tensor(
        [3, 2, 1],
        dtype=torch.long
    )

    reductions = [
        "none",
        "sum",
        "mean"
    ]

    for reduction in reductions:
        print(f"=== reduction : {reduction} ===")
        manual_loss = cross_entropy_stable(logits, target, reduction)
        pytorch_loss = F.cross_entropy(logits, target, reduction=reduction)

        print(f"Manual Loss  : {manual_loss}")
        print(f"PyTorch Loss : {pytorch_loss}")

        print(f"Forward Equal  : {torch.allclose(manual_loss, pytorch_loss)}")

        with torch.no_grad():
            manual_backward = cross_entropy_backward(logits, target, reduction)
            if(reduction=='none'): pytorch_loss.backward(torch.ones_like(pytorch_loss))
            else: pytorch_loss.backward()
            print(f"Manual Backward  : {manual_backward}")
            print(f"PyTorch Backward : {logits.grad}")
            print(f"Backward Equal : {torch.allclose(manual_backward, logits.grad)}")
            print(f"Manual Loss Finite    : {manual_loss.isfinite()}")
            print(f"Manual Gradient Finite: {manual_backward.isfinite()}")
            print(f"PyTorch Loss Finite    : {pytorch_loss.isfinite()}")
            print(f"PyTorch Gradient Finite: {logits.grad.isfinite()}")
            logits.grad.zero_()

def ex4():

    x = torch.tensor([
        [1.0, 2.0, 3.0],
        [1000.0, 1001.0, 1002.0],
        [-1000.0, -1001.0, -1002.0]
    ], dtype=torch.float32, requires_grad=True)

    LSE = logsumexp_forward(x)

    print(f"LSE Shape : {LSE.shape}")

    loss = LSE.sum()
    loss.backward()
    softmax = torch.softmax(x, dim=-1)

    print(f"\nAuto Gradient :")
    print(f"{x.grad}")
    print(f"\nGradient Equal : {torch.allclose(x.grad, softmax)}")
    print(f"Gradient Sum   : {x.grad.sum(-1)})")

def main():
    #ex1()
    #ex2()
    #ex3()
    ex4()

    
if __name__ == "__main__":
    main()