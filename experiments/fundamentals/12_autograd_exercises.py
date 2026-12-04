import torch

def backward(e: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor): 
    dl_de = 2 * e
    de_dz = 1
    da_dh = w2
    db_dh = w3
    dz_dh = da_dh + db_dh

    dl_dz = dl_de * de_dz
    dl_dh = dl_dz * dz_dh

    return dl_dh


def print_info(name: str, tensor: torch.Tensor):
    print(f"\n==={name} Information===")
    print(f"Value         : {tensor}")
    print(f"requires_grad : {tensor.requires_grad}")
    print(f"is_leaf       : {tensor.is_leaf}")
    print(f"grad_fn       : {tensor.grad_fn}")


def ex1():
    x = torch.tensor(2.0, dtype=torch.float32)
    target = torch.tensor(10.0, dtype=torch.float32)

    w1 = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
    w2 = torch.tensor(2.0, dtype=torch.float32, requires_grad=True)
    w3 = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)

    h = x * w1
    a = h * w2
    b = h * w3
    z = a + b
    e = z - target
    loss = e ** 2

    print(f"=== Forward ===")
    print(f"Hidden     : {h}")
    print(f"Path A     : {a}")
    print(f"Path B     : {b}")
    print(f"Prediction : {z}")
    print(f"Error      : {e}")
    print(f"Loss       : {loss}")

    h.retain_grad()
    a.retain_grad()
    b.retain_grad()
    z.retain_grad()
    e.retain_grad()

    print_info("Input", x)
    print_info("Target", target)
    print_info("Weight 1", w1)
    print_info("Weight 2", w2)
    print_info("Weight 3", w3)
    print_info("Error", e)
    print_info("Loss", loss)
    print_info("Hidden", h)
    print_info("Path A", a)
    print_info("Path B", b)
    print_info("Output", z)

    loss.backward()

    print(f"\n=== Intermediate Gradients ===")
    print(f"Error Gradient      :{e.grad}")
    print(f"Prediction Gradient :{z.grad}")
    print(f"Path A Gradient     :{a.grad}")
    print(f"Path B Gradient     :{b.grad}")
    print(f"Hidden Gradient     :{h.grad}")

    print(f"\n=== Weight Gradients ===")
    print(f"dw1 : {w1.grad}")
    print(f"dw2 : {w2.grad}")
    print(f"dw3 : {w3.grad}")

    print(f"Equal : {torch.equal(h.grad, backward(e, w2, w3))}")

def main():
    ex1()


if __name__ == "__main__":
    main()