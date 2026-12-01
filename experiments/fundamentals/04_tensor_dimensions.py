import torch


def main():
    x = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)

    print("=== Original Tensor ===")
    print(x)
    print(x.shape)

    print("\n=== Unsqueeze ===")
    print(x.unsqueeze(0).shape)
    print(x.unsqueeze(1).shape)
    print(x.unsqueeze(2).shape)
    print(x.unsqueeze(-1).shape)

    print("\n=== Squeeze ===")
    y = x.unsqueeze(0)

    print(y.shape)
    print(y.squeeze(0).shape)
    print(y.squeeze(1).shape)

    print("\n=== Memory ===")
    print(x.numel() * x.element_size())
    print(y.numel() * y.element_size())


if __name__ == "__main__":
    main()