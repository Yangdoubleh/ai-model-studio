import torch


def main():
    a = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)

    b = torch.tensor([10.0, 20.0, 30.0])

    c = torch.tensor([
        [100.0],
        [200.0]
    ])

    print("=== Broadcasting Example 1 ===")
    print(f"A Shape: {a.shape}")
    print(f"B Shape: {b.shape}")
    print(a + b)

    print("\n=== Broadcasting Example 2 ===")
    print(f"A Shape: {a.shape}")
    print(f"C Shape: {c.shape}")
    print(a + c)


if __name__ == "__main__":
    main()