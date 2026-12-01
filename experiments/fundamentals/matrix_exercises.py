import torch

def ex1() :
    matrix_A = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)
    matrix_B = torch.arange(1, 7, dtype=torch.float32).reshape(3, 2)
    result = matrix_A @ matrix_B

    print(f"A shape: {matrix_A.shape}")
    print(f"B shape: {matrix_B.shape}")

    print(f"\nMatrix Multiplication (@):\n {result}")
    print(f"\nMatrix Multiplication (matmul):\n {torch.matmul(matrix_A, matrix_B)}")

    print(f"\nResult Shape: {result.shape}")
    print(f"\nMemory: {result.numel() * result.element_size()} bytes")

def ex2():
    x = torch.arange(1,9, dtype=torch.float32).reshape(2, 4)
    w = torch.arange(0.1, 1.3, 0.1, dtype=torch.float32).reshape(4, 3)
    y = x @ w

    print(f"Input Shape  : {x.shape}")
    print(f"Weight Shape : {w.shape}")
    print(f"Output Shape : {y.shape}")

    print(f"\n Output:\n{y}")

    print(f"\nFirst Batch Output:\n{y[0]}")

    print(f"\nTotal Parameters: {w.numel()}")
    print(f"Weight Memory: {w.numel() * w.element_size()} bytes")

def main() :
    ex2()


if __name__ == "__main__":
    main()