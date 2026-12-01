import torch


def main():
    a = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    b = torch.tensor([
        [5.0, 6.0],
        [7.0, 8.0]
    ])

    element_wise = a * b
    matrix_result = a @ b
    matmul_result = torch.matmul(a, b)

    print("=== Element-wise ===")
    print(element_wise)

    print("\n=== Matrix Multiplication (@) ===")
    print(matrix_result)

    print("\n=== torch.matmul() ===")
    print(matmul_result)


if __name__ == "__main__":
    main()