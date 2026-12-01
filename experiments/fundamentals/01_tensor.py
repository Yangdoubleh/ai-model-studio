
import torch


def print_tensor_info(name, tensor):
    print(f"\n=== {name} ===")
    print(f"Value:\n{tensor}")
    print(f"Shape: {tensor.shape}")
    print(f"Dimensions: {tensor.ndim}")
    print(f"Elements: {tensor.numel()}")
    print(f"Data Type: {tensor.dtype}")
    print(f"Device: {tensor.device}")


def main():
    scalar = torch.tensor(3.0)

    vector = torch.tensor([1.0, 2.0, 3.0])

    matrix = torch.tensor([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ])

    tensor_3d = torch.tensor([
        [[1.0, 2.0], [3.0, 4.0]],
        [[5.0, 6.0], [7.0, 8.0]]
    ])

    print_tensor_info("Scalar", scalar)
    print_tensor_info("Vector", vector)
    print_tensor_info("Matrix", matrix)
    print_tensor_info("3D Tensor", tensor_3d)

    # Transformer 입력 데이터 시뮬레이션
    batch_size = 2
    sequence_length = 4
    hidden_dimension = 8

    x = torch.randn(
        batch_size,
        sequence_length,
        hidden_dimension
    )

    print_tensor_info("Transformer Input", x)

    print("\nFirst Sentence:")
    print(x[0])

    print("\nFirst Token of First Sentence:")
    print(x[0, 0])

    print("\nMemory Usage:")
    print(x.numel() * x.element_size(), "bytes")


if __name__ == "__main__":
    main()
