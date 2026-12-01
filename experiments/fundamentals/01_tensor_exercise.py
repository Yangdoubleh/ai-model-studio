import torch

def ex1():
    tensor = torch.arange(1, 7, dtype=torch.float).reshape(2, 3)
    print(tensor)
    print(f"\nShape: {tensor.shape}")
    print(f"Dimension: {tensor.ndim}")
    print(f"Elements: {tensor.numel()}")
    print(f"Data Type: {tensor.dtype}")
    print(f"Device: {tensor.device}")

def ex2():
    tensor = torch.rand(4, 8, 16, dtype=torch.float32)

    print(tensor.shape)
    print(tensor.numel())
    print(tensor[0].shape)
    print(tensor[1,2])
    print(tensor[1,2].shape)
    print(tensor.numel() * tensor.element_size())

def analyze_tensor(tensor: torch.Tensor):
    memory_byte = tensor.numel() * tensor.element_size()
    print(f"Shape        : {tensor.shape}")
    print(f"Dimensions   : {tensor.ndim}")
    print(f"Elements     : {tensor.numel()}")
    print(f"Data Type    : {tensor.dtype}")
    print(f"Element Size : {tensor.element_size()} bytes")
    print(f"Memory(Byte) : {memory_byte} Byte")
    print(f"Memory(KiB)  : {memory_byte / 1024} KiB")
    print(f"Memory(MiB)  : {memory_byte / 1024**2} MiB")
    print(f"Device       : {tensor.device}")

def ex3():
    tensor = torch.randn(8, 128, 128)
    analyze_tensor(tensor)

def main():
    ex3()

if __name__ == "__main__":
    main()