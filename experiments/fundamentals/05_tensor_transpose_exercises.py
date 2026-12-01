import torch


def ex1():
    x = torch.arange(1, 25, dtype=torch.float32).reshape(2, 3, 4)
    a = x.transpose(0, 1)
    b = x.transpose(1, 2)
    c = x.permute(2, 0, 1)
    d = c.permute(1, 2, 0)
   
    print(f"Original Shape  : {x.shape}")
    print(f"Transpose A     : {a.shape}")
    print(f"Transpose B     : {b.shape}")
    print(f"Permute C       : {c.shape}")
    print(f"Restored D      : {d.shape}")

    print(f"\nOriginal Elements : {x.numel()}")
    print(f"A Elements        : {a.numel()}")
    print(f"B Elements        : {b.numel()}")
    print(f"C Elements        : {c.numel()}")
    print(f"D Elements        : {d.numel()}")

    print(f"\nOriginal Memory : {x.numel() * x.element_size()} bytes")
    print(f"A Memory        : {a.numel() * a.element_size()} bytes")
    print(f"B Memory        : {b.numel() * b.element_size()} bytes")
    print(f"C Memory        : {c.numel() * c.element_size()} bytes")
    print(f"D Memory        : {d.numel() * d.element_size()} bytes")


def ex2():
    q = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
    k = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]], dtype=torch.float32)
    k_t = k.transpose(0, 1)
    score = q @ k_t

    print(f"Query Shape       : {q.shape}")
    print(f"Key Shape         : {k.shape}")
    print(f"Transposed Key    : {k_t.shape}")
    print(f"Score Shape       : {score.shape}")

    print(f"\nAttention Score:\n{score}")

    print(f"\nFirst Query Scores:\n{score[0]}")

    print(f"\nThird Query - Second Key Score:\n{score[2][1]}")

    print(f"\nScore Elements : {score.numel()}")
    print(f"Score Memory   : {score.numel() * score.element_size()} bytes")

def main():
    ex2()


if __name__ == "__main__":
    main()