import torch

x = torch.arange(1, 7).reshape(2, 3)

y = x.transpose(0, 1)

print(x)
print(y)

print(x.shape)
print(y.shape)

x = torch.randn(2, 3, 4)

print(x.transpose(0, 1).shape)
# torch.Size([3, 2, 4])

print(x.transpose(1, 2).shape)
# torch.Size([2, 4, 3])

print(x.transpose(0, 2).shape)
# torch.Size([4, 3, 2])

print(x.transpose(-2, -1).shape)
# torch.Size([2, 4, 3])

x = torch.arange(1, 7).reshape(2, 3)

a = x.reshape(3, 2)
b = x.transpose(0, 1)

x = torch.randn(2, 3, 4)

y = x.permute(2, 0, 1)

print(y.shape)
# torch.Size([4, 2, 3])

x = torch.randn(2, 3, 4)

x.permute(0, 1, 2)  # (2, 3, 4)
x.permute(0, 2, 1)  # (2, 4, 3)
x.permute(2, 1, 0)  # (4, 3, 2)

# x.permute(0, 1)     # 오류: 차원 누락
# x.permute(0, 0, 1)  # 오류: 차원 중복

q = torch.randn(3, 4)
k = torch.randn(3, 4)

k_t = k.transpose(-2, -1)

score = q @ k_t

print(q.shape)      # (3, 4)
print(k.shape)      # (3, 4)
print(k_t.shape)    # (4, 3)
print(score.shape)  # (3, 3)