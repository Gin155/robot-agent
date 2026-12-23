import torch

# 1. Tensor：PyTorch 里装数据的盒子，类似 numpy 数组
x = torch.tensor([1.0, 2.0, 3.0])
print("x =", x)
print("x 的形状:", x.shape)

# 2. 矩阵乘法：神经网络最核心的运算
a = torch.randn(2, 3)   # 随机生成 2 行 3 列
b = torch.randn(3, 2)   # 3 行 2 列
print("a @ b 的形状:", (a @ b).shape)  # 应该是 [2, 2]

# 3. 自动求导：训练模型靠它算梯度
w = torch.tensor(2.0, requires_grad=True)  # 假设 w 是要学的参数
y = w ** 2          # y = w 的平方
y.backward()        # 反向传播，自动算导数
print("w=2 时，y=w^2 的导数是:", w.grad)  # 导数 2w = 4