import torch
import torch.nn as nn

# 造数据：y = 3x + 2，加一点噪声
x = torch.randn(100, 1)
y = 3 * x + 2 + 0.1 * torch.randn(100, 1)

model = nn.Linear(1, 1)                    # 一个最简单的线性模型
loss_fn = nn.MSELoss()                     # 损失函数：预测和真实差多少
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)  # 优化器：怎么调参数

for epoch in range(100):
    pred = model(x)                        # 前向：预测
    loss = loss_fn(pred, y)                # 算差距
    optimizer.zero_grad()                  # 清空上次的梯度
    loss.backward()                        # 反向：算梯度
    optimizer.step()                       # 按梯度调参数
    if epoch % 20 == 0:
        print(f"第{epoch}轮 loss={loss.item():.4f}")

print("学到的权重 w =", model.weight.item(), "（真实值 3）")
print("学到的偏置 b =", model.bias.item(), "（真实值 2）")