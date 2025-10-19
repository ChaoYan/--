import pandas as pd
import numpy as np
import torch
import torch.nn as nn

df = pd.read_csv('train.csv')

y = df['label'].values.astype(np.longlong)
del df['label']
X = df.values.astype(np.float32)
X = X.reshape(-1, 1, 28, 28)

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride, padding, bias=True):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # 用 Linear 代替 conv 权重
        self.linear = nn.Linear(
            in_channels * kernel_size[0] * kernel_size[1],
            out_channels,
            bias=bias
        )

    def forward(self, x):
        """
        x: [B, C_in, H, W]
        输出: [B, C_out, H_out, W_out]
        """
        B, C, H, W = x.shape
        kH, kW = self.kernel_size
        sH, sW = self.stride
        pH, pW = self.padding

        # padding
        if pH > 0 or pW > 0:
            x = F.pad(x, (pW, pW, pH, pH))

        H_p, W_p = x.shape[2], x.shape[3]

        # 输出尺寸
        H_out = (H_p - kH) // sH + 1
        W_out = (W_p - kW) // sW + 1

        # 提取卷积窗口 (纯循环，不用 unfold)
        patches = []
        for i in range(0, H_out):
            for j in range(0, W_out):
                start_i = i * sH
                start_j = j * sW
                patch = x[:, :,
                start_i: start_i + kH,
                start_j: start_j + kW]
                # [B, C, kH, kW] -> [B, C*kH*kW]
                patches.append(patch.reshape(B, -1))

        # [H_out*W_out, B, C*kH*kW] -> [B, H_out*W_out, C*kH*kW]
        patches = torch.stack(patches, dim=1)

        # Linear 计算: (B, H_out*W_out, C*kH*kW) -> (B, H_out*W_out, C_out)
        out = self.linear(patches)

        # reshape 回图像
        out = out.transpose(1, 2).reshape(B, self.out_channels, H_out, W_out)
        return out

import torch
import torch.nn as nn
import torch.nn.functional as F

class MyMaxPooling2d(nn.Module):
    def __init__(self, kernel_size, stride):
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        """
        x: [B, C, H, W]
        返回: [B, C, H_out, W_out]
        """

        kH, kW = self.kernel_size
        sH, sW = self.stride

        B, C, H_p, W_p = x.shape

        # 输出尺寸
        H_out = (H_p - kH) // sH + 1
        W_out = (W_p - kW) // sW + 1

        # 手动池化
        outputs = []
        for i in range(H_out):
            for j in range(W_out):
                start_i = i * sH
                start_j = j * sW
                patch = x[:, :,
                          start_i : start_i + kH,
                          start_j : start_j + kW]
                # [B, C, kH, kW] -> 求最大值
                pooled = patch.amax(dim=(2, 3))
                outputs.append(pooled)


        out = torch.stack(outputs, dim=-1)  # [B, C, W_out* H_out]
        out = out.reshape(B, C, H_out, W_out)
        return out


import torch
import torch.nn as nn
import torch.nn.functional as F

class MyMaxPooling2dFast(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0, dilation=1):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if stride is None:
            stride = kernel_size
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding)
        if isinstance(dilation, int):
            dilation = (dilation, dilation)

        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, H, W = x.shape
        kH, kW = self.kernel_size
        sH, sW = self.stride
        pH, pW = self.padding
        dH, dW = self.dilation

        # padding
        if pH > 0 or pW > 0:
            x = F.pad(x, (pW, pW, pH, pH), value=float('-inf'))

        H_p, W_p = x.shape[2:]
        H_out = (H_p - (dH * (kH - 1) + 1)) // sH + 1
        W_out = (W_p - (dW * (kW - 1) + 1)) // sW + 1

        # 构造行列索引
        idx_h = torch.arange(0, H_out * sH, sH, device=x.device)
        idx_w = torch.arange(0, W_out * sW, sW, device=x.device)

        # 窗口偏移
        win_h = torch.arange(0, kH * dH, dH, device=x.device)
        win_w = torch.arange(0, kW * dW, dW, device=x.device)

        # 得到所有采样行列索引
        h_idx = idx_h.view(-1, 1) + win_h.view(1, -1)  # [H_out, kH]
        w_idx = idx_w.view(-1, 1) + win_w.view(1, -1)  # [W_out, kW]

        # 利用广播生成所有 patch
        # x: [B, C, H_p, W_p] -> [B, C, H_out, kH, W_out, kW]
        x_patches = x[:, :, h_idx[:, :, None, None], w_idx[None, None, :, :]]
        # 结果形状: [B, C, H_out, kH, W_out, kW]

        # 在池化窗口上取最大值
        out = x_patches.amax(dim=(3, 5))
        return out

import torch
import torch.nn as nn
import torch.nn.functional as F

class LinearConv2dFast(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding)
        if isinstance(dilation, int):
            dilation = (dilation, dilation)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        self.linear = nn.Linear(
            in_channels * kernel_size[0] * kernel_size[1],
            out_channels,
            bias=bias
        )

    def forward(self, x):
        """
        x: [B, C, H, W]
        返回: [B, C_out, H_out, W_out]
        """
        B, C, H, W = x.shape
        kH, kW = self.kernel_size
        sH, sW = self.stride
        pH, pW = self.padding
        dH, dW = self.dilation

        # padding
        if pH > 0 or pW > 0:
            x = F.pad(x, (pW, pW, pH, pH))

        H_p, W_p = x.shape[2:]
        H_out = (H_p - (dH * (kH - 1) + 1)) // sH + 1
        W_out = (W_p - (dW * (kW - 1) + 1)) // sW + 1

        # 构造行列索引
        idx_h = torch.arange(0, H_out * sH, sH, device=x.device)
        idx_w = torch.arange(0, W_out * sW, sW, device=x.device)

        win_h = torch.arange(0, kH * dH, dH, device=x.device)
        win_w = torch.arange(0, kW * dW, dW, device=x.device)

        # 得到所有采样行列索引
        h_idx = idx_h.view(-1, 1) + win_h.view(1, -1)  # [H_out, kH]
        w_idx = idx_w.view(-1, 1) + win_w.view(1, -1)  # [W_out, kW]

        # 提取所有卷积窗口 (利用广播索引)
        # x: [B, C, H_p, W_p] -> [B, C, H_out, kH, W_out, kW]
        patches = x[:, :, h_idx[:, :, None, None], w_idx[None, None, :, :]]

        # 重排维度以准备送入 Linear
        # [B, C, H_out, kH, W_out, kW] -> [B, H_out, W_out, C*kH*kW]
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(B, H_out, W_out, -1)

        # 使用 Linear 层进行卷积操作
        out = self.linear(patches)  # [B, H_out, W_out, C_out]

        # 调整维度: [B, C_out, H_out, W_out]
        out = out.permute(0, 3, 1, 2)
        return out

import time

x = torch.randn(8, 3, 64, 64)

conv_ref = nn.Conv2d(3, 16, (3,3), stride=(1,1), padding=(1,1))
conv_slow = LinearConv2d(3, 16, (3,3), stride=(1,1), padding=(1,1))
conv_fast = LinearConv2dFast(3, 16, (3,3), stride=(1,1), padding=(1,1))

for conv in [conv_ref, conv_fast, conv_slow]:

    t0 = time.time()
    for _ in range(50):
        y = conv(x)

    print(conv.__class__.__name__, round((time.time()-t0)*1000, 2), "ms")


model = nn.Sequential(
    LinearConv2dFast(1, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
    nn.ReLU(),
    MyMaxPooling2dFast(kernel_size=(4, 4), stride=(4, 4)),
    nn.Flatten(),
    nn.Linear(7 * 7 * 32, 10),
)
#
# model = nn.Sequential(
#     nn.Conv2d(1, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
#     nn.ReLU(),
#     nn.MaxPool2d(kernel_size=(4, 4), stride=(4, 4)),
#     nn.Flatten(),
#     nn.Linear(7 * 7 * 32, 10),
# )

train_set = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
opt = torch.optim.Adam(model.parameters())
loss_fn = nn.CrossEntropyLoss()

for epoch in range(10):
    total = 0.0
    total_acc = 0.0
    for x, y in train_loader:
        z = model(x)
        loss = loss_fn(z, y)
        opt.zero_grad()
        loss.backward()
        opt.step()

        total += loss.item()
        total_acc += z.max(1)[1].eq(y).float().mean().item()

    print(epoch, total / len(train_loader), total_acc * 100 / len(train_loader))