import torch
import torch.nn as nn
import torch.nn.functional as F


class MyMaxPool2d(nn.Module):
    def __init__(self, kernel_size, stride, padding):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        ph, pw = self.padding
        kh, kw = self.kernel_size
        sh, sw = self.stride

        # padding
        x = F.pad(x, (pw, pw, ph, ph), mode='constant', value=float('-inf'))

        b, c, h, w = x.shape
        oh = (h - kh) // sh + 1
        ow = (w - kw) // sw + 1

        # 构造滑动窗口索引
        i = torch.arange(0, oh * sh, sh)[:, None] + torch.arange(kh)[None, :]
        j = torch.arange(0, ow * sw, sw)[:, None] + torch.arange(kw)[None, :]

        # 提取所有窗口 (b, c, oh, kh, ow, kw)
        y = x[:, :, i[:, :, None, None], j[None, None, :, :]]

        # 取每个窗口的最大值
        y = y.amax(dim=(-1, -3))  # 在 kh、kw 维度上取最大值

        return y


class MyConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.fc = nn.Linear(in_channels * kernel_size[0] * kernel_size[1], out_channels)

    def forward(self, x):
        ph, pw = self.padding
        kh, kw = self.kernel_size
        sh, sw = self.stride
        x = F.pad(x, (pw, pw, ph, ph))

        b, c, h, w = x.size()

        oh = (h - kh) // sh + 1
        ow = (w - kw) // sw + 1

        i = torch.arange(0, oh * sh, sh)[:,None] + torch.arange(kh)[None, :]
        j = torch.arange(0, ow * sw, sw)[:,None] + torch.arange(kw)[None, :]

        y = x[:, :, i[:, :, None, None], j[None, None, :, :]]  # (b, c, oh, kh, ow, kw)
        y = y.permute(0, 2, 4, 1, 3, 5).reshape(b, oh, ow, -1)
        y = self.fc(y)
        y = y.permute(0, 3, 1, 2)
        return y


if __name__ == "__main__":
    x = torch.randn(1, 3, 4, 4)
    conv = MyConv2d(3, 4, (3, 3), (1, 1), (1, 1))
    print(conv(x).shape)
