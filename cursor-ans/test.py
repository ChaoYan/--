import numpy as np

def sliding_window_2d(arr, window=(2, 2)):
    H, W = arr.shape
    h, w = window

    # 构造行、列索引矩阵
    i0 = np.arange(h)[:, None, None, None] + np.arange(H - h + 1)[None, None, :, None]
    j0 = np.arange(w)[None, :, None, None] + np.arange(W - w + 1)[None, None, None, :]

    # 组合成二维索引网格
    # i0[..., None] 形状 (h, H-h+1, 1)
    # j0[..., None, :] 形状 (1, W-w+1, w)
    X = arr[i0, j0]

    # 输出形状: (H-h+1, W-w+1, h, w)
    return X


arr = np.arange(16).reshape(4,4)
print(arr)


X = sliding_window_2d(arr, (2,2))
print(arr.shape)
print(X.shape)
X = X.reshape(*X.shape[:-2], -1)

print(X.shape)