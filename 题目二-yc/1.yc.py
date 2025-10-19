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
from myconv import MyConv2d, MyMaxPool2d

model = nn.Sequential(
    MyConv2d(1, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
    nn.ReLU(),
    MyMaxPool2d(kernel_size=(4, 4), stride=(4, 4), padding=(0, 0)),
    nn.Flatten(),
    nn.Linear(7 * 7 * 32, 10),
)

train_set = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
opt = torch.optim.Adam(model.parameters())
loss_fn = nn.CrossEntropyLoss()

for epoch in range(2):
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