import math
import random
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import RMSprop
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


ROOT = Path(__file__).resolve().parent
SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SimpleDS(Dataset):
    def __init__(self, data: np.ndarray, labels: Optional[np.ndarray] = None, aug=None):
        self.x = torch.from_numpy(data).float()
        self.y = None if labels is None else torch.from_numpy(labels).long()
        self.aug = aug

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        img = self.x[idx]
        if self.aug is not None:
            img = self.aug(img)
        if self.y is None:
            return img
        return img, self.y[idx]


class ManualConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.unfold = nn.Unfold(kernel_size=kernel_size, padding=padding, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.unfold(x)  # (B, C*K*K, L)
        weight_flat = self.weight.view(self.out_channels, -1)
        out = torch.einsum("oc,bcl->bol", weight_flat, patches)
        out = out + self.bias.view(1, -1, 1)
        h_out = (x.size(2) + 2 * self.padding - self.kernel_size) + 1
        w_out = (x.size(3) + 2 * self.padding - self.kernel_size) + 1
        return out.view(x.size(0), self.out_channels, h_out, w_out)


class ManualMaxPool2d(nn.Module):
    def __init__(self, kernel_size: int = 2, stride: int = 2):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.unfold = nn.Unfold(kernel_size=kernel_size, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.unfold(x)  # (B, C*K*K, L)
        B, CK, L = patches.shape
        patches = patches.view(B, x.size(1), self.kernel_size * self.kernel_size, L)
        out, _ = patches.max(dim=2)
        h_out = (x.size(2) - self.kernel_size) // self.stride + 1
        w_out = (x.size(3) - self.kernel_size) // self.stride + 1
        return out.view(B, x.size(1), h_out, w_out)


class ScratchNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = ManualConv2d(1, 16, 3, padding=1)
        self.conv2 = ManualConv2d(16, 16, 3, padding=1)
        self.pool1 = ManualMaxPool2d(2, 2)
        self.conv3 = ManualConv2d(16, 32, 3, padding=1)
        self.conv4 = ManualConv2d(32, 32, 3, padding=1)
        self.pool2 = ManualMaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x), inplace=True)
        x = F.relu(self.conv2(x), inplace=True)
        x = self.pool1(x)
        x = F.dropout(x, p=0.25, training=self.training)
        x = F.relu(self.conv3(x), inplace=True)
        x = F.relu(self.conv4(x), inplace=True)
        x = self.pool2(x)
        x = F.dropout(x, p=0.25, training=self.training)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x), inplace=True)
        x = F.dropout(x, p=0.5, training=self.training)
        return self.fc2(x)


def write_label_stats(labels: pd.Series) -> None:
    labels.value_counts().sort_index().reset_index().rename(columns={"index": "label", "label": "count"}).to_csv(ROOT / "1.1.csv", index=False)


def plot_samples(pixels: np.ndarray, labels: np.ndarray) -> None:
    plt.figure(figsize=(6, 6))
    for i in range(16):
        ax = plt.subplot(4, 4, i + 1)
        ax.imshow(pixels[i].reshape(28, 28), cmap="gray")
        ax.set_title(str(labels[i]))
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(ROOT / "1.1_samples.png", dpi=200)
    plt.close()


def save_shapes(train_n: int, split_n: int, val_n: int, test_n: int) -> None:
    pd.DataFrame(
        [
            {"dataset": "train_full", "samples": train_n, "height": 28, "width": 28, "channels": 1},
            {"dataset": "train_split", "samples": split_n, "height": 28, "width": 28, "channels": 1},
            {"dataset": "val_split", "samples": val_n, "height": 28, "width": 28, "channels": 1},
            {"dataset": "test", "samples": test_n, "height": 28, "width": 28, "channels": 1},
        ]
    ).to_csv(ROOT / "1.2.csv", index=False)


def model_stats(model: nn.Module, device: torch.device) -> None:
    rows = []
    dummy = torch.zeros(2, 1, 28, 28, device=device)
    hooks = []

    def register(name, module):
        if len(list(module.children())) > 0:
            return

        def hook(_, __, out):
            shape = str(list(out.shape)) if isinstance(out, torch.Tensor) else "var"
            params = sum(p.numel() for p in module.parameters() if p.requires_grad)
            rows.append({"layer": name, "type": module.__class__.__name__, "output_shape": shape, "params": params})

        hooks.append(module.register_forward_hook(hook))

    for name, module in model.named_modules():
        if name:
            register(name, module)

    model.eval()
    with torch.no_grad():
        model(dummy)
    for hook in hooks:
        hook.remove()
    rows.append({"layer": "total", "type": "Total", "output_shape": "-", "params": sum(p.numel() for p in model.parameters() if p.requires_grad)})
    pd.DataFrame(rows).to_csv(ROOT / "1.3.csv", index=False)


def plot_curves(hist: dict[str, list[float]]) -> None:
    epochs = range(1, len(hist["train_loss"]) + 1)
    plt.figure(figsize=(9, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, hist["train_loss"], label="train")
    plt.plot(epochs, hist["val_loss"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, hist["train_acc"], label="train")
    plt.plot(epochs, hist["val_acc"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("acc")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROOT / "1.4_training.png", dpi=200)
    plt.close()


def train(model: nn.Module, loaders: tuple[DataLoader, DataLoader], device: torch.device, epochs: int = 6) -> dict[str, list[float]]:
    train_loader, val_loader = loaders
    optimizer = RMSprop(model.parameters(), lr=1e-3)
    scheduler = StepLR(optimizer, step_size=3, gamma=0.6)
    criterion = nn.CrossEntropyLoss()
    history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = correct = total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        history["train_loss"].append(loss_sum / total)
        history["train_acc"].append(correct / total)

        model.eval()
        loss_sum = correct = total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss_sum += loss.item() * images.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()
                total += labels.size(0)
        history["val_loss"].append(loss_sum / total)
        history["val_acc"].append(correct / total)
        scheduler.step()
        print(f"epoch {epoch:02d}: train_acc={history['train_acc'][-1]:.4f} val_acc={history['val_acc'][-1]:.4f}")
    return history


def main() -> None:
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(ROOT / "train.csv")
    test_df = pd.read_csv(ROOT / "test.csv")
    x = train_df.drop(columns=["label"]).to_numpy(dtype=np.float32) / 255.0
    y = train_df["label"].to_numpy(dtype=np.int64)
    x_test = test_df.to_numpy(dtype=np.float32) / 255.0
    write_label_stats(train_df["label"])
    plot_samples(x, y)

    x = x.reshape(-1, 1, 28, 28)
    x_test = x_test.reshape(-1, 1, 28, 28)

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(x))
    split = int(len(x) * 0.9)
    train_idx, val_idx = indices[:split], indices[split:]
    save_shapes(len(x), len(train_idx), len(val_idx), len(x_test))

    aug = transforms.Compose([transforms.RandomRotation(8)])
    train_ds = SimpleDS(x[train_idx], y[train_idx], aug=aug)
    val_ds = SimpleDS(x[val_idx], y[val_idx])
    test_ds = SimpleDS(x_test)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512)
    test_loader = DataLoader(test_ds, batch_size=512)

    model = ScratchNet().to(device)
    model_stats(model, device)

    history = train(model, (train_loader, val_loader), device)
    plot_curves(history)

    preds = []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            preds.extend(model(batch).argmax(1).cpu().numpy())
    pd.DataFrame({"ImageId": np.arange(1, len(preds) + 1), "Label": preds}).to_csv(ROOT / "1.4.csv", index=False)


if __name__ == "__main__":
    main()

