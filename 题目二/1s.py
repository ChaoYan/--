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


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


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

    def register(name: str, module: nn.Module):
        if len(list(module.children())) > 0:
            return

        def hook(_, __, out):
            shape = list(out.shape) if isinstance(out, torch.Tensor) else ["var"]
            params = sum(p.numel() for p in module.parameters() if p.requires_grad)
            rows.append({"layer": name, "type": module.__class__.__name__, "output_shape": str(shape), "params": params})

        hooks.append(module.register_forward_hook(hook))

    for name, module in model.named_modules():
        if name:
            register(name, module)

    model.eval()
    with torch.no_grad():
        model(dummy)
    for h in hooks:
        h.remove()
    rows.append({"layer": "total", "type": "Total", "output_shape": "-", "params": sum(p.numel() for p in model.parameters() if p.requires_grad)})
    pd.DataFrame(rows).to_csv(ROOT / "1.3.csv", index=False)


def plot_curves(hist: dict[str, list[float]]) -> None:
    xs = range(1, len(hist["train_loss"]) + 1)
    plt.figure(figsize=(9, 4))
    plt.subplot(1, 2, 1)
    plt.plot(xs, hist["train_loss"], label="train")
    plt.plot(xs, hist["val_loss"], label="val")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.grid(alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.plot(xs, hist["train_acc"], label="train")
    plt.plot(xs, hist["val_acc"], label="val")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("acc")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROOT / "1.4_training.png", dpi=200)
    plt.close()


def train(model: nn.Module, loaders: tuple[DataLoader, DataLoader], device: torch.device, epochs: int = 5) -> dict[str, list[float]]:
    train_loader, val_loader = loaders
    opt = RMSprop(model.parameters(), lr=1e-3)
    sched = StepLR(opt, step_size=4, gamma=0.5)
    crit = nn.CrossEntropyLoss()
    hist = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = correct = total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        hist["train_loss"].append(loss_sum / total)
        hist["train_acc"].append(correct / total)

        model.eval()
        loss_sum = correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = crit(out, y)
                loss_sum += loss.item() * x.size(0)
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)
        hist["val_loss"].append(loss_sum / total)
        hist["val_acc"].append(correct / total)
        sched.step()
        print(f"epoch {epoch:02d}: train_acc={hist['train_acc'][-1]:.4f} val_acc={hist['val_acc'][-1]:.4f}")
    return hist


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
    idx = rng.permutation(len(x))
    split = int(len(x) * 0.9)
    tr_idx, val_idx = idx[:split], idx[split:]
    save_shapes(len(x), len(tr_idx), len(val_idx), len(x_test))

    aug = transforms.Compose([transforms.RandomRotation(8)])
    train_ds = SimpleDS(x[tr_idx], y[tr_idx], aug)
    val_ds = SimpleDS(x[val_idx], y[val_idx])
    test_ds = SimpleDS(x_test)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512)
    test_loader = DataLoader(test_ds, batch_size=512)

    model = Net().to(device)
    model_stats(model, device)

    hist = train(model, (train_loader, val_loader), device)
    plot_curves(hist)

    preds = []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            preds.extend(model(batch.to(device)).argmax(1).cpu().numpy())
    pd.DataFrame({"ImageId": np.arange(1, len(preds) + 1), "Label": preds}).to_csv(ROOT / "1.4.csv", index=False)


if __name__ == "__main__":
    main()
