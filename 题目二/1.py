import os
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


SEED = 42
DATA_DIR = Path(__file__).resolve().parent


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MNISTDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: Optional[np.ndarray] = None, transform=None):
        self.images = torch.tensor(images, dtype=torch.float32)
        self.labels = None if labels is None else torch.tensor(labels, dtype=torch.long)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image = self.images[idx]
        if self.transform:
            image = self.transform(image)
        if self.labels is None:
            return image
        return image, self.labels[idx]


class CNNModel(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.30),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def summarize_model(model: nn.Module, input_size: tuple[int, int, int], device: torch.device):
    summary_rows = []

    def register_hooks():
        hooks = []
        for name, module in model.named_modules():
            if name == "" or len(list(module.children())) > 0:
                continue

            def hook(module, inputs, outputs, layer_name=name):
                if isinstance(outputs, (list, tuple)):
                    output_shape = str(list(outputs[0].size()))
                else:
                    output_shape = str(list(outputs.size()))
                params = sum(p.numel() for p in module.parameters() if p.requires_grad)
                summary_rows.append({"layer": layer_name, "type": module.__class__.__name__, "output_shape": output_shape, "params": params})

            hooks.append(module.register_forward_hook(hook))
        return hooks

    dummy_input = torch.zeros((1, *input_size), device=device)
    hooks = register_hooks()
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(dummy_input)
    if was_training:
        model.train()
    for hook in hooks:
        hook.remove()
    total_params = sum(p.numel() for p in model.parameters())
    return summary_rows, total_params


def save_label_distribution(labels: pd.Series, output_path: Path) -> None:
    distribution = labels.value_counts().sort_index().reset_index()
    distribution.columns = ["label", "count"]
    distribution.to_csv(output_path, index=False)


def visualize_samples(images: np.ndarray, labels: np.ndarray, vis_path: Path, num_samples: int = 25) -> None:
    plt.figure(figsize=(10, 10))
    grid_size = int(np.sqrt(num_samples))
    for idx in range(num_samples):
        plt.subplot(grid_size, grid_size, idx + 1)
        plt.imshow(images[idx].reshape(28, 28), cmap="gray")
        plt.title(str(labels[idx]))
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(vis_path, dpi=200)
    plt.close()


def build_transforms():
    augmentation = transforms.Compose(
        [
            transforms.RandomRotation(10, fill=0),
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08)),
        ]
    )
    return augmentation


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, device: torch.device, epochs: int = 15):
    criterion = nn.CrossEntropyLoss()
    optimizer = RMSprop(model.parameters(), lr=1e-3, alpha=0.9, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_state = None
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()

        scheduler.step()
        print(f"Epoch {epoch:02d}/{epochs} - Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return history, best_val_acc


def plot_training_curves(history: dict, output_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="Train Acc")
    plt.plot(epochs, history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    # 1.1 数据加载与探索性分析
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)
    print("Missing values in train:", train_df.isnull().sum().sum())
    print("Missing values in test:", test_df.isnull().sum().sum())

    save_label_distribution(train_df["label"], DATA_DIR / "1.1.csv")
    visualize_samples(train_df.drop(columns=["label"]).values / 255.0, train_df["label"].values, DATA_DIR / "1.1_samples.png")

    # 1.2 数据预处理与特征工程
    X = train_df.drop(columns=["label"]).values.astype(np.float32) / 255.0
    y = train_df["label"].values.astype(np.int64)
    X = X.reshape(-1, 1, 28, 28)

    X_test = test_df.values.astype(np.float32) / 255.0
    X_test = X_test.reshape(-1, 1, 28, 28)

    y_one_hot = F.one_hot(torch.tensor(y), num_classes=10).numpy()
    np.save(DATA_DIR / "train_one_hot.npy", y_one_hot)

    num_total = len(X)
    num_train = int(num_total * 0.9)
    indices = np.random.default_rng(SEED).permutation(num_total)
    train_idx, val_idx = indices[:num_train], indices[num_train:]

    train_images, val_images = X[train_idx], X[val_idx]
    train_labels, val_labels = y[train_idx], y[val_idx]

    dimension_info = pd.DataFrame(
        [
            {"dataset": "train_full", "samples": num_total, "height": 28, "width": 28, "channels": 1},
            {"dataset": "train_split", "samples": len(train_images), "height": 28, "width": 28, "channels": 1},
            {"dataset": "val_split", "samples": len(val_images), "height": 28, "width": 28, "channels": 1},
            {"dataset": "test", "samples": len(X_test), "height": 28, "width": 28, "channels": 1},
            {"dataset": "train_one_hot", "samples": y_one_hot.shape[0], "height": 1, "width": y_one_hot.shape[1], "channels": 1},
        ]
    )
    dimension_info.to_csv(DATA_DIR / "1.2.csv", index=False)

    augmentation = build_transforms()
    train_dataset = MNISTDataset(train_images, train_labels, transform=augmentation)
    val_dataset = MNISTDataset(val_images, val_labels, transform=None)
    test_dataset = MNISTDataset(X_test, labels=None, transform=None)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=0)

    # 1.3 CNN模型构建与编译
    model = CNNModel().to(device)
    summary_rows, total_params = summarize_model(model, (1, 28, 28), device)
    summary_df = pd.DataFrame(summary_rows + [{"layer": "total", "type": "Total", "output_shape": "-", "params": total_params}])
    summary_df.to_csv(DATA_DIR / "1.3.csv", index=False)
    print(model)
    print(f"Total trainable parameters: {total_params}")

    # 1.4 模型训练与性能评估
    history, best_val_acc = train_model(model, train_loader, val_loader, device, epochs=15)
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    plot_training_curves(history, DATA_DIR / "1.4_training_curves.png")

    model.eval()
    predictions = []
    with torch.no_grad():
        for images in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            predictions.extend(preds.cpu().numpy())

    submission = pd.DataFrame({"ImageId": np.arange(1, len(predictions) + 1), "Label": predictions})
    submission.to_csv(DATA_DIR / "1.4.csv", index=False)


if __name__ == "__main__":
    main()
