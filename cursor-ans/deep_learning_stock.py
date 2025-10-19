import os
import random
from typing import Tuple, Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


# Reproducibility
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


# 1.1 数据预处理和技术指标计算
def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Moving Averages
    df["MA5"] = df["Close"].rolling(window=5, min_periods=1).mean()
    df["MA20"] = df["Close"].rolling(window=20, min_periods=1).mean()

    # Bollinger Bands (20, 2)
    rolling_mean = df["Close"].rolling(window=20, min_periods=1).mean()
    rolling_std = df["Close"].rolling(window=20, min_periods=1).std(ddof=0)
    df["BOLL_UPPER"] = rolling_mean + 2 * rolling_std
    df["BOLL_LOWER"] = rolling_mean - 2 * rolling_std

    # RSI (14)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    roll_up = gain.rolling(window=14, min_periods=1).mean()
    roll_down = loss.rolling(window=14, min_periods=1).mean()
    rs = roll_up / (roll_down.replace(0, np.nan))
    df["RSI14"] = 100 - (100 / (1 + rs))
    df["RSI14"] = df["RSI14"].fillna(0)

    return df


def detect_and_clip_outliers(df: pd.DataFrame, cols: List[str], z_thresh: float = 4.0) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        series = df[c].astype(float)
        mean = series.mean()
        std = series.std(ddof=0)
        if std == 0 or np.isnan(std):
            continue
        z = (series - mean) / std
        clipped = series.copy()
        clipped[z > z_thresh] = mean + z_thresh * std
        clipped[z < -z_thresh] = mean - z_thresh * std
        df[c] = clipped
    return df


def standardize_train_fit(train: pd.DataFrame, all_data: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Tuple[float, float]]]:
    stats: Dict[str, Tuple[float, float]] = {}
    train_stats = {}
    for c in feature_cols:
        mu = train[c].mean()
        sigma = train[c].std(ddof=0)
        if sigma == 0 or np.isnan(sigma):
            sigma = 1.0
        stats[c] = (mu, sigma)
        train_stats[c] = (mu, sigma)
    def apply_standardize(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in feature_cols:
            mu, sigma = stats[c]
            out[c] = (out[c] - mu) / sigma
        return out
    return apply_standardize(train), apply_standardize(all_data), stats


def preprocess_and_save(input_csv: str, output_csv_1_1: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    df["Date"] = pd.to_datetime(df["Date"]) if not np.issubdtype(df["Date"].dtype, np.datetime64) else df["Date"]
    df = df.sort_values("Date").reset_index(drop=True)

    # Handle missing by forward/backward fill then drop remaining
    df = df.ffill().bfill()

    # Compute indicators
    df = compute_technical_indicators(df)

    # Outlier clipping on numeric columns
    num_cols = [c for c in df.columns if c != "Date"]
    df = detect_and_clip_outliers(df, num_cols)

    # Train split only for scaler fit (use first 70% by time)
    n = len(df)
    train_end = int(n * 0.7)
    train_df = df.iloc[:train_end].copy()

    feature_cols = [c for c in df.columns if c not in ["Date"]]
    train_std, all_std, stats = standardize_train_fit(train_df, df, feature_cols)
    all_std.insert(0, "Date", df["Date"])  # keep original date for reference

    # Save 1.1.csv
    all_std.to_csv(output_csv_1_1, index=False)
    return all_std


# 1.2 特征工程和数据集划分
def build_sequences(df_std: pd.DataFrame, time_steps: int = 30, target_col: str = "Close") -> Tuple[np.ndarray, np.ndarray, List[str]]:
    # Remove Date for features
    feature_df = df_std.drop(columns=["Date"]).copy()
    feature_cols = list(feature_df.columns)
    target_idx = feature_cols.index(target_col)
    values = feature_df.values.astype(np.float32)
    X_list: List[np.ndarray] = []
    y_list: List[float] = []
    for i in range(time_steps, len(values)):
        X_list.append(values[i - time_steps:i, :])
        y_list.append(values[i, target_idx])
    X = np.stack(X_list)  # (N, T, F)
    y = np.array(y_list, dtype=np.float32)  # (N,)
    return X, y, feature_cols


def temporal_split(X: np.ndarray, y: np.ndarray, ratios=(0.7, 0.2, 0.1)) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    n = len(X)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train + n_val], y[n_train:n_train + n_val]
    X_test, y_test = X[n_train + n_val:], y[n_train + n_val:]
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def save_flattened_sequences(X: np.ndarray, y: np.ndarray, out_csv: str) -> None:
    # Flatten sequences to 2D for CSV: (N, T*F) plus y
    N, T, F = X.shape
    X_flat = X.reshape(N, T * F)
    df = pd.DataFrame(np.concatenate([X_flat, y.reshape(-1, 1)], axis=1))
    df.to_csv(out_csv, index=False)


# 1.3 LSTM模型构建
class StockLSTM(nn.Module):
    def __init__(self, num_features: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=num_features, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        pred = self.fc(last)
        return pred.squeeze(-1)


class SeqDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def mape(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.clip(np.abs(b), 1e-8, None)
    return float(np.mean(np.abs((a - b) / denom)) * 100.0)


def train_one_config(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, feature_dim: int, config: Dict, device: str, save_dir: str, model_tag: str) -> Tuple[Dict, str]:
    set_seed(42)
    train_loader = DataLoader(SeqDataset(X_train, y_train), batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(SeqDataset(X_val, y_val), batch_size=config["batch_size"], shuffle=False)
    test_loader = DataLoader(SeqDataset(X_test, y_test), batch_size=config["batch_size"], shuffle=False)

    model = StockLSTM(num_features=feature_dim, hidden_size=config["hidden_size"], num_layers=2, dropout=config.get("dropout", 0.2)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    best_val = float("inf")
    best_path = os.path.join(save_dir, f"{model_tag}_best.pth")
    train_losses: List[float] = []
    val_losses: List[float] = []

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(xb)
        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                loss = criterion(pred, yb)
                val_loss += float(loss.item()) * len(xb)
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state_dict": model.state_dict(), "config": config}, best_path)

    # Save curves
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="train_loss")
    plt.plot(val_losses, label="val_loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.tight_layout()
    curve_path = os.path.join(save_dir, f"{model_tag}_loss_curve.png")
    plt.savefig(curve_path, dpi=150)
    plt.close()

    # Load best and evaluate on test
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    preds: List[float] = []
    trues: List[float] = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy()
            preds.append(pred)
            trues.append(yb.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)

    metrics = {
        "RMSE": rmse(y_pred, y_true),
        "MAE": mae(y_pred, y_true),
        "MAPE": mape(y_pred, y_true),
        "best_val_mse": best_val,
    }
    return metrics, best_path


def main():
    set_seed(42)
    cwd = os.path.dirname(os.path.abspath(__file__))
    input_csv = os.path.join(cwd, "stock_data.csv")
    out_1_1 = os.path.join(cwd, "1.1.csv")
    out_train = os.path.join(cwd, "1.2_train.csv")
    out_val = os.path.join(cwd, "1.2_val.csv")
    out_test = os.path.join(cwd, "1.2_test.csv")
    out_model_txt = os.path.join(cwd, "1.3_model.txt")
    out_metrics_csv = os.path.join(cwd, "1.4_metrics.csv")
    out_pred_plot = os.path.join(cwd, "1.4_prediction_plot.png")
    out_opt_csv = os.path.join(cwd, "1.5_optimization_results.csv")

    ensure_dir(cwd)

    # 1.1 数据预处理和技术指标计算
    # "执行代码"
    df_std = preprocess_and_save(input_csv, out_1_1)

    # 1.2 特征工程和数据集划分
    # "执行代码"
    TIME_STEPS = 30
    X, y, feature_cols = build_sequences(df_std, time_steps=TIME_STEPS, target_col="Close")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = temporal_split(X, y, ratios=(0.7, 0.2, 0.1))
    save_flattened_sequences(X_train, y_train, out_train)
    save_flattened_sequences(X_val, y_val, out_val)
    save_flattened_sequences(X_test, y_test, out_test)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1.3 LSTM模型构建
    # "执行代码"
    model = StockLSTM(num_features=X.shape[-1], hidden_size=64, num_layers=2, dropout=0.2)
    # Print model structure
    with open(out_model_txt, "w", encoding="utf-8") as f:
        f.write(str(model))

    # 1.4 模型训练与性能评估
    # "执行代码"
    base_config = {"hidden_size": 64, "batch_size": 64, "lr": 1e-3, "epochs": 20, "dropout": 0.2}
    save_dir = cwd
    metrics, best_model_path = train_one_config(
        X_train, y_train, X_val, y_val, X_test, y_test, X.shape[-1], base_config, device, save_dir, model_tag="base"
    )

    # inverse transform predictions vs true for plotting: both currently standardized. For comparison, standardized is fine.
    # Generate prediction plot from best model on test split
    # Re-run quick inference to capture ordered predictions
    loader = DataLoader(SeqDataset(X_test, y_test), batch_size=64, shuffle=False)
    model = StockLSTM(num_features=X.shape[-1], hidden_size=base_config["hidden_size"], num_layers=2, dropout=base_config["dropout"]).to(device)
    ckpt = torch.load(best_model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    preds: List[float] = []
    trues: List[float] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy()
            preds.append(pred)
            trues.append(yb.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)

    # Save metrics CSV
    pd.DataFrame([metrics]).to_csv(out_metrics_csv, index=False)

    # Plot predictions vs true (standardized scale)
    plt.figure(figsize=(8, 4))
    plt.plot(y_true, label="True")
    plt.plot(y_pred, label="Pred")
    plt.legend()
    plt.xlabel("Test index")
    plt.ylabel("Close (standardized)")
    plt.tight_layout()
    plt.savefig(out_pred_plot, dpi=150)
    plt.close()

    # 1.5 超参数优化
    # "执行代码"
    search_space = [
        {"hidden_size": hs, "batch_size": bs, "lr": lr, "epochs": 10, "dropout": 0.2}
        for hs in [32, 64]
        for bs in [32, 64]
        for lr in [1e-3, 5e-4]
    ]
    rows = []
    for i, cfg in enumerate(search_space):
        tag = f"opt_{i}"
        m, path = train_one_config(
            X_train, y_train, X_val, y_val, X_test, y_test, X.shape[-1], cfg, device, save_dir, model_tag=tag
        )
        rows.append({**cfg, **m, "model_path": os.path.basename(path)})
    opt_df = pd.DataFrame(rows)
    opt_df = opt_df.sort_values("RMSE").reset_index(drop=True)
    opt_df.to_csv(out_opt_csv, index=False)

    print("Done. Outputs saved:")
    print("1.1.csv, 1.2_train.csv, 1.2_val.csv, 1.2_test.csv, 1.3_model.txt, 1.4_metrics.csv, 1.4_prediction_plot.png, 1.5_optimization_results.csv")


if __name__ == "__main__":
    main()


