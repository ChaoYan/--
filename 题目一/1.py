import json
import random
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device("cpu")


def clip_outliers(series: pd.Series, factor: float = 1.5) -> pd.Series:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return series.clip(lower, upper)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]
    df["MA5"] = close.rolling(window=5, min_periods=1).mean()
    df["MA20"] = close.rolling(window=20, min_periods=1).mean()
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window=14, min_periods=1).mean()
    avg_loss = loss.rolling(window=14, min_periods=1).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    df["RSI14"] = 100 - (100 / (1 + rs))
    rolling_std = close.rolling(window=20, min_periods=1).std().fillna(0.0)
    df["BB_mid"] = df["MA20"]
    df["BB_upper"] = df["MA20"] + 2 * rolling_std
    df["BB_lower"] = df["MA20"] - 2 * rolling_std
    df["Daily_Return"] = close.pct_change().fillna(0.0)
    return df


def sequences_to_dataframe(X: np.ndarray, y: np.ndarray, feature_names: List[str], save_path: str) -> None:
    samples, time_steps, feats = X.shape
    flat_X = X.reshape(samples, time_steps * feats)
    flat_y = y.reshape(samples, 1)
    columns: List[str] = []
    for t in range(time_steps):
        for name in feature_names:
            columns.append(f"step{t + 1}_{name}")
    columns.append("target")
    df_seq = pd.DataFrame(np.concatenate([flat_X, flat_y], axis=1), columns=columns)
    df_seq.to_csv(save_path, index=False)


class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.lstm(x)
        out = outputs[:, -1, :]
        out = self.dropout(out)
        return self.fc(out)


def train_model(
    config: Dict[str, float],
    epochs: int,
    train_dataset: TensorDataset,
    val_tensors: Tuple[torch.Tensor, torch.Tensor],
    input_size: int,
) -> Tuple[LSTMRegressor, List[float], List[float], float]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = LSTMRegressor(input_size=input_size, hidden_size=int(config["hidden_size"])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]))
    criterion = nn.MSELoss()
    train_loader = DataLoader(train_dataset, batch_size=int(config["batch_size"]), shuffle=True)
    val_x, val_y = val_tensors
    val_x = val_x.to(device)
    val_y = val_y.to(device)
    train_losses: List[float] = []
    val_losses: List[float] = []
    best_state = None
    best_val = float("inf")

    for _ in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_x.size(0)
        epoch_loss /= len(train_dataset)
        train_losses.append(epoch_loss)

        model.eval()
        with torch.no_grad():
            val_pred = model(val_x)
            val_loss = criterion(val_pred, val_y).item()
        val_losses.append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, train_losses, val_losses, best_val


def evaluate_and_save(
    model: nn.Module,
    train_losses: List[float],
    val_losses: List[float],
    config: Dict[str, float],
    feature_names: List[str],
    target_scaler: MinMaxScaler,
    test_tensor_x: torch.Tensor,
    test_tensor_y: torch.Tensor,
    test_dates: pd.Series,
    sequence_length: int,
) -> None:
    model.eval()
    with torch.no_grad():
        preds = model(test_tensor_x.to(device)).cpu().numpy()
    true = test_tensor_y.numpy()
    pred_prices = target_scaler.inverse_transform(preds)
    true_prices = target_scaler.inverse_transform(true)
    rmse = np.sqrt(mean_squared_error(true_prices, pred_prices))
    mae = mean_absolute_error(true_prices, pred_prices)
    mape = np.mean(np.abs((true_prices - pred_prices) / np.maximum(np.abs(true_prices), 1e-8))) * 100
    pd.DataFrame([{"RMSE": rmse, "MAE": mae, "MAPE": mape}]).to_csv("1.4_metrics.csv", index=False)
    torch.save(model.state_dict(), "best_model.h5")
    model_config = {
        "framework": "PyTorch",
        "sequence_length": sequence_length,
        "feature_names": feature_names,
        "hidden_size": int(config["hidden_size"]),
        "num_layers": 2,
        "dropout": 0.2,
        "learning_rate": float(config["lr"]),
        "batch_size": int(config["batch_size"]),
        "epochs": len(train_losses),
    }
    with open("1.3_model.json", "w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2)
    epochs_axis = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 8))
    plt.subplot(2, 1, 1)
    plt.plot(epochs_axis, train_losses, label="Train Loss")
    plt.plot(epochs_axis, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend(loc="upper right")
    plt.subplot(2, 1, 2)
    plt.plot(test_dates, true_prices.flatten(), label="True Close")
    plt.plot(test_dates, pred_prices.flatten(), label="Predicted Close")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig("1.4_prediction_plot.png", dpi=150)
    plt.close()


# 1.1 数据预处理和技术指标计算
"执行代码"

df = pd.read_csv("stock_data.csv", parse_dates=["Date"])
df = df.sort_values("Date").drop_duplicates(subset="Date").reset_index(drop=True)
numeric_cols = [col for col in df.columns if col != "Date"]
df[numeric_cols] = df[numeric_cols].interpolate(method="linear")
df[numeric_cols] = df[numeric_cols].fillna(method="bfill").fillna(method="ffill")
df[numeric_cols] = df[numeric_cols].apply(clip_outliers)
df = compute_indicators(df)
df = df.dropna().reset_index(drop=True)
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(df["Date"], df["Close"], label="Close Price", color="steelblue")
axes[0].set_ylabel("Close")
axes[0].legend(loc="upper left")
axes[1].plot(df["Date"], df["Volume"], label="Volume", color="orange")
axes[1].set_ylabel("Volume")
axes[1].legend(loc="upper left")
axes[1].set_xlabel("Date")
fig.tight_layout()
fig.savefig("data_analysis.png", dpi=150)
plt.close(fig)
feature_df = df.drop(columns=["Date"])
feature_names = feature_df.columns.tolist()
feature_scaler = MinMaxScaler()
scaled_features = feature_scaler.fit_transform(feature_df)
target_scaler = MinMaxScaler()
scaled_target = target_scaler.fit_transform(df[["Close"]])
processed_df = pd.concat(
    [df[["Date"]].reset_index(drop=True), pd.DataFrame(scaled_features, columns=feature_names)],
    axis=1,
)
processed_df.to_csv("1.1.csv", index=False)

# 1.2 特征工程和数据集划分
"执行代码"

sequence_length = 30
X_sequences: List[np.ndarray] = []
y_sequences: List[np.ndarray] = []
for i in range(len(scaled_features) - sequence_length):
    X_sequences.append(scaled_features[i : i + sequence_length])
    y_sequences.append(scaled_target[i + sequence_length])
X_array = np.array(X_sequences, dtype=np.float32)
y_array = np.array(y_sequences, dtype=np.float32)
total_samples = X_array.shape[0]
train_end = int(total_samples * 0.7)
val_end = int(total_samples * 0.9)
X_train = X_array[:train_end]
y_train = y_array[:train_end]
X_val = X_array[train_end:val_end]
y_val = y_array[train_end:val_end]
X_test = X_array[val_end:]
y_test = y_array[val_end:]
sequences_to_dataframe(X_train, y_train, feature_names, "1.2_train.csv")
sequences_to_dataframe(X_val, y_val, feature_names, "1.2_val.csv")
sequences_to_dataframe(X_test, y_test, feature_names, "1.2_test.csv")
train_tensor_x = torch.from_numpy(X_train)
train_tensor_y = torch.from_numpy(y_train)
val_tensor_x = torch.from_numpy(X_val)
val_tensor_y = torch.from_numpy(y_val)
test_tensor_x = torch.from_numpy(X_test)
test_tensor_y = torch.from_numpy(y_test)
train_dataset = TensorDataset(train_tensor_x, train_tensor_y)
target_dates = df["Date"].iloc[sequence_length:].reset_index(drop=True)
test_dates = target_dates[val_end:].reset_index(drop=True)
input_size = X_train.shape[-1]

# 1.3 LSTM模型构建
"执行代码"

base_config = {"hidden_size": 64, "lr": 0.001, "batch_size": 32}
current_config = dict(base_config)
main_epochs = 40

# 1.4 模型训练与性能评估
"执行代码"

current_model, train_history, val_history, current_best_val = train_model(
    current_config,
    epochs=main_epochs,
    train_dataset=train_dataset,
    val_tensors=(val_tensor_x, val_tensor_y),
    input_size=input_size,
)
evaluate_and_save(
    current_model,
    train_history,
    val_history,
    current_config,
    feature_names,
    target_scaler,
    test_tensor_x,
    test_tensor_y,
    test_dates,
    sequence_length,
)

# 1.5 超参数优化
"执行代码"

optimization_records = [
    {
        "hidden_size": current_config["hidden_size"],
        "lr": current_config["lr"],
        "batch_size": current_config["batch_size"],
        "best_val_loss": current_best_val,
        "epochs": main_epochs,
    }
]
search_space = [
    {"hidden_size": 32, "lr": 0.001, "batch_size": 32},
    {"hidden_size": 64, "lr": 0.0005, "batch_size": 32},
    {"hidden_size": 96, "lr": 0.0005, "batch_size": 48},
    {"hidden_size": 128, "lr": 0.0005, "batch_size": 64},
]
for cfg in search_space:
    model_candidate, _, _, val_loss = train_model(
        cfg,
        epochs=15,
        train_dataset=train_dataset,
        val_tensors=(val_tensor_x, val_tensor_y),
        input_size=input_size,
    )
    optimization_records.append(
        {
            "hidden_size": cfg["hidden_size"],
            "lr": cfg["lr"],
            "batch_size": cfg["batch_size"],
            "best_val_loss": val_loss,
            "epochs": 15,
        }
    )
    if val_loss + 1e-6 < current_best_val:
        current_config = dict(cfg)
        current_model, train_history, val_history, current_best_val = train_model(
            current_config,
            epochs=main_epochs,
            train_dataset=train_dataset,
            val_tensors=(val_tensor_x, val_tensor_y),
            input_size=input_size,
        )
        evaluate_and_save(
            current_model,
            train_history,
            val_history,
            current_config,
            feature_names,
            target_scaler,
            test_tensor_x,
            test_tensor_y,
            test_dates,
            sequence_length,
        )
    del model_candidate
pd.DataFrame(optimization_records).to_csv("1.5_optimization_results.csv", index=False)
