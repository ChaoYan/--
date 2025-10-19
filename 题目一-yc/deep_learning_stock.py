import itertools
import json
import math
import os
import pickle
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# 1.1 数据预处理和技术指标计算
# 执行代码
OUTPUT_DIR = Path(".")
MPL_CACHE_DIR = OUTPUT_DIR / "mpl_cache"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR.resolve()))
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA_PATH = Path("stock_data.csv")
LOOKBACK = 30

df = (
    pd.read_csv(DATA_PATH, parse_dates=["Date"])
    .sort_values("Date")
    .reset_index(drop=True)
)
# df["Volume"] = df["Volume"].ffill().bfill()
df = df.ffill().bfill()

for col in ["Open", "High", "Low", "Close", "Volume"]:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    if iqr > 0:
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)

close = df["Close"]
df["MA5"] = close.rolling(5, min_periods=5).mean()
df["MA20"] = close.rolling(20, min_periods=20).mean()
delta = close.diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
rs = avg_gain / (avg_loss + 1e-9)
df["RSI14"] = 100 - (100 / (1 + rs))
rolling_std = close.rolling(20, min_periods=20).std()
df["BB_upper"] = df["MA20"] + 2 * rolling_std
df["BB_lower"] = df["MA20"] - 2 * rolling_std
df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / (df["MA20"] + 1e-9)
df["Daily_Return"] = close.pct_change().fillna(0)

feature_cols = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    # "MA5",
    # "MA20",
    # "RSI14",
    # "BB_upper",
    # "BB_lower",
    # "BB_width",
    # "Daily_Return",
]
print(df.shape)
# df = df.dropna(subset=feature_cols).reset_index(drop=True)
# print(df.shape)
feature_scaler = StandardScaler()
scaled_features = feature_scaler.fit_transform(df[feature_cols])
scaled_cols = [f"{c}_scaled" for c in feature_cols]
for idx, col in enumerate(scaled_cols):
    df[col] = scaled_features[:, idx]

target_scaler = StandardScaler()
df["Close_target_scaled"] = target_scaler.fit_transform(df[["Close"]])

df[["Date"] + feature_cols + scaled_cols + ["Close_target_scaled"]].to_csv(
    OUTPUT_DIR / "1.1.csv", index=False
)

with open(OUTPUT_DIR / "feature_scaler.pkl", "wb") as f:
    pickle.dump(feature_scaler, f)
with open(OUTPUT_DIR / "target_scaler.pkl", "wb") as f:
    pickle.dump(target_scaler, f)


# 1.2 特征工程和数据集划分
# 执行代码
feature_array = df[scaled_cols].values.astype(np.float32)
print(feature_array.shape)
target_scaled = df["Close_target_scaled"].values.astype(np.float32)
target_actual = df["Close"].values.astype(np.float32)
dates = df["Date"].values

X = []
y_scaled = []
y_actual = []
y_dates = []
for i in range(len(df) - LOOKBACK):
    X.append(feature_array[i : i + LOOKBACK])
    y_scaled.append(target_scaled[i + LOOKBACK])
    y_actual.append(target_actual[i + LOOKBACK])
    y_dates.append(dates[i + LOOKBACK])
X = np.array(X)
y_scaled = np.array(y_scaled)
y_actual = np.array(y_actual)
y_dates = np.array(y_dates)

n_total = len(X)
train_end = int(n_total * 0.7)
val_end = train_end + int(n_total * 0.2)

splits = {
    "train": (X[:train_end], y_scaled[:train_end], y_actual[:train_end], y_dates[:train_end]),
    "val": (
        X[train_end:val_end],
        y_scaled[train_end:val_end],
        y_actual[train_end:val_end],
        y_dates[train_end:val_end],
    ),
    "test": (X[val_end:], y_scaled[val_end:], y_actual[val_end:], y_dates[val_end:]),
}

flat_cols = [
    f"t{t+1}_{scaled_cols[idx]}"
    for t in range(LOOKBACK)
    for idx in range(len(scaled_cols))
]
for name, (X_split, y_split, y_actual_split, date_split) in splits.items():
    flat = X_split.reshape(len(X_split), -1)
    part_df = pd.DataFrame(flat, columns=flat_cols)
    part_df["target_close_scaled"] = y_split
    part_df["target_close"] = y_actual_split
    part_df["target_date"] = pd.to_datetime(date_split)
    part_df.to_csv(OUTPUT_DIR / f"1.2_{name}.csv", index=False)


# 1.3 LSTM模型构建
# 执行代码
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        return self.fc(out)


input_size = X.shape[-1]
base_params = {"hidden": 64, "batch": 32, "lr": 1e-3, "layers": 2, "dropout": 0.2, "epochs": 30}

with open(OUTPUT_DIR / "1.3_model.txt", "w", encoding="utf-8") as f:
    f.write(str(LSTMModel(input_size, base_params["hidden"], base_params["layers"], base_params["dropout"])))


def make_loader(x_data, y_data, batch, shuffle):
    tensor_x = torch.tensor(x_data, dtype=torch.float32)
    tensor_y = torch.tensor(y_data, dtype=torch.float32).unsqueeze(-1)
    return DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=batch, shuffle=shuffle)


def train_lstm(params, need_history=False):
    model = LSTMModel(input_size, params["hidden"], params["layers"], params["dropout"])
    loaders = {
        "train": make_loader(splits["train"][0], splits["train"][1], params["batch"], True),
        "val": make_loader(splits["val"][0], splits["val"][1], params["batch"], False),
        "test": make_loader(splits["test"][0], splits["test"][1], params["batch"], False),
    }
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])

    history = []
    best_state = None
    best_val = float("inf")
    best_epoch = 0

    for epoch in range(1, params["epochs"] + 1):
        row = {"epoch": epoch}
        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()
            preds_all = []
            targets_all = []
            for xb, yb in loaders[phase]:
                with torch.set_grad_enabled(phase == "train"):
                    preds = model(xb)
                    loss = criterion(preds, yb)
                    if phase == "train":
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                preds_all.append(preds.detach())
                targets_all.append(yb.detach())
            preds_np = torch.cat(preds_all).cpu().numpy().flatten()
            targets_np = torch.cat(targets_all).cpu().numpy().flatten()
            mse = mean_squared_error(targets_np, preds_np)
            mae = mean_absolute_error(targets_np, preds_np)
            row[f"{phase}_loss"] = mse
            row[f"{phase}_mae"] = mae
            if phase == "val" and mse < best_val:
                best_val = mse
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if need_history:
            history.append(row)

    if best_state:
        model.load_state_dict(best_state)

    info = {"val_loss": best_val, "best_epoch": best_epoch}
    if need_history:
        return model, loaders, info, history
    return model, loaders, info


# 1.4 模型训练与性能评估
# 执行代码
model, loaders, train_info, history_rows = train_lstm(base_params, need_history=True)
torch.save(model.state_dict(), OUTPUT_DIR / "best_model.pth")
history_df = pd.DataFrame(history_rows)

test_preds_scaled = []
model.eval()
with torch.no_grad():
    for xb, _ in loaders["test"]:
        test_preds_scaled.append(model(xb).cpu().numpy())
test_preds_scaled = np.concatenate(test_preds_scaled).flatten()
test_actual = splits["test"][2]
test_dates = splits["test"][3]

test_preds_actual = target_scaler.inverse_transform(test_preds_scaled.reshape(-1, 1)).flatten()
metrics = {
    "RMSE": math.sqrt(mean_squared_error(test_actual, test_preds_actual)),
    "MAE": mean_absolute_error(test_actual, test_preds_actual),
    "MAPE": (
        np.mean(
            np.abs(
                (test_actual - test_preds_actual)
                / np.where(np.abs(test_actual) < 1e-6, 1e-6, test_actual)
            )
        )
        * 100
    ),
}
pd.DataFrame([metrics]).to_csv(OUTPUT_DIR / "1.4_metrics.csv", index=False)

plt.subplot(2, 1, 1)
plt.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
plt.plot(history_df["epoch"], history_df["val_loss"], label="Val Loss")
plt.plot(history_df["epoch"], history_df["train_mae"], label="Train MAE")
plt.plot(history_df["epoch"], history_df["val_mae"], label="Val MAE")
plt.legend()
plt.grid(alpha=0.3)
plt.subplot(2, 1, 2)
plt.plot(test_dates, test_actual, label="Actual")
plt.plot(test_dates, test_preds_actual, label="Predicted")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(OUTPUT_DIR / "1.4_prediction_plot.png", dpi=200)
plt.close()

exit()
# 1.5 超参数优化
# 执行代码
search_space = {
    "hidden": [32, 64],
    "batch": [16, 32],
    "lr": [5e-4, 1e-3],
}
results = []
for hidden, batch, lr in itertools.product(search_space["hidden"], search_space["batch"], search_space["lr"]):
    params = {"hidden": hidden, "batch": batch, "lr": lr, "layers": 2, "dropout": 0.2, "epochs": 25}
    model_tmp, loaders_tmp, info_tmp = train_lstm(params, need_history=False)
    preds_list = []
    model_tmp.eval()
    with torch.no_grad():
        for xb, _ in loaders_tmp["test"]:
            preds_list.append(model_tmp(xb).cpu().numpy())
    preds_scaled = np.concatenate(preds_list).flatten()
    y_scaled_true = splits["test"][1]
    results.append(
        {
            "hidden_size": hidden,
            "batch_size": batch,
            "learning_rate": lr,
            "dropout": params["dropout"],
            "num_layers": params["layers"],
            "epochs": params["epochs"],
            "val_loss": info_tmp["val_loss"],
            "test_mse_scaled": mean_squared_error(y_scaled_true, preds_scaled),
            "best_epoch": info_tmp["best_epoch"],
        }
    )

results_df = pd.DataFrame(results).sort_values("val_loss").reset_index(drop=True)
results_df.to_csv(OUTPUT_DIR / "1.5_optimization_results.csv", index=False)

best_params = results_df.iloc[0].to_dict()
with open(OUTPUT_DIR / "1.5_best_params.json", "w", encoding="utf-8") as f:
    json.dump(best_params, f, ensure_ascii=False, indent=2)

