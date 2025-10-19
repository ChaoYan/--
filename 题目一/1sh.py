import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

torch.manual_seed(42)
np.random.seed(42)


class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.W = nn.Linear(input_size + hidden_size, 4 * hidden_size)

    def forward(self, x, hc=None):
        x = x.transpose(0, 1)
        seq_len, batch, _ = x.shape
        h, c = (x.new_zeros(batch, self.hidden_size), x.new_zeros(batch, self.hidden_size)) if hc is None else hc
        hs = []
        for t in range(seq_len):
            f, i, g, o = self.W(torch.cat([x[t], h], 1)).chunk(4, 1)
            f, i, o = torch.sigmoid(f), torch.sigmoid(i), torch.sigmoid(o)
            c = f * c + i * torch.tanh(g)
            h = o * torch.tanh(c)
            hs.append(h)
        return torch.stack(hs, 1), (h, c)


class HandLSTM(nn.Module):
    def __init__(self, n_feat, hidden):
        super().__init__()
        self.l1 = SimpleLSTM(n_feat, hidden)
        self.l2 = SimpleLSTM(hidden, hidden)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        x, _ = self.l1(x)
        x, _ = self.l2(x)
        return self.fc(self.drop(x[:, -1]))


def indicators(df):
    close = df["Close"]
    df["MA5"] = close.rolling(5, min_periods=1).mean()
    df["MA20"] = close.rolling(20, min_periods=1).mean()
    delta = close.diff().fillna(0.0)
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    rs = gain.rolling(14, min_periods=1).mean() / (loss.rolling(14, min_periods=1).mean() + 1e-9)
    df["RSI14"] = 100 - 100 / (1 + rs)
    std = close.rolling(20, min_periods=1).std().fillna(0.0)
    df["BB_mid"] = df["MA20"]
    df["BB_upper"] = df["MA20"] + 2 * std
    df["BB_lower"] = df["MA20"] - 2 * std
    df["Daily_Return"] = close.pct_change().fillna(0.0)
    return df


def make_sequences(arr_x, arr_y, win):
    X = np.stack([arr_x[i : i + win] for i in range(len(arr_x) - win)], 0)
    y = arr_y[win:]
    return X.astype(np.float32), y.astype(np.float32)


df = pd.read_csv("stock_data.csv", parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
df = indicators(df.interpolate().ffill().bfill()).dropna().reset_index(drop=True)

fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ax[0].plot(df["Date"], df["Close"], label="Close")
ax[1].plot(df["Date"], df["Volume"], label="Volume", color="orange")
for a in ax:
    a.legend(loc="upper left")
fig.tight_layout()
fig.savefig("data_analysis.png", dpi=150)
plt.close(fig)

features = df.drop(columns="Date")
feat_names = features.columns.tolist()
scaler_x = MinMaxScaler().fit(features)
scaler_y = MinMaxScaler().fit(df[["Close"]])
scaled_x = scaler_x.transform(features)
scaled_y = scaler_y.transform(df[["Close"]])
pd.concat([df[["Date"]], pd.DataFrame(scaled_x, columns=feat_names)], axis=1).to_csv("1.1.csv", index=False)

seq_len = 30
X, y = make_sequences(scaled_x, scaled_y, seq_len)
n_train = int(len(X) * 0.7)
n_val = int(len(X) * 0.9)
train_x, train_y = X[:n_train], y[:n_train]
val_x, val_y = X[n_train:n_val], y[n_train:n_val]
test_x, test_y = X[n_val:], y[n_val:]

cols = [f"t{t + 1}_{name}" for t in range(seq_len) for name in feat_names] + ["target"]
for data, target, path in [
    (train_x, train_y, "1.2_train.csv"),
    (val_x, val_y, "1.2_val.csv"),
    (test_x, test_y, "1.2_test.csv"),
]:
    flat = np.concatenate([data.reshape(len(data), -1), target], 1)
    pd.DataFrame(flat, columns=cols).to_csv(path, index=False)

train_ds = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
val_x = torch.from_numpy(val_x)
val_y = torch.from_numpy(val_y)
test_x = torch.from_numpy(test_x)
test_y = torch.from_numpy(test_y)


def fit(cfg, epochs):
    model = HandLSTM(X.shape[-1], cfg["hidden"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.MSELoss()
    loader = DataLoader(train_ds, batch_size=cfg["batch"])
    best, state, train_hist, val_hist = float("inf"), None, [], []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        train_hist.append(total / len(train_ds))
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_x), val_y).item()
        val_hist.append(val_loss)
        if val_loss < best:
            best, state = val_loss, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, train_hist, val_hist, best


base = {"hidden": 64, "lr": 1e-3, "batch": 32}
model, tr_hist, va_hist, best_val = fit(base, 30)

with torch.no_grad():
    preds = model(test_x).numpy()
true = test_y.numpy()
pred_price = scaler_y.inverse_transform(preds)
true_price = scaler_y.inverse_transform(true)
metrics = {
    "RMSE": np.sqrt(mean_squared_error(true_price, pred_price)),
    "MAE": mean_absolute_error(true_price, pred_price),
    "MAPE": (np.abs((true_price - pred_price) / np.maximum(np.abs(true_price), 1e-8))).mean() * 100,
}
pd.DataFrame([metrics]).to_csv("1.4_metrics.csv", index=False)
torch.save(model.state_dict(), "best_model.h5")
with open("1.3_model.json", "w") as f:
    json.dump(
        {
            "framework": "PyTorch-HandLSTM",
            "sequence_length": seq_len,
            "features": feat_names,
            "hidden_size": base["hidden"],
            "learning_rate": base["lr"],
            "batch_size": base["batch"],
            "epochs": len(tr_hist),
        },
        f,
        indent=2,
    )

dates = df["Date"].iloc[seq_len:].reset_index(drop=True)
test_dates = dates[n_val:]
plt.figure(figsize=(8, 6))
plt.subplot(2, 1, 1)
plt.plot(tr_hist, label="train")
plt.plot(va_hist, label="val")
plt.legend()
plt.subplot(2, 1, 2)
plt.plot(test_dates, true_price, label="true")
plt.plot(test_dates, pred_price, label="pred")
plt.legend()
plt.tight_layout()
plt.savefig("1.4_prediction_plot.png", dpi=150)
plt.close()

loss_fn = nn.MSELoss()
with torch.no_grad():
    baseline = loss_fn(model(val_x), val_y).item()
rows = []
rng = np.random.default_rng(42)
val_np = val_x.numpy()
for name_idx, name in enumerate(feat_names):
    agg = 0.0
    for _ in range(5):
        perturbed = val_np.copy()
        for t in range(seq_len):
            shuffle_idx = rng.permutation(len(perturbed))
            perturbed[:, t, name_idx] = perturbed[shuffle_idx, t, name_idx]
        with torch.no_grad():
            loss = loss_fn(model(torch.from_numpy(perturbed)), val_y).item()
        agg += loss
    delta = agg / 5 - baseline
    rows.append({"feature": name, "baseline_mse": baseline, "permuted_mse": agg / 5, "delta_mse": delta})
pd.DataFrame(rows).sort_values("delta_mse", ascending=False).to_csv("1.6_feature_importance.csv", index=False)

search_cfgs = [
    base,
    {"hidden": 48, "lr": 1e-3, "batch": 48},
    {"hidden": 96, "lr": 5e-4, "batch": 32},
]
records = []
for cfg in search_cfgs:
    _, _, _, val_loss = fit(cfg, 15)
    records.append({**cfg, "best_val_loss": val_loss})
pd.DataFrame(records).to_csv("1.5_optimization_results.csv", index=False)
