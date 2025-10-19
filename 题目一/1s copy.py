import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

torch.manual_seed(42)
np.random.seed(42)


class LSTM(nn.Module):
    def __init__(self, n_feat, hidden):
        super().__init__()
        self.net = nn.LSTM(n_feat, hidden, num_layers=2, dropout=0.2, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        x, _ = self.net(x)
        return self.out(x[:, -1])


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
    samples = len(arr_x) - win
    X = np.stack([arr_x[i : i + win] for i in range(samples)], axis=0)
    y = arr_y[win:]
    return X.astype(np.float32), y.astype(np.float32)


df = pd.read_csv("stock_data.csv", parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
df = df.ffill().bfill()
# df = indicators(df.interpolate().ffill().bfill())
# df = df.dropna().reset_index(drop=True)

fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ax[0].plot(df["Date"], df["Close"], label="Close"); ax[0].legend(loc="upper left")
ax[1].plot(df["Date"], df["Volume"], label="Volume", color="orange"); ax[1].legend(loc="upper left")
fig.tight_layout(); fig.savefig("data_analysis.png", dpi=150); plt.close(fig)

features = df.drop(columns="Date")
feat_names = features.columns.tolist()
scaler_x = MinMaxScaler().fit(features)
scaler_y = MinMaxScaler().fit(df[["Close"]])
scaled_x = scaler_x.transform(features)
scaled_y = scaler_y.transform(df[["Close"]])

pd.concat([df[["Date"]], pd.DataFrame(scaled_x, columns=feat_names)], axis=1).to_csv("1.1.csv", index=False)

seq_len = 30
X, y = make_sequences(scaled_x, scaled_y, seq_len)
n = len(X)
n_train = int(n * 0.7)
n_val = int(n * 0.9)
splits = (slice(None, n_train), slice(n_train, n_val), slice(n_val, None))
sets = [(X[idx], y[idx]) for idx in splits]

def dump_flat(data, target, path):
    cols = [f"t{t+1}_{name}" for t in range(seq_len) for name in feat_names] + ["target"]
    flat = np.concatenate([data.reshape(len(data), -1), target], axis=1)
    pd.DataFrame(flat, columns=cols).to_csv(path, index=False)

dump_flat(*sets[0], "1.2_train.csv")
dump_flat(*sets[1], "1.2_val.csv")
dump_flat(*sets[2], "1.2_test.csv")

train_ds = TensorDataset(torch.from_numpy(sets[0][0]), torch.from_numpy(sets[0][1]))
val_x, val_y = map(torch.from_numpy, sets[1])
test_x, test_y = map(torch.from_numpy, sets[2])

def train(cfg, epochs):
    model = LSTM(X.shape[-1], cfg["hidden"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.L1Loss()
    loader = DataLoader(train_ds, batch_size=cfg["batch"])
    best = float("inf"); best_state = None; hist_t, hist_v = [], []
    for _ in range(epochs):
        model.train()
        run = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step()
            run += loss.item() * len(xb)
        hist_t.append(run / len(train_ds))
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_x), val_y).item()
            print(nn.L1Loss()(model(val_x), val_y).item())
        hist_v.append(val_loss)
        if val_loss < best:
            best = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist_t, hist_v, best

base = {"hidden": 64, "lr": 1e-3, "batch": 32}
model, tr_hist, va_hist, best_val = train(base, 40)

def report(model, tr_hist, va_hist, cfg):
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
    json.dump(
        {
            "framework": "PyTorch",
            "sequence_length": seq_len,
            "features": feat_names,
            "hidden_size": cfg["hidden"],
            "learning_rate": cfg["lr"],
            "batch_size": cfg["batch"],
            "epochs": len(tr_hist),
        },
        open("1.3_model.json", "w"),
        indent=2,
    )
    dates = df["Date"].iloc[seq_len:].reset_index(drop=True)
    test_dates = dates[n_val:]
    plt.figure(figsize=(8, 6))
    plt.subplot(2, 1, 1)
    plt.plot(tr_hist, label="train"); plt.plot(va_hist, label="val"); plt.legend()
    plt.subplot(2, 1, 2)
    plt.plot(test_dates, true_price, label="true")
    plt.plot(test_dates, pred_price, label="pred")
    plt.legend()
    plt.tight_layout()
    plt.savefig("1.4_prediction_plot.png", dpi=150)
    plt.close()
    return metrics

metrics = report(model, tr_hist, va_hist, base)

search = []
for cfg in [base, {"hidden": 48, "lr": 1e-3, "batch": 48}, {"hidden": 96, "lr": 5e-4, "batch": 32}]:
    print(cfg)
    _, _, _, val_loss = train(cfg, 15)
    search.append({**cfg, "best_val_loss": val_loss})
pd.DataFrame(search).to_csv("1.5_optimization_results.csv", index=False)
