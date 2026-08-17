"""
train.py
---------
Orchestrates the full pipeline: fetch -> features -> labels -> train -> save.

Run this end to end:  python train.py
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from data_fetch import fetch_ohlcv
from features import build_features, FEATURE_COLUMNS
from labeling import triple_barrier_labels
from model import TradingNet

# ---- Config: change these to retarget any symbol/timeframe ----
SYMBOL = "BTC/USDT"
EXCHANGE = "coinbase"
TIMEFRAME = "1h"
TOTAL_CANDLES = 20000
TAKE_PROFIT_PCT = 0.01
STOP_LOSS_PCT = 0.01
MAX_HOLDING_CANDLES = 20
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001


def main():
    print(f"Fetching {TOTAL_CANDLES} {TIMEFRAME} candles for {SYMBOL} from {EXCHANGE}...")
    raw = fetch_ohlcv(SYMBOL, EXCHANGE, TIMEFRAME, TOTAL_CANDLES)

    print("Building stationary features...")
    feat_df = build_features(raw)

    print("Applying triple-barrier labeling...")
    result = triple_barrier_labels(feat_df, TAKE_PROFIT_PCT, STOP_LOSS_PCT, MAX_HOLDING_CANDLES)
    feat_df = feat_df.iloc[: len(result)].copy()
    feat_df["label"] = result["label"].values
    feat_df["bars_held"] = result["bars_held"].values
    # Remap labels {-1, 0, 1} -> {2, 1, 0} to match class indices in model.py
    label_map = {1: 0, 0: 1, -1: 2}
    feat_df["label_idx"] = feat_df["label"].map(label_map)

    print("Class balance:\n", feat_df["label"].value_counts(normalize=True))

    X = feat_df[FEATURE_COLUMNS].values
    y = feat_df["label_idx"].values

    # IMPORTANT: chronological split, not random. Random shuffling would leak
    # future information into training (the model would "see the future"),
    # which is a classic and fatal mistake in financial ML.
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Scale features using ONLY training data statistics, then apply to test --
    # fitting the scaler on test data would also leak information.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    model = TradingNet(input_dim=len(FEATURE_COLUMNS))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Weight the loss inversely to class frequency, so the model is
    # penalized more for getting the RARE class (take-profit) wrong.
    # Without this, take-profit is cheap to ignore since it's uncommon.
    class_counts = np.bincount(y_train, minlength=3)
    class_weights = torch.tensor(len(y_train) / (3 * class_counts), dtype=torch.float32)
    print(f"Class weights (take_profit, timeout, stop_loss): {class_weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)  # applies softmax internally

    print("\nTraining...")
    n_samples = X_train_t.shape[0]
    for epoch in range(EPOCHS):
        model.train()
        permutation = torch.randperm(n_samples)
        epoch_loss = 0.0
        for i in range(0, n_samples, BATCH_SIZE):
            idx = permutation[i:i + BATCH_SIZE]
            batch_x, batch_y = X_train_t[idx], y_train_t[idx]

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                test_logits = model(X_test_t)
                test_preds = torch.argmax(test_logits, dim=1)
                test_acc = (test_preds == y_test_t).float().mean().item()
            print(f"Epoch {epoch+1:3d} | Train Loss: {epoch_loss:.4f} | Test Accuracy: {test_acc:.4f}")

    torch.save(model.state_dict(), "trading_model.pt")
    print("\nModel saved to trading_model.pt")

    # Save test set + predictions for the backtester
    model.eval()
    with torch.no_grad():
        test_probs = torch.softmax(model(X_test_t), dim=1).numpy()

    test_df = feat_df.iloc[split_idx:split_idx + len(X_test)].copy()
    test_df["prob_take_profit"] = test_probs[:, 0]
    test_df["prob_timeout"] = test_probs[:, 1]
    test_df["prob_stop_loss"] = test_probs[:, 2]
    test_df.to_csv("test_predictions.csv", index=False)
    print("Test predictions saved to test_predictions.csv -- ready for backtest.py")


if __name__ == "__main__":
    main()