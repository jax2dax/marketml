"""
train_xgboost.py
------------------
Same data, same features, same triple-barrier labels as train.py -- but
trained with XGBoost (gradient-boosted decision trees) instead of a neural
net. This was the roadmap's original recommendation for small, noisy
financial tabular data. Run this AFTER train.py has already produced
labeled data, or run standalone -- it re-fetches independently below.

Compare its output to train.py + backtest.py's results directly.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

from data_fetch import fetch_ohlcv
from features import build_features, FEATURE_COLUMNS
from labeling import triple_barrier_labels

# ---- Same config as train.py, kept in sync manually ----
SYMBOL = "BTC/USDT"
EXCHANGE = "coinbase"
TIMEFRAME = "1h"
TOTAL_CANDLES = 20000
TAKE_PROFIT_PCT = 0.01
STOP_LOSS_PCT = 0.01
MAX_HOLDING_CANDLES = 20

LABEL_NAMES = {0: "take_profit", 1: "timeout", 2: "stop_loss"}
RAW_TO_IDX = {1: 0, 0: 1, -1: 2}


def main():
    print(f"Fetching {TOTAL_CANDLES} {TIMEFRAME} candles for {SYMBOL} from {EXCHANGE}...")
    raw = fetch_ohlcv(SYMBOL, EXCHANGE, TIMEFRAME, TOTAL_CANDLES)
    print(f"Actually received {len(raw)} candles (exchange may cap history).")

    feat_df = build_features(raw)
    result = triple_barrier_labels(feat_df, TAKE_PROFIT_PCT, STOP_LOSS_PCT, MAX_HOLDING_CANDLES)
    feat_df = feat_df.iloc[: len(result)].copy()
    feat_df["label"] = result["label"].values
    feat_df["bars_held"] = result["bars_held"].values
    feat_df["label_idx"] = feat_df["label"].map(RAW_TO_IDX)

    print("Class balance:\n", feat_df["label"].value_counts(normalize=True))

    X = feat_df[FEATURE_COLUMNS].values
    y = feat_df["label_idx"].values

    # Same chronological (not random) split as train.py -- no future leakage.
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # XGBoost handles class imbalance via sample_weight rather than a
    # weighted loss function -- same idea as train.py's class_weights.
    class_counts = np.bincount(y_train, minlength=3)
    class_weights = len(y_train) / (3 * class_counts)
    sample_weights = class_weights[y_train]

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,          # shallow trees -- deep trees overfit noisy financial data fast
        learning_rate=0.05,
        subsample=0.8,        # each tree sees 80% of rows -- reduces overfitting
        colsample_bytree=0.8, # each tree sees 80% of features -- reduces overfitting
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
    )

    print("\nTraining XGBoost...")
    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_test, y_test)],
        verbose=20,
    )

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)

    print("\n=== XGBoost Confusion Matrix (rows=actual, cols=predicted) ===")
    cm = confusion_matrix(y_test, preds, labels=[0, 1, 2])
    cm_df = pd.DataFrame(
        cm,
        index=[f"actual_{LABEL_NAMES[i]}" for i in [0, 1, 2]],
        columns=[f"pred_{LABEL_NAMES[i]}" for i in [0, 1, 2]],
    )
    print(cm_df)

    print("\n=== Precision / Recall per class ===")
    print(classification_report(y_test, preds, target_names=[LABEL_NAMES[i] for i in [0, 1, 2]]))

    # Feature importance -- XGBoost gives us this for free, unlike the NN.
    # Shows which of our 11 features the model actually relied on.
    print("=== Feature importance ===")
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print(importance)

    # Save test predictions in the same format backtest.py expects
    test_df = feat_df.iloc[split_idx:split_idx + len(X_test)].copy()
    test_df["prob_take_profit"] = probs[:, 0]
    test_df["prob_timeout"] = probs[:, 1]
    test_df["prob_stop_loss"] = probs[:, 2]
    test_df.to_csv("test_predictions_xgboost.csv", index=False)
    print("\nSaved to test_predictions_xgboost.csv -- run backtest.py pointed at this file to compare.")


if __name__ == "__main__":
    main()