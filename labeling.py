"""
labeling.py
------------
Triple Barrier Labeling (Marcos Lopez de Prado).

Instead of the naive "will next candle be green or red" label, we simulate
an actual trade from each point in time with three exit conditions:
  - Upper barrier: take-profit hit  -> label = 1
  - Lower barrier: stop-loss hit    -> label = -1
  - Vertical barrier: time runs out -> label = 0

This forces the model to learn setups that survive real trade management,
not just "next tick direction."
"""

import pandas as pd
import numpy as np


def triple_barrier_labels(
    df: pd.DataFrame,
    take_profit_pct: float = 0.02,   # +2%
    stop_loss_pct: float = 0.01,     # -1%
    max_holding_candles: int = 20,   # vertical barrier
) -> pd.DataFrame:
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)
    labels = np.zeros(n)
    bars_held = np.zeros(n, dtype=int)  # how many candles until this trade actually resolved

    for i in range(n - max_holding_candles):
        entry_price = closes[i]
        upper_barrier = entry_price * (1 + take_profit_pct)
        lower_barrier = entry_price * (1 - stop_loss_pct)

        label = 0  # default: vertical barrier (time expires) wins
        resolved_at = max_holding_candles  # default: took the full window
        for j in range(i + 1, min(i + 1 + max_holding_candles, n)):
            if highs[j] >= upper_barrier:
                label = 1
                resolved_at = j - i
                break
            if lows[j] <= lower_barrier:
                label = -1
                resolved_at = j - i
                break
        labels[i] = label
        bars_held[i] = resolved_at

    # Last `max_holding_candles` rows can't look far enough ahead -- trim them.
    return pd.DataFrame({
        "label": labels[: n - max_holding_candles],
        "bars_held": bars_held[: n - max_holding_candles],
    })


if __name__ == "__main__":
    df = pd.read_csv("features.csv")
    result = triple_barrier_labels(df)
    df = df.iloc[: len(result)].copy()
    df["label"] = result["label"].values
    df["bars_held"] = result["bars_held"].values

    print(df["label"].value_counts(normalize=True))
    df.to_csv("labeled.csv", index=False)
    print("Saved to labeled.csv")