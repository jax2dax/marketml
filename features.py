"""
features.py
------------
Converts raw OHLCV into STATIONARY features -- signals whose statistical
distribution doesn't drift as price moves from $20k to $60k etc.
This is the module we discussed: raw prices confuse a neural net,
percentage/ratio-based features don't.

FLEXIBILITY NOTE: this file takes any OHLCV DataFrame (any symbol, any
timeframe) and returns the same feature set. Nothing here is asset-specific.
"""

import pandas as pd
import numpy as np


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Log returns ---
    # "+1.6% move" instead of "$60,000 -> $61,000". Scale-independent.
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))

    # --- Rolling volatility ---
    # Std dev of log returns over a window. High = chaotic, low = compressed.
    for window in [6, 12, 24]:
        df[f"volatility_{window}"] = df["log_return"].rolling(window).std()

    # --- Volume z-score ---
    # Is current volume unusual relative to its recent history?
    vol_mean = df["volume"].rolling(20).mean()
    vol_std = df["volume"].rolling(20).std()
    df["volume_zscore"] = (df["volume"] - vol_mean) / vol_std

    # --- Rolling momentum (multi-period log return) ---
    for window in [3, 6, 12]:
        df[f"momentum_{window}"] = np.log(df["close"] / df["close"].shift(window))

    # --- RSI (Relative Strength Index) ---
    # A stationary, bounded (0-100) measure of recent up-vs-down pressure.
    # Included because it's cheap, free, and bounded -- unlike raw price.
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # --- High-low range (normalized by close) ---
    # Captures intra-candle volatility/indecision, scale-independent.
    df["hl_range"] = (df["high"] - df["low"]) / df["close"]

    # --- Close position within the candle range ---
    # 1.0 = closed at the high (strong buy pressure), 0.0 = closed at the low.
    df["close_position"] = (df["close"] - df["low"]) / (df["high"] - df["low"] + 1e-9)

    # Drop rows with NaNs created by rolling windows (start of the series)
    df = df.dropna().reset_index(drop=True)

    return df


# The exact columns fed into the neural network. Keeping this explicit
# list means model.py's input layer size is always in sync with this file.
FEATURE_COLUMNS = [
    "log_return",
    "volatility_6", "volatility_12", "volatility_24",
    "volume_zscore",
    "momentum_3", "momentum_6", "momentum_12",
    "rsi_14",
    "hl_range",
    "close_position",
]


if __name__ == "__main__":
    df = pd.read_csv("raw_ohlcv.csv")
    feat_df = build_features(df)
    print(feat_df[FEATURE_COLUMNS].describe())
    feat_df.to_csv("features.csv", index=False)
    print(f"\n{len(FEATURE_COLUMNS)} features built. Saved to features.csv")