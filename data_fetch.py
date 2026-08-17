"""
data_fetch.py
-------------
Pulls free OHLCV (Open/High/Low/Close/Volume) candle data from a crypto
exchange via CCXT. No API key needed for public market data.

FLEXIBILITY NOTE:
This is the ONLY file that changes if you switch asset classes.
- Crypto (BTC/USDT, ETH/USDT, SOL/USDT, ...): works as-is, just change SYMBOL.
- Forex (EUR/USD, etc.): CCXT doesn't cover forex brokers. You'd swap this
  file for a call to a free forex API (e.g. Twelve Data), but keep the
  output shape identical (columns: timestamp, open, high, low, close, volume)
  and every downstream file (features.py, labeling.py, model.py) works
  unchanged.
"""

import ccxt
import pandas as pd
import time


def fetch_ohlcv(
    symbol: str = "BTC/USDT",
    exchange_id: str = "binance",
    timeframe: str = "1h",
    total_candles: int = 5000,
) -> pd.DataFrame:
    """
    Fetch historical OHLCV candles for any symbol the exchange supports.

    symbol: e.g. "BTC/USDT", "ETH/USDT", "SOL/USDT" -- swap freely.
    timeframe: "1m", "5m", "15m", "1h", "4h", "1d" -- swap freely.
    total_candles: how many candles back to pull. CCXT paginates in
        chunks of ~1000, so we loop to get more history than one call allows.
    """
    exchange_class = getattr(ccxt, exchange_id)
    exchange = exchange_class({"enableRateLimit": True})

    all_rows = []
    limit = 1000
    since = None  # None = start from the most recent candles, then page backwards

    # CCXT gives us the most recent `limit` candles per call. To build a
    # deep history we page backwards in time until we have enough rows.
    end_time = exchange.milliseconds()
    ms_per_candle = exchange.parse_timeframe(timeframe) * 1000

    since = end_time - (total_candles * ms_per_candle)

    while len(all_rows) < total_candles:
        batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
        if not batch:
            break  # exchange genuinely has no more data at all
        all_rows.extend(batch)
        new_since = batch[-1][0] + ms_per_candle
        if new_since <= since:
            break  # since isn't advancing -- avoid an infinite loop
        since = new_since
        time.sleep(exchange.rateLimit / 1000)  # respect exchange rate limits
        # NOTE: we intentionally do NOT break just because this batch was
        # smaller than `limit` -- many exchanges (Coinbase included) cap
        # candles-per-request well below `limit` (e.g. 300) but still have
        # much deeper history available if you keep paging backward.
        if since > exchange.milliseconds():
            break  # paged past the current time, nothing more to fetch

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
    df = df.tail(total_candles).reset_index(drop=True)
    return df


if __name__ == "__main__":
    # Quick manual test -- run this file directly to sanity check the pull.
    df = fetch_ohlcv(symbol="BTC/USDT", timeframe="1h", total_candles=2000)
    print(df.head())
    print(df.tail())
    print(f"\nPulled {len(df)} candles from {df['timestamp'].min()} to {df['timestamp'].max()}")
    df.to_csv("raw_ohlcv.csv", index=False)
    print("Saved to raw_ohlcv.csv")