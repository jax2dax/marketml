# Crypto/Forex ML Trading Pipeline

## What this is
A full pipeline: pull free market data -> engineer stationary features ->
label with the triple-barrier method -> train a small PyTorch neural net ->
backtest with real fees and slippage.

## Setup (all free)
```bash
pip install -r requirements.txt
```
Run on your own machine or a free Google Colab notebook (Colab gives free GPU,
though this model is small enough to train on CPU in seconds).

## How to run
```bash
python train.py      # fetches data, builds features/labels, trains, saves model
python backtest.py    # runs the honest backtest on the held-out test set
```

## Files
| File | Purpose |
|---|---|
| `data_fetch.py` | Pulls free OHLCV data via CCXT (Binance by default) |
| `features.py` | Converts raw prices into stationary features (log returns, volatility, RSI, etc.) |
| `labeling.py` | Triple-barrier labeling (take-profit / stop-loss / timeout) |
| `model.py` | The neural network -- 11 -> 64 -> 32 -> 3, with dropout |
| `train.py` | Orchestrates the full pipeline and trains the model |
| `backtest.py` | Simulates trades with real fees (0.075%) + slippage (0.05%) |

## Retargeting to a different asset
Change these 3 lines in `train.py`:
```python
SYMBOL = "ETH/USDT"      # any pair the exchange supports
EXCHANGE = "binance"     # any CCXT-supported exchange
TIMEFRAME = "4h"         # "1m" to "1d"
```
For forex, replace `data_fetch.py`'s internals with a call to a free forex
API (Twelve Data, Alpha Vantage) that returns the same column shape
(timestamp, open, high, low, close, volume) -- every other file is unchanged.

## What "success" looks like here, honestly
- A raw directional accuracy around 52-56% is realistic and *expected* -- not a bug.
- The number that actually matters is `backtest.py`'s `total_return_pct`
  and `sharpe_like_ratio` AFTER fees, not raw accuracy.
- If the first backtest is flat or negative, that's the normal starting
  point, not a failure -- it means you now have an honest baseline to
  iterate against (better features, different timeframe, different
  take-profit/stop-loss ratios, more data).
- This is not financial advice, and nothing here guarantees profitability.
  Markets change regime over time (bull/bear/chop), so a model trained on
  one period will degrade on another -- expect to retrain periodically and
  monitor live performance against the backtest.

## Next iterations worth trying
- Swap the NN for XGBoost/LightGBM first (often stronger on this kind of
  noisy tabular data with far less tuning).
- Add order-flow/order-book features if your exchange API exposes them.
- Walk-forward validation (retrain on rolling windows) instead of one static split.
- Position sizing based on model confidence, not fixed bet size.