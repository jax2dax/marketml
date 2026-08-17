"""
backtest.py
------------
An HONEST backtest -- includes real trading fees and slippage, because a
strategy that looks profitable before costs and unprofitable after costs
is not a strategy, it's an illusion. This is the step almost everyone skips.
"""

import pandas as pd
import numpy as np

TAKER_FEE_PCT = 0.00075       # 0.075% per trade (typical Binance taker fee)
SLIPPAGE_PCT = 0.0005         # 0.05% assumed adverse fill vs theoretical price
CONFIDENCE_THRESHOLD = 0.25   # only trade when model is reasonably confident
TAKE_PROFIT_PCT = 0.02
STOP_LOSS_PCT = 0.01


def run_backtest(df: pd.DataFrame) -> dict:
    """
    df must have: close, high, low, prob_take_profit, prob_stop_loss, label,
    bars_held (i.e. the output of train.py's test_predictions.csv)

    IMPORTANT: trades are NON-OVERLAPPING. A triple-barrier trade can stay
    open for several candles (see bars_held). Real capital can't be in two
    trades at once, so once a trade opens, we skip ahead until it has
    actually resolved before considering the next one. Without this, a
    naive row-by-row backtest compounds phantom capital into overlapping
    trades and produces wildly unrealistic returns.
    """
    df = df.reset_index(drop=True)
    trades = []
    equity = 1.0
    equity_curve = [equity]

    i = 0
    n = len(df)
    while i < n:
        row = df.iloc[i]
        if row["prob_take_profit"] > CONFIDENCE_THRESHOLD and row["prob_take_profit"] > row["prob_stop_loss"]:
            if row["label"] == 1:
                gross_return = TAKE_PROFIT_PCT
            elif row["label"] == -1:
                gross_return = -STOP_LOSS_PCT
            else:
                gross_return = 0.0

            total_cost = 2 * (TAKER_FEE_PCT + SLIPPAGE_PCT)
            net_return = gross_return - total_cost

            equity *= (1 + net_return)
            equity_curve.append(equity)
            trades.append({
                "timestamp": row.get("timestamp", None),
                "gross_return": gross_return,
                "net_return": net_return,
                "outcome": row["label"],
            })

            # Skip ahead past this trade's actual holding period -- capital
            # is tied up until it resolves, so we can't open another trade
            # until then. Falls back to 1 bar if bars_held is missing/zero.
            bars_held = int(row["bars_held"]) if "bars_held" in row and row["bars_held"] > 0 else 1
            i += bars_held
        else:
            i += 1

    trades_df = pd.DataFrame(trades)
    if len(trades_df) == 0:
        return {"error": "No trades met the confidence threshold. Lower CONFIDENCE_THRESHOLD or check model."}

    win_rate = (trades_df["net_return"] > 0).mean()
    total_return = equity - 1.0
    avg_return_per_trade = trades_df["net_return"].mean()

    # Sharpe-style ratio (per-trade, not annualized -- simplified for clarity)
    returns_std = trades_df["net_return"].std()
    sharpe_like = avg_return_per_trade / returns_std if returns_std > 0 else 0.0

    # Max drawdown on the equity curve
    equity_series = pd.Series(equity_curve)
    running_max = equity_series.cummax()
    drawdown = (equity_series - running_max) / running_max
    max_drawdown = drawdown.min()

    return {
        "num_trades": len(trades_df),
        "win_rate": win_rate,
        "total_return_pct": total_return * 100,
        "avg_return_per_trade_pct": avg_return_per_trade * 100,
        "sharpe_like_ratio": sharpe_like,
        "max_drawdown_pct": max_drawdown * 100,
        "final_equity": equity,
    }


if __name__ == "__main__":
    import sys
    # Usage: py backtest.py                       -> uses the neural net's predictions
    #        py backtest.py test_predictions_xgboost.csv -> uses XGBoost's predictions
    filename = sys.argv[1] if len(sys.argv) > 1 else "test_predictions.csv"
    print(f"Backtesting predictions from: {filename}")
    df = pd.read_csv(filename)
    results = run_backtest(df)
    print("\n--- BACKTEST RESULTS (with fees + slippage) ---")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")