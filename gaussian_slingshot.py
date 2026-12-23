import numpy as np
import pandas as pd

# TRADERHQ | GAUSSIAN SLINGSHOT
# Asymmetric Alpha V1
# Stephen Salvatore | VeluxeAI
# Research / Paper Trading


CONFIG = {
    "fast_length": 3,
    "slow_length": 10,
    "signal_length": 16,

    "kernel_lookback": 120,
    "kernel_sigma": 18.0,

    "atr_length": 14,
    "stop_atr": 1.0,
    "reward_risk": 6.0,

    "contraction_ratio": 0.25,
    "expansion_ratio": 0.15,
    "loop_lookback": 12,

    "use_htf": True,
    "htf": "1min",
    "use_zero_line": True,
    "use_acceleration": True,

    "risk_per_trade": 50.0,
    "account_balance": 10000.0,
    "point_value": 2.0,  # MNQ
    "tick_size": 0.25,
    "quantity_step": 1.0,
    "max_quantity": 10,

    "commission_per_side": 0.75,
    "slippage_ticks": 1,

    "max_daily_loss": 250.0,
    "max_trade_bars": 0,
    "cooldown_bars": 3,

    "allow_longs": True,
    "allow_shorts": True,
}


def ema(series, length):
    return series.ewm(
        span=length,
        adjust=False
    ).mean()


def gaussian_kernel(series, lookback, sigma):
    """
    Causal Nadaraya-Watson regression.
    Uses only current and historical prices.
    """

    distances = np.arange(lookback)

    weights = np.exp(
        -(distances ** 2) / (2 * sigma ** 2)
    )

    weights /= weights.sum()

    return series.rolling(lookback).apply(
        lambda x: np.dot(x[::-1], weights),
        raw=True
    )


def calculate_atr(df, length):

    previous_close = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    return tr.ewm(
        alpha=1 / length,
        adjust=False,
        min_periods=length
    ).mean()


def calculate_indicators(df, cfg):

    df = df.copy()

    # Original Slingshot MACD core

    df["macd"] = (
        ema(df["close"], cfg["fast_length"])
        - ema(df["close"], cfg["slow_length"])
    )

    df["signal"] = ema(
        df["macd"], cfg["signal_length"]
    )

    df["spread"] = df["macd"] - df["signal"]

    # Momentum intelligence

    df["velocity"] = df["spread"].diff()
    df["acceleration"] = df["velocity"].diff()

    # Gaussian regression

    df["kernel"] = gaussian_kernel(
        df["close"],
        cfg["kernel_lookback"],
        cfg["kernel_sigma"]
    )

    df["kernel_slope"] = df["kernel"].diff()

    df["kernel_acceleration"] = (
        df["kernel_slope"].diff()
    )

    df["atr"] = calculate_atr(
        df, cfg["atr_length"]
    )

    # Momentum contraction and expansion

    df["pressure"] = df["spread"].abs()

    df["peak_pressure"] = (
        df["pressure"]
        .shift(1)
        .rolling(cfg["loop_lookback"])
        .max()
    )

    df["contraction"] = (
        df["pressure"]
        <= df["peak_pressure"]
        * (1 - cfg["contraction_ratio"])
    )

    df["recent_contraction"] = (
        df["contraction"]
        .shift(1)
        .rolling(5)
        .max()
        .fillna(0)
        .astype(bool)
    )

    df["expansion"] = (
        df["pressure"]
        > df["pressure"].shift(1)
        * (1 + cfg["expansion_ratio"])
    )

    return df


def generate_signals(data, cfg=CONFIG):

    df = data.copy().sort_index()

    df = calculate_indicators(df, cfg)

    # Input timestamps must represent bar closes.
    # Only completed higher-timeframe bars are used.

    if cfg["use_htf"]:

        htf = data.resample(
            cfg["htf"],
            label="right",
            closed="right"
        ).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last"
        }).dropna()

        htf = calculate_indicators(htf, cfg)

        df["htf_bull"] = (
            (htf["macd"] > htf["signal"])
            & (htf["kernel_slope"] > 0)
        ).reindex(
            df.index, method="ffill"
        ).fillna(False)

        df["htf_bear"] = (
            (htf["macd"] < htf["signal"])
            & (htf["kernel_slope"] < 0)
        ).reindex(
            df.index, method="ffill"
        ).fillna(False)

    else:

        df["htf_bull"] = True
        df["htf_bear"] = True

    # LONG CONDITIONS

    long_setup = (
        (df["kernel_slope"] > 0)
        & (df["close"] > df["kernel"])
        & (df["macd"] > df["signal"])
        & (df["velocity"] > 0)
        & df["recent_contraction"]
        & df["expansion"]
        & df["htf_bull"]
    )

    # SHORT CONDITIONS

    short_setup = (
        (df["kernel_slope"] < 0)
        & (df["close"] < df["kernel"])
        & (df["macd"] < df["signal"])
        & (df["velocity"] < 0)
        & df["recent_contraction"]
        & df["expansion"]
        & df["htf_bear"]
    )

    if cfg["use_zero_line"]:

        long_setup &= (
            (df["macd"] > 0)
            & (df["signal"] > 0)
        )

        short_setup &= (
            (df["macd"] < 0)
            & (df["signal"] < 0)
        )

    if cfg["use_acceleration"]:

        long_setup &= df["acceleration"] > 0
        short_setup &= df["acceleration"] < 0

    df["long_signal"] = (
        long_setup
        & ~long_setup.shift(1, fill_value=False)
        & cfg["allow_longs"]
    )

    df["short_signal"] = (
        short_setup
        & ~short_setup.shift(1, fill_value=False)
        & cfg["allow_shorts"]
    )

    return df


def backtest(data, cfg=CONFIG):

    df = generate_signals(data, cfg)

    balance = cfg["account_balance"]
    position = None
    trades = []

    daily_pnl = 0.0
    current_day = None
    cooldown = 0

    tick = cfg["tick_size"]
    pv = cfg["point_value"]

    slip = cfg["slippage_ticks"] * tick
    fee = cfg["commission_per_side"]

    for i in range(1, len(df)):

        bar = df.iloc[i]
        prev = df.iloc[i - 1]
        timestamp = df.index[i]

        if timestamp.date() != current_day:
            current_day = timestamp.date()
            daily_pnl = 0.0

        if cooldown > 0:
            cooldown -= 1

        # ENTER ON NEXT BAR OPEN

        if (
            position is None
            and cooldown == 0
            and daily_pnl > -cfg["max_daily_loss"]
            and balance > 0
        ):

            direction = 0

            if prev["long_signal"]:
                direction = 1

            elif prev["short_signal"]:
                direction = -1

            if direction and np.isfinite(prev["atr"]):

                distance = max(
                    tick,
                    np.ceil(
                        prev["atr"] * cfg["stop_atr"]
                        / tick
                    ) * tick
                )

                unit_risk = (
                    (distance + slip) * pv
                    + 2 * fee
                )

                risk_budget = min(
                    cfg["risk_per_trade"],
                    balance,
                    cfg["max_daily_loss"] + daily_pnl
                )

                step = cfg["quantity_step"]

                quantity = min(
                    cfg["max_quantity"],
                    np.floor(
                        risk_budget / unit_risk / step
                    ) * step
                )

                if quantity > 0:

                    entry = bar["open"] + direction * slip

                    target_distance = np.ceil(
                        distance * cfg["reward_risk"] / tick
                    ) * tick

                    position = {
                        "direction": direction,
                        "entry": entry,
                        "stop": entry - direction * distance,
                        "target": entry + direction * target_distance,
                        "quantity": quantity,
                        "entry_time": timestamp,
                        "entry_bar": i,
                        "initial_risk": unit_risk * quantity
                    }

        # MANAGE OPEN POSITION

        if position is not None:

            p = position
            d = p["direction"]

            exit_price = None
            reason = None

            if d == 1:

                if bar["low"] <= p["stop"]:
                    exit_price = min(
                        bar["open"], p["stop"]
                    ) - slip
                    reason = "STOP"

                elif bar["high"] >= p["target"]:
                    exit_price = p["target"]
                    reason = "TARGET"

            else:

                if bar["high"] >= p["stop"]:
                    exit_price = max(
                        bar["open"], p["stop"]
                    ) + slip
                    reason = "STOP"

                elif bar["low"] <= p["target"]:
                    exit_price = p["target"]
                    reason = "TARGET"

            # Optional time-based exit

            if (
                exit_price is None
                and cfg["max_trade_bars"] > 0
                and i - p["entry_bar"] + 1
                >= cfg["max_trade_bars"]
            ):

                exit_price = bar["close"] - d * slip
                reason = "TIME"

            # Liquidate at end of dataset

            if exit_price is None and i == len(df) - 1:
                exit_price = bar["close"] - d * slip
                reason = "END_OF_DATA"

            if exit_price is not None:

                pnl = (
                    (exit_price - p["entry"])
                    * d * p["quantity"] * pv
                    - 2 * fee * p["quantity"]
                )

                balance += pnl
                daily_pnl += pnl

                trades.append({
                    "entry_time": p["entry_time"],
                    "exit_time": timestamp,
                    "side": "LONG" if d == 1 else "SHORT",
                    "entry": p["entry"],
                    "exit": exit_price,
                    "quantity": p["quantity"],
                    "pnl": pnl,
                    "R": pnl / p["initial_risk"],
                    "reason": reason,
                    "balance": balance
                })

                position = None
                cooldown = cfg["cooldown_bars"] + 1

    return pd.DataFrame(trades)


def performance(trades, cfg=CONFIG):

    if trades.empty:
        return {"message": "No trades generated"}

    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] < 0]

    equity = np.r_[
        cfg["account_balance"],
        trades["balance"].values
    ]

    peak = np.maximum.accumulate(equity)
    drawdown = peak - equity

    gross_profit = wins["pnl"].sum()
    gross_loss = abs(losses["pnl"].sum())

    return {
        "total_trades": len(trades),
        "win_rate": round(
            len(wins) / len(trades) * 100, 2
        ),
        "net_profit": round(trades["pnl"].sum(), 2),
        "profit_factor": round(
            gross_profit / gross_loss, 2
        ) if gross_loss else float("inf"),
        "average_R": round(trades["R"].mean(), 3),
        "max_closed_trade_drawdown": round(
            drawdown.max(), 2
        ),
        "ending_balance": round(equity[-1], 2)
    }


if __name__ == "__main__":

    data = pd.read_csv(
        "market_data.csv",
        parse_dates=["timestamp"]
    ).set_index("timestamp").sort_index()

    trades = backtest(data, CONFIG)

    print(performance(trades, CONFIG))

    trades.to_csv(
        "gaussian_slingshot_trades.csv",
        index=False
    )