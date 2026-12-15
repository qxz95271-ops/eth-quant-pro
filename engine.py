"""ETH Quant Pro V1.1 backtesting engine.

The trading rules and execution accounting are extracted from the repository's
V1.1 strategy source. Historical market data is read from Binance USD-M public
monthly archives. No live order execution is implemented.
"""
import io
import os
import time
import zipfile
import requests
import numpy as np
import pandas as pd

SYMBOL = os.getenv("ETH_SYMBOL", "ETHUSDT")
DATA_URL = "https://data.binance.vision"
START_DATE = os.getenv("ETH_BACKTEST_START", "2024-01-01")

INITIAL_CAPITAL = 1000.0
RISK_PER_TRADE = 0.005
MAX_LEVERAGE = 1.0
FEE_RATE = 0.0005
SLIPPAGE_RATE = 0.0002
ATR_MULTIPLIER = 1.5
REWARD_RISK = 2.0
DIRECTION_LONG = 1
DIRECTION_SHORT = -1

def fetch_klines(interval, start_date):

    start_month = pd.Timestamp(start_date).to_period("M")

    now = pd.Timestamp.now(tz="UTC")
    current_month_start = now.normalize().replace(day=1)
    last_complete_month = (
        current_month_start - pd.Timedelta(days=1)
    ).to_period("M")

    months = pd.period_range(
        start=start_month,
        end=last_complete_month,
        freq="M"
    )

    columns = [
        "open_time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "taker_buy_volume",
        "taker_buy_quote", "ignore"
    ]

    all_data = []

    for month in months:

        filename = (
            f"{SYMBOL}-{interval}-{month}.zip"
        )

        url = (
            f"{DATA_URL}/data/futures/um/monthly/"
            f"klines/{SYMBOL}/{interval}/{filename}"
        )

        response = requests.get(url, timeout=60)

        if response.status_code != 200:
            raise RuntimeError(
                f"{filename} 下载失败："
                f"HTTP {response.status_code}。"
                f"请检查档案是否可访问。"
            )

        with zipfile.ZipFile(
            io.BytesIO(response.content)
        ) as archive:

            csv_name = archive.namelist()[0]

            data = pd.read_csv(
                archive.open(csv_name),
                header=None
            )

        # 兼容文件中可能存在的标题行
        data = data.iloc[:, :12]
        data.columns = columns

        data["open_time"] = pd.to_numeric(
            data["open_time"], errors="coerce"
        )

        data = data.dropna(subset=["open_time"])

        all_data.append(data)

        print(
            f"{interval}：已下载 {month}"
        )

        time.sleep(0.1)

    if not all_data:
        raise ValueError(
            f"{interval} 没有获取到历史数据"
        )

    df = pd.concat(
        all_data,
        ignore_index=True
    )

    for col in [
        "open", "high", "low", "close", "volume"
    ]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df["open_time"] = pd.to_datetime(
        df["open_time"],
        unit="ms",
        utc=True
    )

    df["close_time"] = pd.to_datetime(
        pd.to_numeric(df["close_time"]),
        unit="ms",
        utc=True
    )

    df = df.dropna(
        subset=["open", "high", "low", "close"]
    )

    df = df.drop_duplicates("open_time")
    df = df.set_index("open_time").sort_index()

    return df

def add_indicators(df):

    df = df.copy()

    # EMA
    df["ema20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["ema50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    df["ema200"] = df["close"].ewm(
        span=200, adjust=False
    ).mean()

    # MACD
    ema12 = df["close"].ewm(
        span=12, adjust=False
    ).mean()

    ema26 = df["close"].ewm(
        span=26, adjust=False
    ).mean()

    df["macd"] = ema12 - ema26

    df["macd_signal"] = df["macd"].ewm(
        span=9, adjust=False
    ).mean()

    df["macd_hist"] = (
        df["macd"] - df["macd_signal"]
    )

    # RSI 14
    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["rsi"] = 100 - (100 / (1 + rs))

    # ATR 14
    previous_close = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["atr"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    # KDJ 9、3、3
    low9 = df["low"].rolling(9).min()
    high9 = df["high"].rolling(9).max()

    denominator = (high9 - low9).replace(0, np.nan)

    rsv = (df["close"] - low9) / denominator * 100

    df["k"] = rsv.ewm(
        com=2, adjust=False
    ).mean()

    df["d"] = df["k"].ewm(
        com=2, adjust=False
    ).mean()

    df["j"] = 3 * df["k"] - 2 * df["d"]

    # 成交量均线
    df["vol_ma"] = df["volume"].rolling(20).mean()

    return df

def calculate_position_size(equity, entry_price, atr, direction):

    if equity <= 0 or entry_price <= 0 or atr <= 0:
        return 0.0

    # 每笔计划风险金额
    risk_amount = equity * RISK_PER_TRADE

    # ATR止损距离
    stop_distance = atr * ATR_MULTIPLIER

    if stop_distance <= 0:
        return 0.0

    # 按风险计算数量
    qty_by_risk = risk_amount / stop_distance

    # 最大名义仓位限制
    max_notional = equity * MAX_LEVERAGE
    qty_by_leverage = max_notional / entry_price

    # 取两者较小值
    qty = min(qty_by_risk, qty_by_leverage)

    return max(float(qty), 0.0)

def calculate_entry_price(raw_price, direction):

    if direction == DIRECTION_LONG:
        return raw_price * (1 + SLIPPAGE_RATE)

    elif direction == DIRECTION_SHORT:
        return raw_price * (1 - SLIPPAGE_RATE)

    raise ValueError("错误的交易方向")

def calculate_exit_price(raw_price, direction):

    if direction == DIRECTION_LONG:
        return raw_price * (1 - SLIPPAGE_RATE)

    elif direction == DIRECTION_SHORT:
        return raw_price * (1 + SLIPPAGE_RATE)

    raise ValueError("错误的交易方向")

def apply_funding_events(position, funding_events, end_time):

    entry_time = position["entry_time"]
    last_time = position["last_funding_time"]

    end_time = pd.Timestamp(end_time)

    events = funding_events[
        (funding_events["funding_time"] > entry_time)
        & (funding_events["funding_time"] > last_time)
        & (funding_events["funding_time"] <= end_time)
    ]

    total_cost = 0.0

    for _, event in events.iterrows():

        rate = float(event["last_funding_rate"])
        mark_price = float(event["mark_price"])

        funding_cost = (
            position["direction"]
            * position["qty"]
            * mark_price
            * rate
        )

        position["cash_equity"] -= funding_cost
        position["funding_total"] += funding_cost
        total_cost += funding_cost

        position["last_funding_time"] = event["funding_time"]

    return position, total_cost

def calculate_equity(cash, position, mark_price):

    if position is None:
        return cash, 0.0

    direction = position["direction"]
    qty = position["qty"]
    entry_price = position["entry_price"]

    # 估算平仓成交价，包含滑点
    estimated_exit = calculate_exit_price(
        mark_price,
        direction
    )

    # 当前持仓浮动盈亏
    unrealized_pnl = (
        direction
        * (estimated_exit - entry_price)
        * qty
    )

    # 预计平仓手续费
    estimated_exit_fee = (
        estimated_exit * qty * FEE_RATE
    )

    # 动态账户权益
    total_equity = (
        cash
        + unrealized_pnl
        - estimated_exit_fee
    )

    return total_equity, unrealized_pnl

def open_position(
    direction,
    raw_entry_price,
    atr,
    entry_time,
    current_cash
):

    if current_cash <= 0 or atr <= 0:
        return None

    # 实际入场成交价
    entry_price = calculate_entry_price(
        raw_entry_price,
        direction
    )

    # 计算仓位
    qty = calculate_position_size(
        current_cash,
        entry_price,
        atr,
        direction
    )

    if qty <= 0:
        return None

    # 开仓手续费
    entry_fee = entry_price * qty * FEE_RATE

    # 止损距离
    stop_distance = atr * ATR_MULTIPLIER

    # 止损与止盈
    if direction == DIRECTION_LONG:
        stop_price = entry_price - stop_distance
        target_price = (
            entry_price + stop_distance * REWARD_RISK
        )
    else:
        stop_price = entry_price + stop_distance
        target_price = (
            entry_price - stop_distance * REWARD_RISK
        )

    # 扣除开仓手续费
    new_cash = current_cash - entry_fee

    if new_cash < 0:
        return None

    position = {
        "direction": direction,
        "qty": qty,
        "entry_time": pd.Timestamp(entry_time),
        "entry_price": entry_price,
        "raw_entry_price": raw_entry_price,
        "entry_fee": entry_fee,
        "stop_price": stop_price,
        "target_price": target_price,
        "funding_total": 0.0,
        "last_funding_time": pd.Timestamp(entry_time),
        "cash_equity": new_cash,
        "atr": atr
    }

    return position, new_cash

def check_exit(position, bar):

    direction = position["direction"]

    stop = position["stop_price"]
    target = position["target_price"]

    bar_open = float(bar["open"])
    bar_high = float(bar["high"])
    bar_low = float(bar["low"])

    if direction == DIRECTION_LONG:

        # 多单止损：跳空向下
        if bar_open <= stop:
            return min(bar_open, stop), "STOP"

        # 多单止盈：跳空向上
        if bar_open >= target:
            return max(bar_open, target), "TARGET"

        stop_hit = bar_low <= stop
        target_hit = bar_high >= target

    else:

        # 空单止损：跳空向上
        if bar_open >= stop:
            return max(bar_open, stop), "STOP"

        # 空单止盈：跳空向下
        if bar_open <= target:
            return min(bar_open, target), "TARGET"

        stop_hit = bar_high >= stop
        target_hit = bar_low <= target

    # 同一根K线同时触发，止损优先
    if stop_hit:
        return stop, "STOP"

    if target_hit:
        return target, "TARGET"

    return None, None

def close_position(position, raw_exit_price, exit_time, reason, cash_equity):
    direction = position["direction"]
    qty = position["qty"]
    entry_price = position["entry_price"]

    # 计算考虑滑点后的实际出场价
    exit_price = calculate_exit_price(raw_exit_price, direction)

    # 毛盈亏
    gross_pnl = direction * (exit_price - entry_price) * qty

    # 出场手续费
    exit_fee = exit_price * qty * FEE_RATE

    # 已经在开仓时扣除的入场手续费
    entry_fee = position["entry_fee"]

    # 持仓期间累计资金费率
    funding_total = position["funding_total"]

    # 最终净盈亏
    net_pnl = (
        gross_pnl
        - entry_fee
        - exit_fee
        - funding_total
    )

    # 现金权益：入场费和资金费率已提前扣除
    new_cash_equity = cash_equity + gross_pnl - exit_fee

    result = {
        "direction": direction,
        "entry_time": position["entry_time"],
        "exit_time": pd.Timestamp(exit_time),
        "entry_price": entry_price,
        "exit_price": exit_price,
        "qty": qty,
        "gross_pnl": gross_pnl,
        "entry_fee": entry_fee,
        "exit_fee": exit_fee,
        "funding_total": funding_total,
        "net_pnl": net_pnl,
        "reason": reason,
        "cash_equity": new_cash_equity
    }

    return result



def _as_utc(value):
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def fetch_funding_events(start_date, end_time):
    """Load historical USD-M funding rates and exact pre-settlement mark closes."""
    start_ts = _as_utc(start_date)
    end_ts = _as_utc(end_time)
    months = pd.period_range(
        start=start_ts.strftime("%Y-%m"),
        end=end_ts.strftime("%Y-%m"),
        freq="M"
    )

    funding_parts = []
    for month in months:
        month_text = str(month)
        filename = f"{SYMBOL}-fundingRate-{month_text}.zip"
        url = (
            f"{DATA_URL}/data/futures/um/monthly/fundingRate/"
            f"{SYMBOL}/{filename}"
        )
        response = requests.get(url, timeout=60)
        if response.status_code != 200:
            raise RuntimeError(
                f"Funding archive download failed for {month_text}: "
                f"HTTP {response.status_code}"
            )
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            csv_name = archive.namelist()[0]
            part = pd.read_csv(archive.open(csv_name))

        required = ["calc_time", "last_funding_rate"]
        missing = [column for column in required if column not in part.columns]
        if missing:
            raise ValueError(
                f"Funding archive {month_text} missing columns: {missing}"
            )
        part["calc_time"] = pd.to_numeric(part["calc_time"], errors="coerce")
        part["last_funding_rate"] = pd.to_numeric(
            part["last_funding_rate"], errors="coerce"
        )
        part["funding_time"] = pd.to_datetime(
            part["calc_time"], unit="ms", utc=True, errors="coerce"
        )
        part = part.dropna(subset=["funding_time", "last_funding_rate"])
        part = part.loc[
            (part["funding_time"] > start_ts)
            & (part["funding_time"] <= end_ts)
        ]
        if not part.empty:
            funding_parts.append(
                part[["funding_time", "last_funding_rate"]]
            )

    if not funding_parts:
        raise ValueError("No historical funding-rate events were downloaded.")

    rates = (
        pd.concat(funding_parts, ignore_index=True)
        .drop_duplicates("funding_time")
        .sort_values("funding_time")
        .reset_index(drop=True)
    )
    rates["mark_minute"] = (
        rates["funding_time"].dt.floor("min")
        - pd.Timedelta(minutes=1)
    )

    mark_lookup = {}
    month_groups = rates.groupby(rates["mark_minute"].dt.strftime("%Y-%m"))
    for month_text, month_rates in month_groups:
        filename = f"{SYMBOL}-1m-{month_text}.zip"
        url = (
            f"{DATA_URL}/data/futures/um/monthly/markPriceKlines/"
            f"{SYMBOL}/1m/{filename}"
        )
        response = requests.get(url, timeout=90)
        if response.status_code != 200:
            raise RuntimeError(
                f"Mark-price archive download failed for {month_text}: "
                f"HTTP {response.status_code}"
            )
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            csv_name = archive.namelist()[0]
            marks = pd.read_csv(archive.open(csv_name))

        required = ["open_time", "close"]
        missing = [column for column in required if column not in marks.columns]
        if missing:
            raise ValueError(
                f"Mark-price archive {month_text} missing columns: {missing}"
            )
        marks["open_time"] = pd.to_numeric(
            marks["open_time"], errors="coerce"
        )
        marks["close"] = pd.to_numeric(marks["close"], errors="coerce")
        marks = marks.dropna(subset=["open_time", "close"])
        marks["mark_time"] = pd.to_datetime(
            marks["open_time"], unit="ms", utc=True
        )

        wanted = set(month_rates["mark_minute"])
        matched = marks.loc[
            marks["mark_time"].isin(wanted), ["mark_time", "close"]
        ]
        mark_lookup.update({
            timestamp: float(price)
            for timestamp, price in zip(matched["mark_time"], matched["close"])
        })

    rates["mark_price"] = rates["mark_minute"].map(mark_lookup)
    missing_marks = rates.loc[rates["mark_price"].isna(), "mark_minute"]
    if not missing_marks.empty:
        sample = [value.isoformat() for value in missing_marks.head(5)]
        raise RuntimeError(
            f"Missing pre-settlement mark prices for "
            f"{len(missing_marks)} funding events; sample={sample}"
        )

    events = rates[[
        "funding_time", "last_funding_rate", "mark_price"
    ]].copy()
    if (events["mark_price"] <= 0).any():
        raise ValueError("Funding mark prices must be positive.")
    if not events["funding_time"].is_monotonic_increasing:
        raise ValueError("Funding events are not time ordered.")
    return events.reset_index(drop=True)


def prepare_signal_frame(start_date=START_DATE):
    """Build 4h signals using only already-closed 1h and daily candles."""
    raw_4h = fetch_klines("4h", start_date)
    raw_1h = fetch_klines("1h", start_date)
    raw_1d = fetch_klines("1d", start_date)

    frame_4h = add_indicators(raw_4h).reset_index()
    frame_1h = add_indicators(raw_1h).reset_index()
    frame_1d = add_indicators(raw_1d).reset_index()

    frame_1h["prev_k1h"] = frame_1h["k"].shift(1)
    frame_1h["prev_d1h"] = frame_1h["d"].shift(1)
    hourly = frame_1h[[
        "close_time", "k", "d", "prev_k1h", "prev_d1h"
    ]].rename(columns={
        "close_time": "close_time_1h",
        "k": "k_1h",
        "d": "d_1h"
    })

    daily = frame_1d[[
        "close_time", "close", "ema200"
    ]].rename(columns={
        "close_time": "close_time_1d",
        "close": "close_1d",
        "ema200": "ema200_1d"
    })

    frame_4h = frame_4h.sort_values("close_time")
    hourly = hourly.sort_values("close_time_1h")
    daily = daily.sort_values("close_time_1d")

    frame = pd.merge_asof(
        frame_4h, hourly,
        left_on="close_time", right_on="close_time_1h",
        direction="backward"
    )
    frame = pd.merge_asof(
        frame.sort_values("close_time"), daily,
        left_on="close_time", right_on="close_time_1d",
        direction="backward"
    )

    if frame["close_time_1h"].isna().any():
        raise ValueError("One or more 4h candles have no closed 1h alignment.")
    if (frame["close_time_1h"] > frame["close_time"]).any():
        raise ValueError("Future 1h candle detected in signal alignment.")
    valid_daily = frame["close_time_1d"].notna()
    if (frame.loc[valid_daily, "close_time_1d"] >
            frame.loc[valid_daily, "close_time"]).any():
        raise ValueError("Future daily candle detected in signal alignment.")

    trend_long = (
        (frame["close_1d"] > frame["ema200_1d"])
        & (frame["ema20"] > frame["ema50"])
    )
    trend_short = (
        (frame["close_1d"] < frame["ema200_1d"])
        & (frame["ema20"] < frame["ema50"])
    )
    kdj_long = (
        (
            (frame["k_1h"] > frame["d_1h"])
            & (frame["prev_k1h"] <= frame["prev_d1h"])
        )
        |
        (
            (frame["k_1h"] < 35)
            & (frame["k_1h"] > frame["d_1h"])
        )
    )
    kdj_short = (
        (
            (frame["k_1h"] < frame["d_1h"])
            & (frame["prev_k1h"] >= frame["prev_d1h"])
        )
        |
        (
            (frame["k_1h"] > 65)
            & (frame["k_1h"] < frame["d_1h"])
        )
    )
    volume_filter = frame["volume"] > frame["vol_ma"] * 0.8
    rsi_long = frame["rsi"].between(45, 75)
    rsi_short = frame["rsi"].between(25, 55)

    frame["long_signal"] = (
        trend_long & kdj_long
        & (frame["macd_hist"] > 0)
        & volume_filter & rsi_long
        & (frame["close"] > frame["ema20"])
    ).fillna(False).astype(bool)

    frame["short_signal"] = (
        trend_short & kdj_short
        & (frame["macd_hist"] < 0)
        & volume_filter & rsi_short
        & (frame["close"] < frame["ema20"])
    ).fillna(False).astype(bool)

    frame = frame.sort_values("open_time").reset_index(drop=True)
    if frame["open_time"].duplicated().any():
        raise ValueError("Duplicate 4h candle timestamps detected.")
    if len(frame) < 2:
        raise ValueError("Insufficient 4h candle data for a backtest.")
    return frame


def _json_value(value):
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def run_backtest_from_frames(frame_4h, funding_events,
                             initial_capital=INITIAL_CAPITAL):
    """Run the original V1.1 execution and accounting rules on prepared frames."""
    required = [
        "open_time", "close_time", "open", "high", "low", "close",
        "atr", "long_signal", "short_signal"
    ]
    missing = [column for column in required if column not in frame_4h.columns]
    if missing:
        raise ValueError(f"Backtest frame missing required columns: {missing}")
    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    frame = frame_4h.copy()
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame["close_time"] = pd.to_datetime(frame["close_time"], utc=True)
    frame = frame.sort_values("open_time").reset_index(drop=True)
    if frame["open_time"].duplicated().any():
        raise ValueError("Duplicate 4h candle timestamps detected.")
    if len(frame) < 2:
        raise ValueError("At least two 4h candles are required.")

    funding = funding_events.copy()
    funding_columns = ["funding_time", "last_funding_rate", "mark_price"]
    for column in funding_columns:
        if column not in funding.columns:
            raise ValueError(f"Funding events missing column: {column}")
    funding["funding_time"] = pd.to_datetime(
        funding["funding_time"], utc=True
    )
    funding["last_funding_rate"] = pd.to_numeric(
        funding["last_funding_rate"], errors="raise"
    )
    funding["mark_price"] = pd.to_numeric(
        funding["mark_price"], errors="raise"
    )
    funding = funding.sort_values("funding_time").reset_index(drop=True)

    cash_equity = float(initial_capital)
    position = None
    trades = []
    equity_history = [{
        "time": frame["open_time"].iloc[0],
        "cash_equity": cash_equity,
        "unrealized_pnl": 0.0,
        "equity": cash_equity
    }]
    signal_records = []

    for i in range(1, len(frame)):
        prev_bar = frame.iloc[i - 1]
        bar = frame.iloc[i]
        bar_open_time = pd.Timestamp(bar["open_time"])
        bar_close_time = pd.Timestamp(bar["close_time"])

        if position is None:
            if bool(prev_bar["long_signal"]):
                direction = DIRECTION_LONG
            elif bool(prev_bar["short_signal"]):
                direction = DIRECTION_SHORT
            else:
                direction = 0

            if direction:
                opened = open_position(
                    direction=direction,
                    raw_entry_price=float(bar["open"]),
                    atr=float(prev_bar["atr"]),
                    entry_time=bar_open_time,
                    current_cash=cash_equity
                )
                if opened is not None:
                    position, cash_equity = opened
                    signal_records.append({
                        "signal_time": pd.Timestamp(prev_bar["close_time"]),
                        "execution_time": bar_open_time,
                        "direction": "LONG" if direction == DIRECTION_LONG else "SHORT"
                    })

        if position is not None:
            position, _ = apply_funding_events(
                position=position,
                funding_events=funding,
                end_time=bar_close_time
            )
            cash_equity = float(position["cash_equity"])

            raw_exit, exit_reason = check_exit(position=position, bar=bar)
            if raw_exit is not None:
                closed = close_position(
                    position=position,
                    raw_exit_price=float(raw_exit),
                    exit_time=bar_close_time,
                    reason=exit_reason,
                    cash_equity=cash_equity
                )
                trades.append(closed)
                cash_equity = float(closed["cash_equity"])
                position = None

        total_equity, unrealized_pnl = calculate_equity(
            cash=cash_equity,
            position=position,
            mark_price=float(bar["close"])
        )
        equity_history.append({
            "time": bar_close_time,
            "cash_equity": cash_equity,
            "unrealized_pnl": float(unrealized_pnl),
            "equity": float(total_equity)
        })

    if position is not None:
        last_bar = frame.iloc[-1]
        closed = close_position(
            position=position,
            raw_exit_price=float(last_bar["close"]),
            exit_time=pd.Timestamp(last_bar["close_time"]),
            reason="END_OF_TEST",
            cash_equity=cash_equity
        )
        trades.append(closed)
        cash_equity = float(closed["cash_equity"])
        equity_history[-1] = {
            "time": pd.Timestamp(last_bar["close_time"]),
            "cash_equity": cash_equity,
            "unrealized_pnl": 0.0,
            "equity": cash_equity
        }

    trade_frame = pd.DataFrame(trades)
    if trade_frame.empty:
        trade_frame = pd.DataFrame(columns=[
            "direction", "entry_time", "exit_time", "entry_price",
            "exit_price", "qty", "gross_pnl", "entry_fee", "exit_fee",
            "funding_total", "net_pnl", "reason", "cash_equity"
        ])

    total_trades = int(len(trade_frame))
    pnl = trade_frame["net_pnl"].astype(float) if total_trades else pd.Series(dtype=float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    profit_factor = (
        gross_profit / gross_loss if gross_loss > 0
        else (None if gross_profit == 0 else None)
    )
    total_net_pnl = float(pnl.sum()) if total_trades else 0.0
    account_difference = cash_equity - float(initial_capital) - total_net_pnl
    if abs(account_difference) > 1e-6:
        raise AssertionError(
            f"Cash ledger does not reconcile: difference={account_difference}"
        )

    equity_values = np.array(
        [float(item["equity"]) for item in equity_history],
        dtype=float
    )
    peaks = np.maximum.accumulate(equity_values)
    drawdowns = np.where(peaks > 0, (equity_values / peaks - 1) * 100, 0)
    max_drawdown = float(drawdowns.min()) if len(drawdowns) else 0.0

    entry_fees = float(trade_frame["entry_fee"].sum()) if total_trades else 0.0
    exit_fees = float(trade_frame["exit_fee"].sum()) if total_trades else 0.0
    funding_total = float(trade_frame["funding_total"].sum()) if total_trades else 0.0
    long_pnl = float(trade_frame.loc[trade_frame["direction"] == DIRECTION_LONG, "net_pnl"].sum()) if total_trades else 0.0
    short_pnl = float(trade_frame.loc[trade_frame["direction"] == DIRECTION_SHORT, "net_pnl"].sum()) if total_trades else 0.0

    summary = {
        "initial_capital": float(initial_capital),
        "final_capital": float(cash_equity),
        "net_pnl": total_net_pnl,
        "return_pct": float((cash_equity / initial_capital - 1) * 100),
        "total_trades": total_trades,
        "winning_trades": int(len(wins)),
        "losing_trades": int(len(losses)),
        "win_rate_pct": float(len(wins) / total_trades * 100) if total_trades else 0.0,
        "profit_factor": float(profit_factor) if profit_factor is not None else None,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "max_drawdown_pct": max_drawdown,
        "entry_fees": entry_fees,
        "exit_fees": exit_fees,
        "total_fees": entry_fees + exit_fees,
        "funding_total": funding_total,
        "long_net_pnl": long_pnl,
        "short_net_pnl": short_pnl,
        "stop_count": int((trade_frame["reason"] == "STOP").sum()) if total_trades else 0,
        "target_count": int((trade_frame["reason"] == "TARGET").sum()) if total_trades else 0,
        "end_of_test_count": int((trade_frame["reason"] == "END_OF_TEST").sum()) if total_trades else 0,
        "data_start": _json_value(frame["open_time"].iloc[0]),
        "data_end": _json_value(frame["close_time"].iloc[-1]),
        "data_source": "Binance USD-M Futures public archive"
    }

    json_trades = [
        {key: _json_value(value) for key, value in trade.items()}
        for trade in trades
    ]
    json_equity = [
        {key: _json_value(value) for key, value in item.items()}
        for item in equity_history
    ]
    json_signals = [
        {key: _json_value(value) for key, value in item.items()}
        for item in signal_records
    ]
    return {
        "summary": summary,
        "trades": json_trades,
        "equity_curve": json_equity,
        "signals": json_signals
    }


def run_backtest(start_date=START_DATE):
    frame_4h = prepare_signal_frame(start_date=start_date)
    end_time = pd.to_datetime(frame_4h["close_time"], utc=True).max()
    funding_events = fetch_funding_events(start_date, end_time)
    result = run_backtest_from_frames(frame_4h, funding_events)

    latest = frame_4h.iloc[-1]
    result["latest_signal"] = {
        "candle_open_time": _json_value(pd.Timestamp(latest["open_time"])),
        "candle_close_time": _json_value(pd.Timestamp(latest["close_time"])),
        "close": float(latest["close"]),
        "rsi": float(latest["rsi"]) if pd.notna(latest["rsi"]) else None,
        "macd_hist": float(latest["macd_hist"]) if pd.notna(latest["macd_hist"]) else None,
        "k_1h": float(latest["k_1h"]) if pd.notna(latest["k_1h"]) else None,
        "d_1h": float(latest["d_1h"]) if pd.notna(latest["d_1h"]) else None,
        "long_signal": bool(latest["long_signal"]),
        "short_signal": bool(latest["short_signal"]),
        "source": "last fully closed 4h candle in available monthly archives"
    }
    return result

