
import os
import json
import time
import math
import requests
import pandas as pd

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from collections import defaultdict

# ============================================================
# CONFIG
# ============================================================

BASE_URL = "https://fapi.xt.com/future/market/v1/public/q/kline"

SYMBOLS = [
    "btc_usdt",
    "eth_usdt",
    "sol_usdt",
]

INTERVAL = "30m"
INTERVAL_MS = 30 * 60 * 1000
INTERVAL_SECONDS = 30 * 60

API_LIMIT = 1500
REQUEST_TIMEOUT = 30
MAX_RETRIES = 5

CACHE_DIR = "cache"
OUTPUT_DIR = "output"

STOP_PCTS = [
    0.005,
    0.006,
    0.01,
]

RR_VALUES = [
    2.0,
    3.0,
]

DIRECTIONS = [
    "LONG",
    "SHORT",
]

TAKER_FEE = 0.0006
SLIPPAGE = 0.0001

MAX_HOLD_HOURS = 24
MAX_HOLD_MS = MAX_HOLD_HOURS * 60 * 60 * 1000

# ============================================================
# SESSION SETTINGS
# ============================================================

SESSIONS = {
    "TOKYO": {
        "timezone": "Asia/Tokyo",
        "hour": 9,
        "minute": 0,
    },
    "LONDON": {
        "timezone": "Europe/London",
        "hour": 8,
        "minute": 0,
    },
    "NEW_YORK": {
        "timezone": "America/New_York",
        "hour": 9,
        "minute": 30,
    },
}

# ============================================================
# DIRECTORIES
# ============================================================

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# TIME HELPERS
# ============================================================

def utc_now():
    return datetime.now(timezone.utc)


def to_milliseconds(dt):
    return int(dt.timestamp() * 1000)


def from_milliseconds(timestamp):
    return datetime.fromtimestamp(
        timestamp / 1000,
        tz=timezone.utc
    )


def normalize_timestamp(value):
    value = int(value)

    # Convert milliseconds if API returns milliseconds.
    if value > 10**12:
        return value

    # Otherwise assume seconds.
    return value * 1000


def get_backtest_period():
    """
    One-year period ending at the last fully closed 30m candle.
    """

    now = utc_now()

    current_ms = to_milliseconds(now)

    last_closed_open_ms = (
        current_ms // INTERVAL_MS
    ) * INTERVAL_MS - INTERVAL_MS

    end_ms = last_closed_open_ms + INTERVAL_MS

    end_dt = from_milliseconds(end_ms)
    start_dt = end_dt - timedelta(days=365)

    start_ms = to_milliseconds(start_dt)

    return start_ms, end_ms


# ============================================================
# API REQUEST
# ============================================================

def request_page(symbol, start_ms, end_ms):
    params = {
        "symbol": symbol,
        "interval": INTERVAL,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": API_LIMIT,
    }

    last_error = None

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(
                BASE_URL,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            payload = response.json()

            if not isinstance(payload, dict):
                raise ValueError(
                    f"Unexpected API response: {payload}"
                )

            return_code = payload.get("returnCode")

            if return_code not in (None, 0, "0"):
                raise RuntimeError(
                    f"XT API error: {payload}"
                )

            rows = payload.get("result", [])

            if rows is None:
                rows = []

            if not isinstance(rows, list):
                raise ValueError(
                    f"Unexpected result format: {payload}"
                )

            return rows

        except Exception as exc:
            last_error = exc

            wait_seconds = min(
                2 ** attempt,
                20
            )

            print(
                f"[API RETRY] {symbol} "
                f"attempt={attempt + 1}/{MAX_RETRIES} "
                f"error={exc}"
            )

            time.sleep(wait_seconds)

    raise RuntimeError(
        f"API request failed for {symbol}: {last_error}"
    )


# ============================================================
# PARSE API DATA
# ============================================================

def parse_kline_row(row):
    """
    XT kline fields:
    t = timestamp
    o = open
    h = high
    l = low
    c = close
    v = volume
    """

    if isinstance(row, dict):
        timestamp = row.get("t")

        if timestamp is None:
            timestamp = row.get("time")

        open_price = row.get("o")
        high_price = row.get("h")
        low_price = row.get("l")
        close_price = row.get("c")

        volume = row.get("v", 0)

    elif isinstance(row, (list, tuple)):
        if len(row) < 6:
            raise ValueError(
                f"Invalid kline row: {row}"
            )

        timestamp = row[0]
        open_price = row[1]
        high_price = row[2]
        low_price = row[3]
        close_price = row[4]
        volume = row[5] if len(row) > 5 else 0

    else:
        raise ValueError(
            f"Unsupported kline row: {row}"
        )

    if timestamp is None:
        raise ValueError(
            f"Missing timestamp: {row}"
        )

    return {
        "timestamp": normalize_timestamp(timestamp),
        "open": float(open_price),
        "high": float(high_price),
        "low": float(low_price),
        "close": float(close_price),
        "volume": float(volume or 0),
    }


# ============================================================
# DOWNLOAD DATA IN 1500-CANDLE CHUNKS
# ============================================================

def fetch_symbol(symbol, start_ms, end_ms):
    """
    Downloads the complete requested period in chunks.
    Each request covers no more than 1500 candles.
    """

    all_rows = []

    chunk_size_ms = API_LIMIT * INTERVAL_MS

    cursor = start_ms

    while cursor < end_ms:
        chunk_end = min(
            cursor + chunk_size_ms,
            end_ms
        )

        print(
            f"[DOWNLOAD] {symbol} "
            f"{from_milliseconds(cursor)} -> "
            f"{from_milliseconds(chunk_end)}"
        )

        rows = request_page(
            symbol,
            cursor,
            chunk_end,
        )

        for row in rows:
            try:
                parsed = parse_kline_row(row)

                timestamp = parsed["timestamp"]

                if start_ms <= timestamp < end_ms:
                    all_rows.append(parsed)

            except Exception as exc:
                print(
                    f"[BAD ROW] {symbol}: {exc}"
                )

        cursor = chunk_end

        time.sleep(0.15)

    if not all_rows:
        raise RuntimeError(
            f"No candles downloaded for {symbol}"
        )

    df = pd.DataFrame(all_rows)

    df = df.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    )

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    return df


# ============================================================
# CACHE
# ============================================================

def cache_path(symbol):
    return os.path.join(
        CACHE_DIR,
        f"{symbol}_30m_1y.json"
    )


def load_or_download_symbol(
    symbol,
    start_ms,
    end_ms
):
    path = cache_path(symbol)

    if os.path.exists(path):
        try:
            with open(
                path,
                "r",
                encoding="utf-8"
            ) as file:
                cached = json.load(file)

            df = pd.DataFrame(cached)

            if not df.empty:
                df = df.drop_duplicates(
                    subset=["timestamp"]
                )

                df = df.sort_values(
                    "timestamp"
                ).reset_index(drop=True)

                first_ts = int(df["timestamp"].iloc[0])
                last_ts = int(df["timestamp"].iloc[-1])

                if (
                    first_ts <= start_ms
                    and last_ts + INTERVAL_MS >= end_ms
                ):
                    print(
                        f"[CACHE HIT] {symbol}"
                    )

                    return df

        except Exception as exc:
            print(
                f"[CACHE INVALID] {symbol}: {exc}"
            )

    print(
        f"[CACHE MISS] Downloading {symbol}"
    )

    df = fetch_symbol(
        symbol,
        start_ms,
        end_ms
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            df.to_dict(orient="records"),
            file,
            ensure_ascii=False
        )

    return df


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_symbol_data(symbol, df):
    if df.empty:
        raise RuntimeError(
            f"{symbol}: empty dataframe"
        )

    required_columns = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise RuntimeError(
                f"{symbol}: missing column {column}"
            )

    df = df.copy()

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    df["timestamp"] = df["timestamp"].astype("int64")

    for column in [
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
        ]
    ).reset_index(drop=True)

    invalid_prices = (
        (df["open"] <= 0)
        | (df["high"] <= 0)
        | (df["low"] <= 0)
        | (df["close"] <= 0)
        | (df["high"] < df["low"])
    )

    if invalid_prices.any():
        raise RuntimeError(
            f"{symbol}: invalid OHLC values detected"
        )

    differences = df["timestamp"].diff().dropna()

    missing_count = int(
        (differences > INTERVAL_MS).sum()
    )

    duplicate_count = int(
        df["timestamp"].duplicated().sum()
    )

    print(
        f"[VALIDATION] {symbol} "
        f"candles={len(df)} "
        f"missing_gaps={missing_count} "
        f"duplicates={duplicate_count}"
    )

    return df

# ============================================================
# SESSION ENTRY GENERATION
# ============================================================

def generate_session_entries(
    symbol,
    df,
    start_ms,
    end_ms
):
    """
    Entry is based on the 30m candle that closes
    exactly at the session start.

    Example:
    If London starts at 08:00,
    the entry candle must open at 07:30
    and close at 08:00.
    """

    timestamp_to_index = {
        int(timestamp): index
        for index, timestamp in enumerate(
            df["timestamp"].tolist()
        )
    }

    entries = []

    start_dt = from_milliseconds(start_ms)
    end_dt = from_milliseconds(end_ms)

    for session_name, config in SESSIONS.items():

        session_tz = ZoneInfo(
            config["timezone"]
        )

        local_start = start_dt.astimezone(
            session_tz
        ).date()

        local_end = end_dt.astimezone(
            session_tz
        ).date()

        current_date = local_start

        while current_date <= local_end:

            local_session_dt = datetime(
                current_date.year,
                current_date.month,
                current_date.day,
                config["hour"],
                config["minute"],
                tzinfo=session_tz,
            )

            session_utc = local_session_dt.astimezone(
                timezone.utc
            )

            session_ms = to_milliseconds(
                session_utc
            )

            entry_candle_open_ms = (
                session_ms - INTERVAL_MS
            )

            if not (
                start_ms <= entry_candle_open_ms < end_ms
            ):
                current_date += timedelta(days=1)
                continue

            entry_index = timestamp_to_index.get(
                entry_candle_open_ms
            )

            if entry_index is None:
                current_date += timedelta(days=1)
                continue

            entry_candle = df.iloc[entry_index]

            # Confirm that the candle closes exactly
            # at the session start.
            if (
                int(entry_candle["timestamp"])
                + INTERVAL_MS
                != session_ms
            ):
                current_date += timedelta(days=1)
                continue

            # Require a complete 24-hour forward window.
            deadline_ms = (
                session_ms + MAX_HOLD_MS
            )

            last_required_open_ms = (
                deadline_ms - INTERVAL_MS
            )

            last_required_index = timestamp_to_index.get(
                last_required_open_ms
            )

            if last_required_index is None:
                current_date += timedelta(days=1)
                continue

            entries.append({
                "symbol": symbol,
                "session": session_name,
                "session_time_utc": session_utc.isoformat(),
                "session_time_ms": session_ms,
                "entry_index": entry_index,
                "entry_candle_time_ms": entry_candle_open_ms,
                "reference_price": float(
                    entry_candle["close"]
                ),
            })

            current_date += timedelta(days=1)

    entries.sort(
        key=lambda item: item["session_time_ms"]
    )

    return entries


# ============================================================
# TRADE SIMULATION
# ============================================================

def simulate_trade(
    df,
    entry,
    direction,
    stop_pct,
    rr
):
    """
    Simulates one trade.

    Assumptions:
    - Entry uses the previous candle close.
    - Adverse slippage is applied to entry and exit.
    - Taker fee is charged on both sides.
    - SL is checked before TP if both are touched
      inside the same candle.
    - Maximum holding period is 24 hours.
    """

    entry_index = int(
        entry["entry_index"]
    )

    reference_price = float(
        entry["reference_price"]
    )

    session_time_ms = int(
        entry["session_time_ms"]
    )

    deadline_ms = (
        session_time_ms + MAX_HOLD_MS
    )

    # --------------------------------------------------------
    # Entry fill with adverse slippage
    # --------------------------------------------------------

    if direction == "LONG":
        entry_price = (
            reference_price * (1 + SLIPPAGE)
        )

        stop_price = (
            entry_price * (1 - stop_pct)
        )

        target_price = (
            entry_price * (1 + stop_pct * rr)
        )

    elif direction == "SHORT":
        entry_price = (
            reference_price * (1 - SLIPPAGE)
        )

        stop_price = (
            entry_price * (1 + stop_pct)
        )

        target_price = (
            entry_price * (1 - stop_pct * rr)
        )

    else:
        raise ValueError(
            f"Invalid direction: {direction}"
        )

    # --------------------------------------------------------
    # Scan only candles after entry
    # --------------------------------------------------------

    exit_reason = "TIME"
    exit_reference_price = None
    exit_timestamp_ms = None

    last_valid_candle = None

    for index in range(
        entry_index + 1,
        len(df)
    ):

        candle = df.iloc[index]

        candle_time_ms = int(
            candle["timestamp"]
        )

        if candle_time_ms >= deadline_ms:
            break

        if (
            candle_time_ms + INTERVAL_MS
            > deadline_ms
        ):
            break

        last_valid_candle = candle

        candle_high = float(
            candle["high"]
        )

        candle_low = float(
            candle["low"]
        )

        # ----------------------------------------------------
        # LONG
        # ----------------------------------------------------

        if direction == "LONG":

            stop_hit = (
                candle_low <= stop_price
            )

            target_hit = (
                candle_high >= target_price
            )

            # Conservative assumption:
            # if both hit in one candle, SL first.
            if stop_hit:
                exit_reason = "SL"
                exit_reference_price = stop_price
                exit_timestamp_ms = candle_time_ms
                break

            if target_hit:
                exit_reason = "TP"
                exit_reference_price = target_price
                exit_timestamp_ms = candle_time_ms
                break

        # ----------------------------------------------------
        # SHORT
        # ----------------------------------------------------

        else:

            stop_hit = (
                candle_high >= stop_price
            )

            target_hit = (
                candle_low <= target_price
            )

            if stop_hit:
                exit_reason = "SL"
                exit_reference_price = stop_price
                exit_timestamp_ms = candle_time_ms
                break

            if target_hit:
                exit_reason = "TP"
                exit_reference_price = target_price
                exit_timestamp_ms = candle_time_ms
                break

    # --------------------------------------------------------
    # TIME EXIT
    # --------------------------------------------------------

    if exit_reference_price is None:

        if last_valid_candle is None:
            return None

        exit_reference_price = float(
            last_valid_candle["close"]
        )

        exit_timestamp_ms = (
            int(last_valid_candle["timestamp"])
            + INTERVAL_MS
        )

        exit_reason = "TIME"

    # --------------------------------------------------------
    # Exit slippage
    # --------------------------------------------------------

    if direction == "LONG":
        exit_price = (
            exit_reference_price * (1 - SLIPPAGE)
        )

        gross_pct = (
            exit_price / entry_price
        ) - 1

    else:
        exit_price = (
            exit_reference_price * (1 + SLIPPAGE)
        )

        gross_pct = (
            entry_price / exit_price
        ) - 1

    # --------------------------------------------------------
    # Fees
    # --------------------------------------------------------

    entry_fee_pct = TAKER_FEE
    exit_fee_pct = TAKER_FEE

    total_fee_pct = (
        entry_fee_pct + exit_fee_pct
    )

    net_pct = gross_pct - total_fee_pct

    # R is measured against the configured stop distance.
    net_r = net_pct / stop_pct

    # --------------------------------------------------------
    # Return trade record
    # --------------------------------------------------------

    return {
        "symbol": entry["symbol"],
        "session": entry["session"],
        "session_time_utc": entry["session_time_utc"],
        "direction": direction,

        "stop_pct": stop_pct,
        "rr_target": rr,

        "reference_entry_price": reference_price,
        "entry_price": entry_price,

        "stop_price": stop_price,
        "target_price": target_price,

        "exit_reference_price": exit_reference_price,
        "exit_price": exit_price,

        "exit_reason": exit_reason,

        "entry_time_ms": session_time_ms,
        "exit_time_ms": exit_timestamp_ms,

        "gross_pct": gross_pct * 100,
        "fee_pct": total_fee_pct * 100,
        "net_pct": net_pct * 100,
        "net_r": net_r,

        "holding_hours": (
            exit_timestamp_ms - session_time_ms
        ) / (60 * 60 * 1000),
    }

# ============================================================
# PERFORMANCE METRICS
# ============================================================

def calculate_max_drawdown_r(trades):
    """
    Maximum drawdown calculated chronologically
    for one specific configuration.
    """

    if not trades:
        return 0.0

    ordered = sorted(
        trades,
        key=lambda trade: (
            trade["exit_time_ms"],
            trade["entry_time_ms"]
        )
    )

    equity = 0.0
    peak = 0.0
    max_drawdown = 0.0

    for trade in ordered:
        equity += float(trade["net_r"])

        peak = max(
            peak,
            equity
        )

        drawdown = peak - equity

        max_drawdown = max(
            max_drawdown,
            drawdown
        )

    return max_drawdown


def calculate_profit_factor_r(trades):
    positive = sum(
        trade["net_r"]
        for trade in trades
        if trade["net_r"] > 0
    )

    negative = abs(sum(
        trade["net_r"]
        for trade in trades
        if trade["net_r"] < 0
    ))

    if negative == 0:
        return float("inf") if positive > 0 else 0.0

    return positive / negative


def calculate_metrics(trades):
    if not trades:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "total_net_pct": 0.0,
            "average_net_pct": 0.0,
            "total_net_r": 0.0,
            "average_net_r": 0.0,
            "profit_factor_r": 0.0,
            "max_drawdown_r": 0.0,
            "tp_count": 0,
            "sl_count": 0,
            "time_count": 0,
        }

    wins = sum(
        1 for trade in trades
        if trade["net_pct"] > 0
    )

    losses = sum(
        1 for trade in trades
        if trade["net_pct"] <= 0
    )

    total_net_pct = sum(
        trade["net_pct"]
        for trade in trades
    )

    total_net_r = sum(
        trade["net_r"]
        for trade in trades
    )

    return {
        "trades": len(trades),
        "wins": wins,
        "losses": losses,

        "win_rate_pct": (
            wins / len(trades) * 100
        ),

        "total_net_pct": total_net_pct,

        "average_net_pct": (
            total_net_pct / len(trades)
        ),

        "total_net_r": total_net_r,

        "average_net_r": (
            total_net_r / len(trades)
        ),

        "profit_factor_r": calculate_profit_factor_r(
            trades
        ),

        "max_drawdown_r": calculate_max_drawdown_r(
            trades
        ),

        "tp_count": sum(
            1 for trade in trades
            if trade["exit_reason"] == "TP"
        ),

        "sl_count": sum(
            1 for trade in trades
            if trade["exit_reason"] == "SL"
        ),

        "time_count": sum(
            1 for trade in trades
            if trade["exit_reason"] == "TIME"
        ),
    }


# ============================================================
# GROUPING AND RANKING
# ============================================================

def group_trades(trades, keys):
    groups = defaultdict(list)

    for trade in trades:
        group_key = tuple(
            trade[key]
            for key in keys
        )

        groups[group_key].append(trade)

    return groups


def build_ranking(
    trades,
    group_keys,
    ranking_type
):
    groups = group_trades(
        trades,
        group_keys
    )

    ranking = []

    for group_key, group in groups.items():

        metrics = calculate_metrics(
            group
        )

        row = {
            "ranking_type": ranking_type,
        }

        for key, value in zip(
            group_keys,
            group_key
        ):
            row[key] = value

        row.update(metrics)

        ranking.append(row)

    if not ranking:
        return pd.DataFrame()

    result = pd.DataFrame(ranking)

    result = result.sort_values(
        by=[
            "total_net_r",
            "profit_factor_r",
            "win_rate_pct",
            "trades",
        ],
        ascending=[
            False,
            False,
            False,
            False,
        ],
    ).reset_index(drop=True)

    result.insert(
        0,
        "rank",
        range(1, len(result) + 1)
    )

    return result


# ============================================================
# CONFIGURATION RANKING
# ============================================================

def build_all_rankings(trades):

    rankings = {}

    # Every exact configuration:
    # symbol + session + direction + stop + RR
    rankings["detailed_ranking"] = build_ranking(
        trades,
        [
            "symbol",
            "session",
            "direction",
            "stop_pct",
            "rr_target",
        ],
        "DETAILED",
    )

    # Session comparison across all symbols,
    # directions, stops and targets.
    rankings["session_ranking"] = build_ranking(
        trades,
        [
            "session",
        ],
        "SESSION",
    )

    # Symbol and session comparison.
    rankings["symbol_session_ranking"] = build_ranking(
        trades,
        [
            "symbol",
            "session",
        ],
        "SYMBOL_SESSION",
    )

    # Direction comparison.
    rankings["direction_ranking"] = build_ranking(
        trades,
        [
            "direction",
        ],
        "DIRECTION",
    )

    # Exact stop and RR configuration comparison.
    rankings["configuration_ranking"] = build_ranking(
        trades,
        [
            "stop_pct",
            "rr_target",
        ],
        "CONFIGURATION",
    )

    return rankings


# ============================================================
# MISSING SESSION ENTRIES
# ============================================================

def build_missing_entries(
    symbol_entries,
    symbol_data
):
    rows = []

    for symbol in SYMBOLS:

        available = symbol_entries.get(
            symbol,
            []
        )

        found = {
            (
                item["session"],
                item["session_time_utc"],
            )
            for item in available
        }

        if symbol not in symbol_data:
            continue

        df = symbol_data[symbol]

        if df.empty:
            continue

        first_time = from_milliseconds(
            int(df["timestamp"].iloc[0])
        )

        last_time = from_milliseconds(
            int(df["timestamp"].iloc[-1])
            + INTERVAL_MS
        )

        for session_name, config in SESSIONS.items():

            session_tz = ZoneInfo(
                config["timezone"]
            )

            local_start = first_time.astimezone(
                session_tz
            ).date()

            local_end = last_time.astimezone(
                session_tz
            ).date()

            current_date = local_start

            while current_date <= local_end:

                local_dt = datetime(
                    current_date.year,
                    current_date.month,
                    current_date.day,
                    config["hour"],
                    config["minute"],
                    tzinfo=session_tz,
                )

                session_utc = local_dt.astimezone(
                    timezone.utc
                )

                session_ms = to_milliseconds(
                    session_utc
                )

                entry_candle_ms = (
                    session_ms - INTERVAL_MS
                )

                if (
                    int(df["timestamp"].iloc[0])
                    <= entry_candle_ms
                    < int(df["timestamp"].iloc[-1])
                ):

                    session_iso = session_utc.isoformat()

                    if (
                        session_name,
                        session_iso
                    ) not in found:

                        rows.append({
                            "symbol": symbol,
                            "session": session_name,
                            "session_time_utc": session_iso,
                            "reason": (
                                "Missing exact entry candle "
                                "or incomplete 24h forward data"
                            ),
                        })

                current_date += timedelta(days=1)

    return pd.DataFrame(rows)


# ============================================================
# SAVE CSV
# ============================================================

def save_dataframe(df, filename):
    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    df.to_csv(
        path,
        index=False
    )

    print(
        f"[SAVED] {path}"
    )

# ============================================================
# MAIN BACKTEST
# ============================================================

def run_backtest():

    print("=" * 65)
    print("XT FUTURES 30M SESSION BACKTEST")
    print("=" * 65)

    start_ms, end_ms = get_backtest_period()

    print(
        "[PERIOD]",
        from_milliseconds(start_ms),
        "->",
        from_milliseconds(end_ms)
    )

    print("[SYMBOLS]", SYMBOLS)
    print("[INTERVAL]", INTERVAL)
    print("[STOPS]", STOP_PCTS)
    print("[RR]", RR_VALUES)
    print("[DIRECTIONS]", DIRECTIONS)

    # --------------------------------------------------------
    # Download and validate data
    # --------------------------------------------------------

    symbol_data = {}
    symbol_entries = {}

    for symbol in SYMBOLS:

        print("\n" + "=" * 65)
        print(f"PROCESSING {symbol}")
        print("=" * 65)

        df = load_or_download_symbol(
            symbol,
            start_ms,
            end_ms
        )

        df = validate_symbol_data(
            symbol,
            df
        )

        symbol_data[symbol] = df

        entries = generate_session_entries(
            symbol,
            df,
            start_ms,
            end_ms
        )

        symbol_entries[symbol] = entries

        print(
            f"[ENTRIES] {symbol}: {len(entries)}"
        )

    # --------------------------------------------------------
    # Simulate all configurations
    # --------------------------------------------------------

    all_trades = []

    total_tasks = sum(
        len(symbol_entries[symbol])
        * len(DIRECTIONS)
        * len(STOP_PCTS)
        * len(RR_VALUES)
        for symbol in SYMBOLS
    )

    completed = 0

    print("\n" + "=" * 65)
    print(f"SIMULATING {total_tasks} CONFIGURATIONS")
    print("=" * 65)

    for symbol in SYMBOLS:

        df = symbol_data[symbol]

        entries = symbol_entries[symbol]

        for entry in entries:

            for direction in DIRECTIONS:

                for stop_pct in STOP_PCTS:

                    for rr in RR_VALUES:

                        completed += 1

                        trade = simulate_trade(
                            df=df,
                            entry=entry,
                            direction=direction,
                            stop_pct=stop_pct,
                            rr=rr,
                        )

                        if trade is not None:
                            all_trades.append(trade)

                        if (
                            completed % 500 == 0
                            or completed == total_tasks
                        ):
                            print(
                                f"[PROGRESS] "
                                f"{completed}/{total_tasks}"
                            )

    # --------------------------------------------------------
    # Save detailed trades
    # --------------------------------------------------------

    trades_df = pd.DataFrame(
        all_trades
    )

    if trades_df.empty:
        raise RuntimeError(
            "No trades were generated. "
            "Check API data and session candle availability."
        )

    trades_df = trades_df.sort_values(
        [
            "session_time_utc",
            "symbol",
            "session",
            "direction",
            "stop_pct",
            "rr_target",
        ]
    ).reset_index(drop=True)

    save_dataframe(
        trades_df,
        "trades.csv"
    )

    # --------------------------------------------------------
    # Build rankings
    # --------------------------------------------------------

    rankings = build_all_rankings(
        all_trades
    )

    ranking_filenames = {
        "detailed_ranking": "detailed_ranking.csv",
        "session_ranking": "session_ranking.csv",
        "symbol_session_ranking": "symbol_session_ranking.csv",
        "direction_ranking": "direction_ranking.csv",
        "configuration_ranking": "configuration_ranking.csv",
    }

    for ranking_name, filename in ranking_filenames.items():

        ranking_df = rankings[ranking_name]

        if ranking_df.empty:
            ranking_df = pd.DataFrame()

        save_dataframe(
            ranking_df,
            filename
        )

    # --------------------------------------------------------
    # Missing entries report
    # --------------------------------------------------------

    missing_df = build_missing_entries(
        symbol_entries,
        symbol_data
    )

    save_dataframe(
        missing_df,
        "missing_entries.csv"
    )

    # --------------------------------------------------------
    # Global metrics
    # --------------------------------------------------------

    global_metrics = calculate_metrics(
        all_trades
    )

    # --------------------------------------------------------
    # Data coverage
    # --------------------------------------------------------

    coverage = {}

    for symbol, df in symbol_data.items():

        expected_candles = (
            end_ms - start_ms
        ) // INTERVAL_MS

        actual_candles = len(df)

        coverage[symbol] = {
            "actual_candles": int(actual_candles),
            "expected_candles": int(expected_candles),
            "coverage_pct": (
                actual_candles / expected_candles * 100
                if expected_candles
                else 0
            ),
            "first_candle_utc": from_milliseconds(
                int(df["timestamp"].iloc[0])
            ).isoformat(),
            "last_candle_utc": from_milliseconds(
                int(df["timestamp"].iloc[-1])
            ).isoformat(),
        }

    # --------------------------------------------------------
    # Summary JSON
    # --------------------------------------------------------

    summary = {
        "backtest": {
            "exchange": "XT",
            "interval": INTERVAL,
            "symbols": SYMBOLS,
            "start_utc": from_milliseconds(
                start_ms
            ).isoformat(),
            "end_utc": from_milliseconds(
                end_ms
            ).isoformat(),
            "stop_percentages": STOP_PCTS,
            "risk_reward_targets": RR_VALUES,
            "directions": DIRECTIONS,
            "sessions": SESSIONS,
        },

        "execution_assumptions": {
            "entry": (
                "Previous 30m candle close, "
                "with adverse slippage"
            ),
            "taker_fee_per_side": TAKER_FEE,
            "slippage_per_side": SLIPPAGE,
            "maximum_holding_hours": MAX_HOLD_HOURS,
            "same_candle_sl_tp_rule": "SL first",
            "timeout_exit": (
                "Close of last complete candle "
                "before 24h deadline"
            ),
            "funding_included": False,
        },

        "data_coverage": coverage,

        "total_trades": len(all_trades),

        "global_metrics": global_metrics,

        "missing_entry_count": len(missing_df),

        "ranking_files": list(
            ranking_filenames.values()
        ),
    }

    summary_path = os.path.join(
        OUTPUT_DIR,
        "summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    print(
        f"[SAVED] {summary_path}"
    )

    # --------------------------------------------------------
    # Print final report
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("BACKTEST FINISHED")
    print("=" * 65)

    print(
        f"Total simulated trades: {len(all_trades)}"
    )

    print(
        f"Win rate: "
        f"{global_metrics['win_rate_pct']:.2f}%"
    )

    print(
        f"Total net R: "
        f"{global_metrics['total_net_r']:.3f}"
    )

    print(
        f"Average net R: "
        f"{global_metrics['average_net_r']:.3f}"
    )

    print(
        f"Total net %: "
        f"{global_metrics['total_net_pct']:.3f}%"
    )

    print(
        f"TP: {global_metrics['tp_count']} | "
        f"SL: {global_metrics['sl_count']} | "
        f"TIME: {global_metrics['time_count']}"
    )

    print("\nTOP DETAILED CONFIGURATIONS")

    detailed = rankings["detailed_ranking"]

    if not detailed.empty:
        print(
            detailed.head(20).to_string(
                index=False
            )
        )

    print("\nTOP SESSIONS")

    session_ranking = rankings["session_ranking"]

    if not session_ranking.empty:
        print(
            session_ranking.to_string(
                index=False
            )
        )

    print("\nAll files saved in:", OUTPUT_DIR)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_backtest()
