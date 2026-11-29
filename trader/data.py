"""Market data: free sources only, completed bars only.

NSE  -> Yahoo Finance via the `yfinance` package (15-minute bars, ~60 days).
Crypto -> Coinbase Exchange public candles (no API key), with yfinance fallback.

Every function returns {symbol: DataFrame[open, close]} indexed by the bar's
START time in UTC. `completed()` drops the bar that is still forming, so the
strategy can never see a price from the future.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

INTERVAL_MINUTES = {"5m": 5, "15m": 15, "30m": 30, "60m": 60, "1h": 60}
COINBASE_URL = "https://api.exchange.coinbase.com/products/{}/candles"


def _to_utc_index(idx) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    if idx.tz is None:
        return idx.tz_localize("UTC")
    return idx.tz_convert("UTC")


def normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: str(c).strip().lower() for c in df.columns})
    if "close" not in df.columns and "adj close" in df.columns:
        df = df.assign(close=df["adj close"])
    if "open" not in df.columns:
        df = df.assign(open=df["close"])
    out = df[["open", "close"]].apply(pd.to_numeric, errors="coerce")
    out.index = _to_utc_index(out.index)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0]
    out = out.assign(open=out["open"].where(out["open"] > 0, out["close"]))
    return out


def completed(df: pd.DataFrame, interval: str, now: pd.Timestamp, grace_minutes: float) -> pd.DataFrame:
    step = pd.Timedelta(minutes=INTERVAL_MINUTES[interval])
    cutoff = now - pd.Timedelta(minutes=grace_minutes)
    return df[df.index + step <= cutoff]


# ----------------------------------------------------------------- yfinance
def _yf_extract(raw: pd.DataFrame, sym: str, n_syms: int):
    if raw is None or len(raw) == 0:
        return None
    cols = raw.columns
    if isinstance(cols, pd.MultiIndex):
        for lvl in range(cols.nlevels):
            if sym in set(cols.get_level_values(lvl)):
                return raw.xs(sym, axis=1, level=lvl)
        return None
    return raw if n_syms == 1 else None


def fetch_yfinance(symbols, interval="15m", period="60d", log=print) -> dict:
    import yfinance as yf  # imported lazily so self-tests run without it

    raw, last_err = None, None
    for attempt in range(3):
        try:
            raw = yf.download(
                tickers=list(symbols), period=period, interval=interval,
                group_by="ticker", auto_adjust=True, progress=False, threads=True,
            )
            if raw is not None and len(raw):
                break
        except Exception as e:  # network hiccup / rate limit
            last_err = e
        time.sleep(3 * (attempt + 1))
    out = {}
    for s in symbols:
        df = _yf_extract(raw, s, len(symbols)) if raw is not None else None
        if df is None or df.dropna(how="all").empty:
            try:
                df = yf.Ticker(s).history(period=period, interval=interval, auto_adjust=True)
            except Exception as e:
                last_err = e
                df = None
        if df is not None and not df.dropna(how="all").empty:
            try:
                out[s] = normalize_ohlc(df)
            except KeyError:
                pass
    if not out and last_err is not None:
        log(f"  yfinance failed: {last_err}")
    return out


# ----------------------------------------------------------------- Coinbase
def fetch_coinbase(products, interval="15m", bars=2400, now=None, log=print) -> dict:
    import requests

    gran = INTERVAL_MINUTES[interval] * 60
    now = now or pd.Timestamp.now(tz="UTC")
    sess = requests.Session()
    sess.headers["User-Agent"] = "paper-trader/1.0 (github actions)"
    out = {}
    for p in products:
        rows, end, need, empty_windows = [], now, bars, 0
        try:
            while need > 0 and empty_windows < 2:
                n = min(300, need)  # Coinbase returns at most 300 candles per request
                start = end - pd.Timedelta(seconds=gran * n)
                for attempt in range(4):
                    r = sess.get(
                        COINBASE_URL.format(p),
                        params={"granularity": gran, "start": start.isoformat(), "end": end.isoformat()},
                        timeout=20,
                    )
                    if r.status_code == 429:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    r.raise_for_status()
                    break
                data = r.json()
                if not isinstance(data, list):
                    break
                empty_windows = empty_windows + 1 if not data else 0
                rows.extend(data)  # [time, low, high, open, close, volume]
                end, need = start, need - n
                time.sleep(0.15)
            if rows:
                df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
                df.index = pd.to_datetime(df["time"], unit="s", utc=True)
                out[p] = normalize_ohlc(df[["open", "close"]])
        except Exception as e:
            log(f"  coinbase {p} failed: {e}")
    return out


# ----------------------------------------------------------------- panel
def fetch_book(book: dict, now: pd.Timestamp, log=print) -> dict:
    syms = list(book["universe"])
    bench = book["benchmark"]
    wanted = syms + ([bench] if bench not in syms else [])
    if book["source"] == "coinbase":
        frames = fetch_coinbase(wanted, book["interval"], book.get("history_bars", 2400), now, log)
        missing = [s for s in wanted if s not in frames]
        if missing:
            log(f"  falling back to yfinance for {missing}")
            try:
                frames.update(fetch_yfinance(missing, book["interval"], "30d", log))
            except Exception as e:
                log(f"  yfinance fallback failed: {e}")
    else:
        frames = fetch_yfinance(wanted, book["interval"], book.get("history", "60d"), log)
    return frames


def build_panel(frames: dict, book: dict, now: pd.Timestamp):
    """Align symbols on one time index. Returns (open, close, bench_close) or None."""
    syms = list(book["universe"])
    bench = book["benchmark"]
    done = {s: completed(df, book["interval"], now, book.get("grace_minutes", 1))
            for s, df in frames.items()}
    have = [s for s in syms if s in done and len(done[s])]
    if len(have) < max(1, len(syms) // 2):
        return None
    close = pd.DataFrame({s: done[s]["close"] for s in have}).sort_index()
    opn = pd.DataFrame({s: done[s]["open"] for s in have}).reindex(close.index)
    close = close.reindex(columns=syms)
    opn = opn.reindex(columns=syms)
    filled = close.ffill(limit=3)              # brief gaps (no trades in a candle)
    opn = opn.where(close.notna(), filled)     # a gap bar opens at the last close
    close = filled
    opn = opn.fillna(close)
    keep = close.notna().mean(axis=1) >= 0.5
    close, opn = close[keep], opn[keep]
    if bench in done and len(done[bench]):
        b = done[bench]["close"]
        bench_close = b.reindex(b.index.union(close.index)).ffill().reindex(close.index)
    else:
        bench_close = close.mean(axis=1) * np.nan
    if bench in syms:
        bench_close = close[bench]
    return opn, close, bench_close
