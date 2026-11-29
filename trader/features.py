"""Indicators, computed once per run on the whole panel.

Every indicator is causal: the value at row k uses only rows <= k
(rolling windows, EWMAs and shifts). The engine reads row k at step k.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def resolve_params(common: dict, book: dict) -> dict:
    p = dict(common)
    p.update(book.get("params", {}))
    bpd = book["bars_per_day"]
    p["bars_per_day"] = bpd
    p["bars_per_year"] = bpd * book["trading_days_per_year"]
    b = lambda days: max(2, int(round(days * bpd)))
    p["vol_halflife_bars"] = b(p["vol_halflife_days"])
    p["trend_horizons_bars"] = [b(d) for d in p["trend_horizons_days"]]
    p["er_bars"] = b(p["er_days"])
    p["pb_z_bars"] = b(p["pb_z_days"])
    p["pb_slow_bars"] = b(p["pb_slow_ema_days"])
    p["rot_horizons_bars"] = [b(d) for d in p["rot_horizons_days"]]
    p["meta_lambda"] = 0.5 ** (1.0 / b(p["meta_halflife_days"]))
    p["cov_bars"] = b(p["cov_days"])
    p["cov_halflife_bars"] = b(p["cov_halflife_days"])
    p["cooldown_bars"] = b(p["cooldown_days"])
    p["smooth_alpha"] = 1.0 - 0.5 ** (1.0 / max(1e-9, p["smooth_halflife_decisions"]))
    p["interval_minutes"] = {"5m": 5, "15m": 15, "30m": 30, "60m": 60, "1h": 60}[book["interval"]]
    p["max_weight"] = book["risk"]["max_weight"]
    p["target_vol"] = book["risk"]["target_vol"]
    p["warmup_bars"] = max(p["trend_horizons_bars"] + p["rot_horizons_bars"]
                           + [p["pb_slow_bars"] * 2, p["vol_halflife_bars"] * 3])
    return p


def _tstat_score(logp: pd.DataFrame, sigma: pd.DataFrame, horizons) -> pd.DataFrame:
    parts = []
    for L in horizons:
        t = (logp - logp.shift(L)) / (sigma * np.sqrt(L))
        parts.append(t.clip(-2, 2) / 2.0)
    return sum(parts) / len(parts)  # NaN until the longest horizon is available


@dataclass
class Features:
    idx: pd.DatetimeIndex
    syms: list
    open: np.ndarray
    close: np.ndarray
    ret: np.ndarray        # simple close-to-close return, 0 where unknown
    logret: np.ndarray     # log return, 0 where unknown
    sigma: np.ndarray      # per-bar volatility
    trend: np.ndarray      # [-1, 1]
    er: np.ndarray         # efficiency ratio [0, 1]
    z: np.ndarray          # z-score vs 1-day mean
    uptrend: np.ndarray    # bool
    xs: np.ndarray         # cross-sectional momentum score
    valid: np.ndarray      # bool
    bench_close: np.ndarray
    bench_trend: np.ndarray

    def k_of(self, ts) -> int:
        return int(self.idx.get_loc(ts))


def compute_features(opn: pd.DataFrame, close: pd.DataFrame, bench_close: pd.Series, p: dict) -> Features:
    logp = np.log(close)
    lr = logp.diff()
    sigma = lr.ewm(halflife=p["vol_halflife_bars"], min_periods=p["vol_halflife_bars"]).std()
    sigma = sigma.clip(lower=1e-6)

    trend = _tstat_score(logp, sigma, p["trend_horizons_bars"])
    n = p["er_bars"]
    er = (close - close.shift(n)).abs() / close.diff().abs().rolling(n).sum()
    zn = p["pb_z_bars"]
    z = (close - close.rolling(zn).mean()) / close.rolling(zn).std()
    slow = close.ewm(span=p["pb_slow_bars"], adjust=False, min_periods=p["pb_slow_bars"]).mean()
    uptrend = (close > slow) & (slow > slow.shift(p["bars_per_day"]))
    xs = _tstat_score(logp, sigma, p["rot_horizons_bars"])

    bl = np.log(bench_close.astype(float))
    bsig = bl.diff().ewm(halflife=p["vol_halflife_bars"], min_periods=p["vol_halflife_bars"]).std().clip(lower=1e-6)
    btrend = _tstat_score(bl.to_frame(), bsig.to_frame(), p["trend_horizons_bars"]).iloc[:, 0]

    valid = close.notna() & sigma.notna() & trend.notna() & xs.notna()
    ret = close.pct_change(fill_method=None)
    return Features(
        idx=close.index,
        syms=list(close.columns),
        open=opn.to_numpy(float),
        close=close.to_numpy(float),
        ret=np.nan_to_num(ret.to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0),
        logret=np.nan_to_num(lr.to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0),
        sigma=sigma.to_numpy(float),
        trend=trend.to_numpy(float),
        er=er.to_numpy(float),
        z=z.to_numpy(float),
        uptrend=uptrend.to_numpy(bool),
        xs=xs.to_numpy(float),
        valid=valid.to_numpy(bool),
        bench_close=bench_close.to_numpy(float),
        bench_trend=btrend.to_numpy(float),
    )
