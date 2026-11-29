"""Offline correctness tests on simulated markets (no internet needed).

  python -m trader selftest

Checks: cost model arithmetic, data parsing, no look-ahead, accounting identity,
live 15-minute stepping == one-shot replay (state survives JSON round trips),
trailing stops + cooldown, and that the dashboard JSON is complete.
"""
from __future__ import annotations

import copy
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .costs import CostModel
from .data import _yf_extract, build_panel, normalize_ohlc
from .engine import Engine
from .features import compute_features, resolve_params
from .runner import load_config, run_book

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# ----------------------------------------------------------------- simulated market
def nse_index(days, start="2026-09-01"):
    out = []
    d = pd.Timestamp(start, tz="UTC")
    while len(out) < days * 25:
        if d.weekday() < 5:
            base = d + pd.Timedelta(hours=3, minutes=45)  # 09:15 IST
            out += [base + pd.Timedelta(minutes=15 * j) for j in range(25)]
        d += pd.Timedelta(days=1)
    return pd.DatetimeIndex(out)


def make_market(syms, bench, idx, bpd, seed=0, shock=None):
    rng = np.random.default_rng(seed)
    T = len(idx)
    regime = np.zeros(T)
    t = 0
    while t < T:  # alternating trend / chop / selloff regimes
        L = int(rng.integers(2, 6) * bpd)
        regime[t:t + L] = rng.choice([0.0008, 0.0, -0.0006, 0.0003])
        t += L
    mkt = regime + rng.normal(0, 0.0025, T)
    new_day = np.r_[True, np.diff(idx.normalize()) > pd.Timedelta(0)]
    frames = {}
    for j, s in enumerate(syms):
        beta = 0.6 + 0.8 * rng.random()
        drift = rng.normal(0, 0.0002)
        r = beta * mkt + drift + rng.normal(0, 0.003, T)
        if shock and s == shock["sym"]:
            r[shock["at"]:shock["at"] + shock["len"]] += shock["per_bar"]
        gap = np.where(new_day, rng.normal(0, 0.006, T), rng.normal(0, 0.0005, T))
        close = 100 * (1 + j) * np.exp(np.cumsum(r + gap))
        opn = np.r_[close[0], close[:-1]] * np.exp(gap)
        frames[s] = pd.DataFrame({"open": opn, "close": close}, index=idx)
    frames[bench] = pd.DataFrame({"open": 100 * np.exp(np.cumsum(mkt)), "close": 100 * np.exp(np.cumsum(mkt))}, index=idx)
    return frames


def fake_fetch(frames):
    def fetch(book, now, log=print):
        return {s: df[df.index <= now] for s, df in frames.items()}
    return fetch


def sim_book(kind="nse", capital=100000):
    _, books = load_config()
    base = copy.deepcopy(next(b for b in books if b["name"] == kind))
    n = 10 if kind == "nse" else 6
    base["universe"] = [f"SIM{i}" for i in range(n)]
    base["benchmark"] = "^BENCH" if kind == "nse" else "SIM0"
    base["capital"] = capital
    base["grace_minutes"] = 0
    base["name"] = f"sim_{kind}"
    return base


def features_for(book, frames, now):
    common, _ = load_config()
    p = resolve_params(common, book)
    opn, close, bench = build_panel(frames, book, now)
    return p, compute_features(opn, close, bench, p)


# ----------------------------------------------------------------- tests
def test_costs():
    print("cost model")
    c = CostModel({"model": "nse_delivery", "slippage_bps": 5})
    buy = c.fees("buy", 100000)
    sell = c.fees("sell", 100000)
    exp_buy = 100 + 3.22 + 0.10 + 15 + 0.18 * (3.22 + 0.10)
    exp_sell = 100 + 3.22 + 0.10 + 0.18 * (3.22 + 0.10) + 15.34
    check("NSE buy of Rs 1,00,000 costs Rs 118.92", abs(buy - exp_buy) < 1e-6, f"{buy:.4f}")
    check("NSE sell of Rs 1,00,000 costs Rs 119.26", abs(sell - exp_sell) < 1e-6, f"{sell:.4f}")
    f = CostModel({"model": "flat", "fee_rate": 0.001})
    check("flat 0.1% fee", abs(f.fees("buy", 1000) - 1.0) < 1e-12)


def test_parsing():
    print("data parsing")
    idx = pd.date_range("2026-11-02 03:45", periods=4, freq="15min", tz="UTC")
    fields = ["Open", "High", "Low", "Close", "Volume"]
    vals = np.arange(4 * 10, dtype=float).reshape(4, 10) + 1
    a = pd.DataFrame(vals, index=idx, columns=pd.MultiIndex.from_product([["AAA.NS", "BBB.NS"], fields]))
    b = pd.DataFrame(vals, index=idx, columns=pd.MultiIndex.from_product([fields, ["AAA.NS", "BBB.NS"]]))
    ea, eb = _yf_extract(a, "BBB.NS", 2), _yf_extract(b, "BBB.NS", 2)
    check("yfinance (ticker, field) columns", ea is not None and list(normalize_ohlc(ea).columns) == ["open", "close"])
    check("yfinance (field, ticker) columns", eb is not None and len(normalize_ohlc(eb)) == 4)
    rows = [[1764300600, 1, 2, 1.5, 1.7, 10], [1764299700, 1, 2, 1.4, 1.5, 10]]  # newest first, like Coinbase
    cb = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    cb.index = pd.to_datetime(cb["time"], unit="s", utc=True)
    n = normalize_ohlc(cb[["open", "close"]])
    check("Coinbase candles sorted oldest->newest", n.index.is_monotonic_increasing and n["close"].iloc[-1] == 1.7)


def run_steps(eng, F, ks, invariant=True):
    bad = []
    for k in ks:
        eng.step(F, k)
        if invariant:
            eq = eng.equity()
            direct = eng.cash + sum(p["qty"] * eng.last_px[s] for s, p in eng.pos.items())
            if eng.cash < -1e-6 or any(p["qty"] < 0 for p in eng.pos.values()) or abs(eq - direct) > 1e-6:
                bad.append(k)
            if eng.book["integer_shares"] and any(abs(p["qty"] - round(p["qty"])) > 1e-9 for p in eng.pos.values()):
                bad.append(k)
    return bad


def test_engine_accounting():
    print("engine accounting")
    for kind in ["nse", "crypto"]:
        book = sim_book(kind)
        bpd = book["bars_per_day"]
        idx = nse_index(45) if kind == "nse" else pd.date_range("2026-10-01", periods=30 * bpd, freq="15min", tz="UTC")
        frames = make_market(book["universe"], book["benchmark"], idx, bpd, seed=7)
        p, F = features_for(book, frames, idx[-1] + pd.Timedelta(days=1))
        eng = Engine(book, p, book["universe"])
        bad = run_steps(eng, F, range(len(F.idx)))
        check(f"{kind}: cash>=0, no shorts, equity identity at every bar", not bad, f"{len(F.idx)} bars, {len(eng.trades)} trades")
        recon = book["capital"] + eng.realized + sum(p["qty"] * (eng.last_px[s] - p["avg_cost"]) for s, p in eng.pos.items())
        check(f"{kind}: equity = capital + realized + unrealized (fees inside)", abs(recon - eng.equity()) < 1e-6,
              f"equity {eng.equity():.2f}, fees {eng.fees:.2f}")
        check(f"{kind}: engine actually trades", len(eng.trades) > 5)


def test_no_lookahead():
    print("no look-ahead")
    book = sim_book("nse")
    idx = nse_index(40)
    frames = make_market(book["universe"], book["benchmark"], idx, 25, seed=3)
    K0 = len(idx) - 120
    p, F = features_for(book, frames, idx[-1] + pd.Timedelta(days=1))
    rng = np.random.default_rng(99)
    frames2 = {}
    for s, df in frames.items():
        d = df.copy()
        m = np.ones(len(d))
        m[K0 + 1:] = np.exp(np.cumsum(rng.normal(0, 0.02, len(d) - K0 - 1)))  # rewrite the future
        d = d.assign(open=d["open"] * m, close=d["close"] * m)
        frames2[s] = d
    _, F2 = features_for(book, frames2, idx[-1] + pd.Timedelta(days=1))
    same_feat = all(np.array_equal(getattr(F, a)[:K0 + 1], getattr(F2, a)[:K0 + 1], equal_nan=True)
                    for a in ["trend", "er", "z", "xs", "sigma", "uptrend", "valid", "bench_trend"])
    check("indicators up to bar K are unchanged when the future is rewritten", same_feat)
    e1, e2 = Engine(book, p, book["universe"]), Engine(book, p, book["universe"])
    run_steps(e1, F, range(len(F.idx)), False)
    run_steps(e2, F2, range(len(F2.idx)), False)
    cut = F.idx[K0].isoformat()
    t1 = [t for t in e1.trades if t["time"] <= cut]
    t2 = [t for t in e2.trades if t["time"] <= cut]
    check("every trade up to bar K is identical with a different future", t1 == t2 and len(t1) > 0, f"{len(t1)} trades compared")
    differs = [t for t in e1.trades if t["time"] > cut] != [t for t in e2.trades if t["time"] > cut]
    check("(sanity) trades after K do change", differs)


def test_live_equals_replay():
    print("live stepping == one-shot replay")
    for kind in ["nse", "crypto"]:
        book = sim_book(kind)
        bpd = book["bars_per_day"]
        idx = nse_index(30) if kind == "nse" else pd.date_range("2026-10-01", periods=14 * bpd, freq="15min", tz="UTC")
        frames = make_market(book["universe"], book["benchmark"], idx, bpd, seed=11)
        fetch = fake_fetch(frames)
        common, _ = load_config()
        start_now = idx[int(len(idx) * 0.75)] + pd.Timedelta(minutes=16)
        end_now = idx[-1] + pd.Timedelta(minutes=16)
        quiet = lambda *a, **k: None
        with tempfile.TemporaryDirectory() as A, tempfile.TemporaryDirectory() as B:
            A, B = Path(A), Path(B)
            for d in (A, B):
                (d / "out").mkdir()
                run_book(book, common, start_now, fetch, quiet, d, d / "out")
            rng = np.random.default_rng(5)
            now, runs = start_now, 0
            while now < end_now:  # cron every 15 min, sometimes late or skipped
                now = min(end_now, now + pd.Timedelta(minutes=15 * int(rng.choice([1, 1, 1, 2, 3]))))
                run_book(book, common, now, fetch, quiet, A, A / "out")
                runs += 1
            run_book(book, common, end_now, fetch, quiet, B, B / "out")
            sa = json.loads((A / f"{book['name']}.json").read_text())
            sb = json.loads((B / f"{book['name']}.json").read_text())
            keys = ["cash", "pos", "trades", "curve", "scores", "fees", "pending"]
            same = all(sa[k] == sb[k] for k in keys)
            check(f"{kind}: {runs} small runs == 1 big run (equity, trades, curve, learning)", same,
                  f"{len(sa['trades'])} live trades, equity {sa['curve'][-1][1]:.2f}")
            ra = json.loads((A / "out" / f"{book['name']}.json").read_text())
            rb = json.loads((B / "out" / f"{book['name']}.json").read_text())
            check(f"{kind}: dashboard files match too", ra["equity"] == rb["equity"] and ra["trades"] == rb["trades"])


def test_stop():
    print("trailing stop")
    book = sim_book("nse")
    book["universe"] = ["SIM0", "SIM1", "SIM2", "SIM3"]
    idx = nse_index(30)
    at = len(idx) - 60
    frames = make_market(book["universe"], book["benchmark"], idx, 25, seed=21,
                         shock={"sym": "SIM1", "at": at, "len": 8, "per_bar": -0.02})
    # make SIM1 a strong uptrend before the crash so the strategy owns it
    d = frames["SIM1"]
    ramp = np.exp(np.r_[np.linspace(0, 0.35, at), np.full(len(d) - at, 0.35)])
    frames["SIM1"] = d.assign(open=d["open"] * ramp, close=d["close"] * ramp)
    p, F = features_for(book, frames, idx[-1] + pd.Timedelta(days=1))
    eng = Engine(book, p, book["universe"])
    run_steps(eng, F, range(len(F.idx)), False)
    held_before = any(t["symbol"] == "SIM1" and t["side"] == "BUY" and t["time"] < F.idx[at].isoformat() for t in eng.trades)
    stops = [t for t in eng.trades if t["symbol"] == "SIM1" and t["reason"] == "trailing stop"]
    check("strategy held the trending stock before the crash", held_before)
    check("trailing stop sold it during the crash", len(stops) > 0,
          stops[0]["time"] if stops else "no stop")
    if stops:
        t_stop = pd.Timestamp(stops[0]["time"])
        k_stop = F.k_of(t_stop)
        rebuys = [t for t in eng.trades if t["symbol"] == "SIM1" and t["side"] == "BUY"
                  and t_stop < pd.Timestamp(t["time"]) <= F.idx[min(len(F.idx) - 1, k_stop + p["cooldown_bars"] - 1)]]
        check("no re-entry during the cooldown", not rebuys)


def test_report_shape():
    print("dashboard JSON")
    book = sim_book("crypto", capital=1000)
    bpd = book["bars_per_day"]
    idx = pd.date_range("2026-10-01", periods=20 * bpd, freq="15min", tz="UTC")
    frames = make_market(book["universe"], book["benchmark"], idx, bpd, seed=2)
    common, _ = load_config()
    with tempfile.TemporaryDirectory() as D:
        D = Path(D)
        now = idx[-200] + pd.Timedelta(minutes=16)
        run_book(book, common, now, fake_fetch(frames), lambda *a, **k: None, D, D / "out")
        rep = run_book(book, common, idx[-1] + pd.Timedelta(minutes=16), fake_fetch(frames), lambda *a, **k: None, D, D / "out")
        need = ["equity", "return_pct", "bh_return_pct", "positions", "trades", "equity_curve", "allocator",
                "expert_return_pct", "risk", "backtest", "pending_orders", "market_open"]
        check("report has every dashboard field", all(k in rep for k in need), ", ".join(k for k in need if k not in rep))
        json.dumps(rep)
        check("report is JSON-serializable and has a curve", len(rep["equity_curve"]) > 50, f"{len(rep['equity_curve'])} points")
        check("allocator weights sum to 1", abs(sum(rep["allocator"].values()) - 1.0) < 0.01, str(rep["allocator"]))


def main():
    print("paper-trader self-test (simulated markets, no internet)\n")
    for t in [test_costs, test_parsing, test_engine_accounting, test_no_lookahead,
              test_live_equals_replay, test_stop, test_report_shape]:
        try:
            t()
        except Exception as e:
            import traceback
            traceback.print_exc()
            check(f"{t.__name__} crashed", False, repr(e))
    fails = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(fails)}/{len(RESULTS)} checks passed")
    return 1 if fails else 0
