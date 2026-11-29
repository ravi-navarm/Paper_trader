"""Performance metrics and the JSON files the dashboard (or your own site) reads."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .strategies import EXPERTS


def perf(values, bars_per_year):
    eq = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if len(eq) < 2 or eq[0] <= 0:
        return {"return_pct": 0.0, "max_drawdown_pct": 0.0, "sharpe": None, "vol_pct": None}
    rets = eq[1:] / eq[:-1] - 1.0
    peak = np.maximum.accumulate(eq)
    sd = rets.std()
    return {
        "return_pct": (eq[-1] / eq[0] - 1.0) * 100.0,
        "max_drawdown_pct": float((eq / peak - 1.0).min() * 100.0),
        "sharpe": float(rets.mean() / sd * math.sqrt(bars_per_year)) if sd > 0 and len(rets) >= 20 else None,
        "vol_pct": float(sd * math.sqrt(bars_per_year) * 100.0) if len(rets) >= 20 else None,
    }


def downsample(rows, n=1500):
    if len(rows) <= n:
        return rows
    step = len(rows) / n
    out = [rows[int(i * step)] for i in range(n)]
    if out[-1] is not rows[-1]:
        out.append(rows[-1])
    return out


def trade_stats(trades):
    closed = [t for t in trades if t["side"] == "SELL" and t.get("pnl") is not None]
    wins = [t for t in closed if t["pnl"] > 0]
    return {
        "num_trades": len(trades),
        "closed_trades": len(closed),
        "win_rate_pct": (len(wins) / len(closed) * 100.0) if closed else None,
        "fees_paid": float(sum(t["fees"] for t in trades)),
    }


def _r(x, d=2):
    if x is None:
        return None
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return round(float(x), d)


def market_open(book, now: pd.Timestamp) -> bool:
    if book.get("market") == "24x7":
        return True
    ist = now.tz_convert("Asia/Kolkata")
    if ist.weekday() >= 5:
        return False
    minutes = ist.hour * 60 + ist.minute
    return 9 * 60 + 15 <= minutes < 15 * 60 + 30


def summarize_backtest(eng, p):
    curve = eng.curve
    eqs = [c[1] for c in curve]
    bh = [c[2] for c in curve]
    ix = [c[3] for c in curve]
    m = perf(eqs, p["bars_per_year"])
    out = {
        "start": curve[0][0] if curve else None,
        "end": curve[-1][0] if curve else None,
        "bars": len(curve),
        "return_pct": _r(m["return_pct"]),
        "max_drawdown_pct": _r(m["max_drawdown_pct"]),
        "sharpe": _r(m["sharpe"]),
        "bh_return_pct": _r(perf(bh, p["bars_per_year"])["return_pct"]),
        "index_return_pct": _r(perf(ix, p["bars_per_year"])["return_pct"]) if any(v is not None for v in ix) else None,
        "curve": [[c[0], _r(c[1]), _r(c[2])] for c in downsample(curve, 600)],
        "allocator_end": {e: _r(v, 3) for e, v in eng.last_info.get("allocator", {}).items()},
        "expert_return_pct": {e: _r((v - 1.0) * 100.0) for e, v in eng.shadow_eq.items()},
    }
    out.update({k: (_r(v) if isinstance(v, float) else v) for k, v in trade_stats(eng.trades).items()})
    return out


def build_report(book, p, eng, now: pd.Timestamp, backtest=None, status="ok", note=None):
    cap = eng.capital
    eq = eng.equity()
    curve = eng.curve
    m = perf([c[1] for c in curve], p["bars_per_year"])
    bh_now = curve[-1][2] if curve else cap
    ix_now = curve[-1][3] if curve else None
    positions = []
    for s, pos in sorted(eng.pos.items()):
        last = eng.last_px.get(s, pos["avg_cost"])
        value = pos["qty"] * last
        positions.append({
            "symbol": s, "qty": _r(pos["qty"], 6), "avg_cost": _r(pos["avg_cost"], 4),
            "last": _r(last, 4), "value": _r(value), "weight_pct": _r(value / eq * 100.0 if eq else 0.0),
            "unrealized": _r(value - pos["qty"] * pos["avg_cost"]),
            "unrealized_pct": _r((last / pos["avg_cost"] - 1.0) * 100.0 if pos["avg_cost"] else 0.0),
            "since": pos.get("entry"),
        })
    ts = trade_stats(eng.trades)
    info = eng.last_info or {}
    rep = {
        "book": book["name"], "label": book["label"], "currency": book["currency"],
        "ccy_symbol": book["ccy_symbol"], "status": status, "note": note,
        "updated_at": now.isoformat(), "last_bar": eng.last_bar.isoformat() if eng.last_bar is not None else None,
        "market_open": market_open(book, now), "started_at": eng.started_at,
        "initial_capital": cap, "equity": _r(eq), "cash": _r(eng.cash), "invested": _r(eq - eng.cash),
        "return_pct": _r((eq / cap - 1.0) * 100.0),
        "bh_return_pct": _r((bh_now / cap - 1.0) * 100.0) if bh_now else None,
        "index_return_pct": _r((ix_now / cap - 1.0) * 100.0) if ix_now else None,
        "max_drawdown_pct": _r(m["max_drawdown_pct"]), "sharpe": _r(m["sharpe"]),
        "realized_pnl": _r(eng.realized), "unrealized_pnl": _r(sum(x["unrealized"] for x in positions)),
        "fees_paid": _r(eng.fees), "num_trades": ts["num_trades"], "closed_trades": ts["closed_trades"],
        "win_rate_pct": _r(ts["win_rate_pct"]),
        "positions": positions,
        "pending_orders": [{"symbol": s, "target_weight_pct": _r(o["w"] * 100.0), "reason": o["reason"]}
                           for s, o in (eng.pending or {}).items()],
        "trades": [{**t, "qty": _r(t["qty"], 6), "price": _r(t["price"], 4), "value": _r(t["value"]),
                    "fees": _r(t["fees"]), "pnl": _r(t["pnl"])} for t in eng.trades[-100:][::-1]],
        "equity_curve": [[c[0], _r(c[1]), _r(c[2]), _r(c[3])] for c in downsample(curve)],
        "allocator": {e: _r(v, 3) for e, v in info.get("allocator", {}).items()},
        "expert_return_pct": {e: _r((eng.shadow_eq.get(e, 1.0) - 1.0) * 100.0) for e in EXPERTS},
        "risk": {k: (_r(v, 4) if isinstance(v, float) else v) for k, v in info.items() if k != "allocator"},
        "backtest": backtest,
    }
    return rep
