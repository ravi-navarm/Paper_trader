"""Event-driven paper-trading engine.

The same `step()` runs the historical backtest and the live paper account, so
what you see in the backtest is exactly what the live code would have done.

Timeline for bar k (bars are processed only after they have closed):
  1. fill the orders decided at bar k-1 at bar k's OPEN (+ slippage + fees)
  2. mark the portfolio to bar k's CLOSE, update trailing-stop peaks
  3. learning: score every expert on the return it would have earned
  4. trailing stops
  5. experts -> allocator -> risk overlay -> orders for bar k+1
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .costs import CostModel
from .strategies import EXPERTS, FUNCS, allocator_weights


def _ts(x):
    return pd.Timestamp(x)


class Engine:
    def __init__(self, book: dict, p: dict, syms: list):
        self.book, self.p, self.syms = book, p, list(syms)
        self.costs = CostModel(book["costs"])
        self.shadow_cost = self.costs.est_rate()
        self.capital = float(book["capital"])
        self.reset_portfolio()
        self.expert_state = {e: {} for e in EXPERTS}
        self.prev_w = {e: {} for e in EXPERTS}
        self.prev_turn = {e: 0.0 for e in EXPERTS}
        self.scores = {e: 0.0 for e in EXPERTS}
        self.shadow_eq = {e: 1.0 for e in EXPERTS}
        self.cooldown = {}
        self.smooth = {}
        self.last_bar = None
        self.last_info = {}

    # ------------------------------------------------------------ portfolio
    def reset_portfolio(self):
        self.cash = self.capital
        self.pos = {}          # sym -> {qty, avg_cost, peak, entry}
        self.last_px = {}
        self.fees = 0.0
        self.realized = 0.0
        self.trades = []
        self.peak_equity = self.capital
        self.pending = None    # {sym: {"w": target_weight, "reason": str}}
        self.curve = []        # [iso, equity, buy&hold equity, index equity]
        self.start_px = None
        self.start_bench = None
        self.started_at = None

    def equity(self) -> float:
        return self.cash + sum(pos["qty"] * self.last_px.get(s, pos["avg_cost"])
                               for s, pos in self.pos.items())

    # ------------------------------------------------------------ main step
    def step(self, F, k: int):
        p = self.p
        ts = F.idx[k]
        if self.pending:
            self._execute(F, k)
            self.pending = None

        close = F.close[k]
        for i, s in enumerate(self.syms):
            if np.isfinite(close[i]):
                self.last_px[s] = float(close[i])
        for s, pos in self.pos.items():
            pos["peak"] = max(pos["peak"], self.last_px.get(s, pos["peak"]))
        eq = self.equity()
        self.peak_equity = max(self.peak_equity, eq)

        # learning: what did each expert earn from k-1 to k (after its own costs)?
        r = F.ret[k]
        for e in EXPERTS:
            w = self._vec(self.prev_w[e])
            r_e = float(w @ r) - self.shadow_cost * self.prev_turn[e]
            self.prev_turn[e] = 0.0  # turnover is charged once
            self.scores[e] = p["meta_lambda"] * self.scores[e] + r_e
            self.shadow_eq[e] *= (1.0 + r_e)

        # trailing stops
        for s in list(self.cooldown):
            self.cooldown[s] -= 1
            if self.cooldown[s] <= 0:
                del self.cooldown[s]
        stopped = set()
        sqd = math.sqrt(p["bars_per_day"])
        for s, pos in self.pos.items():
            i = self.syms.index(s)
            sd = F.sigma[k, i] * sqd
            if np.isfinite(close[i]) and np.isfinite(sd):
                if close[i] < pos["peak"] * (1.0 - p["stop_k"] * sd):
                    stopped.add(s)
                    self.cooldown[s] = p["cooldown_bars"]

        # experts -> allocator -> smoothing -> risk overlay (only on decision bars)
        decision = self.is_decision(ts)
        target = None
        if decision:
            W = {}
            for e in EXPERTS:
                w = FUNCS[e](F, k, p, self.expert_state[e])
                W[e] = w
                self.prev_turn[e] = float(np.abs(w - self._vec(self.prev_w[e])).sum())
                self.prev_w[e] = {s: float(v) for s, v in zip(self.syms, w) if v != 0.0}
            pi = allocator_weights(self.scores, p)
            mix = sum(pi[e] * W[e] for e in EXPERTS)
            a = p["smooth_alpha"]
            sm = a * mix + (1.0 - a) * self._vec(self.smooth)
            self.smooth = {s: float(v) for s, v in zip(self.syms, sm) if v > 1e-6}
            target, info = self._overlay(F, k, sm, eq)
            info["allocator"] = pi
            self.last_info = info
        self.pending = self._make_orders(F, k, target, eq, stopped)

        # bookkeeping
        if self.start_px is None and F.valid[k].sum() >= max(1, len(self.syms) // 2):
            self._mark_start(F, k)
        if self.start_px is not None:
            self.curve.append([ts.isoformat(), eq, self._bh(close), self._idx_eq(F, k)])
        self.last_bar = ts

    # ------------------------------------------------------------ helpers
    def _vec(self, d: dict) -> np.ndarray:
        return np.array([d.get(s, 0.0) for s in self.syms])

    def _mark_start(self, F, k):
        close = F.close[k]
        self.start_px = {s: float(close[i]) for i, s in enumerate(self.syms) if np.isfinite(close[i])}
        b = F.bench_close[k]
        self.start_bench = float(b) if np.isfinite(b) else None
        self.started_at = F.idx[k].isoformat()

    def _bh(self, close) -> float:
        rel = [close[i] / self.start_px[s] for i, s in enumerate(self.syms)
               if s in self.start_px and np.isfinite(close[i])]
        return self.capital * float(np.mean(rel)) if rel else self.capital

    def _idx_eq(self, F, k):
        b = F.bench_close[k]
        if self.start_bench and np.isfinite(b):
            return self.capital * float(b) / self.start_bench
        return None

    def _cov(self, F, k, ids):
        W = self.p["cov_bars"]
        lo = max(0, k - W + 1)
        X = F.logret[lo:k + 1][:, ids]
        age = np.arange(X.shape[0])[::-1]
        wt = 0.5 ** (age / self.p["cov_halflife_bars"])
        return (X * wt[:, None]).T @ X / wt.sum() * self.p["bars_per_year"]

    def _overlay(self, F, k, w, eq):
        p = self.p
        w = np.where(F.valid[k], np.nan_to_num(w), 0.0)
        for s in self.cooldown:
            w[self.syms.index(s)] = 0.0
        bt = F.bench_trend[k]
        risk_off = bool(np.isfinite(bt) and bt < p["regime_threshold"])
        if risk_off:
            w = w * p["regime_scale"]
        w = np.minimum(w, p["max_weight"])
        ids = np.nonzero(w > 0)[0]
        vol, vol_scale = 0.0, 1.0
        if len(ids):
            C = self._cov(F, k, ids)
            vol = float(math.sqrt(max(w[ids] @ C @ w[ids], 0.0)))
            if vol > p["target_vol"]:
                vol_scale = p["target_vol"] / vol
        w = w * vol_scale
        dd = 1.0 - eq / self.peak_equity if self.peak_equity > 0 else 0.0
        dd_scale = 1.0
        if dd > p["dd_start"]:
            frac = min(1.0, (dd - p["dd_start"]) / (p["dd_full"] - p["dd_start"]))
            dd_scale = 1.0 - frac * (1.0 - p["dd_min_scale"])
        w = w * dd_scale
        if w.sum() > p["max_gross"]:
            w = w * p["max_gross"] / w.sum()
        info = {"risk_off": risk_off, "bench_trend": float(bt) if np.isfinite(bt) else None,
                "est_vol": vol, "vol_scale": vol_scale, "drawdown": dd, "dd_scale": dd_scale,
                "gross_target": float(w.sum())}
        return w, info

    def is_decision(self, ts) -> bool:
        D = int(self.p["decide_every_minutes"])
        iv = int(self.p["interval_minutes"])
        if D <= iv:
            return True
        m = ts.hour * 60 + ts.minute
        return m % D == (D - iv) % D  # the last bar of each D-minute block

    def _make_orders(self, F, k, w, eq, stopped):
        """Stops can fire on any bar; everything else only on decision bars (w is not None)."""
        p, b = self.p, self.book
        orders = {}
        close = F.close[k]
        ts = F.idx[k]
        min_hold = pd.Timedelta(minutes=int(p["min_hold_hours"] * 60))
        for i, s in enumerate(self.syms):
            if not np.isfinite(close[i]) or eq <= 0:
                continue
            held = s in self.pos
            if held and s in stopped:
                orders[s] = {"w": 0.0, "reason": "trailing stop"}
                continue
            if w is None:
                continue
            tgt = float(w[i])
            if not held:
                if tgt >= p["entry_min_weight"] and tgt * eq >= b["min_position_value"]:
                    orders[s] = {"w": tgt, "reason": "entry"}
                continue
            cur_w = self.pos[s]["qty"] * close[i] / eq
            young = (ts - _ts(self.pos[s]["entry"])) < min_hold
            if tgt < p["exit_max_weight"] or tgt * eq < b["min_position_value"]:
                if not young:
                    orders[s] = {"w": 0.0, "reason": "exit"}
            elif abs(tgt - cur_w) >= max(p["rebalance_band"], p["rebalance_rel"] * cur_w) and not (young and tgt < cur_w):
                orders[s] = {"w": tgt, "reason": "rebalance"}
        return orders or None

    def _execute(self, F, k):
        b = self.book
        opn = F.open[k]
        px = {}
        for i, s in enumerate(self.syms):
            v = opn[i] if np.isfinite(opn[i]) else F.close[k, i]
            if np.isfinite(v):
                px[s] = float(v)
        eq_open = self.cash + sum(pos["qty"] * px.get(s, self.last_px.get(s, pos["avg_cost"]))
                                  for s, pos in self.pos.items())
        slip = self.costs.slippage
        sells, buys = [], []
        for s, o in self.pending.items():
            if s not in px:
                continue
            cur = self.pos[s]["qty"] if s in self.pos else 0.0
            tq = o["w"] * eq_open / px[s]
            tq = math.floor(tq) if b["integer_shares"] else math.floor(tq * 1e6) / 1e6
            d = tq - cur
            if d < 0:
                sells.append((s, -d, tq == 0, o["reason"]))
            elif d > 0:
                buys.append((s, d, o["reason"]))
        ts = F.idx[k].isoformat()
        for s, q, full_exit, reason in sells:
            xp = px[s] * (1.0 - slip)
            value = q * xp
            if value < b["min_trade_value"] and not full_exit:
                continue
            fee = self.costs.fees("sell", value)
            pos = self.pos[s]
            pnl = value - fee - pos["avg_cost"] * q
            self.cash += value - fee
            self.fees += fee
            self.realized += pnl
            pos["qty"] -= q
            if pos["qty"] <= 1e-9:
                del self.pos[s]
            self.trades.append({"time": ts, "symbol": s, "side": "SELL", "qty": q, "price": xp,
                                "value": value, "fees": fee, "pnl": pnl, "reason": reason})
        fee_rate = self.costs.fees("buy", 1e6) / 1e6
        for s, q, reason in sorted(buys, key=lambda x: -x[1] * px[x[0]]):
            xp = px[s] * (1.0 + slip)
            afford = self.cash / (xp * (1.0 + fee_rate + 1e-4))
            afford = math.floor(afford) if b["integer_shares"] else math.floor(afford * 1e6) / 1e6
            q = min(q, max(0, afford))
            while q > 0 and q * xp + self.costs.fees("buy", q * xp) > self.cash:
                q = q - 1 if b["integer_shares"] else math.floor(q * 0.999 * 1e6) / 1e6
            if q <= 0:
                continue
            value = q * xp
            fee = self.costs.fees("buy", value)
            if value < b["min_trade_value"] or value + fee > self.cash + 1e-9:
                continue
            self.cash -= value + fee
            self.fees += fee
            pos = self.pos.get(s)
            if pos is None:
                self.pos[s] = {"qty": q, "avg_cost": (value + fee) / q, "peak": px[s], "entry": ts}
            else:
                tot = pos["qty"] + q
                pos["avg_cost"] = (pos["avg_cost"] * pos["qty"] + value + fee) / tot
                pos["qty"] = tot
            self.trades.append({"time": ts, "symbol": s, "side": "BUY", "qty": q, "price": xp,
                                "value": value, "fees": fee, "pnl": None, "reason": reason})

    # ------------------------------------------------------------ live start
    def go_live(self, F, k):
        """Keep everything the experts and allocator learned; start a fresh account."""
        self.reset_portfolio()
        self.shadow_eq = {e: 1.0 for e in EXPERTS}
        self.cooldown = {}
        self._mark_start(F, k)
        eq = self.capital
        self.curve.append([F.idx[k].isoformat(), eq, eq, eq if self.start_bench else None])
        target, info = self._overlay(F, k, self._vec(self.smooth), eq)
        info["allocator"] = allocator_weights(self.scores, self.p)
        self.last_info = info
        self.pending = self._make_orders(F, k, target, eq, set())

    # ------------------------------------------------------------ persistence
    FIELDS = ["cash", "pos", "last_px", "fees", "realized", "trades", "peak_equity", "pending",
              "curve", "start_px", "start_bench", "started_at", "expert_state", "prev_w",
              "prev_turn", "scores", "shadow_eq", "cooldown", "smooth", "last_info"]

    def to_state(self) -> dict:
        self.trades = self.trades[-5000:]
        self.curve = self.curve[-20000:]
        st = {f: getattr(self, f) for f in self.FIELDS}
        st["last_bar"] = self.last_bar.isoformat() if self.last_bar is not None else None
        st["capital"] = self.capital
        st["universe"] = self.syms
        return st

    @classmethod
    def from_state(cls, st: dict, book: dict, p: dict):
        eng = cls(book, p, st["universe"])
        for f in cls.FIELDS:
            if f in st:
                setattr(eng, f, st[f])
        eng.last_bar = pd.Timestamp(st["last_bar"]) if st.get("last_bar") else None
        eng.capital = float(st["capital"])
        return eng
