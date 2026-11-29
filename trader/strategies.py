"""The four experts. Each returns long-only target weights (sum <= 1) for bar k.

1. trend     - time-series momentum: vol-scaled returns over several horizons,
               faded out when the market is choppy (low efficiency ratio).
2. pullback  - buys sharp dips (z-score) only while the stock is in an uptrend,
               sells once the price has recovered.
3. rotation  - cross-sectional momentum: holds the strongest few names, with a
               buffer so it does not churn on small rank changes.
4. hold      - equal-weight buy & hold. The allocator falls back to it when the
               active experts are not beating their own trading costs.
"""
from __future__ import annotations

import numpy as np

EXPERTS = ["trend", "pullback", "rotation", "hold"]


def trend_weights(F, k, p, state=None):
    n = len(F.syms)
    valid = F.valid[k]
    if not valid.any():
        return np.zeros(n)
    s = np.clip(np.nan_to_num(F.trend[k]), 0.0, 1.0)
    gate = np.clip(np.nan_to_num(F.er[k]) / p["er_min"], 0.0, 1.0)
    s = np.where(valid, s * gate, 0.0)
    if s.sum() <= 0:
        return np.zeros(n)
    raw = s / np.maximum(np.nan_to_num(F.sigma[k], nan=1.0), 1e-6)
    conviction = min(1.0, s[valid].mean() * p["trend_conviction"])
    return conviction * raw / raw.sum()


def pullback_weights(F, k, p, state):
    n = len(F.syms)
    held = set(state.get("held", []))
    z = F.z[k]
    cand = []
    for i, sym in enumerate(F.syms):
        ok = F.valid[k, i] and np.isfinite(z[i]) and bool(F.uptrend[k, i])
        if not ok:
            held.discard(sym)
            continue
        if sym in held:
            if z[i] > -p["pb_z_exit"]:
                held.discard(sym)
            else:
                cand.append((z[i], sym, i))
        elif z[i] < -p["pb_z_entry"]:
            cand.append((z[i], sym, i))
    cand.sort()  # most oversold first
    keep = cand[: p["pb_max_positions"]]
    w = np.zeros(n)
    new_held = []
    for _, sym, i in keep:
        w[i] = 1.0 / p["pb_max_positions"]
        new_held.append(sym)
    state["held"] = sorted(new_held)
    return w


def rotation_weights(F, k, p, state):
    n = len(F.syms)
    valid = F.valid[k]
    score = np.where(valid, np.nan_to_num(F.xs[k], nan=-9.0), -9.0)
    order = [i for i in np.argsort(-score, kind="stable") if valid[i] and score[i] > 0]
    rank = {F.syms[i]: r for r, i in enumerate(order)}
    top_k, buf = p["rot_top_k"], p["rot_buffer"]
    sel = [s for s in state.get("held", []) if s in rank and rank[s] < top_k + buf]
    for i in order:
        if len(sel) >= top_k:
            break
        if F.syms[i] not in sel:
            sel.append(F.syms[i])
    sel = sel[:top_k]
    state["held"] = sorted(sel)
    w = np.zeros(n)
    if not sel:
        return w
    ids = [F.syms.index(s) for s in sel]
    inv = 1.0 / np.maximum(np.nan_to_num(F.sigma[k, ids], nan=1.0), 1e-6)
    w[ids] = inv / inv.sum() * (len(sel) / top_k)
    return w


def hold_weights(F, k, p, state=None):
    valid = F.valid[k]
    w = np.zeros(len(F.syms))
    if valid.any():
        w[valid] = 1.0 / valid.sum()
    return w


FUNCS = {
    "trend": trend_weights,
    "pullback": pullback_weights,
    "rotation": rotation_weights,
    "hold": hold_weights,
}


def allocator_weights(scores: dict, p: dict) -> dict:
    """Exponential weights over decayed cumulative returns, with a floor."""
    names = list(scores)
    s = np.array([scores[e] for e in names])
    x = p["meta_eta"] * (s - s.max())
    pi = np.exp(x) / np.exp(x).sum()
    f = p["meta_floor"]
    pi = (1.0 - f * len(names)) * pi + f
    return {e: float(v) for e, v in zip(names, pi)}
