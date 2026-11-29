"""Glue: fetch data -> run engine on new bars -> save state -> write dashboard JSON."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as data_mod
from .engine import Engine
from .features import compute_features, resolve_params
from .report import build_report, summarize_backtest

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "state"
OUT_DIR = ROOT / "docs" / "data"


def load_config():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import config  # noqa: E402
    return config.COMMON, config.BOOKS


def fingerprint(book: dict) -> str:
    return json.dumps({"u": list(book["universe"]), "c": book["capital"], "ccy": book["currency"]}, sort_keys=True)


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, separators=(",", ":"), default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    raise TypeError(f"not serializable: {type(o)}")


def archive_state(book_name: str, state_dir: Path = STATE_DIR, log=print):
    path = state_dir / f"{book_name}.json"
    if path.exists():
        stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
        dest = state_dir / "archive" / f"{book_name}-{stamp}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, dest)
        log(f"  archived old state -> {dest.relative_to(state_dir.parent) if dest.is_relative_to(state_dir.parent) else dest}")


def prepare(book, p, now, fetch, log):
    frames = fetch(book, now, log)
    panel = data_mod.build_panel(frames, book, now) if frames else None
    if panel is None:
        return None
    opn, close, bench = panel
    return compute_features(opn, close, bench, p)


def run_book(book, common, now=None, fetch=None, log=print, state_dir=STATE_DIR, out_dir=OUT_DIR):
    now = now or pd.Timestamp.now(tz="UTC")
    fetch = fetch or data_mod.fetch_book
    p = resolve_params(common, book)
    path = state_dir / f"{book['name']}.json"
    fp = fingerprint(book)
    state = None
    if path.exists():
        with open(path) as f:
            state = json.load(f)
        if state.get("fingerprint") != fp:
            log("  capital/universe changed in config.py -> starting this book fresh")
            archive_state(book["name"], state_dir, log)
            state = None

    F = prepare(book, p, now, fetch, log)
    if F is None:
        log("  no usable market data this run (source down or rate-limited); nothing changed")
        if state:
            eng = Engine.from_state(state, book, p)
            rep = build_report(book, p, eng, now, state.get("backtest"), status="stale", note="data source unavailable on the last run")
            _write_json(out_dir / f"{book['name']}.json", rep)
            return rep
        return None

    if state is None:
        log(f"  first run: warming up on {len(F.idx)} historical bars ({F.idx[0]} -> {F.idx[-1]})")
        eng = Engine(book, p, book["universe"])
        for k in range(len(F.idx)):
            eng.step(F, k)
        backtest = summarize_backtest(eng, p)
        log(f"  backtest: {backtest['return_pct']}% vs buy&hold {backtest['bh_return_pct']}% "
            f"| maxDD {backtest['max_drawdown_pct']}% | trades {backtest['num_trades']} | fees {backtest['fees_paid']}")
        eng.go_live(F, len(F.idx) - 1)
        eng.last_bar = F.idx[-1]
        new_bars = 0
    else:
        eng = Engine.from_state(state, book, p)
        backtest = state.get("backtest")
        new_idx = np.nonzero(np.asarray(F.idx > eng.last_bar))[0]
        if len(new_idx) and new_idx[0] == 0:
            log("  warning: gap since last run is longer than the data window; continuing from available bars")
        for k in new_idx:
            eng.step(F, int(k))
        new_bars = len(new_idx)

    st = eng.to_state()
    st["fingerprint"] = fp
    st["backtest"] = backtest
    st["updated_at"] = now.isoformat()
    _write_json(path, st)
    rep = build_report(book, p, eng, now, backtest)
    _write_json(out_dir / f"{book['name']}.json", rep)
    log(f"  processed {new_bars} new bar(s); equity {book['ccy_symbol']}{rep['equity']:,} "
        f"({rep['return_pct']:+}%) vs buy&hold {rep['bh_return_pct']}% | positions {len(rep['positions'])} "
        f"| pending orders {len(rep['pending_orders'])}")
    return rep


def run_all(now=None, only=None, fetch=None, log=print, state_dir=STATE_DIR, out_dir=OUT_DIR):
    common, books = load_config()
    now = now or pd.Timestamp.now(tz="UTC")
    summary = {"updated_at": now.isoformat(), "books": []}
    for book in books:
        if only and book["name"] != only:
            continue
        log(f"[{book['name']}] {book['label']}")
        try:
            rep = run_book(book, common, now, fetch, log, state_dir, out_dir)
        except Exception as e:  # one broken book must not stop the others
            import traceback
            traceback.print_exc()
            log(f"  ERROR: {e}")
            rep = None
        if rep:
            summary["books"].append({k: rep.get(k) for k in [
                "book", "label", "currency", "ccy_symbol", "status", "updated_at", "last_bar", "market_open",
                "initial_capital", "equity", "return_pct", "bh_return_pct", "index_return_pct",
                "max_drawdown_pct", "num_trades", "fees_paid"]})
    if not only:
        _write_json(out_dir / "summary.json", summary)
    return summary


def backtest_only(name, now=None, fetch=None, log=print):
    common, books = load_config()
    book = next(b for b in books if b["name"] == name)
    p = resolve_params(common, book)
    now = now or pd.Timestamp.now(tz="UTC")
    F = prepare(book, p, now, fetch or data_mod.fetch_book, log)
    if F is None:
        log("no data")
        return None
    eng = Engine(book, p, book["universe"])
    for k in range(len(F.idx)):
        eng.step(F, k)
    bt = summarize_backtest(eng, p)
    bt.pop("curve", None)
    log(json.dumps(bt, indent=2))
    return bt
