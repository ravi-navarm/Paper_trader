"""Command line.

  python -m trader run                 # process new bars for every book (what GitHub Actions runs)
  python -m trader run --book crypto   # one book only
  python -m trader backtest --book nse # replay recent history, print results, change nothing
  python -m trader check-data          # test the data sources
  python -m trader reset --book nse    # archive a book's state and start it fresh next run
  python -m trader selftest            # offline correctness tests on simulated data
"""
import argparse
import sys

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(prog="trader")
    ap.add_argument("command", choices=["run", "backtest", "check-data", "reset", "selftest"])
    ap.add_argument("--book", default=None)
    a = ap.parse_args(argv)

    if a.command == "selftest":
        from .selftest import main as st
        return st()

    from . import runner
    if a.command == "run":
        runner.run_all(only=a.book)
    elif a.command == "backtest":
        if not a.book:
            ap.error("--book is required for backtest")
        runner.backtest_only(a.book)
    elif a.command == "reset":
        if not a.book:
            ap.error("--book is required for reset")
        runner.archive_state(a.book)
    elif a.command == "check-data":
        from .data import build_panel, fetch_book
        _, books = runner.load_config()
        now = pd.Timestamp.now(tz="UTC")
        for b in books:
            if a.book and b["name"] != a.book:
                continue
            frames = fetch_book(b, now)
            print(f"[{b['name']}] got {len(frames)}/{len(b['universe']) + 1} series")
            for s, df in sorted(frames.items()):
                print(f"   {s:15s} {len(df):5d} bars  last {df.index[-1] if len(df) else '-'}  close {df['close'].iloc[-1] if len(df) else '-'}")
            panel = build_panel(frames, b, now)
            print("   panel:", "UNUSABLE" if panel is None else f"{len(panel[1])} aligned bars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
