"""
Paper-trader configuration.

Everything here is IMAGINARY money. Edit this file to change the starting
capital, the symbols, the trading costs or the risk limits.

Changing a book's `capital` or `universe` restarts that book (the old state is
archived in state/archive/). Changing strategy or risk numbers does not restart
anything; the new values apply from the next run.
"""

# ---------------------------------------------------------------------------
# Settings shared by every book. Horizons are in trading DAYS and are
# converted to 15-minute bars using each book's `bars_per_day`.
# ---------------------------------------------------------------------------
COMMON = {
    # --- volatility estimate (per bar, exponentially weighted) ---
    "vol_halflife_days": 2,

    # --- Expert 1: time-series trend (vol-scaled momentum blend) ---
    "trend_horizons_days": [1, 3, 5, 10],
    "trend_conviction": 1.5,        # how fast gross exposure grows with trend strength
    "er_days": 1,                   # efficiency-ratio window (filters choppy markets)
    "er_min": 0.20,                 # below this the trend signal is faded out

    # --- Expert 2: buy pullbacks inside an uptrend (mean reversion) ---
    "pb_z_days": 1,                 # z-score window
    "pb_slow_ema_days": 5,          # "uptrend" = price above a rising slow EMA
    "pb_z_entry": 1.25,             # buy when price is 1.25 std below its 1-day mean
    "pb_z_exit": 0.25,              # sell once it has recovered to -0.25 std
    "pb_max_positions": 4,

    # --- Expert 3: cross-sectional momentum rotation ---
    "rot_horizons_days": [1, 3],
    "rot_top_k": 4,
    "rot_buffer": 2,                # keep a holding while it stays inside top_k + buffer

    # --- Expert 4: buy & hold (equal weight). The allocator can fall back to it
    #     when the active experts are not earning their costs. ---

    # --- Meta-allocator (exponential weights / Hedge with forgetting) ---
    "meta_eta": 50.0,               # learning rate on decayed cumulative returns
    "meta_halflife_days": 5,        # how long past performance is remembered
    "meta_floor": 0.05,             # every expert keeps at least 5% so it can recover

    # --- Risk overlay ---
    "cov_days": 10,
    "cov_halflife_days": 3,
    "regime_threshold": -0.25,      # benchmark trend below this = risk-off
    "regime_scale": 0.5,            # gross exposure multiplier when risk-off
    "max_gross": 1.0,               # never use leverage
    "dd_start": 0.05,               # start cutting exposure at a 5% drawdown
    "dd_full": 0.20,                # reach the minimum scale at a 20% drawdown
    "dd_min_scale": 0.25,
    "stop_k": 2.5,                  # trailing stop: peak minus 2.5 daily standard deviations
    "cooldown_days": 1,             # no re-entry for a day after a stop

    # --- Turnover control (costs are the #1 killer of retail strategies) ---
    "decide_every_minutes": 60,     # new targets once an hour; stops are still checked every bar
    "smooth_halflife_decisions": 3, # targets are an EMA of the last few decisions
    "entry_min_weight": 0.05,       # open a position only if it deserves >= 5% of equity
    "exit_max_weight": 0.02,        # close it only once its target falls below 2%
    "rebalance_band": 0.05,         # resize only when the target moved >= 5% of equity ...
    "rebalance_rel": 0.30,          # ... and by >= 30% of the position's current size
    "min_hold_hours": 24,           # no voluntary exit within a day of buying (stops still work)
}

BOOKS = [
    {
        "name": "nse",
        "label": "NSE large caps",
        "currency": "INR",
        "ccy_symbol": "₹",
        "capital": 100000,           # imaginary starting money in rupees
        "source": "yfinance",
        "interval": "15m",
        "history": "60d",            # Yahoo keeps about 60 days of 15-minute bars
        "bars_per_day": 25,          # 09:15-15:30 IST
        "trading_days_per_year": 248,
        "grace_minutes": 20,         # Yahoo's free feed can lag; wait before trusting a bar
        "market": "nse",
        "benchmark": "^NSEI",
        "universe": [
            "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "BHARTIARTL.NS",
            "ITC.NS", "LT.NS", "SBIN.NS", "AXISBANK.NS", "KOTAKBANK.NS",
            "HINDUNILVR.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS",
            "NTPC.NS", "TATASTEEL.NS", "ULTRACEMCO.NS", "ASIANPAINT.NS", "POWERGRID.NS",
        ],
        "costs": {
            "model": "nse_delivery",  # Zerodha-style equity delivery charges
            "slippage_bps": 5,        # 0.05% worse than the bar open on every fill
        },
        "integer_shares": True,
        "min_trade_value": 1500,
        "min_position_value": 2000,
        "risk": {"max_weight": 0.15, "target_vol": 0.15},
        # NSE delivery pays 0.1% STT on BOTH sides, so this book trades more slowly.
        "params": {"decide_every_minutes": 120, "min_hold_hours": 48,
                   "entry_min_weight": 0.06, "smooth_halflife_decisions": 4},
    },
    {
        "name": "crypto",
        "label": "Crypto (24/7)",
        "currency": "USD",
        "ccy_symbol": "$",
        "capital": 1000,             # imaginary starting money in US dollars
        "source": "coinbase",
        "interval": "15m",
        "history_bars": 2400,        # about 25 days of 15-minute candles
        "bars_per_day": 96,
        "trading_days_per_year": 365,
        "grace_minutes": 1,
        "market": "24x7",
        "benchmark": "BTC-USD",
        "universe": [
            "BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD",
            "DOGE-USD", "LINK-USD", "AVAX-USD", "ADA-USD",
        ],
        "costs": {
            "model": "flat",
            "fee_rate": 0.001,       # 0.1% per side - an assumption; set your exchange's fee
            "slippage_bps": 5,
        },
        "integer_shares": False,
        "min_trade_value": 10,
        "min_position_value": 15,
        "risk": {"max_weight": 0.35, "target_vol": 0.40},
        "params": {"trend_horizons_days": [0.5, 1, 3, 7], "rot_top_k": 2, "rot_buffer": 1},
    },
]
