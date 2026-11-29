# Paper Trader

An algorithm that trades **imaginary money** against **real market prices** every 15 minutes, runs for free on GitHub Actions, and publishes a live dashboard on GitHub Pages.

Two accounts run side by side:

| Book | Market | Starting money | Data |
|---|---|---|---|
| `nse` | 20 NSE large caps (cash, long-only) | ₹1,00,000 | Yahoo Finance, 15-min bars |
| `crypto` | BTC, ETH, SOL, XRP, DOGE, LINK, AVAX, ADA | $1,000 | Coinbase public candles, 15-min bars |

NSE only trades Mon–Fri 09:15–15:30 IST. Crypto trades 24/7, so it has something to show over a weekend.

---

## What the algorithm does

Every decision is made on a **closed** bar and filled at the **next bar's open**, plus slippage and every fee in the cost model. That's the same timing a real order would get.

**Four strategies ("experts") each propose a portfolio:**
1. **Trend** – volatility-scaled momentum over several horizons. It stays out of choppy markets using an efficiency-ratio filter.
2. **Pullback** – buys sharp dips (a z-score below −1.25) only while a stock is in an uptrend, and sells once the price recovers.
3. **Rotation** – holds the strongest few names by risk-adjusted momentum. A buffer stops it from churning on small rank changes.
4. **Buy & hold** – equal weight in everything. This is the yardstick, and the fallback when the others aren't earning their costs.

**An adaptive allocator decides how much money each expert gets.** Each one's results are tracked after its own trading costs. Capital moves toward whatever has worked recently (the exponential-weights / Hedge method, with memory that fades over about 5 days), and every expert keeps at least 5% so it can recover. This is how the system "improves when it loses": losing strategies automatically get less money.

**A risk overlay sits on top:**
- volatility targeting (NSE 15%/yr, crypto 40%/yr)
- at most 15% of the account in one stock (35% for one coin)
- exposure halved when the benchmark is in a downtrend
- drawdown brake: exposure starts shrinking at −5% and is down to 25% by −20%
- trailing stop at the peak minus 2.5 daily standard deviations, then a 1-day cooldown before re-entry

**Turnover control**, because fees are what kill most retail algorithms:
- decisions every hour (every 2 hours for NSE)
- targets are smoothed over several decisions
- separate entry and exit thresholds (enter at 5–6% of equity, exit below 2%) and a 5%-or-30% resize band
- a minimum holding period (48 h on NSE, 24 h for crypto)

**NSE costs** follow Zerodha's equity-delivery charges: 0.1% STT on buy *and* sell, NSE transaction charge 0.00322%, SEBI ₹10/crore, 0.015% stamp duty on buys, 18% GST, and ₹15.34 DP charge per sell, plus 0.05% slippage. **Crypto costs** are a 0.1% fee per side plus 0.05% slippage. That fee is an assumption, so set your exchange's real fee in `config.py`.

---

## Put it on GitHub (about 10 minutes)

1. Create a **new public repository** on GitHub, for example `paper-trader`. GitHub Actions is free for public repositories. A private one would use up the free plan's monthly allowance within a few weeks at this schedule.
2. Upload every file in this folder, keeping the folders (`trader/`, `docs/`, `state/`, `.github/workflows/`). On the web: **Add file → Upload files**, then drag the folder contents in. Your computer may hide the `.github` folder when you drag files in; if **Actions** shows no workflow afterwards, use **Add file → Create new file**, name it `.github/workflows/paper-trader.yml` and paste in that file's contents. Or use git:
   ```bash
   git init && git add . && git commit -m "paper trader"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/paper-trader.git
   git push -u origin main
   ```
3. **Settings → Actions → General → Workflow permissions** → choose **Read and write permissions** → Save.
4. **Settings → Pages** → Source: **Deploy from a branch** → Branch **main**, folder **/docs** → Save.
5. **Actions** tab → enable workflows if asked → **paper-trader** → **Run workflow**. The first run downloads recent history, replays it (that's the "historical replay" card), and then starts the live account with the imaginary money.
6. Open `https://YOUR_USERNAME.github.io/paper-trader/` – the dashboard refreshes itself every minute.

After that the workflow runs every 15 minutes by itself. GitHub sometimes starts scheduled runs a few minutes late, and the engine catches up on any bars it missed.

## Show it on your own website

Every run writes plain JSON you can fetch from anywhere:

```
https://YOUR_USERNAME.github.io/paper-trader/data/summary.json   <- both books, headline numbers
https://YOUR_USERNAME.github.io/paper-trader/data/nse.json       <- everything for one book
https://YOUR_USERNAME.github.io/paper-trader/data/crypto.json
```

```js
const r = await fetch("https://YOUR_USERNAME.github.io/paper-trader/data/nse.json");
const nse = await r.json();
console.log(nse.equity, nse.return_pct, nse.positions, nse.trades, nse.equity_curve);
```

Or embed the whole dashboard: `<iframe src="https://YOUR_USERNAME.github.io/paper-trader/" width="100%" height="1400"></iframe>`.

## Change things

Everything is in `config.py`: starting capital, symbols, fees, risk limits and strategy settings.
- Changing a book's `capital` or `universe` restarts that book. The old state is kept in `state/archive/`.
- Changing anything else applies from the next run without a restart.

## Commands (on your own computer)

```bash
pip install -r requirements.txt
python -m trader selftest            # offline correctness tests, no internet needed
python -m trader check-data          # are Yahoo / Coinbase answering?
python -m trader backtest --book nse # replay recent history with the current settings; changes nothing
python -m trader run                 # what GitHub runs every 15 minutes
python -m trader reset --book crypto # start a book over
```

`selftest` checks the cost arithmetic, data parsing, **no look-ahead** (rewriting the future must not change any past trade), the accounting identity on every bar, and that hundreds of small 15-minute runs give **exactly** the same trades and equity as one long replay.

## How to judge it honestly

- **Compare against buy & hold, not against zero.** The dashboard shows both. Beating zero in a rising market is easy.
- **A couple of days is noise.** A strategy with a real edge can lose for weeks, and a useless one can win for days. Look at weeks of results, the drawdown, and the fees.
- **Don't change the rules after one bad day.** That's how you fit a strategy to noise. Use `python -m trader backtest` to test a change on recent history first, and remember a short replay proves little.
- It cannot compete with institutional firms on speed, data or capital, and it doesn't try. Its job is to be honest, risk-aware and cheap to run.

## Known limits

- Free data: Yahoo can be delayed or rate-limit GitHub's servers. When that happens the run is skipped, the dashboard shows a warning, and nothing breaks.
- NSE holidays simply produce no bars. Corporate actions such as splits can cause a one-off jump in Yahoo's intraday data.
- Long-only, no leverage, no F&O. Income tax on profits and India's 1% TDS on crypto sales are not modelled.
- Paper fills assume you'd get the bar's open price plus slippage. Real fills in thin markets can be worse.

**This is a learning project with imaginary money. It is not investment advice.**
