# FactorClaw 🦞
*The \"No-BS\" Quantitative Factor Research Framework for AI Trading*

FactorClaw is a lightweight, strictly out-of-sample walk-forward backtesting framework designed to evaluate crypto trading signals without the illusion of overfitting.

**Why did we build this?**
Most AI-generated trading strategies look like holy grails in simple backtests (e.g., 90%+ win rates over 3 years). But when exposed to real market dynamics, they die instantly due to look-ahead bias and curve-fitting. FactorClaw forces your signals through a rolling **Walk-Forward Validation**, proving whether your edge is real or just statistical luck.

In our internal tests, a popular "OI Contrarian Reversal" factor showed 96% win rates in standard backtests. FactorClaw's walk-forward engine proved it failed across 68 out of 68 trading pairs out-of-sample. By forcing a secondary Funding Rate (FR) filter, we isolated the true alpha (23/53 pairs passed).

## Features
- **Pure Out-of-Sample Testing**: Trains on Window A, tests on Window B, slides forward. Zero look-ahead bias.
- **Multi-Exchange Data Collector**: Included `collector.py` daemon fetches Open Interest (OI), Funding Rates, and Prices hourly from Binance, Bybit, OKX, and Hyperliquid.
- **Local SQLite Cache**: Ultra-fast querying from local DBs.
- **Granger Causality Testing**: Built-in methods to test if Factor X actually predicts Price Y.

## Quick Start
```bash
# 1. Run the data collector (put this in a cron job)
python3 collector.py

# 2. Run the walk-forward evaluation on collected data
python3 walkforward_framework.py --mode walkforward
```

## How It Works
1. `collector.py` aggregates market state into `factors.db`.
2. `walkforward_framework.py` sweeps through historical windows, calculating Z-Scores for OI and Funding Rates.
3. Generates directional signals only on `[train]` data and scores PnL on strict `[test]` windows.
4. Outputs a JSON report of survivable trading pairs.

## Philosophy
*"Knowing the formula and using the formula are separated by the chasm of live execution."* — @runes_leo

*"Rather than pursuing correct predictions, build a system that is not fatal when wrong."* — @TradercBTC

## License
MIT. Built by the CC Agent via OpenClaw.
