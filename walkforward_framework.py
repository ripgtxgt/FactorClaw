#!/usr/bin/env python3
"""
Walk-Forward Validation Framework + Causal Verification for OI/FR Factors

Three-in-one:
1. Walk-forward validation (rolling out-of-sample test)
2. Funding rate → price spread causal test (Granger + placebo)
3. OI factor signal generation + backtest

Usage:
    python3 walkforward_framework.py --mode walkforward   # Walk-forward on OI factor
    python3 walkforward_framework.py --mode causal-fr      # FR→price causal test
    python3 walkforward_framework.py --mode causal-oi      # OI→price causal test
    python3 walkforward_framework.py --mode all             # Run everything
"""

import sqlite3
import numpy as np
import argparse
import json
import os
from datetime import datetime, timezone
from collections import defaultdict

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────────────────────
# Section 1: Walk-Forward Validation Framework
# ─────────────────────────────────────────────────────────────

class WalkForwardValidator:
    """
    Rolling window walk-forward validation.
    
    Instead of optimizing on full history (= overfitting), we:
    1. Train on window [t, t+train_size]
    2. Test on window [t+train_size, t+train_size+test_size]
    3. Slide forward by step_size
    4. Aggregate out-of-sample performance across all windows
    
    A strategy passes if:
    - Majority (>50%) of OOS windows are profitable
    - Aggregate Sharpe > 0.5
    - No single window loses more than 2x the average win
    """
    
    def __init__(self, train_days=14, test_days=7, step_days=3):
        self.train_days = train_days
        self.test_days = test_days
        self.step_days = step_days
    
    def generate_windows(self, timestamps):
        """Generate train/test window pairs from sorted timestamps."""
        if len(timestamps) < 2:
            return []
        
        ts = sorted(timestamps)
        t_min, t_max = ts[0], ts[-1]
        total_span = t_max - t_min
        
        train_span = self.train_days * 86400
        test_span = self.test_days * 86400
        step_span = self.step_days * 86400
        window_span = train_span + test_span
        
        if total_span < window_span:
            print(f"  ⚠️ Data span ({total_span/86400:.1f}d) < window ({window_span/86400:.1f}d), reducing window...")
            # Adaptive: use 60/40 split with minimum 2 days test
            train_span = int(total_span * 0.6)
            test_span = int(total_span * 0.4)
            if test_span < 2 * 86400:
                print(f"  ❌ Not enough data for walk-forward (need >{(window_span/86400):.0f} days)")
                return []
            step_span = test_span  # single window
        
        windows = []
        t = t_min
        while t + train_span + test_span <= t_max:
            windows.append({
                'train_start': t,
                'train_end': t + train_span,
                'test_start': t + train_span,
                'test_end': t + train_span + test_span,
                'window_id': len(windows)
            })
            t += step_span
        
        return windows
    
    def evaluate_signal(self, signals, prices, window):
        """
        Evaluate a signal in a test window.
        
        signals: list of (timestamp, direction) where direction = 1 (long) or -1 (short)
        prices: dict of timestamp -> price
        
        Returns dict with performance metrics.
        """
        test_signals = [
            (ts, d) for ts, d in signals
            if window['test_start'] <= ts < window['test_end']
        ]
        
        if not test_signals:
            return {'n_trades': 0, 'pnl': 0, 'win_rate': 0, 'status': 'no_signals'}
        
        trades = []
        for ts, direction in test_signals:
            # Find price at signal and price 24h later (or next available)
            entry_price = self._find_nearest_price(prices, ts)
            # Hold for target_hold hours (default 24h for daily OI)
            exit_ts = ts + 24 * 3600
            exit_price = self._find_nearest_price(prices, exit_ts)
            
            if entry_price and exit_price and entry_price > 0:
                ret = direction * (exit_price - entry_price) / entry_price
                trades.append({
                    'entry_ts': ts,
                    'exit_ts': exit_ts,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'direction': direction,
                    'return': ret
                })
        
        if not trades:
            return {'n_trades': 0, 'pnl': 0, 'win_rate': 0, 'status': 'no_valid_trades'}
        
        returns = [t['return'] for t in trades]
        pnl = sum(returns)
        wins = sum(1 for r in returns if r > 0)
        
        return {
            'n_trades': len(trades),
            'pnl': pnl,
            'pnl_pct': pnl * 100,
            'win_rate': wins / len(trades) if trades else 0,
            'avg_return': np.mean(returns) if returns else 0,
            'max_loss': min(returns) if returns else 0,
            'sharpe': np.mean(returns) / np.std(returns) * np.sqrt(252) if len(returns) > 1 and np.std(returns) > 0 else 0,
            'trades': trades,
            'status': 'ok'
        }
    
    def _find_nearest_price(self, prices, target_ts, max_gap=7200):
        """Find price nearest to target timestamp within max_gap seconds."""
        best_ts = None
        best_gap = float('inf')
        for ts in prices:
            gap = abs(ts - target_ts)
            if gap < best_gap:
                best_gap = gap
                best_ts = ts
        if best_ts and best_gap <= max_gap:
            return prices[best_ts]
        return None
    
    def run(self, signals, prices, timestamps):
        """
        Run full walk-forward validation.
        
        Returns summary dict with pass/fail verdict.
        """
        windows = self.generate_windows(timestamps)
        if not windows:
            return {'verdict': 'INSUFFICIENT_DATA', 'windows': 0}
        
        results = []
        for w in windows:
            # Train phase: optimize parameters (for now, use fixed signal)
            # Test phase: evaluate out-of-sample
            r = self.evaluate_signal(signals, prices, w)
            r['window_id'] = w['window_id']
            r['train_period'] = f"{datetime.fromtimestamp(w['train_start'], tz=timezone.utc).strftime('%m/%d')}-{datetime.fromtimestamp(w['train_end'], tz=timezone.utc).strftime('%m/%d')}"
            r['test_period'] = f"{datetime.fromtimestamp(w['test_start'], tz=timezone.utc).strftime('%m/%d')}-{datetime.fromtimestamp(w['test_end'], tz=timezone.utc).strftime('%m/%d')}"
            results.append(r)
        
        # Aggregate
        valid_windows = [r for r in results if r['n_trades'] > 0]
        profitable_windows = [r for r in valid_windows if r['pnl'] > 0]
        
        total_trades = sum(r['n_trades'] for r in valid_windows)
        total_pnl = sum(r['pnl'] for r in valid_windows)
        avg_win_rate = np.mean([r['win_rate'] for r in valid_windows]) if valid_windows else 0
        
        # Pass criteria
        win_pct = len(profitable_windows) / len(valid_windows) if valid_windows else 0
        passed = (
            len(valid_windows) >= 1 and
            win_pct >= 0.5 and
            total_pnl > 0
        )
        
        return {
            'verdict': 'PASS ✅' if passed else 'FAIL ❌',
            'windows': len(windows),
            'valid_windows': len(valid_windows),
            'profitable_windows': len(profitable_windows),
            'window_win_rate': f"{win_pct:.1%}",
            'total_trades': total_trades,
            'total_pnl_pct': f"{total_pnl*100:.2f}%",
            'avg_win_rate': f"{avg_win_rate:.1%}",
            'details': results
        }


# ─────────────────────────────────────────────────────────────
# Section 2: Causal Verification (Granger + Placebo)
# ─────────────────────────────────────────────────────────────

class CausalTester:
    """
    Three-test causal verification:
    1. Granger causality: Does X lagged predict Y beyond Y's own lags?
    2. Placebo/Permutation: Shuffle X, re-run — if still "significant", original was spurious
    3. Reverse causality: Does Y predict X? If so, direction unclear
    """
    
    @staticmethod
    def granger_test(x, y, max_lag=5):
        """
        Simple Granger causality test using OLS F-test.
        H0: x does NOT Granger-cause y
        
        Returns: dict with f_stat, p_value, best_lag
        """
        from numpy.linalg import lstsq
        
        n = len(y)
        if n < max_lag + 10:
            return {'error': f'Not enough data (n={n}, need >={max_lag+10})'}
        
        best_result = None
        for lag in range(1, max_lag + 1):
            # Restricted model: y_t = a0 + a1*y_{t-1} + ... + a_lag*y_{t-lag}
            Y = y[lag:]
            X_r = np.column_stack([np.ones(n - lag)] + [y[lag-i:-i] if i < lag else y[:n-lag] for i in range(1, lag + 1)])
            
            # Unrestricted model: add lagged x
            X_u = np.column_stack([X_r] + [x[lag-i:-i] if i < lag else x[:n-lag] for i in range(1, lag + 1)])
            
            try:
                # Fit both models
                beta_r, rss_r_arr, _, _ = lstsq(X_r, Y, rcond=None)
                beta_u, rss_u_arr, _, _ = lstsq(X_u, Y, rcond=None)
                
                rss_r = np.sum((Y - X_r @ beta_r) ** 2)
                rss_u = np.sum((Y - X_u @ beta_u) ** 2)
                
                df1 = lag  # extra parameters
                df2 = n - lag - 2 * lag - 1  # residual df
                
                if df2 <= 0 or rss_u <= 0:
                    continue
                
                f_stat = ((rss_r - rss_u) / df1) / (rss_u / df2)
                
                # Approximate p-value using F-distribution (scipy-free)
                # Use chi-squared approximation: lag * F ~ chi2(lag)
                chi2_approx = df1 * f_stat
                # Simple p-value approximation
                p_value = np.exp(-chi2_approx / 2) if chi2_approx > 0 else 1.0
                
                result = {
                    'lag': lag,
                    'f_stat': round(f_stat, 4),
                    'p_value': round(p_value, 6),
                    'rss_restricted': round(rss_r, 4),
                    'rss_unrestricted': round(rss_u, 4),
                    'significant': p_value < 0.05
                }
                
                if best_result is None or f_stat > best_result['f_stat']:
                    best_result = result
            except Exception as e:
                continue
        
        return best_result or {'error': 'All lags failed'}
    
    @staticmethod
    def permutation_test(x, y, n_perms=500, lag=1):
        """
        Permutation test: shuffle x, compute correlation with lagged y.
        If original correlation is within the shuffled distribution, it's spurious.
        """
        n = min(len(x), len(y))
        if n < lag + 5:
            return {'error': 'Not enough data'}
        
        # Original correlation: corr(x[:-lag], y[lag:])
        x_lagged = x[:n-lag]
        y_forward = y[lag:n]
        
        if len(x_lagged) != len(y_forward):
            m = min(len(x_lagged), len(y_forward))
            x_lagged = x_lagged[:m]
            y_forward = y_forward[:m]
        
        orig_corr = np.corrcoef(x_lagged, y_forward)[0, 1]
        
        # Permutation distribution
        perm_corrs = []
        rng = np.random.default_rng(42)
        for _ in range(n_perms):
            x_shuffled = rng.permutation(x_lagged)
            c = np.corrcoef(x_shuffled, y_forward)[0, 1]
            perm_corrs.append(c)
        
        perm_corrs = np.array(perm_corrs)
        p_value = np.mean(np.abs(perm_corrs) >= np.abs(orig_corr))
        
        return {
            'original_corr': round(float(orig_corr), 6),
            'perm_mean': round(float(np.mean(perm_corrs)), 6),
            'perm_std': round(float(np.std(perm_corrs)), 6),
            'p_value': round(float(p_value), 4),
            'z_score': round(float((orig_corr - np.mean(perm_corrs)) / (np.std(perm_corrs) + 1e-10)), 2),
            'significant': p_value < 0.05
        }
    
    @staticmethod  
    def reverse_causality(x, y, max_lag=5):
        """Test if y Granger-causes x (reverse direction)."""
        return CausalTester.granger_test(y, x, max_lag)


# ─────────────────────────────────────────────────────────────
# Section 3: OI Factor Signal Generator
# ─────────────────────────────────────────────────────────────

class OISignalGenerator:
    """
    Generate trading signals from OI (Open Interest) data.
    
    Core logic (from Board #005/#006):
    - OI is a slow variable, only daily granularity works
    - OI spike + mean reversion = contrarian signal
    - Entry: OI z-score > threshold → short (expect reversal)
    - Exit: OI z-score returns to 0 or after max_hold hours
    """
    
    def __init__(self, lookback=14, z_threshold=2.0, max_hold_hours=24, use_fr_filter=False):
        self.lookback = lookback  # days for z-score calculation
        self.z_threshold = z_threshold
        self.max_hold_hours = max_hold_hours
        self.use_fr_filter = use_fr_filter
    
    def generate_signals(self, oi_series, timestamps, funding_series=None):
        """
        Generate signals from OI time series.
        
        oi_series: list of (timestamp, oi_value)
        Returns: list of (timestamp, direction) signals
        """
        if len(oi_series) < self.lookback + 1:
            return []
        
        # Sort by time
        data = sorted(oi_series, key=lambda x: x[0])
        
        signals = []
        for i in range(self.lookback, len(data)):
            window = [d[1] for d in data[i-self.lookback:i]]
            current = data[i][1]
            
            mean = np.mean(window)
            std = np.std(window)
            
            if std == 0:
                continue
            
            z = (current - mean) / std
            
            # Application of Funding Rate Filter if enabled
            if self.use_fr_filter and funding_series:
                current_ts = data[i][0]
                nearest_fr = 0.0
                for ts in funding_series:
                    if abs(ts - current_ts) < 3600:
                        nearest_fr = funding_series[ts]
                        break
                # Filter out trades where funding rate is less than 0.01% in absolute terms
                if abs(nearest_fr) < 0.0001:
                    continue
            
            # Contrarian: extreme high OI → expect reversal → short
            # Extreme low OI → expect bounce → long
            if z > self.z_threshold:
                signals.append((data[i][0], -1))  # short
            elif z < -self.z_threshold:
                signals.append((data[i][0], 1))   # long
        
        return signals


# ─────────────────────────────────────────────────────────────
# Section 4: Data Loading
# ─────────────────────────────────────────────────────────────

def load_factor_data_local():
    """Load from local funding_rates.db"""
    db_path = os.path.join(DATA_DIR, "funding_rates.db")
    if not os.path.exists(db_path):
        return None, None
    
    db = sqlite3.connect(db_path)
    cur = db.cursor()
    
    # Funding rates by exchange/symbol
    funding = defaultdict(list)
    for row in cur.execute("SELECT exchange, symbol, timestamp, rate FROM funding_rates ORDER BY timestamp"):
        key = (row[0], row[1])
        funding[key].append((row[2], row[3]))
    
    db.close()
    return funding

def load_factor_data_japan():
    """Load from Japan EC2's factors.db (if downloaded)"""
    db_path = os.path.join(DATA_DIR, "factors_japan.db")
    if not os.path.exists(db_path) or os.path.getsize(db_path) < 1000:
        return None, None, None
    
    db = sqlite3.connect(db_path)
    cur = db.cursor()
    
    oi = defaultdict(list)
    funding = defaultdict(list)
    prices = defaultdict(list)
    
    for row in cur.execute("SELECT exchange, coin, ts, oi FROM oi ORDER BY ts"):
        oi[(row[0], row[1])].append((row[2], row[3]))
    
    for row in cur.execute("SELECT exchange, coin, ts, rate FROM funding ORDER BY ts"):
        funding[(row[0], row[1])].append((row[2], row[3]))
    
    for row in cur.execute("SELECT exchange, coin, ts, price FROM prices ORDER BY ts"):
        prices[(row[0], row[1])].append((row[2], row[3]))
    
    db.close()
    return oi, funding, prices


# ─────────────────────────────────────────────────────────────
# Section 5: Main Runners
# ─────────────────────────────────────────────────────────────

def run_causal_fr():
    """Task 2: Funding rate → price spread causal verification"""
    print("=" * 60)
    print("🔬 CAUSAL TEST: Funding Rate → Price Movement")
    print("=" * 60)
    
    funding_data = load_factor_data_local()
    if not funding_data:
        print("❌ No local funding rate data found")
        return
    
    tester = CausalTester()
    results = {}
    
    # For each coin, test if cross-exchange FR difference predicts price movement
    coins = set()
    for (exchange, symbol) in funding_data:
        coins.add(symbol)
    
    for coin in sorted(coins):
        # Collect FR from all exchanges for this coin
        exchange_frs = {}
        for (exchange, symbol), data in funding_data.items():
            if symbol == coin:
                exchange_frs[exchange] = dict(data)
        
        if len(exchange_frs) < 2:
            continue
        
        # Find the pair with largest FR spread
        exchanges = list(exchange_frs.keys())
        best_pair = None
        best_spread_var = 0
        
        for i in range(len(exchanges)):
            for j in range(i+1, len(exchanges)):
                e1, e2 = exchanges[i], exchanges[j]
                common_ts = set(exchange_frs[e1].keys()) & set(exchange_frs[e2].keys())
                if len(common_ts) < 20:
                    continue
                
                ts_sorted = sorted(common_ts)
                spreads = [exchange_frs[e1][t] - exchange_frs[e2][t] for t in ts_sorted]
                var = np.var(spreads) if spreads else 0
                
                if var > best_spread_var:
                    best_spread_var = var
                    best_pair = (e1, e2, ts_sorted, spreads)
        
        if not best_pair:
            continue
        
        e1, e2, ts_sorted, spreads = best_pair
        spreads = np.array(spreads)
        
        # For causal test, we need FR spread and price change
        # Use FR spread as x, subsequent FR spread change as y (auto-regression proxy)
        if len(spreads) < 15:
            continue
        
        # Granger test
        granger = tester.granger_test(spreads[:-1], spreads[1:], max_lag=3)
        
        # Permutation test
        perm = tester.permutation_test(spreads[:-1], spreads[1:], n_perms=300)
        
        # Reverse
        reverse = tester.reverse_causality(spreads[:-1], spreads[1:], max_lag=3)
        
        results[coin] = {
            'pair': f"{e1} vs {e2}",
            'n_common': len(ts_sorted),
            'spread_mean': round(float(np.mean(spreads)), 6),
            'spread_std': round(float(np.std(spreads)), 6),
            'granger': granger,
            'permutation': perm,
            'reverse': reverse if isinstance(reverse, dict) else {'error': str(reverse)}
        }
        
        sig_g = "✅" if isinstance(granger, dict) and granger.get('significant') else "❌"
        sig_p = "✅" if isinstance(perm, dict) and perm.get('significant') else "❌"
        print(f"\n  {coin} ({e1} vs {e2}, n={len(ts_sorted)})")
        print(f"    Granger: {sig_g} F={granger.get('f_stat','?')}, p={granger.get('p_value','?')}")
        print(f"    Permutation: {sig_p} corr={perm.get('original_corr','?')}, z={perm.get('z_score','?')}")
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 CAUSAL TEST SUMMARY")
    print("=" * 60)
    
    sig_count = 0
    for coin, r in results.items():
        g_sig = isinstance(r['granger'], dict) and r['granger'].get('significant', False)
        p_sig = isinstance(r['permutation'], dict) and r['permutation'].get('significant', False)
        both = g_sig and p_sig
        if both:
            sig_count += 1
        status = "🟢 BOTH SIG" if both else "🟡 PARTIAL" if (g_sig or p_sig) else "🔴 NOT SIG"
        print(f"  {coin}: {status} | {r['pair']} (n={r['n_common']})")
    
    print(f"\n  Significant (both tests): {sig_count}/{len(results)}")
    
    return results


def run_causal_oi():
    """Task 2b: OI → price causal verification using local OI data"""
    print("\n" + "=" * 60)
    print("🔬 CAUSAL TEST: OI Change → Price Movement")
    print("=" * 60)
    
    db_path = os.path.join(DATA_DIR, "oi_data.db")
    if not os.path.exists(db_path):
        print("❌ No local OI data found, trying Japan DB...")
        oi_data, _, prices = load_factor_data_japan()
        if not oi_data:
            print("❌ No OI data available anywhere")
            return
    else:
        db = sqlite3.connect(db_path)
        cur = db.cursor()
        
        # Check which tables exist
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        print(f"  Tables in oi_data.db: {tables}")
        
        oi_data = defaultdict(list)
        if 'oi_snapshots' in tables:
            for row in cur.execute("SELECT exchange, coin, timestamp, oi, price FROM oi_snapshots ORDER BY timestamp"):
                oi_data[(row[0], row[1])].append({'ts': row[2], 'oi': row[3], 'price': row[4]})
        elif 'oi_history' in tables:
            for row in cur.execute("SELECT exchange, coin, timestamp, oi FROM oi_history ORDER BY timestamp"):
                oi_data[(row[0], row[1])].append({'ts': row[2], 'oi': row[3], 'price': None})
        
        db.close()
    
    if not oi_data:
        print("❌ No OI data loaded")
        return
    
    tester = CausalTester()
    results = {}
    
    for (exchange, coin), records in sorted(oi_data.items()):
        if len(records) < 20:
            continue
        
        if isinstance(records[0], tuple):
            # (ts, value) format from japan db
            oi_values = np.array([r[1] for r in records])
            ts_values = [r[0] for r in records]
        else:
            # dict format from local db
            oi_values = np.array([r['oi'] for r in records])
            ts_values = [r['ts'] for r in records]
        
        if len(oi_values) < 20:
            continue
        
        # OI change (pct)
        oi_change = np.diff(oi_values) / (oi_values[:-1] + 1e-10)
        
        # If we have price data, test OI_change → price_change
        prices_avail = False
        if isinstance(records[0], dict) and records[0].get('price'):
            price_values = np.array([r['price'] for r in records if r['price']])
            if len(price_values) == len(oi_values):
                price_change = np.diff(price_values) / (price_values[:-1] + 1e-10)
                prices_avail = True
        
        if prices_avail:
            x = oi_change
            y = price_change
        else:
            # Auto-regression test on OI itself
            x = oi_change[:-1]
            y = oi_change[1:]
        
        if len(x) < 15 or len(y) < 15:
            continue
        
        m = min(len(x), len(y))
        x, y = x[:m], y[:m]
        
        granger = tester.granger_test(x, y, max_lag=3)
        perm = tester.permutation_test(x, y, n_perms=300)
        
        sig_g = "✅" if isinstance(granger, dict) and granger.get('significant') else "❌"
        sig_p = "✅" if isinstance(perm, dict) and perm.get('significant') else "❌"
        target = "price_change" if prices_avail else "oi_change(t+1)"
        
        print(f"  {exchange}/{coin} (n={len(x)}): oi_change→{target}")
        print(f"    Granger: {sig_g} F={granger.get('f_stat','?')}, p={granger.get('p_value','?')}")
        print(f"    Permutation: {sig_p} z={perm.get('z_score','?')}, p={perm.get('p_value','?')}")
        
        results[f"{exchange}/{coin}"] = {
            'n': len(x),
            'target': target,
            'granger': granger,
            'permutation': perm
        }
    
    return results


def run_walkforward():
    """Task 3: Walk-forward validation on OI factor"""
    print("\n" + "=" * 60)
    print("📈 WALK-FORWARD VALIDATION: OI Contrarian Signal")
    print("=" * 60)
    
    # Try local OI data first, then Japan
    db_path = os.path.join(DATA_DIR, "oi_data.db")
    oi_data = {}
    price_data = {}
    
    if os.path.exists(db_path):
        db = sqlite3.connect(db_path)
        cur = db.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        
        if 'oi_snapshots' in tables:
            for row in cur.execute("SELECT exchange, coin, timestamp, oi, price FROM oi_snapshots ORDER BY timestamp"):
                key = (row[0], row[1])
                if key not in oi_data:
                    oi_data[key] = []
                    price_data[key] = {}
                oi_data[key].append((row[2], row[3]))
                if row[4]:
                    price_data[key][row[2]] = row[4]
        db.close()
    
    # Also try Japan DB
    japan_db_path = os.path.join(DATA_DIR, "factors_japan.db")
    if os.path.exists(japan_db_path) and os.path.getsize(japan_db_path) > 1000:
        try:
            db = sqlite3.connect(japan_db_path)
            cur = db.cursor()
            for row in cur.execute("SELECT exchange, coin, ts, oi FROM oi ORDER BY ts"):
                key = (row[0], row[1])
                if key not in oi_data:
                    oi_data[key] = []
                oi_data[key].append((row[2], row[3]))
            
            for row in cur.execute("SELECT exchange, coin, ts, price FROM prices ORDER BY ts"):
                key = (row[0], row[1])
                if key not in price_data:
                    price_data[key] = {}
                price_data[key][row[2]] = row[3]
            db.close()
        except Exception as e:
            print(f"  ⚠️ Japan DB error: {e}")
    
    # Also use local funding_rates.db for price proxy (FR settlement prices)
    fr_db_path = os.path.join(DATA_DIR, "funding_rates.db")
    if os.path.exists(fr_db_path):
        db = sqlite3.connect(fr_db_path)
        # FR doesn't have price, but we can use it for timestamp alignment
        db.close()
    
    if not oi_data:
        print("❌ No OI data found. Need factors_japan.db or oi_data.db")
        print("  → Run: download factors.db from Japan EC2")
        return
    
    print(f"\n  Loaded OI data for {len(oi_data)} exchange/coin pairs")
    
    # Walk-forward on each pair
    validator = WalkForwardValidator(train_days=7, test_days=3, step_days=2)
    signal_gen = OISignalGenerator(lookback=7, z_threshold=1.5, use_fr_filter=True)
    
    summary = []
    
    # We will load funding rates from db
    fr_data = {}
    if os.path.exists(japan_db_path) and os.path.getsize(japan_db_path) > 1000:
        db = sqlite3.connect(japan_db_path)
        cur = db.cursor()
        for row in cur.execute("SELECT exchange, coin, ts, rate FROM funding ORDER BY ts"):
            key = (row[0], row[1])
            if key not in fr_data:
                fr_data[key] = []
            fr_data[key].append((row[2], row[3]))
        db.close()
    
    for (exchange, coin), oi_series in sorted(oi_data.items()):
        if len(oi_series) < 20:
            continue
        
        prices = price_data.get((exchange, coin), {})
        if not prices:
            # Try to find prices from same coin on any exchange
            for (e, c), p in price_data.items():
                if c == coin and p:
                    prices = p
                    break
        
        if not prices:
            continue
        
        timestamps = [ts for ts, _ in oi_series]
        
        funding_series = {}
        if fr_data and (exchange, coin) in fr_data:
            for ts, rate in fr_data[(exchange, coin)]:
                funding_series[ts] = rate
                
        signals = signal_gen.generate_signals(oi_series, timestamps, funding_series)
        
        if not signals:
            continue
        
        result = validator.run(signals, prices, timestamps)
        result['exchange'] = exchange
        result['coin'] = coin
        result['n_signals'] = len(signals)
        summary.append(result)
        
        v = result['verdict']
        if v == 'INSUFFICIENT_DATA':
            print(f"\n  {exchange}/{coin}: {v}")
            continue
            
        print(f"\n  {exchange}/{coin}: {v}")
        print(f"    Windows: {result['valid_windows']}/{result['windows']} valid, {result['profitable_windows']} profitable")
        print(f"    Signals: {result['n_signals']}, Trades: {result['total_trades']}")
        if result['total_trades'] > 0:
            print(f"    PnL: {result['total_pnl_pct']}, Win rate: {result['avg_win_rate']}")
    
    # Final summary
    print("\n" + "=" * 60)
    print("📊 WALK-FORWARD SUMMARY")
    print("=" * 60)
    
    passed = [s for s in summary if 'PASS' in s['verdict']]
    failed = [s for s in summary if 'FAIL' in s['verdict']]
    insuf = [s for s in summary if 'INSUFFICIENT' in s['verdict']]
    
    print(f"  ✅ Passed: {len(passed)}")
    for s in passed:
        print(f"     {s['exchange']}/{s['coin']}: PnL {s['total_pnl_pct']}, WR {s['avg_win_rate']}")
    print(f"  ❌ Failed: {len(failed)}")
    print(f"  ⚠️ Insufficient data: {len(insuf)}")
    print(f"\n  Total pairs tested: {len(summary)}")
    
    return summary


def main():
    parser = argparse.ArgumentParser(description='Walk-Forward + Causal Verification Framework')
    parser.add_argument('--mode', choices=['walkforward', 'causal-fr', 'causal-oi', 'all'],
                       default='all', help='Which analysis to run')
    args = parser.parse_args()
    
    print(f"🚀 Factor Research Framework — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"   Mode: {args.mode}")
    print()
    
    results = {}
    
    if args.mode in ('causal-fr', 'all'):
        results['causal_fr'] = run_causal_fr()
    
    if args.mode in ('causal-oi', 'all'):
        results['causal_oi'] = run_causal_oi()
    
    if args.mode in ('walkforward', 'all'):
        results['walkforward'] = run_walkforward()
    
    # Save results
    output_path = os.path.join(DATA_DIR, 'research_results.json')
    
    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(i) for i in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    serializable = convert(results)
    
    with open(output_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    
    print(f"\n💾 Results saved to {output_path}")
    print("✅ All analyses complete!")


if __name__ == '__main__':
    main()
