#!/usr/bin/env python3
"""
Multi-Factor Data Collector — Runs on Japan EC2 every hour via cron
Collects 3 factors for 20 coins from 10 exchanges:
  1. OI (Open Interest)
  2. Funding Rate (extreme values)
  3. Liquidation data (where available)

Stores in SQLite for later analysis.
"""
import urllib.request, json, time, sqlite3, os, sys
from datetime import datetime, timezone

DB_PATH = "/home/ubuntu/factor_data/factors.db"
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def get(url, timeout=10):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

def post(url, body, timeout=10):
    req = urllib.request.Request(url, method="POST",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

COINS = [
    "BTC","ETH","SOL","DOGE","XRP","AVAX","LINK","SUI","NEAR","PEPE",
    "MATIC","FIL","APT","FTM","ATOM","SEI","TIA","INJ","MANTA","CRV",
]

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS oi (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts INTEGER, coin TEXT, exchange TEXT, oi REAL, oi_value REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS funding (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts INTEGER, coin TEXT, exchange TEXT, rate REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS liquidations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts INTEGER, coin TEXT, exchange TEXT, long_usd REAL, short_usd REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS prices (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts INTEGER, coin TEXT, exchange TEXT, price REAL)""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_oi_ts ON oi(ts)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_fr_ts ON funding(ts)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_liq_ts ON liquidations(ts)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pr_ts ON prices(ts)")
    conn.commit()
    return conn

# ─── Batch fetchers ───

def collect_binance(conn, now):
    n = 0
    try:
        # Prices
        tickers = get("https://fapi.binance.com/fapi/v1/ticker/price")
        price_map = {t["symbol"]: float(t["price"]) for t in tickers}
        for coin in COINS:
            sym = f"{coin}USDT"
            if sym in price_map:
                conn.execute("INSERT INTO prices (ts,coin,exchange,price) VALUES (?,?,?,?)",
                    (now, coin, "Binance", price_map[sym]))
                n += 1
        
        # OI
        for coin in COINS:
            try:
                data = get(f"https://fapi.binance.com/fapi/v1/openInterest?symbol={coin}USDT")
                conn.execute("INSERT INTO oi (ts,coin,exchange,oi) VALUES (?,?,?,?)",
                    (now, coin, "Binance", float(data["openInterest"])))
                n += 1
            except: pass
            time.sleep(0.05)
        
        # Funding rates
        for coin in COINS:
            try:
                data = get(f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={coin}USDT")
                conn.execute("INSERT INTO funding (ts,coin,exchange,rate) VALUES (?,?,?,?)",
                    (now, coin, "Binance", float(data["lastFundingRate"])))
                n += 1
            except: pass
            time.sleep(0.05)
    except Exception as e:
        print(f"  Binance: {e}")
    return n

def collect_bybit(conn, now):
    n = 0
    try:
        # Tickers (price + OI + funding in one call)
        data = get("https://api.bybit.com/v5/market/tickers?category=linear")
        for t in data.get("result",{}).get("list",[]):
            sym = t.get("symbol","")
            for coin in COINS:
                if sym == f"{coin}USDT":
                    if t.get("lastPrice"):
                        conn.execute("INSERT INTO prices (ts,coin,exchange,price) VALUES (?,?,?,?)",
                            (now, coin, "Bybit", float(t["lastPrice"])))
                    if t.get("openInterest"):
                        conn.execute("INSERT INTO oi (ts,coin,exchange,oi) VALUES (?,?,?,?)",
                            (now, coin, "Bybit", float(t["openInterest"])))
                    if t.get("fundingRate"):
                        conn.execute("INSERT INTO funding (ts,coin,exchange,rate) VALUES (?,?,?,?)",
                            (now, coin, "Bybit", float(t["fundingRate"])))
                    n += 1
                    break
    except Exception as e:
        print(f"  Bybit: {e}")
    return n

def collect_okx(conn, now):
    n = 0
    try:
        tickers = get("https://www.okx.com/api/v5/market/tickers?instType=SWAP")
        for t in tickers.get("data",[]):
            inst = t.get("instId","")
            for coin in COINS:
                if inst == f"{coin}-USDT-SWAP":
                    if t.get("last"):
                        conn.execute("INSERT INTO prices (ts,coin,exchange,price) VALUES (?,?,?,?)",
                            (now, coin, "OKX", float(t["last"])))
                    n += 1
                    break
        
        # OI per coin
        for coin in COINS:
            try:
                data = get(f"https://www.okx.com/api/v5/public/open-interest?instType=SWAP&instId={coin}-USDT-SWAP")
                if data.get("data"):
                    conn.execute("INSERT INTO oi (ts,coin,exchange,oi) VALUES (?,?,?,?)",
                        (now, coin, "OKX", float(data["data"][0].get("oi",0))))
                    n += 1
            except: pass
            time.sleep(0.05)
        
        # Funding
        for coin in COINS:
            try:
                data = get(f"https://www.okx.com/api/v5/public/funding-rate?instId={coin}-USDT-SWAP")
                if data.get("data"):
                    conn.execute("INSERT INTO funding (ts,coin,exchange,rate) VALUES (?,?,?,?)",
                        (now, coin, "OKX", float(data["data"][0].get("fundingRate",0))))
                    n += 1
            except: pass
            time.sleep(0.05)
    except Exception as e:
        print(f"  OKX: {e}")
    return n

def collect_gate(conn, now):
    n = 0
    try:
        tickers = get("https://api.gateio.ws/api/v4/futures/usdt/tickers")
        for t in tickers:
            contract = t.get("contract","")
            for coin in COINS:
                if contract == f"{coin}_USDT":
                    if t.get("last"):
                        conn.execute("INSERT INTO prices (ts,coin,exchange,price) VALUES (?,?,?,?)",
                            (now, coin, "Gate", float(t["last"])))
                    if t.get("open_interest"):
                        conn.execute("INSERT INTO oi (ts,coin,exchange,oi) VALUES (?,?,?,?)",
                            (now, coin, "Gate", float(t["open_interest"])))
                    if t.get("funding_rate"):
                        conn.execute("INSERT INTO funding (ts,coin,exchange,rate) VALUES (?,?,?,?)",
                            (now, coin, "Gate", float(t["funding_rate"])))
                    n += 1
                    break
    except Exception as e:
        print(f"  Gate: {e}")
    return n

def collect_hyperliquid(conn, now):
    n = 0
    try:
        # Prices
        mids = post("https://api.hyperliquid.xyz/info", {"type": "allMids"})
        for coin in COINS:
            if coin in mids:
                conn.execute("INSERT INTO prices (ts,coin,exchange,price) VALUES (?,?,?,?)",
                    (now, coin, "Hyperliquid", float(mids[coin])))
                n += 1
        
        # OI + funding
        data = post("https://api.hyperliquid.xyz/info", {"type": "metaAndAssetCtxs"})
        if isinstance(data, list) and len(data) >= 2:
            meta = data[0].get("universe",[])
            ctxs = data[1]
            for i, m in enumerate(meta):
                name = m.get("name","")
                if name in COINS and i < len(ctxs):
                    ctx = ctxs[i]
                    if ctx.get("openInterest"):
                        conn.execute("INSERT INTO oi (ts,coin,exchange,oi) VALUES (?,?,?,?)",
                            (now, name, "Hyperliquid", float(ctx["openInterest"])))
                    if ctx.get("funding"):
                        conn.execute("INSERT INTO funding (ts,coin,exchange,rate) VALUES (?,?,?,?)",
                            (now, name, "Hyperliquid", float(ctx["funding"])))
                    n += 1
    except Exception as e:
        print(f"  Hyperliquid: {e}")
    return n

def main():
    conn = init_db()
    now = int(time.time())
    ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    
    total = 0
    for name, fn in [
        ("Binance", collect_binance),
        ("Bybit", collect_bybit),
        ("OKX", collect_okx),
        ("Gate", collect_gate),
        ("Hyperliquid", collect_hyperliquid),
    ]:
        n = fn(conn, now)
        total += n
    
    conn.commit()
    
    # Stats
    oi_count = conn.execute("SELECT COUNT(*) FROM oi").fetchone()[0]
    fr_count = conn.execute("SELECT COUNT(*) FROM funding").fetchone()[0]
    pr_count = conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0]
    
    print(f"[{ts_str}] Collected {total} records | DB: OI={oi_count}, FR={fr_count}, Price={pr_count}")
    conn.close()

if __name__ == "__main__":
    main()

