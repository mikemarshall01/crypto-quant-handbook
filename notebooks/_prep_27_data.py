"""One-off data prep for module 27. Fetches real free data and writes committed
fixtures under data/. Safe to re-run; uses caches. NOT part of the notebook."""
import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
sys.path.append(str(ROOT))

FAPI = "https://fapi.binance.com"

# A 30-token liquid USDT-perp universe (well-known majors + large alts).
UNIVERSE = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT",
    "AVAXUSDT", "LINKUSDT", "DOTUSDT", "MATICUSDT", "LTCUSDT", "TRXUSDT", "ATOMUSDT",
    "UNIUSDT", "ETCUSDT", "XLMUSDT", "NEARUSDT", "FILUSDT", "APTUSDT", "ARBUSDT",
    "OPUSDT", "AAVEUSDT", "INJUSDT", "SUIUSDT", "ALGOUSDT", "EOSUSDT", "SANDUSDT",
    "AXSUSDT", "ICPUSDT",
]
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "qv", "trades", "tb", "tq", "ig"]


def fapi_klines(symbol, interval="1d", start="2022-01-01"):
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp.utcnow().timestamp() * 1000)
    rows, cursor = [], start_ms
    while cursor < end_ms:
        r = requests.get(f"{FAPI}/fapi/v1/klines",
                         params=dict(symbol=symbol, interval=interval,
                                     startTime=cursor, limit=1500), timeout=20)
        r.raise_for_status()
        b = r.json()
        if not b:
            break
        rows += b
        cursor = b[-1][6] + 1
        if len(b) < 1500:
            break
        time.sleep(0.12)
    df = pd.DataFrame(rows, columns=COLS)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_localize(None)
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)
    df["qv"] = df["qv"].astype(float)
    return df.set_index("date")[["close", "volume", "qv"]].sort_index()


def fapi_funding(symbol, start="2022-01-01"):
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    rows, cursor = [], start_ms
    while True:
        r = requests.get(f"{FAPI}/fapi/v1/fundingRate",
                         params=dict(symbol=symbol, startTime=cursor, limit=1000),
                         timeout=20)
        r.raise_for_status()
        b = r.json()
        if not b:
            break
        rows += b
        cursor = b[-1]["fundingTime"] + 1
        if len(b) < 1000:
            break
        time.sleep(0.12)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True).dt.tz_localize(None)
    df["rate"] = df["fundingRate"].astype(float)
    return df[["date", "rate"]].set_index("date").sort_index()


# 1) Universe daily closes + dollar volume panel ----------------------------
closes, dvols = {}, {}
for s in UNIVERSE:
    try:
        k = fapi_klines(s)
        if len(k) > 400:
            closes[s.replace("USDT", "")] = k["close"]
            dvols[s.replace("USDT", "")] = k["qv"]  # quote volume = USDT dollar volume
            print(f"  {s}: {len(k)} rows")
    except Exception as e:
        print(f"  {s} FAILED {e}")
    time.sleep(0.05)

px = pd.DataFrame(closes).sort_index()
dv = pd.DataFrame(dvols).sort_index()
# Keep tokens with adequate overlap; drop very short histories.
px = px.dropna(axis=1, thresh=int(0.7 * len(px)))
dv = dv[px.columns]
px.to_parquet(DATA / "27_universe_closes.parquet")
dv.to_parquet(DATA / "27_universe_dvol.parquet")
print(f"universe closes: {px.shape}, span {px.index.min().date()}..{px.index.max().date()}")

# 2) Funding panel for the same universe (daily mean) -----------------------
fund = {}
for s in UNIVERSE:
    name = s.replace("USDT", "")
    if name not in px.columns:
        continue
    try:
        f = fapi_funding(s)
        if len(f) > 400:
            fund[name] = f["rate"].resample("1D").sum()  # daily total funding
            print(f"  funding {s}: {len(f)} prints")
    except Exception as e:
        print(f"  funding {s} FAILED {e}")
    time.sleep(0.05)

fundf = pd.DataFrame(fund).sort_index()
fundf.to_parquet(DATA / "27_universe_funding.parquet")
print(f"funding panel: {fundf.shape}")

# 3) Equities for cross-asset (yfinance) ------------------------------------
try:
    import yfinance as yf
    sectors = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "SPY"]
    ydf = yf.download(sectors, start="2018-01-01", progress=False, auto_adjust=True)["Close"]
    ydf.index = pd.to_datetime(ydf.index).tz_localize(None)
    ydf = ydf.dropna(axis=1, how="all")
    ydf.to_parquet(DATA / "27_equity_sectors.parquet")
    print(f"equity sectors: {ydf.shape}")

    # S&P 100-ish large caps for momentum factor cross-section
    largecaps = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "JPM",
                 "JNJ", "V", "PG", "XOM", "HD", "MA", "BAC", "DIS", "KO", "PFE",
                 "CSCO", "PEP", "WMT", "CVX", "ABBV", "MRK", "T", "INTC", "VZ",
                 "ORCL", "NKE", "CMCSA"]
    lc = yf.download(largecaps, start="2016-01-01", progress=False, auto_adjust=True)["Close"]
    lc.index = pd.to_datetime(lc.index).tz_localize(None)
    lc = lc.dropna(axis=1, how="all")
    lc.to_parquet(DATA / "27_equity_largecaps.parquet")
    print(f"equity largecaps: {lc.shape}")
except Exception as e:
    print(f"yfinance FAILED {e}")

print("DONE")
