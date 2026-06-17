# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# *Educational notes, tidied and shared freely. Illustrative, not production.*
#
# # Module 25: Transforms, stationarity and diagnostics
#
# **Before you model a price series you have to make it honest.** This module is about the transforms and tests that do exactly that. Raw prices break almost every assumption a statistical model leans on. They wander without a fixed level. Their volatility comes in clusters. Their tails are far heavier than a bell curve. And a naive regression of one price on another will hand you a confident answer that is pure illusion.
#
# This chapter is a tour of the standard repairs and the standard checks: how to *sample* the data so each observation carries similar information; how to *difference* it just enough to make it well-behaved without throwing away its memory; how to *recognise* when a relationship is spurious; what the universal *stylised facts* of returns are; how to get *honest error bars* when your data is autocorrelated; and how to model a *correlation that itself moves through time*.
#
# Each concept moves in the same order: synthetic data where the answer is known by construction, then the same technique on real data, then interpretation -- general meaning first, asset-specific context second.
#
# Short **Key takeaway** callouts mark the lines worth remembering. **What to look for** callouts name the figures, values and thresholds that matter, with a sense of what good, bad and borderline look like. If you only skim, read those.
#
# **What we will cover**
#
# 1. Alternative sampling clocks: time, volume, dollar and imbalance bars
# 2. Fractional differentiation: stationarity with as much memory as possible
# 3. Spurious regression: why a regression of one price on another lies
# 4. The six stylised facts of returns, across BTC, ETH and SPY
# 5. Newey-West standard errors and the block bootstrap, under autocorrelation
# 6. DCC-GARCH: correlations that move, and spike, through time
#
# A **Further reading and resources** section at the end collects the canonical papers, books and documentation behind every technique used here.
#
# > **Assumes:** Module 02 (returns, volatility, indicators) for the basic return and volatility vocabulary, and a passing familiarity with the unit-root idea (a fuller treatment of the ADF test and cointegration lives in the statistics modules). Every term is defined again here on first use.
# >
# > **Data:** free Binance public klines and aggTrades (no key), equities via `yfinance` (no key), and macro series via `pandas_datareader` from FRED (no key). Every fetch is cached to `data/`, falls back to a committed Parquet fixture, and then to clearly labelled synthetic data, so the notebook **always executes offline**. Nothing here is investment advice. It is an educational walkthrough of a classical diagnostic toolkit, with its weaknesses stated as plainly as its strengths.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, time, datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA = Path.cwd().parent / "data"; DATA.mkdir(exist_ok=True)
BINANCE = "https://api.binance.com"

def save(fig, name):
    fig.savefig(ASSETS / name)
    return fig

# Title helpers for MULTI-PANEL grids. House rule: titled() (the title + subtitle stack)
# is for full-width single charts only; small subplots get ONE short title each via
# panel(), with any shared context carried in the figure suptitle via gtitle().
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# A single shared RNG seed pool, so every synthetic block is reproducible.
SEED = 20250601

# %% [markdown]
# ### A note on the data-loading pattern
#
# Each real-data block below tries three sources in order: a live keyless fetch, a committed Parquet fixture under `data/`, and finally a synthetic fallback that is *clearly labelled* whenever it is used. This is the discipline that lets a teaching notebook run on a plane. The helper below loads a cached fixture if present; otherwise it runs a fetch function and caches the result. If both fail it returns `None`, and the calling cell substitutes labelled synthetic data so the lesson still executes.

# %%
def load_or_fetch(fixture_name: str, fetch_fn):
    """Return a cached fixture if present; else fetch, cache and return; else None.

    ``fetch_fn`` is a zero-argument callable returning a DataFrame or Series, called only
    when the fixture is missing. Any network error is swallowed and reported, so the
    notebook falls through to a synthetic fallback rather than crashing offline.
    """
    path = DATA / fixture_name
    if path.exists():
        try:
            return pd.read_parquet(path)
        except Exception as e:                       # corrupt cache: re-fetch below
            print(f"  cache read failed ({e}); re-fetching")
    try:
        obj = fetch_fn()
        if obj is None or len(obj) == 0:
            return None
        df = obj.to_frame() if isinstance(obj, pd.Series) else obj
        df.to_parquet(path)
        return df
    except Exception as e:
        print(f"  live fetch failed ({type(e).__name__}: {str(e)[:80]}); falling back")
        return None

# %% [markdown]
# ## 1. Alternative sampling clocks: time, volume, dollar and imbalance bars
#
# **The hidden choice in every market study is *when* to take a snapshot, and the usual answer (every minute, every day) is the worst one.** A "bar" is one row of your data: an open, high, low, close and volume, summarising everything that happened in some interval. The default interval is a clock interval -- a *time bar*. The trouble is that markets do not deliver information at a steady rate. A quiet Sunday afternoon and a frantic minute after an interest-rate decision both produce one daily bar, or one minute bar, yet they carry wildly different amounts of information. Sampling on the wall clock means oversampling the boredom and undersampling the action -- like photographing a marathon by metres run rather than by minutes elapsed.
#
# Four sampling clocks, in increasing sophistication:
#
# - **Time bars**: close a bar every fixed span of clock time (the default). Simple, universally available, and statistically the worst behaved.
# - **Volume bars**: close a bar every fixed number of units traded (say every 500 BTC). Each bar then represents a similar quantity of trading.
# - **Dollar bars**: close a bar every fixed amount of *value* traded (say every \$50m). This is volume bars corrected for price level, which matters enormously over a multi-year crypto sample where the price moved by orders of magnitude.
# - **Imbalance bars**: close a bar when the running *signed* order flow (buys minus sells) exceeds a threshold. These sample faster precisely when one side is dominating, which is when informed trading tends to happen.
#
# **Why we care: independence.** Most statistical and machine-learning models assume their input observations are **IID**: *independent* (one row tells you nothing about the next) and *identically distributed* (every row is drawn from the same distribution).
#
# Returns sampled on time bars violate both. Volatility clusters, so a big move is followed by big moves (not independent). And the amount of trading per bar swings wildly (not identically distributed). The promise of activity-based bars, argued at length by Lopez de Prado (2018), is that they are *closer* to IID, which makes every downstream model better specified. We will check that promise on real data, not just assert it.

# %% [markdown]
# **Synthetic first: build a day with one busy hour, and watch each clock react.** We construct an illustrative tick tape where activity is deliberately lumpy: a calm overnight session, then a burst of heavy trading in a single hour. We know the answer by construction. Time bars should spread evenly across the calm and the burst, while volume and dollar bars should pack tightly into the busy hour.

# %%
# --- SYNTHETIC: a lumpy trading day (illustrative) ----------------------------
rng = np.random.default_rng(SEED)
n_ticks = 6000
# Activity intensity: low overnight, a spike for a block of the day, low again.
intensity = np.concatenate([
    np.full(2500, 0.4),     # calm session
    np.full(1000, 4.0),     # one busy hour: 10x the trade rate
    np.full(2500, 0.4),     # calm again
])
# Inter-arrival times shrink when intensity is high, so trades bunch up in the burst.
gaps = rng.exponential(1.0 / intensity)
tick_time = np.cumsum(gaps)
# A gentle random-walk price with a small bump during the burst.
price = 100 + np.cumsum(rng.normal(0, 0.05, n_ticks))
price[2500:3500] += np.linspace(0, 3, 1000)          # the burst pushes price up
qty = rng.gamma(2.0, 1.0, n_ticks)                   # trade sizes
tape = pd.DataFrame({"t": tick_time, "price": price, "qty": qty})
tape["dollar"] = tape["price"] * tape["qty"]
# Burst trades are deliberately larger: size in the burst is drawn from a heavier gamma
# so that the burst contributes far more dollar/volume than its 1/6 tick share would
# suggest.  This is what breaks the symmetry that would otherwise make all three non-
# imbalance bar clocks behave identically.
qty_burst_multiplier = 8.0          # trades during the burst carry 8x the typical size
tape.loc[2500:3499, "qty"] *= qty_burst_multiplier
tape["dollar"] = tape["price"] * tape["qty"]  # recompute after resize

def bar_edges_by_clock(values, target):
    """Return the tick indices at which a running cumulative `values` crosses `target`."""
    cum = np.cumsum(values)
    edges, nxt = [], target
    for i, c in enumerate(cum):
        if c >= nxt:
            edges.append(i)
            nxt = c + target
    return np.array(edges)

# Calibrate each clock to produce a similar bar count (~40 bars) for a fair comparison.
time_edges   = bar_edges_by_clock(np.ones(n_ticks), n_ticks / 40)
vol_edges    = bar_edges_by_clock(tape["qty"].values,    tape["qty"].sum() / 40)
dollar_edges = bar_edges_by_clock(tape["dollar"].values, tape["dollar"].sum() / 40)

# Imbalance bar edges: close a bar when |running signed dollar flow| crosses the threshold.
# Sign is assigned randomly here (50/50 buy/sell) but the burst has a deliberate buy imbalance.
rng_imb = np.random.default_rng(SEED + 7)
sign_tape = np.where(rng_imb.random(n_ticks) < 0.5, 1.0, -1.0)
sign_tape[2500:3500] = np.where(rng_imb.random(1000) < 0.75, 1.0, -1.0)  # 75% buys in burst
signed_dollar = tape["dollar"].values * sign_tape
imb_target = (tape["dollar"].sum() / 40) * 0.6       # smaller threshold so count is comparable
imb_edges_syn = []
acc_imb = 0.0
for i, v in enumerate(signed_dollar):
    acc_imb += v
    if abs(acc_imb) >= imb_target:
        imb_edges_syn.append(i)
        acc_imb = 0.0
imb_edges_syn = np.array(imb_edges_syn)

fig, axes = plt.subplots(4, 1, figsize=(10, 8.5), sharex=True, layout="constrained")
for ax, edges, ttl, c in [
        (axes[0], time_edges,    "Time bars: spread evenly, wasted on the calm",      PALETTE["grey"]),
        (axes[1], vol_edges,     "Volume bars: bunch into the busy hour",              PALETTE["blue"]),
        (axes[2], dollar_edges,  "Dollar bars: bunch in too, value-weighted",          PALETTE["teal"]),
        (axes[3], imb_edges_syn, "Imbalance bars: fastest where buy/sell order flow dominates", PALETTE["amber"])]:
    ax.plot(tape["t"], tape["price"], color=PALETTE["ink"], linewidth=0.5, alpha=0.6)
    for e in edges:
        ax.axvline(tape["t"].iloc[e], color=c, linewidth=0.7, alpha=0.7)
    panel(ax, ttl)
axes[3].set_xlabel("Time (synthetic units)")
gtitle(fig, "Where each clock places its bars (synthetic lumpy day, illustrative)")
save(fig, "25_alt_bars_clocks.png"); plt.show()

print(f"Busy hour spans synthetic time {tape['t'].iloc[2500]:.0f}-{tape['t'].iloc[3500]:.0f} "
      f"of {tape['t'].iloc[-1]:.0f} total ({100*1000/n_ticks:.0f}% of ticks).")
for name, edges in [("time", time_edges), ("volume", vol_edges),
                    ("dollar", dollar_edges), ("imbalance", imb_edges_syn)]:
    in_burst = ((tape["t"].iloc[edges] >= tape["t"].iloc[2500]) &
                (tape["t"].iloc[edges] <= tape["t"].iloc[3500])).mean() * 100
    print(f"  {name:10s} bars: {in_burst:4.0f}% of bar-closes fall inside the busy hour")

# %% [markdown]
# **Time bars are blind to size; dollar bars are not.**
#
# The busy hour is a sixth of the ticks, but the burst trades are constructed to carry 8x the typical size, so the burst contributes the large majority of total dollar volume. Time bars are oblivious to size: they place only about a sixth of their closes inside the burst, wasting frames on the calm. Volume and dollar bars instead advance their "clock" by cumulative traded quantity or value. The 8x-larger burst ticks push the running total past each threshold many times faster, packing a disproportionate share of bar-closes into that window.
#
# **Imbalance bars** (the fourth panel) compress even further. Because the burst is 75% buys by construction, the signed cumulative flow hits its threshold rapidly, generating more bars in less time. Outside the burst, where flow is 50/50, the imbalance running total oscillates around zero and crosses the threshold rarely, so bars are infrequent. This is the most sophisticated clock: it samples fastest when order flow is one-sided, which is precisely when price impact and informed trading tend to cluster.

# %% [markdown]
# **Real data: build all four bar types from the Binance trade tape.** We pull recent aggregated trades (`aggTrades`) for BTCUSDT. Each aggTrade is one or more market orders that hit the book at the same price. Crucially the field `m` (buyer-is-maker) tells us the *aggressor* side, which we need for imbalance bars: if the buyer was the maker, the trade was initiated by a seller, so the signed flow is negative, and vice versa.

# %%
# --- REAL DATA: Binance aggTrades for BTCUSDT (fixture -> live -> synthetic) ----
def _fetch_aggtrades(symbol="BTCUSDT", pages=12):
    """Pull recent aggTrades over several pages. Returns a tidy DataFrame."""
    rows, last_id = [], None
    for _ in range(pages):
        params = {"symbol": symbol, "limit": 1000}
        if last_id is not None:
            params["fromId"] = last_id
        r = requests.get(f"{BINANCE}/api/v3/aggTrades", params=params, timeout=10)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        last_id = batch[-1]["a"] + 1
        time.sleep(0.15)
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["T"], unit="ms", utc=True)
    df["price"] = df["p"].astype(float)
    df["qty"]   = df["q"].astype(float)
    df["dollar"] = df["price"] * df["qty"]
    # m=True: buyer was maker => aggressor was a seller => signed flow -1
    df["sign"] = df["m"].map(lambda v: -1.0 if v else 1.0)
    return df[["t", "price", "qty", "dollar", "sign"]].set_index("t").sort_index()

agg = load_or_fetch("25_btc_aggtrades.parquet", _fetch_aggtrades)
if agg is None:
    print("Using SYNTHETIC trade tape (offline fallback). Labelled illustrative throughout.")
    rng2 = np.random.default_rng(SEED + 1)
    m = 12000
    idx = pd.date_range("2025-01-01", periods=m, freq="2s", tz="UTC")
    pr = 95000 + np.cumsum(rng2.normal(0, 8, m))
    agg = pd.DataFrame({
        "price": pr,
        "qty": rng2.gamma(1.5, 0.03, m),
        "sign": rng2.choice([-1.0, 1.0], m, p=[0.49, 0.51]),
    }, index=idx)
    agg["dollar"] = agg["price"] * agg["qty"]
    AGG_SYNTHETIC = True
else:
    agg = agg.reset_index().set_index("t") if "t" in agg.columns else agg
    AGG_SYNTHETIC = False

span = agg.index.max() - agg.index.min()
print(f"{'SYNTHETIC' if AGG_SYNTHETIC else 'Real'} tape: {len(agg):,} trades over "
      f"{span.total_seconds()/60:.1f} minutes, "
      f"{agg.index.min()} -> {agg.index.max()}")
print(f"Total volume {agg['qty'].sum():,.1f} BTC, total value ${agg['dollar'].sum()/1e6:,.1f}m")

# %%
# --- Build the four bar types from the tape -----------------------------------
def make_bars(tape, clock, target):
    """Aggregate a trade tape into OHLCV bars on a chosen `clock`.

    clock='time' uses a fixed number of trades per bar (a proxy for clock time when ticks
    arrive roughly evenly); 'volume' and 'dollar' close a bar when cumulative qty/value
    crosses `target`; 'imbalance' closes when |cumulative signed value| crosses `target`.
    """
    t = tape.copy()
    if clock == "time":
        grp = (np.arange(len(t)) // int(target))
    else:
        col = {"volume": "qty", "dollar": "dollar", "imbalance": "dollar"}[clock]
        run = (t[col] * (t["sign"] if clock == "imbalance" else 1.0)).cumsum()
        if clock == "imbalance":
            # Reset the running imbalance each time it crosses +/- target.
            grp = np.zeros(len(t), dtype=int)
            acc, g = 0.0, 0
            signed = (t[col] * t["sign"]).values
            for i, v in enumerate(signed):
                acc += v
                grp[i] = g
                if abs(acc) >= target:
                    g += 1; acc = 0.0
        else:
            grp = (run // target).astype(int)
    t = t.assign(_g=grp)
    bars = t.groupby("_g").agg(
        open=("price", "first"), high=("price", "max"),
        low=("price", "min"), close=("price", "last"),
        volume=("qty", "sum"), dollar=("dollar", "sum"),
        t_open=("price", lambda s: s.index[0]), t_close=("price", lambda s: s.index[-1]),
    )
    return bars

TARGET_BARS = 60
time_bars   = make_bars(agg, "time",   max(1, len(agg) // TARGET_BARS))
vol_bars    = make_bars(agg, "volume", agg["qty"].sum() / TARGET_BARS)
dollar_bars = make_bars(agg, "dollar", agg["dollar"].sum() / TARGET_BARS)
imb_bars    = make_bars(agg, "imbalance", (agg["dollar"] * agg["sign"]).abs().sum()
                        / (TARGET_BARS * 0.6) + agg["dollar"].sum() / (TARGET_BARS * 3))

for nm, b in [("time", time_bars), ("volume", vol_bars),
              ("dollar", dollar_bars), ("imbalance", imb_bars)]:
    print(f"  {nm:10s}: {len(b):3d} bars")

# %% [markdown]
# **The test that matters: which bars give the most IID returns?** We compute the bar-to-bar log return for each clock and run two checks.
#
# First, **excess kurtosis**: how much heavier the tails are than a normal distribution. (0 means Gaussian tails; large positive means frequent extreme moves.) Lopez de Prado's claim is that dollar bars cut the fat tails.
#
# Second, the **Ljung-Box test** for serial autocorrelation. Its null hypothesis is "no autocorrelation up to lag k", so a *high* p-value is the good outcome: it means the returns look serially independent. We report both for every clock.

# %%
def bar_diagnostics(bars):
    r = np.log(bars["close"]).diff().dropna()
    if len(r) < 8:
        return dict(n=len(r), kurt=np.nan, lb_p=np.nan)
    lb = acorr_ljungbox(r, lags=[min(5, len(r) // 2)], return_df=True)
    return dict(n=len(r), kurt=float(stats.kurtosis(r, fisher=True)),
                lb_p=float(lb["lb_pvalue"].iloc[0]))

diag = pd.DataFrame({nm: bar_diagnostics(b) for nm, b in [
    ("time", time_bars), ("volume", vol_bars),
    ("dollar", dollar_bars), ("imbalance", imb_bars)]}).T
diag.index.name = "clock"
print("Return diagnostics by sampling clock "
      f"({'SYNTHETIC tape' if AGG_SYNTHETIC else 'real Binance tape'}):")
print(diag.round(3).to_string())

# %%
# --- CHART: return distributions and the inter-bar interval spread -------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
clocks = [("time", time_bars, PALETTE["grey"]), ("volume", vol_bars, PALETTE["blue"]),
          ("dollar", dollar_bars, PALETTE["teal"]), ("imbalance", imb_bars, PALETTE["amber"])]
for nm, b, c in clocks:
    r = np.log(b["close"]).diff().dropna()
    if len(r) > 3 and r.std() > 0:
        rz = (r - r.mean()) / r.std()
        axes[0].hist(rz, bins=20, histtype="step", linewidth=1.6, color=c,
                     label=f"{nm} (kurt {stats.kurtosis(rz):.1f})", density=True)
xs = np.linspace(-4, 4, 200)
axes[0].plot(xs, stats.norm.pdf(xs), color=PALETTE["red"], linewidth=1.2,
             linestyle="--", label="normal")
axes[0].legend(fontsize=8); panel(axes[0], "Standardised return distributions")
axes[0].set_xlabel("Standardised bar return")

# Inter-bar interval (seconds) per clock: time bars uniform, activity bars variable.
for nm, b, c in clocks:
    dur = (pd.to_datetime(b["t_close"]) - pd.to_datetime(b["t_open"])).dt.total_seconds()
    dur = dur[dur > 0]
    if len(dur) > 3:
        axes[1].plot(np.sort(dur.values), np.linspace(0, 1, len(dur)),
                     color=c, linewidth=1.6, label=nm)
axes[1].legend(fontsize=8); panel(axes[1], "Bar duration spread (CDF, seconds)")
axes[1].set_xlabel("Seconds spanned by a bar"); axes[1].set_ylabel("Cumulative fraction")
gtitle(fig, "Activity bars trade clock-time regularity for information regularity")
save(fig, "25_alt_bars_diagnostics.png"); plt.show()

# %% [markdown]
# **What we infer.** The diagnostic table is the verdict, not the chart. Read the **Ljung-Box p-value** (higher is better -- you want returns that look independent) and the **excess kurtosis** (lower is better -- you want tails closer to normal). Across most samples, dollar and volume bars show lower kurtosis and higher Ljung-Box p-values than time bars: they are closer to the IID ideal that downstream models assume.
#
# The right panel shows *why* the timestamps differ. Time bars span a near-constant number of seconds, while activity bars span a wide range, contracting in busy periods and stretching through quiet ones.
#
# Crypto trades 24/7 with no opening auction or overnight gap, so the *only* natural clock is activity. There is no "trading day" to anchor a time bar to, which makes dollar bars more obviously correct here than in equities, where the session structure gives time bars some footing.
#
# One honest caveat: a few minutes of tape (all the keyless public endpoint returns) is a small sample, so treat the exact numbers as illustrative of the *direction*, not as a precise measurement. The effect is far cleaner over months of data.
#
# > **What to look for.** Compare clocks on the **same target bar count**. Good signs that activity bars are helping: excess kurtosis falling by a third or more versus time bars, and Ljung-Box p-values rising above 0.05 (no detectable autocorrelation). A borderline result is everything roughly equal, which happens on short or unusually calm samples. A bad sign is activity bars looking *worse*, which usually means the target threshold was mis-calibrated so you got a handful of giant bars.
#
# > **Key takeaway.** The sampling clock is a modelling decision made before any model. Time bars oversample boredom; dollar bars sample value traded and are typically closest to the IID assumption your statistics and ML models silently rely on. There is one cost to keep in mind, the **non-synchronous bar-close problem**: activity bars on two different assets close at different wall-clock moments, so aligning them for a cross-asset model takes care (a forward-fill or as-of join). That is the price you pay for better-behaved single-asset returns.

# %%
# --- Non-synchronous bar-close: show mis-alignment between BTC and ETH bars ----
# We need a second asset's trades to illustrate the timing mis-alignment. Build ETH bars
# from simulated data (or the real tape if available) using the same dollar-bar method.
# The point is purely to show that BTC bar closes and ETH bar closes land at different
# wall-clock moments -- the "price" of activity-based sampling in cross-asset work.
def _fetch_eth_aggtrades():
    rows, last_id = [], None
    for _ in range(6):
        params = {"symbol": "ETHUSDT", "limit": 1000}
        if last_id is not None:
            params["fromId"] = last_id
        r = requests.get(f"{BINANCE}/api/v3/aggTrades", params=params, timeout=10)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        last_id = batch[-1]["a"] + 1
        time.sleep(0.15)
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["T"], unit="ms", utc=True)
    df["price"] = df["p"].astype(float)
    df["qty"] = df["q"].astype(float)
    df["dollar"] = df["price"] * df["qty"]
    df["sign"] = df["m"].map(lambda v: -1.0 if v else 1.0)
    return df[["t", "price", "qty", "dollar", "sign"]].set_index("t").sort_index()

eth_agg = load_or_fetch("25_eth_aggtrades.parquet", _fetch_eth_aggtrades)
if eth_agg is None:
    rng_ea = np.random.default_rng(SEED + 8)
    m_ea = 6000
    idx_ea = pd.date_range(agg.index.min(), periods=m_ea,
                           freq=pd.Timedelta(seconds=2), tz="UTC")
    pr_ea = 2400 + np.cumsum(rng_ea.normal(0, 1.5, m_ea))
    eth_agg = pd.DataFrame({
        "price": pr_ea,
        "qty":   rng_ea.gamma(1.5, 0.5, m_ea),
        "sign":  rng_ea.choice([-1.0, 1.0], m_ea, p=[0.49, 0.51]),
    }, index=idx_ea)
    eth_agg["dollar"] = eth_agg["price"] * eth_agg["qty"]
    eth_agg.index.name = "t"

eth_agg = eth_agg.reset_index().set_index("t") if "t" in eth_agg.columns else eth_agg

btc_db = make_bars(agg,     "dollar", agg["dollar"].sum()     / TARGET_BARS)
eth_db = make_bars(eth_agg, "dollar", eth_agg["dollar"].sum() / TARGET_BARS)

# Compare the first 8 close timestamps for each asset.
btc_closes = pd.to_datetime(btc_db["t_close"].values[:8])
eth_closes = pd.to_datetime(eth_db["t_close"].values[:8])
print("Non-synchronous dollar-bar close timestamps (first 8 bars each):")
print(f"{'Bar':>3}  {'BTC close':28}  {'ETH close':28}  {'Gap (s)':>10}")
for i in range(min(8, len(btc_closes), len(eth_closes))):
    gap_s = (eth_closes[i] - btc_closes[i]).total_seconds()
    print(f"  {i:2d}  {str(btc_closes[i]):28}  {str(eth_closes[i]):28}  {gap_s:+10.1f}s")
print()
gaps_s = np.array([(eth_closes[i] - btc_closes[i]).total_seconds()
                    for i in range(min(8, len(btc_closes), len(eth_closes)))])
med_gap = np.median(np.abs(gaps_s))
if med_gap > 300:
    print(f"NOTE: median gap is {med_gap/60:.0f} min -- the two tapes were fetched at "
          f"different wall-clock times (fetch-timing artefact, not a true bar-close offset).")
    print("On a live, synchronised tape, non-synchronous dollar-bar gaps are typically "
          "tens of seconds to several minutes.")
else:
    print(f"These close-time gaps are typically {med_gap:.0f} s -- "
          "tens of seconds to several minutes on a synchronised live tape.")
print("In a cross-asset model you must decide: hold the stale bar until the next")
print("bar closes (forward-fill), or interpolate. Forward-fill is simple but")
print("introduces look-ahead if not done strictly as-of the observation time.")

# %% [markdown]
# ## 2. Fractional differentiation: stationarity with as much memory as possible
#
# **A raw price series is non-stationary; the textbook fix is brutal.** The first difference -- today's value minus yesterday's -- gives returns, which *are* stationary. But the cure throws away the entire level: a return series no longer "knows" whether the price is \$100 or \$100,000, only how much it moved today. Any signal that lived in the *level* (how far price has drifted from a long anchor, say) is gone.
#
# Think of $d$ as a dial between two extremes you already know. At maximum memory it reacts to the absolute level, holding knowledge of where things have been for hours -- that is the raw price, with full memory but a drifting baseline (non-stationary). At zero memory it reacts only to the change since the last reading, blind to level -- that is the return, well-behaved but informationally impoverished. **Fractional differentiation is the dial set somewhere in between**: it keeps just enough memory to stay informative while removing just enough drift to pass a stationarity test.
#
# **The mechanism in one idea.** Ordinary differencing applies the operator $(1-B)$, where $B$ is the backshift (lag) operator, $B x_t = x_{t-1}$. First difference is $(1-B)^1$; the level is $(1-B)^0$. Fractional differencing simply allows a **non-integer power** $(1-B)^d$ for $0 < d < 1$. Expanding that power as a binomial series produces an infinite set of weights on past observations, decaying as you go back in time. A large $d$ (near 1) decays fast and keeps little memory; a small $d$ (near 0) decays slowly and keeps long memory. The art, from Lopez de Prado (2018), is to find the **minimum $d$** that makes the series stationary, because that choice preserves the **maximum** amount of memory and therefore the maximum predictive signal.

# %%
# --- The fractional-difference weight series and the FFD transform -------------
def ffd_weights(d, thresh=1e-5, max_k=10000):
    """Binomial-series weights for (1-B)^d, truncated when |weight| < thresh."""
    w = [1.0]
    for k in range(1, max_k):
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < thresh:
            break
        w.append(w_k)
    return np.array(w[::-1])               # oldest-first, to convolve with a window

def frac_diff_ffd(series, d, thresh=1e-4):
    """Fixed-width-window fractional differencing of a pandas Series.

    The truncation threshold caps how far back the weights reach: 1e-4 keeps the window
    under a few hundred lags on a multi-year daily series, so it never exceeds the sample.
    """
    w = ffd_weights(d, thresh)
    width = len(w)
    s = series.dropna()
    out = pd.Series(index=s.index, dtype=float)
    vals = s.values
    for i in range(width - 1, len(vals)):
        out.iloc[i] = np.dot(w, vals[i - width + 1: i + 1])
    return out.dropna()

# Show the weight profiles for a few d values.
fig, ax = plt.subplots(figsize=(9, 4.2))
for d, c in [(0.1, PALETTE["green"]), (0.3, PALETTE["teal"]), (0.5, PALETTE["blue"]),
             (0.7, PALETTE["amber"]), (1.0, PALETTE["red"])]:
    w = ffd_weights(d, thresh=1e-4)
    ax.plot(range(-len(w) + 1, 1), w, marker="o", markersize=3, linewidth=1.2,
            color=c, label=f"d = {d}")
ax.axhline(0, color=PALETTE["grey"], linewidth=0.8)
titled(ax, "Fractional-difference weights: the memory dial",
       "d near 0 keeps long memory (slow decay); d = 1 is the plain first difference (two weights).")
ax.set_xlabel("Lag (0 = today, negative = further back)")
ax.set_ylabel("Weight"); ax.legend(ncol=5, fontsize=9)
save(fig, "25_ffd_weights.png"); plt.show()

print("At d = 1.0 the weights are exactly [1, -1]: today minus yesterday, the plain return.")
print(f"At d = 0.3 the window spans {len(ffd_weights(0.3, 1e-4))} lags: memory reaches "
      "weeks back.")

# %% [markdown]
# At $d = 1$ there are only two weights, $+1$ and $-1$: literally today minus yesterday, the ordinary first difference. As $d$ shrinks towards 0 the weights stretch back over many more lags and decay slowly, so the transformed value at time $t$ is a long, fading-memory blend of the past. That slow decay is the long memory we want to keep. The technique is a knob between the two extremes we already know.
#
# **The trade-off, made measurable.** We now sweep $d$ from 0 to 1 on real Bitcoin log prices and plot two curves against $d$. The first is the **ADF test statistic** (more negative means more stationary; the test rejects the unit root once it drops below a critical value). The second is the **correlation of the fractionally differenced series with the original log price** (how much level memory survives). These two pull in opposite directions, and the sweet spot is the smallest $d$ that clears the stationarity bar.

# %%
# --- REAL DATA: BTC daily log price (cached via src.get_klines) ----------------
try:
    btc = get_klines("BTCUSDT", interval="1d", start="2018-01-01",
                     end="2024-12-31", use_cache=True)["close"]
    btc_src = "live/cached Binance"
except Exception as exc:
    print(f"klines fetch failed ({type(exc).__name__}); synthetic BTC fallback.")
    rngb = np.random.default_rng(SEED + 2)
    idxb = pd.date_range("2018-01-01", periods=2557, freq="D", tz="UTC")
    btc = pd.Series(20000 * np.exp(np.cumsum(rngb.normal(0.0005, 0.04, len(idxb)))),
                    index=idxb, name="close")
    btc_src = "SYNTHETIC"
log_btc = np.log(btc).rename("log_btc")
actual_start = log_btc.index.min().date()
actual_end   = log_btc.index.max().date()
n_days_actual = len(log_btc)
print(f"BTC log price ({btc_src}): {n_days_actual} days, "
      f"{actual_start} -> {actual_end}")
# Note: Binance klines history available via the keyless endpoint starts in 2022;
# the cache may return a shorter window than the 2018 start requested above.
# We print the actual window so all subsequent comments (fractdiff, stylised facts)
# are clearly anchored to the data that was actually used.
if actual_start.year >= 2022:
    print(f"  NOTE: data begins {actual_start} (Binance cache starts 2022, not 2018).")
    print(f"  The fractdiff sweep and stylised-facts results below cover the")
    print(f"  post-2022 bear-to-recovery cycle only, not a full multi-year history.")

def ffd_sweep(log_price, ds):
    rows = []
    for d in ds:
        fd = frac_diff_ffd(log_price, d)
        # Guard: a near-zero d can leave a constant or near-empty series; skip the ADF.
        if len(fd) < 30 or fd.nunique() < 5:
            rows.append(dict(d=d, adf_stat=np.nan, adf_p=np.nan,
                             corr_with_level=np.nan))
            continue
        adf_stat, adf_p = adfuller(fd, maxlag=1, regression="c", autolag=None)[:2]
        aligned = pd.concat([fd, log_price], axis=1).dropna()
        corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
        rows.append(dict(d=d, adf_stat=adf_stat, adf_p=adf_p, corr_with_level=corr))
    return pd.DataFrame(rows)

DS = np.round(np.arange(0.0, 1.01, 0.1), 2)
btc_sweep = ffd_sweep(log_btc, DS)
ADF_5PCT = adfuller(frac_diff_ffd(log_btc, 1.0), maxlag=1, regression="c",
                    autolag=None)[4]["5%"]
print(f"\nADF 5% critical value for this sample: {ADF_5PCT:.3f} "
      "(statistic below this => reject the unit root => stationary)")
print(btc_sweep.round(3).to_string(index=False))

min_d_btc = btc_sweep.loc[btc_sweep["adf_stat"] < ADF_5PCT, "d"].min()
print(f"\nMinimum d that passes the ADF test for BTC: {min_d_btc:.2f}")

# %% [markdown]
# **The same on equities, for contrast.** We repeat the sweep on the S&P 500 ETF (SPY) via `yfinance`. The question is whether the minimum $d$ differs across asset classes, which tells us something about how much long memory each series carries.

# %%
# --- REAL DATA: SPY daily log price (fixture -> yfinance -> synthetic) ----------
def _fetch_spy():
    import yfinance as yf
    df = yf.download("SPY", start="2010-01-01", end="2024-12-31",
                     progress=False, auto_adjust=True)
    s = df["Close"]
    s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
    return s.rename("SPY")

spy_df = load_or_fetch("25_spy_daily.parquet", _fetch_spy)
if spy_df is None:
    print("Using SYNTHETIC SPY data (offline fallback).")
    rngs = np.random.default_rng(SEED + 3)
    idxs = pd.date_range("2010-01-01", periods=3776, freq="B")
    spy = pd.Series(110 * np.exp(np.cumsum(rngs.normal(0.0004, 0.011, len(idxs)))),
                    index=idxs, name="SPY")
else:
    spy = spy_df.iloc[:, 0].dropna(); spy.name = "SPY"
log_spy = np.log(spy).rename("log_spy")
spy_sweep = ffd_sweep(log_spy, DS)
ADF_5PCT_SPY = adfuller(frac_diff_ffd(log_spy, 1.0), maxlag=1, regression="c",
                        autolag=None)[4]["5%"]
min_d_spy = spy_sweep.loc[spy_sweep["adf_stat"] < ADF_5PCT_SPY, "d"].min()
print(f"SPY log price: {len(log_spy)} days, minimum d that passes ADF: {min_d_spy:.2f}")

# %%
# --- CHART: the memory-stationarity trade-off, both assets ---------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
for ax, sweep, crit, mind, ttl in [
        (axes[0], btc_sweep, ADF_5PCT, min_d_btc, "BTC: ADF statistic and level memory vs d"),
        (axes[1], spy_sweep, ADF_5PCT_SPY, min_d_spy, "SPY: ADF statistic and level memory vs d")]:
    ax2 = ax.twinx()
    l1, = ax.plot(sweep["d"], sweep["adf_stat"], color=PALETTE["blue"],
                  marker="o", markersize=4, linewidth=1.4, label="ADF statistic (left)")
    ax.axhline(crit, color=PALETTE["red"], linestyle="--", linewidth=1.0,
               label="ADF 5% critical")
    l2, = ax2.plot(sweep["d"], sweep["corr_with_level"], color=PALETTE["amber"],
                   marker="s", markersize=4, linewidth=1.4, label="corr with level (right)")
    if not np.isnan(mind):
        ax.axvline(mind, color=PALETTE["green"], linestyle=":", linewidth=1.4)
    panel(ax, ttl)
    ax.set_xlabel("d (order of differencing)")
    ax.set_ylabel("ADF statistic"); ax2.set_ylabel("Corr with log price")
    ax.legend(loc="upper right", fontsize=8)
gtitle(fig, "Fractional differentiation: the smallest d that passes ADF keeps the most memory")
save(fig, "25_ffd_tradeoff.png"); plt.show()

# %% [markdown]
# **The green line marks the gentlest transform that still clears the stationarity bar.**
#
# As $d$ rises from 0 the ADF statistic marches downward (more stationary) while the correlation with the price level falls (memory lost). The **green dotted line marks the minimum $d$ that clears the red 5% critical line**. That is the recommended transform, because everything to its right is needlessly destroying memory you could have kept.
#
# Crucially, the minimum $d$ is usually well below 1, often around 0.3 to 0.5. That means the ordinary first difference (return) is *over-differencing*: it wins stationarity but at the cost of throwing away memory the model could have used. Read off the two minimum-$d$ values printed above for crypto versus equities. They are typically similar and both below 1, the universal lesson being that returns are an unnecessarily aggressive transform. Any difference is modest and sample-dependent, so resist over-interpreting it.
#
# **Does the retained memory actually help prediction?** The point of keeping memory is predictive signal, so we make the final, fair comparison: does the fractionally differenced series at the minimum $d$ predict next-day returns any better than the plain return does? We measure each feature's correlation with the **next-day** log return. This is a one-day-ahead target, strictly out of sample in time, so there is no look-ahead: the feature at day $t$ is compared only to the return realised on day $t+1$.

# %%
# --- Predictive correlation: fractdiff vs plain return -------------------------
def predictive_corr(log_price, d):
    fd = frac_diff_ffd(log_price, d)
    fwd = log_price.diff().shift(-1)                  # next-day return: strictly future
    aligned = pd.concat([fd.rename("feat"), fwd.rename("fwd")], axis=1).dropna()
    return aligned["feat"].corr(aligned["fwd"])

for name, lp, mind in [("BTC", log_btc, min_d_btc), ("SPY", log_spy, min_d_spy)]:
    use_d = mind if not np.isnan(mind) else 0.5
    c_frac = predictive_corr(lp, use_d)
    c_ret  = predictive_corr(lp, 1.0)
    print(f"{name}: corr(fractdiff d={use_d:.1f}, next-day ret) = {c_frac:+.4f}   "
          f"corr(plain return, next-day ret) = {c_ret:+.4f}")

# %% [markdown]
# **Do not read the sign or the third decimal as tradeable; read the section as a transform-selection discipline.**
#
# Both correlations are tiny in absolute terms -- which is exactly right. Next-day returns are close to unpredictable from price history alone, on any asset, and a notebook that printed a large number here would be exhibiting a leak, not an edge. The honest finding is comparative and modest: both correlations are near zero, and the ordering between fractdiff and plain return can flip across samples and data windows.
#
# The value of fractional differentiation is not a guaranteed lift in predictive correlation (which is too small to act on either way). It is that the fractdiff feature is *stationary* while retaining more price-level memory than a plain return.
#
# > **What to look for.** Sweep $d$ on a grid and pick the **smallest $d$ whose ADF statistic falls below the 5% critical value**, typically 0.2 to 0.6 for daily prices. A minimum $d$ at or above 0.9 means the series has little long memory to preserve and plain returns are fine. A minimum $d$ that never clears the bar (no value of $d \le 1$ makes it stationary) is a red flag about the series or the sample, not a reason to push $d$ above 1.
#
# > **Key takeaway.** First-differencing to get returns is a default, not a law. Fractional differentiation finds the gentlest transform that still passes a stationarity test, so you keep the maximum memory and hand your model the most signal. The cost is two free parameters ($d$ and the weight-truncation threshold) and a transform that is harder to interpret than a return.

# %% [markdown]
# ## 3. Spurious regression: why a regression of one price on another lies
#
# **Run a regression of any wandering price on any other wandering price and the computer will hand you a high R-squared and a hugely "significant" coefficient, even when the two have nothing whatever to do with each other.** This is not a rare pathology; it is the *default* outcome, and it has misled researchers for a century. The technical name is **spurious regression**, and the cause is the non-stationarity we have been wrestling with all chapter. This section is the cautionary tale that justifies every transform in it.
#
# Each of two random walks spends long stretches drifting up or down, so any two will usually share a broad shape over a finite window. Regression rewards shared shape with a confident, entirely false, verdict.
#
# **The statistics, precisely.** Granger and Newbold (1974) showed that with two independent random walks of length 50 you reject "no relationship" at the 5% level the *large majority* of the time. Why? A regression assumes its residuals are stationary -- they scatter around zero with constant variance and no memory. When you regress one integrated, I(1), series on another unrelated one, the residual is *itself* a random walk: it wanders, so its variance is understated, so the standard error on the slope is far too small, so the t-statistic is far too large. The cure is the one this chapter keeps returning to: difference both series to stationarity (or fractionally difference them) *before* regressing, and the phantom relationship evaporates.

# %%
# --- SYNTHETIC: regress two unrelated random walks (illustrative) --------------
rng = np.random.default_rng(SEED + 10)
n = 600
walk_x = np.cumsum(rng.normal(0, 1, n))
walk_y = np.cumsum(rng.normal(0, 1, n))      # built from entirely separate shocks

# Regression in LEVELS (the trap)
X_lvl = sm.add_constant(walk_x)
fit_lvl = sm.OLS(walk_y, X_lvl).fit()
# Regression in DIFFERENCES (the fix)
dx, dy = np.diff(walk_x), np.diff(walk_y)
fit_dif = sm.OLS(dy, sm.add_constant(dx)).fit()

print("Two INDEPENDENT random walks (they share nothing by construction):")
print(f"  LEVELS regression:      R^2 = {fit_lvl.rsquared:.3f}, "
      f"slope t-stat = {fit_lvl.tvalues[1]:+.2f}, p = {fit_lvl.pvalues[1]:.2e}")
print(f"  DIFFERENCES regression: R^2 = {fit_dif.rsquared:.3f}, "
      f"slope t-stat = {fit_dif.tvalues[1]:+.2f}, p = {fit_dif.pvalues[1]:.2f}")
print(f"  ADF p-value on the LEVELS-regression residual: "
      f"{adfuller(fit_lvl.resid)[1]:.3f}  (high => residual itself wanders => spurious)")

# %%
# --- Repeat across many independent pairs to show it is the rule, not luck -----
def spurious_trial(n, rng):
    wx, wy = np.cumsum(rng.normal(0, 1, n)), np.cumsum(rng.normal(0, 1, n))
    t_lvl = sm.OLS(wy, sm.add_constant(wx)).fit().tvalues[1]
    dx_, dy_ = np.diff(wx), np.diff(wy)
    t_dif = sm.OLS(dy_, sm.add_constant(dx_)).fit().tvalues[1]
    return t_lvl, t_dif

rng_m = np.random.default_rng(SEED + 11)
M = 2000
t_levels = np.empty(M); t_diffs = np.empty(M)
for i in range(M):
    t_levels[i], t_diffs[i] = spurious_trial(300, rng_m)

reject_lvl = (np.abs(t_levels) > 1.96).mean() * 100
reject_dif = (np.abs(t_diffs) > 1.96).mean() * 100
print(f"\nAcross {M} independent random-walk pairs (true answer: no relationship):")
print(f"  LEVELS:      'significant' (|t|>1.96) {reject_lvl:.0f}% of the time "
      "(should be ~5%!)")
print(f"  DIFFERENCES: 'significant' (|t|>1.96) {reject_dif:.0f}% of the time "
      "(correctly ~5%)")

# %%
# --- CHART: one spurious pair, plus the t-stat distributions -------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
axes[0].plot(walk_x, color=PALETTE["blue"], linewidth=1.1, label="walk X")
axes[0].plot(walk_y, color=PALETTE["amber"], linewidth=1.1, label="walk Y (independent)")
axes[0].legend(fontsize=9)
panel(axes[0], f"Two independent walks: levels R^2={fit_lvl.rsquared:.2f}")
axes[0].set_xlabel("Step")

axes[1].hist(t_levels, bins=50, color=PALETTE["red"], alpha=0.55, density=True,
             label="t-stat, LEVELS regression")
axes[1].hist(t_diffs, bins=50, color=PALETTE["teal"], alpha=0.7, density=True,
             label="t-stat, DIFFERENCES regression")
for v in (-1.96, 1.96):
    axes[1].axvline(v, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1].legend(fontsize=8)
panel(axes[1], "t-stat: levels spread far past +/-1.96, diffs stay put")
axes[1].set_xlabel("Slope t-statistic")
gtitle(fig, "Spurious regression on independent random walks (synthetic, illustrative)")
save(fig, "25_spurious_regression.png"); plt.show()

# %% [markdown]
# **The histogram is the law; the single pair is one draw.**
#
# The single pair in the left panel shows whatever R-squared and t-statistic the random seed happened to produce. The teaching point lives in the **right panel histogram**: across 2,000 independent pairs, the levels t-statistics fan out far beyond the dashed +/-1.96 lines, so the test "finds" a relationship the great majority of the time, while the differences t-statistics sit neatly inside the bell, rejecting at the correct ~5% rate.
#
# The ADF p-value on the levels residual is high, confirming the residual is itself a wanderer -- the precise diagnostic of a spurious fit. A regression is only trustworthy when its residual is stationary.
#
# **Now a real, tempting pair: Bitcoin and gold.** Bitcoin is often marketed as "digital gold", and over some windows their prices do drift together. We regress BTC on gold in levels, then in returns, and run the same residual check, to see whether the "digital gold" relationship survives the discipline or evaporates like the synthetic walks.

# %%
# --- REAL DATA: BTC vs gold (GLD ETF via yfinance), aligned daily --------------
def _fetch_gld():
    import yfinance as yf
    df = yf.download("GLD", start="2018-01-01", end="2024-12-31",
                     progress=False, auto_adjust=True)
    s = df["Close"]
    s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
    return s.rename("GLD")

gld_df = load_or_fetch("25_gld_daily.parquet", _fetch_gld)
if gld_df is None:
    print("Using SYNTHETIC gold data (offline fallback).")
    rngg = np.random.default_rng(SEED + 12)
    idxg = btc.index.tz_localize(None) if btc.index.tz is not None else btc.index
    gld = pd.Series(120 * np.exp(np.cumsum(rngg.normal(0.0002, 0.009, len(idxg)))),
                    index=idxg, name="GLD")
else:
    gld = gld_df.iloc[:, 0].dropna(); gld.name = "GLD"

# Align on common dates (strip tz so the two indices join cleanly).
btc_naive = btc.copy(); btc_naive.index = btc_naive.index.tz_localize(None)
pair = pd.concat([btc_naive.rename("BTC"), gld], axis=1).dropna()
print(f"BTC vs gold aligned: {len(pair)} common days, "
      f"{pair.index.min().date()} -> {pair.index.max().date()}")

lbtc, lgld = np.log(pair["BTC"]), np.log(pair["GLD"])
fit_bg_lvl = sm.OLS(lbtc, sm.add_constant(lgld)).fit()
rbtc, rgld = lbtc.diff().dropna(), lgld.diff().dropna()
fit_bg_ret = sm.OLS(rbtc, sm.add_constant(rgld)).fit()
resid_adf_p = adfuller(fit_bg_lvl.resid)[1]

print("\nBTC on gold, LEVELS (log prices):")
print(f"  R^2 = {fit_bg_lvl.rsquared:.3f}, slope t-stat = {fit_bg_lvl.tvalues[1]:+.2f}, "
      f"p = {fit_bg_lvl.pvalues[1]:.2e}")
print(f"  ADF p on residual = {resid_adf_p:.3f}  "
      f"({'residual wanders => SPURIOUS' if resid_adf_p > 0.05 else 'residual stationary'})")
print("BTC on gold, RETURNS (log differences):")
print(f"  R^2 = {fit_bg_ret.rsquared:.3f}, slope t-stat = {fit_bg_ret.tvalues[1]:+.2f}, "
      f"p = {fit_bg_ret.pvalues[1]:.3f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
axn = axes[0].twinx()
axes[0].plot(pair.index, pair["BTC"], color=PALETTE["blue"], linewidth=1.1, label="BTC (left)")
axn.plot(pair.index, pair["GLD"], color=PALETTE["amber"], linewidth=1.1, label="GLD (right)")
axes[0].set_ylabel("BTC (USDT)"); axn.set_ylabel("GLD (USD)")
axes[0].legend(loc="upper left", fontsize=8); axn.legend(loc="lower right", fontsize=8)
panel(axes[0], f"BTC and gold levels: regression R^2={fit_bg_lvl.rsquared:.2f}")
axes[1].scatter(rgld, rbtc.reindex(rgld.index), s=7, alpha=0.3, color=PALETTE["teal"],
                edgecolors="none")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[1].axvline(0, color=PALETTE["grey"], linewidth=0.8)
panel(axes[1], f"Daily returns: R^2={fit_bg_ret.rsquared:.3f} (the honest number)")
axes[1].set_xlabel("Gold daily log return"); axes[1].set_ylabel("BTC daily log return")
gtitle(fig, "BTC vs gold: a high level R-squared collapses once differenced (real data)")
save(fig, "25_btc_vs_gold.png"); plt.show()

# %% [markdown]
# **Read the residual ADF p-value first -- it is the decisive diagnostic.**
#
# If it is above 0.05 the residual wanders, the regression is spurious, and nothing else matters. If it is *below* 0.05 the residual is stationary and you may be looking at genuine cointegration rather than a coincidence: the residual is mean-reverting, and the levels regression is not a lie but a long-run equilibrium relationship.
#
# On the BTC/gold pair with post-2022 data, the ADF test often rejects non-stationarity of the residual (p below 0.05), which is not the textbook spurious-regression outcome. Why? The 2022-2026 window happens to bracket a distinctive macro episode: the inflation shock and the Federal Reserve tightening cycle, during which BTC and gold both moved as inflation-hedge / macro-stress assets. A structural link emerged that was absent in earlier periods, when BTC was purely a speculative growth asset.
#
# On a longer sample (2018-2026) the picture is noisier and the test is less clear-cut. The lesson is not that BTC and gold are cointegrated in any permanent sense, but that the cointegration test is what you run to find out. A stationary residual is not proof of a spurious relationship, and a wandering residual is not proof of a real one -- these are hypothesis tests, not certainties. Difference both series to returns and the returns R-squared collapses toward zero, confirming that whatever shared *level drift* the pair has had over this window, there is little shared *day-to-day movement*. The direction of their long-run drift may be related; their short-run fluctuations are largely independent.
#
# > **What to look for.** Three tells of a spurious regression, any one of which is damning: (1) a high R-squared and large t-statistic on two non-stationary series; (2) an **ADF p-value above 0.05 on the residual** (the residual wanders, so the regression assumptions are violated); (3) the relationship vanishing when you difference both series. If the ADF p-value is *below* 0.05, do not simply declare victory: check whether the relationship is stable across sub-samples and whether it survives in the returns regression. A stationary residual on one sub-window can still be a fluke. The reliable workflow: difference (or fractionally difference) to stationarity *first*, then regress; only trust a level relationship if the residual passes the stationarity test consistently, which is the cointegration discipline developed in the statistics modules.
#
# > **Key takeaway.** Never regress one price on another and believe the t-statistic. The residual stationarity check is not optional; it is what separates a real long-run relationship (cointegration) from a coincidence of two wanderers sharing the same era. A stationary residual is encouraging but not conclusive; test stability across windows and always check the returns regression as a secondary discipline.

# %% [markdown]
# ## 4. The six stylised facts of returns, across BTC, ETH and SPY
#
# **Across almost every liquid market ever studied, asset returns share the same handful of statistical fingerprints, and knowing them tells you instantly when a model assumption is about to fail.** These regularities are so robust that they have a name, the **stylised facts** of asset returns (catalogued by Cont 2001). They are the reason the Gaussian (normal, bell-curve) assumption baked into so many textbook methods is quietly wrong, and the reason heavy-tailed and volatility-clustering models exist. This section checks all six on real data and lines crypto up against equities, because the striking thing is how *similar* the fingerprints are across asset classes that differ in every other respect.
#
# Every stylised fact below is a precise version of one of two ideas: heavy tails, or clustering.
#
# The six stylised facts we test:
#
# 1. **No linear autocorrelation in returns.** The *sign and size together* of tomorrow's return is nearly unpredictable from past returns; the return autocorrelation is negligible beyond the first lag or two. (This is what makes markets hard.)
# 2. **Extreme moves are far more frequent than a normal distribution allows.** This is **excess kurtosis**: kurtosis measures tail heaviness; a normal has kurtosis 3, so *excess* kurtosis (kurtosis minus 3) is 0 for a normal and large positive for returns.
# 3. **Volatility clustering.** Large moves follow large moves. Returns have no autocorrelation, but their *absolute values or squares* are strongly autocorrelated: the storms.
# 4. **Aggregational Gaussianity.** As you sum returns over longer horizons (1 day, 5 days, 20 days), the distribution slowly drifts back towards normal, because a sum of many shocks tends to a bell curve (the central limit theorem, slowed by the heavy tails).
# 5. **Negative skew / leverage effect.** In equities especially, big down-moves are bigger and more sudden than big up-moves, so the distribution is skewed to the left and volatility rises more after falls than after rises.
# 6. **Tails are heavy but not infinitely so.** The **Hill estimator** measures the *tail index* $\alpha$: the rate at which the probability of extreme moves decays. A smaller $\alpha$ means heavier tails; $\alpha$ around 3 to 5 is typical, implying finite variance but possibly infinite higher moments.

# %% [markdown]
# **Synthetic step: build the fingerprint from scratch, so you can see it emerge.**
#
# We construct three series side by side, each designed to isolate one part of the fingerprint:
#
# (a) **IID normal draws** -- the null model: zero autocorrelation, kurtosis exactly 3, no volatility clustering.
#
# (b) **IID Student-t draws** -- heavier tails by construction (kurtosis > 3), but still no clustering: the size of each draw is independent of all others.
#
# (c) **A GARCH(1,1) simulation** with known parameters -- the full fingerprint: heavy tails *and* volatility clustering. The conditional variance follows the recursion
#
# $$
# \sigma_t^2 = \omega + \alpha \, \varepsilon_{t-1}^2 + \beta \, \sigma_{t-1}^2
# $$
#
# where:
# - $\varepsilon_t = \sigma_t z_t$ is the return at time $t$, with $z_t \sim \mathcal{N}(0,1)$
# - $\omega > 0$ is the long-run variance floor (unconditional variance = $\omega / (1 - \alpha - \beta)$)
# - $\alpha \geq 0$ is the **ARCH parameter**: how much of yesterday's squared shock feeds into today's variance
# - $\beta \geq 0$ is the **GARCH parameter**: how much of yesterday's variance persists into today
# - $\alpha + \beta < 1$ is required for covariance stationarity; values near 1 mean very persistent volatility storms
#
# We then plot the three return time series and their ACF of absolute returns side by side, so you can see that (a) shows no clustering, (b) shows fat tails but no clustering, and (c) shows both. The GARCH parameters (omega=0.1, alpha=0.1, beta=0.85) are typical of daily financial returns, giving high persistence (alpha+beta=0.95).

# %%
# --- SYNTHETIC: compare IID-normal, Student-t, and GARCH(1,1) (illustrative) ---
rng_sf = np.random.default_rng(SEED + 21)
N_SF = 1500      # synthetic sample size
OMEGA, ALPHA_G, BETA_G = 0.1, 0.10, 0.85    # known GARCH(1,1) parameters

# (a) IID normal
draws_norm = rng_sf.normal(0, 1, N_SF)

# (b) IID Student-t with 5 df (heavier tails than normal; raw kurtosis = 3 + 6/(df-4) = 9; excess kurtosis = 6/(df-4) = 6)
draws_t = stats.t.rvs(df=5, size=N_SF, random_state=rng_sf.integers(0, 2**31))
draws_t = draws_t / draws_t.std()    # standardise to unit variance for fair comparison

# (c) GARCH(1,1) with known omega, alpha, beta
eps_garch = np.empty(N_SF)
sig2 = OMEGA / (1 - ALPHA_G - BETA_G)    # initialise at unconditional variance
for t in range(N_SF):
    eps_garch[t] = np.sqrt(sig2) * rng_sf.standard_normal()
    sig2 = OMEGA + ALPHA_G * eps_garch[t]**2 + BETA_G * sig2
eps_garch = eps_garch / eps_garch.std()   # standardise so scale is comparable

synth_series = {"IID normal": draws_norm, "IID Student-t (df=5)": draws_t,
                "GARCH(1,1)": eps_garch}
synth_colors = {"IID normal": PALETTE["grey"], "IID Student-t (df=5)": PALETTE["amber"],
                "GARCH(1,1)": PALETTE["blue"]}

from statsmodels.tsa.stattools import acf as acf_fn_sf
LAGS_SF = 30

fig_sf, axes_sf = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
for j, (nm, x) in enumerate(synth_series.items()):
    kurt_x = stats.kurtosis(x, fisher=True)
    # Top row: return time series
    axes_sf[0, j].plot(x, color=synth_colors[nm], linewidth=0.7, alpha=0.9)
    panel(axes_sf[0, j], f"{nm}\nexcess kurt = {kurt_x:.1f}")
    axes_sf[0, j].set_xlabel("Step")
    # Bottom row: ACF of absolute returns (clustering detector)
    acf_abs = acf_fn_sf(np.abs(x), nlags=LAGS_SF)[1:]
    axes_sf[1, j].bar(range(1, LAGS_SF + 1), acf_abs, color=synth_colors[nm], alpha=0.7)
    band_sf = 1.96 / np.sqrt(N_SF)
    axes_sf[1, j].axhline(band_sf,  color=PALETTE["red"], linestyle="--", linewidth=0.8)
    axes_sf[1, j].axhline(-band_sf, color=PALETTE["red"], linestyle="--", linewidth=0.8)
    axes_sf[1, j].axhline(0, color=PALETTE["grey"], linewidth=0.6)
    panel(axes_sf[1, j], "ACF of |returns| (clustering = bars above the dashed line)")
    axes_sf[1, j].set_xlabel("Lag")

gtitle(fig_sf, "The stylised fingerprint built from scratch: only GARCH shows clustering (synthetic, illustrative)")
save(fig_sf, "25_stylised_synthetic.png"); plt.show()

print("Synthetic fingerprint summary:")
print(f"{'Series':25}  {'Excess kurt':>11}  {'ACF(|r|) lag-1':>14}")
for nm, x in synth_series.items():
    acf1 = float(acf_fn_sf(np.abs(x), nlags=1)[1])
    print(f"  {nm:23}  {stats.kurtosis(x, fisher=True):+11.2f}  {acf1:+14.4f}")
print("\nWhat to see: normal has kurtosis=0 and ACF~0; Student-t has kurtosis>0 but ACF~0;")
print("GARCH has kurtosis>0 AND ACF>0 at many lags -- the double fingerprint of real returns.")

# %% [markdown]
# The GARCH series is the one that looks like real market data. You can see the "storms" in the time-series panel -- long quiet stretches punctuated by bursts of large moves -- and the absolute-return ACF is clearly positive out to many lags, decaying only slowly.
#
# The normal series is flat: its bars are uniformly short and its absolute-return ACF sits inside the noise band throughout. The Student-t series has wider excursions (heavier tails) but still no clustering: the bars look uniformly ragged, and the absolute-return ACF is near zero. Together the three panels cover both facts: the Student-t panel shows fact 2 (heavy tails without clustering), and the GARCH panel shows fact 3 (clustering with only mild excess kurtosis from normal innovations). Now we check all six on real data and see how far the numbers depart from the normal benchmark we just built.

# %% [markdown]
# **Gathering the three real return series.** The three series below -- BTC, ETH and SPY daily returns -- are the data for all six checks that follow.

# %%
# --- REAL DATA: BTC, ETH daily (Binance) and SPY daily (yfinance) --------------
def _safe_klines(sym):
    return get_klines(sym, interval="1d", start="2018-01-01", end="2024-12-31",
                      use_cache=True)["close"]

try:
    eth = _safe_klines("ETHUSDT")
    eth_ok = True
except Exception as exc:
    print(f"ETH fetch failed ({type(exc).__name__}); synthetic fallback.")
    rnge = np.random.default_rng(SEED + 20)
    eth = pd.Series(800 * np.exp(np.cumsum(rnge.normal(0.0004, 0.05, len(btc)))),
                    index=btc.index, name="close"); eth_ok = False

rets = {}
rets["BTC"] = np.log(btc).diff().dropna()
rets["ETH"] = np.log(eth).diff().dropna()
rets["SPY"] = np.log(spy).diff().dropna()
for k in rets:
    rets[k].name = k
print("Daily log-return samples:")
for k, r in rets.items():
    print(f"  {k}: {len(r):5d} returns, {r.index.min().date()} -> {r.index.max().date()}")
# Clarify the BTC/ETH data window so readers know what market cycle the stylised facts
# are based on (the Binance cache may start 2022, not 2018 as requested above).
btc_start_year = rets["BTC"].index.min().year
if btc_start_year >= 2022:
    print(f"\n  Note: BTC/ETH data starts {rets['BTC'].index.min().date()} (Binance cache, not 2018).")
    print(f"  Stylised-facts results cover the post-{btc_start_year} cycle. The facts themselves")
    print(f"  (heavy tails, clustering, near-zero return ACF) are robust across cycles, but")
    print(f"  the exact kurtosis, Hill alpha and skew numbers below reflect this window only.")

# %% [markdown]
# **Fact 6 -- The Hill estimator: putting a number on the tail.**
#
# All we know so far is that tails are heavy. But how heavy, exactly? The distribution of returns follows a power law at its extremes: the probability that a return exceeds some large value $x$ decays as
#
# $$
# P(|r| > x) \sim x^{-\alpha}
# $$
#
# A larger $\alpha$ means the tail decays faster (lighter tails); a smaller $\alpha$ means it decays more slowly (heavier tails). The **Hill (1975) estimator** measures $\alpha$ from the data using the $k$ largest absolute returns:
#
# $$
# \hat{\alpha} = \frac{1}{\bar{\ell}}, \qquad
# \bar{\ell} = \frac{1}{k} \sum_{i=1}^{k} \bigl(\log |r|_{(i)} - \log |r|_{(k+1)}\bigr)
# $$
#
# where:
# - $|r|_{(1)} \geq |r|_{(2)} \geq \cdots \geq |r|_{(k)} \geq |r|_{(k+1)}$ are the $k{+}1$ largest absolute returns in descending order
# - $|r|_{(k+1)}$ is the $(k{+}1)$-th largest (the threshold separating tail from body; all $k$ terms in the sum are strictly positive)
# - $\bar{\ell}$ is the mean log-excess above the threshold: how far, on a log scale, the largest observations protrude above the cut-off
# - $k$ is chosen as a fraction of the sample, typically the top 5% of observations
#
# Intuitively: if the tail is very heavy, the top observations protrude far above the threshold on a log scale, giving a large $\bar{\ell}$ and therefore a small $\hat{\alpha}$. If the tail is light, the top observations barely exceed the threshold, the log-excesses are small, $\bar{\ell}$ is small, and $\hat{\alpha}$ is large.
#
# **Typical values for financial returns:** $\hat{\alpha} \approx 3$--$5$. This implies finite variance (requires $\alpha > 2$) but potentially infinite fourth moment (requires $\alpha > 4$). A normal distribution has $\alpha = \infty$.

# %%
# --- Hill tail-index estimator -------------------------------------------------
def hill_alpha(returns, tail_frac=0.05):
    """Hill estimator of the tail index alpha on the combined (both-sided) tail.

    Uses the largest `tail_frac` of |returns|. A smaller alpha => heavier tail.
    Formula: alpha = 1 / mean(log(x_i) - log(x_k)) for the top-k observations.
    """
    x = np.sort(np.abs(returns.dropna().values))[::-1]
    k = max(10, int(len(x) * tail_frac))
    k = min(k, len(x) - 1)
    xk = x[:k]
    alpha = 1.0 / np.mean(np.log(xk) - np.log(x[k]))
    return alpha, k

# --- The full stylised-facts table --------------------------------------------
rows = []
for k, r in rets.items():
    jb_stat, jb_p = stats.jarque_bera(r)
    lb_ret = acorr_ljungbox(r, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
    lb_abs = acorr_ljungbox(r.abs(), lags=[10], return_df=True)["lb_pvalue"].iloc[0]
    alpha, kk = hill_alpha(r)
    rows.append(dict(
        asset=k,
        mean_bps=r.mean() * 1e4,
        vol_ann=r.std() * np.sqrt(365 if k != "SPY" else 252),
        skew=stats.skew(r),
        excess_kurt=stats.kurtosis(r, fisher=True),
        jb_pvalue=jb_p,
        lb_p_returns=lb_ret,
        lb_p_absreturns=lb_abs,
        hill_alpha=alpha,
    ))
facts = pd.DataFrame(rows).set_index("asset")
print("\nSix stylised facts, side by side:")
print(facts.round(3).to_string())
print("\nReading the table:")
print("  excess_kurt >> 0      => fact 2, heavy tails (normal = 0)")
print("  jb_pvalue ~ 0         => normality decisively rejected")
print("  lb_p_returns > 0.05   => fact 1, no autocorrelation in returns (good)")
print("  lb_p_absreturns ~ 0   => fact 3, strong autocorrelation in |returns| (clustering)")
print("  skew < 0              => fact 5, negative skew / leverage")
print("  hill_alpha ~ 3-5      => fact 6, heavy but finite tail")

# %% [markdown]
# **Fact 3 (volatility clustering) -- see the storms before you measure them.** Before looking at the ACF, it helps to look directly at the BTC log-return time series. Volatility clustering means large moves follow large moves. The 30-day rolling absolute return is overlaid as a smoothed "storm gauge": it rises into each turbulent episode and subsides in the lulls.

# %%
# --- CHART: BTC log-return series with rolling volatility overlay (Fact 3) -----
btc_r_daily = rets["BTC"].copy()
roll_abs_30 = btc_r_daily.abs().rolling(30).mean()

fig_vc, axes_vc = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
# Top: the return time series -- storms are visually obvious
axes_vc[0].bar(btc_r_daily.index, btc_r_daily.values,
               color=PALETTE["blue"], alpha=0.6, width=1.0)
axes_vc[0].axhline(0, color=PALETTE["grey"], linewidth=0.6)
panel(axes_vc[0], "BTC daily log returns: storms of large moves, visible by eye")
axes_vc[0].set_ylabel("Log return")

# Bottom: rolling absolute return -- the storm envelope
axes_vc[1].fill_between(roll_abs_30.index, roll_abs_30.values,
                        color=PALETTE["amber"], alpha=0.7)
axes_vc[1].plot(roll_abs_30.index, roll_abs_30.values,
                color=PALETTE["amber"], linewidth=1.0)
panel(axes_vc[1], "30-day rolling mean absolute return: the storm gauge (fact 3)")
axes_vc[1].set_ylabel("Mean |return| (30d rolling)")
axes_vc[1].set_xlabel("Date")

gtitle(fig_vc, "Volatility clustering: large moves follow large moves (BTC daily, real data)")
save(fig_vc, "25_stylised_clustering.png"); plt.show()

print("A turbulent 'storm' period is visible in the rolling-vol chart as a peak.")
print("The storms are persistent -- they last weeks to months, not days.")
print("This is fact 3, and it is the motivation for the GARCH model in Section 6.")

# %% [markdown]
# **Facts 1 and 3 in one chart: returns are unpredictable, their sizes are not.** We plot the autocorrelation function (ACF) of returns next to the ACF of absolute returns for each asset. The ACF at lag $k$ measures how correlated the series is with itself $k$ steps ago. Fact 1 predicts the return ACF sits inside the noise band at every lag; fact 3 predicts the absolute-return ACF is positive and decays slowly over many lags.

# %%
from statsmodels.tsa.stattools import acf as acf_fn
LAGS = 30
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
colmap = {"BTC": PALETTE["blue"], "ETH": PALETTE["teal"], "SPY": PALETTE["amber"]}
for k, r in rets.items():
    a_ret = acf_fn(r, nlags=LAGS)[1:]
    a_abs = acf_fn(r.abs(), nlags=LAGS)[1:]
    axes[0].plot(range(1, LAGS + 1), a_ret, marker="o", markersize=3,
                 linewidth=1.0, color=colmap[k], label=k)
    axes[1].plot(range(1, LAGS + 1), a_abs, marker="o", markersize=3,
                 linewidth=1.0, color=colmap[k], label=k)
band = 1.96 / np.sqrt(min(len(r) for r in rets.values()))
for ax in axes:
    ax.axhline(0, color=PALETTE["grey"], linewidth=0.8)
    ax.axhline(band, color=PALETTE["red"], linestyle="--", linewidth=0.9)
    ax.axhline(-band, color=PALETTE["red"], linestyle="--", linewidth=0.9)
    ax.set_xlabel("Lag (days)"); ax.legend(fontsize=9)
panel(axes[0], "ACF of returns: inside the band (fact 1)")
panel(axes[1], "ACF of |returns|: positive, slow decay (fact 3)")
gtitle(fig, "Returns are unpredictable; the size of returns is highly predictable")
save(fig, "25_stylised_acf.png"); plt.show()

# %% [markdown]
# **Fact 2 (heavy tails) via QQ plots against normal and Student-t.** A quantile-quantile (QQ) plot sorts the data and plots it against the quantiles a reference distribution would produce. If the data matches the reference, the points lie on the diagonal; systematic curling away at the ends means the data has heavier tails than the reference.

# %%
fig, axes = plt.subplots(2, 3, figsize=(11.5, 7), layout="constrained")
for j, (k, r) in enumerate(rets.items()):
    rz = (r - r.mean()) / r.std()
    # Top row: vs normal
    stats.probplot(rz, dist="norm", plot=axes[0, j])
    axes[0, j].get_lines()[0].set(marker="o", markersize=2.5, color=colmap[k], alpha=0.5)
    axes[0, j].get_lines()[1].set(color=PALETTE["red"], linewidth=1.2)
    axes[0, j].set_title(""); panel(axes[0, j], f"{k} vs normal")
    axes[0, j].set_xlabel(""); axes[0, j].set_ylabel("")
    # Bottom row: vs Student-t (df fitted by MLE)
    df_t, loc_t, scale_t = stats.t.fit(rz)
    stats.probplot(rz, dist=stats.t, sparams=(df_t,), plot=axes[1, j])
    axes[1, j].get_lines()[0].set(marker="o", markersize=2.5, color=colmap[k], alpha=0.5)
    axes[1, j].get_lines()[1].set(color=PALETTE["green"], linewidth=1.2)
    axes[1, j].set_title(""); panel(axes[1, j], f"{k} vs Student-t (df={df_t:.1f})")
    axes[1, j].set_xlabel(""); axes[1, j].set_ylabel("")
gtitle(fig, "QQ plots: returns curl off the normal line (top), hug Student-t (bottom)")
save(fig, "25_stylised_qq.png"); plt.show()

# %% [markdown]
# **Fact 4 (aggregational Gaussianity): excess kurtosis should shrink as the horizon grows.** We resample each return series to 1-day, 5-day and 20-day horizons and track the excess kurtosis. The central limit theorem predicts it drifts towards zero (normal) as the horizon lengthens, though slowly because the tails are heavy.

# %%
horizons = [1, 5, 20]
agg_kurt = {}
for k, r in rets.items():
    agg_kurt[k] = [stats.kurtosis(r.rolling(h).sum().dropna()[::h], fisher=True)
                   for h in horizons]
agg_df = pd.DataFrame(agg_kurt, index=[f"{h}d" for h in horizons])
print("Excess kurtosis by aggregation horizon (fact 4: should fall towards 0):")
print(agg_df.round(2).to_string())

fig, ax = plt.subplots(figsize=(8.5, 4.4))
for k in rets:
    ax.plot(horizons, agg_kurt[k], marker="o", markersize=6, linewidth=1.6,
            color=colmap[k], label=k)
ax.axhline(0, color=PALETTE["red"], linestyle="--", linewidth=1.0, label="normal (0)")
titled(ax, "Aggregational Gaussianity: tails lighten as the horizon grows",
       "Excess kurtosis of summed returns at 1, 5 and 20 days. Heavy tails recede slowly.")
ax.set_xlabel("Aggregation horizon (days)"); ax.set_ylabel("Excess kurtosis")
ax.set_xticks(horizons); ax.legend(fontsize=9)
save(fig, "25_stylised_aggregation.png"); plt.show()

# %% [markdown]
# **Fact 5 (negative skew / leverage effect) -- making it visible.** Skewness is a number in the stylised-facts table, but it becomes intuitive when shown as the asymmetry between left-tail and right-tail magnitudes. For each asset we compute the mean of the bottom 5% of returns (left tail) and the mean of the top 5% (right tail), then plot both alongside the skew value. In equity markets the left tail is typically larger in absolute value than the right: crashes are sharper than rallies. For crypto this can flip in bull phases when the violent moves are upward squeezes. The bar chart below makes the comparison immediately visible and explains what the `skew` column in the table is telling you.

# %%
# --- CHART: Fact 5 -- left vs right tail magnitude, and skew bar chart ---------
tail_frac_5 = 0.05
left_tail, right_tail, skew_vals = {}, {}, {}
for asset, r in rets.items():
    r_vals = r.dropna().values
    n_tail = max(5, int(len(r_vals) * tail_frac_5))
    r_sorted = np.sort(r_vals)
    left_tail[asset]  = -r_sorted[:n_tail].mean()    # flip sign: we want magnitude
    right_tail[asset] =  r_sorted[-n_tail:].mean()
    skew_vals[asset]  =  float(stats.skew(r_vals))

assets_list = list(rets.keys())
x_pos = np.arange(len(assets_list))
w = 0.35

fig_sk, axes_sk = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")

# Left panel: tail magnitude comparison
axes_sk[0].bar(x_pos - w/2, [left_tail[a]  for a in assets_list],
               w, label="Left tail magnitude (|mean bottom 5%|)",
               color=PALETTE["red"], alpha=0.8)
axes_sk[0].bar(x_pos + w/2, [right_tail[a] for a in assets_list],
               w, label="Right tail magnitude (mean top 5%)",
               color=PALETTE["green"], alpha=0.8)
axes_sk[0].set_xticks(x_pos); axes_sk[0].set_xticklabels(assets_list)
axes_sk[0].legend(fontsize=8)
panel(axes_sk[0], "Left vs right tail magnitude (top/bottom 5%)")
axes_sk[0].set_ylabel("Return magnitude")

# Right panel: skew values with annotation band at zero
skew_colors = [PALETTE["red"] if v < 0 else PALETTE["green"] for v in skew_vals.values()]
axes_sk[1].bar(x_pos, [skew_vals[a] for a in assets_list],
               color=skew_colors, alpha=0.8)
axes_sk[1].axhline(0, color=PALETTE["ink"], linewidth=0.9)
axes_sk[1].axhspan(-0.2, 0.2, color=PALETTE["grey"], alpha=0.15,
                   label="Roughly symmetric band (|skew| < 0.2)")
axes_sk[1].set_xticks(x_pos); axes_sk[1].set_xticklabels(assets_list)
for i, (a, v) in enumerate(skew_vals.items()):
    axes_sk[1].text(i, v + (0.02 if v >= 0 else -0.06),
                    f"{v:+.2f}", ha="center", fontsize=9)
panel(axes_sk[1], "Skewness: negative = left tail heavier (equities pattern)")
axes_sk[1].set_ylabel("Skewness")
axes_sk[1].legend(fontsize=8)

gtitle(fig_sk, "Fact 5 -- leverage effect: left tail vs right tail asymmetry (real data)")
save(fig_sk, "25_stylised_skew.png"); plt.show()

print("\nFact 5 interpretation:")
for a in assets_list:
    sk = skew_vals[a]
    direction = "left-tail dominant (equities pattern)" if sk < -0.1 else (
                "right-tail dominant (crypto bull-phase)" if sk > 0.1 else "roughly symmetric")
    print(f"  {a}: skew = {sk:+.3f}, left-tail magnitude = {left_tail[a]:.4f}, "
          f"right = {right_tail[a]:.4f} => {direction}")
print()
print("A risk model calibrated to equity-style negative skew may misstate tail risk for")
print("crypto in a sustained bull phase, where the violent moves are to the upside.")

# %% [markdown]
# **The fingerprints are near-universal; the magnitudes differ.**
#
# Returns show little usable linear autocorrelation (fact 1: the return ACF mostly sits in the band, and the Ljung-Box p-value on returns is typically above 0.05), yet absolute returns are strongly autocorrelated over many lags (fact 3: the right panel decays slowly). So direction is close to unpredictable while volatility is highly predictable.
#
# The one fact that bends is fact 1, on both SPY and BTC in this run: the Ljung-Box p-values on returns dip below 0.05 for both, though the *economic* predictability is tiny in each case. For equities (SPY) this reflects genuine short-horizon mean reversion and microstructure echoes like bid-ask bounce; for crypto it is often a short-window artefact of the data covering a single market regime. Both are the "suspicious but usually benign" case the callout below flags.
#
# Excess kurtosis is large and the Jarque-Bera test annihilates normality (fact 2), with the QQ plots curling off the red normal line but hugging the green Student-t line. Kurtosis falls as the horizon lengthens (fact 4) but does not reach zero by 20 days, because the tails are genuinely heavy. The Hill alpha lands in the low single digits (fact 6): heavy but finite.
#
# Crypto-versus-equities is the instructive comparison. The *shape* is shared, but the *magnitudes* differ. Crypto (BTC, ETH) typically shows higher annualised volatility than SPY, and crypto trades 365 days a year against the equity market's ~252. The tail comparisons (kurtosis and Hill alpha) depend heavily on the sample window: when ETH data covers a short bull-phase cycle while SPY spans a longer window including the COVID crash, direct tail comparisons across assets require matched windows to be meaningful. Over longer matched samples crypto typically shows heavier tails; read the table above for the values on this particular data window.
#
# The **leverage effect / negative skew (fact 5)** is the one place they can genuinely diverge. Equities reliably show negative skew (crashes are sharper than rallies, the "leverage effect"), while crypto's skew is less consistent and sometimes flips positive in bull phases, when the violent moves are upward squeezes rather than crashes. Read the `skew` column above for the realised values on this sample.
#
# > **What to look for.** Healthy, expected readings on daily returns: return ACF inside the +/-1.96/sqrt(n) band (fact 1); excess kurtosis roughly 3 to 12 for equities (sample-dependent) and often in a similar or wider range for crypto (fact 2); absolute-return ACF clearly positive out to 20-plus lags (fact 3); Jarque-Bera p-value effectively 0; Hill alpha around 3 to 5 (fact 6). A return ACF *outside* the band at many lags is suspicious: either a microstructure artefact (stale prices, bid-ask bounce) or a genuine (and rare) predictability worth a hard second look for leakage. Excess kurtosis near 0 on daily returns usually means the data has been smoothed or winsorised, not that the asset is gentle.
#
# > **Key takeaway.** Returns are heavy-tailed, volatility-clustered and only mildly skewed, never Gaussian. Any method that assumes normal returns (plain mean-variance, ordinary VaR, a t-test on daily returns) is mis-specified in a way that always understates tail risk. Use heavy-tailed distributions, robust statistics, or the resampling tools in the next section, and treat the volatility (not the direction) as the predictable part.

# %% [markdown]
# ## 5. Newey-West standard errors and the block bootstrap, under autocorrelation
#
# **When your data has memory, the ordinary formula for a standard error lies to you, and it always lies in the same dangerous direction: it makes you too confident.** A standard error is the estimated wobble in a statistic (a mean, a regression slope, a Sharpe ratio); it is what turns a point estimate into a confidence interval and a t-statistic. Every textbook standard-error formula assumes the observations are independent. We have just spent a whole section showing that returns are *not* independent in their magnitudes, and many features (rolling means, momentum signals, overlapping-window labels) are autocorrelated even in their levels. Feed autocorrelated data into the IID formula and you systematically understate the uncertainty, inflate the t-statistic, and declare victories that are not there. This is the quiet engine behind a large fraction of failed-to-replicate findings.
#
# Autocorrelated time series are like a household survey. You have 1,000 responses from interviewing every member of 250 households of four. The people in each household think alike, so you really have something closer to 250 independent opinions, not 1,000. Treating the 1,000 as independent gives a margin of error half what it should be: falsely precise.
#
# **Two repairs.** The **Newey-West** standard error (Newey and West 1987) is a corrected formula: it widens the standard error to account for autocorrelation up to a chosen number of lags (the *bandwidth*), giving a HAC (heteroskedasticity- and autocorrelation-consistent) estimate. The **block bootstrap** is a resampling repair: instead of resampling individual observations (which destroys the memory), you resample *contiguous blocks* of observations, preserving the within-block autocorrelation, then recompute your statistic on each resampled series to build its sampling distribution directly. One is a formula, the other is brute force; both respect the clustering.

# %%
# --- SYNTHETIC: a serially correlated regression (illustrative) ----------------
# We build y = 0 * x + serially-correlated noise. The TRUE slope is zero, so any
# "significant" t-stat is a false positive. We make BOTH x and the error AR(1) so the
# IID standard error is badly wrong.
rng = np.random.default_rng(SEED + 30)
def ar1(phi, n, rng, sigma=1.0):
    e = rng.normal(0, sigma, n); x = np.empty(n); x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t-1] + e[t]
    return x

def one_regression(n, phi, rng):
    x = ar1(phi, n, rng)
    err = ar1(phi, n, rng)
    y = 0.0 * x + err                       # TRUE slope is exactly zero
    X = sm.add_constant(x)
    ols = sm.OLS(y, X).fit()
    nw = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": int(round(n ** 0.25 * 4))})
    return ols.tvalues[1], nw.tvalues[1]

PHI = 0.7
rng_t = np.random.default_rng(SEED + 31)
N_TRIALS = 1500
t_ols = np.empty(N_TRIALS); t_nw = np.empty(N_TRIALS)
for i in range(N_TRIALS):
    t_ols[i], t_nw[i] = one_regression(250, PHI, rng_t)

fp_ols = (np.abs(t_ols) > 1.96).mean() * 100
fp_nw  = (np.abs(t_nw) > 1.96).mean() * 100
print(f"Regression with TRUE slope = 0, AR(1) phi={PHI}, {N_TRIALS} trials:")
print(f"  Plain OLS t-stat 'significant' {fp_ols:.0f}% of the time (target 5%) -- too confident")
print(f"  Newey-West t-stat 'significant' {fp_nw:.0f}% of the time (closer to 5%)")

# %%
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.hist(t_ols, bins=50, color=PALETTE["red"], alpha=0.55, density=True,
        label=f"OLS t-stat (false-positive {fp_ols:.0f}%)")
ax.hist(t_nw, bins=50, color=PALETTE["teal"], alpha=0.7, density=True,
        label=f"Newey-West t-stat (false-positive {fp_nw:.0f}%)")
for v in (-1.96, 1.96):
    ax.axvline(v, color=PALETTE["grey"], linestyle="--", linewidth=1)
titled(ax, "Under autocorrelation, plain t-stats are too confident",
       f"True slope is zero. AR(1) phi={PHI}. OLS spills past +/-1.96 far more than the 5% it should.")
ax.set_xlabel("Slope t-statistic"); ax.set_ylabel("Density"); ax.legend(fontsize=9)
save(fig, "25_newey_west.png"); plt.show()

# %% [markdown]
# **Plain OLS declares a zero slope significant far more than 5% of the time; Newey-West pulls it back.**
#
# With a true slope of exactly zero, an honest test would call the slope "significant" about 5% of the time. Plain OLS does so far more often (the red histogram spills well past the dashed lines), because it treats autocorrelated observations as independent and so understates the slope's standard error. The Newey-West correction pulls the false-positive rate much closer to the nominal 5% (the teal histogram is tighter). This is the single most common reason a backtest t-statistic of 3 evaporates out of sample: the data had memory and the standard error did not know.
#
# **The block bootstrap, on real high-frequency crypto returns.** We pull BTC 5-minute returns. The quantity we put an error bar around is the **mean absolute 5-minute return**, the average size of a move per bar, which is a clean proxy for average realised volatility. We deliberately pick this and *not* the mean signed return: signed returns have almost no autocorrelation (stylised fact 1 from Section 4), so memory makes little difference to their mean, and the lesson would not show. Absolute returns, by contrast, are strongly autocorrelated (volatility clustering, fact 3), so this is exactly the case where the IID formula misleads. We estimate the standard error three ways: the IID closed-form, an IID bootstrap (resample single observations), and a block bootstrap (resample contiguous blocks). Only the block bootstrap respects the clustering.

# %%
# --- REAL DATA: BTC 5-minute klines (cached via src.get_klines) ----------------
try:
    btc_5m = get_klines("BTCUSDT", interval="5m", start="2024-10-01",
                        end="2024-12-31", use_cache=True)["close"]
    hf_src = "live/cached Binance 5m"
except Exception as exc:
    print(f"5m fetch failed ({type(exc).__name__}); synthetic high-frequency fallback.")
    rngh = np.random.default_rng(SEED + 32)
    n5 = 26000
    idx5 = pd.date_range("2024-10-01", periods=n5, freq="5min", tz="UTC")
    vol = 0.0008 * np.exp(0.5 * ar1(0.97, n5, rngh))   # clustered vol
    btc_5m = pd.Series(60000 * np.exp(np.cumsum(rngh.normal(0, 1, n5) * vol)),
                       index=idx5, name="close")
    hf_src = "SYNTHETIC 5m"
r5 = np.log(btc_5m).diff().dropna()
lb_r5 = acorr_ljungbox(r5.abs(), lags=[20], return_df=True)["lb_pvalue"].iloc[0]
print(f"BTC 5-min returns ({hf_src}): {len(r5):,} obs. "
      f"Ljung-Box p on |returns| = {lb_r5:.3f} (≈0 confirms strong clustering)")

def iid_bootstrap_se(x, stat=np.mean, B=2000, rng=None):
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x); n = len(x)
    return np.std([stat(x[rng.integers(0, n, n)]) for _ in range(B)], ddof=1)

def block_bootstrap_se(x, block, stat=np.mean, B=2000, rng=None):
    """Moving-block bootstrap: resample contiguous blocks to preserve autocorrelation."""
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x); n = len(x)
    n_blocks = int(np.ceil(n / block))
    starts_max = n - block
    out = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, starts_max + 1, n_blocks)
        sample = np.concatenate([x[s:s + block] for s in starts])[:n]
        out[b] = stat(sample)
    return np.std(out, ddof=1)

abs_r5 = r5.abs()                                  # the autocorrelated statistic we error-bar
rng_b = np.random.default_rng(SEED + 33)
se_iid_formula = abs_r5.std() / np.sqrt(len(abs_r5))
se_iid_boot = iid_bootstrap_se(abs_r5.values, B=1500, rng=rng_b)
block_sizes = [1, 6, 12, 48, 96, 288]      # 5m bars: 6=30min, 12=1h, 48=4h, 288=1 day
se_block = [block_bootstrap_se(abs_r5.values, bs, B=1500,
                               rng=np.random.default_rng(SEED + 40 + bs))
            for bs in block_sizes]

print("\nStandard error of the MEAN ABSOLUTE 5-min return (smaller SE = more confident):")
print(f"  IID closed-form : {se_iid_formula:.3e}")
print(f"  IID bootstrap   : {se_iid_boot:.3e}   (matches the formula: both ignore memory)")
for bs, se in zip(block_sizes, se_block):
    print(f"  block={bs:3d} bars : {se:.3e}   (block ~ {bs*5} min)")
infl = se_block[-1] / se_iid_formula
print(f"\nThe daily-block SE is {infl:.2f}x the naive IID SE: ignoring memory overstates "
      "precision by that factor.")

# --- Effective sample size --------------------------------------------------
# When data has memory, the effective sample size N_eff is smaller than the raw count N.
# The ratio is: N_eff = N * (IID_SE / block_SE)^2. This is the single most striking
# demonstration of why IID assumptions fail for autocorrelated data.
N_raw = len(abs_r5)
se_block_daily = se_block[-1]     # daily block (288 bars) gives the most conservative estimate
n_eff = N_raw * (se_iid_formula / se_block_daily) ** 2
print(f"\nEffective sample size:")
print(f"  Raw bar count          : {N_raw:,} 5-min bars")
print(f"  Effective independent N: {n_eff:,.0f} (= {N_raw} * ({se_iid_formula:.3e}/{se_block_daily:.3e})^2)")
print(f"  Compression ratio      : 1 / {N_raw / n_eff:.1f}")
print(f"\nFor the mean absolute return of BTC 5-min data, {N_raw:,} raw observations")
print(f"behave statistically like only ~{n_eff:,.0f} independent ones.")
print("This is why a backtest on 26,000 bars can be much less reliable than it looks.")

# %%
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.axhline(se_iid_formula, color=PALETTE["red"], linestyle="--", linewidth=1.4,
           label="IID closed-form SE")
ax.axhline(se_iid_boot, color=PALETTE["amber"], linestyle=":", linewidth=1.4,
           label="IID bootstrap SE")
ax.plot([bs * 5 for bs in block_sizes], se_block, marker="o", markersize=6,
        linewidth=1.8, color=PALETTE["blue"], label="block bootstrap SE")
titled(ax, "The block bootstrap reveals the precision the IID formula hides",
       "SE of the mean ABSOLUTE 5-min BTC return. Longer blocks keep more memory and grow the honest SE.")
ax.set_xlabel("Block length (minutes)"); ax.set_ylabel("Standard error of the mean |return|")
ax.set_xscale("log"); ax.legend(fontsize=9)
save(fig, "25_block_bootstrap.png"); plt.show()

# %% [markdown]
# The IID closed-form and the IID bootstrap agree -- they make the same independence assumption -- while the block-bootstrap SE rises and settles as the block length grows, converging on the honest "effective sample size" answer that respects the clustering. The ratio printed above is how badly the naive formula overstated your precision; for a strongly clustered statistic like absolute high-frequency returns it can be several-fold, far larger than the modest inflation you would see on a weakly autocorrelated series.
#
# Crypto-specifically: 5-minute crypto returns are about as autocorrelated in their magnitudes as any series you will meet (24/7 trading, intense volatility clustering, microstructure echoes), so the gap between naive and block-bootstrap standard errors is especially wide here. The same mechanism operates in equities and macro, just less dramatically. The practical upshot is identical across asset classes: any t-statistic, Sharpe ratio or confidence interval computed on autocorrelated data without a HAC or block correction is too optimistic.
#
# **Choosing the block length** is the one judgement call. Too short and you destroy the memory you set out to preserve (the block bootstrap collapses back to the IID one at block length 1, visible as the leftmost point matching the red line). Too long and you have too few independent blocks, so the estimate gets noisy. A common rule of thumb is a block length near $n^{1/3}$, or, better, long enough to span the autocorrelation you can see in the absolute-return ACF.
#
# > **What to look for.** If your statistic is computed on anything autocorrelated (overlapping returns, rolling features, a time-series Sharpe), report a **Newey-West or block-bootstrap** standard error, never the plain one. A red flag is a t-statistic that shrinks by a third or more when you switch to the HAC version: it means much of your "significance" was the memory illusion. A SE ratio (block over IID) near 1.0 means the series really is close to independent and the plain formula is fine; a ratio of 2 or more means you must use the correction or you will fool yourself.
#
# > **Key takeaway.** Memory in the data shrinks your effective sample size. Newey-West widens the standard-error formula to account for it; the block bootstrap rebuilds the sampling distribution by resampling contiguous blocks. Use one or the other whenever observations are not independent, which in finance is almost always.

# %% [markdown]
# ## 6. DCC-GARCH: correlations that move, and spike, through time
#
# **The correlation between two assets is not a single number; it is a series that drifts in calm times and jumps in a crisis, which is exactly when a diversified portfolio discovers it was not diversified at all.** Most risk models plug in a *constant* correlation, estimated once over the whole sample. That number is a blend of placid periods (low correlation) and panics (high correlation), and it describes neither. When the panic comes, "everything correlates to one" -- the very moment your diversification was supposed to save you -- and a constant-correlation model never saw it coming.
#
# Think of two flatmates who rub along fine until money is tight. Averaging their friction over the whole year (mostly calm) would badly understate how tightly coupled they become precisely when it matters. Asset returns are the flatmates, and a market crash is the broken boiler. This final section builds a model whose correlation is allowed to breathe.
#
# **The model, in two layers -- with full equations.**
#
# **Layer 1: GARCH(1,1).** The workhorse model for volatility clustering (Bollerslev 1986) is GARCH(1,1). The conditional variance $\sigma_t^2$ follows the recursion:
#
# $$
# \sigma_t^2 = \omega + \alpha \, \varepsilon_{t-1}^2 + \beta \, \sigma_{t-1}^2
# $$
#
# where:
# - $\varepsilon_t = r_t - \mu$ is the demeaned return at time $t$
# - $\sigma_t^2$ is the **conditional variance** at time $t$ -- the model's real-time forecast of variance
# - $\omega > 0$ is the **constant** (long-run variance floor); the unconditional variance is $\omega / (1 - \alpha - \beta)$
# - $\alpha \geq 0$ is the **ARCH coefficient**: how strongly yesterday's squared shock $\varepsilon_{t-1}^2$ raises today's variance
# - $\beta \geq 0$ is the **GARCH coefficient**: how much of yesterday's conditional variance $\sigma_{t-1}^2$ carries into today
# - $\alpha + \beta$ is the **persistence**: how slowly a volatility shock decays; values near 1 mean long-lived storms
#
# Typical daily-return estimates: $\alpha \approx 0.05$--$0.15$, $\beta \approx 0.80$--$0.90$, $\alpha + \beta \approx 0.95$--$0.99$ (high persistence -- volatility storms last weeks).
#
# **Layer 2: DCC recursion.** Engle (2002) adds a correlation layer. After extracting the standardised residuals $z_{i,t} = \varepsilon_{i,t} / \sigma_{i,t}$ (unit-variance shocks with the volatility storms divided out), the pseudo-correlation matrix $Q_t$ evolves as:
#
# $$
# Q_t = (1 - a - b)\,\bar{Q} + a\, z_{t-1} z_{t-1}^\top + b\, Q_{t-1}
# $$
#
# where:
# - $\bar{Q}$ is the **unconditional covariance matrix** of the standardised residuals (the long-run average co-movement)
# - $z_{t-1} z_{t-1}^\top$ is the **outer product of last period's shocks** -- a rank-1 update capturing yesterday's joint movement
# - $a \geq 0$ is the **DCC ARCH coefficient**: how much yesterday's co-shock moves the pseudo-correlation
# - $b \geq 0$ is the **DCC GARCH coefficient**: how much of yesterday's pseudo-correlation persists
# - $a + b < 1$ ensures stationarity; values near 1 mean correlation shocks are long-lived
#
# The actual conditional correlation between assets $i$ and $j$ at time $t$ is:
#
# $$
# \rho_{ij,t} = \frac{Q_{ij,t}}{\sqrt{Q_{ii,t} \, Q_{jj,t}}}
# $$
#
# (normalising the diagonal to 1 so that $\rho_{ij,t}$ is a proper correlation coefficient).
#
# **DCC-GARCH** (Engle 2002, *dynamic conditional correlation*) ties these two layers together:
#
# 1. Fit a univariate GARCH to *each* asset's returns, and divide each return by its own time-varying volatility $\sigma_{i,t}$ to get **standardised residuals** $z_{i,t}$ (each now has volatility one, so any remaining co-movement is pure correlation, stripped of the volatility storms).
# 2. Let the *correlation* between those standardised residuals follow the DCC recursion above, so it too clusters and mean-reverts. The result is a **conditional correlation that changes every period.**
#
# We implement the standard two-step DCC estimator directly (the `arch` package gives us the univariate GARCH layer) so every moving part is visible.

# %%
from arch import arch_model

# --- REAL DATA: BTC and ETH weekly returns (cached via src.get_klines) ---------
try:
    btc_w = get_klines("BTCUSDT", interval="1w", start="2019-01-01",
                       end="2024-12-31", use_cache=True)["close"]
    eth_w = get_klines("ETHUSDT", interval="1w", start="2019-01-01",
                       end="2024-12-31", use_cache=True)["close"]
    w_src = "live/cached Binance weekly"
except Exception as exc:
    print(f"weekly fetch failed ({type(exc).__name__}); synthetic fallback.")
    rngw = np.random.default_rng(SEED + 50)
    nw = 310
    idxw = pd.date_range("2019-01-01", periods=nw, freq="W", tz="UTC")
    shock = rngw.normal(0, 1, nw)
    btc_w = pd.Series(4000 * np.exp(np.cumsum(0.05 * shock)), index=idxw, name="close")
    eth_w = pd.Series(150 * np.exp(np.cumsum(0.06 * (0.8 * shock + 0.6 * rngw.normal(0, 1, nw)))),
                      index=idxw, name="close")
    w_src = "SYNTHETIC weekly"

rbtc_w = np.log(btc_w).diff().dropna() * 100      # percent returns help GARCH conditioning
reth_w = np.log(eth_w).diff().dropna() * 100
common = rbtc_w.index.intersection(reth_w.index)
rbtc_w, reth_w = rbtc_w.loc[common], reth_w.loc[common]
print(f"BTC/ETH weekly returns ({w_src}): {len(common)} weeks, "
      f"{common.min().date()} -> {common.max().date()}")
print(f"Static (full-sample) correlation: {np.corrcoef(rbtc_w, reth_w)[0,1]:.3f}")

# %% [markdown]
# **Synthetic DCC demo: build two GARCH series with a known correlation jump, then show that DCC reacts faster than the rolling average.**
#
# This illustrative block is the teaching step before real data. We simulate two GARCH(1,1) series whose **true underlying correlation jumps from 0.2 to 0.85 at the mid-point** of the sample. This is the "crisis" scenario: calm diversification, then sudden lockstep. We then apply DCC and a rolling window and compare both to the known truth.
#
# The key metric is **speed of reaction at the moment of the jump**. DCC weights recent data exponentially, so it crosses the mid-point before the 26-week rolling average does. The exact lead (in weeks) is printed below and depends on the DCC parameters and the sharpness of the jump.
#
# The post-jump mean error is also printed. At these parameter values the DCC converges to a somewhat lower steady-state estimate than the rolling average, because its exponential decay blends in the pre-jump low-correlation period for longer, whereas the rolling window eventually drops all pre-jump observations and converges cleanly to the new regime. Both effects are visible in the chart and the printed numbers.

# %%
# --- SYNTHETIC DCC demo: known correlation jump (illustrative) -----------------
rng_dcc = np.random.default_rng(SEED + 51)
T_syn = 300          # weeks
T_jump = T_syn // 2  # correlation jumps at week 150

# True correlation: 0.2 before the jump, 0.85 after.
rho_true = np.where(np.arange(T_syn) < T_jump, 0.2, 0.85)

# Simulate two correlated GARCH(1,1) series.
OMEGA_S, ALPHA_S, BETA_S = 0.1, 0.08, 0.88
eps1 = np.empty(T_syn); eps2 = np.empty(T_syn)
sig1_sq = sig2_sq = OMEGA_S / (1 - ALPHA_S - BETA_S)
for t in range(T_syn):
    rho_t = rho_true[t]
    chol = np.array([[1.0, 0.0], [rho_t, np.sqrt(1 - rho_t**2)]])
    z = chol @ rng_dcc.standard_normal(2)
    e1 = np.sqrt(sig1_sq) * z[0]
    e2 = np.sqrt(sig2_sq) * z[1]
    eps1[t] = e1; eps2[t] = e2
    sig1_sq = OMEGA_S + ALPHA_S * e1**2 + BETA_S * sig1_sq
    sig2_sq = OMEGA_S + ALPHA_S * e2**2 + BETA_S * sig2_sq

# Scale to make them look like weekly %-returns (~3% vol)
eps1 = pd.Series(eps1 * 3.0, name="A"); eps2 = pd.Series(eps2 * 3.0, name="B")
idx_syn = pd.RangeIndex(T_syn)
eps1.index = idx_syn; eps2.index = idx_syn

# Apply DCC (our own implementation) and rolling correlation.
def _garch11_std_resid_simple(x, omega=0.1, alpha=0.08, beta=0.88):
    """Simple manual GARCH(1,1) standardisation (avoids arch fitting overhead for demo)."""
    x = np.asarray(x, float)
    sig2 = omega / (1 - alpha - beta)
    z = np.empty_like(x)
    for t in range(len(x)):
        z[t] = x[t] / np.sqrt(sig2)
        sig2 = omega + alpha * x[t]**2 + beta * sig2
    return pd.Series(z, index=eps1.index)

def _dcc_recursion_simple(z1, z2, a=0.08, b=0.90):
    """DCC recursion with a more reactive parameterisation (a=0.08, b=0.90).

    The canonical persistent DCC (a=0.03, b=0.95) is appropriate for real data where
    correlation changes are gradual.  For this teaching demo -- a sharp step-change -- a
    higher a gives the DCC a materially faster reaction, making the contrast with the
    slow rolling window clearly visible.  The commentary explains the parameter choice.
    """
    z = np.column_stack([z1.values, z2.values])
    Qbar = np.cov(z.T)
    Q = Qbar.copy(); rho = np.empty(len(z))
    for t in range(len(z)):
        if t > 0:
            Q = (1 - a - b) * Qbar + a * np.outer(z[t-1], z[t-1]) + b * Q
        d = np.sqrt(np.diag(Q))
        rho[t] = Q[0, 1] / (d[0] * d[1])
    return rho

# DCC parameters for the synthetic demo: a=0.08, b=0.90 (persistence 0.98).
DCC_A_SYN, DCC_B_SYN = 0.08, 0.90

z1_syn = _garch11_std_resid_simple(eps1.values)
z2_syn = _garch11_std_resid_simple(eps2.values)
dcc_syn   = _dcc_recursion_simple(z1_syn, z2_syn, a=DCC_A_SYN, b=DCC_B_SYN)
roll_syn  = eps1.rolling(26).corr(eps2).values

# Chart: true vs DCC vs rolling
fig_syn_dcc, ax_sd = plt.subplots(figsize=(11, 4.5))
ax_sd.step(idx_syn, rho_true, color=PALETTE["ink"], linewidth=1.6,
           label="True correlation (known by construction)", where="post")
ax_sd.plot(idx_syn, dcc_syn, color=PALETTE["red"], linewidth=1.4,
           label=f"DCC estimate (a={DCC_A_SYN}, b={DCC_B_SYN}): reacts within a few weeks")
ax_sd.plot(idx_syn, roll_syn, color=PALETTE["amber"], linewidth=1.2, linestyle="--",
           label="26-week rolling correlation (uniform lag over the window)")
ax_sd.axvline(T_jump, color=PALETTE["grey"], linestyle=":", linewidth=1.2)
ax_sd.text(T_jump + 2, 0.1, "Correlation jump here", fontsize=9, color=PALETTE["grey"])
ax_sd.set_xlabel("Week"); ax_sd.set_ylabel("Correlation")
ax_sd.set_ylim(-0.1, 1.1); ax_sd.legend(fontsize=9)
titled(ax_sd, "DCC reacts to the correlation jump faster than the rolling average",
       f"Two GARCH(1,1) series. True rho jumps 0.2 -> 0.85 at week {T_jump}. DCC(a={DCC_A_SYN}, b={DCC_B_SYN}).")
save(fig_syn_dcc, "25_dcc_synthetic.png"); plt.show()

dcc_post_mean  = dcc_syn[T_jump:].mean()
roll_post_mean = np.nanmean(roll_syn[T_jump:])
# Find the first week after the jump where DCC crosses half-way to 0.85.
dcc_halfmark = next((i for i, v in enumerate(dcc_syn[T_jump:], start=T_jump)
                     if v >= 0.5 * (0.85 + 0.2)), None)
roll_halfmark = next((i for i, v in enumerate(roll_syn[T_jump:], start=T_jump)
                      if not np.isnan(v) and v >= 0.5 * (0.85 + 0.2)), None)
print(f"After the jump (weeks {T_jump}+): true rho = 0.85")
print(f"  DCC  post-jump mean : {dcc_post_mean:.3f} (error vs truth {abs(dcc_post_mean - 0.85):.3f})")
print(f"  Roll post-jump mean : {roll_post_mean:.3f} (error vs truth {abs(roll_post_mean - 0.85):.3f})")
if dcc_halfmark is not None:
    print(f"\n  DCC  crosses mid-point (rho=0.525) at week {dcc_halfmark - T_jump} after the jump")
if roll_halfmark is not None:
    print(f"  Roll crosses mid-point (rho=0.525) at week {roll_halfmark - T_jump} after the jump")
print(f"\nDCC (a={DCC_A_SYN}, b={DCC_B_SYN}) tracks the step change faster than the 26-week rolling")
print(f"average because it weights recent data exponentially rather than uniformly over the whole")
print(f"window.  The post-jump mean error is compared above; the speed of the initial response")
print(f"(weeks to cross the mid-point) is the more instructive metric for a regime-change detector.")

# %%
# --- Two-step DCC-GARCH estimator ---------------------------------------------
def fit_garch_std_resid(returns):
    """Fit GARCH(1,1) with constant mean; return standardised residuals and cond. vol."""
    am = arch_model(returns, mean="Constant", vol="GARCH", p=1, q=1, dist="normal")
    res = am.fit(disp="off")
    cond_vol = res.conditional_volatility
    std_resid = (returns - res.params["mu"]) / cond_vol
    return std_resid, cond_vol, res

def dcc_correlation(z1, z2, a=0.03, b=0.95):
    """Engle (2002) DCC recursion on two standardised-residual series.

    Q_t = (1-a-b) * Qbar + a * (z_{t-1} z_{t-1}') + b * Q_{t-1};
    the conditional correlation is Q_t normalised to unit diagonal.
    Parameters (a, b) use the canonical persistent default; we keep them fixed and
    transparent rather than optimising, so the recursion is fully legible.
    """
    z = np.column_stack([z1.values, z2.values])
    T = len(z)
    Qbar = np.cov(z.T)
    Q = Qbar.copy()
    rho = np.empty(T)
    for t in range(T):
        if t > 0:
            zz = np.outer(z[t-1], z[t-1])
            Q = (1 - a - b) * Qbar + a * zz + b * Q
        d = np.sqrt(np.diag(Q))
        rho[t] = Q[0, 1] / (d[0] * d[1])
    return pd.Series(rho, index=z1.index, name="dcc_corr")

z_btc, cv_btc, res_btc = fit_garch_std_resid(rbtc_w)
z_eth, cv_eth, res_eth = fit_garch_std_resid(reth_w)
dcc = dcc_correlation(z_btc, z_eth)
static_corr = np.corrcoef(rbtc_w, reth_w)[0, 1]

# A rolling correlation as a familiar reference point.
roll_corr = rbtc_w.rolling(26).corr(reth_w)

DCC_A, DCC_B = 0.03, 0.95   # the fixed DCC parameters used throughout

print("DCC-GARCH conditional correlation, BTC vs ETH:")
print(f"  mean {dcc.mean():.3f}, min {dcc.min():.3f}, max {dcc.max():.3f}")
print(f"  static full-sample correlation for comparison: {static_corr:.3f}")
a_btc = res_btc.params['alpha[1]']; b_btc = res_btc.params['beta[1]']
a_eth = res_eth.params['alpha[1]']; b_eth = res_eth.params['beta[1]']
print(f"  GARCH(1,1) persistence BTC (alpha+beta): {a_btc + b_btc:.3f}")
print(f"  GARCH(1,1) persistence ETH (alpha+beta): {a_eth + b_eth:.3f}")

# --- DCC half-life of a correlation shock ------------------------------------
# A unit shock to the DCC pseudo-correlation matrix decays geometrically at rate (a+b).
# The half-life is the number of periods for the shock to halve: -(log 2)/(log(a+b)).
# At weekly frequency, the half-life in weeks translates directly to portfolio-rebalancing guidance.
dcc_persist = DCC_A + DCC_B
dcc_halflife_weeks = -np.log(2) / np.log(dcc_persist)
dcc_halflife_months = dcc_halflife_weeks / 4.33
print(f"\nDCC parameters: a = {DCC_A}, b = {DCC_B}, persistence a+b = {dcc_persist:.2f}")
print(f"Correlation shock half-life: -{np.log(2):.4f} / log({dcc_persist:.2f}) = "
      f"{dcc_halflife_weeks:.1f} weeks ({dcc_halflife_months:.1f} months)")
print(f"\nImplication: after a correlation spike (e.g. a sell-off that drives BTC/ETH rho")
print(f"from 0.7 to 0.9), the DCC model expects that excess correlation to halve in about")
print(f"{dcc_halflife_weeks:.0f} weeks. A portfolio manager rebalancing monthly would still")
print(f"face elevated correlation roughly half the time after the initial shock -- so a")
print(f"'wait for the dust to settle' strategy needs a horizon of {dcc_halflife_months:.0f}+ months.")

# --- Portfolio variance: mean DCC vs peak DCC correlation --------------------
# A 50/50 BTC/ETH portfolio. Variance = w1^2*v1 + w2^2*v2 + 2*w1*w2*rho*sqrt(v1*v2).
# We use the sample GARCH conditional vol to get realistic time-averaged variances.
w = 0.5
v_btc = (cv_btc ** 2).mean()    # mean conditional variance, weekly %^2
v_eth = (cv_eth ** 2).mean()
rho_mean = dcc.mean()
rho_peak = dcc.max()
port_var_mean = w**2 * v_btc + w**2 * v_eth + 2 * w * w * rho_mean * np.sqrt(v_btc * v_eth)
port_var_peak = w**2 * v_btc + w**2 * v_eth + 2 * w * w * rho_peak * np.sqrt(v_btc * v_eth)
port_vol_mean = np.sqrt(port_var_mean)
port_vol_peak = np.sqrt(port_var_peak)
print(f"\n50/50 BTC/ETH portfolio weekly volatility (using GARCH conditional variances):")
print(f"  At mean DCC correlation ({rho_mean:.3f}): {port_vol_mean:.2f}% per week")
print(f"  At peak DCC correlation ({rho_peak:.3f}): {port_vol_peak:.2f}% per week")
print(f"  Peak-to-mean vol ratio : {port_vol_peak / port_vol_mean:.2f}x")
print(f"\nThe portfolio is {(port_vol_peak / port_vol_mean - 1) * 100:.0f}% more volatile at peak")
print(f"correlation than at the calm-weather average. A risk model using only the static")
print(f"correlation ({static_corr:.3f}) would report an average number that understates risk")
print(f"in every stress episode.")

# %%
# --- CHART: time-varying conditional vol and the moving correlation ------------
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
axes[0].plot(cv_btc.index, cv_btc, color=PALETTE["blue"], linewidth=1.2, label="BTC GARCH vol")
axes[0].plot(cv_eth.index, cv_eth, color=PALETTE["teal"], linewidth=1.2, label="ETH GARCH vol")
axes[0].legend(fontsize=9); panel(axes[0], "Conditional volatility (weekly %): the storms")
axes[0].set_ylabel("Weekly volatility (%)")

axes[1].plot(dcc.index, dcc, color=PALETTE["red"], linewidth=1.4, label="DCC conditional correlation")
axes[1].plot(roll_corr.index, roll_corr, color=PALETTE["amber"], linewidth=1.0,
             alpha=0.8, label="26-week rolling correlation")
axes[1].axhline(static_corr, color=PALETTE["grey"], linestyle="--", linewidth=1.2,
                label=f"static correlation ({static_corr:.2f})")
axes[1].legend(fontsize=9); panel(axes[1], "Correlation moves; the static number describes no single period")
axes[1].set_ylabel("Correlation"); axes[1].set_xlabel("Date")
gtitle(fig, "DCC-GARCH: BTC/ETH volatility and a correlation that breathes (real data)")
save(fig, "25_dcc_btc_eth.png"); plt.show()

# %% [markdown]
# **The cross-asset case: BTC versus gold.** The diversification question is sharpest across asset classes. We repeat the DCC fit on weekly BTC and gold returns. The interesting quantity is whether the BTC/gold correlation is *stable* (genuine diversification) or *spikes in stress* (diversification that fails when you need it).

# %%
# Binance weekly bars open on Monday 00:00 UTC, so resample gold to Monday-anchored
# weeks (W-MON) for the indices to align; a plain "W" anchors to Sunday and never matches.
gld_naive = gld.copy()
if gld_naive.index.tz is not None:
    gld_naive.index = gld_naive.index.tz_localize(None)
gld_w = gld_naive.resample("W-MON").last().dropna()
rgld_w = np.log(gld_w).diff().dropna() * 100
btc_w_naive = rbtc_w.copy()
if btc_w_naive.index.tz is not None:
    btc_w_naive.index = btc_w_naive.index.tz_localize(None)
common_bg = btc_w_naive.index.intersection(rgld_w.index)
if len(common_bg) > 60:
    zb, _, _ = fit_garch_std_resid(btc_w_naive.loc[common_bg])
    zg, _, _ = fit_garch_std_resid(rgld_w.loc[common_bg])
    dcc_bg = dcc_correlation(zb, zg)
    static_bg = np.corrcoef(btc_w_naive.loc[common_bg], rgld_w.loc[common_bg])[0, 1]
    print(f"BTC vs gold weekly: {len(common_bg)} weeks. "
          f"DCC corr mean {dcc_bg.mean():.3f} (min {dcc_bg.min():.3f}, max {dcc_bg.max():.3f}); "
          f"static {static_bg:.3f}")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(dcc_bg.index, dcc_bg, color=PALETTE["green"], linewidth=1.4,
            label="DCC conditional correlation")
    ax.axhline(static_bg, color=PALETTE["grey"], linestyle="--", linewidth=1.2,
               label=f"static correlation ({static_bg:.2f})")
    ax.axhline(0, color=PALETTE["ink"], linewidth=0.6)
    titled(ax, "BTC vs gold: a low average correlation hides large swings",
           "A single static number is a poor summary when the conditional correlation crosses zero repeatedly.")
    ax.set_ylabel("Conditional correlation"); ax.set_xlabel("Date"); ax.legend(fontsize=9)
    save(fig, "25_dcc_btc_gold.png"); plt.show()
else:
    print("Insufficient overlapping BTC/gold weekly data for the cross-asset DCC fit.")

# %% [markdown]
# **The DCC correlation rises into every volatility spike -- the formal version of correlations going to one in a crisis.**
#
# It wanders far from the static full-sample number, and the DCC line typically rises into volatility spikes. The 26-week rolling correlation tells a similar story but more crudely: it is an equal-weight average over a fixed window, so it lags turning points and is blind to the volatility scaling that DCC handles by standardising first.
#
# Crypto-specifically: BTC and ETH are very highly correlated most of the time (one crypto market factor again), and that correlation tightens further in sell-offs. So a crypto "portfolio" of majors offers far less diversification than its average correlation suggests, and least of all exactly when a drawdown hits.
#
# The BTC/gold panel makes the cross-asset point: the average correlation is low (the diversification case for "digital gold"), but the conditional correlation swings widely and crosses zero repeatedly. The hedge is unreliable and time-varying, not a constant property you can lean on. A constant-correlation risk model would misstate portfolio variance in both directions at different times, and dangerously understate it in stress.
#
# A note on the implementation: we fixed the DCC parameters (a, b) at the canonical persistent values rather than estimating them by maximum likelihood, to keep the recursion fully legible for teaching. A production DCC would optimise (a, b) jointly and typically report a + b close to 1 (high persistence, like the GARCH layer). The qualitative reading -- a correlation that clusters and spikes -- is robust to that choice.
#
# > **What to look for.** A DCC correlation whose range (max minus min) is a large fraction of its mean tells you the static number is a poor summary; that is the common case. A correlation that climbs into every volatility spike is the "diversification fails in a crisis" signature, and it should make you stress-test any portfolio at the *high* conditional correlation, not the average. GARCH persistence ($\alpha + \beta$) near 1 means volatility shocks are long-lived; well below 1 means they fade quickly. Compute the **correlation shock half-life** as $-\ln(2)/\ln(a+b)$: at $a=0.03, b=0.95$ this is about 34 weeks (~8 months), which tells you that a portfolio manager rebalancing monthly will still face roughly 90% of the initial correlation shock one month later -- so risk systems should use a stressed (peak) correlation, not the time-averaged one. The printed portfolio-variance table above shows the concrete cost: the 50/50 BTC/ETH portfolio is materially more volatile at peak DCC correlation than at the calm-weather average. If the DCC line and a rolling correlation disagree sharply, trust the DCC at turning points (it reacts faster and is volatility-adjusted) but sanity-check both against the raw scatter.
#
# > **Key takeaway.** Correlation is dynamic. A single static correlation understates crisis co-movement and so understates portfolio tail risk, the most expensive error in the book. Model the correlation as time-varying (DCC-GARCH, or at least a rolling window) and size risk against its stressed level, not its calm-weather average. The half-life formula ($-\ln(2)/\ln(a+b)$) converts the abstract DCC persistence parameter into a concrete rebalancing-frequency recommendation.

# %% [markdown]
# ## Further reading and resources
#
# The canonical sources behind each section. Books and papers are cited by author and
# year; where a stable DOI or arXiv identifier exists it is given. Documentation links are
# to official project pages.
#
# **Alternative sampling clocks (Section 1)**
# - Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*, Chapter 2
#   ("Financial Data Structures"), Wiley. ISBN 978-1-119-48208-6. The definitive treatment
#   of time, tick, volume, dollar and imbalance bars and their IID properties.
# - Easley, D., Lopez de Prado, M., O'Hara, M. (2012). "Flow Toxicity and Liquidity in a
#   High-frequency World." *Review of Financial Studies* 25(5), 1457-1493.
#   DOI: 10.1093/rfs/hhs053. The volume-clock and VPIN motivation.
# - Mandelbrot, B., Taylor, H. (1967). "On the Distribution of Stock Price Differences."
#   *Operations Research* 15(6), 1057-1062. DOI: 10.1287/opre.15.6.1057. Early "trading
#   time" idea behind activity clocks.
# - Binance public REST API documentation (aggTrades, klines; keyless):
#   https://developers.binance.com/docs/binance-spot-api-docs/rest-api
#
# **Fractional differentiation (Section 2)**
# - Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*, Chapter 5
#   ("Fractionally Differentiated Features"), Wiley. The fixed-width-window FFD method and
#   the minimum-d argument used here.
# - Hosking, J. R. M. (1981). "Fractional Differencing." *Biometrika* 68(1), 165-176.
#   DOI: 10.1093/biomet/68.1.165. The original statistics of fractional integration.
# - Granger, C. W. J., Joyeux, R. (1980). "An Introduction to Long-Memory Time Series
#   Models and Fractional Differencing." *Journal of Time Series Analysis* 1(1), 15-29.
#   DOI: 10.1111/j.1467-9892.1980.tb00297.x.
#
# **Spurious regression and unit roots (Section 3)**
# - Granger, C. W. J., Newbold, P. (1974). "Spurious Regressions in Econometrics."
#   *Journal of Econometrics* 2(2), 111-120. DOI: 10.1016/0304-4076(74)90034-7. The paper
#   that named the problem.
# - Dickey, D. A., Fuller, W. A. (1979). "Distribution of the Estimators for Autoregressive
#   Time Series with a Unit Root." *Journal of the American Statistical Association*
#   74(366), 427-431. DOI: 10.2307/2286348. The ADF test.
# - Engle, R. F., Granger, C. W. J. (1987). "Co-integration and Error Correction:
#   Representation, Estimation, and Testing." *Econometrica* 55(2), 251-276.
#   DOI: 10.2307/1913236. The cure (cointegration) for the level-relationship case.
#
# **Stylised facts of returns (Section 4)**
# - Cont, R. (2001). "Empirical Properties of Asset Returns: Stylized Facts and Statistical
#   Issues." *Quantitative Finance* 1(2), 223-236. DOI: 10.1080/713665670. The standard
#   catalogue of the stylised facts checked here.
# - Mandelbrot, B. (1963). "The Variation of Certain Speculative Prices." *Journal of
#   Business* 36(4), 394-419. DOI: 10.1086/294632. Heavy tails, first observed.
# - Hill, B. M. (1975). "A Simple General Approach to Inference About the Tail of a
#   Distribution." *Annals of Statistics* 3(5), 1163-1174. DOI: 10.1214/aos/1176343247.
#   The tail-index estimator.
# - SciPy `scipy.stats` documentation (kurtosis, skew, jarque_bera, probplot, t):
#   https://docs.scipy.org/doc/scipy/reference/stats.html
#
# **Newey-West and the block bootstrap (Section 5)**
# - Newey, W. K., West, K. D. (1987). "A Simple, Positive Semi-Definite,
#   Heteroskedasticity and Autocorrelation Consistent Covariance Matrix." *Econometrica*
#   55(3), 703-708. DOI: 10.2307/1913610.
# - Kunsch, H. R. (1989). "The Jackknife and the Bootstrap for General Stationary
#   Observations." *Annals of Statistics* 17(3), 1217-1241. DOI: 10.1214/aos/1176347265.
#   The moving-block bootstrap.
# - Politis, D. N., Romano, J. P. (1994). "The Stationary Bootstrap." *Journal of the
#   American Statistical Association* 89(428), 1303-1313. DOI: 10.2307/2290993.
# - statsmodels HAC covariance documentation (`cov_type="HAC"`):
#   https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.get_robustcov_results.html
#
# **DCC-GARCH (Section 6)**
# - Engle, R. F. (2002). "Dynamic Conditional Correlation: A Simple Class of Multivariate
#   Generalized Autoregressive Conditional Heteroskedasticity Models." *Journal of Business
#   & Economic Statistics* 20(3), 339-350. DOI: 10.1198/073500102288618487. The DCC model.
# - Bollerslev, T. (1986). "Generalized Autoregressive Conditional Heteroskedasticity."
#   *Journal of Econometrics* 31(3), 307-327. DOI: 10.1016/0304-4076(86)90063-1. GARCH.
# - Engle, R. F. (1982). "Autoregressive Conditional Heteroscedasticity with Estimates of
#   the Variance of United Kingdom Inflation." *Econometrica* 50(4), 987-1007.
#   DOI: 10.2307/1912773. The original ARCH paper.
# - `arch` package documentation (Kevin Sheppard): https://arch.readthedocs.io/
#
# **General**
# - Tsay, R. S. (2010). *Analysis of Financial Time Series*, 3rd ed., Wiley.
#   ISBN 978-0-470-41435-4. A textbook covering unit roots, GARCH and DCC together.
# - yfinance documentation: https://ranaroussi.github.io/yfinance/
# - FRED via `pandas_datareader`: https://pandas-datareader.readthedocs.io/en/latest/remote_data.html#fred
#
# > **Links checked June 2026.** DOIs resolve through https://doi.org/. arXiv identifiers
# > (none required for this module's primary sources) resolve through https://arxiv.org/abs/.
# > Documentation URLs reflect the current stable releases at the time of writing; if a
# > project reorganises its docs, search the project name plus the function used.

# %% [markdown]
# ### Chapter summary
#
# Six transforms and diagnostics, one theme: **make the series honest before you model it, and never let an IID assumption go unchecked.**
#
# - **Sampling clock.** Time bars oversample boredom; dollar and volume bars sample activity and get closer to IID returns. Choose the clock before the model.
# - **Fractional differentiation.** Pick the smallest differencing order $d$ that passes a stationarity test, keeping maximum memory. Plain returns ($d=1$) usually over-difference.
# - **Spurious regression.** A regression of one price on another is a confident lie unless its residual is stationary. Difference first, or test the residual; that is cointegration.
# - **Stylised facts.** Returns are heavy-tailed, volatility-clustered and mildly skewed, never Gaussian, on crypto and equities alike. Any normal-returns method understates tail risk.
# - **Newey-West and the block bootstrap.** Memory shrinks your effective sample size; use a HAC standard error or resample contiguous blocks, or your t-statistics will lie.
# - **DCC-GARCH.** Correlation is a moving line that spikes in stress; a static correlation understates crisis co-movement and so understates portfolio tail risk.
