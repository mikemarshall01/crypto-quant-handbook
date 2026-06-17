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
# # Module 7: On-chain valuation
#
# **The headline on-chain metrics you see quoted everywhere: MVRV, NUPL, Puell Multiple,
# Reserve Risk, stock-to-flow.** This module builds each one from first principles. It
# explains precisely what each measures, what it does not, and the failure modes that make
# it misleading if taken at face value. By the end you can reconstruct the metrics
# yourself, sanity-check a vendor's number, and argue against a popular model with data
# rather than intuition.
#
# Each section follows the same three steps: a synthetic illustration on small hand-built
# data, the same technique on real free-tier data, then interpretation with named failure
# modes.
#
# **What we will cover**
#
# 1. Realised cap and realised price: the cost-basis anchor
# 2. MVRV and the z-score: where in the cycle?
# 3. NUPL and supply in profit: sentiment zones
# 4. Miner economics: the Puell Multiple, Miner Position Index and capitulation
# 5. HODL waves, balance cohorts and liquid versus illiquid supply
# 6. Reserve Risk, stock-to-flow and model criticism
# 7. The valuation board: a full regime-shaded dashboard
#
# A **Further reading and resources** section at the end collects the canonical papers,
# books and documentation behind every technique used here.
#
# > **Data:** Coin Metrics community API (free, no key for the metrics used here;
# > fixture committed to `data/btc_onchain_coinmetrics.parquet` for offline use); Binance
# > public klines (free, no key). Nothing here is investment advice. It is an educational
# > walkthrough of how professionals reconstruct and audit on-chain valuation metrics.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import requests

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.style import use_house_style, PALETTE, titled
from src.data import get_klines

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA   = Path.cwd().parent / "data";   DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name)
    return fig

# Panel helpers (house rule: grids get one short title per panel, no subtitle)
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %%
# --- Load Coin Metrics on-chain data -----------------------------------------
# DATA_MODE = "sample"  -> use committed fixture Parquet (offline-safe, CI)
# DATA_MODE = "live"    -> fetch fresh from the community API (no key needed)
DATA_MODE = "live"   # switch to "sample" if you want pure offline use

FIXTURE = DATA / "btc_onchain_coinmetrics.parquet"

_CM_METRICS = (
    "PriceUSD,CapMrktCurUSD,CapMVRVCur,SplyCur,"
    "IssTotNtv,IssTotUSD,TxCnt,TxTfrCnt,"
    "HashRate,AdrActCnt,FlowInExNtv,FlowOutExNtv,"
    "BlkCnt,FeeTotNtv,SplyExNtv"
)


def _fetch_coinmetrics() -> pd.DataFrame:
    """Paginate the Coin Metrics community API for BTC daily metrics."""
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    rows = []
    cursor = None
    while True:
        params = dict(assets="btc", metrics=_CM_METRICS, frequency="1d",
                      start_time="2012-01-01", end_time="2026-06-10",
                      page_size=10000)
        if cursor:
            params["next_page_token"] = cursor
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        d = r.json()
        rows.extend(d.get("data", []))
        cursor = d.get("next_page_token")
        if not cursor:
            break
    return pd.DataFrame(rows)


def _parse_coinmetrics(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert raw CM DataFrame (all strings) to a typed, date-indexed frame."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(None).dt.normalize()
    df = df.set_index("date").sort_index()
    num_cols = [c for c in df.columns if c not in
                ("asset", "time",
                 "FlowInExNtv-status", "FlowInExNtv-status-time",
                 "FlowOutExNtv-status", "FlowOutExNtv-status-time",
                 "SplyExNtv-status", "SplyExNtv-status-time")]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[num_cols]


if DATA_MODE == "live" or not FIXTURE.exists():
    print("Fetching Coin Metrics data …")
    raw = _fetch_coinmetrics()
    raw.to_parquet(FIXTURE, index=False)
    print(f"  Saved {len(raw):,} rows to {FIXTURE}")
else:
    print("Loading fixture Parquet …")
    raw = pd.read_parquet(FIXTURE)

cm = _parse_coinmetrics(raw)
print(f"On-chain data: {cm.shape[0]:,} rows  {cm.index.min().date()} -> {cm.index.max().date()}")
print(cm[["PriceUSD", "CapMrktCurUSD", "CapMVRVCur", "SplyCur", "AdrActCnt"]].tail(3))

# %% [markdown]
# ## 1. Realised cap and realised price: the cost-basis anchor
#
# **Market cap values every coin at today's price. Realised cap values every coin at the
# price it last moved.** That is the difference between a house valuation (what you could
# sell for today) and a mortgage register (what people actually paid). Realised cap is the
# mortgage register for Bitcoin.
#
# **How it is constructed.** Ideally you would loop through every unspent transaction
# output (UTXO) on the Bitcoin chain, take its value in BTC, and multiply by the USD price
# on the day that UTXO was created. Sum the lot and you have the realised cap. A coin last
# touched at a $5,000 price contributes $5,000 regardless of what BTC trades at today.
# Coin Metrics computes this at full UTXO resolution. We cannot replicate it exactly on
# free data, but we can recover it from what the free tier gives us: `CapMVRVCur` (the
# MVRV ratio) and `CapMrktCurUSD` (market cap).
#
# **The key equations.**
#
# $$\text{Realised Cap} = \sum_{i} q_i \cdot p_i$$
#
# where each term means:
#
# - $q_i$: the quantity of BTC in UTXO $i$ (native units)
# - $p_i$: the USD price of BTC on the day UTXO $i$ was last spent (its cost basis)
# - the sum runs over all unspent outputs in the current UTXO set
#
# The free tier gives us MVRV and market cap but not per-UTXO data, so we recover realised
# cap by rearranging the MVRV definition:
#
# $$\text{Realised Cap} = \frac{\text{Market Cap}}{\text{MVRV}}$$
#
# **Realised price** is then:
#
# $$\text{Realised Price} = \frac{\text{Realised Cap}}{S}$$
#
# where each term means:
#
# - $\text{Realised Cap}$: aggregate cost basis of all circulating coins (USD)
# - $S$: circulating supply (number of coins)
# - $\text{Realised Price}$: the weighted-average price at which all currently
#   circulating coins last moved; the network's aggregate break-even level
#
# When market price is above realised price, the average holder is in profit; when below,
# the average holder is underwater.

# %%
# --- SYNTHETIC: "mortgage register" vs "today's valuation" (illustrative) ----
rng = np.random.default_rng(42)

# 20 fictitious homeowners: the price they paid vs what their house is "worth" today
n_homes = 20
purchase_prices = 100 + rng.normal(0, 30, n_homes).cumsum()  # staggered historical buys
purchase_prices = np.maximum(purchase_prices, 20)             # no negatives
today_price = 180                                             # current market level

realised_val_syn = purchase_prices.mean()   # average cost basis
market_val_syn   = today_price              # one number applied to all

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

# Left: individual purchase prices vs today
axes[0].bar(range(n_homes), purchase_prices, color=PALETTE["blue"],
            alpha=0.75, label="Purchase price")
axes[0].axhline(today_price, color=PALETTE["red"], linewidth=1.8,
                label=f"Today's market price ({today_price})")
axes[0].axhline(realised_val_syn, color=PALETTE["amber"], linewidth=1.8,
                linestyle="--", label=f"Avg cost basis ({realised_val_syn:.1f})")
axes[0].legend(fontsize=9)
panel(axes[0], "Each home's purchase price vs today")

# Right: a toy price series and its "realised price" (rolling average of last-move prices)
n = 100
price_syn = 50 + np.cumsum(rng.normal(0, 1.5, n))
# Realised price approximation: EWMA of past prices (each new touch is at the current price)
ewma_syn = pd.Series(price_syn).ewm(halflife=30).mean().values

axes[1].plot(price_syn, color=PALETTE["blue"], linewidth=1.4, label="Price")
axes[1].plot(ewma_syn, color=PALETTE["amber"], linewidth=1.4,
             linestyle="--", label="Realised price (approx)")
axes[1].fill_between(range(n), ewma_syn, price_syn,
                     where=price_syn >= ewma_syn,
                     color=PALETTE["green"], alpha=0.18, label="In profit (avg)")
axes[1].fill_between(range(n), ewma_syn, price_syn,
                     where=price_syn < ewma_syn,
                     color=PALETTE["red"], alpha=0.18, label="At a loss (avg)")
axes[1].legend(fontsize=9)
panel(axes[1], "Price vs realised price: profit and loss zones")

gtitle(fig, "Realised price: the cost-basis anchor (synthetic data, illustrative)")
save(fig, "07_realised_price_concept.png")
plt.show()

# %% [markdown]
# Left panel: individual purchase prices scatter around a historical average (amber dashed
# line). The current market price (red) sits well above that average cost basis, so most
# homeowners hold an unrealised gain. Right panel: when the blue price line is above the
# amber realised price, the average holder is in profit (green shading); when below, the
# average holder is at a loss (red). The shading transitions mark the pivotal levels: cross
# below realised price and, on average, conviction is tested.
#
# > **Key takeaway.** Realised cap and realised price are cost-basis anchors, not
# > speculation measures. They tell you what participants paid, not what they expect.
# > When market price crashes through realised price, the average holder is underwater:
# > historically a region of accumulation by patient capital and capitulation by short-
# > term holders simultaneously.

# %%
# --- REAL DATA: realised cap and realised price for Bitcoin -------------------
# Coin Metrics gives us CapMVRVCur and CapMrktCurUSD; we recover realised cap from those.
cm["CapRealUSD"]   = cm["CapMrktCurUSD"] / cm["CapMVRVCur"]
cm["RealPriceUSD"] = cm["CapRealUSD"] / cm["SplyCur"]

# Sanity print: a few recent rows
print(cm[["PriceUSD", "RealPriceUSD", "CapMrktCurUSD", "CapRealUSD"]].tail(5).to_string())

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

# Price vs realised price
axes[0].semilogy(cm.index, cm["PriceUSD"], color=PALETTE["blue"],
                  linewidth=1.3, label="Market price")
axes[0].semilogy(cm.index, cm["RealPriceUSD"], color=PALETTE["amber"],
                  linewidth=1.6, linestyle="--", label="Realised price")
axes[0].fill_between(cm.index, cm["RealPriceUSD"], cm["PriceUSD"],
                     where=cm["PriceUSD"] >= cm["RealPriceUSD"],
                     color=PALETTE["green"], alpha=0.15)
axes[0].fill_between(cm.index, cm["RealPriceUSD"], cm["PriceUSD"],
                     where=cm["PriceUSD"] < cm["RealPriceUSD"],
                     color=PALETTE["red"], alpha=0.25)
axes[0].legend(); axes[0].set_ylabel("USD (log)")
panel(axes[0], "BTC market price vs realised price")

# Market cap vs realised cap
axes[1].plot(cm.index, cm["CapMrktCurUSD"] / 1e9, color=PALETTE["blue"],
             linewidth=1.3, label="Market cap ($B)")
axes[1].plot(cm.index, cm["CapRealUSD"] / 1e9, color=PALETTE["amber"],
             linewidth=1.6, linestyle="--", label="Realised cap ($B)")
axes[1].legend(); axes[1].set_ylabel("USD billions")
panel(axes[1], "Market cap vs realised cap: the gap is unrealised P&L")

gtitle(fig, "Bitcoin realised cap and realised price  |  Source: Coin Metrics community API")
save(fig, "07_realised_cap.png")
plt.show()

# %% [markdown]
# **The accumulation signal.** Market price oscillates above and below realised price over
# the cycle. The red-shaded periods are when the average holder is underwater. These have
# historically been the accumulation phases: a Bitcoin below its aggregate cost basis is
# cheap relative to the capital invested, and patient capital has tended to absorb supply.
# The gap between market cap and realised cap is the network's aggregate paper profit or
# loss; a very large positive gap means everyone sits on enormous unrealised gains, which
# historically precedes distribution.
#
# **Failure modes.** Realised cap is not perfect. It treats lost coins, coins stuck in
# inaccessible wallets, and Satoshi's coins as still "alive" and priced at whatever they
# last moved at. Exchange clustering errors can mis-attribute large internal transfers as
# "last moves", inflating or deflating realised price artificially. Vendor methodology
# drift means one provider's realised cap can differ materially from another's. The
# recomputation discipline (section 7.1 lesson) is: if you cannot rebuild it yourself from
# first principles, at least reconcile it against a second source.

# %% [markdown]
# ## 2. MVRV and the z-score: where in the cycle?
#
# **MVRV is the ratio of market cap to realised cap.** It asks the same question as a
# net-worth statement, applied to the entire Bitcoin network at once: divide what your
# portfolio is worth today by what you paid for it. A value of 1.0 is break-even. Extreme
# highs (historically above 3-4) have marked euphoric cycle peaks, when paper profits are
# enormous and the incentive to sell is highest. Extreme lows (below 1.0) have marked
# capitulation troughs.
#
# **The equations.**
#
# $$\text{MVRV} = \frac{\text{Market Cap}}{\text{Realised Cap}}$$
#
# where each term means:
#
# - $\text{Market Cap}$: circulating supply $\times$ today's USD price
# - $\text{Realised Cap}$: sum of each coin valued at its last-moved price (the
#   aggregate cost basis)
# - $\text{MVRV} = 1$: the network is at break-even; $\text{MVRV} > 1$: aggregate paper profit
#
# **The MVRV z-score** standardises MVRV against its own recent history. It measures how
# many standard deviations the current MVRV sits above or below its 365-day rolling mean.
# This removes the secular (long-run) upward trend in market cap and asks: is today's gap
# between market value and realised value abnormally large or small by recent standards?
# The rolling window is the point. A fixed-window z-score would be distorted by the
# enormous early-era volatility, so rolling on 365 days keeps the reference period relevant
# to the current cycle.
#
# $$z_t = \frac{\text{MVRV}_t - \mu_{365,t}}{\sigma_{365,t}}$$
#
# where each term means:
#
# - $z_t$: the MVRV z-score at date $t$
# - $\text{MVRV}_t$: the MVRV ratio at date $t$ (from Coin Metrics)
# - $\mu_{365,t}$: the 365-day rolling mean of MVRV ending at date $t$ (uses only
#   past data; genuinely point-in-time)
# - $\sigma_{365,t}$: the 365-day rolling standard deviation of MVRV ending at date $t$
# - Empirical thresholds: $z < -1.5$ has historically been rare (deep bear); $z > 6$
#   has historically coincided with cycle peaks

# %%
# --- SYNTHETIC: MVRV concept on a toy property portfolio (illustrative) -------
rng = np.random.default_rng(7)
n = 300
# "Current price" drifts with a cycle
t = np.arange(n)
cycle = np.sin(2 * np.pi * t / 150) * 30
trend = t * 0.1
noise = rng.normal(0, 5, n).cumsum() * 0.15
market_cap_syn = 100 + trend + cycle + noise
realised_cap_syn = pd.Series(market_cap_syn).ewm(halflife=60).mean().values
mvrv_syn = market_cap_syn / realised_cap_syn

# 365-day rolling z-score (use 100-step window on the short synthetic)
roll_mean = pd.Series(mvrv_syn).rolling(100, min_periods=30).mean()
roll_std  = pd.Series(mvrv_syn).rolling(100, min_periods=30).std()
mvrv_z_syn = (mvrv_syn - roll_mean) / roll_std

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")

axes[0].plot(mvrv_syn, color=PALETTE["blue"], linewidth=1.3, label="MVRV ratio")
axes[0].axhline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=1, label="Break-even (MVRV=1)")
axes[0].fill_between(t, 1, mvrv_syn, where=mvrv_syn >= 1,
                     color=PALETTE["green"], alpha=0.18)
axes[0].fill_between(t, 1, mvrv_syn, where=mvrv_syn < 1,
                     color=PALETTE["red"], alpha=0.22)
axes[0].legend(fontsize=9)
panel(axes[0], "MVRV ratio: above 1 = average holder in profit")

axes[1].plot(mvrv_z_syn, color=PALETTE["teal"], linewidth=1.3, label="MVRV z-score")
for thresh, col, lbl in [(2, PALETTE["amber"], "z=+2 (historically elevated)"),
                          (-2, PALETTE["red"],   "z=-2 (historically depressed)")]:
    axes[1].axhline(thresh, color=col, linestyle=":", linewidth=1.2, label=lbl)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[1].legend(fontsize=9)
panel(axes[1], "MVRV z-score: deviations from rolling mean")

gtitle(fig, "MVRV concept (synthetic data, illustrative)")
save(fig, "07_mvrv_concept.png")
plt.show()

# %% [markdown]
# Top panel: the MVRV oscillates around 1.0 with the synthetic cycle, with green shading
# when holders are in aggregate profit. Bottom panel: the z-score oscillates around zero;
# the orange and red dotted lines at +2 and -2 mark historically extreme readings. On
# synthetic data these are just reference levels; on real Bitcoin data they have
# corresponded to cycle peaks and troughs.

# %%
# --- REAL DATA: MVRV and the z-score for Bitcoin -----------------------------
# MVRV is already in cm as CapMVRVCur (computed by Coin Metrics at UTXO resolution)
# We construct the z-score with a 365-day rolling window.
mvrv = cm["CapMVRVCur"].dropna()
mvrv_roll_mean = mvrv.rolling(365, min_periods=90).mean()
mvrv_roll_std  = mvrv.rolling(365, min_periods=90).std()
cm["MVRVzScore"] = (mvrv - mvrv_roll_mean) / mvrv_roll_std

# Identify historically extreme zones (based on empirical literature thresholds)
MVRV_TOP    = 3.5   # historically near cycle peaks
MVRV_BOTTOM = 1.0   # average cost-basis level: historically accumulated below
Z_TOP       = 6.0   # z-score extreme top (empirical, varies by window)
Z_BOTTOM    = -1.5  # z-score extreme bottom

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, layout="constrained")

# MVRV ratio
axes[0].semilogy(mvrv.index, mvrv.values, color=PALETTE["blue"], linewidth=1.2)
axes[0].axhline(MVRV_TOP,    color=PALETTE["red"],    linestyle=":", linewidth=1.4,
                label=f"MVRV {MVRV_TOP} (historically near peaks)")
axes[0].axhline(1.0,         color=PALETTE["amber"],  linestyle="--", linewidth=1.2,
                label="MVRV 1.0 (break-even / realised price)")
axes[0].legend(fontsize=9); axes[0].set_ylabel("MVRV (log scale)")
panel(axes[0], "BTC MVRV ratio  |  Coin Metrics UTXO-resolution estimate")

# Z-score
zs = cm["MVRVzScore"].dropna()
axes[1].plot(zs.index, zs.values, color=PALETTE["teal"], linewidth=1.0)
axes[1].fill_between(zs.index, zs.values, Z_TOP,
                     where=zs.values >= Z_TOP,
                     color=PALETTE["red"], alpha=0.35, label=f"z ≥ {Z_TOP} (extreme high)")
axes[1].fill_between(zs.index, Z_BOTTOM, zs.values,
                     where=zs.values <= Z_BOTTOM,
                     color=PALETTE["green"], alpha=0.35, label=f"z ≤ {Z_BOTTOM} (extreme low)")
for thresh, col in [(Z_TOP, PALETTE["red"]), (Z_BOTTOM, PALETTE["green"]),
                    (0, PALETTE["grey"])]:
    axes[1].axhline(thresh, color=col, linestyle="--", linewidth=0.9)
axes[1].legend(fontsize=9); axes[1].set_ylabel("Z-score (365-day rolling)")
panel(axes[1], "MVRV z-score  |  365-day rolling standardisation")

gtitle(fig, "Bitcoin MVRV and z-score  |  Source: Coin Metrics community API")
save(fig, "07_mvrv_zscore.png")
plt.show()

# Print current reading
latest = cm[["PriceUSD", "CapMVRVCur", "MVRVzScore"]].dropna().iloc[-1]
print(f"\nLatest reading ({cm.dropna().index[-1].date()}):")
print(f"  Price:      ${latest['PriceUSD']:,.0f}")
print(f"  MVRV:       {latest['CapMVRVCur']:.2f}  (break-even = 1.0; historical peaks ~3-4)")
print(f"  MVRV z:     {latest['MVRVzScore']:.2f}  (extreme low ~ -1.5, extreme high ~ +6)")

# %% [markdown]
# MVRV values above 3.5 have historically occurred near cycle peaks, with Bitcoin at very
# high multiples of aggregate cost basis. Values below 1.0 have historically marked deep
# capitulation troughs, where the average holder is underwater. The z-score adds
# cycle-relative context: a reading above +6 would be extreme even by cycle-peak standards,
# and below -1.5 has historically been rare and brief.
#
# **Failure modes.** MVRV is sensitive to the vendor's UTXO-clustering methodology. Two
# providers can produce meaningfully different MVRV series from the same blockchain if they
# make different decisions about which addresses belong to the same entity (exchange
# wallets, custodians). Lost coins are treated as fully priced at their last-move value
# even though they are permanently inaccessible. The z-score threshold (the specific
# numbers that define "extreme") is calibrated on a short Bitcoin history, so treat it as a
# rough guide, not a precise signal.
#
# > **Key takeaway.** MVRV is the network's aggregate unrealised P&L ratio. The z-score
# > normalises it to the current cycle. Together they answer "how expensive is today,
# > relative to what people actually paid?" rather than "how high is the price?"

# %% [markdown]
# ## 3. NUPL and supply in profit: sentiment zones
#
# **NUPL is Net Unrealised Profit/Loss: the network's aggregate P&L expressed as a fraction
# of market cap.** When NUPL hits 0.75, three-quarters of the network's market cap is
# unrealised profit, historically the most reliable marker of late-cycle excess. When NUPL
# falls below zero, the average holder is underwater. NUPL translates MVRV into a direct
# sentiment read: what fraction of the network's value is currently paper profit or paper
# loss?
#
# **The equations.**
#
# $$\text{NUPL} = \frac{M - R}{M} = 1 - \frac{1}{\text{MVRV}}$$
#
# where each term means:
#
# - $M$: market cap (circulating supply $\times$ current price, USD)
# - $R$: realised cap (aggregate cost basis, USD)
# - $M - R$: the network's total unrealised profit (positive) or loss (negative)
# - $\text{NUPL} = 0$: market price equals aggregate cost basis (break-even)
# - $\text{NUPL} = 1$: all network value is unrealised profit (theoretical extreme)
# - $\text{NUPL} < 0$: average holder is underwater (market cap below aggregate cost basis)
#
# In practice NUPL ranges from roughly $-0.5$ (deep capitulation) to $+0.75$
# (peak euphoria).
#
# **Sentiment zones.** The Bitcoin community names the NUPL ranges by market psychology,
# following Glassnode's published classification. These labels carry no scientific
# precision; they are a communicative shorthand:
#
# - **Capitulation** (NUPL < 0): average holder is underwater
# - **Hope / Fear** (0.0 to 0.25): break-even territory, uncertainty dominates
# - **Optimism / Denial** (0.25 to 0.5): meaningful profit, conflicting narratives
# - **Belief / Thrill** (0.5 to 0.75): strong paper gains, risk of complacency
# - **Euphoria / Greed** (> 0.75): extreme readings historically near peaks
#
# **Supply in profit** is the fraction of circulating coins whose last-move price was below
# today's price: the fraction of UTXOs that would register a gain if sold now. It is a
# complementary read. High (>90%) historically coincides with topping signals; low (<50%)
# historically coincides with accumulation zones.
#
# True supply-in-profit requires per-UTXO pricing, which the free tier does not give us, so
# we build a logistic proxy calibrated to MVRV:
#
# $$\widehat{\text{SiP}} = \frac{1}{1 + e^{-k(\text{MVRV} - c)}}$$
#
# where each term means:
#
# - $\widehat{\text{SiP}}$: estimated fraction of supply in profit (0 to 1)
# - $\text{MVRV}$: the MVRV ratio (available from Coin Metrics free tier)
# - $c = 1.2$: the inflection point; an MVRV of 1.2 maps to 50% of supply in profit.
#   We calibrate it so that when MVRV is slightly above break-even, roughly half the
#   supply is in profit -- a reasonable prior given the distribution of UTXOs
# - $k = 2.0$: the steepness parameter. It controls how quickly the proxy moves from
#   near-zero to near-one as MVRV rises; a value of 2 gives a smooth transition over
#   roughly one MVRV unit either side of the inflection
# - This is a deliberate approximation, not a structural model; treat it as directionally
#   correct, not precise

# %%
# --- SYNTHETIC: NUPL zones on a toy cycle (illustrative) ---------------------
rng = np.random.default_rng(99)
n = 400
t = np.arange(n)
cycle_syn = np.sin(2 * np.pi * t / 200) * 0.35
trend_syn = np.exp(-t / 800) * 0.1     # small secular trend for realism
noise_syn = rng.normal(0, 0.03, n)
nupl_syn = np.clip(cycle_syn + trend_syn + noise_syn, -0.6, 0.9)

zone_colours = {
    "Capitulation (NUPL<0)":        (PALETTE["red"],   (-0.6, 0.0)),
    "Hope / Fear (0 – 0.25)":         (PALETTE["amber"], (0.0, 0.25)),
    "Optimism (0.25 – 0.50)":         (PALETTE["teal"],  (0.25, 0.50)),
    "Belief (0.50 – 0.75)":           (PALETTE["green"], (0.50, 0.75)),
    "Euphoria (>0.75)":               (PALETTE["blue"],  (0.75, 1.0)),
}

fig, ax = plt.subplots(figsize=(12, 4.5))
for label, (col, (lo, hi)) in zone_colours.items():
    ax.fill_between(t, lo, hi, color=col, alpha=0.15, label=label)
ax.plot(nupl_syn, color=PALETTE["ink"], linewidth=1.3)
ax.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.9)
ax.set_ylim(-0.7, 1.0)
ax.legend(fontsize=8.5, ncol=3)
titled(ax, "NUPL sentiment zones (synthetic data, illustrative)",
       "Each coloured band is a named psychological regime")
save(fig, "07_nupl_concept.png")
plt.show()

# %% [markdown]
# A line deep in red (Capitulation) signals stress; in green or blue (Belief, Euphoria) it
# signals complacency. The chart does not trigger a buy or sell -- it reports the network's
# aggregate psychology. A single oscillating line moves through the five coloured zones,
# whose boundaries are the named thresholds, not precise signals.

# %%
# --- REAL DATA: NUPL and supply in profit for Bitcoin ------------------------
# NUPL = 1 - 1/MVRV = (market cap - realised cap) / market cap
cm["NUPL"] = 1.0 - 1.0 / cm["CapMVRVCur"]

# Supply in profit: approximate via MVRV relationship.
# True supply-in-profit requires per-UTXO pricing (not available free at full resolution).
# We use a recognised community approximation:
#   supply_in_profit_pct ~ MVRV / (MVRV + some_constant)
# Better approach: use the CM free API for "AdrBalCnt" as an adoption proxy.
# For the valuation-board context we focus on NUPL and note the limitation.
# We do build a simple proxy for illustrative purposes.

# A rough UTXO-in-profit proxy: fraction of coins last moved below current price,
# estimated as a logistic transformation of MVRV (widely used, clearly a proxy).
cm["SplyInProfit_proxy"] = 1.0 / (1.0 + np.exp(-2.0 * (cm["CapMVRVCur"] - 1.2)))

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, layout="constrained")

# NUPL with zone shading
ax = axes[0]
for lo, hi, col, lbl in [
    (-1.0, 0.0,  PALETTE["red"],   "Capitulation"),
    (0.0,  0.25, PALETTE["amber"], "Hope / Fear"),
    (0.25, 0.50, PALETTE["teal"],  "Optimism"),
    (0.50, 0.75, PALETTE["green"], "Belief"),
    (0.75, 1.0,  PALETTE["blue"],  "Euphoria"),
]:
    ax.fill_between(cm.index, lo, hi, color=col, alpha=0.12, label=lbl)
nupl_clean = cm["NUPL"].dropna()
ax.plot(nupl_clean.index, nupl_clean.values, color=PALETTE["ink"], linewidth=1.1)
ax.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
ax.set_ylim(-0.6, 0.9); ax.set_ylabel("NUPL")
ax.legend(fontsize=8.5, ncol=5)
panel(ax, "BTC NUPL with sentiment zones  |  derived from Coin Metrics MVRV")

# Supply in profit proxy
ax2 = axes[1]
sip = cm["SplyInProfit_proxy"].dropna()
ax2.plot(sip.index, sip.values * 100, color=PALETTE["teal"], linewidth=1.1,
         label="Supply in profit (proxy, %)")
ax2.axhline(90, color=PALETTE["red"],   linestyle=":", linewidth=1.2,
            label=">90% (historically near peaks)")
ax2.axhline(50, color=PALETTE["green"], linestyle=":", linewidth=1.2,
            label="<50% (historically near troughs)")
ax2.set_ylabel("Approx % supply in profit")
ax2.legend(fontsize=9)
panel(ax2, "Approximate supply in profit  |  logistic proxy from MVRV (not UTXO-level)")

gtitle(fig, "Bitcoin NUPL and supply in profit  |  Source: Coin Metrics; proxy approximation noted")
save(fig, "07_nupl_supply_profit.png")
plt.show()

latest_nupl = cm["NUPL"].dropna().iloc[-1]
nupl_zone = (
    "Capitulation"  if latest_nupl < 0     else
    "Hope / Fear"     if latest_nupl < 0.25  else
    "Optimism"        if latest_nupl < 0.50  else
    "Belief"          if latest_nupl < 0.75  else
    "Euphoria"
)
print(f"\nLatest NUPL: {latest_nupl:.3f}  ->  Zone: {nupl_zone}")

# %% [markdown]
# Zone transitions are more informative than point readings. Moving from Capitulation into
# Hope/Fear is historically a constructive signal; moving from Belief into Euphoria is
# historically a caution. NUPL below 0 (Capitulation zone) has historically been a rare,
# brief condition corresponding to deep bear-market bottoms; NUPL above 0.75 (Euphoria) has
# historically overlapped with cycle peaks.
#
# **Limitations.** The supply-in-profit estimate here is a proxy derived from MVRV, not a
# true per-UTXO calculation. The true series (from Glassnode, Coin Metrics Pro, or your own
# UTXO indexer) gives a more nuanced read, particularly when MVRV and supply-in-profit
# diverge -- which happens when a small number of very large UTXOs dominate the market cap.
#
# > **Key takeaway.** NUPL translates the MVRV ratio into aggregate market psychology.
# > The named zones are communicative shorthand, not hard thresholds. What matters is
# > the direction and pace of zone transitions, not the precise level.

# %% [markdown]
# ## 4. Miner economics: the Puell Multiple, Miner Position Index and capitulation
#
# **Miners are the only natural, forced sellers on the Bitcoin network.** Unlike any other
# participant, they must sell some portion of their mining revenue to cover operating
# costs: electricity, hardware amortisation, staff. This structural selling pressure makes
# miner behaviour a distinctive signal. When revenue collapses, the weakest miners go
# under; the survivors buy the equipment of the failed and come back stronger. Miner
# capitulation therefore works as a cycle filter.
#
# **The Puell Multiple** measures today's daily issuance revenue (the USD value of newly
# mined coins) relative to its 365-day moving average. Below 0.5, miners earn far below
# trend -- a stress condition historically associated with the late-bear accumulation zone.
# Above 4.0, miners are flush -- historically near cycle tops, because issuance revenue is
# high when prices are high. The Multiple oscillates around 1.0 as the benchmark.
#
# **The equations.**
#
# $$\text{Puell Multiple}_t = \frac{I_t}{\overline{I}_{365,t}}$$
#
# where each term means:
#
# - $I_t$: daily miner issuance revenue in USD on date $t$ (= new BTC mined $\times$
#   BTC price; available as `IssTotUSD` in Coin Metrics)
# - $\overline{I}_{365,t}$: 365-day rolling mean of daily issuance revenue ending at
#   date $t$ (the long-run benchmark that captures the trend)
# - $\text{Puell} = 1$: miners are earning at their long-run average rate
# - $\text{Puell} > 4$: miners earning far above trend; historically near cycle tops
#   (high prices inflate issuance USD even though BTC issuance is fixed in native units)
# - $\text{Puell} < 0.5$: miner stress; historically near cycle troughs and post-
#   halving compression periods
#
# **The Miner Position Index (MPI)** measures the ratio of miner outflows (coins moving from
# known miner wallets) to the 365-day moving average of those outflows. High MPI means
# miners are sending unusually large amounts to exchanges, a potential distribution signal;
# negative or low MPI means miners are holding, an accumulation signal.

# %%
# --- SYNTHETIC: the wheat farmer analogy (illustrative) ----------------------
rng = np.random.default_rng(3)
n = 365
days = np.arange(n)
# Simulated daily revenue (like IssTotUSD): cycles around a mean
harvest_rev = 1000 + 400 * np.sin(2 * np.pi * days / 365 * 1.5) + rng.normal(0, 80, n)
harvest_rev = np.maximum(harvest_rev, 100)
roll_ma = pd.Series(harvest_rev).rolling(90, min_periods=30).mean().values
puell_syn = harvest_rev / roll_ma

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
axes[0].plot(harvest_rev, color=PALETTE["blue"], linewidth=1.2, label="Daily revenue")
axes[0].plot(roll_ma, color=PALETTE["amber"], linewidth=1.4, linestyle="--",
             label="90-day MA (benchmark)")
axes[0].legend(fontsize=9)
panel(axes[0], "Daily miner revenue vs the benchmark (synthetic, illustrative)")

axes[1].plot(puell_syn, color=PALETTE["teal"], linewidth=1.2, label="Puell Multiple (proxy)")
axes[1].axhline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=0.9)
axes[1].axhline(4.0, color=PALETTE["red"],  linestyle=":", linewidth=1.2,
                label=">4 historically elevated (distribution signal)")
axes[1].axhline(0.5, color=PALETTE["green"], linestyle=":", linewidth=1.2,
                label="<0.5 historically depressed (capitulation signal)")
axes[1].legend(fontsize=9)
panel(axes[1], "Puell Multiple: daily revenue / 365d MA")

gtitle(fig, "Miner revenue and the Puell Multiple (synthetic data, illustrative)")
save(fig, "07_puell_concept.png")
plt.show()

# %% [markdown]
# The Puell Multiple oscillates around 1.0. The dotted lines at 0.5 and 4.0 are the
# capitulation and distribution thresholds cited most in the literature. Above the 4.0 line
# is historically rare and precedes distribution; below the 0.5 line has historically
# occurred near cycle bottoms.

# %%
# --- REAL DATA: Puell Multiple for Bitcoin -----------------------------------
# Coin Metrics gives us IssTotUSD (daily USD value of new issuance)
puell_raw = cm["IssTotUSD"].dropna()
puell_ma  = puell_raw.rolling(365, min_periods=90).mean()
cm["PuellMultiple"] = puell_raw / puell_ma

# Miner Position Index: FlowInExNtv (coins flowing INTO exchanges) as proxy for miner sell
# Real MPI needs miner-wallet flow data; exchange inflows are a reasonable proxy available free.
# We use the ratio of net exchange inflows to its 365-day MA.
net_ex_flow = (cm["FlowInExNtv"] - cm["FlowOutExNtv"]).dropna()
net_ex_ma   = net_ex_flow.rolling(365, min_periods=90).mean()
# MPI proxy: z-score of exchange inflows relative to rolling mean (directional version)
cm["MPI_proxy"] = (net_ex_flow - net_ex_ma) / net_ex_flow.rolling(365, min_periods=90).std()

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")

# Daily issuance revenue
ax = axes[0]
ax.plot(cm.index, cm["IssTotUSD"] / 1e6, color=PALETTE["blue"],
        linewidth=1.1, label="Daily issuance USD (M)")
ax.plot(cm.index, puell_ma / 1e6, color=PALETTE["amber"],
        linewidth=1.6, linestyle="--", label="365d MA")
ax.set_ylabel("USD millions"); ax.legend(fontsize=9)
panel(ax, "Daily miner issuance revenue  |  Note: steps at halvings")

# Puell Multiple
ax = axes[1]
pm = cm["PuellMultiple"].dropna()
ax.plot(pm.index, pm.values, color=PALETTE["teal"], linewidth=1.1, label="Puell Multiple")
ax.fill_between(pm.index, pm.values, 4.0, where=pm.values >= 4.0,
                color=PALETTE["red"], alpha=0.35, label="Elevated (>4.0)")
ax.fill_between(pm.index, 0.5, pm.values, where=pm.values <= 0.5,
                color=PALETTE["green"], alpha=0.35, label="Depressed (<0.5)")
ax.axhline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
ax.axhline(4.0, color=PALETTE["red"],  linestyle=":", linewidth=1.0)
ax.axhline(0.5, color=PALETTE["green"], linestyle=":", linewidth=1.0)
ax.set_ylabel("Puell Multiple"); ax.legend(fontsize=9)
panel(ax, "Puell Multiple: daily issuance USD / 365d MA")

# MPI proxy
ax = axes[2]
mpi = cm["MPI_proxy"].dropna()
ax.bar(mpi.index, mpi.values.clip(-4, 4),
       color=[PALETTE["red"] if v > 0 else PALETTE["green"] for v in mpi.values],
       width=1, alpha=0.65, label="Net exchange flow z-score (MPI proxy)")
ax.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
ax.set_ylabel("Z-score"); ax.legend(fontsize=9)
panel(ax, "Exchange net inflow z-score  |  Proxy for Miner Position Index (direction only)")

gtitle(fig, "Bitcoin miner economics  |  Source: Coin Metrics community API")
save(fig, "07_miner_economics.png")
plt.show()

latest_pm = cm["PuellMultiple"].dropna().iloc[-1]
pm_read = ("Elevated (distribution risk)" if latest_pm > 4.0 else
           "Depressed (capitulation zone)" if latest_pm < 0.5 else
           "Neutral / transitional")
print(f"\nLatest Puell Multiple: {latest_pm:.2f}  ->  {pm_read}")

# %% [markdown]
# **The signal is the recovery from the halving drop, not the drop itself.** The Puell
# Multiple shows clear step-downs at each Bitcoin halving (the vertical discontinuities in
# issuance revenue). A halving mechanically halves daily USD issuance at a fixed BTC price,
# so the Multiple drops sharply every four years. That is the scheduled supply schedule,
# not a market signal. Miners who survive a post-halving compression and rebuild revenue
# toward trend are the structurally strong operators.
#
# Readings below 0.5 have been historically brief and have marked the final phases of miner
# capitulation. Above 4.0 has historically occurred during price peaks, when issuance
# revenue is at its cycle-relative maximum.
#
# **Limitation on the MPI proxy.** The Miner Position Index in its proper form requires
# miner-wallet flow data (wallets associated with coinbase transaction recipients), which
# specialist providers offer but the Coin Metrics community free tier does not. The exchange
# net-inflow proxy used here captures the same directional signal but is broader: it
# includes all large senders, not just miners. Treat it as a directional indicator, not a
# precise miner-flow read.
#
# > **Key takeaway.** Miners are the network's forced sellers. The Puell Multiple
# > measures the stress or ease of that selling pressure. Below 0.5: miner stress,
# > historically the late-bear accumulation zone. Above 4: miner flush, historically
# > near market tops.

# %% [markdown]
# ## 4b. Hash Ribbon: the miner commitment signal
#
# **The hash ribbon turns two hash-rate moving averages into a binary signal: when the
# 30-day MA falls below the 60-day, miners are pulling capacity offline.** When it crosses
# back above, the weakest operators have been shaken out and the survivors are recommitting
# -- historically a constructive signal that has preceded price troughs or early-recovery
# phases.
#
# **The equations.**
#
# $$\text{HR}_{30,t} = \frac{1}{30} \sum_{\tau=t-29}^{t} \text{HashRate}_\tau$$
#
# $$\text{HR}_{60,t} = \frac{1}{60} \sum_{\tau=t-59}^{t} \text{HashRate}_\tau$$
#
# $$\text{Hash Ribbon signal}_t =
# \begin{cases}
# \text{Miner capitulation} & \text{if } \text{HR}_{30,t} < \text{HR}_{60,t} \\
# \text{Miner recovery} & \text{if } \text{HR}_{30,t} \geq \text{HR}_{60,t}
# \end{cases}$$
#
# where each term means:
#
# - $\text{HashRate}_\tau$: total network hash rate on day $\tau$ (terahashes per second,
#   available as `HashRate` in Coin Metrics free tier)
# - $\text{HR}_{30}$: the 30-day simple moving average of hash rate (short-term trend)
# - $\text{HR}_{60}$: the 60-day simple moving average of hash rate (medium-term baseline)
# - When $\text{HR}_{30} < \text{HR}_{60}$: short-term hash rate is below its medium
#   baseline -- miners are shutting down unprofitable rigs; the ribbon is "compressed"
# - When $\text{HR}_{30}$ crosses back above $\text{HR}_{60}$: miners have survived the
#   compression and are reconnecting -- the ribbon "expands"; historically a buy signal
# - The buy signal is strongest when it follows a Puell Multiple low (< 0.5) -- two
#   miner distress signals confirming each other

# %%
# --- REAL DATA: Hash Ribbon for Bitcoin (hash rate from Coin Metrics free tier) --
# HashRate is already fetched in cm. Compute 30d and 60d moving averages.
hr = cm["HashRate"].dropna()
hr_30 = hr.rolling(30, min_periods=15).mean()
hr_60 = hr.rolling(60, min_periods=30).mean()

# "Capitulation" flag: 30d MA below 60d MA
capitulation_flag = (hr_30 < hr_60)

# "Buy" signal: the day the 30d MA crosses back ABOVE the 60d MA
# (use shift(1) to detect the crossing day)
cross_up = (hr_30 >= hr_60) & (hr_30.shift(1) < hr_60.shift(1))
buy_dates = cross_up[cross_up].index

fig, axes_hr = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")

# Panel 1: Hash rate and its two MAs
ax = axes_hr[0]
ax.plot(hr.index, hr.values / 1e6, color=PALETTE["grey"], linewidth=0.7, alpha=0.5,
        label="Hash rate (daily)")
ax.plot(hr_30.index, hr_30.values / 1e6, color=PALETTE["blue"], linewidth=1.4,
        label="30d MA (short-term)")
ax.plot(hr_60.index, hr_60.values / 1e6, color=PALETTE["amber"], linewidth=1.4,
        label="60d MA (medium-term)")
# Shade capitulation period
ax.fill_between(hr.index, 0, hr.values.max() / 1e6,
                where=capitulation_flag.reindex(hr.index, fill_value=False),
                color=PALETTE["red"], alpha=0.10, label="Capitulation (30d < 60d)")
ax.set_ylabel("Hash rate (EH/s)")
ax.legend(fontsize=9)
panel(ax, "Bitcoin hash rate with 30/60d MAs  |  Source: Coin Metrics community API")

# Panel 2: The ribbon itself (spread between 30d and 60d)
ax = axes_hr[1]
ribbon_spread = (hr_30 - hr_60) / hr_60 * 100  # % spread
ax.plot(ribbon_spread.index, ribbon_spread.values, color=PALETTE["teal"], linewidth=1.1,
        label="Ribbon spread: (HR30 - HR60) / HR60 (%)")
ax.fill_between(ribbon_spread.index, ribbon_spread.values, 0,
                where=ribbon_spread.values < 0,
                color=PALETTE["red"], alpha=0.30, label="Capitulation (ribbon negative)")
ax.fill_between(ribbon_spread.index, ribbon_spread.values, 0,
                where=ribbon_spread.values >= 0,
                color=PALETTE["green"], alpha=0.12, label="Recovery (ribbon positive)")
ax.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.9)
for bd in buy_dates:
    ax.axvline(bd, color=PALETTE["green"], linewidth=1.0, alpha=0.6)
ax.set_ylabel("Ribbon spread (%)")
ax.legend(fontsize=9)
panel(ax, "Hash Ribbon spread  |  Green verticals = 30d crosses above 60d (recovery signal)")

# Panel 3: Price context
ax = axes_hr[2]
ax.semilogy(cm.index, cm["PriceUSD"], color=PALETTE["blue"], linewidth=1.2)
for bd in buy_dates:
    ax.axvline(bd, color=PALETTE["green"], linewidth=1.0, alpha=0.6)
ax.fill_between(cm.index, cm["PriceUSD"].min() * 0.8, cm["PriceUSD"].max() * 1.2,
                where=capitulation_flag.reindex(cm.index, fill_value=False),
                color=PALETTE["red"], alpha=0.07)
ax.set_ylabel("BTC price (log, USD)")
panel(ax, "Price context  |  Red shading = capitulation; green verticals = ribbon recovery")

gtitle(fig, "Bitcoin Hash Ribbon  |  Source: Coin Metrics community API")
save(fig, "07_hash_ribbon.png")
plt.show()

latest_hr30 = hr_30.iloc[-1]
latest_hr60 = hr_60.iloc[-1]
hr_state = "CAPITULATION (30d < 60d)" if latest_hr30 < latest_hr60 else "RECOVERY (30d >= 60d)"
print(f"\nHash Ribbon current state: {hr_state}")
print(f"  HR 30d MA: {latest_hr30/1e6:.1f} EH/s")
print(f"  HR 60d MA: {latest_hr60/1e6:.1f} EH/s")
print(f"  Spread: {(latest_hr30 - latest_hr60)/latest_hr60*100:.1f}%")
n_buy = cross_up.sum()
print(f"\n  Historical recovery crossings (buy signals): {n_buy}")

# %% [markdown]
# Capitulation periods (red shading) appear when the 30-day hash rate average falls below
# the 60-day average. This happens when large numbers of miners switch off unprofitable
# rigs, typically following a sharp price drop or a halving compression. The recovery
# crossing (30d back above 60d) has historically coincided with price troughs or
# early-recovery phases, because miners only reconnect unprofitable machines once conditions
# have improved enough to make switching back on worthwhile.
#
# The hash ribbon complements the Puell Multiple. Puell measures the revenue side of miner
# stress (USD earnings versus trend); the hash ribbon measures the commitment side (whether
# miners are adding or removing capacity). A Puell Multiple below 0.5 coinciding with a hash
# ribbon in capitulation is a double miner-distress signal historically associated with the
# deepest bear-market troughs.
#
# > **Key takeaway.** The hash ribbon is a binary signal derived entirely from the hash
# > rate moving averages that Coin Metrics provides for free. When the ribbon moves from
# > capitulation to recovery, the weakest miners have been shaken out and the survivors
# > are recommitting. Combined with a low Puell Multiple, it is the most actionable miner
# > signal available from free-tier data.

# %% [markdown]
# ## 5. HODL waves, balance cohorts and liquid versus illiquid supply
#
# **HODL waves show which coins have not moved in how long -- a geological cross-section of
# the supply, where the oldest strata are the deepest.** The base of the stacked area chart
# is coins dormant for more than five years; the topmost band is coins that moved in the
# last 24 hours. Thick old bands mean long-term holders are not moving; a thin top layer
# means recent price action is driven by active traders, not long-term holders.
#
# **Balance cohorts** slice the supply differently: by the balance size of the wallet
# rather than by time of last move. The labels are: shrimp (<1 BTC), crab (1-10 BTC), fish
# (10-100 BTC), dolphin (100-1,000 BTC), whale (1,000-10,000 BTC), mega-whale (>10,000 BTC).
# Shifts in whale balance relative to retail balance are a wealth-transfer signal: whale
# accumulation during price drops, with retail selling, is structurally bullish; the reverse
# is structurally bearish. True cohort data requires address-clustering at per-wallet
# resolution (Glassnode, Coin Metrics Pro, or Dune). We demonstrate the concept on synthetic
# data below, clearly labelled illustrative, and note the free-tier limitation.
#
# **Liquid versus illiquid supply** approximates which coins are likely to be sold and which
# are likely to stay dormant. Illiquid supply is coins in wallets that have historically
# spent very little (long-term holders, lost coins); liquid supply is coins that move more
# frequently (traders, exchanges). When illiquid supply rises as price falls, long-term
# holders are absorbing coins from weaker hands -- a classic accumulation signal.

# %%
# --- SYNTHETIC: HODL wave strata on a toy history (illustrative) -------------
rng = np.random.default_rng(17)
n_months = 60
months = pd.date_range("2019-01-01", periods=n_months, freq="ME")

# Synthetic band fractions: older bands are stable, younger bands fluctuate
np.random.seed(17)
bands = {
    ">5yr":     0.22 + rng.normal(0, 0.01, n_months),
    "2-5yr":    0.18 + 0.03 * np.sin(np.arange(n_months) * 0.2) + rng.normal(0, 0.01, n_months),
    "1-2yr":    0.15 + 0.04 * np.sin(np.arange(n_months) * 0.3 + 1) + rng.normal(0, 0.01, n_months),
    "6-12m":    0.12 + 0.05 * np.sin(np.arange(n_months) * 0.4 + 2) + rng.normal(0, 0.02, n_months),
    "3-6m":     0.10 + 0.04 * np.sin(np.arange(n_months) * 0.5 + 3) + rng.normal(0, 0.02, n_months),
    "1-3m":     0.10 + 0.04 * np.sin(np.arange(n_months) * 0.6 + 4) + rng.normal(0, 0.02, n_months),
    "<1m":      0.13 + 0.05 * np.sin(np.arange(n_months) * 0.7 + 5) + rng.normal(0, 0.02, n_months),
}
# Normalise to sum to 1
df_bands = pd.DataFrame(bands, index=months)
df_bands = df_bands.clip(lower=0.01)
df_bands = df_bands.div(df_bands.sum(axis=1), axis=0)

band_colours = [PALETTE["ink"], PALETTE["blue"], PALETTE["teal"],
                PALETTE["green"], PALETTE["amber"], PALETTE["red"], PALETTE["grey"]]

fig, ax = plt.subplots(figsize=(12, 4.5))
bottom = np.zeros(n_months)
for (band, vals), col in zip(df_bands.items(), band_colours):
    ax.fill_between(months, bottom, bottom + vals.values, alpha=0.8,
                    color=col, label=band)
    bottom += vals.values
ax.set_ylim(0, 1); ax.set_ylabel("Fraction of supply")
ax.legend(fontsize=8.5, ncol=7, loc="upper left")
titled(ax, "HODL waves: supply by age of last move (synthetic data, illustrative)",
       "Thick old strata = long-term holders holding; thin top = active turnover")
save(fig, "07_hodl_waves_concept.png")
plt.show()

# %% [markdown]
# The stacked area always sums to 100%. Each stratum is a cohort of coins defined by how
# long ago they last moved. The width of the bottom strata reflects coins in "deep sleep"
# (not moved for years); the width of the upper strata reflects active trading volume. When
# old strata thicken (coins age), it generally means the market is accumulating, not
# distributing.

# %%
# --- SYNTHETIC: balance cohort demonstration (illustrative) ------------------
# True balance cohorts require per-wallet address clustering (Glassnode / Coin Metrics Pro).
# We demonstrate the concept on synthetic data showing how whale vs retail holding shifts
# during bull and bear phases.  All numbers here are illustrative.
rng_coh = np.random.default_rng(55)
n_months_coh = 72
months_coh = pd.date_range("2018-01-01", periods=n_months_coh, freq="ME")

# Simulate a bull-bear-bull cycle with shifting cohort balances
t_coh = np.arange(n_months_coh)
# Price proxy: two cycles
price_coh = 100 + 80 * np.sin(2 * np.pi * t_coh / 36) + 20 * rng_coh.normal(0, 1, n_months_coh)
price_coh = np.maximum(price_coh, 20)

# Synthetic supply held per cohort (millions of coins; always sum to ~19)
# Whales: accumulate in bear, distribute in bull
whale_pct    = 0.30 - 0.08 * np.sin(2 * np.pi * t_coh / 36) + rng_coh.normal(0, 0.01, n_months_coh)
# Shrimp/crab: accumulate retail in bull, sell in bear
retail_pct   = 0.25 + 0.06 * np.sin(2 * np.pi * t_coh / 36) + rng_coh.normal(0, 0.01, n_months_coh)
# Exchange (liquid)
exchange_pct = 0.15 + 0.04 * np.sin(2 * np.pi * t_coh / 36 + 0.5) + rng_coh.normal(0, 0.01, n_months_coh)
# Medium cohorts: remainder
medium_pct   = 1 - whale_pct - retail_pct - exchange_pct
# Clip and renormalise
df_coh = pd.DataFrame({
    "Whale (>1k BTC)": whale_pct,
    "Medium (10-1k BTC)": medium_pct.clip(0.05),
    "Retail (<10 BTC)": retail_pct,
    "Exchange (liquid)": exchange_pct,
}, index=months_coh).clip(lower=0.02)
df_coh = df_coh.div(df_coh.sum(axis=1), axis=0)

coh_colours = [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"], PALETTE["red"]]
fig, axes_coh = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

# Stacked cohort chart
bottom_coh = np.zeros(n_months_coh)
for (col_name, vals), col_c in zip(df_coh.items(), coh_colours):
    axes_coh[0].fill_between(months_coh, bottom_coh, bottom_coh + vals.values * 100,
                              alpha=0.75, color=col_c, label=col_name)
    bottom_coh += vals.values
axes_coh[0].set_ylim(0, 100)
axes_coh[0].set_ylabel("% of supply")
axes_coh[0].legend(fontsize=9, ncol=4)
panel(axes_coh[0], "Balance cohorts: supply fraction by wallet size (synthetic, illustrative)")

# Price context
axes_coh[1].plot(months_coh, price_coh, color=PALETTE["ink"], linewidth=1.4)
axes_coh[1].set_ylabel("Price (synthetic USD)")
panel(axes_coh[1], "Price context: whale accumulation happens during troughs")

gtitle(fig, "Balance cohort concept (synthetic data, illustrative)  |  Free tier does not provide this directly")
save(fig, "07_balance_cohorts_concept.png")
plt.show()

# %% [markdown]
# In the synthetic example, the whale cohort (blue) thickens during price troughs and thins
# during peaks: whales accumulate when retail is selling. The retail cohort (amber) does the
# opposite. The exchange supply (red) rises with price, reflecting coins moved to sell
# venues. This is the textbook cohort dynamic; real data from Glassnode or Coin Metrics Pro
# shows the same pattern with actual wallet clusters.
#
# > **Note on free-tier limitation.** Computing real balance cohorts requires knowing the
# > balance of every wallet at every point in time, which requires a full UTXO indexer and
# > entity-clustering algorithm. The Coin Metrics community free tier does not provide this.
# > The synthetic illustration above demonstrates the analytical concept; for real cohort
# > data use Glassnode, Coin Metrics Pro, or a self-hosted Bitcoin node with a Dune/BigQuery
# > export.

# %%
# --- REAL DATA: HODL wave proxy from Coin Metrics free tier ------------------
# Full HODL waves require per-UTXO age resolution (Glassnode, Coin Metrics Pro).
# With the free tier we build a two-band proxy:
#   - Long-term holder supply proxy: SplyCur minus exchange supply (SplyExNtv)
#   - Short-term / liquid supply proxy: SplyExNtv (coins on exchanges)
# This is the coarsest possible HODL wave, but the principle is identical.
cm_h = cm[["SplyCur", "SplyExNtv", "PriceUSD", "CapMVRVCur"]].dropna()

# Two-band supply breakdown
liquid_supply   = cm_h["SplyExNtv"]                  # exchange supply (liquid)
illiquid_supply = cm_h["SplyCur"] - liquid_supply    # everything else (illiquid proxy)
illiquid_frac   = illiquid_supply / cm_h["SplyCur"]
liquid_frac     = liquid_supply / cm_h["SplyCur"]

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")

# Stacked supply bands
ax = axes[0]
ax.fill_between(cm_h.index, 0, illiquid_frac * 100,
                color=PALETTE["blue"], alpha=0.6, label="Illiquid / non-exchange (proxy)")
ax.fill_between(cm_h.index, illiquid_frac * 100, 100,
                color=PALETTE["red"], alpha=0.6, label="Exchange supply (liquid proxy)")
ax.set_ylabel("% of circulating supply")
ax.legend(fontsize=9)
panel(ax, "Liquid vs illiquid supply proxy  |  Exchange vs non-exchange coins")

# Illiquid fraction absolute
ax = axes[1]
ax.plot(cm_h.index, illiquid_supply / 1e6, color=PALETTE["blue"],
        linewidth=1.2, label="Illiquid supply (M BTC)")
ax.plot(cm_h.index, liquid_supply / 1e6, color=PALETTE["red"],
        linewidth=1.2, label="Exchange supply (M BTC)")
ax.set_ylabel("BTC millions"); ax.legend(fontsize=9)
panel(ax, "Absolute supply split  |  Exchange supply trending matters for supply shock reads")

# Price overlay for context
ax = axes[2]
ax.semilogy(cm_h.index, cm_h["PriceUSD"], color=PALETTE["amber"],
             linewidth=1.3, label="BTC price (right context)")
ax2_r = ax.twinx()
ax2_r.plot(cm_h.index, illiquid_frac * 100, color=PALETTE["blue"],
           linewidth=1.1, alpha=0.5, label="Illiquid % (left context)")
ax2_r.set_ylabel("Illiquid %", fontsize=10)
ax.set_ylabel("Price USD (log)"); ax.legend(loc="upper left", fontsize=9)
ax2_r.legend(loc="lower right", fontsize=9)
panel(ax, "Price vs illiquid supply fraction  |  Rising illiquid + falling price = accumulation")

gtitle(fig, "Bitcoin supply structure  |  Source: Coin Metrics community API (coarse two-band proxy)")
save(fig, "07_hodl_waves_real.png")
plt.show()

# Reconciliation check: do the bands sum to circulating supply?
diff_check = (illiquid_supply + liquid_supply - cm_h["SplyCur"]).abs().max()
print(f"\nBand sum-to-total check: max absolute discrepancy = {diff_check:.6f} BTC")
print("(should be zero or floating-point noise; a large value signals a data inconsistency)")

latest_illiq = illiquid_frac.iloc[-1] * 100
latest_liq   = liquid_frac.iloc[-1] * 100
print(f"\nLatest illiquid proxy: {latest_illiq:.1f}% of supply")
print(f"Latest liquid proxy:   {latest_liq:.1f}% of supply")

# %% [markdown]
# The reconciliation check at the end is a direct application of Module 1's sum-to-100
# discipline for HODL-wave bands: if liquid + illiquid does not equal total circulating
# supply, there is a data inconsistency. On real data the deviation is exactly zero (the two
# are derived from each other), confirming internal consistency.
#
# For the two-band proxy: a rising illiquid fraction alongside falling or flat prices is a
# classic accumulation signal (long-term holders absorbing supply from exchanges). A falling
# illiquid fraction (exchange supply rising) at elevated prices is a distribution signal
# (long-term holders moving coins toward sell venues). The direction of change matters more
# than the level.
#
# **Limitation.** This two-band split (exchange vs non-exchange) is the coarsest possible
# proxy for a proper HODL-wave analysis. True HODL waves require per-UTXO age data at daily
# resolution (available from Glassnode and Coin Metrics Pro). The proxy captures the trend
# correctly but misses the rich age-band stratigraphy that makes full HODL waves a powerful
# tool. The module spec notes the path: build it from first principles on a sampled window
# via Dune or BigQuery, then at full history via Coin Metrics Pro, with the two reconciled
# as a Module 1 data-quality case.
#
# > **Key takeaway.** Rising illiquid supply during price weakness is the quantitative
# > expression of "patient capital absorbing supply". Falling illiquid supply during
# > price strength is distribution. The direction of the trend matters; the level is
# > context.

# %% [markdown]
# ## 5b. Short-term holder vs long-term holder cost basis
#
# **The STH/LTH split is the most actionable refinement of realised price.** When Bitcoin
# falls below the short-term holder (STH) cost basis, recent buyers are underwater on
# average -- and historically they sell. Coins moved within the last 155 days are held by
# price-sensitive participants; coins unmoved for longer are held by conviction capital. The
# 155-day boundary codifies an empirical cliff: beyond it, coins overwhelmingly belong to
# participants who are not price-driven.
#
# **The equations.**
#
# $$\text{STH Realised Price} = \frac{\sum_{i \in \text{STH}} q_i \cdot p_i}{\sum_{i \in \text{STH}} q_i}$$
#
# $$\text{LTH Realised Price} = \frac{\sum_{i \in \text{LTH}} q_i \cdot p_i}{\sum_{i \in \text{LTH}} q_i}$$
#
# where each term means:
#
# - $i$ indexes UTXOs; $q_i$ is the BTC quantity; $p_i$ is the USD price when UTXO $i$
#   last moved
# - STH UTXOs: last moved fewer than 155 days ago (the empirical cutoff used by Glassnode
#   and Coin Metrics, derived from on-chain spending behaviour studies)
# - LTH UTXOs: last moved 155 or more days ago (conviction capital; rarely responds to
#   short-term price moves)
# - When market price falls below $\text{STH Realised Price}$: short-term holders are
#   underwater on average; historically triggers a capitulation flush as they sell at a loss
# - When market price falls below $\text{LTH Realised Price}$: an extreme condition; long-
#   term holders are underwater; historically the deepest bear-market trough
#
# **Why 155 days?** Academic studies of UTXO spending patterns show that the probability of
# a coin being spent falls sharply after roughly 5 months of dormancy. Beyond this
# threshold, coins overwhelmingly belong to participants who are not price-driven -- they
# are "HODLers" by revealed preference. The 155-day boundary codifies this empirical cliff.
#
# > **Free-tier note.** Per-UTXO age data for the STH/LTH split is not available on the
# > Coin Metrics community free tier. The synthetic demonstration below illustrates the
# > concept precisely. For real STH/LTH realised price data use Glassnode or Coin Metrics
# > Pro (metrics: `CapRealSTHUSD`, `CapRealLTHUSD`).

# %%
# --- SYNTHETIC: STH vs LTH realised price concept (illustrative) -------------
# We simulate a Bitcoin-like price cycle and two cohorts of buyers.
# STH realised price tracks recent prices closely; LTH realised price is sluggish.
rng_sth = np.random.default_rng(88)
n_sth = 500
t_sth = np.arange(n_sth)

# Simulated price: long bull run, correction, recovery
bull = 100 * np.exp(t_sth / 250)
correction = np.where(t_sth > 300, np.exp(-(t_sth - 300) / 80) * 100, 0)
noise_sth = rng_sth.normal(0, 5, n_sth)
price_sth = bull - correction + noise_sth
price_sth = np.maximum(price_sth, 20)

# STH realised price: short EWMA (recent buyers; tracks price closely)
sth_rp = pd.Series(price_sth).ewm(halflife=40).mean().values   # 40-day halflife
# LTH realised price: long EWMA (old buyers; very sluggish)
lth_rp = pd.Series(price_sth).ewm(halflife=200).mean().values  # 200-day halflife

fig, axes_sth = plt.subplots(2, 1, figsize=(12, 8), sharex=True, layout="constrained")

ax = axes_sth[0]
ax.plot(price_sth, color=PALETTE["blue"], linewidth=1.3, label="Market price")
ax.plot(sth_rp, color=PALETTE["amber"], linewidth=1.4, linestyle="--",
        label="STH realised price (last ~155d avg)")
ax.plot(lth_rp, color=PALETTE["teal"], linewidth=1.4, linestyle=":",
        label="LTH realised price (conviction avg)")
# Shade: STH underwater
ax.fill_between(t_sth, price_sth, sth_rp,
                where=price_sth < sth_rp,
                color=PALETTE["red"], alpha=0.20, label="STH underwater (capitulation risk)")
ax.legend(fontsize=9)
panel(ax, "Price vs STH and LTH realised price (synthetic, illustrative)")

# Bottom panel: the distance of price from each reference
sth_gap = (price_sth / sth_rp - 1) * 100  # % above/below STH cost basis
lth_gap = (price_sth / lth_rp - 1) * 100  # % above/below LTH cost basis

ax2 = axes_sth[1]
ax2.plot(sth_gap, color=PALETTE["amber"], linewidth=1.2, label="Price vs STH cost (%)")
ax2.plot(lth_gap, color=PALETTE["teal"],  linewidth=1.2, label="Price vs LTH cost (%)")
ax2.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.9)
ax2.fill_between(t_sth, sth_gap, 0, where=sth_gap < 0,
                 color=PALETTE["red"], alpha=0.20, label="STH at a loss")
ax2.set_ylabel("% above/below cost basis")
ax2.legend(fontsize=9)
panel(ax2, "Gap from cost basis: STH negative = capitulation signal")

gtitle(fig, "STH vs LTH realised price concept (synthetic data, illustrative)")
save(fig, "07_sth_lth_concept.png")
plt.show()

# %% [markdown]
# The LTH realised price (teal dotted) barely moves even during the correction, because
# long-term holders bought so long ago that recent prices barely shift their average. The
# STH realised price (amber dashed) tracks the market closely, because it reflects recent
# buyers. The red shading shows the period when market price falls below the STH cost basis:
# short-term holders are underwater, which historically precedes a spike in on-chain selling
# (loss-realisation). An extended period of the market below STH cost -- while LTH cost
# remains above -- is the classic picture of short-term capitulation absorbed by long-term
# conviction.
#
# > **Key takeaway.** When price falls below STH realised price, new buyers are in the
# > red. Historically this triggers selling pressure from price-sensitive holders and
# > represents the most actionable accumulation signal for patient capital. When price
# > falls below LTH realised price as well, the market is in deep distress -- rare,
# > brief, and historically the deepest accumulation opportunity of the cycle.

# %% [markdown]
# ## 5c. Coin Days Destroyed, Liveliness and SOPR
#
# **Before building Reserve Risk, we must understand what it is actually proxying.** The
# honest foundation of Reserve Risk is Coin Days Destroyed (CDD) and Liveliness -- two
# metrics that measure whether old, dormant coins are beginning to move. Understanding them
# first prevents Reserve Risk from becoming a black box.
#
# ### Coin Days Destroyed
#
# A long-dormant coin moving is a qualitatively different event from an active coin turning
# over again, and CDD is how we measure that difference. Each coin accumulates one "coin
# day" of age for every day it sits unspent; when it finally moves, those accumulated days
# are destroyed. If you have 2 BTC sitting untouched for 100 days, you have accumulated 200
# coin days. When you spend those 2 BTC, 200 coin days are destroyed. CDD totals that
# destruction across the whole network each day.
#
# **The equation.**
#
# $$\text{CDD}_t = \sum_{i \in \text{spent}_t} q_i \cdot (t - t_i^{\text{created}})$$
#
# where each term means:
#
# - $q_i$: BTC quantity in output $i$ that was spent on date $t$
# - $t - t_i^{\text{created}}$: the number of days output $i$ had been dormant before
#   being spent (its "age" at the time of spending)
# - The sum is over all outputs spent on date $t$
# - High CDD: old, dormant coins are moving -- long-term holders are selling or
#   repositioning; a potential distribution signal
# - Low CDD: only recently-created outputs are being spent -- the supply is ageing;
#   a conviction signal
#
# ### Liveliness
#
# When Liveliness is low, coins are ageing: long-term holders are sitting and the supply is
# not turning over. When it rises, old coins are moving -- someone with long dormant
# positions is starting to sell or reposition. **Liveliness** normalises CDD by the total
# possible coin days (the theoretical maximum if every coin were spent today):
#
# $$\text{Liveliness}_t = \frac{\sum_{\tau \leq t} \text{CDD}_\tau}{\text{Total Possible Coin Days}_t}$$
#
# where each term means:
#
# - Numerator: the cumulative realised coin days destroyed from inception to date $t$
# - Denominator: $\sum_{\tau=0}^{t} \text{SplyCur}_{\tau}$ -- the cumulative sum of daily circulating supply from genesis to date $t$ (the area under the supply curve, i.e. total possible coin-days if every coin had been spent on each day it existed). Note: this differs from $\text{SplyCur}_t \times t$, which overstates the theoretical maximum in early history when supply was far below its current level
# - $\text{Liveliness} \to 1$: the network is spending heavily; old coins moving
# - $\text{Liveliness} \to 0$: coins are accumulating; the supply is ageing
#
# Liveliness is the input to Reserve Risk that the free tier cannot provide directly. The
# proxy in section 6 uses transaction transfer count (`TxTfrCnt`) as a surrogate. This is
# directionally correct (more transfers = higher liveliness) but misses the age-weighting
# that makes true liveliness particularly sensitive to long-term holder behaviour.
#
# ### SOPR: Spent Output Profit Ratio
#
# **SOPR measures whether coins being sold today are in profit or at a loss.** SOPR > 1
# means sellers sold for more than they paid (profit); SOPR < 1 means they sold at a loss.
# It is a per-transaction version of NUPL: NUPL is a stock measure (the aggregate P&L of all
# outstanding coins), while SOPR is a flow measure (the P&L of coins actually moving on a
# given day).
#
# **The equation.**
#
# $$\text{SOPR}_t = \frac{\sum_{i \in \text{spent}_t} q_i \cdot p_t}{\sum_{i \in \text{spent}_t} q_i \cdot p_i^{\text{created}}}$$
#
# where each term means:
#
# - $q_i$: BTC quantity in output $i$ spent on date $t$
# - $p_t$: BTC price in USD on date $t$ (the selling price)
# - $p_i^{\text{created}}$: BTC price in USD on the day output $i$ was created (the
#   purchase price / cost basis of that specific UTXO)
# - $\text{SOPR} = 1$: coins are being sold at exactly their cost basis (break-even)
# - $\text{SOPR} > 1$: sellers are realising profits (distribution pressure)
# - $\text{SOPR} < 1$: sellers are realising losses (capitulation; this is painful and
#   typically does not persist for long as sellers exhaust themselves)
#
# **SOPR as a signal.** The key insight is asymmetry. When SOPR dips below 1 and then
# bounces back above 1, it marks the exhaustion of sellers at a loss -- a historically
# reliable accumulation signal. When SOPR is persistently above 1 with declining price, it
# means distribution (holders selling into strength). Per-UTXO SOPR data requires a full
# UTXO indexer (Glassnode, Coin Metrics Pro); we demonstrate the concept synthetically.

# %%
# --- SYNTHETIC: CDD / SOPR concept (illustrative) ----------------------------
rng_cdd = np.random.default_rng(41)
n_cdd = 400
t_cdd = np.arange(n_cdd)

# Simulate a price cycle with a correction
price_cdd = 100 * (1 + 0.6 * np.sin(2 * np.pi * t_cdd / 200))
price_cdd += rng_cdd.normal(0, 4, n_cdd)
price_cdd = np.maximum(price_cdd, 30)

# Synthetic CDD: spikes when old coins move (peak and trough of price cycle)
# high near price peak (old coins distributing) and near trough (capitulation)
cdd_base = 1000 + rng_cdd.normal(0, 200, n_cdd)
cdd_spike = 4000 * np.exp(-0.5 * ((t_cdd - 110) / 20) ** 2)   # peak distribution
cdd_capitulate = 3000 * np.exp(-0.5 * ((t_cdd - 200) / 25) ** 2)  # bottom capitulation
cdd_syn = cdd_base + cdd_spike + cdd_capitulate
cdd_syn = np.maximum(cdd_syn, 50)

# Synthetic SOPR: above 1 in bull, dips below 1 at trough (sellers taking losses)
sopr_bull = 1.0 + 0.3 * np.sin(2 * np.pi * t_cdd / 200)
sopr_noise = rng_cdd.normal(0, 0.04, n_cdd)
sopr_syn = sopr_bull + sopr_noise
# Dip below 1 at trough (capitulation flush)
sopr_syn[185:215] -= 0.25
sopr_syn = np.maximum(sopr_syn, 0.4)

fig, axes_cdd = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")

ax = axes_cdd[0]
ax.plot(price_cdd, color=PALETTE["blue"], linewidth=1.3, label="Price")
ax.legend(fontsize=9)
panel(ax, "Price (synthetic, illustrative)")

ax = axes_cdd[1]
ax.bar(t_cdd, cdd_syn / 1000, color=PALETTE["amber"], alpha=0.7, width=1.0,
       label="CDD (thousands, daily)")
cdd_ma = pd.Series(cdd_syn).rolling(30, min_periods=5).mean()
ax.plot(cdd_ma / 1000, color=PALETTE["red"], linewidth=1.4,
        label="30d MA of CDD")
ax.set_ylabel("CDD (thousands)")
ax.legend(fontsize=9)
panel(ax, "Coin Days Destroyed  |  Spikes = old coins moving; distribution OR capitulation")

ax = axes_cdd[2]
sopr_ma = pd.Series(sopr_syn).rolling(14, min_periods=3).mean().values
ax.plot(sopr_syn, color=PALETTE["grey"], linewidth=0.7, alpha=0.5,
        label="SOPR (daily, raw)")
ax.plot(sopr_ma, color=PALETTE["teal"], linewidth=1.4, label="SOPR (14d MA)")
ax.axhline(1.0, color=PALETTE["ink"], linestyle="--", linewidth=1.2,
           label="SOPR = 1 (break-even)")
ax.fill_between(t_cdd, sopr_ma, 1.0, where=sopr_ma < 1.0,
                color=PALETTE["red"], alpha=0.30, label="Sellers at a loss (capitulation)")
ax.fill_between(t_cdd, sopr_ma, 1.0, where=sopr_ma >= 1.0,
                color=PALETTE["green"], alpha=0.15, label="Sellers in profit (distribution pressure)")
ax.set_ylabel("SOPR")
ax.legend(fontsize=9)
panel(ax, "SOPR  |  Below 1 = sellers taking losses; historically brief and a capitulation signal")

gtitle(fig, "CDD and SOPR concept (synthetic data, illustrative)")
save(fig, "07_cdd_sopr_concept.png")
plt.show()

# %% [markdown]
# CDD spikes twice: once near the price peak (old coins distributing into strength) and once
# near the trough (capitulation). SOPR dips below 1.0 at the trough -- the red shading marks
# the capitulation window when sellers are exiting at a loss. When SOPR returns above 1.0
# after a sub-1 dip, it historically marks the transition from capitulation to recovery. The
# 14-day MA of SOPR smooths the daily noise (a single large exchange settlement event can
# spike raw SOPR).
#
# > **Key takeaway.** SOPR answers "are sellers making or losing money today?" A
# > sustained sub-1 SOPR that then recovers above 1 is historically among the most
# > reliable on-chain accumulation signals. CDD gives the context: if CDD is also high
# > during the sub-1 SOPR period, old coins are capitulating -- which is deeper stress
# > but also, historically, the more durable bottom.
#
# > **Note on free-tier limitation.** True SOPR and CDD require per-UTXO data (the purchase
# > price of every spent output). Not available on the Coin Metrics community free tier.
# > Use Glassnode (SOPR metric) or Coin Metrics Pro (AdjSopr). The synthetic
# > demonstration above illustrates the mechanics precisely.

# %% [markdown]
# ## 6. Reserve Risk, stock-to-flow and model criticism
#
# **Reserve Risk and stock-to-flow are the two most contested on-chain valuation models.**
# One is a relatively obscure conviction-to-price ratio that deserves wider use; the other
# is a widely promoted scarcity model that its own data refuted. A competent analyst needs
# to understand both and be able to argue against a popular model with data, not just
# intuition.
#
# Stock-to-flow treats Bitcoin's fixed-supply schedule as the primary price driver -- the
# same intuition as a limited-edition print, where halving the annual print run should, in
# theory, double the price. Reserve Risk asks a different question: given how long existing
# owners have held without selling, is the current price adequately rewarding their
# patience?
#
# ### Reserve Risk
#
# **The intuition: conviction per unit of price.** Long-term holders forgo accumulated gains
# every day they choose not to sell, and this foregone opportunity cost is the "HODL bank".
# Reserve Risk divides the current price by that HODL bank. A low reading means long-term
# holders have enormous unrealised gains they are not taking, yet the price is not
# compensating for that conviction -- historically a cheap entry. A high reading means
# holders are being amply rewarded and the price is elevated relative to conviction.
#
# **The equations.**
#
# $$\text{Reserve Risk} = \frac{P_t}{\text{HODL Bank}_t}$$
#
# $$\text{HODL Bank}_t = \left(\sum_{\tau=0}^{t} \text{CoinDays}_\tau\right) \cdot (1 - \text{Liveliness}_t) = \sum_{\tau=0}^{t} (\text{SplyCur}_\tau - \text{CDD}_\tau)$$
#
# where each term means:
#
# - $P_t$: market price of BTC at date $t$ (USD)
# - $\text{HODL Bank}_t$: cumulative sum of the opportunity cost foregone by all long-
#   term holders; it grows every day that coins remain unspent
# - $\text{Liveliness}_t$: the ratio of cumulative coin days destroyed to cumulative
#   possible coin days up to $t$; a property of time $t$, not of each daily step $\tau$;
#   ranges from 0 (all supply dormant) to 1 (all supply actively spending);
#   low Liveliness means coins are dormant, so $(1 - \text{Liveliness}_t)$ is high and the
#   HODL Bank grows
# - $\text{Coin Days}_\tau$: the number of BTC $\times$ days created on day $\tau$
#   (i.e. 1 BTC dormant for 30 days accumulates 30 coin days)
# - Low Reserve Risk: the HODL bank is large (high conviction), but price is modest --
#   historically a cheap entry
# - High Reserve Risk: price is high relative to conviction -- historically near tops
#
# Because per-UTXO liveliness data is not available on the free tier, we build a structural
# proxy using the transaction transfer count as a liveliness surrogate.
#
# ### Stock-to-flow (and its failure)
#
# **The stock-to-flow model claims that Bitcoin's price is determined by its scarcity
# ratio** (the stock of existing coins divided by the annual new flow of coins from mining).
# Bitcoin's fixed-supply schedule gives it a predictable, rising S2F ratio at each halving.
#
# **The equations.**
#
# $$\text{S2F}_t = \frac{S_t}{F_t}$$
#
# where each term means:
#
# - $S_t$: circulating supply at date $t$ (BTC native units)
# - $F_t$: annual issuance flow (BTC mined per year; we use a 365-day rolling sum of
#   `IssTotNtv` to smooth halving step-changes)
# - $\text{S2F}$ rises at each halving because $F$ halves while $S$ barely changes
#
# The log-linear price model is:
#
# $$\log P_t = \alpha + \beta \cdot \log \text{S2F}_t + \varepsilon_t$$
#
# where each term means:
#
# - $P_t$: BTC price in USD at date $t$
# - $\alpha$: intercept (estimated by OLS; sets the price level)
# - $\beta$: elasticity; the S2F model claims $\beta \approx 3$ (a 1% increase in S2F
#   predicts a 3% increase in price)
# - $\varepsilon_t$: residual; if the model is valid this should be stationary (mean-
#   reverting); if non-stationary the regression is spurious
#
# **The model is presented as a log-linear regression of price on S2F,** with a published
# R-squared well above 0.9 claimed as evidence. We will build it, run the regression, and
# show precisely why the fit is misleading.

# %%
# --- SYNTHETIC: Reserve Risk intuition (illustrative) ------------------------
rng = np.random.default_rng(23)
n = 300
# "HODL bank" grows over time (cumulative conviction)
hodl_bank_syn = np.cumsum(np.abs(rng.normal(10, 3, n))) + 500
# Price cycles around the HODL bank
cycle_p = np.sin(2 * np.pi * np.arange(n) / 100) * 200
noise_p = rng.normal(0, 30, n)
price_syn_rr = hodl_bank_syn * 0.8 + cycle_p + noise_p
price_syn_rr = np.maximum(price_syn_rr, 50)

reserve_risk_syn = price_syn_rr / hodl_bank_syn

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
axes[0].plot(price_syn_rr, color=PALETTE["blue"], linewidth=1.2, label="Price")
axes[0].plot(hodl_bank_syn, color=PALETTE["amber"], linewidth=1.2,
             linestyle="--", label="HODL bank (conviction proxy)")
axes[0].legend(fontsize=9)
panel(axes[0], "Price vs HODL bank (synthetic, illustrative)")

axes[1].plot(reserve_risk_syn, color=PALETTE["teal"], linewidth=1.2, label="Reserve Risk proxy")
axes[1].axhline(reserve_risk_syn.mean() + 2 * reserve_risk_syn.std(),
                color=PALETTE["red"], linestyle=":", linewidth=1.2, label="High (elevated)")
axes[1].axhline(reserve_risk_syn.mean() - 0.5 * reserve_risk_syn.std(),
                color=PALETTE["green"], linestyle=":", linewidth=1.2, label="Low (cheap)")
axes[1].legend(fontsize=9)
panel(axes[1], "Reserve Risk: price / conviction  |  Low = price cheap relative to HODL conviction")

gtitle(fig, "Reserve Risk concept (synthetic data, illustrative)")
save(fig, "07_reserve_risk_concept.png")
plt.show()

# %% [markdown]
# The HODL bank grows monotonically while the price cycles above and below it. Reserve Risk
# peaks when price is high relative to the HODL bank (expensive given the conviction already
# in place) and troughs when price is low relative to the HODL bank (conviction is high but
# the market is not rewarding it). The green dotted line marks the "cheap" zone; the red
# marks "expensive relative to conviction".

# %%
# --- REAL DATA: Reserve Risk proxy and Stock-to-Flow for Bitcoin --------------
# Both computed from what the free tier gives us.

# --- Stock-to-Flow ---
# S2F = SplyCur / rolling_365d_sum(IssTotNtv)  [rolling sum smooths the halving step; see next line]
# Use a 365-day rolling sum of IssTotNtv as the "annual flow" to smooth halving steps
cm_sf = cm[["PriceUSD", "SplyCur", "IssTotNtv", "HashRate", "AdrActCnt",
             "CapMVRVCur", "TxTfrCnt"]].dropna()

annual_flow = cm_sf["IssTotNtv"].rolling(365, min_periods=180).sum()
cm_sf["S2F"] = cm_sf["SplyCur"] / annual_flow

# Remove the first two years (low supply, very noisy S2F)
cm_s2f = cm_sf[cm_sf.index >= "2014-01-01"].copy()

import statsmodels.api as sm

# Log-linear regression: log(price) ~ log(S2F)
mask = (cm_s2f["S2F"] > 0) & (cm_s2f["PriceUSD"] > 0)
log_s2f = np.log(cm_s2f.loc[mask, "S2F"])
log_px   = np.log(cm_s2f.loc[mask, "PriceUSD"])

X = sm.add_constant(log_s2f)
ols = sm.OLS(log_px, X).fit()
print("Stock-to-flow OLS regression summary:")
print(f"  R-squared (in-sample, levels): {ols.rsquared:.4f}")
print(f"  Coefficient on log(S2F):       {ols.params.iloc[1]:.3f}")
print(f"  Intercept:                     {ols.params.iloc[0]:.3f}")
print()

# Fitted S2F model price
cm_s2f["S2F_model_price"] = np.exp(ols.predict(sm.add_constant(np.log(cm_s2f["S2F"].clip(lower=1)))))

# --- Reserve Risk proxy ---
# A simple proxy: Price / (cumulative issuance * price_at_issuance approximation)
# Because we lack UTXO liveliness, we use the ratio of price to cumulative transaction
# value per unit supply as a conviction proxy.
# Simplest defensible proxy: price / realised_price (a known-good quantity)
# Reserve Risk ∝ price / (realised_price * some_patience_factor)
# We use TxTfrCnt as a liveliness proxy: low transfer count = high conviction (coins not moving)
tx_turnover = cm_sf["TxTfrCnt"] / cm_sf["SplyCur"]  # transfers per coin per day
liveliness_proxy = tx_turnover.rolling(90, min_periods=30).mean()
realised_price = (cm_sf["CapMVRVCur"] ** -1 * cm_sf["PriceUSD"])  # = price/MVRV = realised price

# Reserve Risk proxy: price / (realised_price * (1 + liveliness))
# Inverted liveliness: higher patience (less transfer) = larger HODL bank
patience = 1.0 / (1.0 + liveliness_proxy)
hodl_bank_proxy = realised_price * patience
cm_sf["ReserveRisk_proxy"] = cm_sf["PriceUSD"] / hodl_bank_proxy.values

# Normalise to a 0-1 range for readability
rr = cm_sf["ReserveRisk_proxy"].dropna()
rr_norm = (rr - rr.min()) / (rr.max() - rr.min())

fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True, layout="constrained")

OOS_START = pd.Timestamp("2021-01-01")  # out-of-sample holdout: post-2020

# Panel 1: Price vs S2F model
ax = axes[0]
ax.semilogy(cm_s2f.index, cm_s2f["PriceUSD"],        color=PALETTE["blue"],
             linewidth=1.3, label="Actual price")
ax.semilogy(cm_s2f.index, cm_s2f["S2F_model_price"], color=PALETTE["red"],
             linewidth=1.3, linestyle="--", label=f"S2F model (OLS in-sample R²={ols.rsquared:.2f})")
# Shade the out-of-sample period
ymin_ax, ymax_ax = ax.get_ylim()
ax.axvspan(OOS_START, cm_s2f.index[-1], color=PALETTE["amber"], alpha=0.10,
           label="Out-of-sample period (2021+)")
# Annotate the divergence at 2021 peak
peak_date = cm_s2f["PriceUSD"].idxmax()
peak_price = cm_s2f.loc[peak_date, "PriceUSD"]
model_at_peak = cm_s2f.loc[peak_date, "S2F_model_price"]
ax.annotate(
    f"2021 peak: actual ${peak_price:,.0f}\nS2F model: ${model_at_peak:,.0f}\n"
    f"(model {'over' if model_at_peak > peak_price else 'under'}shot by "
    f"${abs(model_at_peak - peak_price):,.0f})",
    xy=(peak_date, peak_price),
    xytext=(pd.Timestamp("2018-01-01"), peak_price * 2),
    fontsize=8.5, color=PALETTE["ink"],
    arrowprops=dict(arrowstyle="->", color=PALETTE["grey"], lw=0.8),
)
ax.set_ylabel("USD (log)"); ax.legend(fontsize=9)
panel(ax, "BTC price vs stock-to-flow model  |  Shaded = out-of-sample (2021+)")

# Panel 2: S2F ratio itself
ax = axes[1]
s2f_clean = cm_s2f["S2F"].dropna()
ax.plot(s2f_clean.index, s2f_clean.values, color=PALETTE["teal"], linewidth=1.2,
        label="S2F ratio")
ax.axvline(pd.Timestamp("2016-07-09"), color=PALETTE["grey"],
           linestyle=":", linewidth=1.2, label="Halvings")
ax.axvline(pd.Timestamp("2020-05-11"), color=PALETTE["grey"], linestyle=":", linewidth=1.2)
ax.axvline(pd.Timestamp("2024-04-19"), color=PALETTE["grey"], linestyle=":", linewidth=1.2)
ax.set_ylabel("Stock-to-flow ratio"); ax.legend(fontsize=9)
panel(ax, "Bitcoin S2F ratio  |  Step-increase at each halving; divergence from price post-2021")

# Panel 3: Reserve Risk proxy
ax = axes[2]
ax.plot(rr_norm.index, rr_norm.values, color=PALETTE["amber"], linewidth=1.1,
        label="Reserve Risk proxy (normalised 0-1)")
ax.axhline(0.9, color=PALETTE["red"],   linestyle=":", linewidth=1.2, label=">0.9 elevated")
ax.axhline(0.1, color=PALETTE["green"], linestyle=":", linewidth=1.2, label="<0.1 depressed")
ax.set_ylabel("Reserve Risk (normalised)"); ax.legend(fontsize=9)
panel(ax, "Reserve Risk proxy  |  Price / (realised-price × patience)  |  Not full UTXO liveliness")

gtitle(fig, "Stock-to-flow and Reserve Risk  |  Source: Coin Metrics; OLS on full history = in-sample")
save(fig, "07_s2f_reserve_risk.png")
plt.show()

# %% [markdown]
# **The in-sample fit is the trap.** The R-squared can look impressive -- but the ADF test
# and first-difference check below show why. The S2F model line typically follows actual
# price well in-sample; that is precisely what you should expect when two non-stationary
# series are regressed on each other.
#
# **Why the stock-to-flow fit is misleading.** Two serious statistical problems:
#
# 1. **Spurious regression.** Both log(price) and log(S2F) are non-stationary time series
#    (they trend persistently). Regressing one on the other produces a high R-squared almost
#    by construction, even when the two have no genuine causal relationship, because any two
#    trending series will appear correlated. The Granger-Newbold (1974) spurious-regression
#    result applies directly. The correct test is to first difference both series and check
#    whether the relationship holds in the stationary space.
#
# 2. **In-sample fit tells you nothing about out-of-sample validity.** The regression is
#    fitted on the entire history, including the period it "predicts". After 2020, S2F kept
#    rising at each halving while price showed large cycles the model failed to track, and
#    S2F's out-of-sample forecasts proved materially wrong.
#
# > **Key takeaway.** A high in-sample R-squared on a log-log regression of two
# > trending series is not evidence of a structural relationship. The correct questions
# > are: does the residual pass a stationarity test? Does the relationship hold in
# > first differences? Does it hold out-of-sample? Stock-to-flow fails all three.

# %%
# --- Model criticism: test the S2F residual and first-difference correlation --
from statsmodels.tsa.stattools import adfuller

resid = ols.resid  # residuals from log(price) ~ log(S2F)
adf_resid = adfuller(resid, autolag="AIC")

# First-difference test: do changes in S2F predict changes in price?
d_log_px  = np.diff(log_px.values)
d_log_s2f = np.diff(log_s2f.values)
# Simple correlation
corr_fd = np.corrcoef(d_log_s2f, d_log_px)[0, 1]

print("Stock-to-flow model criticism:")
print(f"  ADF on OLS residual: stat={adf_resid[0]:.3f}  p={adf_resid[1]:.4f}  "
      f"1% crit={adf_resid[4]['1%']:.3f}")
print(f"  -> {'Residual is stationary (cointegration plausible)' if adf_resid[1] < 0.05 else 'Residual is NOT stationary (spurious regression evidence)'}")
print()
print(f"  First-difference correlation (Δlog S2F vs Δlog Price): {corr_fd:.4f}")
print(f"  -> In first differences, the relationship is {'meaningful' if abs(corr_fd) > 0.2 else 'very weak or absent'}.")
print()

# Visualise residual and the divergence
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False, layout="constrained")

axes[0].plot(log_px.index, resid.values, color=PALETTE["teal"], linewidth=1.0)
axes[0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[0].set_ylabel("Log-price residual")
panel(axes[0], f"S2F model residuals  |  ADF p={adf_resid[1]:.3f}  (>0.05 suggests non-stationary / spurious)")

axes[1].scatter(d_log_s2f, d_log_px, alpha=0.3, s=6, color=PALETTE["blue"])
m, b = np.polyfit(d_log_s2f, d_log_px, 1)
x_line = np.linspace(d_log_s2f.min(), d_log_s2f.max(), 100)
axes[1].plot(x_line, m * x_line + b, color=PALETTE["red"], linewidth=1.5,
             label=f"OLS fit  r={corr_fd:.3f}")
axes[1].set_xlabel("Δlog(S2F)")
axes[1].set_ylabel("Δlog(Price)")
axes[1].legend(fontsize=9)
panel(axes[1], "First differences: does S2F change predict price change?  |  Low r suggests weak link")

gtitle(fig, "S2F model criticism: residual stationarity and first-difference correlation")
save(fig, "07_s2f_criticism.png")
plt.show()

# %% [markdown]
# If the ADF p-value on the residual is greater than 0.05, the residual is non-stationary,
# which is diagnostic of a spurious regression. If the first-difference correlation is near
# zero, changes in S2F do not predict changes in price, undermining the claimed structural
# relationship.
#
# This is the professional standard for model criticism: not "the chart looks wrong" but
# "the residual fails stationarity and the first-difference relationship is absent". The
# same discipline applies to any on-chain valuation model that claims a structural link
# between a chain variable and price.

# %% [markdown]
# ## 6b. NVT ratio: the network's P/E ratio
#
# **NVT (Network Value to Transactions) is the on-chain equivalent of a price-to-earnings
# (P/E) ratio.** It asks whether the network's valuation is proportionate to the economic
# throughput flowing through it -- the same question a P/E ratio asks of a company. High
# NVT: market cap is large relative to network activity; the network is priced richly for
# the transactions it handles. Low NVT: high throughput relative to market cap; the network
# is busy and relatively cheap.
#
# **The canonical equation** (full form, requires on-chain USD transfer volume):
#
# $$\text{NVT}_t = \frac{\text{Market Cap}_t}{\text{On-chain Transfer Volume (USD)}_t}$$
#
# where each term means:
#
# - $\text{Market Cap}_t$: circulating supply $\times$ BTC price in USD at date $t$
# - $\text{On-chain Transfer Volume (USD)}_t$: USD value of all on-chain coin transfers
#   on date $t$ (the "economic throughput" the network handles); requires `TxTfrValUSD`,
#   which is not available on the Coin Metrics community free tier
# - Low NVT ($< 45$): high throughput relative to market cap; network is busy and
#   relatively cheap -- historically an accumulation signal
# - High NVT ($> 90$): market cap large relative to economic activity; the network
#   is priced richly for the transactions it handles -- historically a caution signal
#
# **Free-tier proxy.** Because `TxTfrValUSD` requires a paid API, we construct a count-based
# NVT proxy using `TxTfrCnt` (transfer count) rather than transfer value:
#
# $$\text{NVT}_{\text{proxy},t} = \frac{\text{Market Cap}_t}{\text{TxTfrCnt}_t}$$
#
# where each term means:
#
# - $\text{TxTfrCnt}_t$: number of on-chain transfer transactions on date $t$
#   (available on the Coin Metrics free tier)
# - This gives NVT in units of USD per transaction rather than a dimensionless ratio.
#   The shape of the time series and the directional signal are preserved, but the
#   absolute thresholds (45 / 90) no longer apply in the same units
# - We normalise to a 0-1 range so the threshold discussion remains meaningful
#
# **NVT Signal** smooths the raw ratio with a 90-day moving average to reduce daily noise
# from large one-off transactions (exchange settlement, etc.):
#
# $$\text{NVT Signal}_t = \frac{\text{Market Cap}_t}{\overline{\text{TxTfrCnt}}_{90,t}}$$
#
# where $\overline{\text{TxTfrCnt}}_{90,t}$ is the 90-day moving average of the daily
# transfer count ending at date $t$.

# %%
# --- REAL DATA: NVT ratio proxy for Bitcoin ----------------------------------
# TxTfrValUSD (USD on-chain transfer volume) is NOT on the Coin Metrics free tier.
# We proxy using TxTfrCnt (transfer count): same shape, different units.
# Normalise to 0-1 so we can apply relative thresholds (high/low relative to history).
nvt_raw_cnt = (cm["CapMrktCurUSD"] / cm["TxTfrCnt"]).dropna()   # USD per transfer
nvt_signal_cnt = cm["CapMrktCurUSD"] / cm["TxTfrCnt"].rolling(90, min_periods=30).mean()
cm["NVT"]        = nvt_raw_cnt
cm["NVT_signal"] = nvt_signal_cnt

# Normalise signal to 0-1 for threshold comparison (required since units differ from canonical NVT)
nvt_sig_norm = (nvt_signal_cnt - nvt_signal_cnt.min()) / (nvt_signal_cnt.max() - nvt_signal_cnt.min())
cm["NVT_signal_norm"] = nvt_sig_norm

# Threshold quantiles equivalent to NVT 45/90 heuristic (low=Q25, high=Q75)
NVT_HIGH_Q = 0.75   # historically elevated (top quartile of history)
NVT_LOW_Q  = 0.25   # historically cheap (bottom quartile of history)

fig, axes_nvt = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")

# Raw NVT proxy (spiky: clip at 99th percentile)
ax = axes_nvt[0]
nvt_plot = nvt_raw_cnt.clip(upper=nvt_raw_cnt.quantile(0.99))
ax.plot(nvt_plot.index, nvt_plot.values / 1e6, color=PALETTE["grey"], linewidth=0.7,
        alpha=0.6, label="NVT proxy (M USD per transfer, raw daily)")
ax.set_ylabel("USD per transfer (M)")
ax.legend(fontsize=9)
panel(ax, "NVT proxy (raw daily, count-based)  |  Volatile; use smoothed signal below")

# NVT Signal normalised (90-day MA of TxTfrCnt in denominator)
ax = axes_nvt[1]
nvts_plot = nvt_sig_norm.dropna()
ax.plot(nvts_plot.index, nvts_plot.values, color=PALETTE["blue"], linewidth=1.2,
        label="NVT Signal (90d MA, normalised 0-1)")
ax.fill_between(nvts_plot.index, nvts_plot.values, NVT_HIGH_Q,
                where=nvts_plot.values >= NVT_HIGH_Q,
                color=PALETTE["red"], alpha=0.30, label=f"Elevated (top quartile, >{NVT_HIGH_Q})")
ax.fill_between(nvts_plot.index, NVT_LOW_Q, nvts_plot.values,
                where=nvts_plot.values <= NVT_LOW_Q,
                color=PALETTE["green"], alpha=0.30, label=f"Cheap (bottom quartile, <{NVT_LOW_Q})")
ax.axhline(NVT_HIGH_Q, color=PALETTE["red"],   linestyle=":", linewidth=1.0)
ax.axhline(NVT_LOW_Q,  color=PALETTE["green"], linestyle=":", linewidth=1.0)
ax.set_ylabel("NVT Signal (normalised)")
ax.legend(fontsize=9)
panel(ax, "NVT Signal proxy  |  Normalised: bottom quartile=cheap, top quartile=elevated")

# Price context
ax = axes_nvt[2]
ax.semilogy(cm.index, cm["PriceUSD"], color=PALETTE["amber"], linewidth=1.3)
ax.set_ylabel("BTC price (log, USD)")
panel(ax, "BTC price for context")

gtitle(fig, "Bitcoin NVT proxy  |  Count-based (TxTfrValUSD not on free tier)  |  Source: Coin Metrics")
save(fig, "07_nvt_ratio.png")
plt.show()

latest_nvt = cm["NVT_signal_norm"].dropna().iloc[-1]
nvt_zone = ("Elevated" if latest_nvt >= NVT_HIGH_Q else
            "Cheap"    if latest_nvt <= NVT_LOW_Q  else
            "Neutral")
print(f"\nLatest NVT Signal (normalised): {latest_nvt:.3f}  ->  {nvt_zone}")
print(f"  Proxy note: count-based; shape equivalent to canonical NVT, units differ")

# %% [markdown]
# The NVT Signal proxy (normalised 0-1) follows the same directional logic as canonical NVT.
# When it is in the top quartile (above 0.75), market cap is large relative to network
# transaction activity -- historically a signal of over-valuation relative to usage. When it
# is in the bottom quartile (below 0.25), the network is busy relative to market cap --
# historically an accumulation signal.
#
# NVT is the complement to MVRV: MVRV measures valuation relative to aggregate cost basis (a
# stock measure), while NVT measures valuation relative to economic throughput (a flow
# measure). A confluence of high MVRV and high NVT Signal has been a particularly consistent
# signal of over-valuation historically.
#
# **Limitation.** The free-tier proxy uses transfer count (`TxTfrCnt`) rather than transfer
# value (`TxTfrValUSD`, which requires a paid API). Transfer count can be inflated by spam
# transactions, Ordinals inscriptions and consolidation sweeps, all of which add count
# without adding economic value. For the canonical NVT Signal use Coin Metrics Pro
# (`TxTfrValUSD`) or a paid Glassnode feed. The shape and cycle signal of the proxy are
# directionally reliable; the absolute values are not comparable to published NVT thresholds
# (45 / 90), which is why we normalise.
#
# > **Key takeaway.** NVT is the on-chain P/E ratio: market cap divided by network
# > economic throughput. Top-quartile (expensive) NVT combined with high MVRV is a
# > historically consistent over-valuation confluence. Use the smoothed NVT Signal
# > rather than the raw daily ratio; the 90-day moving average smooths out large
# > exchange-settlement spikes.

# %% [markdown]
# ## 6c. Multi-asset generalisation: BTC vs ETH MVRV
#
# **A good metric should generalise.** The first question a practitioner asks of a valuation
# metric that "works" for Bitcoin is: does it work for other crypto assets? If MVRV is a
# genuine measure of network unrealised P&L, it should produce coherent cycle signals for
# Ethereum too -- different cycle timing, different amplitude, but the same directional
# logic.
#
# Coin Metrics provides `CapMVRVCur` for ETH on the community free tier, computed with the
# same methodology as for BTC. This gives a direct like-for-like comparison, with no
# methodology differences confounding the result.
#
# > **What to expect.** ETH MVRV cycles are broadly similar in structure to BTC: above
# > 3-4 near cycle peaks, below 1 near deep bear troughs. However, ETH tends to have
# > wider swings (higher highs, lower lows) because it is a younger asset with a more
# > active development and speculative community. The 2021 peak and the 2022 trough
# > should both show visually higher amplitude in ETH than BTC.

# %%
# --- REAL DATA: BTC vs ETH MVRV comparison -----------------------------------
# Fetch ETH MVRV from Coin Metrics (same endpoint, same methodology as BTC).
# We reuse the existing cm fetch infrastructure but target ETH separately.

ETH_FIXTURE = DATA / "eth_onchain_coinmetrics.parquet"

_ETH_METRICS = "CapMVRVCur,PriceUSD,CapMrktCurUSD"


def _fetch_eth_coinmetrics() -> pd.DataFrame:
    """Fetch Coin Metrics ETH daily MVRV data from community API."""
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    rows = []
    cursor = None
    while True:
        params = dict(assets="eth", metrics=_ETH_METRICS, frequency="1d",
                      start_time="2015-08-01", end_time="2026-06-10",
                      page_size=10000)
        if cursor:
            params["next_page_token"] = cursor
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        d = r.json()
        rows.extend(d.get("data", []))
        cursor = d.get("next_page_token")
        if not cursor:
            break
    return pd.DataFrame(rows)


if DATA_MODE == "live" or not ETH_FIXTURE.exists():
    print("Fetching Coin Metrics ETH data ...")
    eth_raw = _fetch_eth_coinmetrics()
    eth_raw.to_parquet(ETH_FIXTURE, index=False)
    print(f"  Saved {len(eth_raw):,} rows to {ETH_FIXTURE}")
else:
    print("Loading ETH fixture ...")
    eth_raw = pd.read_parquet(ETH_FIXTURE)

eth_cm = _parse_coinmetrics(eth_raw)
eth_cm = eth_cm[eth_cm["CapMVRVCur"] > 0].copy()

# Align to a common date index
common_start = "2017-01-01"
btc_mvrv = cm["CapMVRVCur"].loc[common_start:].dropna()
eth_mvrv = eth_cm["CapMVRVCur"].loc[common_start:].dropna()
btc_price = cm["PriceUSD"].loc[common_start:].dropna()
eth_price = eth_cm["PriceUSD"].loc[common_start:].dropna()

# Rolling z-score for ETH (same 365d window as BTC)
eth_roll_mean = eth_mvrv.rolling(365, min_periods=90).mean()
eth_roll_std  = eth_mvrv.rolling(365, min_periods=90).std()
eth_mvrv_z    = (eth_mvrv - eth_roll_mean) / eth_roll_std

fig, axes_eth = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")

# Panel 1: BTC vs ETH MVRV
ax = axes_eth[0]
ax.plot(btc_mvrv.index, btc_mvrv.values, color=PALETTE["blue"],
        linewidth=1.3, label="BTC MVRV")
ax.plot(eth_mvrv.index, eth_mvrv.values, color=PALETTE["amber"],
        linewidth=1.3, label="ETH MVRV", alpha=0.85)
ax.axhline(3.5, color=PALETTE["red"],   linestyle=":", linewidth=1.0,
           label="MVRV 3.5 (elevated zone)")
ax.axhline(1.0, color=PALETTE["green"], linestyle=":", linewidth=1.0,
           label="MVRV 1.0 (break-even)")
ax.set_ylabel("MVRV ratio")
ax.legend(fontsize=9)
panel(ax, "BTC vs ETH MVRV  |  Same construction, same Coin Metrics methodology")

# Panel 2: BTC vs ETH MVRV z-score (365d rolling)
ax = axes_eth[1]
btc_z = cm["MVRVzScore"].loc[common_start:]
ax.plot(btc_z.index, btc_z.values, color=PALETTE["blue"],
        linewidth=1.1, label="BTC MVRV z-score (365d rolling)")
ax.plot(eth_mvrv_z.index, eth_mvrv_z.values, color=PALETTE["amber"],
        linewidth=1.1, label="ETH MVRV z-score (365d rolling)", alpha=0.85)
ax.axhline(6,    color=PALETTE["red"],   linestyle=":", linewidth=0.9)
ax.axhline(-1.5, color=PALETTE["green"], linestyle=":", linewidth=0.9)
ax.axhline(0,    color=PALETTE["grey"],  linestyle="--", linewidth=0.7)
ax.set_ylabel("MVRV z-score")
ax.legend(fontsize=9)
panel(ax, "BTC vs ETH MVRV z-score  |  ETH cycles tend to higher amplitude extremes")

# Panel 3: Prices for context
ax = axes_eth[2]
ax_eth_price = ax.twinx()
ax.semilogy(btc_price.index, btc_price.values, color=PALETTE["blue"],
            linewidth=1.2, label="BTC price")
ax_eth_price.semilogy(eth_price.index, eth_price.values, color=PALETTE["amber"],
                      linewidth=1.2, alpha=0.80, label="ETH price")
ax.set_ylabel("BTC USD (log)", color=PALETTE["blue"])
ax_eth_price.set_ylabel("ETH USD (log)", color=PALETTE["amber"])
ax.legend(loc="upper left", fontsize=9)
ax_eth_price.legend(loc="lower right", fontsize=9)
panel(ax, "BTC and ETH prices  |  Log scale; right axis = ETH")

gtitle(fig, "BTC vs ETH MVRV: does the metric generalise?  |  Source: Coin Metrics community API")
save(fig, "07_btc_eth_mvrv.png")
plt.show()

# Print current readings
latest_btc_mvrv = btc_mvrv.iloc[-1]
latest_eth_mvrv = eth_mvrv.iloc[-1] if len(eth_mvrv) > 0 else float("nan")
latest_eth_z    = eth_mvrv_z.iloc[-1] if len(eth_mvrv_z) > 0 else float("nan")
print(f"\nLatest BTC MVRV: {latest_btc_mvrv:.2f}")
print(f"Latest ETH MVRV: {latest_eth_mvrv:.2f}")
print(f"Latest ETH MVRV z-score: {latest_eth_z:.2f}")
print(f"\nThe same construction (market cap / realised cap) applied to both assets.")
print("Convergent readings (both cheap or both expensive) increase conviction;")
print("divergence (one expensive, one cheap) warrants further investigation.")

# %% [markdown]
# Both BTC and ETH MVRV surged above 3.5 at the 2021 peak and dropped toward 1.0 at the 2022
# trough -- the generalisation test passes. The same metric captures the same cycle dynamics
# across two structurally different assets.
#
# The divergences are informative. ETH MVRV peaked higher than BTC in some cycles
# (reflecting ETH's greater volatility and wider retail speculative base) and recovered
# faster in others (reflecting Ethereum's more active ecosystem driving on-chain transfers,
# which updates realised price faster). The z-score amplifies these differences because
# ETH's rolling mean and standard deviation are computed on a shorter history.
#
# **The practical implication.** Consider a practitioner watching both. When BTC MVRV is
# cheap but ETH MVRV is still neutral or elevated, the signal is ambiguous -- crypto-wide
# accumulation has not yet begun. When both are simultaneously in cheap territory, the
# weight of on-chain evidence for the sector as a whole is stronger.
#
# > **Key takeaway.** MVRV generalises across crypto assets because the construction
# > (market cap / realised cap) is asset-agnostic: any chain with computable UTXO or
# > account-state history can produce it. Coin Metrics provides it for ETH on the free
# > tier, enabling direct comparison. Convergent BTC and ETH readings increase
# > cross-asset conviction; divergence is a warning to investigate further.

# %% [markdown]
# ## 7. The valuation board: a full regime-shaded dashboard
#
# **The individual metrics are noise; the dashboard is the signal.** No single on-chain
# metric reliably identifies cycle tops and bottoms. Each captures a different dimension of
# the same underlying phenomenon: are the network's participants, in aggregate, behaving as
# if the asset is expensive or cheap, and is that behaviour consistent across multiple
# measures? A conviction call requires several measures pointing the same direction.
#
# The valuation board assembles the metrics from the preceding sections into one multi-panel
# view. The regime shading (green for historically cheap, red for historically expensive) is
# applied per metric using its own empirical thresholds, not a single shared one, because
# each metric has different distributional properties.

# %%
# --- REAL DATA: the full valuation board (all metrics in one dashboard) -------

# Build a combined DataFrame aligned on date
board = pd.DataFrame({
    "Price":      cm["PriceUSD"],
    "MVRV":       cm["CapMVRVCur"],
    "MVRVz":      cm["MVRVzScore"],
    "NUPL":       cm["NUPL"],
    "Puell":      cm["PuellMultiple"],
    "IlliqFrac":  illiquid_frac.reindex(cm.index),
    "S2F":        cm_s2f["S2F"].reindex(cm.index),
    "RR_norm":    rr_norm.reindex(cm.index),
    "AdrAct":     cm["AdrActCnt"],
    "HashRate":   cm["HashRate"],
    "NVT_signal": cm["NVT_signal_norm"],
}, index=cm.index).dropna(subset=["Price", "MVRV", "NUPL", "Puell"])

# Use only 2016 onwards for the main board (enough history for all metrics)
board = board[board.index >= "2016-01-01"]

fig = plt.figure(figsize=(14, 24), layout="constrained")
gs = fig.add_gridspec(6, 2)

def shade_zones(ax, series, lo, hi):
    """Shade background green (cheap) / red (expensive) based on series value vs thresholds.
    Uses fill_between rather than ax.get_ylim() so the shading applies before autoscaling.
    """
    s = series.dropna()
    ylo = s.min() * 0.9 if s.min() > 0 else s.min() * 1.1
    yhi = s.max() * 1.1 if s.max() > 0 else s.max() * 0.9
    ax.fill_between(s.index, ylo, yhi,
                    where=s <= lo, color=PALETTE["green"], alpha=0.10, zorder=0)
    ax.fill_between(s.index, ylo, yhi,
                    where=s >= hi, color=PALETTE["red"], alpha=0.10, zorder=0)

# Panel 1: Price (log)
ax00 = fig.add_subplot(gs[0, :])
ax00.semilogy(board.index, board["Price"], color=PALETTE["blue"], linewidth=1.3)
ax00.set_ylabel("USD (log)")
panel(ax00, "BTC price (log scale)")

# Panel 2: MVRV
ax10 = fig.add_subplot(gs[1, 0])
ax10.plot(board.index, board["MVRV"], color=PALETTE["teal"], linewidth=1.1)
ax10.axhline(3.5, color=PALETTE["red"],   linestyle=":", linewidth=1.0)
ax10.axhline(1.0, color=PALETTE["green"], linestyle=":", linewidth=1.0)
shade_zones(ax10, board["MVRV"], lo=1.0, hi=3.5)
ax10.set_ylabel("MVRV")
panel(ax10, "MVRV  |  <1.0 cheap (green), >3.5 elevated (red)")

# Panel 3: MVRV z-score
ax11 = fig.add_subplot(gs[1, 1])
z = board["MVRVz"].dropna()
ax11.plot(z.index, z.values, color=PALETTE["teal"], linewidth=1.0)
ax11.axhline(6,    color=PALETTE["red"],   linestyle=":", linewidth=1.0)
ax11.axhline(-1.5, color=PALETTE["green"], linestyle=":", linewidth=1.0)
ax11.axhline(0,    color=PALETTE["grey"],  linestyle="--", linewidth=0.8)
shade_zones(ax11, z, lo=-1.5, hi=6.0)
ax11.set_ylabel("Z-score")
panel(ax11, "MVRV z-score  |  <-1.5 cheap (green), >6 elevated (red)")

# Panel 4: NUPL
ax20 = fig.add_subplot(gs[2, 0])
nupl_b = board["NUPL"].dropna()
ax20.plot(nupl_b.index, nupl_b.values, color=PALETTE["amber"], linewidth=1.1)
ax20.axhline(0.75, color=PALETTE["red"],   linestyle=":", linewidth=1.0)
ax20.axhline(0.0,  color=PALETTE["green"], linestyle=":", linewidth=1.0)
shade_zones(ax20, nupl_b, lo=0.0, hi=0.75)
ax20.set_ylabel("NUPL")
panel(ax20, "NUPL  |  <0 Capitulation (green), >0.75 Euphoria (red)")

# Panel 5: Puell Multiple
ax21 = fig.add_subplot(gs[2, 1])
pm_b = board["Puell"].dropna()
ax21.plot(pm_b.index, pm_b.values, color=PALETTE["green"], linewidth=1.1)
ax21.axhline(4.0, color=PALETTE["red"],   linestyle=":", linewidth=1.0)
ax21.axhline(0.5, color=PALETTE["green"], linestyle=":", linewidth=1.0)
shade_zones(ax21, pm_b, lo=0.5, hi=4.0)
ax21.set_ylabel("Puell Multiple")
panel(ax21, "Puell Multiple  |  <0.5 miner stress (green), >4.0 elevated (red)")

# Panel 6: Illiquid supply fraction
ax30 = fig.add_subplot(gs[3, 0])
il = board["IlliqFrac"].dropna() * 100
ax30.plot(il.index, il.values, color=PALETTE["blue"], linewidth=1.1)
ax30.set_ylabel("Illiquid %")
panel(ax30, "Illiquid supply proxy  |  Rising = accumulation, falling = distribution")

# Panel 7: Active addresses (adoption proxy)
ax31 = fig.add_subplot(gs[3, 1])
aa = board["AdrAct"].dropna()
ax31.plot(aa.index, aa.values / 1e6, color=PALETTE["amber"], linewidth=1.1)
ax31.set_ylabel("Active addresses (M)")
panel(ax31, "Active addresses  |  Network growth / adoption proxy")

# Panel 8: Hash rate (miner security / commitment)
ax40 = fig.add_subplot(gs[4, 0])
hr = board["HashRate"].dropna()
ax40.plot(hr.index, hr.values / 1e6, color=PALETTE["red"], linewidth=1.1)
ax40.set_ylabel("Hash rate (EH/s)")
panel(ax40, "Hash rate  |  Miner commitment proxy; capitulation = sharp drops")

# Panel 9: Reserve Risk proxy
ax41 = fig.add_subplot(gs[4, 1])
rr_b = board["RR_norm"].dropna()
ax41.plot(rr_b.index, rr_b.values, color=PALETTE["teal"], linewidth=1.1)
ax41.axhline(0.9, color=PALETTE["red"],   linestyle=":", linewidth=1.0)
ax41.axhline(0.1, color=PALETTE["green"], linestyle=":", linewidth=1.0)
shade_zones(ax41, rr_b, lo=0.1, hi=0.9)
ax41.set_ylabel("RR (normalised)")
panel(ax41, "Reserve Risk proxy  |  <0.1 cheap (green), >0.9 elevated (red)")

# Panel 10: NVT Signal (normalised proxy)
ax50 = fig.add_subplot(gs[5, 0])
nvt_b = board["NVT_signal"].dropna()
ax50.plot(nvt_b.index, nvt_b.values, color=PALETTE["blue"], linewidth=1.1)
ax50.axhline(NVT_HIGH_Q, color=PALETTE["red"],   linestyle=":", linewidth=1.0)
ax50.axhline(NVT_LOW_Q,  color=PALETTE["green"], linestyle=":", linewidth=1.0)
shade_zones(ax50, nvt_b, lo=float(NVT_LOW_Q), hi=float(NVT_HIGH_Q))
ax50.set_ylabel("NVT proxy (norm.)")
panel(ax50, f"NVT Signal proxy  |  <{NVT_LOW_Q} cheap (green), >{NVT_HIGH_Q} elevated (red)")

# Panel 11: Composite placeholder (empty row for visual balance)
ax51 = fig.add_subplot(gs[5, 1])
ax51.axis("off")
ax51.text(0.5, 0.5, "See composite score\nbelow", ha="center", va="center",
          fontsize=11, color=PALETTE["grey"], transform=ax51.transAxes)

gtitle(fig, "The on-chain valuation board  |  Source: Coin Metrics community API  |  Thresholds are empirical guides")
save(fig, "07_valuation_board.png")
plt.show()

# %% [markdown]
# **Reading the board.** The board is most useful when multiple metrics align.
#
# - **Historically cheap (accumulation signal):** MVRV below 1.0 AND NUPL below 0 AND
#   Puell below 0.5 simultaneously. All three below threshold at once has been rare but
#   has historically coincided with the deepest bear-market troughs.
# - **Historically expensive (distribution signal):** MVRV above 3.5 AND MVRV z-score
#   above 6 AND NUPL in the Euphoria zone (>0.75) AND Puell above 4.0. Again, all four
#   at once is rare; partial alignment is the more common read.
# - **Borderline:** any single metric at threshold with others neutral. Insufficient to
#   make a conviction call; monitor for confirmation.
#
# > **Key takeaway.** No single on-chain metric is a trading signal. The board is a
# > positioning tool: it tells you where the network's collective behaviour places the
# > current moment in the historical distribution of fear and greed. Confluence of
# > multiple cheap or expensive readings is the relevant threshold, not any one metric
# > in isolation.

# %%
# --- Composite "valuation score" (for illustration) --------------------------
# A simple equal-weighted composite: normalise each metric to 0-1 range over history,
# with polarity adjusted so 1.0 = "historically expensive" and 0.0 = "historically cheap".
def norm_01(s):
    return (s - s.min()) / (s.max() - s.min())

# NVT is already normalised 0-1 in the board (NVT_signal_norm)
nvt_signal_board = board["NVT_signal"] if "NVT_signal" in board.columns else pd.Series(dtype=float)

score_df = pd.DataFrame({
    "mvrv_norm":   norm_01(board["MVRV"]),
    "mvrv_z_norm": norm_01(board["MVRVz"].ffill()),
    "nupl_norm":   norm_01(board["NUPL"]),
    "puell_norm":  norm_01(board["Puell"]),
    "nvt_norm":    norm_01(nvt_signal_board.reindex(board.index)),
}).dropna()

# Composite is the row-wise mean
score_df["composite"] = score_df.mean(axis=1)

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

axes[0].semilogy(board.index, board["Price"], color=PALETTE["blue"],
                  linewidth=1.3, label="BTC price")
axes[0].set_ylabel("USD (log)"); axes[0].legend(fontsize=9)
panel(axes[0], "BTC price for context")

ax = axes[1]
c = score_df["composite"]
ax.plot(c.index, c.values, color=PALETTE["ink"], linewidth=1.2, label="Composite score")
ax.fill_between(c.index, c.values, 0.8, where=c.values >= 0.8,
                color=PALETTE["red"], alpha=0.35, label="Score ≥ 0.8 (historically expensive)")
ax.fill_between(c.index, 0.2, c.values, where=c.values <= 0.2,
                color=PALETTE["green"], alpha=0.35, label="Score ≤ 0.2 (historically cheap)")
ax.axhline(0.8, color=PALETTE["red"],   linestyle=":", linewidth=1.0)
ax.axhline(0.2, color=PALETTE["green"], linestyle=":", linewidth=1.0)
ax.axhline(0.5, color=PALETTE["grey"],  linestyle="--", linewidth=0.8)
ax.set_ylabel("Composite score (0-1)")
ax.legend(fontsize=9)
panel(ax, "Equal-weighted composite of MVRV, z-score, NUPL, Puell, NVT  |  0=cheap, 1=expensive")

gtitle(fig, "Composite on-chain valuation score  |  Illustrative; weights are design choices, not optimised")
save(fig, "07_composite_score.png")
plt.show()

latest_score = score_df["composite"].iloc[-1]
print(f"\nLatest composite score: {latest_score:.3f}  (0=cheap, 1=expensive)")
print("Bands: 0-0.2 historically cheap, 0.2-0.8 neutral, 0.8-1.0 historically expensive")

# Print all five components for the current-state interpretation block below
latest_mvrv  = cm["CapMVRVCur"].dropna().iloc[-1]
latest_z     = cm["MVRVzScore"].dropna().iloc[-1]
latest_nupl  = cm["NUPL"].dropna().iloc[-1]
latest_puell = cm["PuellMultiple"].dropna().iloc[-1]
latest_nvts  = cm["NVT_signal_norm"].dropna().iloc[-1]

nupl_zone_now = (
    "Capitulation"  if latest_nupl < 0     else
    "Hope / Fear"     if latest_nupl < 0.25  else
    "Optimism"        if latest_nupl < 0.50  else
    "Belief"          if latest_nupl < 0.75  else
    "Euphoria"
)
print(f"\nCurrent readings (for interpretation):")
print(f"  MVRV:       {latest_mvrv:.2f}")
print(f"  MVRV z:     {latest_z:.2f}")
print(f"  NUPL:       {latest_nupl:.3f}  ({nupl_zone_now})")
print(f"  Puell:      {latest_puell:.2f}")
print(f"  NVT Signal: {latest_nvts:.1f}")
print(f"  Composite:  {latest_score:.3f}")

# %% [markdown]
# ### Reading the current state (June 2026)
#
# **The five metrics collectively place June 2026 in early-to-mid recovery: past the
# deepest trough, not yet at late-cycle excess.** The composite score (0.257) sits in the
# lower end of the neutral zone (0.20-0.80), closer to the cheap boundary (below 0.20) than
# to the expensive boundary (above 0.80). All five metrics point to a market that is neither
# in acute stress nor in late-cycle excess.
#
# **MVRV.** A reading near 1.0-1.2 means the market price is close to the aggregate cost
# basis. The average holder is marginally in profit but nowhere near the euphoric multiples
# (3.5+) that have historically coincided with distribution. This is the zone in which
# long-term holders tend to accumulate rather than sell.
#
# **MVRV z-score.** A z-score of -1.51 means MVRV has just crossed below its 365-day rolling
# mean by 1.51 standard deviations -- marginally inside the historically depressed threshold
# of -1.5 used in the panel above. The signal is not screaming deep capitulation, but it has
# just crossed the line: the aggregate holder is modestly below their rolling-average cost
# basis, a zone that has historically resolved upwards over a 6-12 month horizon rather than
# deteriorating further.
#
# **NUPL (Hope/Fear zone, 0-0.25).** A NUPL near 0.13 means roughly 13% of market cap
# represents unrealised profit in aggregate -- a thin margin. The "Hope/Fear" label reflects
# genuine ambiguity: holders have modest gains but their conviction to hold through a
# retracement is untested. This is historically a zone where price can move sharply in
# either direction depending on macro sentiment and flow.
#
# **Puell Multiple near 0.5-0.6.** Miner revenue is around half its 365-day trend. This is
# at the lower threshold of the "stress" zone. Miners are not in acute capitulation but are
# operating at below-trend economics, which historically precedes stabilisation rather than
# further decline. The 2024 halving compressed issuance in native BTC terms; recovery in the
# multiple requires either price appreciation or the passage of time normalising the 365-day
# MA baseline.
#
# **NVT Signal.** A normalised NVT Signal of ~0.45 (Neutral band, between the 0.25 cheap and
# 0.75 elevated quartile thresholds used throughout this notebook) means on-chain activity
# is proportionate to market cap -- neither an over-valuation caution signal nor a strong
# accumulation signal. Market cap is roughly consistent with the historical median of
# network throughput relative to value.
#
# On-chain valuation signals confirm what the macro backdrop (post-halving compression,
# normalising risk appetite) suggests: the 2024-2026 period fits the pattern of post-halving
# consolidation that has preceded the next major move in prior cycles. This is not a timing
# call -- MVRV and NUPL say nothing about when the next move occurs, only about where
# valuations sit relative to history. The confluence of below-trend Puell, sub-break-even
# MVRV z-score, and Hope/Fear NUPL zone collectively places June 2026 in the category of
# "patient capital accumulation" rather than "distribution" -- consistent with how prior
# cycles have looked twelve to eighteen months before their next major price expansion.
#
# > **Key takeaway.** No single metric delivers a verdict; the board does. When MVRV,
# > NUPL, Puell and NVT all sit in the lower half of their historical ranges
# > simultaneously, the weight of on-chain evidence leans cheap. That is the
# > meaning of the current reading.

# %% [markdown]
# **A critical note on composite scores.** The equal weighting here is a design choice, not
# an optimised result. The choice of weights is not innocent: it determines how much each
# metric contributes to the "buy" or "sell" verdict, and different reasonable weight choices
# can produce materially different signals. The right discipline (following Module 5's
# composite scorecard pattern) is to present the weighting as a design choice, justify it in
# writing, and always show the individual components alongside the composite so a reader can
# see what is driving the headline number.
#
# > **Key takeaway.** A composite score is a communication tool, not a discovery
# > mechanism. It should compress the individual metrics into a readable summary while
# > preserving the reader's ability to interrogate each component. Never hide the
# > components behind the composite.

# %% [markdown]
# ## Point-in-time data, look-ahead bias and on-chain signals
#
# **On-chain data has its own look-ahead traps, distinct from the price-data traps in Module
# 0.** A backtest using on-chain data can look right and be silently wrong because of three
# specific construction traps. When building a strategy or backtest that uses on-chain
# metrics, each deserves explicit treatment.
#
# **1. Vendor data revisions.** On-chain metrics are sometimes revised retroactively as
# better UTXO clustering or entity labelling is applied. A metric you fetch today for
# "2020-01-01" may differ from what the same vendor served on that date. If you are
# backtesting, you need to know whether your strategy would have seen the revised or the
# original figure. Most vendors do not publish vintage data on their free tier. The
# defensive approach is to record fetched data with a fetch timestamp and treat any later
# revision as a separate series, never silently overwriting historical values.
#
# **2. Rolling-window look-ahead in z-scores.** The MVRV z-score in section 2 uses a 365-day
# rolling window ending at date t. This is genuinely point-in-time: the rolling mean and
# standard deviation at t use only data available at or before t. An expanding window (e.g.
# `df["MVRV"].expanding().mean()`) is also point-in-time -- it uses all data from inception
# to date t, with no future data. The actual look-ahead trap is the STATIC full-history
# mean/std: `df["MVRV"].mean()` on the entire series borrows from the future when applied at
# any date before the end of the series. The demonstration below compares all three
# constructions explicitly.
#
# **3. Survivorship and coverage gaps.** Early Bitcoin on-chain data (pre-2013) is
# incomplete in the Coin Metrics free tier. Mining the full history will find occasional NaN
# rows where the vendor had no coverage. If a model trained on the post-2015 era is naively
# extended to 2012, the missing data introduces phantom signals. The safe approach is to
# track coverage explicitly and restrict the model's operating window to the period with
# confirmed data.

# %%
# --- Demonstrate the look-ahead trap in z-score construction -----------------
# THREE constructions compared; only the rolling window is genuinely point-in-time.
mvrv_full = cm["CapMVRVCur"].dropna()

# (1) Rolling 365-day z-score: CORRECT -- uses only past 365 days at each date t
rolling_mean = mvrv_full.rolling(365, min_periods=90).mean()
rolling_std  = mvrv_full.rolling(365, min_periods=90).std()
z_honest = (mvrv_full - rolling_mean) / rolling_std

# (2) Expanding-window z-score: grows from inception, uses all data up to date t only.
# This is NOT a look-ahead: at any date t the expanding window only includes past data.
# It is labelled separately to make the distinction from the static z-score explicit.
expanding_mean = mvrv_full.expanding(min_periods=30).mean()
expanding_std  = mvrv_full.expanding(min_periods=30).std()
z_expanding = (mvrv_full - expanding_mean) / expanding_std   # correct but history-dependent

# (3) Static z-score using the FULL-HISTORY mean/std -- this IS a look-ahead leak.
# When you compute df["MVRV"].mean() on the entire series and apply it to 2013,
# you are using 2014-2026 data to normalise a 2013 observation.
full_mean = mvrv_full.mean()
full_std  = mvrv_full.std()
z_leaked  = (mvrv_full - full_mean) / full_std  # WRONG: full-history mean/std borrows from future

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

axes[0].plot(z_honest.index, z_honest.values, color=PALETTE["blue"],
             linewidth=1.1, label="Rolling 365d z-score (correct: point-in-time)")
axes[0].plot(z_leaked.index, z_leaked.values, color=PALETTE["red"],
             linewidth=1.1, alpha=0.7, linestyle="--",
             label="Static full-history z-score (wrong: borrows future mean/std)")
axes[0].plot(z_expanding.index, z_expanding.values, color=PALETTE["amber"],
             linewidth=0.9, alpha=0.6, linestyle=":",
             label="Expanding window z-score (correct but history-dependent)")
axes[0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[0].legend(fontsize=9)
panel(axes[0], "Rolling vs static vs expanding z-score  |  Only static borrows from the future")

diff = z_honest - z_leaked
axes[1].fill_between(diff.index, diff.values, 0,
                     where=diff.values > 0, color=PALETTE["green"], alpha=0.5)
axes[1].fill_between(diff.index, diff.values, 0,
                     where=diff.values < 0, color=PALETTE["red"], alpha=0.5)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[1].set_ylabel("Difference (correct - leaked)")
panel(axes[1], "Signal difference: where the leak flatters (red) or penalises (green) the indicator")

gtitle(fig, "Look-ahead bias in on-chain z-scores  |  Static z-scores are a common, silent trap")
save(fig, "07_lookahead_bias.png")
plt.show()

print("Maximum absolute divergence between rolling and static z-score:",
      f"{diff.abs().max():.3f}")
print("This is the upper bound on the signal distortion from the look-ahead trap.")

# %% [markdown]
# The two z-scores track each other closely in recent data but diverge systematically in
# early history, where the full-history mean and standard deviation have the most future
# data "leaking back". An early-period reading on the static (leaked) z-score is
# systematically different from what a live system would have seen at that date. Any backtest
# using the static version flatters results in the period where the divergence is large.
#
# > **Key takeaway.** Always construct on-chain indicator z-scores with a rolling
# > window, never with a static full-history mean and standard deviation. The check is
# > one line: `df["metric"].mean()` is a look-ahead; `df["metric"].rolling(365).mean()`
# > is not. The test is whether the mean and standard deviation used at date t would
# > have been available to a live system on date t.

# %% [markdown]
# ## Further reading and resources
#
# **On-chain valuation methodology and the metrics used in this module**
#
# - Checkmate (pseudonymous). "Coin Days Destroyed, Liveliness and Reserve Risk."
#   *Glassnode Academy*, 2021. The primary reference for Reserve Risk and HODL bank
#   construction. https://academy.glassnode.com/indicators/liveliness-and-reserve-risk
# - Glassnode Studio metric library. Formal definitions of MVRV, NUPL, HODL waves,
#   Puell Multiple, Miner Position Index and Reserve Risk, with construction notes.
#   https://studio.glassnode.com/
# - Coin Metrics, "State of the Network" research series and documentation for the
#   community API metrics used in this module (CapMVRVCur, SplyCur, IssTotUSD, etc.).
#   https://coinmetrics.io/community-network-data/
# - Dhruv Bansal (Unchained Capital). "Bitcoin Data Science Vol. 1: HODL Waves."
#   *Medium*, 2018. The original HODL wave visualisation and interpretation.
#   https://medium.com/unchained-capital/bitcoin-data-science-pt-1-hodl-waves-7f3501d53f63
# - Murad Mahmudov and David Puell. "Bitcoin Market-Value-to-Realized-Value (MVRV)
#   Ratio." *Medium*, 2018. The original MVRV paper introducing the concept.
#   https://medium.com/adaptivecapital/bitcoin-market-value-to-realized-value-mvrv-ratio-3ebc914dbaee
#
# **Stock-to-flow and its critique**
#
# - PlanB (pseudonymous). "Modelling Bitcoin Value with Scarcity." *Medium*, 2019.
#   The original S2F post with the log-linear regression. Read alongside the critiques.
#   https://medium.com/@100trillionusd/modeling-bitcoins-value-with-scarcity-be0d2d08c2ca
# - Granger, C. W. J. and Newbold, P. (1974). "Spurious Regressions in Econometrics."
#   *Journal of Econometrics* 2(2), 111-120. The original paper on why regressing one
#   trending time series on another produces convincing but spurious results.
#   https://doi.org/10.1016/0304-4076(74)90034-7
# - Engle, R. F. and Granger, C. W. J. (1987). "Co-integration and Error Correction:
#   Representation, Estimation, and Testing." *Econometrica* 55(2), 251-276. The correct
#   methodology for testing long-run relationships between non-stationary series.
#   https://doi.org/10.2307/1913236
# - Coin Metrics. "Cryptoasset Valuation Methods." Research note, 2020. Systematic
#   overview of on-chain valuation models with methodology critique.
#   https://coinmetrics.io/research/
#
# **Miner economics**
#
# - David Puell. "Bitcoin Miner Analysis." 2019. The original Puell Multiple
#   introduction and the basis for the miner economics section.
#   https://medium.com/adaptivecapital/bitcoin-miner-analysis-5b7b6e3db02
# - Difficulty Adjustment. Bitcoin's difficulty adjustment algorithm and its role in
#   miner equilibrium. Bitcoin developer reference:
#   https://developer.bitcoin.org/reference/block_chain.html
#
# **Data quality in on-chain metrics**
#
# - Coin Metrics. "Introducing the CMBI Bitcoin and Ethereum Indexes." 2019.
#   Discussion of entity clustering, exchange-balance attribution and the methodology
#   decisions that affect realised cap and exchange flow metrics.
#   https://coinmetrics.io/research/
# - Chainalysis, "Crypto Crime Report 2023." An accessible overview of on-chain
#   entity labelling methodologies and their limitations.
#   https://go.chainalysis.com/crypto-crime-report.html
#
# **Tools**
#
# - Coin Metrics community API documentation and endpoint reference:
#   https://docs.coinmetrics.io/api/v4
# - Binance spot API documentation (the keyless klines endpoint used for price cross-
#   checks): https://developers.binance.com/docs/binance-spot-api-docs
# - statsmodels ADF test reference:
#   https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html
#
# *Links checked June 2026.*

# %% [markdown]
# ## Recap
#
# Every metric in this module is derived from raw free-tier data rather than taken from a
# vendor at face value. Where the free tier cannot replicate the full UTXO-level
# calculation, the limitation is named, a proxy is built, and the path to the full
# calculation is described.
#
# The six sections trace the arc of the module spec:
#
# 1. **Realised cap and realised price** are the network's cost-basis anchor, derived
#    from MVRV and market cap with no UTXO-level access required.
# 2. **MVRV and the z-score** measure aggregate unrealised P&L as a fraction of
#    realised cap, standardised to the current cycle via a 365-day rolling window.
# 3. **NUPL and supply in profit** translate MVRV into a market psychology read via
#    the five named sentiment zones.
# 4. **Miner economics** (Puell Multiple and exchange flow proxy) measure the forced
#    seller's stress or ease.
# 5. **Supply structure** (liquid versus illiquid, two-band HODL proxy) shows whether
#    patient capital is accumulating or distributing.
# 6. **Stock-to-flow** was built and then criticised with the spurious-regression
#    test: a high R-squared on a log-log regression of two trending series is not evidence
#    of a structural relationship, and the stationarity of the residual is the correct
#    test.
#
# The section on **point-in-time data and look-ahead bias** identified the three specific
# leakage traps for on-chain signals: vendor revisions, rolling-window construction and
# coverage gaps. The look-ahead chart showed the rolling z-score (correct) diverging from
# the static z-score (incorrect) in the period where the difference is largest.
#
# The **valuation board** assembled all metrics into a single dashboard with consistent
# thresholds and a composite score whose weights were presented as a design choice, not an
# optimised result, following the Module 5 composite-scorecard discipline.
