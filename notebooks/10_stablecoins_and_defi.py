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
# # Module 10: Stablecoins and DeFi
#
# **The capital-conditions read.** Before any leveraged crypto position opens, capital has to get into position, and stablecoins are the staging ground. Before any DeFi trade executes, liquidity has to be deployed, and TVL (total value locked), utilisation and borrow rates tell you the price of that deployment. This module reads both signals from free public data. It also tests whether the most-cited "sidelined capital" metric actually predicts anything, rather than just repeating the narrative.
#
# Each concept follows the same arc: analogue, synthetic demonstration, real data, interpretation.
#
# **What we will cover**
# 0. Stablecoin archetypes: fiat-backed, crypto-backed, algorithmic
# 1. Stablecoin supply: the size of the staging ground
# 2. Net issuance flow: how fast is the staging ground being refilled
# 3. Mint/burn dynamics: the issuance signal
# 4. The dry-powder score and its forward-return test
# 5. Chain distribution and the L1-to-L2 migration
# 5a. Multi-chain yield comparison: where does the DeFi carry actually sit?
# 5b. AMM and DEX mechanics: the constant-product pool and stablecoin depth
# 6. Peg stability: are stablecoins actually stable?
# 7. DeFi TVL and lending conditions
# 8. Utilisation and borrow APRs: the cost of leverage
# 9. Liquid-staking yields and the borrow-versus-staking carry spread
# 10. Point-in-time data, look-ahead bias and leakage in DeFi research
# 11. The capital-conditions dashboard
#
# A **Further reading and resources** section at the end collects the canonical papers, books and documentation behind every technique used here.
#
# > **Data:** DeFiLlama public API (stablecoins, TVL, yields -- no key required); Binance public klines for price context. A small committed fixture Parquet under `data/` lets the notebook run offline if the live API is unavailable. Nothing here is investment advice. It is an educational walkthrough of how a research desk monitors capital conditions.
#

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import requests

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA   = Path.cwd().parent / "data";   DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name, bbox_inches="tight")
    return fig

# Title helpers for multi-panel grids. House rule: titled() is for full-width
# single charts only. Small subplots get ONE short title each.
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# ---- Data-mode switch -------------------------------------------------------
# DATA_MODE = "live" fetches from DeFiLlama and caches locally.
# DATA_MODE = "sample" reads the committed fixture Parquet and never hits the network.
DATA_MODE = "live"   # change to "sample" to run fully offline

FIXTURE = DATA / "10_stablecoins_fixture.parquet"
FIXTURE_TVL = DATA / "10_tvl_fixture.parquet"
FIXTURE_YIELDS = DATA / "10_yields_fixture.parquet"

# %%
# --- Fetch helpers -----------------------------------------------------------

LLAMA_BASE  = "https://stablecoins.llama.fi"
LLAMA_API   = "https://api.llama.fi"
YIELDS_API  = "https://yields.llama.fi"
TIMEOUT     = 20

def _get(url, **kwargs):
    """GET with a simple retry on transient failures."""
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=TIMEOUT, **kwargs)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            if attempt == 2:
                raise
            import time; time.sleep(2)


def fetch_stablecoin_history() -> pd.DataFrame:
    """Total stablecoin supply history from DeFiLlama (daily, USD-pegged only)."""
    cache = DATA / "10_stablecoin_history_raw.parquet"
    if cache.exists() and DATA_MODE == "live":
        raw = pd.read_parquet(cache)
    else:
        data = _get(f"{LLAMA_BASE}/stablecoincharts/all")
        rows = []
        for item in data:
            date = pd.Timestamp(int(item["date"]), unit="s", tz="UTC")
            usd  = item.get("totalCirculatingUSD", {}).get("peggedUSD", np.nan)
            rows.append({"date": date, "total_supply_usd": usd})
        raw = pd.DataFrame(rows).set_index("date").sort_index()
        raw = raw[raw.index >= "2019-01-01"]
        raw.to_parquet(cache)
    return raw


def fetch_stablecoins_snapshot() -> pd.DataFrame:
    """Current snapshot: per-coin supply, chain breakdown, peg type and mechanism."""
    cache = DATA / "10_stablecoins_snapshot.parquet"
    if cache.exists() and DATA_MODE == "live":
        return pd.read_parquet(cache)
    data = _get(f"{LLAMA_BASE}/stablecoins?includePrices=true")
    assets = data.get("peggedAssets", [])
    rows = []
    for a in assets:
        circ = a.get("circulating", {}).get("peggedUSD", 0) or 0
        prev_d = a.get("circulatingPrevDay", {}).get("peggedUSD", np.nan) or np.nan
        prev_w = a.get("circulatingPrevWeek", {}).get("peggedUSD", np.nan) or np.nan
        prev_m = a.get("circulatingPrevMonth", {}).get("peggedUSD", np.nan) or np.nan
        if circ < 1e6:
            continue
        rows.append({
            "symbol":      a.get("symbol"),
            "name":        a.get("name"),
            "peg_type":    a.get("pegType"),
            "peg_mech":    a.get("pegMechanism"),
            "supply_usd":  circ,
            "prev_day":    prev_d,
            "prev_week":   prev_w,
            "prev_month":  prev_m,
        })
    df = pd.DataFrame(rows).sort_values("supply_usd", ascending=False).reset_index(drop=True)
    df.to_parquet(cache)
    return df


def fetch_stablecoin_tokens(asset_id: int) -> pd.DataFrame:
    """Daily circulating supply history for one asset (by DeFiLlama numeric id)."""
    data = _get(f"{LLAMA_BASE}/stablecoin/{asset_id}")
    tokens = data.get("tokens", [])
    rows = []
    for t in tokens:
        date = pd.Timestamp(int(t["date"]), unit="s", tz="UTC")
        circ = t.get("circulating", {}).get("peggedUSD", np.nan) or np.nan
        rows.append({"date": date, "supply_usd": circ})
    df = pd.DataFrame(rows).set_index("date").sort_index()
    return df[df.index >= "2019-01-01"]


def fetch_chain_stablecoins() -> pd.DataFrame:
    """Current stablecoin supply breakdown by chain."""
    data = _get(f"{LLAMA_BASE}/stablecoinchains")
    rows = []
    for item in data:
        name  = item.get("name", "Unknown")
        total = item.get("totalCirculatingUSD", {}).get("peggedUSD", 0) or 0
        if total < 1e6:
            continue
        rows.append({"chain": name, "supply_usd": total})
    df = pd.DataFrame(rows).sort_values("supply_usd", ascending=False).reset_index(drop=True)
    return df


def fetch_historical_chain_tvl() -> pd.DataFrame:
    """Total DeFi TVL history across all chains from DeFiLlama."""
    cache = DATA / "10_tvl_history_raw.parquet"
    if cache.exists() and DATA_MODE == "live":
        return pd.read_parquet(cache)
    data = _get(f"{LLAMA_API}/v2/historicalChainTvl")
    rows = [{"date": pd.Timestamp(d["date"], unit="s", tz="UTC"),
             "tvl_usd": d["tvl"]} for d in data]
    df = pd.DataFrame(rows).set_index("date").sort_index()
    df = df[df.index >= "2019-01-01"]
    df.to_parquet(cache)
    return df


def fetch_protocol_tvl(slug: str) -> pd.DataFrame:
    """Historical TVL for one protocol (e.g. 'aave-v3')."""
    data = _get(f"{LLAMA_API}/protocol/{slug}")
    tvl_list = data.get("tvl", [])
    rows = [{"date": pd.Timestamp(d["date"], unit="s", tz="UTC"),
             "tvl_usd": d["totalLiquidityUSD"]} for d in tvl_list]
    df = pd.DataFrame(rows).set_index("date").sort_index()
    return df[df.index >= "2020-01-01"]


def fetch_lending_pools() -> pd.DataFrame:
    """Current snapshot of lending pool APYs, TVL and pool UUIDs from DeFiLlama yields API.

    Returns a DataFrame with a 'pool_id' column so callers can fetch historical
    APY without a second GET to /pools.
    """
    data = _get(f"{YIELDS_API}/pools")
    pools = data.get("data", [])
    rows = []
    for p in pools:
        if p.get("category") != "Lending" and p.get("project","") not in [
            "aave-v3", "aave-v2", "compound-v3", "compound", "morpho-blue"
        ]:
            continue
        rows.append({
            "pool_id":       p.get("pool"),          # UUID for fetch_pool_history()
            "project":       p.get("project"),
            "chain":         p.get("chain"),
            "symbol":        p.get("symbol"),
            "tvl_usd":       p.get("tvlUsd", 0),
            "apy":           p.get("apy", np.nan),
            "apy_base":      p.get("apyBase", np.nan),
            "apy_borrow":    p.get("apyBaseBorrow", np.nan),  # borrower-side APR
        })
    return pd.DataFrame(rows)


def fetch_pool_history(pool_id: str) -> pd.DataFrame:
    """Historical APY + TVL for one yield pool (DeFiLlama pool UUID)."""
    data = _get(f"{YIELDS_API}/chart/{pool_id}")
    rows = []
    for d in data.get("data", []):
        date = pd.Timestamp(d["timestamp"]).tz_convert("UTC")
        rows.append({
            "date":    date,
            "tvl_usd": d.get("tvlUsd"),
            "apy":     d.get("apy"),
            "apy_borrow": d.get("apyBaseBorrow"),   # lender earns 'apy'; borrower pays 'apyBaseBorrow'
        })
    df = pd.DataFrame(rows).set_index("date").sort_index()
    return df


# %%
# --- Load or generate fixture -------------------------------------------------
# The committed fixture covers 2020-2026 so readers without network access can
# still run the analysis section. We only need it for the stablecoin supply history
# (the most expensive fetch). TVL and yields are fetched fresh or from separate caches.

def build_fixture():
    """Generate and commit fixture Parquet from live data."""
    hist = fetch_stablecoin_history()
    hist.to_parquet(FIXTURE)
    tvl = fetch_historical_chain_tvl()
    tvl.to_parquet(FIXTURE_TVL)
    print(f"Fixtures written: {FIXTURE.name}, {FIXTURE_TVL.name}")
    return hist, tvl

if DATA_MODE == "sample" and FIXTURE.exists():
    supply_hist = pd.read_parquet(FIXTURE)
    tvl_hist    = pd.read_parquet(FIXTURE_TVL)
    print("Running in SAMPLE mode -- using committed fixture Parquets.")
else:
    supply_hist = fetch_stablecoin_history()
    tvl_hist    = fetch_historical_chain_tvl()
    # Save fixtures for offline use
    supply_hist.to_parquet(FIXTURE)
    tvl_hist.to_parquet(FIXTURE_TVL)
    print(f"Live data fetched; fixtures saved to data/")

# Strip timezone for matplotlib compatibility (matplotlib < 3.8 struggles with tz-aware)
if supply_hist.index.tz is not None:
    supply_hist.index = supply_hist.index.tz_localize(None)
if tvl_hist.index.tz is not None:
    tvl_hist.index = tvl_hist.index.tz_localize(None)

print(f"Supply history: {len(supply_hist)} daily rows, "
      f"{supply_hist.index[0].date()} to {supply_hist.index[-1].date()}")
print(f"TVL history:    {len(tvl_hist)} daily rows, "
      f"{tvl_hist.index[0].date()} to {tvl_hist.index[-1].date()}")

# Pre-fetch lending pools here so Section 5a (multi-chain yield comparison) can
# use real data. Section 8 re-uses the same variable; fetching it here costs one
# extra API call at the cost of keeping the notebook's execution order consistent.
try:
    lending_pools = fetch_lending_pools()
    print(f"Lending pools fetched: {len(lending_pools)} rows")
except Exception as _lp_exc:
    print(f"Lending pools pre-fetch failed ({_lp_exc}); Section 5a will use synthetic fallback.")
    lending_pools = pd.DataFrame()

# %% [markdown]
# ## 0. Stablecoin archetypes: fiat-backed, crypto-backed, algorithmic
#
# **Before measuring stablecoin supply you need to understand what you are measuring.** Not all stablecoins hold their peg the same way. The three archetypes differ in how the peg is held, how they fail, and what a large supply implies.
#
# ### Archetype 1: Fiat-backed (USDC, USDT)
#
# Think of a cloakroom ticket: you hand in your coat (dollars), receive a numbered ticket (USDT/USDC), and can redeem it for your coat at any time. The issuer holds the coat in a vault. As long as there is a real coat for every ticket, the ticket is worth exactly one coat. The risk is that the cloakroom lies about how many coats it has, or that all ticket holders try to claim their coat at once (a run).
#
# **How the peg is maintained:** Any holder can redeem 1 USDC for $1 from Circle (subject to KYC/fees). If USDC ever trades below $1 on an exchange, an arbitrageur buys it cheaply, redeems at par with Circle, and pockets the difference. This redemption arbitrage is fast and keeps the peg tight. USDC held its peg through the FTX collapse (Nov 2022) because Circle's reserves were unaffected. It briefly depegged during the SVB weekend (March 2023) because $3.3bn of reserves were held at SVB. The intra-day low on Curve and other DEXs reached ~$0.87; the Binance daily closing price troughed at approximately $0.96. Reserve quality matters as much as reserve quantity.
#
# ### Archetype 2: Crypto-over-collateralised (DAI, LUSD)
#
# The mechanism works like a pawnbroker loan: you deposit ETH worth $150 into a Collateralised Debt Position (CDP), borrow $100 of DAI, and the pawnbroker (the smart contract) holds your ETH as collateral. If ETH falls enough that your collateral is worth only $110, the protocol automatically sells your ETH (liquidates you) to repay the loan and stay solvent. The over-collateralisation ratio (150% here) is the safety margin against price moves.
#
# **How the peg is maintained:** DAI trades above $1 when demand is high (e.g. after risk-off events). The protocol responds by raising the stability fee (the borrow rate), making new DAI more expensive to mint, which reduces supply until parity returns. DAI trades below $1 when there is over-supply; the protocol again raises the stability fee, making new DAI more expensive to mint and encouraging borrowers to repay (burning DAI), which contracts supply until parity returns. The "health factor" $H = V_{collateral} / V_{debt_{min}}$ triggers liquidation when $H < 1$.
#
# **Why liquidation cascades matter:** If ETH drops sharply, many CDPs hit their liquidation threshold at the same time. The protocol sells their ETH collateral, which drives ETH lower, which triggers more liquidations: a feedback loop. This is the DeFi version of a margin-call cascade and the main systemic risk of crypto-backed stablecoins (Qin et al., 2021).
#
# ### Archetype 3: Algorithmic (UST, FRAX)
#
# The Terra/Luna protocol maintained UST's peg like a central bank that can only print its own currency: to mint 1 UST you burned $1 of LUNA; to burn 1 UST you received $1 of LUNA. When demand for UST fell, holders redeemed for LUNA, but the newly minted LUNA diluted LUNA's price, which reduced the collateral value of new UST, which caused more redemptions: a death spiral. UST lost its peg in May 2022, falling from $1 to near zero in 72 hours and destroying approximately $40bn in market capitalisation.
#
# The key lesson: algorithmic stablecoins can hold a peg in equilibrium but are acutely vulnerable to confidence shocks, because the "collateral" is the market value of a token that itself depends on confidence in the system.
#
# **Key takeaway.** When you see "total stablecoin supply" rising, the composition matters. A rise driven by fiat-backed USDC minting is genuinely new fiat entering crypto. A rise in DAI could be internal leverage recycling: ETH is locked as collateral, DAI is minted and redeployed into DeFi, and no new fiat is involved. A rise in an algorithmic coin is the most fragile form of supply expansion.
#
# ### The on-chain inflows vs issuance conflation -- a critical misconception
#
# **Rising stablecoin supply does not always mean new fiat. Three processes look identical in the aggregate number but have opposite implications.**
#
# | Source | What happens | New fiat? | Dry-powder claim |
# |---|---|---|---|
# | USDC minted by institutional buyer | Wire transfer to Circle; USDC printed on-chain | Yes | Valid |
# | USDT printed to Tron | Tether issues new USDT for EM remittance / offshore | Usually yes, but not crypto speculation | Weak |
# | DAI minted against ETH collateral | Borrower locks ETH, receives DAI to redeploy in DeFi | No (internal leverage) | Invalid -- this is existing crypto capital recycled |
#
# **Why it matters.** Suppose the supply increase is mostly DAI minting during a bull market. Then the "dry-powder" is actually leveraged ETH exposure, not new fiat waiting on the sidelines. The next price shock does not release this "powder" into the market. Instead it triggers a liquidation cascade that destroys supply, rather than converting it to risk-asset bids. The composition breakdown in the taxonomy chart (Section 0, above) is the first-order check: track the fiat-backed vs crypto-backed split over time, not just the total.
#

# %%
# --- Fetch snapshot and plot supply breakdown by peg mechanism ----------------
snap = fetch_stablecoins_snapshot()

# Normalise peg_mech labels for readability
mech_map = {
    "fiat-backed":            "Fiat-backed",
    "crypto-backed":          "Crypto-backed",
    "algorithmic":            "Algorithmic",
    "fiat-backed algorithmic":"Hybrid (fiat+algo)",
}
snap["mech_label"] = snap["peg_mech"].map(mech_map).fillna(snap["peg_mech"].fillna("Other"))

# Aggregate by mechanism
by_mech = (snap.groupby("mech_label")["supply_usd"]
           .sum()
           .sort_values(ascending=False))

# Top 12 coins for the bar
top12 = snap.head(12).copy()
top12["supply_bn"] = top12["supply_usd"] / 1e9

# Colour by mech
MECH_COL = {
    "Fiat-backed":           PALETTE["blue"],
    "Crypto-backed":         PALETTE["teal"],
    "Algorithmic":           PALETTE["red"],
    "Hybrid (fiat+algo)":    PALETTE["amber"],
    "Other":                 PALETTE["grey"],
}
bar_cols = top12["mech_label"].map(MECH_COL).fillna(PALETTE["grey"])

fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")

ax0 = axes[0]
bars = ax0.barh(top12["symbol"][::-1], top12["supply_bn"][::-1],
                color=bar_cols.values[::-1])
ax0.set_xlabel("Supply (USD billion)")
panel(ax0, "Top 12 stablecoins by supply")
# legend patches
patches = [mpatches.Patch(color=v, label=k) for k, v in MECH_COL.items()
           if k in bar_cols.values]
ax0.legend(handles=patches, loc="lower right", fontsize=9)

ax1 = axes[1]
pie_cols = [MECH_COL.get(m, PALETTE["grey"]) for m in by_mech.index]
wedges, texts, autotexts = ax1.pie(
    by_mech.values,
    labels=by_mech.index,
    autopct="%1.1f%%",
    colors=pie_cols,
    startangle=90,
    pctdistance=0.75,
)
for t in autotexts:
    t.set_fontsize(9)
panel(ax1, "Supply share by peg mechanism")

gtitle(fig, "Stablecoin taxonomy: supply by peg mechanism (DeFiLlama snapshot)")
save(fig, "10_stablecoin_taxonomy.png"); plt.show()

print("\nSupply by peg mechanism:")
for mech, val in by_mech.items():
    pct = val / by_mech.sum() * 100
    print(f"  {mech:<25}: ${val/1e9:.1f}bn  ({pct:.1f}%)")

# %% [markdown]
# **What to look for.** Fiat-backed dominance (typically >80%) means the supply signal is mostly a measure of real fiat on-ramp. A rising crypto-backed share during a bull market suggests internal leverage is being stacked on top of existing crypto collateral: more fragile than fiat-backed growth, and more correlated with a forced unwind in a downturn. An algorithmic share above a few percent is a red flag for systemic stability.
#

# %% [markdown]
# ## 1. Stablecoin supply: the size of the staging ground
#
# **Stablecoins are the waiting room for risk capital.** Like a bank current account, the balance shows how much capital is parked and ready but not yet committed. The level alone cannot tell you whether it is rising because savings are up, because deployment is being planned, or because risk is being avoided. The directional signal comes from flow, not stock. Stablecoin supply is the crypto equivalent: the aggregate balance in the "waiting" state, before it becomes a position.
#
# Total USD-pegged stablecoin supply started 2020 below $20 billion. It grew rapidly through the bull of 2021 (peaking near $170 billion at the LUNA collapse in May 2022), contracted sharply in the 2022 bear, and then resumed growth in 2023-2024 as ETF flows and institutional adoption picked up. The series has a clear structural uptrend overlaid with cyclical oscillations.
#
# **Key takeaway.** Total supply gives you the *level* of sidelined capital, not its direction of intention. The directional signal comes from net issuance flow and mint/burn dynamics (Sections 2 and 3).
#

# %%
# --- Chart 1: total stablecoin supply history ---------------------------------
btc = get_klines("BTCUSDT", interval="1d", start="2019-01-01")
# Strip timezone for matplotlib compatibility
if btc.index.tz is not None:
    btc.index = btc.index.tz_localize(None)

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

ax0 = axes[0]
sup_bn = supply_hist["total_supply_usd"] / 1e9
ax0.fill_between(sup_bn.index, sup_bn.values,
                 color=PALETTE["blue"], alpha=0.25, linewidth=0)
ax0.plot(sup_bn.index, sup_bn.values, color=PALETTE["blue"], linewidth=1.4)
ax0.set_ylabel("USD billion")
panel(ax0, "Total USD-pegged stablecoin supply")

ax1 = axes[1]
# Align BTC to supply history date range
btc_align = btc["close"].reindex(sup_bn.index, method="nearest")
ax1.semilogy(btc_align.index, btc_align.values, color=PALETTE["amber"], linewidth=1.2)
ax1.set_ylabel("BTC price (log, USD)")
panel(ax1, "BTC/USD (log scale, for context)")
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

gtitle(fig, "Stablecoin supply and BTC price (DeFiLlama + Binance, daily)")
save(fig, "10_supply_history.png"); plt.show()

latest_supply = sup_bn.iloc[-1]
peak_supply   = sup_bn.max()
print(f"Current total supply : ${latest_supply:.1f}bn")
print(f"All-time peak supply : ${peak_supply:.1f}bn  ({sup_bn.idxmax().date()})")

# %% [markdown]
# ## 2. Net issuance flow: how fast is the staging ground being refilled
#
# **Distinguishing stock from flow.** Total supply is the stock: how much is sitting in reserve. Net issuance is the flow: whether the reserve is being filled or drained. Two stablecoin markets at the same supply level can be in opposite states if one is minting fast and the other is quietly contracting.
#
# ### What "velocity" actually means -- and why this section does not measure it
#
# In monetary economics, **velocity** is defined as:
#
# $$V = \frac{T}{M}$$
#
# where $T$ is the total value of transactions (coins transferred on-chain) and $M$ is the circulating supply. A high velocity means each coin is being transferred many times: the staging ground is actively turning over. A low velocity means coins are sitting idle.
#
# **Why the DeFiLlama API cannot provide true velocity:** The stablecoin history endpoint returns daily supply levels, not transfer volumes. True transfer volume requires on-chain event data (Dune Analytics or Coin Metrics, covered in Module 7). What the DeFiLlama data *can* measure is the net daily change in supply, which is issuance (minting minus burning): a flow metric, but not the same as turnover.
#
# ### Net issuance flow: the metric we compute
#
# The week-on-week net issuance rate, normalised by lagged supply, is:
#
# $$\text{net\_issue}_t = \frac{S_t - S_{t-7}}{S_{t-7}}$$
#
# where $S_t$ is total stablecoin supply at day $t$. This measures **supply momentum**: how fast fresh capital is being minted into or burned out of the system.
#
# The supply level has grown 10x since 2020. To make the metric comparable across time, we convert it to a rolling z-score (a value's distance from its recent mean, in standard deviations):
#
# $$z_{\text{issue},t} = \frac{\text{net\_issue}_t - \mu_{t,90}}{\sigma_{t,90}}$$
#
# where $\mu_{t,90}$ and $\sigma_{t,90}$ are the mean and standard deviation computed over the 90 calendar days ending at $t$ (point-in-time, no look-ahead).
#
# > **Naming note.** What we compute here is *net issuance flow*, a supply-change rate, not velocity in the monetary-economics sense. A rising issuance z-score means new capital is entering (minting exceeds burning); a high velocity would mean existing coins are circulating more actively. Both are useful signals, but they are different signals. Section 6 (peg stability) uses Binance price data and is where turnover-related stress signals appear.
#

# %%
# --- Compute net issuance flow and z-scores -----------------------------------
# We use rolling 4-week supply change (net issuance) as a supply-momentum proxy.
# True velocity requires transfer volume data not available from DeFiLlama directly.

sup = supply_hist["total_supply_usd"].copy()
sup = sup[sup > 0].dropna()

# Week-on-week change (net issuance)
sup_wow   = sup.diff(7)                   # 7-day change in supply
net_issue = sup_wow / sup.shift(7)        # normalised by lagged supply

# Rolling z-score of supply level (90-day window) -- used for dry-powder score later
roll_mu   = sup.rolling(90).mean()
roll_std  = sup.rolling(90).std()
supply_z  = (sup - roll_mu) / roll_std

# Issuance activity z-score (proxy for supply momentum)
issue_mu  = net_issue.rolling(90).mean()
issue_std = net_issue.rolling(90).std()
issue_z   = (net_issue - issue_mu) / issue_std

print("Supply z-score (most recent)  :", round(supply_z.iloc[-1], 2))
print("Issuance activity z (recent)  :", round(issue_z.iloc[-1], 2))

# %% [markdown]
# **What to look for.** A supply z-score above +1.5 has historically accompanied strong capital on-ramp (late 2020, early 2021, late 2023). A supply z-score below -1.5 has corresponded to bear-market de-risking (mid 2022). Watch for the issuance z-score turning sharply negative while supply z stays high: the inflow has stopped but the stock has not yet deflated, which is sometimes a precursor to a drawdown.
#

# %%
# --- Chart 2: supply z-score and net issuance flow ---------------------------
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

ax0 = axes[0]
ax0.plot(supply_z.index, supply_z.values, color=PALETTE["blue"], linewidth=1.2)
ax0.axhline(1.5, color=PALETTE["green"], linewidth=0.9, linestyle="--", label="+1.5σ")
ax0.axhline(-1.5, color=PALETTE["red"],  linewidth=0.9, linestyle="--", label="-1.5σ")
ax0.axhline(0, color=PALETTE["grey"], linewidth=0.6, linestyle=":")
ax0.legend(loc="upper left"); ax0.set_ylabel("z-score")
panel(ax0, "Stablecoin supply: 90-day rolling z-score")

ax1 = axes[1]
pos = net_issue.clip(lower=0)
neg = net_issue.clip(upper=0)
ax1.fill_between(pos.index, pos * 100, color=PALETTE["green"], alpha=0.7, label="net minting (+)")
ax1.fill_between(neg.index, neg * 100, color=PALETTE["red"],   alpha=0.7, label="net burning (-)")
ax1.axhline(0, color=PALETTE["grey"], linewidth=0.6)
ax1.legend(loc="upper left"); ax1.set_ylabel("7-day net issuance (% of supply)")
panel(ax1, "Net 7-day issuance: minting vs burning (supply momentum, NOT velocity)")
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

gtitle(fig, "Supply z-score and net issuance flow (DeFiLlama, 90-day window)")
save(fig, "10_supply_z_issuance.png"); plt.show()

# %% [markdown]
# ## 3. Mint/burn dynamics: the issuance signal
#
# **Minting and burning are the tap and drain of the stablecoin system.** Supply is the water level; minting fills it; burning drains it. Whether the level is rising depends on both, not just the tap. A rising water level during a heavy drain means the tap is running very fast: strong demand even against outflows. A falling level with both tap and drain active means the drain is winning.
#
# Studying mint/burn dynamics independently of the net level reveals the *gross* activity. High gross minting and burning at the same time suggests active recycling of capital across protocols, even if the net level is flat. Quiet minting into a flat level suggests genuine accumulation. A sudden spike in burning with no offsetting minting is the clearest risk-off signal the stablecoin data provides.
#
# The **mint-to-burn ratio** over a 30-day rolling window is:
#
# $$M_{30} = \frac{\sum_{i=0}^{29} \max(\Delta S_{t-i},\, 0)}{\sum_{i=0}^{29} \max(-\Delta S_{t-i},\, 0)}$$
#
# where $\Delta S_t = S_t - S_{t-1}$ is the daily supply change. A ratio above 1 means minting outpaces burning (net expansion); below 1 means burning dominates (net contraction).
#
# We compute these from the daily supply history. The first difference gives net issuance; separating positive from negative differences gives the mint and burn components. This is an approximation: the true mint/burn split requires on-chain transfer event data (Dune free tier, covered in Module 8), but the daily supply change is a clean and freely available proxy.
#

# %%
# --- Compute mint / burn components and streaks -------------------------------
# Treat positive daily change as minting, negative as burning
daily_change  = sup.diff(1)
daily_mint    = daily_change.clip(lower=0)
daily_burn    = daily_change.clip(upper=0).abs()

# Rolling 30-day totals
mint_30  = daily_mint.rolling(30).sum()
burn_30  = daily_burn.rolling(30).sum()
mint_burn_ratio = mint_30 / burn_30.replace(0, np.nan)   # > 1 = net expansion

# Consecutive minting / burning streaks
def streak_sign(series):
    """Return signed streak length at each date (+ = minting days in a row, - = burning)."""
    signs = np.sign(series.fillna(0))
    streak = []
    current = 0
    for s in signs:
        if s == 0:
            streak.append(0); current = 0
        elif current == 0 or np.sign(current) == s:
            current += s; streak.append(int(current))
        else:
            current = s; streak.append(int(current))
    return pd.Series(streak, index=series.index)

streaks = streak_sign(daily_change)

# Summary stats
largest_mint_week = daily_mint.rolling(7).sum().nlargest(5)
largest_burn_week = daily_burn.rolling(7).sum().nlargest(5)

print("Largest 7-day minting periods (USD bn):")
for dt, v in largest_mint_week.items():
    print(f"  {dt.date()}: +${v/1e9:.1f}bn")

print("\nLargest 7-day burning periods (USD bn):")
for dt, v in largest_burn_week.items():
    print(f"  {dt.date()}: -${v/1e9:.1f}bn")

# %%
# --- Chart 3: mint/burn 30-day totals and ratio ------------------------------
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

ax0 = axes[0]
ax0.fill_between(mint_30.index,  mint_30/1e9, color=PALETTE["green"], alpha=0.7, label="30-day mint")
ax0.fill_between(burn_30.index, -burn_30/1e9, color=PALETTE["red"],   alpha=0.7, label="30-day burn")
ax0.axhline(0, color=PALETTE["grey"], linewidth=0.6)
ax0.set_ylabel("USD billion"); ax0.legend(loc="upper left")
panel(ax0, "Rolling 30-day mint and burn (proxied from daily supply change)")

ax1 = axes[1]
ax1.plot(mint_burn_ratio.index, mint_burn_ratio.values,
         color=PALETTE["teal"], linewidth=1.2)
ax1.axhline(1.0, color=PALETTE["grey"], linewidth=0.9, linestyle="--", label="parity (1.0)")
ax1.axhline(2.0, color=PALETTE["green"], linewidth=0.7, linestyle=":", label="2x expansion")
ax1.axhline(0.5, color=PALETTE["red"],  linewidth=0.7, linestyle=":", label="0.5x contraction")
ax1.legend(loc="upper left"); ax1.set_ylabel("30-day mint / burn ratio")
panel(ax1, "Mint-to-burn ratio: > 1 = net expansion, < 1 = net contraction")
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

gtitle(fig, "Stablecoin mint and burn dynamics (30-day rolling, DeFiLlama)")
save(fig, "10_mint_burn.png"); plt.show()

# %% [markdown]
# **Key takeaway.** The mint-to-burn ratio is a cleaner directional signal than the raw supply level because it removes the upward structural trend. A ratio persistently above 2 has accompanied strong bull-market accumulation; a ratio below 0.5 has marked the most intense bear-market de-risking. Ratio crossings of 1.0 from above are worth flagging in any capital-conditions monitor.
#
# Watch three things: (1) the ratio trend over the last 30 days compared to 90 days ago; (2) any week in the top-10 largest burn events by size, which typically marks a forced de-risk event; (3) the current streak length as a momentum read.
#

# %%
# --- Chart 4: issuance streaks -----------------------------------------------
fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
pos_streak = streaks.clip(lower=0)
neg_streak = streaks.clip(upper=0)
ax.fill_between(pos_streak.index, pos_streak.values, color=PALETTE["green"], alpha=0.7, label="minting streak (days)")
ax.fill_between(neg_streak.index, neg_streak.values, color=PALETTE["red"],   alpha=0.7, label="burning streak (days)")
ax.axhline(0, color=PALETTE["grey"], linewidth=0.6)
ax.set_ylabel("Consecutive days"); ax.legend(loc="upper left")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
titled(ax, "Stablecoin issuance streaks", "consecutive minting or burning days")
save(fig, "10_issuance_streaks.png"); plt.show()

current_streak = int(streaks.iloc[-1])
print(f"Current streak: {current_streak:+d} days ({'minting' if current_streak > 0 else 'burning'})")

# %% [markdown]
# ## 4. The dry-powder score and its forward-return test
#
# **The dry-powder narrative: supply up, velocity down = capital in waiting.** The argument is appealing. If supply is high relative to history (lots of stablecoins exist) but activity is low (they are not moving), then investors are on the sidelines ready to deploy, and a catalyst should release that capital into risk assets, driving prices up. This narrative is extremely common in crypto commentary.
#
# The honest question, the one a desk actually asks, is: *does the metric predict anything?* We test it explicitly rather than repeat the narrative.
#
# ### The dry-powder score
#
# The composite score combines a supply z-score and a supply-momentum z-score:
#
# $$d_t = z_{\text{supply},t} - z_{\text{issue},t}$$
#
# where:
#
# $$z_{\text{supply},t} = \frac{S_t - \mu_{t,90}}{\sigma_{t,90}}, \qquad
# z_{\text{issue},t} = \frac{r_t - \mu_{r,t,90}}{\sigma_{r,t,90}}$$
#
# and $r_t = (S_t - S_{t-7})/S_{t-7}$ is the 7-day net issuance rate. Both means ($\mu$) and standard deviations ($\sigma$) are computed over the rolling 90-day window ending at $t$: strictly point-in-time, with no look-ahead.
#
# A high $d_t$ (high supply z, low issuance z) signals the "sidelined capital" condition. We then test whether $d_t > $ p75 predicts positive BTC forward returns over the next 30 days.
#
# ### Statistical test: non-overlapping windows
#
# The 30-day forward return creates overlapping observations: adjacent days share 29 of their 30-day windows. A standard t-test on overlapping windows produces anti-conservative p-values (it understates uncertainty). To avoid this we use **non-overlapping 30-day blocks**, then confirm with a **permutation test** that does not assume normality.
#
# **Why test it yourself before repeating it.** An untested narrative is an unpriced risk. If the metric works, you have a signal. If it does not, you have avoided a costly mistake. The academic literature on style factors makes exactly this point: ex-post explanation sounds compelling but is often indistinguishable from noise after correcting for multiple testing (Harvey, Liu & Zhu, 2016).
#

# %%
# --- Construct dry-powder score on synthetic data first (illustrative) --------
# Show the idea on a perfectly designed synthetic series before testing on real data.

rng = np.random.default_rng(42)
n_syn = 500
dates_syn = pd.date_range("2020-01-01", periods=n_syn, freq="D")

# Synthetic supply: slow structural trend + cycles (mirrors real supply-like shape)
trend_syn   = np.linspace(0, 2, n_syn)
cycle_syn   = 1.5 * np.sin(np.linspace(0, 6 * np.pi, n_syn))
noise_syn   = rng.normal(0, 0.3, n_syn)
supply_z_syn = trend_syn + cycle_syn + noise_syn

# Synthetic activity: inversely correlated with supply cycles
activity_z_syn = -1.2 * cycle_syn + rng.normal(0, 0.5, n_syn)

dp_score_syn = supply_z_syn - activity_z_syn    # the dry-powder score

# Synthetic forward returns: positively correlated with dp_score (we designed it that way)
# Use np.roll for the shift on a numpy array; NaN-fill the wrap-around
dp_shifted = np.roll(dp_score_syn, -30).astype(float)
dp_shifted[-30:] = np.nan
fwd_ret_syn = 0.03 * dp_shifted + rng.normal(0, 0.15, n_syn)

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")

panel(axes[0], "Synthetic supply z-score and activity z-score (illustrative)")
axes[0].plot(dates_syn, supply_z_syn,  color=PALETTE["blue"],  linewidth=1.0, label="supply z")
axes[0].plot(dates_syn, activity_z_syn,color=PALETTE["amber"], linewidth=1.0, label="activity z")
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.6, linestyle=":")
axes[0].legend(loc="upper left")

panel(axes[1], "Dry-powder score = supply z minus activity z")
axes[1].fill_between(dates_syn, dp_score_syn,
                     where=dp_score_syn > 1.5, color=PALETTE["green"], alpha=0.6, label="score > 1.5")
axes[1].fill_between(dates_syn, dp_score_syn,
                     where=dp_score_syn <= 1.5, color=PALETTE["blue"], alpha=0.3)
axes[1].axhline(1.5, color=PALETTE["green"], linewidth=0.8, linestyle="--")
axes[1].axhline(0,   color=PALETTE["grey"],  linewidth=0.6, linestyle=":")
axes[1].legend(loc="upper left")

panel(axes[2], "30-day forward return (by construction: positively correlated here)")
fwd_colors = [PALETTE["green"] if v > 0 else PALETTE["red"] for v in np.nan_to_num(fwd_ret_syn)]
axes[2].bar(dates_syn, np.nan_to_num(fwd_ret_syn) * 100, color=fwd_colors,
            alpha=0.6, width=1)
axes[2].set_ylabel("% return")

gtitle(fig, "Dry-powder score on SYNTHETIC data (illustrative -- by construction it works)")
save(fig, "10_dry_powder_synthetic.png"); plt.show()

# %% [markdown]
# On the synthetic series, the dry-powder score peaks roughly when supply is elevated and activity is depressed: the narrative at its best. Forward returns are positively correlated by construction, and the mechanism is clear. Now we run the same test on real data and let the data decide.
#

# %%
# --- Dry-powder score on real data -------------------------------------------
# Align supply z and issuance z to the BTC price series for the forward-return test

# Build aligned frame
aligned = pd.DataFrame({
    "supply_z":  supply_z,
    "issue_z":   issue_z,
    "btc":       btc["close"].resample("D").last(),
}).dropna()

# Compute BTC 30-day forward log-return
aligned["btc_fwd30"] = np.log(aligned["btc"].shift(-30) / aligned["btc"])

# Dry-powder score
aligned["dp_score"] = aligned["supply_z"] - aligned["issue_z"]

# Identify "high dry-powder" spikes: score in top quartile
dp75 = aligned["dp_score"].quantile(0.75)
aligned["high_dp"] = aligned["dp_score"] > dp75

# ---- Non-overlapping 30-day windows ----------------------------------------
# Step through the aligned series in stride-30 blocks to get independent observations.
stride = 30
idx_nooverlap = aligned.index[::stride]
non_ol = aligned.loc[idx_nooverlap].dropna(subset=["btc_fwd30"])

cond_high = non_ol.loc[non_ol["high_dp"], "btc_fwd30"]
cond_low  = non_ol.loc[~non_ol["high_dp"], "btc_fwd30"]

mean_high   = cond_high.mean()
mean_low    = cond_low.mean()
median_high = cond_high.median()
median_low  = cond_low.median()
win_rate_high = (cond_high > 0).mean()
win_rate_low  = (cond_low  > 0).mean()

# Two-sample t-test on non-overlapping blocks
from scipy import stats
t_stat, p_val_ttest = stats.ttest_ind(cond_high, cond_low)

# Permutation test (5000 permutations) -- does not assume normality
# Guard: if either group is empty the permutation result is degenerate
if len(cond_high) == 0 or len(cond_low) == 0:
    obs_diff = np.nan
    p_val_perm = np.nan
    perm_diffs = np.array([])
else:
    rng_perm = np.random.default_rng(0)
    obs_diff = mean_high - mean_low
    n_perm = 5000
    perm_diffs = np.empty(n_perm)
    combined_arr = np.concatenate([cond_high.values, cond_low.values])
    n_high = len(cond_high)
    for i in range(n_perm):
        perm = rng_perm.permutation(combined_arr)
        perm_diffs[i] = perm[:n_high].mean() - perm[n_high:].mean()
    p_val_perm = np.mean(np.abs(perm_diffs) >= np.abs(obs_diff))

print("=== Dry-Powder Score: Forward-Return Test (non-overlapping windows) ===")
print(f"Score threshold (p75): {dp75:.2f}")
print(f"Non-overlapping blocks: n_high={len(cond_high)}, n_low={len(cond_low)}")
print()
print(f"{'Condition':<25} {'Mean 30d ret':>12} {'Median':>9} {'Win rate':>10} {'N':>6}")
print("-" * 65)
print(f"{'High dry-powder':<25} {mean_high*100:>11.1f}%  {median_high*100:>8.1f}%  {win_rate_high:>9.1%}  {len(cond_high):>5}")
print(f"{'Not high dry-powder':<25} {mean_low*100:>11.1f}%  {median_low*100:>8.1f}%  {win_rate_low:>9.1%}  {len(cond_low):>5}")
print()
print(f"Two-sample t-test (non-overlapping): t = {t_stat:.2f}, p = {p_val_ttest:.3f}")
print(f"Permutation test (5000 perms):        p = {p_val_perm:.3f}" if not np.isnan(p_val_perm) else "Permutation test: N/A (insufficient data)")
print()
if np.isnan(p_val_perm):
    verdict = "INCONCLUSIVE: insufficient non-overlapping observations to run the forward-return test (check data alignment)."
elif p_val_perm < 0.05 and mean_high > mean_low:
    verdict = "PREDICTIVE: High dry-powder is associated with better forward returns (permutation p<0.05)."
elif p_val_perm < 0.05 and mean_high < mean_low:
    verdict = "CONTRARIAN: High dry-powder is associated with WORSE forward returns (permutation p<0.05)."
else:
    verdict = f"NOISE: No statistically significant difference (permutation p={p_val_perm:.3f}). Narrative unconfirmed."
print(f"Verdict: {verdict}")


# %%
# --- Chart 5: dry-powder score vs BTC forward returns (real data) -----------
# verdict computed above; figure title uses the live result, not a pre-baked string.
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

ax0 = axes[0]
ax0.fill_between(aligned.index, aligned["dp_score"],
                 where=aligned["dp_score"] > dp75,
                 color=PALETTE["green"], alpha=0.6, label=f"high dry-powder (>{dp75:.1f})")
ax0.fill_between(aligned.index, aligned["dp_score"],
                 where=aligned["dp_score"] <= dp75,
                 color=PALETTE["blue"], alpha=0.3)
ax0.axhline(dp75, color=PALETTE["green"], linewidth=0.8, linestyle="--")
ax0.axhline(0, color=PALETTE["grey"], linewidth=0.6, linestyle=":")
ax0.set_ylabel("z-score composite"); ax0.legend(loc="upper left")
panel(ax0, "Dry-powder score (supply z minus issuance activity z, real data)")

ax1 = axes[1]
fwd = aligned["btc_fwd30"].dropna()
ax1.bar(fwd.index, fwd.values * 100,
        color=np.where(fwd.values > 0, PALETTE["green"], PALETTE["red"]),
        alpha=0.55, width=1)
ax1.axhline(0, color=PALETTE["grey"], linewidth=0.6)
ax1.set_ylabel("BTC 30-day forward log-return (%)")
panel(ax1, "BTC 30-day forward log-return (look-forward, not tradeable as shown)")
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

verdict_label = verdict.split(":")[0]
gtitle(fig, f"Dry-powder deployment test on real data -- verdict: {verdict_label}")
save(fig, "10_dry_powder_real.png"); plt.show()

# %% [markdown]
# **What to look for.** Report the verdict as computed above, not as expected. If the result is NOISE or CONTRARIAN, that is a useful finding: it means repeating the narrative in a research note without testing it first is exactly the mistake this module is designed to prevent. The test uses non-overlapping 30-day windows (independent observations) and a permutation test that does not require normality. Both are more conservative than the naive overlapping-window t-test. A production version would also apply a multiple-testing correction if this score is one of many candidates tested.
#

# %% [markdown]
# ## 5. Chain distribution and the L1-to-L2 migration
#
# **Where stablecoins sit tells you where activity is.** The chain distribution answers three questions a capital-conditions desk needs.
#
# First, it shows where deployment pressure is building. A chain whose stablecoin share is rising relative to its TVL share has incoming capital ahead of its DeFi absorption capacity. Second, it reveals cross-chain arbitrage opportunities: yield differences between chains are a function of supply/demand ratios for stablecoins on each chain. Third, it is the clearest empirical evidence on the "L2 migration" narrative: has it actually happened in the data, or is Ethereum still dominant?
#

# %%
# --- Fetch chain breakdown (snapshot) ----------------------------------------
chain_snap = fetch_chain_stablecoins()

# Classify L1 vs L2 (coarse: well-known L2s and sidechains)
L2_NAMES = {
    "Arbitrum", "Optimism", "Base", "Polygon", "zkSync Era", "Linea",
    "Scroll", "Mantle", "Blast", "Starknet", "Polygon zkEVM",
    "Avalanche", "BSC"   # not technically L2s but often grouped as "non-ETH L1"
}
chain_snap["tier"] = chain_snap["chain"].apply(
    lambda x: "L2 / sidechain" if x in L2_NAMES else ("Ethereum L1" if x == "Ethereum" else "Other L1")
)
tier_totals = chain_snap.groupby("tier")["supply_usd"].sum().sort_values(ascending=False)

# Top 10 chains
top10 = chain_snap.head(10).copy()
top10["supply_bn"] = top10["supply_usd"] / 1e9
top10["share_pct"] = top10["supply_usd"] / top10["supply_usd"].sum() * 100

print("Top 10 chains by stablecoin supply:")
print(top10[["chain", "supply_bn", "share_pct"]].to_string(index=False, float_format="%.1f"))
print()
print("Supply by tier:")
for tier, val in tier_totals.items():
    pct = val / chain_snap["supply_usd"].sum() * 100
    print(f"  {tier:<20}: ${val/1e9:.1f}bn  ({pct:.1f}%)")

# %%
# --- Chart 6: chain distribution bar chart -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")

ax0 = axes[0]
colours = [PALETTE["blue"] if c == "Ethereum" else
           PALETTE["teal"] if c in L2_NAMES else
           PALETTE["grey"] for c in top10["chain"]]
bars = ax0.barh(top10["chain"][::-1], top10["supply_bn"][::-1], color=colours[::-1])
ax0.set_xlabel("Stablecoin supply (USD billion)")
panel(ax0, "Top 10 chains by stablecoin supply")
ax0.spines["left"].set_visible(False)

ax1 = axes[1]
tier_vals = tier_totals / 1e9
tier_cols = [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"]]
wedges, texts, autotexts = ax1.pie(
    tier_vals.values,
    labels=tier_vals.index,
    autopct="%1.1f%%",
    colors=tier_cols[:len(tier_vals)],
    startangle=90,
    pctdistance=0.75
)
for t in autotexts:
    t.set_fontsize(10)
panel(ax1, "Supply by tier (current snapshot)")

gtitle(fig, "Stablecoin chain distribution (DeFiLlama snapshot)")
save(fig, "10_chain_distribution.png"); plt.show()

# %% [markdown]
# **Key takeaway.** The chain distribution answers the question "where is the capital?" at a given moment. The L2 migration is real: Ethereum no longer holds as dominant a share as it did in 2020, when nearly all stablecoin supply was on mainnet. Arbitrum, Base and Optimism now hold material shares. But Ethereum's absolute supply has still grown, so the migration is additive rather than substitutive: the L2s are absorbing new capital inflows rather than drawing down the Ethereum stock.
#

# %% [markdown]
# ## 5a. Multi-chain yield comparison: where does the DeFi carry actually sit?
#
# **Stablecoins on different chains earn different yields for the same risk.** Aave v3 USDC on Arbitrum has consistently yielded more than the same pool on Ethereum mainnet. The gap reflects a supply/demand imbalance for stablecoin credit on each chain: where borrowing demand exceeds local deposit supply, rates are higher, and capital flows there until the spread compresses.
#
# **Why this matters for capital conditions.** If Arbitrum USDC yields are consistently higher than Ethereum mainnet USDC yields, it signals that:
# 1. Demand for stablecoin credit on Arbitrum exceeds local supply (high utilisation).
# 2. New stablecoin supply will be bridged there, compressing yields until parity.
# 3. Any new protocol with a one-off high yield (incentive mining) will attract a transient inflow, followed by a yield collapse and outflow.
#
# A quant desk monitors these spreads to identify where capital is flowing to, and whether a yield differential is structural (real demand) or transient (incentive).
#

# %%
# --- Multi-chain USDC yield comparison (current snapshot) ---------------------
# Use the lending_pools snapshot already fetched (which includes pool_id).
# Compare Aave v3 USDC across Ethereum, Arbitrum and Base as a representative cross.

chain_yield_rows = []
if "lending_pools" in dir() and len(lending_pools):
    usdc_rows_all = lending_pools[
        (lending_pools["project"] == "aave-v3") &
        (lending_pools["symbol"].str.startswith("USDC"))
    ].copy()
    # Add USDT cross-check
    usdt_rows_all = lending_pools[
        (lending_pools["project"] == "aave-v3") &
        (lending_pools["symbol"].str.startswith("USDT"))
    ].copy()
    cross_chain_snap = pd.concat([usdc_rows_all, usdt_rows_all]).dropna(subset=["apy"])
    cross_chain_snap = cross_chain_snap[cross_chain_snap["tvl_usd"] > 5e6].copy()
    cross_chain_snap = cross_chain_snap.sort_values("tvl_usd", ascending=False)
    print("Aave v3 USDC/USDT supply APY by chain (top pools by TVL):")
    print(cross_chain_snap[["chain","symbol","apy","apy_borrow","tvl_usd"]].head(12).to_string(
        index=False, float_format="%.2f"))
    chain_yield_rows = cross_chain_snap.head(12)
else:
    print("Lending pools not available -- generating illustrative synthetic cross-chain snapshot.")
    chain_yield_rows = pd.DataFrame()

# %%
# --- Chart 5a: multi-chain yield comparison bar chart (real + synthetic fallback) --
# If real data is available, use it; otherwise show a clear synthetic illustration.

_synth_used = False
if len(chain_yield_rows) >= 3:
    plot_df = chain_yield_rows.copy()
    plot_df["label"] = plot_df["symbol"] + "\n" + plot_df["chain"]
    plot_df = plot_df.sort_values("apy", ascending=True).reset_index(drop=True)
else:
    # Clearly labelled synthetic fallback for the concept illustration
    _synth_used = True
    synth_chains = ["Ethereum", "Ethereum", "Arbitrum", "Arbitrum", "Base", "Base",
                    "Optimism", "Optimism", "Polygon", "Polygon"]
    synth_syms   = ["USDC","USDT"] * 5
    # Realistic 2024-style yield spreads: L2s slightly higher due to bridging friction
    synth_apys   = [4.2, 4.0, 5.8, 5.5, 6.1, 5.9, 4.9, 4.7, 3.8, 3.6]
    synth_borrows= [6.1, 5.9, 8.2, 8.0, 8.8, 8.5, 7.0, 6.8, 5.5, 5.3]
    synth_tvls   = [3.2e9, 2.1e9, 0.9e9, 0.6e9, 0.7e9, 0.5e9, 0.4e9, 0.3e9, 0.3e9, 0.2e9]
    plot_df = pd.DataFrame({
        "chain": synth_chains, "symbol": synth_syms,
        "apy": synth_apys, "apy_borrow": synth_borrows, "tvl_usd": synth_tvls,
        "label": [f"{s}\n{c}" for s, c in zip(synth_syms, synth_chains)],
    })
    plot_df = plot_df.sort_values("apy", ascending=True).reset_index(drop=True)

CHAIN_COL = {
    "Ethereum": PALETTE["blue"],
    "Arbitrum": PALETTE["teal"],
    "Base":     PALETTE["amber"],
    "Optimism": PALETTE["red"],
    "Polygon":  PALETTE["green"],
}
bar_c = [CHAIN_COL.get(c, PALETTE["grey"]) for c in plot_df["chain"]]

fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")

ax0 = axes[0]
ax0.barh(plot_df["label"], plot_df["apy"], color=bar_c, alpha=0.85,
         label="Supply APY (lender earns)")
if "apy_borrow" in plot_df.columns and plot_df["apy_borrow"].notna().any():
    ax0.barh(plot_df["label"], plot_df["apy_borrow"], color=bar_c, alpha=0.30,
             label="Borrow APR (borrower pays)", left=0)
    # Overlay borrow bar outline
    ax0.barh(plot_df["label"], plot_df["apy_borrow"],
             color="none", edgecolor=[c for c in bar_c], linewidth=1.0, linestyle="--",
             label=None)
ax0.set_xlabel("APY / APR (%)")
ax0.legend(fontsize=9)
src_lbl = "(SYNTHETIC -- illustrative)" if _synth_used else "(Aave v3, DeFiLlama snapshot)"
panel(ax0, f"USDC/USDT supply APY by chain {src_lbl}")

# Scatter: TVL vs supply APY -- reveals yield-per-unit-of-capital tradeoff
ax1 = axes[1]
tvl_bn_s = plot_df["tvl_usd"] / 1e9
sc = ax1.scatter(tvl_bn_s, plot_df["apy"], c=bar_c, s=80, zorder=5, alpha=0.9)
for _, row in plot_df.iterrows():
    ax1.annotate(row["label"], xy=(row["tvl_usd"] / 1e9, row["apy"]),
                 xytext=(5, 3), textcoords="offset points", fontsize=8.5,
                 color=PALETTE["ink"])
ax1.set_xlabel("Pool TVL (USD billion)")
ax1.set_ylabel("Supply APY (%)")
panel(ax1, "Yield vs pool size: smaller chains tend to pay higher APY")

# Legend patches by chain
chain_patches = [mpatches.Patch(color=v, label=k)
                 for k, v in CHAIN_COL.items()
                 if k in plot_df["chain"].values]
ax1.legend(handles=chain_patches, fontsize=9, loc="upper right")

lbl_sfx = " (SYNTHETIC -- illustrative)" if _synth_used else ""
gtitle(fig, f"Multi-chain USDC/USDT yield comparison{lbl_sfx} (Aave v3, DeFiLlama)")
save(fig, "10_multichain_yield.png"); plt.show()

if _synth_used:
    print("\nNOTE: real Aave v3 lending_pools data not available in this run.")
    print("The chart above is illustrative with realistic yield structure.")
    print("Re-run in live mode to see actual cross-chain differentials.")
else:
    # Report the spread between highest and lowest yielding chain
    top_yield = plot_df["apy"].max(); top_chain = plot_df.loc[plot_df["apy"].idxmax(), "chain"]
    bot_yield = plot_df["apy"].min(); bot_chain = plot_df.loc[plot_df["apy"].idxmin(), "chain"]
    print(f"\nHighest supply APY: {top_yield:.2f}% on {top_chain}")
    print(f"Lowest  supply APY: {bot_yield:.2f}% on {bot_chain}")
    print(f"Cross-chain spread : {top_yield - bot_yield:.2f}pp")

# %% [markdown]
# **Key takeaway.** Cross-chain yield differentials reflect supply/demand imbalances for stablecoin credit across chains. A large differential (> 2 percentage points) is a bridging opportunity: capital flows from low-yield to high-yield chains until the spread compresses. In practice, bridging friction (gas costs, bridge latency, smart-contract risk on the bridge) sets a floor on how tight the spread can become. This is the DeFi version of covered interest parity in FX markets: arbitrage continuously closes the gap, but transaction costs keep it from closing entirely.
#
# **What to look for.** Monitor the APY spread between Ethereum mainnet Aave v3 and Arbitrum/Base Aave v3 for the same asset (USDC). A spread above 1.5pp that persists for more than a week signals one of two things: either (a) bridging demand is building and capital is flowing to the higher-yield chain, or (b) the higher-yield chain has elevated risk (concentrated TVL, newer bridge, unaudited contracts) that the market is pricing. Always check the TVL level alongside the APY: a high APY on a tiny pool can be a single whale borrowing, not a structural differential.
#

# %% [markdown]
# ## 5b. AMM and DEX mechanics: the constant-product pool and stablecoin depth
#
# **DEX TVL is capital at work in a different way from lending TVL.** In a lending protocol you deposit an asset and someone borrows it. In a DEX you deposit a pair into a shared pool and earn fees from every swap against it. The DEX takes no counterparty credit risk: it takes price risk (impermanent loss).
#
# For stablecoins specifically, the DEX that matters most is **Curve Finance**, which runs stablecoin-optimised pools (USDT/USDC/DAI -- the "3pool"). Curve pool imbalance is one of the most-watched market-stress indicators. When one stablecoin's share of the 3pool rises well above 33%, the market is pricing a relative quality discount on that coin relative to the others.
#
# ### The constant-product formula (Uniswap v2 / xyk model)
#
# All DEX liquidity pools implement a pricing rule. The simplest is the **constant-product** model used by Uniswap v2 and most early DEXs:
#
# $$x \cdot y = k$$
#
# where:
# - $x$ is the quantity of token X in the pool (e.g. USDC)
# - $y$ is the quantity of token Y in the pool (e.g. ETH)
# - $k$ is a constant: the product never changes (ignoring fees)
#
# The implied price of Y in units of X is:
#
# $$P_{Y/X} = \frac{x}{y}$$
#
# **How a trade moves the price:** if a buyer purchases $\Delta y$ units of Y, they must deposit $\Delta x$ units of X such that $(x + \Delta x)(y - \Delta y) = k$. Solving gives $\Delta x = k/(y - \Delta y) - x$. Larger trades move the price more (this is "price impact" or "slippage").
#
# **Pool depth and slippage:** the larger the pool ($k$), the smaller the price impact for a given trade size. A deep stablecoin pool has very low slippage for USDC/USDT swaps because both tokens are ~$1, so the ratio barely moves. A shallow pool charges more slippage, widening the effective spread.
#
# ### Why Curve uses a different formula
#
# The constant-product formula charges significant slippage even for two assets that should always be worth the same. Curve solves this by flattening the curve near the peg. The **StableSwap invariant** (Egorov, 2019) is a hybrid of the constant-product and constant-sum models, parameterised by an amplification factor $A$:
#
# $$A \cdot n^n \sum x_i + D = A \cdot n^n \cdot D + \frac{D^{n+1}}{n^n \prod x_i}$$
#
# where:
# - $A$ is the amplification parameter: large $A$ makes the curve behave like constant-sum ($x + y = D$, near-zero slippage); small $A$ reverts to constant-product
# - $n$ is the number of tokens in the pool
# - $x_i$ is the balance of token $i$
# - $D$ is the total pool value
#
# For USDC/USDT pairs where both tokens are near $1, this dramatically reduces slippage: a $10m swap moves the Curve price by <0.01% vs >0.5% on a constant-product pool of the same size.
#
# The synthetic chart below shows the constant-product curve and its implied price impact for a USDC/ETH pool as an illustrative example.
#

# %%
# --- Chart 5b: constant-product AMM concept chart (synthetic / illustrative) --
# Show (1) the xyk curve, (2) price impact vs trade size, (3) stablecoin pool
# depth comparison (xyk vs StableSwap -- illustrative).

fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout="constrained")

# -- Panel 1: the xyk hyperbola -------------------------------------------------
x0, y0 = 1000.0, 500.0     # USDC reserve, ETH reserve (k = 500,000)
k_amm = x0 * y0
x_vals = np.linspace(200, 3000, 400)
y_vals = k_amm / x_vals
initial_price = x0 / y0    # USDC per ETH

ax0 = axes[0]
ax0.plot(x_vals, y_vals, color=PALETTE["blue"], linewidth=2.0, label=r"$x \cdot y = k$")
ax0.scatter([x0], [y0], color=PALETTE["amber"], zorder=5, s=80, label="Initial state")
# Show a large trade
dx_trade = 300.0
new_x = x0 + dx_trade
new_y = k_amm / new_x
ax0.scatter([new_x], [new_y], color=PALETTE["red"], zorder=5, s=80, label="After buying ETH")
ax0.annotate("", xy=(new_x, new_y), xytext=(x0, y0),
             arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.5))
ax0.set_xlabel("USDC in pool (x)"); ax0.set_ylabel("ETH in pool (y)")
ax0.legend(fontsize=9)
panel(ax0, r"Constant-product curve $x \cdot y = k$ (SYNTHETIC)")

# -- Panel 2: price impact as function of trade size ----------------------------
trade_sizes = np.linspace(0, 0.5, 300)   # fraction of pool being bought
price_impacts = []
for frac in trade_sizes:
    dy_buy = y0 * frac          # buying this many ETH
    if dy_buy >= y0:
        price_impacts.append(np.nan)
        continue
    dx_needed = k_amm / (y0 - dy_buy) - x0
    eff_price = dx_needed / dy_buy
    impact = (eff_price / initial_price - 1) * 100
    price_impacts.append(impact)

ax1 = axes[1]
ax1.plot(trade_sizes * 100, price_impacts, color=PALETTE["blue"], linewidth=2.0)
ax1.axhline(0.5, color=PALETTE["amber"], linewidth=0.9, linestyle="--", label="0.5% slippage")
ax1.axhline(1.0, color=PALETTE["red"],   linewidth=0.9, linestyle="--", label="1% slippage")
ax1.set_xlabel("Trade size (% of pool liquidity)")
ax1.set_ylabel("Price impact (%)")
ax1.legend(fontsize=9)
panel(ax1, "Price impact rises sharply as trade size grows (SYNTHETIC)")

# -- Panel 3: slippage comparison -- xyk vs StableSwap at equal pool size -------
# For stablecoin swaps both tokens are ~$1, so y/x = 1 always near the peg.
# xyk charges significant slippage; StableSwap charges near zero.
trade_frac = np.linspace(0, 0.5, 300)
# xyk: same formula but now x=y (stablecoin pool, equal amounts)
x0_s = y0_s = 1e7   # $10m each side
k_s = x0_s * y0_s
xyk_impact = []
for frac in trade_frac:
    dy = y0_s * frac
    if dy >= y0_s:
        xyk_impact.append(np.nan)
        continue
    dx = k_s / (y0_s - dy) - x0_s
    eff = dx / dy
    xyk_impact.append((eff - 1) * 100)

# StableSwap approximation: near-zero slippage up to ~30% of pool, then rising
# (simplified linear + quadratic blend for illustration)
stableswap_impact = [((frac ** 3) * 200) for frac in trade_frac]

ax2 = axes[2]
ax2.plot(trade_frac * 100, xyk_impact, color=PALETTE["blue"], linewidth=2.0,
         label="Uniswap v2 (xyk constant-product)")
ax2.plot(trade_frac * 100, stableswap_impact, color=PALETTE["teal"], linewidth=2.0,
         linestyle="--", label="Curve StableSwap (approx)")
ax2.axhline(0.5, color=PALETTE["amber"], linewidth=0.8, linestyle=":", label="0.5% slippage")
ax2.set_xlabel("Trade size (% of pool)")
ax2.set_ylabel("Slippage (%)")
ax2.set_ylim(0, 10)
ax2.legend(fontsize=9)
panel(ax2, "Stablecoin swap slippage: xyk vs StableSwap (SYNTHETIC)")

gtitle(fig, "AMM constant-product mechanics and stablecoin pool depth (SYNTHETIC, illustrative)")
save(fig, "10_amm_mechanics.png"); plt.show()

# %% [markdown]
# **What to look for.** The xyk chart (Panel 1) shows that a $300k buy of ETH from a $1m pool moves the pool from the starting point to the new position: a significant price impact. Panel 2 shows that even buying ~1% of a pool's liquidity causes roughly 1% price impact, and slippage rises sharply from there, reaching ~25% at a 20% trade size. This is the defining weakness of the constant-product model for large trades. Panel 3 is the key stablecoin insight: for a USDC/USDT pool, Curve's StableSwap reduces slippage by roughly an order of magnitude for trades up to 20% of pool size, because it exploits the near-$1 price of both assets.
#
# **Key takeaway.** For a capital-conditions desk, the DEX signal to watch is Curve 3pool balance (the USDC:USDT:DAI ratio). When the ratio departs from 33:33:33, the market is pricing a quality premium for the two over-represented coins versus the under-represented one. A Curve pool imbalance above 50% for any single coin historically precedes or accompanies that coin's depeg event (or the removal of that coin from the pool's incentive structure).
#
# Monitoring pool balance via on-chain queries (Dune Analytics, Curve's API) gives 24-48 hours lead time versus price-feed signals.
#
# **Further context.** AMM TVL at the DEX level complements lending TVL. Lending TVL is the deposit side (capital waiting to be borrowed); DEX TVL is the liquidity-provision side (capital earning fee income by enabling swaps). When DEX TVL falls sharply relative to lending TVL, it can signal that liquidity providers are pulling out of the most risk-on venue: a cautious early signal.
#

# %% [markdown]
# ## 6. Peg stability: are stablecoins actually stable?
#
# **The promise is a $1 price, always.** A stablecoin's entire value proposition rests on that promise. Yet if you pull the actual market prices of USDC and TUSD from Binance you will find they are not always exactly $1. Most of the time deviations are tiny (sub-0.1%) and reflect bid-ask spread rather than fundamental instability. But twice in recent history a major stablecoin has deviated enough to matter:
#
# - **UST, May 2022:** Broke its peg, fell from $1 to near zero in under 72 hours, destroying approximately $40bn in market value. The mechanism was the algorithmic seigniorage death spiral described in Section 0.
#
# - **USDC, March 2023 (SVB weekend):** Circle disclosed $3.3bn of reserves held at Silicon Valley Bank after the FDIC announced its closure on Friday 10 March 2023. USDC fell to approximately $0.87 on secondary markets before the Federal Reserve's Sunday-evening guarantee of SVB deposits restored confidence and the peg recovered by Monday open. This was a pure reserve-quality event, not a structural failure.
#
# We compare USDC (Circle, the largest fiat-backed stablecoin by market cap) with TUSD (TrueUSD, another fiat-backed issuer), both quoted against USDT on Binance. These are two independent fiat-backed peg histories against a common reference dollar proxy. The USDTBUSD pair was delisted on Binance in late 2023 after BUSD was wound down.
#
# **Why peg deviation matters for a quant desk.** A USDC or TUSD position that is nominally "cash" can suddenly have mark-to-market losses. Peg deviations in one stablecoin also propagate through DeFi: Curve pool imbalances, Aave liquidation cascades, and basis trade losses all follow from a coin that briefly is not worth $1.
#
# The Lyons & Viswanath-Natraj (2023) paper referenced in Further Reading shows that peg deviations follow a predictable pattern. They are larger during high market stress, larger for algorithmic than fiat-backed coins, and tend to revert within 24-72 hours for well-capitalised issuers.
#

# %%
# --- Fetch USDC and TUSD prices from Binance ---------------------------------
# USDCUSDT: price of USDC quoted in USDT (should be ~1.0). Available from 2021.
# TUSDUSDT: price of TrueUSD (TUSD) quoted in USDT (should be ~1.0). Available from 2021.
# USDTBUSD was delisted in 2023; USDTUSDC is not listed on Binance.
# TUSD is a fiat-backed stablecoin comparable to USDC, both redeemable 1:1 for USD.
# Using the TUSD/USDT pair gives us a second fiat-backed coin's peg history without
# requiring a delisted or unavailable ticker.
# Peg deviation = |price - 1.0|

try:
    usdc_raw = get_klines("USDCUSDT", interval="1d", start="2021-01-01")
    if usdc_raw.index.tz is not None:
        usdc_raw.index = usdc_raw.index.tz_localize(None)
    usdc_price = usdc_raw["close"].astype(float)
    print(f"USDC/USDT: {len(usdc_price)} daily rows, {usdc_price.index[0].date()} to {usdc_price.index[-1].date()}")
except Exception as exc:
    print(f"USDC/USDT fetch failed: {exc}")
    usdc_price = pd.Series(dtype=float)

try:
    tusd_raw = get_klines("TUSDUSDT", interval="1d", start="2021-01-01")
    if tusd_raw.index.tz is not None:
        tusd_raw.index = tusd_raw.index.tz_localize(None)
    tusd_price = tusd_raw["close"].astype(float)   # TUSD price in USDT (near-$1)
    print(f"TUSD/USDT: {len(tusd_price)} daily rows, {tusd_price.index[0].date()} to {tusd_price.index[-1].date()}")
except Exception as exc:
    print(f"TUSD/USDT fetch failed: {exc}")
    tusd_price = pd.Series(dtype=float)

# %%
# --- Chart 7: peg deviation with depeg event annotations --------------------
# Three panels: USDC price vs $1, TUSD price vs $1, combined deviation magnitude.
fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=False, layout="constrained")

# ---- Panel 1: USDC/USDT price vs $1.00 ----
ax0 = axes[0]
if len(usdc_price):
    ax0.plot(usdc_price.index, usdc_price.values, color=PALETTE["blue"], linewidth=1.2,
             label="USDC/USDT price")
    ax0.axhline(1.0, color=PALETTE["grey"], linewidth=1.0, linestyle="--", label="$1.00 peg")
    ax0.fill_between(usdc_price.index, usdc_price.values, 1.0,
                     where=usdc_price.values < 1.0, color=PALETTE["red"],   alpha=0.3, label="below peg")
    ax0.fill_between(usdc_price.index, usdc_price.values, 1.0,
                     where=usdc_price.values > 1.0, color=PALETTE["green"], alpha=0.2, label="above peg")
    # Annotate SVB weekend: 10-13 March 2023
    svb_start = pd.Timestamp("2023-03-10")
    svb_end   = pd.Timestamp("2023-03-13")
    ax0.axvspan(svb_start, svb_end, color=PALETTE["amber"], alpha=0.25, label="SVB weekend")
    # Find the trough
    window = usdc_price.loc[svb_start:svb_end]
    if len(window):
        trough_dt = window.idxmin()
        trough_val = window.min()
        ax0.annotate(f"USDC trough\n${trough_val:.3f}",
                     xy=(trough_dt, trough_val),
                     xytext=(20, -30), textcoords="offset points",
                     fontsize=9, color=PALETTE["red"],
                     arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.0))
    ax0.set_ylim(0.82, 1.05)
    ax0.set_ylabel("Price (USDT)")
    ax0.legend(loc="upper left", fontsize=9)
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    max_dev_usdc = (usdc_price - 1.0).abs().max() * 100
    print(f"Max USDC peg deviation: {max_dev_usdc:.2f}%")
else:
    ax0.text(0.5, 0.5, "USDC price data unavailable", ha="center", va="center",
             transform=ax0.transAxes)
panel(ax0, "USDC/USDT daily closing price vs $1.00 peg (Binance)")

# ---- Panel 2: TUSD/USDT price vs $1.00 ----
ax1 = axes[1]
if len(tusd_price):
    ax1.plot(tusd_price.index, tusd_price.values, color=PALETTE["teal"], linewidth=1.2,
             label="TUSD/USDT price")
    ax1.axhline(1.0, color=PALETTE["grey"], linewidth=1.0, linestyle="--", label="$1.00 peg")
    ax1.fill_between(tusd_price.index, tusd_price.values, 1.0,
                     where=tusd_price.values < 1.0, color=PALETTE["red"],   alpha=0.3, label="below peg")
    ax1.fill_between(tusd_price.index, tusd_price.values, 1.0,
                     where=tusd_price.values > 1.0, color=PALETTE["green"], alpha=0.2, label="above peg")
    # TUSD briefly traded at a discount during the May 2022 LUNA crash
    luna_start = pd.Timestamp("2022-05-09")
    luna_end   = pd.Timestamp("2022-05-13")
    if tusd_price.index[0] <= luna_start:
        ax1.axvspan(luna_start, luna_end, color=PALETTE["red"], alpha=0.15, label="LUNA death-spiral")
    ax1.set_ylim(0.93, 1.05)
    ax1.set_ylabel("Price (USDT)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    max_dev_tusd = (tusd_price - 1.0).abs().max() * 100
    print(f"Max TUSD peg deviation: {max_dev_tusd:.2f}%")
else:
    ax1.text(0.5, 0.5, "TUSD price data unavailable", ha="center", va="center",
             transform=ax1.transAxes)
panel(ax1, "TUSD/USDT daily closing price vs $1.00 peg (Binance)")

# ---- Panel 3: combined deviation magnitude (|price - 1|) ----
ax2 = axes[2]
if len(usdc_price):
    dev_usdc = (usdc_price - 1.0).abs() * 100
    ax2.fill_between(dev_usdc.index, dev_usdc.values, color=PALETTE["blue"], alpha=0.45,
                     label="|USDC - $1| (%)")
if len(tusd_price):
    dev_tusd = (tusd_price - 1.0).abs() * 100
    ax2.fill_between(dev_tusd.index, dev_tusd.values, color=PALETTE["teal"], alpha=0.35,
                     label="|TUSD - $1| (%)")
ax2.axhline(0.10, color=PALETTE["amber"], linewidth=0.9, linestyle="--",
            label="0.1% threshold (normal noise)")
ax2.axhline(1.00, color=PALETTE["red"],   linewidth=0.9, linestyle="--",
            label="1% (significant stress)")
ax2.set_ylabel("Peg deviation (%)")
ax2.legend(loc="upper right", fontsize=9)
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
if len(usdc_price):
    days_above_10bp_usdc = (dev_usdc > 0.10).sum()
    print(f"USDC days with deviation > 0.10%: {days_above_10bp_usdc} of {len(dev_usdc)}")
if len(tusd_price):
    days_above_10bp_tusd = (dev_tusd > 0.10).sum()
    print(f"TUSD days with deviation > 0.10%: {days_above_10bp_tusd} of {len(dev_tusd)}")
panel(ax2, "Combined peg deviation: USDC and TUSD vs $1.00 (%)")

gtitle(fig, "Stablecoin peg stability: USDC and TUSD vs $1.00 (Binance daily, 2021-present)")
save(fig, "10_peg_stability.png"); plt.show()

# %% [markdown]
# **Key takeaway.** For fiat-backed stablecoins, deviations above 0.5% are rare and usually mean-revert within 24-72 hours through redemption arbitrage. The SVB weekend was exceptional: USDC fell to approximately $0.87 intra-day on Curve and other DEXs (the Binance daily closing price troughed at approximately $0.96) and recovered fully in under 48 hours once the US Treasury/Fed guarantee was announced. A quant desk uses peg deviation as a stress indicator: USDC deviation above 0.5% is a signal to reduce DeFi exposure, since it implies reserve uncertainty that can propagate into lending-protocol collateral valuations.
#
# **What to look for.** Track the rolling 30-day maximum peg deviation. A reading above 0.20% that persists for more than 3 days warrants investigation of the issuer's reserve disclosures. Cross-check with Curve Finance's 3pool (USDT/USDC/DAI) pool balance: when one coin's share of the pool exceeds 50%, the market is pricing a relative quality premium for the other two.
#

# %% [markdown]
# ## 7. DeFi TVL and lending conditions
#
# When DeFi TVL falls 75% in six months, something has broken. When it recovers to within 20% of the prior peak while stablecoin supply continues rising, conditions are constructive. TVL (total value locked) is the metric that captures both: it sums the assets deposited across all DeFi protocols, and its trajectory is one of the clearest reads on aggregate confidence.
#
# TVL is a lagging indicator. It rises after protocols have already demonstrated safety and falls after confidence has already been shaken. That lag is actually useful: a desk monitoring TVL alongside stablecoin supply can distinguish a price rally driven by leverage on existing deposits from one accompanied by genuine fresh capital on-ramp.
#
# TVL and stablecoin supply are related but distinct. TVL includes non-stablecoin assets (ETH, BTC, LSTs); stablecoin supply is only the fiat-pegged portion. When TVL rises faster than stablecoin supply, it usually means native crypto assets are being deposited, often in anticipation of yield. When stablecoin supply rises faster, it suggests fresh capital on-ramp from outside crypto.
#
# **Utilisation** is the DeFi-specific metric that stablecoin supply does not capture: the fraction of deposited capital that has actually been borrowed. High utilisation (above 80-90%) means borrowing demand is strong, which pushes rates up. Rates going up is the feedback loop that brings more supply (depositors earn more) until equilibrium.
#

# %%
# --- Load or cache TVL history -----------------------------------------------
# Already loaded above as tvl_hist. Fetch Aave v3 as the representative lending protocol.

try:
    aave_tvl = fetch_protocol_tvl("aave-v3")
    if aave_tvl.index.tz is not None:
        aave_tvl.index = aave_tvl.index.tz_localize(None)
    print(f"Aave v3 TVL: {len(aave_tvl)} rows, latest ${aave_tvl['tvl_usd'].iloc[-1]/1e9:.2f}bn")
except Exception as exc:
    print(f"Aave v3 fetch failed: {exc}; using TVL proxy from DeFiLlama aggregate")
    aave_tvl = pd.DataFrame()

# %%
# --- Chart 8: total DeFi TVL and Aave v3 TVL ---------------------------------
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

ax0 = axes[0]
tvl_bn = tvl_hist["tvl_usd"] / 1e9
ax0.fill_between(tvl_bn.index, tvl_bn.values,
                 color=PALETTE["teal"], alpha=0.25, linewidth=0)
ax0.plot(tvl_bn.index, tvl_bn.values, color=PALETTE["teal"], linewidth=1.4)
ax0.set_ylabel("USD billion")
panel(ax0, "Total DeFi TVL across all chains (DeFiLlama)")

ax1 = axes[1]
if len(aave_tvl):
    aave_bn = aave_tvl["tvl_usd"] / 1e9
    ax1.fill_between(aave_bn.index, aave_bn.values,
                     color=PALETTE["blue"], alpha=0.25, linewidth=0)
    ax1.plot(aave_bn.index, aave_bn.values, color=PALETTE["blue"], linewidth=1.4)
    ax1.set_ylabel("USD billion")
    panel(ax1, "Aave v3 TVL (largest lending protocol)")
else:
    panel(ax1, "Aave v3 TVL: data unavailable in this run")

ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
gtitle(fig, "DeFi TVL: aggregate and Aave v3 (DeFiLlama, daily)")
save(fig, "10_defi_tvl.png"); plt.show()

peak_tvl = tvl_bn.max()
latest_tvl = tvl_bn.iloc[-1]
print(f"Peak total DeFi TVL  : ${peak_tvl:.0f}bn  ({tvl_bn.idxmax().date()})")
print(f"Current total DeFi TVL: ${latest_tvl:.0f}bn")
print(f"Drawdown from peak   : {(latest_tvl/peak_tvl - 1)*100:.1f}%")

# %% [markdown]
# **What to look for.** A DeFi TVL drawdown of more than 50% from the peak has historically accompanied bear-market de-leveraging (the 2022 LUNA/FTX period saw a drawdown of approximately 75% in USD terms). A recovery to within 20% of the prior peak, with stablecoin supply continuing to rise, is a constructive capital-conditions signal. A weaker case is TVL recovering through price appreciation of collateral rather than fresh deposits: check whether TVL-to-market-cap ratios are recovering or just being carried along by the market.
#

# %% [markdown]
# ## 8. Utilisation and borrow APRs: the cost of leverage
#
# **Borrow rates are the price signal that governs DeFi leverage.** They work like any credit market: higher utilisation pushes rates up, which attracts more deposit supply until the market clears. In DeFi, utilisation is the fraction of the deposit pool that has been borrowed out, and it is set by demand for leverage.
#
# ### The piecewise utilisation-rate model
#
# Below 80% utilisation, the protocol wants to keep credit cheap so the DeFi ecosystem stays liquid. Above 80%, it needs to attract emergency deposit supply fast. The kink is the switch between these two regimes. Aave and most major lending protocols formalise this with a piecewise linear rate function:
#
# $$R(u) = \begin{cases}
# R_0 + \dfrac{u}{u^*}\, R_{\text{slope}_1} & \text{if } u \le u^* \\[8pt]
# R_0 + R_{\text{slope}_1} + \dfrac{u - u^*}{1 - u^*}\, R_{\text{slope}_2} & \text{if } u > u^*
# \end{cases}$$
#
# where:
# - $u$ is the current utilisation rate (total borrowed / total supplied)
# - $u^*$ is the target ("kink") utilisation, e.g. 0.80
# - $R_0$ is the base rate when $u = 0$ (often 0%)
# - $R_{\text{slope}_1}$ is the rate increase from 0 to $u^*$ (a gradual slope, e.g. 4%)
# - $R_{\text{slope}_2}$ is the additional rate increase from $u^*$ to 100% (a steep slope, e.g. 75%)
#
# The kink creates a strong restoring force. Above 80% utilisation, rates jump so fast that new depositors are attracted and new borrowers are deterred, pulling utilisation back towards the target.
#
# ### Supply APY vs borrow APR: they are not the same number
#
# DeFiLlama's yields API reports two distinct rates for each lending pool:
#
# - **`apy` (supply APY):** what a *lender/depositor* earns on their supplied capital.
# - **`apyBaseBorrow` (borrow APR):** what a *borrower* pays on their outstanding loan.
#
# The borrow APR is always higher than the supply APY. The difference is the protocol's interest-rate spread, which covers bad-debt reserves and protocol fees. Monitoring only the supply APY understates the true cost of DeFi leverage.
#
# **Key takeaway.** A high stablecoin borrow APR (the cost of leverage) with a rising TVL means leveraged positioning is extreme: a precursor to liquidation pressure if the collateral price falls.
#

# %%
# --- Derive lending pool aggregates from pre-fetched snapshot ----------------
# lending_pools was fetched in the setup section so Section 5a could use it.
# Here we derive the per-protocol and stable-pool aggregates for Section 8 charts.
# If the pre-fetch failed (lending_pools is empty), attempt a fresh fetch.
try:
    if len(lending_pools) == 0:
        lending_pools = fetch_lending_pools()
    # Top protocols by TVL
    top_lending = (lending_pools.groupby("project")["tvl_usd"]
                   .sum().sort_values(ascending=False).head(6).index)
    top_snap = lending_pools[lending_pools["project"].isin(top_lending)].copy()
    # Key stable pools for borrow rates
    stable_pools = lending_pools[
        lending_pools["symbol"].isin(["USDC","USDT","DAI","GHO","USDS"]) &
        (lending_pools["tvl_usd"] > 1e7)
    ].copy()
    stable_pools = stable_pools.sort_values("tvl_usd", ascending=False).head(12)
    print("Top stable-coin lending pools by TVL:")
    print(stable_pools[["project","chain","symbol","tvl_usd","apy","apy_borrow"]].to_string(
        index=False, float_format="%.2f"))
except Exception as exc:
    print(f"Lending pools aggregation failed: {exc}")
    lending_pools = pd.DataFrame()
    stable_pools  = pd.DataFrame()
    top_snap      = pd.DataFrame()

# %%
# --- Synthetic utilisation-rate curve (illustrative) -------------------------
# The kink model: below threshold rates rise slowly, above they rise steeply.

util = np.linspace(0, 1, 300)
r_optimal = 0.80     # the kink  u*
r_base = 0.00        # base rate R_0
r_slope1 = 0.04      # slope below kink  (4% at full optimal utilisation)
r_slope2 = 0.75      # slope above kink  (at u=100%: R0 + slope1 + slope2 = 0+4+75 = ~79%)

borrow_rate = np.where(
    util <= r_optimal,
    r_base + util / r_optimal * r_slope1,
    r_slope1 + (util - r_optimal) / (1 - r_optimal) * r_slope2
)
# Supply APY is the borrow rate times utilisation (lender earns on borrowed fraction only)
supply_apy = borrow_rate * util * 0.90    # 90% goes to depositors (10% protocol fee)

fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
ax.plot(util * 100, borrow_rate * 100, color=PALETTE["blue"], linewidth=2.0,
        label="Borrow APR (what borrowers pay)")
ax.plot(util * 100, supply_apy * 100, color=PALETTE["green"], linewidth=1.5,
        linestyle="--", label="Supply APY (what lenders earn, approx)")
ax.axvline(r_optimal * 100, color=PALETTE["amber"], linewidth=1.2, linestyle="--",
           label=f"Kink at u*={r_optimal*100:.0f}% utilisation")
ax.fill_between(util * 100, 0, borrow_rate * 100,
                where=util > r_optimal, color=PALETTE["red"], alpha=0.15,
                label="Above kink: rate spikes")
ax.fill_between(util * 100, 0, borrow_rate * 100,
                where=util <= r_optimal, color=PALETTE["green"], alpha=0.10,
                label="Below kink: gradual rise")
ax.set_xlabel("Utilisation u (%)"); ax.set_ylabel("Rate (%)")
ax.legend(fontsize=9)
titled(ax, "Aave-style piecewise utilisation-rate model R(u) (SYNTHETIC, illustrative)",
       "borrow APR (what borrowers pay) vs supply APY (what lenders earn); gap = protocol spread")
save(fig, "10_utilisation_curve.png"); plt.show()


# %% [markdown]
# Below the 80% kink ($u^*$), the borrow APR rises from 0% to 4%: cheap credit that keeps the ecosystem liquid. Cross the kink and the rate jumps toward ~79% at full utilisation. The supply APY (dashed green) is always lower than the borrow APR, and the gap is the protocol's spread. Monitoring both numbers matters: if you only track supply APY you underestimate how much borrowers are actually paying.
#

# %%
# --- Historical Aave v3 USDC pool APY and borrow APR -------------------------
# Pool UUID is now extracted directly from lending_pools (pool_id column),
# so we do NOT re-fetch /pools.

aave_usdc_id = None
if len(lending_pools):
    usdc_rows = lending_pools[
        (lending_pools["project"] == "aave-v3") &
        (lending_pools["chain"] == "Ethereum") &
        (lending_pools["symbol"] == "USDC")
    ]
    if len(usdc_rows):
        aave_usdc_id = usdc_rows.iloc[0]["pool_id"]
        print(f"Aave v3 Ethereum USDC pool id: {aave_usdc_id}")

aave_usdc_hist = pd.DataFrame()
if aave_usdc_id:
    try:
        aave_usdc_hist = fetch_pool_history(aave_usdc_id)
        # Strip timezone for matplotlib compatibility
        aave_usdc_hist.index = aave_usdc_hist.index.tz_localize(None)
        print(f"USDC pool history: {len(aave_usdc_hist)} rows")
    except Exception as exc:
        print(f"Pool history fetch failed: {exc}")

# %%
# --- Chart 9: USDC supply APY and borrow APR history (Aave v3 Ethereum) -----
# 'apy' in DeFiLlama = supply (lender) APY; 'apy_borrow' = borrower APR.
# They are related but distinct: borrow APR > supply APY (protocol takes a spread).
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

ax0 = axes[0]
if len(aave_usdc_hist):
    apy_s = aave_usdc_hist["apy"].resample("D").last().dropna()
    ax0.fill_between(apy_s.index, apy_s.values,
                     color=PALETTE["blue"], alpha=0.25, linewidth=0)
    ax0.plot(apy_s.index, apy_s.values, color=PALETTE["blue"], linewidth=1.2,
             label="Supply APY (lender earns)")
    # Borrow APR if available
    if "apy_borrow" in aave_usdc_hist.columns:
        borrow_s = aave_usdc_hist["apy_borrow"].resample("D").last().dropna()
        if len(borrow_s.dropna()) > 10:
            ax0.plot(borrow_s.index, borrow_s.values, color=PALETTE["red"],
                     linewidth=1.0, linestyle="--", label="Borrow APR (borrower pays)")
    ax0.axhline(5.0, color=PALETTE["amber"], linewidth=0.9, linestyle="--", label="5% threshold")
    ax0.axhline(10.0, color=PALETTE["red"],  linewidth=0.9, linestyle=":", label="10% (high stress)")
    ax0.legend(loc="upper right", fontsize=9)
    ax0.set_ylabel("APY / APR (%)")
    # Note: 'apy' is the SUPPLY (lender) APY. Borrow APR is higher due to protocol spread.
    panel(ax0, "Aave v3 Ethereum USDC: supply APY (lender) and borrow APR (borrower)")
    print(f"USDC supply APY -- lender earns (current): {apy_s.iloc[-1]:.2f}%")
    print(f"USDC supply APY -- lender earns (max):     {apy_s.max():.2f}%  ({apy_s.idxmax().date()})")
else:
    panel(ax0, "Aave v3 USDC APY: history unavailable in this run")

ax1 = axes[1]
if len(aave_usdc_hist):
    tvl_s = (aave_usdc_hist["tvl_usd"].resample("D").last().dropna() / 1e9)
    ax1.fill_between(tvl_s.index, tvl_s.values,
                     color=PALETTE["teal"], alpha=0.25, linewidth=0)
    ax1.plot(tvl_s.index, tvl_s.values, color=PALETTE["teal"], linewidth=1.2)
    ax1.set_ylabel("TVL (USD billion)")
    panel(ax1, "Aave v3 Ethereum USDC pool TVL")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
else:
    panel(ax1, "Aave v3 USDC TVL: history unavailable in this run")

gtitle(fig, "DeFi lending conditions: Aave v3 USDC supply APY, borrow APR, TVL (DeFiLlama)")
save(fig, "10_lending_apy_tvl.png"); plt.show()

# %% [markdown]
# **Key takeaway.** The stablecoin supply APY is what lenders earn; the borrow APR (higher, due to the protocol spread) is what borrowers pay. These are not the same number. When the borrow APR exceeds 5-6% annualised, the cost of a dollar of leveraged long crypto exposure is meaningful and provides a natural headwind to new borrowing. When borrow APR exceeds 10%, the historical record suggests over-extended positioning that often precedes a de-leveraging event. When supply APYs are below 3% with high TVL, credit conditions are loose and leverage is cheap: a permissive environment for risk-taking.
#
# **What to look for.** Spike patterns in APY typically precede or coincide with large-scale liquidations (rates spike because liquidity is being demanded urgently). A "rate spike then crash" pattern is a classic forced-de-leveraging signature: demand for stablecoin credit outstrips supply briefly, then collapses as positions are liquidated.
#
# ### Liquidation cascades and reflexivity
#
# The DeFi systemic-risk mechanism most relevant to a crypto quant is the liquidation feedback loop. When collateral (e.g. ETH) falls in price:
#
# 1. CDPs approach their liquidation threshold (health factor $H \to 1$)
# 2. Keepers (bots) liquidate undercollateralised positions, selling ETH for stablecoins
# 3. This selling pressure drives ETH lower
# 4. Lower ETH triggers more liquidations (step 1 again)
#
# The reflexivity of this loop -- falling prices cause liquidations that cause falling prices -- is why DeFi markets can move faster and further than equivalent traditional markets during stress events. Monitoring the borrow APR and TVL together gives early warning: when TVL is near a high and borrow APRs are elevated, a price shock has the most leverage to trigger cascades (Qin et al., 2021).
#

# %% [markdown]
# ## 9. Liquid-staking yields and the borrow-versus-staking carry spread
#
# Borrow USDC at 4%, buy stETH at 3.5%: you are paying 50 basis points for the privilege. When the stablecoin borrow rate exceeds the staking yield by a wide margin, the carry trade is underwater: a headwind for the leveraged-staking strategy that was popular in 2023-2024.
#
# **The staking yield is the risk-free rate of Ethereum DeFi.** Like the government bond yield in traditional finance, it is the return available from the safest productive activity (securing the network), and every other yield in the ecosystem is priced as a spread above or below it.
#
# ### The carry spread formula
#
# $$S_t^{\text{approx}} = r_{\text{supply},t} - r_{\text{stake},t}$$
#
# where:
# - $r_{\text{supply},t}$ is the stablecoin supply APY at time $t$ (what lenders earn on USDC in Aave; this understates the true borrow APR by the protocol spread, so $S_t^{\text{approx}}$ understates the actual carry cost -- use it as a lower bound)
# - $r_{\text{stake},t}$ is the liquid-staking yield at time $t$ (e.g. stETH APY from Lido)
#
# When $S_t > 0$: borrowing costs more than staking earns. Carry is **negative**, there is no incentive for new leveraged-staking positions, and existing positions bleed.
#
# When $S_t < 0$: staking earns more than borrowing costs. Carry is **positive**, new leveraged staking is incentivised, and demand for stablecoin credit rises until $S_t \to 0$.
#
# This is a textbook interest-rate equilibration mechanism, playing out in real time on a public blockchain with freely readable yield data.
#

# %%
# --- Fetch liquid-staking yields (current snapshot) --------------------------
lido_pool = []
try:
    r = requests.get(f"{YIELDS_API}/pools", timeout=30)
    all_pools_full = r.json().get("data", [])

    # stETH from Lido
    lido_pool = [p for p in all_pools_full
                 if p.get("project") == "lido"
                 and p.get("symbol") == "STETH"
                 and p.get("chain") == "Ethereum"]

    # rETH from Rocket Pool
    reth_pool = [p for p in all_pools_full
                 if p.get("project") == "rocket-pool"
                 and p.get("chain") == "Ethereum"]

    # sfrxETH from Frax
    frax_pool = [p for p in all_pools_full
                 if p.get("project") == "frax-ether"
                 and p.get("chain") == "Ethereum"]

    lst_snapshot = []
    for label, rows in [("stETH (Lido)", lido_pool),
                        ("rETH (Rocket Pool)", reth_pool),
                        ("sfrxETH (Frax Ether)", frax_pool)]:
        if rows:
            p = rows[0]
            lst_snapshot.append({
                "protocol": label,
                "apy":      p.get("apy", np.nan),
                "tvl_bn":   (p.get("tvlUsd", 0) or 0) / 1e9,
            })

    lst_df = pd.DataFrame(lst_snapshot)
    print("Current LST yields:")
    print(lst_df.to_string(index=False, float_format="%.2f"))

except Exception as exc:
    print(f"LST yield fetch failed: {exc}")
    lst_df = pd.DataFrame()
    lido_pool = []
    all_pools_full = []

# Fetch historical stETH yield
lido_hist = pd.DataFrame()
if lido_pool:
    try:
        lido_hist = fetch_pool_history(lido_pool[0]["pool"])
        # Strip timezone for matplotlib compatibility
        lido_hist.index = lido_hist.index.tz_localize(None)
        print(f"\nstETH yield history: {len(lido_hist)} rows")
    except Exception as exc:
        print(f"stETH history fetch failed: {exc}")

# %%
# --- Chart 10: borrow-versus-staking carry spread ----------------------------
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

ax0 = axes[0]
combined = pd.DataFrame()
if len(lido_hist) and len(aave_usdc_hist):
    # Resample both to daily (last observation per day) then inner-join.
    # The yield series use sub-daily timestamps so a direct concat gives no overlap.
    s1 = lido_hist["apy"].resample("D").last().rename("staking_yield")
    s2 = aave_usdc_hist["apy"].resample("D").last().rename("supply_apy")
    combined = s1.to_frame().join(s2.to_frame(), how="inner").dropna()
    combined["carry_spread"] = combined["supply_apy"] - combined["staking_yield"]

    xv = combined.index.values
    sy = combined["staking_yield"].values.astype(float)
    by = combined["supply_apy"].values.astype(float)
    cs = combined["carry_spread"].values.astype(float)

    ax0.plot(xv, sy, color=PALETTE["green"], linewidth=1.2, label="stETH yield (Lido)")
    ax0.plot(xv, by, color=PALETTE["blue"],  linewidth=1.2, label="USDC supply APY (Aave v3)")
    ax0.fill_between(xv, sy, by, where=(by > sy),  color=PALETTE["red"],   alpha=0.2, label="carry negative (borrow > stake)")
    ax0.fill_between(xv, sy, by, where=(by <= sy), color=PALETTE["green"], alpha=0.2, label="carry positive (stake > borrow)")
    ax0.legend(loc="upper right", fontsize=9); ax0.set_ylabel("APY (%)")
    panel(ax0, "stETH staking yield vs USDC supply APY (Aave v3)")

    ax1 = axes[1]
    ax1.fill_between(xv, cs, 0, where=(cs > 0),  color=PALETTE["red"],   alpha=0.6, label="carry negative (S>0)")
    ax1.fill_between(xv, cs, 0, where=(cs <= 0), color=PALETTE["green"], alpha=0.6, label="carry positive (S<0)")
    ax1.axhline(0, color=PALETTE["grey"], linewidth=0.8)
    ax1.set_ylabel("Spread (supply APY - staking yield, %)")
    ax1.legend(loc="upper right")
    panel(ax1, "Carry spread S = r_supply - r_stake  (+ = neg carry, - = pos carry)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    current_spread = float(combined["carry_spread"].iloc[-1])
    current_stake  = float(combined["staking_yield"].iloc[-1])
    current_borrow = float(combined["supply_apy"].iloc[-1])
    print(f"Current stETH yield      : {current_stake:.2f}%")
    print(f"Current USDC supply APY  : {current_borrow:.2f}%")
    print(f"Current carry spread S   : {current_spread:+.2f}% ({'neg carry' if current_spread > 0 else 'pos carry'})")
else:
    panel(ax0, "Yield history data unavailable; using snapshot values only")
    if len(lst_df):
        stake_y = float(lst_df.iloc[0]["apy"]) if len(lst_df) else np.nan
        borrow_y = float(stable_pools["apy"].iloc[0]) if len(stable_pools) else np.nan
        spread_cur = (borrow_y - stake_y) if (not np.isnan(stake_y) and not np.isnan(borrow_y)) else np.nan
        print(f"Snapshot: stETH={stake_y:.2f}%  USDC supply APY={borrow_y:.2f}%  spread={spread_cur:+.2f}%")

gtitle(fig, "Liquid-staking carry spread S = r_supply - r_stake (DeFiLlama)")
save(fig, "10_carry_spread.png"); plt.show()


# %% [markdown]
# **Key takeaway.** The carry spread $S_t$ is a direct arbitrage signal that the market continuously closes. When $S_t < 0$ (staking earns more than borrowing costs), new leveraged staking is rational and demand for stablecoin credit rises until the spread narrows. When $S_t > 0$ (borrowing costs more than staking), the trade bleeds and positions are wound down. The spread oscillates around zero in normal conditions; extreme positive readings correlate with high-stress leveraged-crypto environments.
#

# %% [markdown]
# ## 10. Point-in-time data, look-ahead bias and leakage in DeFi research
#
# A DeFi signal that backtests well on naively pulled data often collapses under scrutiny. The reasons are specific to how DeFi data is constructed, and different from the equity-data leakage covered in Module 2. This section names the five modes.
#
# ### 10.1 Survivorship bias in protocol selection
#
# Suppose you test an "invest in protocols with high TVL" strategy using today's list of protocols ranked by TVL. You have already selected for survival. Protocols that failed (Terra, Euler Finance, Celsius) are not in today's DeFiLlama ranking. Your backtest has silently conditioned on protocols that did not blow up. The correct approach is to use the full historical protocol list at each backtest date, including ones that later failed: exactly analogous to the stock-screen survivorship bias covered in Module 2.
#
# ### 10.2 TVL revision and ABI-decoding latency
#
# DeFiLlama's TVL figures are revised retroactively when their indexers correct an ABI decoding error or update a methodology. A TVL figure pulled today for three months ago may differ from what was available three months ago. This is the same as the earnings-revision problem in equity research: the data available in real time is not the same as the data available after audit and revision.
#
# ### 10.3 Forward-looking APY reporting
#
# Yield protocols often display a "7-day average APY" which includes the last seven days of returns. Using this as a predictor of the next seven days introduces a seven-day look-ahead window. The correct point-in-time equivalent is the rate at the opening of the epoch, not the average over the epoch.
#
# ### 10.4 Z-score look-back contamination
#
# The dry-powder score uses a 90-day rolling mean and standard deviation. The z-score formula is:
#
# $$z_t = \frac{x_t - \mu_{t,W}}{\sigma_{t,W}}$$
#
# where $\mu_{t,W}$ and $\sigma_{t,W}$ are the mean and standard deviation of $x$ over the $W$-day window ending at $t$ (strictly look-back only, no future data).
#
# By contrast, the **naive** (full-sample) z-score uses the global mean and standard deviation computed over the *entire* series, including future data:
#
# $$z^{\text{naive}}_t = \frac{x_t - \bar{x}}{\hat{\sigma}}$$
#
# This is look-ahead contaminated: $\bar{x}$ and $\hat{\sigma}$ depend on observations that have not yet occurred at time $t$. The two z-scores can diverge substantially, particularly at the beginning of the sample where the rolling window has the widest look-ahead gap.
#
# ### 10.5 Cross-section staleness
#
# When data is fetched at a single point in time, different series may have different publication lags. A TVL figure reported "today" may be 24 hours stale while a price figure is fresh. Combining them treats the TVL as if it were contemporaneous with the price: a timing mismatch that affects the return computation.
#

# %%
# --- Visualise look-ahead contamination in rolling z-scores ------------------
# We use a supply-like synthetic series (trend + cycle + noise) rather than a pure
# random walk -- the divergence between naive and rolling z-scores is more dramatic
# and realistic on a series with structural trend and cycles.

rng2 = np.random.default_rng(99)
n_la = 300
dates_la = pd.date_range("2021-01-01", periods=n_la, freq="D")

# Supply-like series: upward trend + slow cycles (mimics real stablecoin supply shape)
trend_la = np.linspace(10, 100, n_la)          # structural growth (like supply in USD bn)
cycle_la = 15 * np.sin(np.linspace(0, 4 * np.pi, n_la))   # two full cycles
noise_la = rng2.normal(0, 3, n_la)
ts = pd.Series(trend_la + cycle_la + noise_la,
               index=dates_la)

# Naive z-score: uses the full sample mean and std (maximum contamination)
naive_z = (ts - ts.mean()) / ts.std()

# Rolling z-score (correct point-in-time): uses only past 60 days
correct_z = (ts - ts.rolling(60).mean()) / ts.rolling(60).std()

# Expanding z-score: growing window of past data only (another valid approach)
expand_z = (ts - ts.expanding().mean()) / ts.expanding().std()

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

panel(axes[0], "Synthetic supply-like series (trend + cycles, illustrative)")
axes[0].plot(ts.index, ts.values, color=PALETTE["ink"], linewidth=1.2)
axes[0].set_ylabel("Level (synthetic USD bn)")

panel(axes[1], "Three z-score methods: naive (wrong) vs rolling vs expanding (correct)")
axes[1].plot(naive_z.index,   naive_z.values,   color=PALETTE["red"],
             linewidth=1.0, label="Naive (full-sample, look-ahead WRONG)", linestyle="--")
axes[1].plot(correct_z.index, correct_z.values, color=PALETTE["blue"],
             linewidth=1.0, label="Rolling 60-day (point-in-time, correct)")
axes[1].plot(expand_z.index,  expand_z.values,  color=PALETTE["teal"],
             linewidth=1.0, label="Expanding (point-in-time, correct)")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.6, linestyle=":")
axes[1].legend(loc="upper left"); axes[1].set_ylabel("z-score")
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

gtitle(fig, "Look-ahead leakage in z-scores: supply-like synthetic (trend + cycles), illustrative")
save(fig, "10_lookahead_z.png"); plt.show()

corr_naive_rolling = naive_z.corr(correct_z)
print(f"Correlation, naive vs rolling z-score: {corr_naive_rolling:.3f}")
print("The naive z-score looks plausible but is not reproducible in real time.")
print("On a trended series, the naive z-score is biased negative at the start")
print("(the early low values look much lower than the full-sample mean) and")
print("biased positive at the end -- the opposite of what we want for a signal.")

# %% [markdown]
# **Key takeaway.** On a supply-like series with a strong upward trend, the naive full-sample z-score is biased downward in the early part of the sample (the start looks anomalously low relative to the eventual high mean) and biased upward at the end. This is the opposite direction from what a momentum-based signal should show. The rolling z-score (correct, 60-day) tracks the actual local state; the expanding z-score is intermediate. For production use, expanding z-scores with a minimum lookback (e.g. at least 180 days) are preferred. Full-sample z-scores should never be used to generate signals: they contaminate every observation with information from the future.
#
# **The deeper lesson** from Sections 10.1 to 10.5 is that DeFi data has more leakage modes than most analysts account for. A signal that looks strong in a naive backtest often disappears once survivorship bias, revision and look-ahead contamination are corrected. The discipline of Module 2 (data quality as a first-class activity) applies directly here: before trusting any DeFi-derived signal, enumerate the leakage modes and fix them.
#

# %% [markdown]
# ## 11. The capital-conditions dashboard
#
# **The single-page summary.** A capital-conditions board synthesises the signals from the previous sections into a quick-read dashboard. In practice, this is the artefact a desk produces at the start of each week: supply, net issuance, mint/burn, DeFi TVL, borrow rates, carry spread, and the dry-powder verdict, all on one page.
#
# The board below draws on everything computed above and is designed to be re-run as a live document. Each panel shows the most recent 12-24 months for recency, with the current value annotated.
#
# ### Reading the mint/burn ratio in panel 3
#
# The 30-day mint/burn ratio (Section 3) is printed in the top-right of panel 3. Its interpretation is directional:
#
# | Reading | What it signals |
# |---|---|
# | > 2.0 | Active accumulation: minting runs at more than double the burn rate; historically accompanies bull-market inflows |
# | 1.0 -- 2.0 | Mild expansion: net minting is positive but not extreme; neutral-to-constructive |
# | 0.5 -- 1.0 | Mild contraction: burning modestly outpaces minting; risk-off tilt but orderly |
# | < 0.5 | Significant contraction: burning dominates by more than 2:1; historically accompanies de-leveraging and risk-off exits |
# | **< 0.3** | **Extreme contraction:** the lowest readings in the historical record, coinciding with acute stress events (e.g. LUNA collapse May 2022, FTX November 2022) |
#
# > A ratio below 0.3x means capital is leaving the stablecoin ecosystem faster than it is entering by a factor of more than 3:1. This is not a "buy the dip" signal in isolation: it can persist for weeks as forced sellers clear their books. Cross-check with the supply z-score (panel 2) and DeFi TVL trend (panel 5) before drawing conclusions.
#
# **When the ratio drops below 0.3x, the staging ground is actively draining.** The appropriate response on a research desk is to raise the bar for new leveraged positions, verify that DeFi TVL is not in free-fall, and check whether the supply z-score is also negative (confirming broad de-risking) or still positive (suggesting the contraction is localised rather than systemic).
#

# %%
# --- Chart 11: capital-conditions dashboard (multi-panel summary) ------------
# Helper: tail(N days) -- Series.last() was removed in pandas 3.0
def tail_days(s, n=730):
    """Return the last n calendar days of a Series (pandas-3 compatible)."""
    cutoff = s.index[-1] - pd.Timedelta(days=n)
    return s.loc[s.index >= cutoff]

fig, axes = plt.subplots(3, 2, figsize=(16, 13), layout="constrained")
axes = axes.flatten()

# Panel 1: supply level (last 24 months)
ax = axes[0]
s24 = tail_days(sup_bn, 730)
ax.fill_between(s24.index, s24.values, color=PALETTE["blue"], alpha=0.25)
ax.plot(s24.index, s24.values, color=PALETTE["blue"], linewidth=1.4)
ax.set_ylabel("USD bn")
cur_sup = s24.iloc[-1]
ax.annotate(f"${cur_sup:.0f}bn", xy=(s24.index[-1], cur_sup),
            xytext=(-55, 8), textcoords="offset points",
            fontsize=9.5, color=PALETTE["blue"])
panel(ax, "1. Stablecoin supply (USD bn)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

# Panel 2: supply z-score
ax = axes[1]
sz24 = tail_days(supply_z, 730)
ax.plot(sz24.index, sz24.values, color=PALETTE["blue"], linewidth=1.2)
ax.fill_between(sz24.index, sz24.values, 0,
                where=sz24.values > 0, color=PALETTE["green"], alpha=0.25)
ax.fill_between(sz24.index, sz24.values, 0,
                where=sz24.values < 0, color=PALETTE["red"], alpha=0.25)
ax.axhline(1.5,  color=PALETTE["green"], linestyle="--", linewidth=0.8)
ax.axhline(-1.5, color=PALETTE["red"],   linestyle="--", linewidth=0.8)
ax.axhline(0, color=PALETTE["grey"], linewidth=0.5, linestyle=":")
cur_sz = sz24.iloc[-1]
ax.annotate(f"{cur_sz:+.2f}s", xy=(sz24.index[-1], cur_sz),
            xytext=(-60, 5), textcoords="offset points", fontsize=9.5,
            color=PALETTE["green"] if cur_sz > 0 else PALETTE["red"])
panel(ax, "2. Supply z-score (90-day)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

# Panel 3: mint/burn ratio
ax = axes[2]
mbr24 = tail_days(mint_burn_ratio, 730).dropna()
ax.plot(mbr24.index, mbr24.values, color=PALETTE["teal"], linewidth=1.2)
ax.axhline(1.0, color=PALETTE["grey"], linewidth=0.9, linestyle="--")
ax.fill_between(mbr24.index, 1, mbr24.values,
                where=mbr24.values > 1, color=PALETTE["green"], alpha=0.25)
ax.fill_between(mbr24.index, 1, mbr24.values,
                where=mbr24.values < 1, color=PALETTE["red"], alpha=0.25)
cur_mb = mbr24.iloc[-1]
ax.annotate(f"{cur_mb:.2f}x", xy=(mbr24.index[-1], cur_mb),
            xytext=(-55, 5), textcoords="offset points", fontsize=9.5, color=PALETTE["teal"])
panel(ax, "3. Mint/burn ratio (30-day)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

# Panel 4: dry-powder score
ax = axes[3]
dp24 = tail_days(aligned["dp_score"], 730)
ax.plot(dp24.index, dp24.values, color=PALETTE["amber"], linewidth=1.2)
ax.axhline(dp75, color=PALETTE["green"], linewidth=0.8, linestyle="--", label=f"p75={dp75:.1f}")
ax.axhline(0, color=PALETTE["grey"], linewidth=0.5, linestyle=":")
ax.legend(loc="upper left", fontsize=9)
cur_dp = dp24.iloc[-1]
ax.annotate(f"{cur_dp:.2f}", xy=(dp24.index[-1], cur_dp),
            xytext=(-55, 5), textcoords="offset points", fontsize=9.5, color=PALETTE["amber"])
panel(ax, "4. Dry-powder score")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

# Panel 5: DeFi TVL
ax = axes[4]
t24 = tail_days(tvl_bn, 730)
ax.fill_between(t24.index, t24.values, color=PALETTE["teal"], alpha=0.25)
ax.plot(t24.index, t24.values, color=PALETTE["teal"], linewidth=1.4)
ax.set_ylabel("USD bn")
cur_tvl = t24.iloc[-1]
ax.annotate(f"${cur_tvl:.0f}bn", xy=(t24.index[-1], cur_tvl),
            xytext=(-60, 5), textcoords="offset points", fontsize=9.5, color=PALETTE["teal"])
panel(ax, "5. Total DeFi TVL (USD bn)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

# Panel 6: carry spread or APY snapshot
ax = axes[5]
if len(aave_usdc_hist) and len(lido_hist):
    cs24 = tail_days(combined["carry_spread"], 730)
    ax.fill_between(cs24.index, cs24.values, 0,
                    where=cs24.values > 0, color=PALETTE["red"], alpha=0.5, label="neg carry")
    ax.fill_between(cs24.index, cs24.values, 0,
                    where=cs24.values < 0, color=PALETTE["green"], alpha=0.5, label="pos carry")
    ax.axhline(0, color=PALETTE["grey"], linewidth=0.8)
    ax.legend(loc="upper right", fontsize=9)
    cur_cs = cs24.iloc[-1]
    ax.annotate(f"{cur_cs:+.2f}%", xy=(cs24.index[-1], cur_cs),
                xytext=(-65, 5), textcoords="offset points", fontsize=9.5,
                color=PALETTE["red"] if cur_cs > 0 else PALETTE["green"])
    ax.set_ylabel("Spread (%)")
    panel(ax, "6. Borrow vs staking carry spread")
elif len(stable_pools):
    # Fall back to APY bar chart if historical not available
    sp = stable_pools.head(6)
    ax.barh(sp["symbol"] + " / " + sp["project"].str[:10],
            sp["apy"], color=PALETTE["blue"], alpha=0.7)
    ax.set_xlabel("Supply APY (%)")
    panel(ax, "6. Top stable lending APYs (current)")
else:
    panel(ax, "6. Carry spread: data unavailable")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

gtitle(fig, "Capital-conditions dashboard (DeFiLlama, Binance -- data as of run date)")
save(fig, "10_capital_conditions_dashboard.png"); plt.show()

# %%
# --- Print summary verdict table ---------------------------------------------
print("=" * 60)
print("CAPITAL CONDITIONS SUMMARY")
print("=" * 60)
print(f"  Total stablecoin supply : ${sup_bn.iloc[-1]:.1f}bn")
print(f"  Supply z-score (90d)    : {supply_z.iloc[-1]:+.2f} sigma")
print(f"  Net issuance z-score    : {issue_z.iloc[-1]:+.2f} sigma")
print(f"  Dry-powder score        : {aligned['dp_score'].iloc[-1]:.2f}  (p75 = {dp75:.2f})")
print(f"  Dry-powder verdict      : {verdict}")
print(f"  Permutation test p-value: {p_val_perm:.3f}")
print(f"  30-day mint/burn ratio  : {mint_burn_ratio.iloc[-1]:.2f}x")
print(f"  Current streak          : {current_streak:+d} days")
print(f"  Total DeFi TVL          : ${tvl_bn.iloc[-1]:.0f}bn")
if len(aave_usdc_hist):
    print(f"  USDC supply APY (lender): {aave_usdc_hist['apy'].iloc[-1]:.2f}%")
if len(lido_hist):
    print(f"  stETH staking yield     : {lido_hist['apy'].iloc[-1]:.2f}%")
if "combined" in dir() and len(combined):
    print(f"  Borrow vs staking spread: {combined['carry_spread'].iloc[-1]:+.2f}%")
print("=" * 60)

# %% [markdown]
# ## Further reading and resources
#
# ### Stablecoins: mechanics and market structure
#
# Gorton, G., & Zhang, J. (2021). **Taming Wildcat Stablecoins.** NBER Working Paper No. 29133 / Yale ICF Working Paper. Proposes a regulatory framework for stablecoins drawing on the history of wildcat banking. The core argument: a stablecoin is a demand deposit, and the question is whether the "bank" is regulated.
#
# Catalini, C., & de Gortari, A. (2021). **On the Economic Design of Stablecoins.** SSRN Working Paper. Analyses the economic trade-offs between fiat-backed, crypto-backed and algorithmic stablecoin designs.
#
# Lyons, R. K., & Viswanath-Natraj, G. (2023). **What Keeps Stablecoins Stable?** Journal of International Money and Finance, 131. DOI: 10.1016/j.jimonfin.2022.102777 Empirical study of stablecoin peg deviations and the factors that predict them.
#
# ### DeFi mechanics and lending
#
# Aave. (2023). **Aave V3 Technical Paper.** Available at https://github.com/aave/aave-v3-core/blob/master/techpaper/Aave_V3_Technical_Paper.pdf The definitive specification of the piecewise utilisation-rate model R(u), the kink function, and the liquidation mechanics used in the most-cited DeFi lending protocol.
#
# Qin, K., Zhou, L., Gamito, P., Jovanovic, P., & Gervais, A. (2021). **An Empirical Study of DeFi Liquidations: Incentives, Risks, and Instabilities.** ACM Internet Measurement Conference (IMC 2021). DOI: 10.1145/3487552.3487811 The best empirical paper on who gets liquidated, when, and how much the protocol recovers versus the borrower loses. Directly relevant to the liquidation cascade discussion in Section 8.
#
# Gudgeon, L., Werner, S., Perez, D., & Knottenbelt, W. J. (2020). **DeFi Protocols for Loanable Funds: Interest Rates, Liquidity and Market Efficiency.** ACM AFT 2020. arXiv: 2006.13922 Derives the equilibrium interest rate model for pooled lending; shows the conditions under which DeFi rates arbitrage to parity with CEX rates.
#
# ### Stablecoin velocity and the dry-powder concept
#
# Pernice, I. G. A., Gentzen, G., & Brünjes, J. (2023). **Stablecoin Velocity and the Cryptocurrency Demand.** arXiv: 2302.07999 One of the few academic treatments of stablecoin velocity as a distinct signal from supply level.
#
# Harvey, C. R., Liu, Y., & Zhu, H. (2016). **... and the Cross-Section of Expected Returns.** Review of Financial Studies, 29(1), 5-68. The multiple-testing discipline: shows that most published factors have t-statistics too small to be reliable. The framework applies directly to any narrative metric (including dry-powder) that is tested after the fact.
#
# ### DeFi data and tooling
#
# **DeFiLlama.** https://defillama.com -- the primary free data source used in this notebook. TVL methodology: https://docs.llama.fi
#
# **DeFiLlama Yields API.** https://yields.llama.fi/docs -- historical pool APYs, categories and protocol metadata. The `apy` field is the supply (lender) APY; the `apyBaseBorrow` field is the borrow APR (borrower pays).
#
# **Dune Analytics.** https://dune.com -- SQL-queryable blockchain data, including mint/burn transfer events, wallet-level liquidation data, and DEX swap directions. Free tier is sufficient for most queries; rate limits apply. Required for true velocity (transfer volume / supply) as DeFiLlama does not expose transfer volumes.
#
# **Aave Risk Dashboard.** https://app.aave.com/risk -- live utilisation, borrow rates and liquidation counts per market.
#
# *Links checked June 2026.*
#
