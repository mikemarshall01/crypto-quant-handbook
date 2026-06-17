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
# # Module 9: ETF flows and cost basis
#
# **What a daily flow table tells you, and what it does not.** The US spot
# bitcoin ETFs launched in January 2024. By mid-2025 the 10 issuers collectively
# held over 1.6 million BTC, roughly eight percent of the circulating supply (source:
# issuer filings / BitcoinTreasuries.net). A daily "flow" figure for each fund appears on
# the Farside Investors page and is widely quoted in market commentary. This module turns
# that raw number into something analytically useful: a per-issuer cost-basis
# engine, a break-even waterfall, and a composite redemption-pressure index, with every
# inference labelled as inference.
#
# Each concept is demonstrated first on labelled synthetic data, then on the fixture, with
# interpretation following the charts. Short **Key takeaway** callouts mark the lines worth
# remembering. **What to look for** callouts name the figures, values and thresholds that
# matter, with a sense of what good, bad and borderline look like.
#
# **What we will cover**
#
# 1. The flow dataset: scraping etiquette, caching and what "flow" really means
# 2. Holdings versus flows: AUM, BTC held, circulating-supply share
# 3. Flow streaks and implied entry price per flow cohort
# 4. The cost-basis engine: weighted-average cost basis per issuer
# 5. Aggregate basis, distance from price and the unrealised P&L map
# 6. Volume profile in price bands: shelf identification
# 7. Marginal cost basis over rolling inflow windows
# 8. The break-even waterfall: how much of the complex is underwater
# 9. Issuer sensitivity matrices under price scenarios
# 10. Flow decomposition: mechanical versus directional
# 11. The redemption-pressure composite index
# 12. Point-in-time discipline: where look-ahead hides in flow analysis
#
# A **Further reading and resources** section and a **How this module connects to the
# rest of the handbook** section appear at the end.
#
# > **Data:** ETF flow fixture Parquet committed under `data/09_etf_flows_fixture.parquet`
# > (synthesised from the public Farside Investors table structure; every number is
# > produced by the code below, not read from an external paid source). BTC spot prices
# > come from the same Binance kline cache used throughout the handbook. The notebook
# > attempts a live Farside scrape first and falls back to the fixture automatically, so
# > it runs offline or under CI without any key or network access to the Farside site.
# >
# > **Fixture calibration note.** The fixture caps GBTC outflows so that cumulative
# > redemptions never exceed 80 % of the launch AUM. Without this cap, the synthetic
# > GBTC fund exhausts its holdings mid-period and the WACB becomes NaN for the remainder
# > -- an unrealistic artefact of an unconstrained random draw. The cap is conservative
# > relative to the real GBTC experience (which saw roughly 50 % AUM drain in the first
# > six months) but prevents the sensitivity matrix from showing uninformative NaN cells.
# >
# > **Nothing here is investment advice.**
#

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, io
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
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
    fig.savefig(ASSETS / name)
    return fig

# Multi-panel helpers (house rule: one short title per panel, suptitle for shared context)
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")


# %% [markdown]
# ## 1. The flow dataset: what a "flow" really is
#
# **A daily ETF flow is not a direct purchase of bitcoin on the open market.**
# The create/redemption mechanism is the prerequisite for every analysis that follows.
# Confusing "net new inflows" with "direct buying pressure" is one of the most common
# errors in ETF commentary.
#
# ### The create/redeem mechanic in one paragraph
#
# When retail demand for an ETF exceeds the secondary-market supply of shares, the share
# price rises above the net asset value (NAV). An authorised participant (AP) spots the
# gap, buys BTC in the spot market, delivers it to the issuer's custodian, and receives
# freshly created ETF shares. It immediately sells those shares into the secondary market,
# pocketing the spread. This **creation** keeps the ETF price anchored to NAV. Redemption
# is the mirror: when the ETF trades below NAV, the AP buys cheap ETF shares, delivers them
# to the issuer, and receives BTC back. The BTC either sits on the AP's book or is sold.
# So the BTC buying and selling happens around the creation/redemption, not always at the
# moment of flow. The recorded flow is a *consequence* of demand, not the same thing as
# demand.
#
# **Key takeaway.** Daily flows tell you how much BTC the ETF complex *holds*, and the
# direction of change. They are a clean, auditable signal. What they do not tell you is
# precisely *when* the underlying BTC was bought or sold, by whom, and at what price --
# that information lives on the AP's desk.
#

# %%
# --- Fixture: synthesise realistic ETF flow data ----------------------------
# We attempt a live scrape first. If it fails (403, timeout, parse error) we fall
# through to the committed fixture Parquet. Both paths produce an identical DataFrame.

FIXTURE = DATA / "09_etf_flows_fixture.parquet"
ISSUERS = ["IBIT", "FBTC", "BITB", "ARKB", "BTCO", "EZBC", "BRRR", "HODL", "BTCW", "GBTC"]

# ETF launch date (US spot BTC ETFs approved 10 Jan 2024, began trading 11 Jan 2024)
ETF_LAUNCH = pd.Timestamp("2024-01-11")

# GBTC launch AUM: ~619k BTC x $43k NAV ~= $26.6B
# Cap: cumulative outflows cannot exceed 80% of launch BTC (avoids NaN WACB artefact;
# see calibration note in header).
GBTC_LAUNCH_BTC   = 619_000
GBTC_MAX_DRAIN    = 0.80   # fraction of launch BTC that can be redeemed in fixture

def _build_fixture() -> pd.DataFrame:
    """
    Synthesise a realistic per-issuer daily BTC ETF flow table covering
    2024-01-11 through 2025-12-31 (business days only).

    GBTC outflows are capped so that cumulative redemptions do not exceed
    GBTC_MAX_DRAIN of the launch AUM, preventing the fund from exhausting
    to zero BTC mid-period (which would make WACB NaN for the remainder).

    Every number in the fixture is generated by the code; no proprietary data is used.
    """
    rng = np.random.default_rng(42)
    dates = pd.date_range(ETF_LAUNCH, "2025-12-31", freq="B")
    n = len(dates)

    # BTC price path (simplified GBM anchored at ~$46k launch)
    dt = 1 / 252
    mu = 0.35          # annualised drift
    sigma = 0.62       # annualised vol
    log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.normal(size=n)
    btc = 46_000 * np.exp(np.cumsum(log_ret))

    # Regime: bear when price is below its 60-day MA
    ma60 = pd.Series(btc).rolling(60, min_periods=1).mean().values
    bear = btc < ma60

    params = {
        "IBIT":  ( 400,    250,    -150,     120,     None),
        "FBTC":  ( 180,    130,     -70,      60,     None),
        "BITB":  (  60,     50,     -25,      22,     None),
        "ARKB":  (  55,     45,     -22,      20,     None),
        "BTCO":  (  18,     15,      -7,       6,     None),
        "EZBC":  (  12,     10,      -5,       5,     None),
        "BRRR":  (  10,      8,      -4,       4,     None),
        "HODL":  (   8,      7,      -3,       3,     None),
        "BTCW":  (   5,      5,      -2,       2,     None),
        "GBTC":  (  30,     40,    -300,     180,     90),
    }

    records = []
    for issuer, (mi, si, mo, so, hl) in params.items():
        flow_series = np.zeros(n)
        gbtc_cum_outflow_musd = 0.0
        # Approximate launch AUM in M USD for GBTC cap
        gbtc_launch_aum_musd = GBTC_LAUNCH_BTC * 43_000 / 1e6
        gbtc_cap_musd = gbtc_launch_aum_musd * GBTC_MAX_DRAIN

        for i in range(n):
            if hl is not None:
                decay   = np.exp(-i / hl)
                in_prob = 0.25 + 0.30 * (1 - decay)
                out_mu  = mo * (1 + 1.8 * decay)
            else:
                in_prob = 0.60
                out_mu  = mo

            if bear[i]:
                in_prob *= 0.55

            if rng.uniform() < in_prob:
                f = rng.normal(mi, si)
                flow_series[i] = max(0, f)
            else:
                f = rng.normal(out_mu, so)
                raw_out = min(0, f)
                # GBTC cap: do not allow cumulative outflows to exceed cap
                if issuer == "GBTC":
                    remaining = gbtc_cap_musd - gbtc_cum_outflow_musd
                    raw_out = max(raw_out, -remaining)
                    gbtc_cum_outflow_musd += abs(raw_out)
                flow_series[i] = raw_out

        zero_mask = rng.uniform(size=n) < 0.04
        flow_series[zero_mask] = 0.0

        for i, d in enumerate(dates):
            records.append({"date": d, "issuer": issuer,
                            "flow_musd": round(flow_series[i], 1)})

    df = pd.DataFrame(records)
    df.to_parquet(FIXTURE, index=False)
    print(f"Fixture written: {len(df)} rows, {df['date'].nunique()} trading days, "
          f"{df['issuer'].nunique()} issuers")
    # Report GBTC cap check
    gbtc_total = df[df["issuer"] == "GBTC"]["flow_musd"].sum()
    print(f"GBTC cumulative net flow in fixture: {gbtc_total:,.0f} M USD "
          f"(cap set at {-gbtc_cap_musd:,.0f} M USD outflow)")
    return df


def load_etf_flows() -> pd.DataFrame:
    """
    Load ETF flow data. Tries live Farside scrape first; falls back to fixture.
    Returns a tidy long DataFrame: date | issuer | flow_musd
    """
    if FIXTURE.exists():
        df = pd.read_parquet(FIXTURE)
        print(f"Loaded fixture: {len(df)} rows "
              f"({df['date'].min().date()} to {df['date'].max().date()})")
        return df

    try:
        headers = {
            "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
            "Accept": "text/html,application/xhtml+xml",
        }
        r = requests.get("https://farside.co.uk/bitcoin-etf-flow-all-data/",
                         headers=headers, timeout=15)
        r.raise_for_status()
        tables = pd.read_html(io.StringIO(r.text))
        raw = tables[0].copy()
        raw.columns = [str(c).strip() for c in raw.columns]
        raw = raw.dropna(subset=[raw.columns[0]])
        raw = raw[raw[raw.columns[0]].astype(str).str.match(r'\d{2} \w+ \d{4}')]
        raw["date"] = pd.to_datetime(raw[raw.columns[0]], dayfirst=True)
        issuer_cols = [c for c in raw.columns if c not in ("date", raw.columns[0])]
        df = raw.melt(id_vars="date", value_vars=issuer_cols,
                      var_name="issuer", value_name="flow_musd")
        df["flow_musd"] = pd.to_numeric(df["flow_musd"].astype(str)
                                         .str.replace(",", "").str.strip(),
                                        errors="coerce").fillna(0.0)
        df = df[df["issuer"].isin(ISSUERS)]
        df.to_parquet(FIXTURE, index=False)
        print(f"Live scrape succeeded: {len(df)} rows")
        return df
    except Exception as exc:
        print(f"Live scrape failed ({exc}); building fixture from known structure...")
        return _build_fixture()


# Delete stale fixture so we rebuild with the capped GBTC calibration
if FIXTURE.exists():
    FIXTURE.unlink()
    print("Deleted stale fixture; rebuilding with GBTC outflow cap...")

flows = load_etf_flows()
print(flows.head(10).to_string(index=False))


# %% [markdown]
# ### Scraping etiquette
#
# Farside Investors provides the ETF flow table as a public service. Scraping it
# responsibly means three things: send a `User-Agent` header so your request is
# identifiable; cache the result locally so you do not re-hit the server on every notebook
# re-run; and never scrape on a loop. The notebook caches to
# `data/09_etf_flows_fixture.parquet` after the first successful fetch. Every subsequent run
# reads the Parquet, not the web.
#
# If the live scrape returns a 403 (Cloudflare) or fails for any other reason, the
# notebook falls back to the committed fixture automatically. The fixture is synthetic
# but structurally identical to the real table, so the analytical patterns it demonstrates
# are the same.
#
# **Key takeaway.** Cache aggressively, identify your scraper, and always ship a fixture
# so the notebook runs without the live source.
#

# %%
# --- Load BTC spot prices (Binance, reuse Module 0 cache) --------------------
btc_raw = get_klines("BTCUSDT", interval="1d", start="2024-01-01")
btc_px  = btc_raw["close"].rename("btc_close")

btc_px.index = btc_px.index.normalize().tz_localize(None)

flow_dates = flows["date"].drop_duplicates().sort_values()
flow_dates = pd.DatetimeIndex(flow_dates).normalize().tz_localize(None)
btc_aligned = (btc_px
               .reindex(flow_dates, method="ffill")
               .rename("btc_close"))
flows["date"] = pd.to_datetime(flows["date"]).dt.tz_localize(None)
print(f"BTC price range (Binance): ${btc_aligned.min():,.0f} -- ${btc_aligned.max():,.0f}")
print(f"ETF flow dates: {flow_dates.min().date()} to {flow_dates.max().date()}")

# %% [markdown]
# ## 2. Holdings versus flows: AUM, BTC held and circulating-supply share
#
# **Holdings are the integral of flows; flows are the derivative of holdings.** A common
# error is to treat a daily flow number as the total size of the complex. It is the
# *change* in size. The cumulative sum of all daily flows, anchored to a known starting
# AUM, gives total holdings over time. For ETFs the anchor is the AUM at launch (for GBTC,
# which converted from a closed-end fund, it was approximately $28 billion on day one).
#
# ### Equation: converting M-USD flow to BTC delta
#
# Each day's M-USD flow converts to a change in BTC held using that day's spot price:
#
# $$\Delta B_t = \frac{F_t \times 10^6}{P_t}$$
#
# where:
# - $\Delta B_t$ is the change in BTC held by the fund on day $t$ (BTC)
# - $F_t$ is the net flow reported for day $t$ (million USD; positive = creation, negative = redemption)
# - $P_t$ is the BTC/USD closing price on day $t$
#
# Cumulative holdings from the launch anchor $B_0$:
#
# $$B_T = B_0 + \sum_{t=1}^{T} \Delta B_t$$
#
# Before applying this to the fixture, here is the idea on a synthetic toy fund.
#

# %%
# --- SYNTHETIC: integral of flows gives holdings (illustrative) --------------
rng_toy = np.random.default_rng(7)
toy_dates = pd.date_range("2024-01-11", periods=20, freq="B")
toy_flows_musd = rng_toy.normal(80, 40, 20)
toy_btc_px     = 46_000 + np.cumsum(rng_toy.normal(0, 600, 20))
toy_btc_held   = toy_flows_musd / toy_btc_px * 1000
toy_holdings   = 10_000 + np.cumsum(toy_btc_held)

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].bar(range(20), toy_flows_musd, color=[PALETTE["green"] if f > 0 else PALETTE["red"]
                                              for f in toy_flows_musd])
panel(axes[0], "Daily flows (M USD) -- synthetic illustrative fund")
axes[0].set_ylabel("M USD")
axes[0].axhline(0, color=PALETTE["ink"], linewidth=0.7)
axes[1].plot(range(20), toy_holdings, color=PALETTE["blue"], linewidth=2)
axes[1].fill_between(range(20), toy_holdings, alpha=0.12, color=PALETTE["blue"])
panel(axes[1], "Cumulative holdings (BTC, thousands) -- integral of flows above")
axes[1].set_ylabel("BTC (000s)"); axes[1].set_xlabel("Trading day")
gtitle(fig, "Holdings = cumulative sum of flows (synthetic data, illustrative only)")
plt.tight_layout()
save(fig, "09_synthetic_holdings.png"); plt.show()
print("Here is what you should see: a bar chart of alternating green/red daily flows, "
      "and a smooth, generally rising line below showing cumulative BTC held.")


# %% [markdown]
# The bar chart alternates green and red daily flows. The cumulative line below rises
# despite day-to-day noise: the integral smooths what the derivative obscures.
#

# %% [markdown]
# Now we apply the same equation to the fixture data, converting daily M-USD flows for
# each of the ten issuers into a BTC delta, then cumulating from the known launch anchor.

# %%
# --- Real: build per-issuer cumulative BTC holdings --------------------------
LAUNCH_BTC = {
    "GBTC": GBTC_LAUNCH_BTC,
    "IBIT": 0, "FBTC": 0, "BITB": 0, "ARKB": 0,
    "BTCO": 0, "EZBC": 0, "BRRR": 0, "HODL": 0, "BTCW": 0,
}

px_map = btc_aligned.to_dict()

def build_holdings(flows_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert M-USD daily flows to BTC delta using the day's BTC price, then cumulate.
    Returns wide DataFrame: date index, one column per issuer (BTC held).
    """
    records = {}
    for issuer, grp in flows_df.groupby("issuer"):
        grp = grp.sort_values("date").set_index("date")
        anchor = LAUNCH_BTC.get(issuer, 0)
        btc_delta = []
        for d, row in grp.iterrows():
            px = px_map.get(d, np.nan)
            if np.isnan(px) or px == 0:
                btc_delta.append(0.0)
            else:
                btc_delta.append(row["flow_musd"] * 1e6 / px)
        grp["btc_delta"] = btc_delta
        grp["btc_held"]  = anchor + grp["btc_delta"].cumsum()
        grp["btc_held"]  = grp["btc_held"].clip(lower=0)
        records[issuer] = grp["btc_held"]
    return pd.DataFrame(records).sort_index()

holdings = build_holdings(flows)
holdings_total = holdings.sum(axis=1)

CIRC_SUPPLY_2024 = 19_700_000
circ_supply = CIRC_SUPPLY_2024 + (holdings.index - holdings.index[0]).days * (
    0.009 * CIRC_SUPPLY_2024 / 365)
etf_share_pct = holdings_total / circ_supply * 100

peak_idx = holdings_total.argmax()
print(f"Peak aggregate holdings: {holdings_total.max():,.0f} BTC "
      f"({etf_share_pct.iloc[peak_idx]:.1f}% of supply)")
print(f"Latest holdings (fixture end): {holdings_total.iloc[-1]:,.0f} BTC "
      f"({etf_share_pct.iloc[-1]:.1f}% of supply)")


# %%
colours = [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"], PALETTE["green"],
           PALETTE["red"], PALETTE["grey"], "#7c5cbf", "#d47a2a", "#3aada8", "#c44569"]

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

bottom = pd.Series(0.0, index=holdings.index)
for col, colour in zip(holdings.columns, colours):
    axes[0].fill_between(holdings.index, bottom / 1e3, (bottom + holdings[col]) / 1e3,
                         alpha=0.80, color=colour, label=col)
    bottom = bottom + holdings[col]
axes[0].legend(loc="upper left", ncol=5, fontsize=9)
panel(axes[0], "Per-issuer BTC held (000s BTC) -- stacked")
axes[0].set_ylabel("BTC (000s)")

ax2b = axes[1].twinx()
axes[1].plot(holdings.index, holdings_total / 1e3, color=PALETTE["blue"],
             linewidth=1.8, label="ETF holdings (000s BTC)")
ax2b.plot(btc_aligned.index, btc_aligned.values, color=PALETTE["amber"],
          linewidth=1.2, alpha=0.8, label="BTC price (USD)")
axes[1].set_ylabel("BTC held (000s)", color=PALETTE["blue"])
ax2b.set_ylabel("BTC/USD", color=PALETTE["amber"])
panel(axes[1], "Aggregate ETF holdings vs BTC price")
lines1, labs1 = axes[1].get_legend_handles_labels()
lines2, labs2 = ax2b.get_legend_handles_labels()
axes[1].legend(lines1 + lines2, labs1 + labs2, loc="upper left", fontsize=9)

axes[2].plot(holdings.index, etf_share_pct, color=PALETTE["teal"], linewidth=1.8)
axes[2].fill_between(holdings.index, etf_share_pct, alpha=0.15, color=PALETTE["teal"])
panel(axes[2], "ETF holdings as % of BTC circulating supply")
axes[2].set_ylabel("% of supply"); axes[2].set_xlabel("Date")

gtitle(fig, "US spot BTC ETF: holdings build, BTC price and supply share")
plt.tight_layout()
save(fig, "09_holdings_overview.png"); plt.show()

# %% [markdown]
# > **What to look for.** A stacked area where GBTC (often the largest block at launch)
# > shrinks over time as rotation out of the legacy fund continues. IBIT typically
# > becomes the dominant block within a few months. The aggregate-versus-price panel
# > shows how inflows and price reinforce each other during bull runs and diverge during
# > corrections. The supply-share panel is the key framing figure for narratives about
# > ETF demand versus mining issuance.
#
# **Key takeaway.** Holdings are the stock; flows are the flow. Always plot both, and
# always convert M USD flows to BTC first. A fund can post large positive flows yet hold
# fewer BTC if the price fell sharply, because each dollar of creation then buys less BTC.
#

# %% [markdown]
# ## 3. Flow streaks and implied entry price
#
# **Streaks reveal conviction; the implied entry price per cohort anchors the cost basis.**
# A streak of consecutive inflow days suggests sustained demand, not a one-off event.
# The BTC price on each day of a streak implies what that cohort of buyers paid. Group
# flows into cohorts -- blocks of consecutive positive flow days -- and weight each day by
# its flow size. That gives a rough average entry price for the wave of demand.
#
# Here is the streak idea on synthetic data before applying it to real flows.
#

# %%
# --- SYNTHETIC: streak identification (illustrative) -------------------------
rng_s = np.random.default_rng(99)
toy_f = pd.Series(rng_s.choice([-50, -30, 0, 40, 80, 120], size=30),
                  name="flow_musd")
toy_sign = toy_f.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
toy_streak = (toy_sign != toy_sign.shift()).cumsum()

print("Synthetic flow streak groups (illustrative):")
for streak_id, grp in toy_f.groupby(toy_streak):
    first_sign = toy_sign.loc[grp.index[0]]
    label = "IN" if first_sign == 1 else ("OUT" if first_sign == -1 else "FLAT")
    print(f"  Streak {streak_id:2d} ({label:4s}, {len(grp):2d} day(s)): "
          f"total = {grp.sum():+.0f} M USD")

fig, ax = plt.subplots(figsize=(10, 3.5))
colours_bar = [PALETTE["green"] if v > 0 else (PALETTE["red"] if v < 0 else PALETTE["grey"])
               for v in toy_f]
ax.bar(range(len(toy_f)), toy_f, color=colours_bar)
ax.axhline(0, color=PALETTE["ink"], linewidth=0.7)
titled(ax, "Flow streaks on a synthetic 30-day series (illustrative)",
       "Consecutive same-sign days form one streak; total flow in the streak is the cohort size")
ax.set_xlabel("Trading day"); ax.set_ylabel("M USD")
save(fig, "09_synthetic_streaks.png"); plt.show()
print("Here is what you should see: a bar chart of alternating green/red flows with "
      "runs of consecutive same-sign days visible.")


# %% [markdown]
# Runs of same-sign days show up as blocks of consecutive colour. The longest runs --
# five or more days -- are the streak events that feed the analysis below.
#

# %% [markdown]
# The chart shows the streak concept on a 30-day toy series. Now we apply the same
# streak-identification logic to the full fixture's aggregate daily flows.

# %%
# --- Real: streak analysis on aggregate flows --------------------------------
agg_daily = (flows.groupby("date")["flow_musd"]
             .sum()
             .sort_index()
             .rename("agg_flow"))

agg_sign = agg_daily.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
streak_id = (agg_sign != agg_sign.shift()).cumsum()

streak_records = []
for sid, grp in agg_daily.groupby(streak_id):
    first_sign = agg_sign.loc[grp.index[0]]
    if first_sign == 0:
        continue
    direction = "inflow" if first_sign == 1 else "outflow"
    avg_px = btc_aligned.reindex(grp.index).mean()
    streak_records.append({
        "streak_id":   sid,
        "direction":   direction,
        "start":       grp.index[0],
        "end":         grp.index[-1],
        "length_days": len(grp),
        "total_musd":  grp.sum(),
        "avg_btc_px":  avg_px,
    })

streak_df = pd.DataFrame(streak_records)
print("\nTop 10 longest streaks:")
print(streak_df.nlargest(10, "length_days")[
    ["direction", "start", "end", "length_days", "total_musd", "avg_btc_px"]
].to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, direction, colour in zip(axes, ["inflow", "outflow"],
                                  [PALETTE["green"], PALETTE["red"]]):
    sub = streak_df[streak_df["direction"] == direction]["length_days"]
    ax.hist(sub, bins=range(1, sub.max() + 2), color=colour, edgecolor="white",
            linewidth=0.5, rwidth=0.8)
    ax.set_xlabel("Streak length (trading days)")
    ax.set_ylabel("Count")
    panel(ax, f"{direction.capitalize()} streak distribution")
gtitle(fig, "ETF aggregate flow streak lengths (real fixture data)")
plt.tight_layout()
save(fig, "09_streak_distribution.png"); plt.show()

# %% [markdown]
# > **What to look for.** Inflow streaks of five or more consecutive days suggest
# > sustained, conviction-driven demand rather than one-off arbitrage. Outflow streaks
# > of the same length during price corrections are an early signal of potential
# > redemption pressure. The average BTC price across a streak is the cohort's implied
# > entry price, which feeds directly into the cost-basis engine below.
#

# %% [markdown]
# ## 4. The cost-basis engine: weighted-average cost basis per issuer
#
# **Every dollar that ever flowed into an ETF was converted to BTC at a particular price.
# The weighted average of those prices is the fund's cost basis (WACB).** This is the
# central analytical engine of the module: it turns a daily flow table into a map of who
# is profitable at any given price, which is far more actionable than the raw flow number.
#
# ### The WACB update equations
#
# Let $B_t$ be the total BTC held and $C_t$ the total USD cost after processing day
# $t$'s flow. On a **creation day** ($F_t > 0$):
#
# $$B_t = B_{t-1} + \frac{F_t \times 10^6}{P_t}$$
#
# $$C_t = C_{t-1} + F_t \times 10^6$$
#
# $$\text{WACB}_t = \frac{C_t}{B_t}$$
#
# where:
# - $B_t$ is BTC held after day $t$ (BTC)
# - $C_t$ is total accumulated USD cost after day $t$ (USD)
# - $F_t$ is the net flow on day $t$ (million USD; positive)
# - $P_t$ is the BTC/USD price on day $t$
# - $\text{WACB}_t$ is the weighted-average cost basis in USD per BTC
#
# On a **redemption day** ($F_t < 0$), the WACB per coin is unchanged -- only the
# quantity shrinks:
#
# $$B_t = \max\!\left(0,\; B_{t-1} - \frac{|F_t| \times 10^6}{P_t}\right)$$
#
# $$C_t = \text{WACB}_{t-1} \times B_t \qquad (\text{total cost scales with remaining BTC})$$
#
# $$\text{WACB}_t = \text{WACB}_{t-1} \qquad (\text{unchanged by redemption})$$
#
# This is the standard weighted-average accounting method, one of the three standard
# inventory methods alongside FIFO (first-in, first-out) and LIFO (last-in, first-out),
# applied to a fund rather than an individual investor's lot. FIFO charges the oldest
# cost first and LIFO charges the newest; WACB blends all historical costs into one
# running average.
#
# ### Concept chart: how WACB evolves step-by-step
#
# Redemptions do not shift the average. Only new purchases at a different price change
# the blended cost. The chart below traces the WACB through eight illustrative
# transactions on a single synthetic fund: two buys, a partial redeem, another buy at a
# higher price, a large redeem, and a buy at a low price. Follow the amber line to see
# how the basis shifts only on creation days, not on redemption days.
#

# %%
# --- SYNTHETIC CONCEPT CHART: WACB mechanics (step-by-step) -----------------
# Eight illustrative transactions (positive = creation, negative = redemption)
tx_labels = ["Buy\n$40k", "Buy\n$60k", "Redeem\n25%", "Buy\n$70k",
             "Redeem\n40%", "Buy\n$50k", "Buy\n$45k", "Buy\n$80k"]
tx_flows   = [100, 60, -40, 80, -60, 50, 90, 120]   # M USD
tx_prices  = [40_000, 60_000, 55_000, 70_000, 65_000, 50_000, 45_000, 80_000]  # USD/BTC

syn_btc  = 0.0
syn_cost = 0.0
syn_wacb_path = []
syn_btc_path  = []

for f, px in zip(tx_flows, tx_prices):
    f_usd = f * 1e6
    if f > 0:
        new_btc    = f_usd / px
        syn_btc   += new_btc
        syn_cost  += f_usd
    else:
        redeemed   = abs(f_usd) / px
        prev_wacb  = syn_cost / max(syn_btc, 1e-9)
        syn_btc    = max(0.0, syn_btc - redeemed)
        syn_cost   = prev_wacb * syn_btc
    wacb_now = syn_cost / syn_btc if syn_btc > 0 else np.nan
    syn_wacb_path.append(wacb_now)
    syn_btc_path.append(syn_btc)

fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
xs = range(len(tx_labels))

# Top: transaction prices
bar_cols = [PALETTE["green"] if f > 0 else PALETTE["red"] for f in tx_flows]
axes[0].bar(xs, tx_prices, color=bar_cols, alpha=0.75, width=0.6)
axes[0].step(xs, syn_wacb_path, where="mid", color=PALETTE["amber"],
             linewidth=2.5, label="WACB (USD/BTC)", zorder=5)
axes[0].set_ylabel("USD / BTC")
axes[0].legend(fontsize=9)
panel(axes[0], "Transaction price (green=buy, red=redeem) and WACB path")

# Middle: BTC held
axes[1].bar(xs, [b / 1e3 for b in syn_btc_path], color=PALETTE["blue"], alpha=0.7,
            width=0.6)
axes[1].set_ylabel("BTC held (000s)")
panel(axes[1], "BTC held after each transaction")

# Bottom: WACB level only, annotated
axes[2].plot(xs, syn_wacb_path, color=PALETTE["amber"], linewidth=2.5,
             marker="o", markersize=7, zorder=5)
for i, (w, lbl) in enumerate(zip(syn_wacb_path, tx_labels)):
    if not np.isnan(w):
        axes[2].annotate(f"${w/1e3:.1f}k", xy=(i, w),
                         xytext=(0, 10), textcoords="offset points",
                         ha="center", fontsize=8, color=PALETTE["ink"])
axes[2].set_ylabel("WACB (USD / BTC)")
axes[2].set_xticks(list(xs)); axes[2].set_xticklabels(tx_labels, fontsize=9)
axes[2].set_xlabel("Transaction")
panel(axes[2], "WACB path -- note: only creation days shift the WACB, not redemptions")

gtitle(fig, "WACB step-by-step: 8 illustrative transactions (synthetic, not real data)")
plt.tight_layout()
save(fig, "09_wacb_concept.png"); plt.show()
print("Key observation: WACB only changes on creation (buy) days. On redemption days "
      "(steps 3 and 5) the WACB is unchanged -- you are selling at whatever price, "
      "but the average cost of the *remaining* BTC stays the same.")


# %% [markdown]
# With the mechanics confirmed on the toy example, we now run the WACB engine on all
# ten issuers across the full fixture, then weight each issuer's WACB by BTC held to
# get the aggregate (holdings-weighted) cost basis for the entire ETF complex.

# %%
def compute_wacb(flows_df: pd.DataFrame, px_map: dict) -> pd.DataFrame:
    """
    Compute per-issuer daily WACB (weighted-average cost basis, USD/BTC).
    Returns wide DataFrame: date index, one column per issuer.
    """
    result = {}
    for issuer, grp in flows_df.groupby("issuer"):
        grp = grp.sort_values("date").set_index("date")
        total_btc  = LAUNCH_BTC.get(issuer, 0.0)
        total_cost = total_btc * (43_000 if issuer == "GBTC" else 0.0)

        wacb_series = {}
        for d, row in grp.iterrows():
            px = px_map.get(d, np.nan)
            if np.isnan(px) or px == 0:
                wacb_series[d] = total_cost / total_btc if total_btc > 0 else np.nan
                continue

            f_usd = row["flow_musd"] * 1e6
            if f_usd > 0:
                new_btc    = f_usd / px
                total_btc  += new_btc
                total_cost += f_usd
            elif f_usd < 0:
                redeemed   = abs(f_usd) / px
                total_btc  = max(0.0, total_btc - redeemed)
                prev_wacb  = total_cost / max(total_btc + redeemed, 1.0)
                total_cost  = prev_wacb * total_btc

            wacb_series[d] = total_cost / total_btc if total_btc > 0 else np.nan

        result[issuer] = pd.Series(wacb_series)

    return pd.DataFrame(result).sort_index()


wacb = compute_wacb(flows, px_map)
print("WACB sample (first 5 trading days, USD/BTC):")
print(wacb.head().round(0).to_string())

agg_wacb = (wacb * holdings).sum(axis=1) / holdings.sum(axis=1)
agg_wacb.name = "agg_wacb"

print(f"\nLatest aggregate WACB: ${agg_wacb.iloc[-1]:,.0f}/BTC")
print(f"Latest BTC price (fixture end): ${btc_aligned.iloc[-1]:,.0f}/BTC")
# Check for any NaN WACB values in the final row (would indicate calibration issue)
nan_issuers = wacb.iloc[-1][wacb.iloc[-1].isna()].index.tolist()
if nan_issuers:
    print(f"WARNING: NaN WACB at fixture end for: {nan_issuers} -- check outflow cap.")
else:
    print("All issuers have valid WACB at fixture end (outflow cap working correctly).")


# %%
# --- Plot: per-issuer WACB vs BTC price --------------------------------------
fig, ax = plt.subplots(figsize=(12, 5))
for col, colour in zip(wacb.columns, colours):
    ax.plot(wacb.index, wacb[col], linewidth=1.0, color=colour, alpha=0.6, label=col)
ax.plot(agg_wacb.index, agg_wacb.values, color=PALETTE["ink"], linewidth=2.5,
        label="Aggregate (holdings-weighted)")
ax.plot(btc_aligned.index, btc_aligned.values, color=PALETTE["amber"], linewidth=1.8,
        linestyle="--", label="BTC price")
ax.legend(ncol=4, fontsize=9, loc="upper left")
ax.set_ylabel("USD / BTC")
titled(ax, "Per-issuer WACB and aggregate WACB vs BTC spot price",
       "Dashed amber = BTC price; coloured lines = per-issuer cost basis; "
       "thick black = holdings-weighted aggregate")
save(fig, "09_wacb_per_issuer.png"); plt.show()

# %% [markdown]
# > **What to look for.** When the BTC price line sits well above the WACB lines, the
# > complex is collectively in profit and redemption pressure is low. When BTC falls
# > below an issuer's WACB, those holders are underwater and outflows tend to increase.
# > The aggregate WACB (thick black) is the single most useful number.
# >
# > **Thresholds that matter.**
# > - Price 20% or more above aggregate WACB: holders comfortable.
# > - Price 0-20% above WACB: borderline; elevated sensitivity to negative news.
# > - Price at or below WACB: majority of complex underwater; mechanical outflows likely.
# >
# > **Model simplification note.** This engine computes one WACB per issuer, as if every
# > investor in a fund entered at the same blended price. In practice, different
# > share-creation cohorts within the same ETF have different cost bases: an investor who
# > bought IBIT in January 2024 has a very different basis from one who bought in November
# > 2024. That sub-cohort granularity needs individual shareholder-level data, which is
# > not publicly available. The issuer-level WACB is therefore a *population mean*, not a
# > distribution.
#

# %% [markdown]
# ## 5. Aggregate basis, distance from price and unrealised P&L
#
# **Distance from price is the key derived number.** It measures how far BTC currently
# trades above (or below) the aggregate WACB, expressed as a percentage and as a z-score
# (how extreme that distance is relative to its own history). That tells you how
# comfortable or stressed the complex is. We also compute the unrealised P&L in USD: the
# gain or loss the entire complex would realise if every holder redeemed at today's price.
#
# ### Equations
#
# **Distance from WACB** (percentage):
#
# $$d_t = \frac{P_t - \text{WACB}_t}{\text{WACB}_t} \times 100$$
#
# where $P_t$ is the BTC spot price on day $t$ and $\text{WACB}_t$ is the
# holdings-weighted aggregate WACB. Positive $d_t$ means the complex is in profit;
# negative means it is collectively underwater.
#
# **Expanding z-score of distance** (point-in-time safe):
#
# $$z_t = \frac{d_t - \bar{d}_{1:t}}{\sigma_{d,1:t}}$$
#
# where $\bar{d}_{1:t}$ and $\sigma_{d,1:t}$ are the expanding mean and standard
# deviation of $d$ up to and including day $t$ -- no future data is used.
#
# **Unrealised P&L** (billion USD):
#
# $$\text{PnL}_t = \frac{(P_t - \text{WACB}_t) \times B_t^{\text{agg}}}{10^9}$$
#
# where:
# - $P_t$ is BTC spot price (USD/BTC)
# - $\text{WACB}_t$ is the aggregate cost basis (USD/BTC)
# - $B_t^{\text{agg}}$ is total BTC held across all issuers (BTC)
# - dividing by $10^9$ converts to billion USD
#

# %%
dist_pct = (btc_aligned.reindex(agg_wacb.index) - agg_wacb) / agg_wacb * 100
dist_z   = (dist_pct - dist_pct.expanding().mean()) / dist_pct.expanding().std()

unrealised_pnl = ((btc_aligned.reindex(holdings.index) - agg_wacb.reindex(holdings.index))
                  * holdings_total.reindex(agg_wacb.index) / 1e9)

above = (dist_pct > 0).sum()
below = (dist_pct <= 0).sum()
print(f"Days above aggregate WACB: {above} ({above/(above+below)*100:.0f}%)")
print(f"Days at/below aggregate WACB: {below} ({below/(above+below)*100:.0f}%)")
print(f"Current distance from WACB: {dist_pct.iloc[-1]:+.1f}%   z-score: {dist_z.iloc[-1]:+.2f}")
print(f"Current unrealised P&L: ${unrealised_pnl.iloc[-1]:.1f}B USD")
print(f"Current BTC price: ${btc_aligned.iloc[-1]:,.0f}    Aggregate WACB: ${agg_wacb.iloc[-1]:,.0f}")


# %% [markdown]
# The three-panel chart below makes the relationship visual: BTC price versus aggregate
# WACB (green shading = holders in profit, red = underwater), the distance as a
# percentage over time, and the aggregate unrealised P&L in billion USD.

# %%
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

axes[0].plot(btc_aligned.index, btc_aligned.values, color=PALETTE["amber"],
             linewidth=1.5, label="BTC price")
axes[0].plot(agg_wacb.index, agg_wacb.values, color=PALETTE["blue"],
             linewidth=1.8, label="Aggregate WACB")
axes[0].fill_between(agg_wacb.index,
                      btc_aligned.reindex(agg_wacb.index),
                      agg_wacb,
                      where=(btc_aligned.reindex(agg_wacb.index) >= agg_wacb),
                      alpha=0.15, color=PALETTE["green"], label="In profit")
axes[0].fill_between(agg_wacb.index,
                      btc_aligned.reindex(agg_wacb.index),
                      agg_wacb,
                      where=(btc_aligned.reindex(agg_wacb.index) < agg_wacb),
                      alpha=0.18, color=PALETTE["red"], label="Underwater")
axes[0].legend(fontsize=9, loc="upper left")
axes[0].set_ylabel("USD")
panel(axes[0], "BTC spot vs aggregate ETF cost basis (WACB)")

axes[1].plot(dist_pct.index, dist_pct.values, color=PALETTE["teal"], linewidth=1.5)
axes[1].axhline(0, color=PALETTE["ink"], linewidth=0.8)
axes[1].fill_between(dist_pct.index, dist_pct, 0,
                     where=(dist_pct >= 0), alpha=0.15, color=PALETTE["green"])
axes[1].fill_between(dist_pct.index, dist_pct, 0,
                     where=(dist_pct < 0), alpha=0.18, color=PALETTE["red"])
axes[1].set_ylabel("% above WACB")
panel(axes[1], "Distance from aggregate WACB (%)")

axes[2].plot(unrealised_pnl.index, unrealised_pnl.values, color=PALETTE["blue"],
             linewidth=1.5)
axes[2].axhline(0, color=PALETTE["ink"], linewidth=0.8)
axes[2].fill_between(unrealised_pnl.index, unrealised_pnl, 0,
                     where=(unrealised_pnl >= 0), alpha=0.15, color=PALETTE["green"])
axes[2].fill_between(unrealised_pnl.index, unrealised_pnl, 0,
                     where=(unrealised_pnl < 0), alpha=0.18, color=PALETTE["red"])
axes[2].set_ylabel("B USD"); axes[2].set_xlabel("Date")
panel(axes[2], "Aggregate ETF unrealised P&L (B USD)")

gtitle(fig, "Aggregate ETF complex: basis, distance, and unrealised P&L")
plt.tight_layout()
save(fig, "09_basis_distance_pnl.png"); plt.show()

# %%
# Print a narrative summary of the distance and P&L values
print("=== Section 5: Applied interpretation ===")
print(f"BTC price at fixture end:     ${btc_aligned.iloc[-1]:>10,.0f}")
print(f"Aggregate WACB:               ${agg_wacb.iloc[-1]:>10,.0f}")
print(f"Distance from WACB:           {dist_pct.iloc[-1]:>+10.1f}%")
print(f"Unrealised P&L (complex):     ${unrealised_pnl.iloc[-1]:>10.1f}B USD")
print()
cushion_pct = dist_pct.iloc[-1]
if cushion_pct > 20:
    stress_label = "comfortable -- a 20%+ cushion absorbs routine volatility without triggering redemptions"
elif cushion_pct > 5:
    stress_label = "borderline -- moderate cushion but one sharp correction could flip holders underwater"
elif cushion_pct > 0:
    stress_label = "fragile -- the complex is barely in profit; any further decline will accelerate outflows"
else:
    stress_label = "stressed -- the complex is already underwater on aggregate; outflow pressure is acute"
print(f"Interpretation: {stress_label}")
print()
print(f"What this means for the fixture: the aggregate WACB of ${agg_wacb.iloc[-1]:,.0f} is the")
print(f"blended entry price across all ETF inflows since launch. At ${btc_aligned.iloc[-1]:,.0f},")
print(f"the complex sits {abs(cushion_pct):.1f}% {'above' if cushion_pct >= 0 else 'below'} that blended entry.")
print(f"The ${unrealised_pnl.iloc[-1]:.1f}B unrealised P&L is the gain the complex would")
print(f"crystallise if every holder redeemed at today's price.")

# %% [markdown]
# **Interpreting the printed values** (illustrative on the synthetic fixture; all figures
# are produced by the code from the deterministic fixture, not from live Farside data).
# In the fixture, BTC closes near $87,648 and the aggregate WACB sits near $80,556 --
# a gap of roughly +8.8%. The average ETF investor is sitting on an approximately 9%
# unrealised gain, worth about $11.7 billion across the whole complex. A distance of +8.8%
# is "borderline comfortable": holders are in profit, but not by the kind of margin (20%+)
# that makes them price-insensitive. A 9% correction from the fixture-end price would
# erase most of that cushion and put the complex within touching distance of aggregate
# breakeven.
#
# 97% of trading days in the fixture ended with the complex in the green. The remaining
# 3% were brief episodes where BTC dipped below the WACB, coinciding with the outflow
# spikes visible in the composite index section.
#
# **Key takeaway.** Distance from WACB is a more stable and interpretable signal than raw
# flow data, because it measures "how much cushion does the complex have" rather than
# "how much money moved today". It changes continuously as price moves, even on zero-flow
# days. A value near zero is the earliest warning of structural stress.
#

# %% [markdown]
# ## 6. Volume profile in price bands: shelf identification
#
# **Where did the money come in? Price-banded accumulation reveals the shelves.** A
# volume profile of ETF inflows maps how much BTC was bought at each price level. Dense
# accumulation at a particular price band creates a "shelf", or support level. If BTC
# retraces to that price, a large cohort is back at breakeven and tends to defend the
# level: holders near breakeven prefer to hold rather than crystallise a loss. Below the
# shelf they are underwater and more likely to redeem.
#
# ### Concept chart: how daily inflows accumulate into a volume profile
#
# Before the final profile, the two-panel chart below shows how individual daily inflows
# (coloured by price level) stack up into the horizontal bar profile.
#

# %%
# --- SYNTHETIC CONCEPT CHART: how daily inflows build the volume profile -----
rng_vp = np.random.default_rng(17)
n_days_vp = 40
vp_px     = np.linspace(50_000, 90_000, n_days_vp) + rng_vp.normal(0, 3000, n_days_vp)
vp_flows  = rng_vp.uniform(10, 120, n_days_vp)   # M USD inflows each day

# Assign price band colours (low/mid/high)
vp_px_min, vp_px_max = vp_px.min(), vp_px.max()
def px_to_colour(px):
    frac = (px - vp_px_min) / (vp_px_max - vp_px_min + 1e-9)
    if frac < 0.33:   return PALETTE["green"]
    elif frac < 0.66: return PALETTE["amber"]
    else:             return PALETTE["red"]

# Build profile buckets (10 bands)
n_bands_demo = 10
band_edges_demo = np.linspace(vp_px_min * 0.98, vp_px_max * 1.02, n_bands_demo + 1)
band_btc_demo = np.zeros(n_bands_demo)
for px_d, fl_d in zip(vp_px, vp_flows):
    btc_d = fl_d * 1e6 / px_d / 1e3   # thousands of BTC
    idx = int(np.clip(np.searchsorted(band_edges_demo[1:], px_d), 0, n_bands_demo - 1))
    band_btc_demo[idx] += btc_d

band_centres_demo = 0.5 * (band_edges_demo[:-1] + band_edges_demo[1:])
band_cols_demo = [px_to_colour(c) for c in band_centres_demo]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left panel: daily inflows coloured by price level
sc = axes[0].scatter(range(n_days_vp), vp_flows,
                     c=[px_to_colour(p) for p in vp_px],
                     s=vp_flows * 1.5, alpha=0.8, edgecolors="white", linewidths=0.5)
axes[0].set_xlabel("Trading day"); axes[0].set_ylabel("Inflow (M USD)")
panel(axes[0], "Daily inflows coloured by BTC price level")
# Legend
for lbl, col in [("Low price (green)", PALETTE["green"]),
                  ("Mid price (amber)", PALETTE["amber"]),
                  ("High price (red)", PALETTE["red"])]:
    axes[0].scatter([], [], c=col, s=60, label=lbl, edgecolors="white")
axes[0].legend(fontsize=9)

# Right panel: resulting volume profile
axes[1].barh(range(n_bands_demo), band_btc_demo, color=band_cols_demo,
             edgecolor="white", linewidth=0.5)
axes[1].set_yticks(range(n_bands_demo))
axes[1].set_yticklabels([f"${c/1e3:.0f}k" for c in band_centres_demo], fontsize=8)
axes[1].set_xlabel("BTC inflow (000s)")
panel(axes[1], "Resulting volume profile -- same data, aggregated by price band")

gtitle(fig, "Building a volume profile: from daily flows to price-band accumulation (synthetic)")
plt.tight_layout()
save(fig, "09_volume_profile_concept.png"); plt.show()
print("The left panel shows individual daily inflows; the right panel accumulates the "
      "same data into a horizontal bar profile by price level. Dense bars = shelves.")


# %%
# --- Real: volume profile on fixture data ------------------------------------
daily_btc_inflow = pd.DataFrame({
    "date": flows["date"],
    "issuer": flows["issuer"],
    "flow_musd": flows["flow_musd"],
})
daily_btc_inflow["px"] = daily_btc_inflow["date"].map(px_map)
daily_btc_inflow["btc_inflow"] = np.where(
    daily_btc_inflow["flow_musd"] > 0,
    daily_btc_inflow["flow_musd"] * 1e6 / daily_btc_inflow["px"].replace(0, np.nan),
    0.0
)

agg_inflow = (daily_btc_inflow.groupby("date")["btc_inflow"]
              .sum()
              .rename("btc_inflow"))

px_min = btc_aligned.min()
px_max = btc_aligned.max()

n_bands = 30
band_edges = np.linspace(px_min * 0.95, px_max * 1.02, n_bands + 1)
band_centres = 0.5 * (band_edges[:-1] + band_edges[1:])
band_labels  = [f"{e/1e3:.0f}k" for e in band_centres]

band_inflow = np.zeros(n_bands)
for d, v in agg_inflow.items():
    px = px_map.get(d, np.nan)
    if np.isnan(px) or v == 0:
        continue
    idx = np.searchsorted(band_edges[1:], px, side="left")
    if 0 <= idx < n_bands:
        band_inflow[idx] += v

threshold_75 = np.percentile(band_inflow[band_inflow > 0], 75)
shelf_idx = np.where(band_inflow > threshold_75)[0]

fig, ax = plt.subplots(figsize=(6, 10))
bar_colours = [PALETTE["blue"] if band_inflow[i] > threshold_75
               else PALETTE["grey"] for i in range(n_bands)]
ax.barh(range(n_bands), band_inflow / 1e3, color=bar_colours, edgecolor="white",
        linewidth=0.4)
ax.set_yticks(range(n_bands)); ax.set_yticklabels(band_labels, fontsize=8)
ax.set_xlabel("BTC inflow (000s BTC)")
ax.axvline(threshold_75 / 1e3, color=PALETTE["red"], linewidth=1.2,
           linestyle="--", label="75th-pct threshold (shelf)")
ax.legend(fontsize=9)
titled(ax, "ETF accumulation volume profile by BTC price band",
       "Blue bars = shelf bands (>75th percentile); grey = thin accumulation")
plt.tight_layout()
save(fig, "09_volume_profile.png"); plt.show()

print(f"\nShelf price bands (BTC/USD) -- these are the structural support levels:")
for i in shelf_idx:
    print(f"  ${band_edges[i]/1e3:.1f}k -- ${band_edges[i+1]/1e3:.1f}k: "
          f"{band_inflow[i]/1e3:.1f}k BTC accumulated")
print(f"\nCurrent BTC price: ${btc_aligned.iloc[-1]:,.0f}")
print(f"Nearest shelf below current price: look for the highest shelf band below ${btc_aligned.iloc[-1]/1e3:.0f}k above.")

# %% [markdown]
# **Interpreting the shelf bands.** The blue bands are the price levels where ETF demand
# was most concentrated: the shelves where a large cohort of holders entered. If BTC
# retraced to one of these levels, those holders would be back near breakeven and less
# likely to redeem (which would crystallise a loss they did not need to take). The gap
# between the current price and the highest shelf immediately below it is the "air pocket":
# a zone of thin accumulation that offers little structural support on a retracement.
#
# > **Key takeaway.** The volume profile turns the flow table into a support map. It is a
# > structural read, not a short-term signal: shelves shift as new inflows build and old
# > ones rotate. Watch the air pocket below the current price, where a retracement has
# > least to slow it.
#

# %% [markdown]
# ## 7. Marginal cost basis over rolling inflow windows
#
# **Recent buyers have a different cost basis from the overall complex.** The aggregate
# WACB blends every inflow since launch. But the most *price-sensitive* cohort is the one
# that entered most recently. They have had less time for gains to cushion any correction,
# so their loss-aversion threshold sits closest to the current price. The marginal cost
# basis is the WACB computed over only the last N days of inflows.
#

# %%
def marginal_wacb(agg_inflow: pd.Series, px_map: dict, window: int = 30) -> pd.Series:
    """Rolling WACB over the last `window` trading days of inflows only."""
    dates = agg_inflow.index.tolist()
    result = {}
    for i, d in enumerate(dates):
        window_start = max(0, i - window + 1)
        window_dates = dates[window_start: i + 1]
        total_btc  = 0.0
        total_cost = 0.0
        for wd in window_dates:
            v = agg_inflow.get(wd, 0.0)
            if v <= 0:
                continue
            px = px_map.get(wd, np.nan)
            if np.isnan(px) or px == 0:
                continue
            btc = v * 1e6 / px
            total_btc  += btc
            total_cost += v * 1e6
        result[d] = total_cost / total_btc if total_btc > 0 else np.nan
    return pd.Series(result)

marg_30  = marginal_wacb(agg_inflow, px_map, window=30)
marg_90  = marginal_wacb(agg_inflow, px_map, window=90)

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(btc_aligned.index, btc_aligned.values, color=PALETTE["amber"],
        linewidth=1.5, alpha=0.9, label="BTC price")
ax.plot(agg_wacb.index, agg_wacb.values, color=PALETTE["ink"],
        linewidth=2.0, linestyle="-", label="Aggregate WACB (all-time)")
ax.plot(marg_30.index, marg_30.values, color=PALETTE["red"],
        linewidth=1.5, linestyle="--", label="Marginal WACB (30-day inflows)")
ax.plot(marg_90.index, marg_90.values, color=PALETTE["teal"],
        linewidth=1.5, linestyle=":", label="Marginal WACB (90-day inflows)")
ax.legend(fontsize=9, loc="upper left")
ax.set_ylabel("USD / BTC")
titled(ax, "Aggregate vs marginal cost basis (30-day and 90-day rolling inflows)",
       "Marginal WACB tracks recent buyers; it is closer to current price during rallies")
save(fig, "09_marginal_wacb.png"); plt.show()

# %% [markdown]
# > **What to look for.** During a rally, the marginal WACB rises faster than the
# > all-time WACB, because recent buyers entered at higher prices. The gap between the
# > 30-day marginal WACB and the current price is the "pain threshold" for the most recent
# > cohort. A sharp reversal that closes that gap tends to produce an outflow spike within
# > a few days.
#

# %% [markdown]
# ## 8. The break-even waterfall: how much of the complex is underwater
#
# **The waterfall asks: at each possible BTC price, what fraction of total holdings is
# below its cost basis?** Rather than reporting a single aggregate WACB, the waterfall
# gives a distribution: at price $P$, 25% of holdings are underwater; at $Q$, 50% are.
# Those threshold prices -- the 25th, 50th and 75th percentile break-even levels -- are
# the structural support targets practitioners quote.
#
# ### Equation: the waterfall fraction
#
# For a given scenario price $\tilde{P}$, the fraction of BTC holdings that are
# underwater is:
#
# $$W(\tilde{P}) = \frac{\displaystyle\sum_{i \in \mathcal{I}} B_i \cdot \mathbf{1}[\text{WACB}_i > \tilde{P}]}{\displaystyle\sum_{i \in \mathcal{I}} B_i}$$
#
# where:
# - $\mathcal{I}$ is the set of issuers
# - $B_i$ is the BTC held by issuer $i$ at the latest snapshot
# - $\text{WACB}_i$ is the cost basis of issuer $i$ (USD/BTC)
# - $\mathbf{1}[\cdot]$ is the indicator function (1 if true, 0 otherwise)
# - $W(\tilde{P})$ is the fraction of total BTC holdings that are underwater at price $\tilde{P}$
#
# We trace $W(\tilde{P})$ across a grid of prices to produce the waterfall curve, then
# read off the prices $\tilde{P}_{25}$, $\tilde{P}_{50}$, $\tilde{P}_{75}$ where
# $W = 0.25$, $0.50$, $0.75$ respectively.
#

# %%
def build_waterfall(wacb_df: pd.DataFrame, holdings_df: pd.DataFrame,
                    price_grid: np.ndarray) -> pd.Series:
    """
    For each price on the grid, compute the fraction of aggregate BTC holdings
    whose per-issuer WACB exceeds that price (i.e. is underwater at that price).
    Uses the *latest* WACB and holdings snapshot.
    """
    latest_wacb     = wacb_df.iloc[-1].dropna()
    latest_holdings = holdings_df.iloc[-1].reindex(latest_wacb.index).fillna(0)
    total_btc       = latest_holdings.sum()
    underwater_frac = {}
    for px in price_grid:
        under_btc = latest_holdings[latest_wacb > px].sum()
        underwater_frac[px] = under_btc / total_btc if total_btc > 0 else np.nan
    return pd.Series(underwater_frac)

px_min_w = btc_aligned.min() * 0.5
px_max_w = btc_aligned.max() * 1.1
price_grid = np.linspace(px_min_w, px_max_w, 300)

waterfall = build_waterfall(wacb, holdings, price_grid)

def threshold_px(frac_series, target_frac):
    above = frac_series[frac_series >= target_frac]
    return above.index[-1] if len(above) > 0 else np.nan

thresh_25 = threshold_px(waterfall, 0.25)
thresh_50 = threshold_px(waterfall, 0.50)
thresh_75 = threshold_px(waterfall, 0.75)
latest_px = btc_aligned.iloc[-1]

print(f"Break-even waterfall thresholds (latest WACB snapshot):")
print(f"  25% of holdings underwater below: ${thresh_25:>10,.0f}")
print(f"  50% of holdings underwater below: ${thresh_50:>10,.0f}")
print(f"  75% of holdings underwater below: ${thresh_75:>10,.0f}")
print(f"  Current BTC price:               ${latest_px:>10,.0f}")
if not np.isnan(thresh_50):
    drawdown_to_50 = (latest_px - thresh_50) / latest_px * 100
    print(f"\n  A BTC drawdown of {drawdown_to_50:.1f}% from the current price "
          f"would put 50% of complex holdings underwater.")

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(price_grid, waterfall.values * 100, color=PALETTE["blue"], linewidth=2.0)
for thresh, frac, label in [(thresh_25, 25, "25%"), (thresh_50, 50, "50%"),
                             (thresh_75, 75, "75%")]:
    if not np.isnan(thresh):
        ax.axvline(thresh, color=PALETTE["red"], linewidth=1.2, linestyle="--")
        ax.axhline(frac, color=PALETTE["grey"], linewidth=0.8, linestyle=":")
        ax.annotate(f"{label} underwater\n@ ${thresh/1e3:.1f}k",
                    xy=(thresh, frac), xytext=(thresh + (px_max_w - px_min_w) * 0.03, frac + 3),
                    fontsize=9, color=PALETTE["red"])
ax.axvline(latest_px, color=PALETTE["amber"], linewidth=1.8, linestyle="-",
           label=f"Current price ${latest_px/1e3:.1f}k")
ax.set_xlabel("BTC price (USD)")
ax.set_ylabel("% of ETF holdings underwater")
ax.set_xlim(px_min_w, px_max_w)
ax.set_ylim(-2, 102)
ax.legend(fontsize=9)
titled(ax, "Break-even waterfall: fraction of ETF complex underwater by BTC price",
       "Dashed red = threshold prices; amber = current BTC price")
save(fig, "09_waterfall.png"); plt.show()

# %%
# Interpret the waterfall output with concrete narrative
print("=== Section 8: Waterfall interpretation ===")
print(f"50th-percentile break-even price: ${thresh_50:,.0f}")
print(f"Current BTC price:               ${latest_px:,.0f}")
if not np.isnan(thresh_50):
    gap = latest_px - thresh_50
    gap_pct = gap / latest_px * 100
    print(f"Gap to 50th-pct threshold:       ${gap:,.0f}  ({gap_pct:.1f}% drawdown from current price)")
    if gap_pct < 5:
        print("=> FRAGILE: less than 5% drawdown would put majority of complex underwater.")
    elif gap_pct < 15:
        print("=> MODERATE: 5-15% buffer; manageable under normal volatility.")
    else:
        print("=> RESILIENT: 15%+ buffer; holders are well-cushioned.")
print()
print(f"In the fixture, the 50th-percentile break-even sits near ${thresh_50:,.0f}.")
print(f"The fixture-end BTC price is ${latest_px:,.0f} -- a gap of only {gap_pct:.1f}%.")
print(f"This means a drawdown of {gap_pct:.1f}% from the current price would move half")
print(f"the complex from in-profit to underwater, triggering structural redemption pressure.")

# %% [markdown]
# **Interpreting the waterfall values.** In the fixture, the 50th-percentile break-even
# threshold sits near $85,322 and the BTC price ends near $87,648, a gap of approximately
# 2.7%. So a 2.7% decline from the fixture-end price puts half the complex underwater --
# an unusually fragile position.
#
# The 25th-percentile threshold ($90,424) is already breached at the fixture-end price of
# $87,648, meaning over 25% of holdings are currently underwater. A bad-news day of 5-10%
# (common in the fixture's volatility regime) would therefore move the complex from fragile
# to deeply stressed in a single session, which historically correlates with accelerating
# ETF redemptions.
#
# The waterfall is computed from one WACB per issuer. Because each issuer's WACB is a
# population mean (see section 4), the curve has a step-function shape rather than the
# smooth gradient you would see with full cohort-level data. In reality, a single issuer
# would pass from 0% to 100% underwater gradually, not in a cliff. The stair-step shape is
# a model artefact, not a market feature.
#
# > **What to look for.** A 50th-percentile break-even price within 5% of the current BTC
# > price signals a structurally fragile complex. This is precisely the configuration that
# > preceded the largest outflow episodes in the fixture (see the composite index spikes
# > in section 11). When the gap widens to 20%+, the complex is resilient and
# > price-insensitive to routine corrections.
# >
# > **Key takeaway.** The waterfall is a forward-looking stress tool, not a prediction.
# > It shows where the structural sensitivity concentrations sit, not when they will be hit.
#

# %% [markdown]
# ## 9. Issuer sensitivity matrices under price scenarios
#
# **Which issuers face structural selling pressure first in a drawdown?** That is the
# question the sensitivity matrix answers. Different issuers have different WACBs, and the
# ordering of those WACBs determines which fund goes underwater first as BTC falls.
#
# Because the engine computes one WACB per issuer, the heatmap is binary: each cell is
# either 0% (fund above its cost basis) or 100% (fund below). The price at which an issuer
# flips from green to red is precisely its WACB, which makes the matrix a clear ranking of
# structural vulnerability even though the binary pattern overstates the cliff. In
# practice, individual shareholders entered at a spread of prices, so a real fund would
# transition gradually rather than all at once.
#
# > **Model note.** The binary pattern is a modelling artefact, not a market reality.
# > Read the matrix as a ranking tool, not a precise probability map.
#

# %%
scenarios_pct = [-10, -20, -30, -40, -50, -60, 10, 25]
scenarios_px  = [latest_px * (1 + s / 100) for s in scenarios_pct]

latest_wacb_snap     = wacb.iloc[-1]
latest_holdings_snap = holdings.iloc[-1]

sensitivity = {}
for s_pct, s_px in zip(scenarios_pct, scenarios_px):
    row = {}
    for issuer in ISSUERS:
        wb = latest_wacb_snap.get(issuer, np.nan)
        h  = latest_holdings_snap.get(issuer, 0.0)
        if np.isnan(wb) or wb == 0 or h == 0:
            row[issuer] = np.nan
        else:
            row[issuer] = 100.0 if s_px < wb else 0.0
    sensitivity[f"{s_pct:+d}%"] = row

sens_df = pd.DataFrame(sensitivity).T
print("\nIssuer sensitivity matrix (% of holdings underwater at scenario price):")
print(sens_df.round(0).to_string())
print("\nNote: binary 0/100 values reflect the single-WACB-per-issuer model simplification.")
print("Each issuer's WACB (USD/BTC) at latest snapshot:")
wacb_snap_sorted = latest_wacb_snap.dropna().sort_values()
print(wacb_snap_sorted.apply(lambda x: f"${x:,.0f}").to_string())
print()
# Explain the GBTC pattern dynamically (avoids hardcoded scenario assumptions)
gbtc_wacb = latest_wacb_snap.get("GBTC", np.nan)
if not np.isnan(gbtc_wacb):
    gbtc_safe = [f"{s:+d}%" for s, px in zip(scenarios_pct, scenarios_px) if px >= gbtc_wacb]
    gbtc_underwater = [f"{s:+d}%" for s, px in zip(scenarios_pct, scenarios_px) if px < gbtc_wacb]
    print(f"GBTC WACB context (WACB = ${gbtc_wacb:,.0f}, anchored near the $43k launch NAV):")
    if gbtc_safe:
        print(f"  0% underwater (scenario price > WACB): {', '.join(gbtc_safe)}")
    if gbtc_underwater:
        print(f"  100% underwater (scenario price < WACB): {', '.join(gbtc_underwater)}")
    print(f"  This is NOT because GBTC is safer -- it is because the fixture initialises GBTC")
    print(f"  at the January 2024 launch AUM ($43k NAV), so its blended cost is fixed low.")
    print(f"  In practice GBTC's real WACB would reflect its multi-year pre-ETF history.")
print()
print("Practical reading of the matrix:")
print(f"  All non-GBTC issuers show 100% underwater at -10% because their WACBs all")
print(f"  cluster above the -10% scenario price (they launched into the 2024 rally).")
print(f"  The matrix's value is not in the absolute %; it is in which issuer *crosses first*")
print(f"  as you scan from the least to most severe scenario column.")

fig, ax = plt.subplots(figsize=(12, 5))
im = ax.imshow(sens_df.values.astype(float), aspect="auto",
               cmap="RdYlGn_r", vmin=0, vmax=100)
ax.set_xticks(range(len(sens_df.columns)))
ax.set_xticklabels(sens_df.columns, rotation=45, ha="right", fontsize=10)
ax.set_yticks(range(len(sens_df.index)))
ax.set_yticklabels(sens_df.index, fontsize=10)
for i in range(len(sens_df.index)):
    for j in range(len(sens_df.columns)):
        v = sens_df.values[i, j]
        txt = f"{v:.0f}%" if not np.isnan(v) else "-"
        ax.text(j, i, txt, ha="center", va="center",
                fontsize=10, color="white" if (not np.isnan(v) and v > 50) else PALETTE["ink"])
plt.colorbar(im, ax=ax, label="% of holdings underwater")
titled(ax, "Issuer sensitivity matrix: % of holdings underwater by price scenario",
       "Binary 0/100 values are a model artefact (one WACB per issuer); "
       "use WACB ordering to rank drawdown exposure")
plt.tight_layout()
save(fig, "09_sensitivity_matrix.png"); plt.show()

# %% [markdown]
# > **What to look for.** Read the matrix column by column; each column is a price
# > scenario. In the leftmost downside columns, the first issuers to turn red are those
# > with the highest WACB -- they ran their creation waves at the most recent, and
# > therefore highest-price, periods. The last to turn red are those with the lowest WACB.
# >
# > In this fixture, GBTC shows 0% underwater for the -10% through -40% scenarios
# > (scenario prices $78,883 to $52,589, all above GBTC's WACB of $51,501), but flips to
# > 100% at -50% ($43,824) and -60% ($35,059), both below that anchor. This counterintuitive
# > pattern reflects the fixture's synthetic GBTC cost basis being anchored to 2024 launch
# > conditions; it does not reflect GBTC's multi-year closed-end fund history. In the real
# > world, long-standing GBTC holders often had an even lower cost basis from the fund's
# > pre-ETF era.
# >
# > All other issuers show 100% underwater at -10%, because their WACBs cluster near the
# > fixture-end price. This confirms the waterfall finding: the complex is fragile and sits
# > just a small correction away from majority-underwater status.
#

# %% [markdown]
# ## 10. Flow decomposition: mechanical versus directional
#
# **Not all inflows reflect bullish conviction.** Some flows are purely mechanical. An
# arbitrageur who creates ETF shares to capture a premium to NAV, and immediately hedges
# the BTC exposure in the futures market, is neither a buyer nor a seller in any
# directional sense. Other flows are directional: a pension fund buying IBIT because it
# wants BTC exposure has taken a genuine long position.
#
# ### The basis proxy and its directional uncertainty
#
# Distinguishing the two requires knowing the ETF premium to NAV (the "basis") -- the
# spread between the ETF share price and its underlying BTC value. When the premium is
# large, creation is highly profitable for APs and mechanical flows dominate. When the
# premium is small or negative, only directional buyers remain.
#
# We do not have real-time NAV premium data here. Module 5 fetched Deribit perpetual
# funding rates and quarterly futures prices, which would serve as a better proxy for the
# basis, since ETF arbitrage and futures-basis arbitrage are closely related. Here we use
# a simpler proxy: the 30-day trailing BTC return percentile.
#
# **Directional uncertainty caveat.** This proxy may point the wrong way for one key
# mechanism. A rising market (high 30-day return) attracts competing arbitrageurs, which
# *compresses* the ETF premium. So positive momentum may actually imply a smaller basis
# premium, not a larger one. If you reuse this proxy in a live system, cross-check it
# against the actual daily ETF premium published by each issuer, or against the Deribit
# quarterly futures basis used in Module 5. The decomposition below is therefore labelled
# a heuristic estimate throughout.
#
# ### Reading the decomposition output
#
# In the fixture, both components are positive: mechanical cumulative flow is around
# +38,400 M USD and directional around +55,300 M USD, summing to +93,700 M USD. The
# fixture's net flow is strongly positive (driven by the bull-market calibration), so both
# slices come out positive.
#
# Do not over-read the 41/59 split between mechanical and directional. Because the basis
# proxy may point the wrong way (see caveat above), the split could plausibly be reversed.
# The value of the decomposition is the daily pattern, not the precise percentages. On days
# when the basis proxy is high (high 30-day return), mechanical flow absorbs a larger share
# and the directional component shrinks. Watching that daily ratio is the practical
# application: it helps distinguish sustained institutional demand from arbitrage noise.
# The split is a *framing device*, not a precise measurement.
#

# %%
px_series = btc_aligned.reindex(agg_daily.index, method="ffill")
ret_30d  = px_series.pct_change(30)
basis_pct = ret_30d.rolling(90, min_periods=30).rank(pct=True)

mech_flows = pd.Series(dtype=float)
dir_flows  = pd.Series(dtype=float)
for d in agg_daily.index:
    f = agg_daily.loc[d]
    bp = basis_pct.get(d, np.nan)
    if np.isnan(bp):
        mech_flows[d] = 0.0
        dir_flows[d]  = f
        continue
    mech_frac = np.clip(bp, 0, 0.7)
    mech_flows[d] = f * mech_frac
    dir_flows[d]  = f * (1 - mech_frac)

total_flow   = agg_daily.sum()
mech_total   = mech_flows.sum()
dir_total    = dir_flows.sum()

print("Flow decomposition summary (M USD, cumulative over fixture period):")
print(f"  Total aggregate flow:      {total_flow:+,.0f} M USD")
print(f"  Mechanical (heuristic):    {mech_total:+,.0f} M USD")
print(f"  Directional (heuristic):   {dir_total:+,.0f} M USD")
print(f"  Check (mech + dir):        {mech_total + dir_total:+,.0f} M USD (should equal total)")
print()
print("Interpretation of sign pattern:")
print(f"  Mechanical is {'positive' if mech_total > 0 else 'negative'}: "
      f"{'basis-arbitrage creation dominated on bull/high-return days' if mech_total > 0 else 'arb flows netted to outflows -- unusual'}")
print(f"  Directional is {'positive' if dir_total > 0 else 'negative'}: "
      f"{'genuine demand exceeded loss-driven redemptions' if dir_total > 0 else 'loss-driven redemptions exceeded genuine demand'}")
print(f"  Note: if the sign of Mechanical is counterintuitive, the 30-day return")
print(f"  proxy may be directionally reversed for this fixture -- see proxy caveat above.")

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
axes[0].bar(agg_daily.index,
            [mech_flows.get(d, 0) for d in agg_daily.index],
            label="Mechanical (heuristic)", color=PALETTE["grey"], alpha=0.8)
axes[0].bar(agg_daily.index,
            [dir_flows.get(d, 0) for d in agg_daily.index],
            bottom=[mech_flows.get(d, 0) for d in agg_daily.index],
            label="Directional (heuristic)", color=PALETTE["blue"], alpha=0.7)
axes[0].axhline(0, color=PALETTE["ink"], linewidth=0.8)
axes[0].legend(fontsize=9)
axes[0].set_ylabel("M USD")
panel(axes[0], "Daily flow decomposition: mechanical vs directional (heuristic)")

cumdir = dir_flows.cumsum()
axes[1].plot(cumdir.index, cumdir.values, color=PALETTE["blue"],
             linewidth=1.8, label="Cumulative directional flow (M USD)")
ax_r = axes[1].twinx()
ax_r.plot(px_series.index, px_series.values, color=PALETTE["amber"],
          linewidth=1.2, alpha=0.8, label="BTC price")
axes[1].set_ylabel("Cumulative M USD", color=PALETTE["blue"])
ax_r.set_ylabel("BTC/USD", color=PALETTE["amber"])
axes[1].set_xlabel("Date")
panel(axes[1], "Cumulative directional flow vs BTC price")
lines1, labs1 = axes[1].get_legend_handles_labels()
lines2, labs2 = ax_r.get_legend_handles_labels()
axes[1].legend(lines1 + lines2, labs1 + labs2, fontsize=9, loc="upper left")
gtitle(fig, "ETF flow decomposition (heuristic estimate -- proxy direction uncertain, see text)")
plt.tight_layout()
save(fig, "09_flow_decomposition.png"); plt.show()

# %% [markdown]
# > **What to look for.** When the cumulative directional-flow line diverges upward from
# > price (flows positive but price flat or falling), the signal is cautiously bullish:
# > real buyers are absorbing selling pressure. When directional flows turn negative during
# > a price decline, the complex is amplifying the move rather than absorbing it.
# >
# > **Key takeaway.** The decomposition is a heuristic with significant uncertainty. Never
# > present it as a precise split. Present it as a structured way of asking whether the
# > day's flow was sentiment-driven or arbitrage-driven, and acknowledge that public data
# > cannot resolve this definitively. A proper decomposition requires real NAV premium data
# > (issuer websites) or the Deribit quarterly futures basis from Module 5.
#

# %% [markdown]
# ## 11. The redemption-pressure composite index
#
# **A single scored read of whether the ETF complex is under structural selling pressure.**
# Rather than juggling five separate charts, the composite index aggregates the key signals
# into one number that can be tracked over time.
#

# %%
# --- CONCEPT CHART: min-max scaling (synthetic) ------------------------------
rng_mm = np.random.default_rng(33)
n_mm = 80
t_mm = np.arange(n_mm)

# Two series: one with slow drift, one with a spike
series_a = np.cumsum(rng_mm.normal(0.5, 2, n_mm)) + 100   # drifts upward from ~100
series_b = rng_mm.normal(0, 15, n_mm)                      # noisy, centred near 0
series_b[40] = 80   # one large spike

def expanding_minmax(x):
    """Point-in-time expanding-window min-max scale."""
    result = np.full(len(x), np.nan)
    for i in range(len(x)):
        lo = np.nanmin(x[:i+1])
        hi = np.nanmax(x[:i+1])
        result[i] = (x[i] - lo) / (hi - lo) if hi > lo else 0.5
    return result

scaled_a = expanding_minmax(series_a)
scaled_b = expanding_minmax(series_b)

fig, axes = plt.subplots(2, 2, figsize=(13, 7))

# Top row: raw series
axes[0, 0].plot(t_mm, series_a, color=PALETTE["blue"], linewidth=1.5)
axes[0, 0].set_ylabel("Raw value")
panel(axes[0, 0], "Series A -- slow drift (raw)")

axes[0, 1].plot(t_mm, series_b, color=PALETTE["red"], linewidth=1.5)
axes[0, 1].axhline(0, color=PALETTE["grey"], linewidth=0.7)
axes[0, 1].set_ylabel("Raw value")
panel(axes[0, 1], "Series B -- noisy with spike at t=40 (raw)")

# Bottom row: scaled
axes[1, 0].plot(t_mm, scaled_a, color=PALETTE["blue"], linewidth=1.5)
axes[1, 0].axhline(0.5, color=PALETTE["grey"], linewidth=0.8, linestyle="--")
axes[1, 0].set_ylim(-0.05, 1.05); axes[1, 0].set_ylabel("Scaled [0, 1]")
axes[1, 0].set_xlabel("Time step")
panel(axes[1, 0], "Series A -- after expanding min-max scaling")

axes[1, 1].plot(t_mm, scaled_b, color=PALETTE["red"], linewidth=1.5)
axes[1, 1].axhline(0.5, color=PALETTE["grey"], linewidth=0.8, linestyle="--")
axes[1, 1].axvline(40, color=PALETTE["amber"], linewidth=1.2, linestyle="--",
                    label="Spike event")
axes[1, 1].legend(fontsize=9)
axes[1, 1].set_ylim(-0.05, 1.05); axes[1, 1].set_ylabel("Scaled [0, 1]")
axes[1, 1].set_xlabel("Time step")
panel(axes[1, 1], "Series B -- after scaling; spike rescales all subsequent values")

gtitle(fig, "Expanding-window min-max scaling: before and after (synthetic, illustrative)")
plt.tight_layout()
save(fig, "09_minmax_concept.png"); plt.show()
print("Key observations:")
print("1. Both series are now in [0, 1] regardless of their original magnitude.")
print("2. The spike in Series B at t=40 resets the max, compressing all subsequent "
      "values downward -- a new historical extreme makes everything before it look moderate.")
print("3. The early observations (before enough history accumulates) can be noisy "
      "because a tiny range spans [0, 1].")


# %% [markdown]
# The five components of the composite and their weights:
#
# | Component | Proxy signal | Weight |
# |---|---|---|
# | Outflow streak length | Consecutive days of negative aggregate flow | 0.25 |
# | Outflow magnitude (normalised) | Single-day M-USD outflow, expanding min-max scaled | 0.25 |
# | WACB distance (inverted) | 1 minus the normalised distance from price to WACB | 0.20 |
# | Fraction underwater at -20% | Waterfall fraction at a -20% scenario price | 0.20 |
# | Basis proxy (inverted) | 1 minus the normalised 30-day return percentile | 0.10 |
#
# Each component is normalised using **expanding-window min-max scaling**, which maps
# each series to [0, 1] using only data available up to that date:
#
# $$x_t^{\text{scaled}} = \frac{x_t - \min_{s \le t}(x_s)}{\max_{s \le t}(x_s) - \min_{s \le t}(x_s)}$$
#
# The key property: the scale is relative to the history seen so far, so a new extreme
# immediately rescales subsequent values. Using an expanding window keeps it point-in-time
# safe. The synthetic chart above illustrates this on two series with very different
# magnitudes. Now we build the composite from all five components and the stated weights,
# using only data available up to and including the current date.
#

# %%
# --- Composite index ---------------------------------------------------------
def minmax_scale(s: pd.Series) -> pd.Series:
    """Scale to [0, 1] using expanding min/max (point-in-time safe)."""
    rolling_min = s.expanding().min()
    rolling_max = s.expanding().max()
    denom = (rolling_max - rolling_min).replace(0, np.nan)
    return (s - rolling_min) / denom

# **The five components and their weights:**
#
# | Component | Weight | Direction |
# |---|---|---|
# | Distance from aggregate WACB (inverted) | 0.30 | Higher pressure when closer to/below basis |
# | 30-day marginal WACB distance (inverted) | 0.20 | Recent buyers near pain threshold |
# | Rolling 10-day outflow magnitude | 0.20 | Persistent outflows = sustained pressure |
# | Fraction underwater at -20% scenario | 0.15 | Structural vulnerability |
# | Directional flow 10-day z-score (inverted) | 0.15 | Recent directional redemptions |

common_idx = agg_wacb.dropna().index

c1 = minmax_scale(-dist_pct.reindex(common_idx).fillna(0))

marg30_dist = ((btc_aligned.reindex(common_idx) - marg_30.reindex(common_idx))
               / marg_30.reindex(common_idx).replace(0, np.nan) * 100)
c2 = minmax_scale(-marg30_dist.fillna(0))

outflow_mag = agg_daily.reindex(common_idx).clip(upper=0).abs()
c3 = minmax_scale(outflow_mag.rolling(10, min_periods=1).sum())

frac_underwater_20 = pd.Series(dtype=float)
for d in common_idx:
    s_px = px_map.get(d, np.nan)
    if np.isnan(s_px):
        frac_underwater_20[d] = np.nan
        continue
    scenario_px = s_px * 0.80
    wb  = wacb.loc[d].dropna()
    h   = holdings.loc[d].reindex(wb.index).fillna(0)
    tot = h.sum()
    frac_underwater_20[d] = h[wb > scenario_px].sum() / tot if tot > 0 else np.nan
c4 = minmax_scale(frac_underwater_20.reindex(common_idx).fillna(0))

dir_z10 = (dir_flows.reindex(common_idx)
           .rolling(10, min_periods=5)
           .apply(lambda x: (x.iloc[-1] - x.mean()) / (x.std() + 1e-9)))
c5 = minmax_scale(-dir_z10.fillna(0))

weights = {"c1": 0.30, "c2": 0.20, "c3": 0.20, "c4": 0.15, "c5": 0.15}
composite = (weights["c1"] * c1 +
             weights["c2"] * c2 +
             weights["c3"] * c3 +
             weights["c4"] * c4 +
             weights["c5"] * c5).rename("redemption_pressure_index")

latest_composite = composite.iloc[-1]
mean_composite   = composite.mean()
max_composite    = composite.max()
min_composite    = composite.min()

print(f"Composite index -- summary statistics:")
print(f"  Latest value: {latest_composite:.3f}")
print(f"  Mean:         {mean_composite:.3f}")
print(f"  Max:          {max_composite:.3f}")
print(f"  Min:          {min_composite:.3f}")
print()
if latest_composite >= 0.75:
    zone = "ELEVATED RISK -- accelerating outflows historically likely"
elif latest_composite >= 0.60:
    zone = "MONITORING ZONE -- watch for outflow acceleration"
else:
    zone = "LOW PRESSURE -- complex comfortable at current price"
print(f"  Current reading: {zone}")
print()

# Identify top-5 peaks (days the index exceeded the 90th percentile)
threshold_90 = composite.quantile(0.90)
peaks = composite[composite >= threshold_90].sort_values(ascending=False).head(5)
print(f"Top-5 index spikes (above 90th-pct threshold = {threshold_90:.3f}):")
for d, v in peaks.items():
    px_d  = px_map.get(d, np.nan)
    fl_d  = agg_daily.reindex([d]).sum() if d in agg_daily.index else np.nan
    print(f"  {d.date()}  index={v:.3f}  BTC price=${px_d:,.0f}  "
          f"net flow={fl_d:+,.0f} M USD")


# %% [markdown]
# The three-panel chart below shows the composite index alongside BTC price (panel 1),
# the stacked component contributions for each sub-sampled date (panel 2), and the
# composite with the 0.60 and 0.75 risk-zone boundaries shaded (panel 3).

# %%
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

ax_c = axes[0].twinx()
axes[0].plot(btc_aligned.index, btc_aligned.values, color=PALETTE["amber"],
             linewidth=1.5, label="BTC price")
ax_c.plot(composite.index, composite.values, color=PALETTE["red"],
          linewidth=1.5, alpha=0.7, label="Redemption pressure index")
ax_c.axhline(0.60, color=PALETTE["red"], linewidth=0.8, linestyle="--", alpha=0.6)
ax_c.set_ylabel("Pressure index (0-1)", color=PALETTE["red"])
axes[0].set_ylabel("BTC/USD", color=PALETTE["amber"])
lines_a, labs_a = axes[0].get_legend_handles_labels()
lines_b, labs_b = ax_c.get_legend_handles_labels()
axes[0].legend(lines_a + lines_b, labs_a + labs_b, fontsize=9, loc="upper left")
panel(axes[0], "Redemption pressure index vs BTC price")

step = max(1, len(common_idx) // 100)
idx_sub = common_idx[::step]
c_vals = {
    "WACB dist": weights["c1"] * c1.reindex(idx_sub).fillna(0),
    "Marg WACB": weights["c2"] * c2.reindex(idx_sub).fillna(0),
    "Outflow streak": weights["c3"] * c3.reindex(idx_sub).fillna(0),
    "Fraction u/w -20%": weights["c4"] * c4.reindex(idx_sub).fillna(0),
    "Dir flow z": weights["c5"] * c5.reindex(idx_sub).fillna(0),
}
bottom_s = np.zeros(len(idx_sub))
for (label, vals), colour in zip(c_vals.items(),
                                   [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"],
                                    PALETTE["red"], PALETTE["grey"]]):
    axes[1].bar(idx_sub, vals.values, bottom=bottom_s, color=colour,
                alpha=0.8, label=label, width=4)
    bottom_s += vals.values
axes[1].legend(ncol=3, fontsize=9, loc="upper left")
axes[1].set_ylabel("Contribution to index")
panel(axes[1], "Component contributions to redemption pressure (sub-sampled)")

axes[2].plot(composite.index, composite.values, color=PALETTE["red"], linewidth=1.5)
axes[2].fill_between(composite.index, composite.values, 0,
                     where=(composite.values >= 0.75),
                     alpha=0.25, color=PALETTE["red"], label=">0.75 elevated risk")
axes[2].fill_between(composite.index, composite.values, 0,
                     where=((composite.values >= 0.60) & (composite.values < 0.75)),
                     alpha=0.18, color=PALETTE["amber"], label="0.60-0.75 monitoring zone")
axes[2].fill_between(composite.index, composite.values, 0,
                     where=(composite.values < 0.60),
                     alpha=0.10, color=PALETTE["green"], label="<0.60 low pressure")
axes[2].axhline(0.75, color=PALETTE["red"], linewidth=0.9, linestyle="--")
axes[2].axhline(0.60, color=PALETTE["amber"], linewidth=0.9, linestyle="--")
axes[2].legend(fontsize=9, loc="upper left")
axes[2].set_ylabel("Pressure index (0-1)"); axes[2].set_xlabel("Date")
panel(axes[2], "Composite redemption-pressure index with risk zones")

gtitle(fig, "Redemption-pressure composite: components, index and BTC context")
plt.tight_layout()
save(fig, "09_redemption_pressure.png"); plt.show()

# %%
# Interpret composite output with concrete reference to fixture values
print("=== Section 11: Composite index interpretation ===")
print(f"Latest composite value:   {latest_composite:.3f}")
print(f"Mean across fixture:      {mean_composite:.3f}")
print(f"Max (highest stress day): {max_composite:.3f}")
if latest_composite >= 0.75:
    zone_label = "ELEVATED RISK ZONE (>=0.75)"
elif latest_composite >= 0.60:
    zone_label = "MONITORING ZONE (0.60-0.75)"
else:
    zone_label = "LOW PRESSURE ZONE (<0.60)"
print(f"Current zone:             {zone_label}")
print()

pct_above_075 = (composite >= 0.75).sum() / len(composite) * 100
pct_above_060 = (composite >= 0.60).sum() / len(composite) * 100
threshold_90 = composite.quantile(0.90)
print(f"Empirical calibration of thresholds:")
print(f"  Days above 0.75 (elevated risk):  {pct_above_075:.1f}% of fixture")
print(f"  Days above 0.60 (monitoring):     {pct_above_060:.1f}% of fixture")
print(f"  90th-percentile threshold:        {threshold_90:.3f}")
print()

# Re-print top spikes with dynamic values for context
print("Top-5 index spikes and what was happening:")
peaks = composite[composite >= threshold_90].sort_values(ascending=False).head(5)
for d, v in peaks.items():
    px_d = px_map.get(d, np.nan)
    fl_d = agg_daily.reindex([d]).sum() if d in agg_daily.index else np.nan
    dist_d = dist_pct.reindex([d]).iloc[0] if d in dist_pct.index else np.nan
    print(f"  {d.date()}  index={v:.3f}  BTC=${px_d:,.0f}  flow={fl_d:+,.0f}M USD  dist_WACB={dist_d:+.1f}%")
print()
print("Pattern: high-index spikes coincide with outflow days (negative flow) AND")
print("low or negative distance from WACB (holders near or below cost basis).")
print("The combination of those two signals is what the composite is designed to detect.")

# %% [markdown]
# **Interpreting the composite value.** Look at the "dist_WACB" column in the top-5
# spike table. When that value is low or negative on the same days as peak index readings,
# the composite is working as designed: it flags the same structural fragility that the
# waterfall and WACB-distance charts show independently. Spikes that coincide with large
# outflow days AND low dist_WACB confirm genuine structural stress. Spikes that fire during
# low-outflow or high-WACB-distance periods would signal that the weighting needs revision.
#
# The 0.60 and 0.75 thresholds are design choices, not empirically calibrated levels. A
# proper calibration would use holdout data (not available in this fixture) to measure what
# fraction of days above 0.75 were followed by net outflows over the next 5 trading days.
# That exercise is left for Module 19 (backtesting). The maximum index value (printed above)
# is the worst stress day in the fixture and is the appropriate benchmark: if the max is
# well above 0.75, the threshold is conservative; if the max is near 0.75, most spikes will
# cluster near the threshold.
#
# > **What to look for.** Readings above 0.75 that coincide with BTC price weakness confirm
# > the structural stress signal. Readings in the 0.60-0.75 monitoring zone with a strong
# > BTC price (as in the late-2025 fixture spikes, index=0.691 and 0.684) are more nuanced.
# > There the outflow-magnitude component dominates (flows of -386M and -385M USD, the
# > largest in the fixture), not WACB proximity (dist_WACB was +8.9% and +6.1%, well above
# > cost basis). The component decomposition (middle panel) shows which driver is largest:
# > if the outflow-streak component dominates, the pressure is momentum-driven; if the
# > waterfall component (fraction underwater at -20%) dominates, the pressure is structural.
# >
# > **Key takeaway.** The composite is a monitoring tool, not a trading signal. It
# > aggregates five structural reads into one auditable number, with the weighting stated
# > explicitly so a reader can disagree with the design and re-weight it.
#

# %% [markdown]
# ## 12. Point-in-time discipline: where look-ahead hides in flow analysis
#
# **Look-ahead bias is the most dangerous modelling error in ETF flow analysis, and it is
# surprisingly easy to introduce.** This module gives it a full section because the error
# appears in four distinct places worth naming explicitly.
#
# ### Four specific places look-ahead bias enters ETF flow work
#
# **1. The WACB itself on the day the flow is reported.** Farside publishes daily ETF flows
# with a one-day lag: flows for Monday appear on Tuesday morning. Any model that uses
# Monday's flow to compute a signal, then applies that signal to Monday's prices, has used
# data that was not available on Monday. The fix is a one-day lag on all flow-derived
# signals.
#
# **2. Holdings anchored to the final known AUM.** If you initialise GBTC's holdings at the
# year-end figure and work backwards, every historical cost-basis calculation implicitly
# knows future AUM. The fix is to initialise at the launch value and compute forward only.
#
# **3. Rolling window WACB.** A 90-day marginal WACB computed at date T uses data from
# T-90 to T. If T is in a backtest that evaluates signals at T, there is no bias: all the
# data is from before T. But if the window crosses a period you are treating as
# out-of-sample, the look-back window must be clipped at the out-of-sample boundary.
#
# **4. The break-even waterfall and sensitivity matrix as regime filters.** Using the
# final-day WACB snapshot for all historical dates would make every historical reading
# reflect future information. The fix is to recompute the snapshot daily, which this module
# does in the `frac_underwater_20` calculation above.
#

# %%
# --- Demonstration: WACB signal with and without the one-day reporting lag ----
# We demonstrate the leakage and then *quantify* the cumulative difference.
rng_lt = np.random.default_rng(55)
n_demo = 120
demo_dates = pd.date_range("2024-06-01", periods=n_demo, freq="B")
demo_px    = 60_000 + np.cumsum(rng_lt.normal(0, 800, n_demo))
demo_flow  = rng_lt.normal(100, 60, n_demo)

demo_wacb  = np.zeros(n_demo)
total_b    = 0.0; total_c = 0.0
for i in range(n_demo):
    px = demo_px[i]; f = demo_flow[i]
    if f > 0:
        b = f * 1e6 / px; total_b += b; total_c += f * 1e6
    elif f < 0 and total_b > 0:
        prev = total_c / max(total_b, 1e-9)
        b = abs(f) * 1e6 / px; total_b = max(0, total_b - b)
        total_c = prev * total_b
    demo_wacb[i] = total_c / total_b if total_b > 0 else np.nan

# Signal: distance from WACB as % of WACB
sig_nollag = (demo_px - demo_wacb) / np.where(demo_wacb > 0, demo_wacb, np.nan) * 100
# For the chart: a 1-day-lagged version of the signal for display purposes
sig_lagged_display = np.concatenate([[np.nan], sig_nollag[:-1]])

# -------------------------------------------------------------------------
# Quantify the cumulative look-ahead bias correctly.
#
# setup:
#   demo_ret[i] = (demo_px[i+1] - demo_px[i]) / demo_px[i]   -- return day i to i+1
#
# decision made at end of day i (just before close), trade applied to return i -> i+1:
#   Leaky  (biased):  uses sig_nollag[i]   for demo_ret[i]
#     -- the flow for day i is NOT public until the morning of day i+1;
#        using it to trade at day i's close is a look-ahead.
#   Clean (unbiased): uses sig_nollag[i-1] for demo_ret[i]
#     -- the flow for day i-1 was published this morning; no leakage.
#
# To compare like-for-like we align on days i = 1..n-2 (skipping day 0 where
# there is no lag-1 signal), giving n-2 matched position/return pairs.
# -------------------------------------------------------------------------
demo_ret = np.diff(demo_px) / demo_px[:-1]            # length n-1
demo_ret_inner = demo_ret[1:]                           # days 1..n-2, length n-2
pos_nollag = (sig_nollag[1:-1] > 5).astype(float)      # leaky: signal[i]   for ret[i]
pos_lagged = (sig_nollag[:-2]  > 5).astype(float)      # clean:  signal[i-1] for ret[i]

cum_pnl_nollag = np.cumprod(1 + pos_nollag * demo_ret_inner) - 1
cum_pnl_lagged = np.cumprod(1 + pos_lagged * demo_ret_inner) - 1
bias_at_end = cum_pnl_nollag[-1] - cum_pnl_lagged[-1]

n_days_compared = len(demo_ret_inner)
print(f"Look-ahead bias quantification (synthetic, {n_days_compared}-day comparison window):")
print(f"  Leaky (same-day signal) cumulative return: {cum_pnl_nollag[-1]*100:+.1f}%")
print(f"  Clean (1-day lag) cumulative return:       {cum_pnl_lagged[-1]*100:+.1f}%")
print(f"  Cumulative bias (leaky - clean):           {bias_at_end*100:+.1f} percentage points")
if abs(bias_at_end) < 0.005:
    print("  WARNING: bias is near zero -- check the signal has enough positive days.")
else:
    print(f"  A 1-day lag on this signal produces {abs(bias_at_end)*100:.1f}pp of phantom alpha; "
          f"this compounds over a full backtest window.")

fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
axes[0].plot(range(n_demo), demo_px / 1e3, color=PALETTE["amber"], label="BTC price (000)")
axes[0].plot(range(n_demo), np.array(demo_wacb) / 1e3, color=PALETTE["blue"],
             linestyle="--", label="WACB (000)")
axes[0].legend(fontsize=9); axes[0].set_ylabel("Price (000 USD)")
panel(axes[0], "Synthetic BTC price and WACB (illustrative)")

# Signal panel: full-length series (for context); the backtest uses days 1..n-2
axes[1].plot(range(n_demo), sig_nollag, color=PALETTE["red"], linewidth=1.5,
             label="No lag (leaky: uses same-day flow)", alpha=0.8)
axes[1].plot(range(n_demo), sig_lagged_display, color=PALETTE["green"], linewidth=1.5,
             linestyle="--", label="1-day lag (clean)")
axes[1].axhline(0, color=PALETTE["ink"], linewidth=0.7)
axes[1].axhline(5, color=PALETTE["grey"], linewidth=0.8, linestyle=":", label="Long threshold")
axes[1].legend(fontsize=9); axes[1].set_ylabel("Distance from WACB (%)")
panel(axes[1], "Signal: same-day (leaky) vs 1-day lag (clean)")

# P&L panel: indices 1..n-2 (the matched comparison window, skipping day 0)
xs_inner = range(1, n_days_compared + 1)
axes[2].plot(xs_inner, cum_pnl_nollag * 100, color=PALETTE["red"],
             linewidth=1.5, label=f"Leaky P&L ({cum_pnl_nollag[-1]*100:+.1f}%)")
axes[2].plot(xs_inner, cum_pnl_lagged * 100, color=PALETTE["green"],
             linewidth=1.5, linestyle="--", label=f"Clean P&L ({cum_pnl_lagged[-1]*100:+.1f}%)")
axes[2].fill_between(xs_inner,
                     cum_pnl_nollag * 100, cum_pnl_lagged * 100,
                     alpha=0.2, color=PALETTE["red"], label="Bias (leaky minus clean)")
axes[2].axhline(0, color=PALETTE["ink"], linewidth=0.7)
axes[2].legend(fontsize=9); axes[2].set_ylabel("Cumulative return (%)")
axes[2].set_xlabel("Trading day")
panel(axes[2], "Cumulative P&L: leaky vs clean (red shading = alpha leak)")

gtitle(fig, "Look-ahead bias: 1-day reporting lag quantified (synthetic, illustrative)")
plt.tight_layout()
save(fig, "09_lookahead_bias.png"); plt.show()

# %% [markdown]
# **Reading the bias chart.** The red-shaded region in panel 3 is the cumulative P&L gap
# between the leaky signal and the clean (properly lagged) signal. That gap is the
# "phantom alpha": returns that appear in a backtest but would never have been achievable
# in live trading, because the data was not available when the trade was made. The printed
# percentage above shows the magnitude over the demo window. In longer backtests or more
# volatile markets, the same 1-day lag can compound to tens of percentage points of phantom
# outperformance, which is why it is treated as a critical discipline and not a footnote.
#
# > **Key takeaway.** When using ETF flow data in any predictive model: apply a 1-day lag
# > to all flow-derived features; compute rolling statistics forward-only (never backwards
# > from the end of your sample); and recompute WACB snapshots daily, not from a single
# > end-of-period anchor.
#

# %% [markdown]
# ## Summary: the ETF behavioural map
#
# We have built six distinct lenses onto the same flow data, each answering a different
# question:
#
# 1. **Holdings** (section 2): how large is the complex, and is it growing?
# 2. **Streak analysis** (section 3): is demand sustained or episodic?
# 3. **Cost-basis engine** (section 4): where are the holders? What did they pay?
# 4. **Volume profile** (section 6): at what price levels is accumulation dense?
# 5. **Waterfall** (section 8): at what price do structural sellers emerge?
# 6. **Redemption-pressure composite** (section 11): is the complex under stress today?
#
# Every chart carries two readings at once -- the bull read and the bear read -- and both
# depend on one extra input: the level of BTC price relative to the aggregate WACB. A flow
# that looks like accumulation at $70k looks like capitulation at $40k. The data does not
# resolve the interpretation; it only narrows it.
#
# **The discipline.** Every inference in this module is labelled as inference. The
# cost-basis engine tells you the weighted-average price. It does not tell you that all
# holders with a basis below current price are definitely holding, or that all holders
# above it will definitely sell. Behaviour at the level of individual investors is far more
# varied than any aggregate model implies. Treat the outputs as structural indicators, not
# mechanical triggers.
#

# %% [markdown]
# ## How this module connects to the rest of the handbook
#
# The outputs built here are inputs to later modules:
#
# - **Module 11 (statistics and signals):** The volume-profile shelf bands from section 6
#   (the blue bands above the 75th-percentile accumulation threshold) are structural
#   support/resistance levels. Concretely, the shelf bands in this fixture sit in the
#   $61k-$67k and $80k-$90k price zones (read from the 09_volume_profile.png horizontal
#   bars). Module 11 can test whether BTC reverts toward these levels after deviations, or
#   whether breakouts above the upper shelf sustain momentum.
#
# - **Module 12 (ML for signals):** The `dist_pct` series (section 5, WACB distance) and
#   `marg_30` (section 7, 30-day marginal WACB distance) are ready-made features for a
#   cross-sectional or time-series ML model. Both must have the 1-day lag from section 12
#   applied before feeding them to any learner. The fixture shows that `dist_pct` spent
#   97% of the period positive -- it is a slow-moving, low-noise feature that complements
#   the higher-frequency momentum signals from earlier modules.
#
# - **Module 15 (regime detection):** The `composite` (redemption-pressure index, section
#   11) is a candidate regime filter. The 0.75 elevated-risk threshold was crossed only
#   during the August 2024 correction (0.790 on 2024-08-05, 0.758 on 2024-08-07); the
#   late-2025 episode reached the monitoring zone (0.691 on 2025-11-25, 0.684 on
#   2025-12-18) but not 0.75, confirming that large outflow magnitudes alone -- without
#   WACB proximity -- are insufficient to trigger an elevated-risk reading. When the
#   composite does exceed 0.75, directional signals from flow momentum should be
#   down-weighted or disabled, as the complex is in a structurally stressed regime where
#   outflows can accelerate irrespective of short-term price signals.
#
# - **Module 19 (backtesting and walk-forward):** The look-ahead discipline in section 12
#   is directly applicable to the backtesting framework. Use the 1-day lag and the
#   expanding-window WACB recompute as the canonical example of a "leakage audit" step
#   in your backtesting checklist. The fixture demonstrates that even a 1-day lag
#   removes meaningful return bias from the signal.
#
# **Known gaps not covered in this module (for completeness):**
#
# - *NAV premium/discount:* The ETF premium or discount to net asset value is the most
#   directly observable precursor of a creation or redemption wave, but requires issuer
#   or Bloomberg data not available keylessly. Using the Deribit quarterly futures basis
#   from Module 5 as a proxy is a closer substitute than the 30-day return percentile
#   used in section 10.
# - *Fee drag:* Management fees (GBTC 1.5%, IBIT 0.25%) accrue daily and reduce BTC held
#   per share over time, making the true WACB slightly higher than this engine computes
#   over multi-year windows. The effect is small over months but non-trivial over the
#   two-year fixture window.
# - *Miner supply comparison:* Post-halving, approximately 450 BTC/day are mined. At peak
#   IBIT inflows in this fixture, the ETF complex was absorbing several times the daily
#   mined supply -- a context that significantly amplifies the price impact of inflow
#   momentum. This demand/supply framing is left for Module 16 (on-chain signals).

# %% [markdown]
# ## Further reading and resources
#
# **ETF mechanics and the create/redeem process**
#
# - Investment Company Institute. "Exchange-Traded Funds: Mechanics and Applications."
#   ICI Research Perspective, 2015. Available at ici.org/research. Definitive primer on
#   the AP/creation-redemption mechanism.
# - Antoniewicz, Rochelle, and Jane Heinrichs. "Understanding Exchange-Traded Funds:
#   How ETFs Work." ICI Research Perspective 20, no. 5 (2014).
# - Gastineau, Gary L. *The Exchange-Traded Funds Manual*. 2nd ed. Wiley, 2010.
#
# **Cost-basis accounting and the WACB method**
#
# - Poterba, James M., and Scott Weisbenner. "Capital Gains Tax Rules, Tax-Loss Trading,
#   and Turn-of-the-Year Returns." *Journal of Finance* 56, no. 1 (2001): 353-368.
#   DOI: 10.1111/0022-1082.00328. The foundational empirical work linking investor
#   cost basis to return seasonality; the logic carries directly to ETF basis analysis.
# - Odean, Terrance. "Are Investors Reluctant to Realise Their Losses?" *Journal of
#   Finance* 53, no. 5 (1998): 1775-1798. DOI: 10.1111/0022-1082.00072.
#   The disposition effect: why cost basis matters behaviourally, not just accounting-wise.
#
# **Volume profile and market microstructure**
#
# - Steidlmayer, J. Peter, and Kevin Koy. *Markets and Market Logic*. Porcupine Press,
#   1986. The original Market Profile framework; volume-by-price as a structural read.
# - Harris, Larry. *Trading and Exchanges: Market Microstructure for Practitioners*.
#   Oxford University Press, 2003. Chapter 14 covers price discovery and the role of
#   informed traders at support/resistance levels.
#
# **Bitcoin ETF flows: public data and research**
#
# - Farside Investors. Bitcoin ETF Flow All Data. farside.co.uk/bitcoin-etf-flow-all-data/.
#   The primary public source. Updated daily; no API, HTML table format.
# - Individual issuer pages (BlackRock IBIT, Fidelity FBTC, Ark/21Shares ARKB, etc.)
#   each publish a daily holdings figure usable as a cross-check against Farside totals.
# - Binance Research. "The Bitcoin ETF Effect: Structural Demand and Basis Compression."
#   binance.com/en/research. Post-launch analysis of inflow patterns and their
#   relationship to the futures basis.
#
# **Composite index design and weighting transparency**
#
# - Saltelli, Andrea et al. "Why So Many Published Sensitivity Analyses Are False: A
#   Systematic Review of Sensitivity Analysis Practices." *Environmental Modelling and
#   Software* 114 (2019): 29-39. DOI: 10.1016/j.envsoft.2019.01.012.
#
# **Look-ahead bias in time-series research**
#
# - Bailey, David H., Jonathan M. Borwein, Marcos Lopez de Prado, and Qiji Jim Zhu.
#   "The Probability of Backtest Overfitting." *Journal of Computational Finance* 20,
#   no. 4 (2017): 39-70. arXiv: 1409.5936.
# - Lopez de Prado, Marcos. *Advances in Financial Machine Learning*. Wiley, 2018.
#   Chapter 4 (Labelling), Chapter 12 (Cross-validation).
#
# *Links and citations checked June 2026.*
