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
# # Module 24: The Full Worked Report -- End-to-End Synthesis
#
# **The whole module in one sentence: every tool, gate and discipline from the previous twenty-three modules assembles into a single publication-quality research report, and this notebook is that report being built live.**
#
# Most teaching material stops at the technique. One module computes the MVRV-Z score, another labels regimes, a third runs a calibrated scenario forecast. The missing craft is assembling all of it into one coherent artefact that a portfolio manager or research director would actually read. That craft is Module 24.
#
# Each section follows the same arc: it opens on a synthetic demonstration labelled *illustrative*, moves to real data, then closes on interpretation -- general first, crypto-specific second.
#
# **What we will cover**
#
# 1. The production plan: scoping, the master outline and the phased build
# 2. The build with the gates on: section by section, checking each output before using it
# 3. Editing, the methodology appendix, and publication-readiness
#
# A **Further reading and resources** section at the end collects canonical references.
#
# > **Data:** fixtures already committed under `data/` (Binance klines, ETF flows, DeFiLlama TVL, on-chain CoinMetrics, Deribit DVOL). All fetches fall back to cached Parquet, so the notebook runs fully offline after the first build.
# >
# > **Nothing here is investment advice.** It is an educational walkthrough of how a real research report is produced.

# %%
# --- Setup --------------------------------------------------------------------
import sys
import warnings
import textwrap
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from scipy import stats
from scipy.stats import norm

sys.path.append(str(Path.cwd().parent))
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()

ASSETS = Path.cwd().parent / "assets"
ASSETS.mkdir(exist_ok=True)
DATA = Path.cwd().parent / "data"

rng = np.random.default_rng(24)


def save(fig, name):
    fig.savefig(ASSETS / name)
    return fig


def panel(ax, title):
    """Short title for a subplot panel in a multi-panel grid."""
    ax.set_title(title, loc="left", fontsize=11)


def gtitle(fig, title):
    """Bold left-aligned figure-level title for multi-panel grids."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")


# %% [markdown]
# ---
#
# ## Part 1: Scoping and the production plan
#
# ### 1.1 Why the plan comes before the data
#
# **An unplanned research report is a data dump with good intentions.**
#
# The plan is the **master outline**. It answers six questions before a single line of code is written:
#
# 1. Who is the reader? (What can you assume they know? What do they need to act?)
# 2. What is the single most important finding? (Write it as one sentence.)
# 3. What are the supporting legs? (Usually three to five.)
# 4. What data sources prove each leg? (Write them now; if they do not exist, the leg is opinion, not research.)
# 5. What is the scenario framework? (What are the two or three named futures, with stated trigger rules?)
# 6. What would falsify the thesis? (If nothing can, it is not a thesis.)
#
# The worked example here is a quarterly review of the BTC market as at mid-2026. It answers a practitioner's question: *where are we in the cycle, and what are the three most likely paths over the next quarter?*

# %%
# --- SYNTHETIC: the master outline as structured data (illustrative) -----------
# Before writing a single chart, the analyst encodes the plan.
# Here we show that as a Python data structure -- in practice it is a text document,
# but code makes the structure explicit.

REPORT_TITLE = "BTC Market State: Q2 2026 Quarterly Review"
REPORT_DATE  = "June 2026"
READER       = "Research director / portfolio manager; assumes quant literacy"

THESIS = (
    "BTC entered Q2 2026 having cleared the 2021 ATH regime; on-chain supply "
    "structure is constructive but near-term price action is constrained by a "
    "compressed funding environment and rotation-driven ETF outflow streaks."
)

SECTIONS = [
    ("S1", "Macro and regime context",
     "What regime are we in? How did we get here?",
     ["BTCUSDT_1d", "FRED macro"], ["rule-based regime", "vol regime"]),
    ("S2", "Market microstructure and execution quality",
     "Is the market healthy enough to absorb size?",
     ["Binance klines", "cached order-book snapshot"], ["OFI", "depth", "VPIN proxy"]),
    ("S3", "Derivatives: funding, basis and open interest",
     "What is leverage telling us?",
     ["05_btc_funding", "05_deribit_curve"], ["funding extremes", "basis", "OI crowding"]),
    ("S4", "Options volatility surface",
     "What does the market price as risk?",
     ["06_deribit_dvol", "06_deribit_chain_snapshot"], ["VRP", "skew", "DVOL term structure"]),
    ("S5", "On-chain supply and valuation",
     "Is the on-chain structure supportive?",
     ["btc_onchain_coinmetrics"], ["MVRV-Z", "NUPL", "realised price"]),
    ("S6", "ETF flows and institutional demand",
     "Is smart money buying or selling?",
     ["09_etf_flows_fixture"], ["cumulative flow", "streak analysis", "flow decomposition"]),
    ("S7", "DeFi and stablecoin dry powder",
     "How much latent capital is on the sidelines?",
     ["10_stablecoins_fixture", "10_tvl_fixture"], ["dry powder", "stablecoin supply z-score"]),
    ("S8", "Scenario outlook and trigger rules",
     "What are the named paths and what would confirm each?",
     ["all of the above"], ["probability weights", "early signals", "trigger rules"]),
]

FALSIFIERS = [
    "On-chain MVRV-Z crosses above 3.5 (historically a topping signal at the metric level)",
    "ETF weekly flow turns net negative for three consecutive weeks",
    "BTC/USDT 7-day funding rate exceeds +0.10% consistently (leverage overextension)",
]

print(f"=== REPORT PLAN (illustrative structure) ===")
print(f"Title  : {REPORT_TITLE}")
print(f"Date   : {REPORT_DATE}")
print(f"Reader : {READER}")
print()
print(f"Core thesis:")
for line in textwrap.wrap(THESIS, 80):
    print(f"  {line}")
print()
print(f"Sections ({len(SECTIONS)} total):")
for code, name, q, sources, techniques in SECTIONS:
    print(f"  [{code}] {name}")
    print(f"         Q: {q}")
print()
print("Falsifiers:")
for f in FALSIFIERS:
    print(f"  - {f}")

# %% [markdown]
# This is a deliberately lightweight data structure, just strings and lists, yet it does real work. Before any chart is made, it forces the analyst to write the question each section answers, name the data sources that answer it, and state what would change the conclusion. If you cannot fill in the "question" field for a section, that section does not belong in the report. If you cannot name a data source, the section is opinion.
#
# > **Key takeaway.** The master outline is a falsifiability checklist disguised as a table of contents. Write it before you open a notebook.

# %%
# --- SYNTHETIC: the phased production schedule (illustrative, not real data) --
# A multi-week research build has identifiable phases. Showing them as a Gantt-style
# timeline makes the sequencing explicit.

phases = [
    ("Outline and data audit",   0,  3, PALETTE["grey"]),
    ("Section builds (S1-S4)",   3,  9, PALETTE["blue"]),
    ("Section builds (S5-S7)",   7, 13, PALETTE["teal"]),
    ("QA and gate checks",       13, 16, PALETTE["amber"]),
    ("Scenario build (S8)",      15, 18, PALETTE["green"]),
    ("Writing and editing",      17, 22, PALETTE["blue"]),
    ("Methodology appendix",     21, 23, PALETTE["teal"]),
    ("Publication",              23, 24, PALETTE["ink"]),
]

fig, ax = plt.subplots(figsize=(12, 4.5))
for i, (name, start, end, col) in enumerate(phases):
    ax.barh(i, end - start, left=start, height=0.6,
            color=col, alpha=0.85, edgecolor="white", linewidth=1.5)
    ax.text(start + (end - start) / 2, i, name,
            ha="center", va="center", fontsize=9, color="white", fontweight="bold")
ax.set_yticks([])
ax.set_xlabel("Working days from project kick-off")
ax.set_xlim(0, 25)
ax.axvline(15, color=PALETTE["amber"], linestyle="--", linewidth=1.2,
           label="Scenario build starts (requires S1-S7 QA pass)")
ax.legend(loc="lower right")
titled(ax, "Phased production schedule (illustrative, not real data)",
       "Sections build in parallel; the scenario section (S8) cannot start until S1-S7 have passed QA.")
save(fig, "24_production_schedule.png")
plt.show()

# %% [markdown]
# The scenario section (S8) cannot start until all supporting sections have passed QA. A solo analyst compresses this into two to three weeks by doing QA section by section rather than all at once, but the dependency holds: S8 waits for S1-S7 QA, just as a jury cannot deliberate until all evidence has been presented.
#
# > **What to look for.** The overlap between "Section builds" and "QA" is deliberate. You do not wait for all eight sections to be drafted before checking the first one. The scenario section appears last, never first, because its probability weights depend on the quantitative signals in S1-S7.

# %% [markdown]
# ---
#
# ## Part 2: The build with the gates on
#
# ### 2.1 Section 1 -- Regime context
#
# **The regime tells the reader what playbook they are in.**
#
# The regime section answers: where are we in the trend/volatility two-axis space, and which historical analogs are closest?
#
# A carry trade (collecting a steady yield such as funding) earns in a trending bull market and haemorrhages capital in a choppy, mean-reverting one. So the regime label is the frame for every later section. The same funding extreme, on-chain reading or vol surface signal means different things depending on which quadrant the market is in.

# %%
# --- Load BTC daily closes (fixture-first) ------------------------------------
_KLINES_COLS = ["open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades",
                "taker_base", "taker_quote", "ignore"]


def _fetch_klines_fallback(symbol, start="2021-01-01"):
    """Live Binance fetch -- only called if fixture is absent."""
    import time
    import requests
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        r = requests.get("https://api.binance.com/api/v3/klines",
                         params=dict(symbol=symbol, interval="1d",
                                     startTime=cursor, limit=1000),
                         timeout=15)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += batch
        cursor = batch[-1][6] + 1
        if len(batch) < 1000:
            break
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=_KLINES_COLS)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df.set_index("date")[["open", "high", "low", "close", "volume"]]


def load_btc(start="2021-01-01"):
    fp = DATA / f"BTCUSDT_1d_{start}.parquet"
    if fp.exists():
        return pd.read_parquet(fp)
    fp2 = DATA / "BTCUSDT_1d.parquet"
    if fp2.exists():
        df = pd.read_parquet(fp2)
        df = df[df.index >= pd.Timestamp(start, tz="UTC")]
        return df
    print("  Fetching BTCUSDT from Binance (no fixture)...")
    df = _fetch_klines_fallback("BTCUSDT", start)
    df.to_parquet(fp)
    return df


def load_eth(start="2021-01-01"):
    fp = DATA / f"ETHUSDT_1d_{start}.parquet"
    if fp.exists():
        return pd.read_parquet(fp)
    fp2 = DATA / "ETHUSDT_1d.parquet"
    if fp2.exists():
        df = pd.read_parquet(fp2)
        df = df[df.index >= pd.Timestamp(start, tz="UTC")]
        return df
    print("  Fetching ETHUSDT from Binance (no fixture)...")
    df = _fetch_klines_fallback("ETHUSDT", start)
    df.to_parquet(fp)
    return df


btc = load_btc()
eth = load_eth()
print(f"BTC: {len(btc)} rows, {btc.index[0].date()} to {btc.index[-1].date()}")
print(f"ETH: {len(eth)} rows, {eth.index[0].date()} to {eth.index[-1].date()}")
# ETH is used in Section 2.1 to compute the BTC/ETH relative-strength ratio,
# an additional regime signal: when BTC outperforms ETH, institutional capital
# is flowing into the "risk-off" side of crypto; ETH leadership signals risk-on.

# %%
# --- Rule-based regime classifier --------------------------------------------
# EMA crossover (trend) + realised vol quantile (vol)
# Regime labels: (trend, vol) -> quadrant

def add_regimes(df, fast=50, slow=200, vol_window=30, vol_q_lo=0.33, vol_q_hi=0.67):
    d = df[["close"]].copy()
    d["ema_fast"] = d["close"].ewm(span=fast, adjust=False).mean()
    d["ema_slow"] = d["close"].ewm(span=slow, adjust=False).mean()
    log_ret = np.log(d["close"] / d["close"].shift(1))
    d["rv30"] = log_ret.rolling(vol_window).std() * np.sqrt(365)

    lo = d["rv30"].quantile(vol_q_lo)
    hi = d["rv30"].quantile(vol_q_hi)

    def label(row):
        if pd.isna(row["ema_fast"]) or pd.isna(row["rv30"]):
            return "undefined"
        trend = "bull" if row["ema_fast"] > row["ema_slow"] else "bear"
        if row["rv30"] < lo:
            vol = "low_vol"
        elif row["rv30"] > hi:
            vol = "high_vol"
        else:
            vol = "mid_vol"
        return f"{trend}/{vol}"

    d["regime"] = d.apply(label, axis=1)
    d["rv30_lo"] = lo
    d["rv30_hi"] = hi
    return d

btc_r = add_regimes(btc)
print("Regime value counts (BTC daily, 2021-2026):")
print(btc_r["regime"].value_counts())

# %%
# --- Chart: regime timeline on BTC price + vol --------------------------------
REGIME_COLORS = {
    "bull/low_vol":  PALETTE["green"],
    "bull/mid_vol":  PALETTE["teal"],
    "bull/high_vol": PALETTE["amber"],
    "bear/low_vol":  PALETTE["grey"],
    "bear/mid_vol":  PALETTE["blue"],
    "bear/high_vol": PALETTE["red"],
    "undefined":     "#cccccc",
}

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")

# Price with EMAs
axes[0].semilogy(btc_r.index, btc_r["close"], color=PALETTE["ink"],
                 linewidth=1.0, alpha=0.8, label="BTC close")
axes[0].semilogy(btc_r.index, btc_r["ema_fast"], color=PALETTE["blue"],
                 linewidth=1.5, label="EMA-50")
axes[0].semilogy(btc_r.index, btc_r["ema_slow"], color=PALETTE["amber"],
                 linewidth=1.5, label="EMA-200")
axes[0].legend(loc="upper left")
panel(axes[0], "BTC/USDT daily close (log scale)")

# Vol
axes[1].plot(btc_r.index, btc_r["rv30"] * 100, color=PALETTE["teal"],
             linewidth=1.0, label="30d RV (%)")
axes[1].axhline(btc_r["rv30_lo"].iloc[-1] * 100, color=PALETTE["green"],
                linestyle="--", linewidth=1, label="Low-vol threshold")
axes[1].axhline(btc_r["rv30_hi"].iloc[-1] * 100, color=PALETTE["amber"],
                linestyle="--", linewidth=1, label="High-vol threshold")
axes[1].legend(loc="upper right")
panel(axes[1], "30-day realised volatility (%)")

# Regime as colour bands
prev_reg = None
prev_dt = None
for dt, row in btc_r.iterrows():
    if row["regime"] != prev_reg:
        if prev_reg is not None:
            col = REGIME_COLORS.get(prev_reg, "#cccccc")
            axes[2].axvspan(prev_dt, dt, alpha=0.35, color=col, linewidth=0)
        prev_reg = row["regime"]
        prev_dt = dt
if prev_reg and prev_dt:
    col = REGIME_COLORS.get(prev_reg, "#cccccc")
    axes[2].axvspan(prev_dt, btc_r.index[-1], alpha=0.35, color=col, linewidth=0)
axes[2].plot(btc_r.index, btc_r["close"], color=PALETTE["ink"],
             linewidth=0.8, alpha=0.5)

# Legend for regime colours
from matplotlib.patches import Patch
legend_patches = [Patch(facecolor=c, alpha=0.6, label=k)
                  for k, c in REGIME_COLORS.items() if k != "undefined"]
axes[2].legend(handles=legend_patches, loc="upper left",
               ncol=3, fontsize=8)
panel(axes[2], "Regime bands (trend x vol)")

gtitle(fig, "S1: Regime context -- BTC trend, volatility and regime classification")
save(fig, "24_regime_context.png")
plt.show()

# %% [markdown]
# Three stacked panels, each answering a different question. The top panel shows the price trend and the EMAs that classify it. The middle panel shows realised vol with the quantile thresholds. The bottom panel collapses both into a single colour band per regime. Reading left to right gives the cycle narrative with no prose: bull/low-vol in calm stretches, bull/high-vol at the volatile peaks, bear/high-vol in the drawdown phases.
#
# > **Key takeaway.** The regime panel is the report's North Star. Every later section is read through it. A funding extreme in a bull/high-vol regime means something different from the same reading in a bear/low-vol one.
#
# > **What to look for.** The live regime is the colour band at the far right of the chart. Read the printed signal dashboard above the chart for the exact regime string. That live regime -- not any static description in this text -- sets the scenario probability weights in Section 3.2, which are computed programmatically from the printed regime signal rather than hard-coded.

# %% [markdown]
# ### Reference: key equations used in this notebook
#
# The formulas below are in LaTeX so the symbols are unambiguous. Keep this block handy: a reader auditing any number can refer back to it. The MVRV-Z limitation note is cross-referenced in Section 2.5.
#
# #### EMA recurrence relation
#
# The exponential moving average (a price average that weights recent days more heavily) with span $n$ updates each day as:
#
# $$\text{EMA}_t = \alpha \cdot P_t + (1-\alpha) \cdot \text{EMA}_{t-1},
#   \quad \alpha = \frac{2}{n+1}$$
#
# where $P_t$ is the closing price on day $t$ and $\alpha$ is the smoothing factor. For EMA-50, $\alpha \approx 0.039$; for EMA-200, $\alpha \approx 0.010$. The regime classifier labels the trend **bull** when $\text{EMA}_{50} > \text{EMA}_{200}$ and **bear** otherwise.
#
# #### Realised volatility (annualised)
#
# $$\sigma_{\text{RV}} = \sqrt{365} \cdot \text{std}\!\left(\ln\frac{P_t}{P_{t-1}}\right)$$
#
# where the standard deviation is computed over a rolling window of 30 trading days. The $\sqrt{365}$ factor scales the daily standard deviation up to an annual figure (crypto trades every calendar day, hence 365 not 252).
#
# #### Rolling z-score (funding, dry powder)
#
# $$z_t = \frac{x_t - \mu_{t,W}}{\sigma_{t,W}}$$
#
# where $\mu_{t,W}$ and $\sigma_{t,W}$ are the rolling mean and standard deviation of the series $x$ over the previous $W$ calendar days (90 days for funding, 365 days for MVRV). A z-score above $+1.5$ means the current reading is unusually high relative to recent history.
#
# #### MVRV-Z score (as computed in this notebook)
#
# $$\text{MVRV-Z}_t
#   = \frac{\text{MVRV}_t - \mu_{\text{MVRV},365d}}{\sigma_{\text{MVRV},365d}}$$
#
# where $\text{MVRV}_t = \text{Market Cap}_t / \text{Realised Cap}_t$, and $\mu$, $\sigma$ are the 365-day rolling mean and standard deviation of the MVRV ratio.
#
# **Important limitation:** this is a *rolling z-score of the MVRV ratio*, not the canonical Glassnode MVRV-Z. The canonical version is $(\text{Market Cap} - \text{Realised Cap}) / \sigma(\text{Market Cap})$, using the full-history standard deviation of market cap. The two formulas produce different scalings and different threshold levels. The rolling z-score used here is more stable across cycles; the canonical formula is more widely cited. Both measure the same idea -- how stretched market prices are relative to the aggregate cost basis of holders -- but the numerical thresholds are not directly comparable.
#
# #### Funding annualisation
#
# $$\text{Ann. rate} = f_{8h} \times 1095$$
#
# where $f_{8h}$ is the individual 8-hour settlement funding rate stored in the fixture (3 observations per calendar day). The factor 1095 = 3 x 365 converts a single 8-hour rate to an annual equivalent. If the source instead gives the daily average (the mean of three 8-hour periods), the annualisation is $f_d \times 365$. The two formulas are equivalent but must not be mixed.

# %% [markdown]
# ### Concept chart: the four regime quadrants
#
# It helps to see the classifier in *feature space* before the timeline chart: each trading day is a dot in a 2-D plane defined by its trend score (EMA-50 relative to EMA-200) and its volatility percentile. The four quadrants are the four named regimes. This chart is the map; the timeline chart shows the journey through it.

# %%
# --- Chart: 2-D regime scatter (concept-building) ----------------------------
# Plot each day as a point in (trend-score, vol-percentile) space so the
# learner can see what the classifier is really doing before seeing the timeline.

btc_r_clean = btc_r.dropna()
trend_score = (btc_r_clean["ema_fast"] - btc_r_clean["ema_slow"]) / btc_r_clean["ema_slow"] * 100
vol_pct = btc_r_clean["rv30"].rank(pct=True) * 100

fig, ax = plt.subplots(figsize=(10, 7))

for reg, col in REGIME_COLORS.items():
    if reg == "undefined":
        continue
    mask = btc_r_clean["regime"] == reg
    ax.scatter(trend_score[mask], vol_pct[mask],
               color=col, alpha=0.35, s=12, label=reg, zorder=2)

ax.axvline(0, color=PALETTE["grey"], linewidth=1.2, linestyle="--")
ax.axhline(33, color=PALETTE["grey"], linewidth=0.8, linestyle=":")
ax.axhline(67, color=PALETTE["grey"], linewidth=0.8, linestyle=":")

# Label the four primary quadrants
for txt, xy in [
    ("bull / low-vol\n(calm uptrend)", (4,  15)),
    ("bull / mid-vol\n(trending)",     (4,  50)),
    ("bull / high-vol\n(volatile bull)",(4, 80)),
    ("bear / low-vol\n(quiet bear)",   (-8, 15)),
    ("bear / mid-vol\n(trending down)",(-8, 50)),
    ("bear / high-vol\n(crash)",       (-8, 80)),
]:
    ax.text(xy[0], xy[1], txt, fontsize=8, color=PALETTE["ink"], alpha=0.6,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6, ec="none"))

ax.set_xlabel("Trend score: (EMA-50 − EMA-200) / EMA-200  ×  100  (%)")
ax.set_ylabel("Realised vol percentile (30d RV, full history)")
ax.legend(loc="upper right", ncol=2, fontsize=8)
titled(ax, "Regime classifier in feature space (BTC daily, 2021-2026)",
       "Each dot is one trading day. Quadrant boundaries: trend=0, vol terciles at 33rd and 67th pct.")
save(fig, "24_regime_scatter.png")
plt.show()

# %% [markdown]
# Each dot is a trading day, plotted by its trend score (x-axis, positive = EMA-50 above EMA-200) and vol percentile (y-axis, higher = more volatile relative to history). The dashed vertical line separates bull from bear days; the horizontal dotted lines mark the vol tercile boundaries. The chart shows which combinations of trend and vol have been common (most days cluster in 2-4 quadrants) and which are rare (bear/low-vol days, for instance, are a short-lived transition state).
#
# The live regime -- the one at the right edge of the timeline chart -- appears here as the cluster of recent dots in its quadrant.
#
# > **Key takeaway.** The classifier is not magic; it is a rule applied in a 2-D space. Seeing that space makes the regime label interpretable rather than arbitrary.

# %% [markdown]
# ### BTC/ETH relative strength as a secondary regime signal
#
# When institutional capital rotates *within* crypto (risk-on vs risk-off), the BTC/ETH price ratio is a useful indicator. A rising ratio (BTC dominance climbing) signals that large allocators prefer the "safer" crypto asset. ETH outperformance signals broader risk appetite and engagement with the DeFi/smart-contract sector. This is a secondary signal: it does not change the regime label, but it adds colour to the interpretation.

# %%
# --- Chart: BTC/ETH relative strength ----------------------------------------
btc_close, eth_close = btc["close"].align(eth["close"], join="inner")
btc_eth_ratio = btc_close / eth_close
ratio_ma30 = btc_eth_ratio.rolling(30).mean()

# Normalised relative performance (each rebased to 100 at start of window)
start_dt = btc_close.index[-365] if len(btc_close) >= 365 else btc_close.index[0]
btc_r365 = btc_close[btc_close.index >= start_dt] / btc_close[btc_close.index >= start_dt].iloc[0] * 100
eth_r365 = eth_close[eth_close.index >= start_dt] / eth_close[eth_close.index >= start_dt].iloc[0] * 100
ratio_r365 = btc_eth_ratio[btc_eth_ratio.index >= start_dt]

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

axes[0].plot(btc_r365.index, btc_r365, color=PALETTE["amber"], linewidth=1.2, label="BTC (rebased 100)")
axes[0].plot(eth_r365.index, eth_r365, color=PALETTE["blue"],  linewidth=1.2, label="ETH (rebased 100)")
axes[0].axhline(100, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[0].legend(loc="upper left")
panel(axes[0], "BTC vs ETH -- last 12 months, rebased to 100")

axes[1].plot(ratio_r365.index, ratio_r365, color=PALETTE["teal"], linewidth=1.0, alpha=0.8,
             label="BTC/ETH ratio")
axes[1].plot(ratio_ma30[ratio_ma30.index >= start_dt].index,
             ratio_ma30[ratio_ma30.index >= start_dt],
             color=PALETTE["ink"], linewidth=1.5, linestyle="--", label="30d MA")
axes[1].legend(loc="upper left")
panel(axes[1], "BTC/ETH ratio (rising = BTC dominance; falling = ETH outperformance / risk-on)")
axes[1].set_xlabel("Date")

gtitle(fig, "S1 (supplementary): BTC/ETH relative strength -- secondary regime signal")
save(fig, "24_btc_eth_relative.png")
plt.show()

# %% [markdown]
# Top panel: BTC and ETH rebased to 100 at the start of the 12-month window, so you can compare percentage performance directly. Bottom panel: the raw BTC/ETH ratio with a 30-day moving average. A rising ratio means BTC has outperformed ETH over that period.
#
# In mid-2026, read the current ratio and its trend against the 30-day MA. In a bull regime, this tells you whether the rally is broad-based (ETH rallying too) or narrow (BTC-led, which points to institutional demand rather than retail risk-on rotation). In a bear regime, the same chart shows whether BTC is underperforming (ratio falling, ETH more resilient) or leading the decline (ratio rising, BTC selling off harder).
#
# > **What to look for.** Read the ratio direction alongside the live regime. In a bull regime, a rising BTC/ETH ratio means the institutional bid is selective: constructive for BTC, not necessarily for the broader market. In a bear regime, a rising ratio means BTC is outperforming even in the downturn, which is a relative-strength signal worth noting.

# %% [markdown]
# ### 2.2 Section 2 -- Market microstructure: execution health
#
# **Healthy markets absorb size without flinching; stressed markets flinch first.**
#
# The microstructure section answers: is the order book deep enough to absorb institutional size right now?
#
# Order flow imbalance (OFI, the net pressure of aggressive buys minus aggressive sells) is the direct measure. When large sellers take aggressively, OFI trends negative and the bid side of the book thins. Depth stress confirms it: the book pulls away from the mid as informed sellers arrive. Together the two tell you whether the market is functioning normally or absorbing a directional flow that will move price.

# %%
# --- SYNTHETIC: OFI and depth stress (illustrative) ---------------------------
# Real L2 data requires a capture setup (Module 3). Here we generate synthetic OFI
# and depth series to show the shape of a healthy vs stressed market.

np.random.seed(241)
n_syn = 200
t_syn = pd.date_range("2026-03-01", periods=n_syn, freq="h")

# Healthy regime: OFI oscillates around zero, depth is stable
ofi_healthy = rng.normal(0, 1, n_syn)
depth_healthy = 5.0 + rng.normal(0, 0.3, n_syn)

# Stressed regime (last 50 periods): OFI trends negative, depth thins
ofi_stress = np.concatenate([ofi_healthy[:150],
                              rng.normal(-1.5, 1.5, 50)])
depth_stress = np.concatenate([depth_healthy[:150],
                               np.linspace(5.0, 1.5, 50) + rng.normal(0, 0.2, 50)])

fig, axes = plt.subplots(2, 2, figsize=(12, 6), layout="constrained")

axes[0, 0].plot(t_syn, ofi_healthy, color=PALETTE["blue"], linewidth=0.8, alpha=0.7)
axes[0, 0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
panel(axes[0, 0], "OFI (healthy regime)")

axes[0, 1].plot(t_syn, depth_healthy, color=PALETTE["green"], linewidth=1.2)
panel(axes[0, 1], "Depth at 10 bps (healthy)")

axes[1, 0].plot(t_syn, ofi_stress, color=PALETTE["amber"], linewidth=0.8, alpha=0.7)
axes[1, 0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[1, 0].axvspan(t_syn[150], t_syn[-1], color=PALETTE["red"], alpha=0.12)
panel(axes[1, 0], "OFI (stress onset, highlighted)")

axes[1, 1].plot(t_syn, depth_stress, color=PALETTE["red"], linewidth=1.2)
axes[1, 1].axvspan(t_syn[150], t_syn[-1], color=PALETTE["red"], alpha=0.12)
panel(axes[1, 1], "Depth at 10 bps (thinning under stress)")

for ax in axes.flat:
    ax.set_xlabel("")
gtitle(fig, "S2: Microstructure snapshot (synthetic illustrative data)")
save(fig, "24_micro_snapshot_synthetic.png")
plt.show()

# %% [markdown]
# Four panels: a healthy market on top, the same metrics deteriorating on the bottom. In the healthy market, OFI oscillates symmetrically around zero and depth is stable. Under stress onset (the shaded region), OFI trends negative as sellers take more aggressively, and depth thins -- the book pulling away from the mid as informed sellers arrive.
#
# The real microstructure build lives in Module 3. For the quarterly report, the key output is a single dashboard tile: is execution health normal or stressed right now?

# %%
# --- REAL: proxy microstructure from daily klines (volume + price momentum) ---
# Without a live book, we approximate execution health via daily metrics:
#   - Volume z-score (relative to 90-day rolling mean)
#   - Price-to-VWAP deviation (using daily OHLCV as a proxy)
#   - Intraday range as a fraction of the close (a stress signal)
# These are honest approximations; the notebook labels them explicitly.

def compute_micro_proxies(df, window=90):
    d = df.copy()
    d["log_vol"] = np.log(d["volume"])
    d["vol_z"] = (d["log_vol"] - d["log_vol"].rolling(window).mean()) / \
                  d["log_vol"].rolling(window).std()
    d["intraday_range"] = (d["high"] - d["low"]) / d["close"]
    d["range_z"] = (d["intraday_range"] -
                    d["intraday_range"].rolling(window).mean()) / \
                    d["intraday_range"].rolling(window).std()
    # Approximation of VWAP using (H+L+C)/3; proxy, not exact
    d["typical_price"] = (d["high"] + d["low"] + d["close"]) / 3
    d["vwap_dev"] = (d["close"] - d["typical_price"]) / d["typical_price"] * 100
    return d.dropna()

btc_micro = compute_micro_proxies(btc)
print(f"Microstructure proxies: {len(btc_micro)} rows")
print("Recent values (last 5 rows):")
cols_show = ["close", "vol_z", "range_z", "vwap_dev"]
print(btc_micro[cols_show].tail(5).to_string())

# %%
# --- Chart: microstructure dashboard -----------------------------------------
cutoff_180d = btc_micro.index[-1] - pd.Timedelta(days=180)
recent = btc_micro[btc_micro.index >= cutoff_180d]

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")

# Volume z-score
bar_colors = [PALETTE["blue"] if v >= 0 else PALETTE["red"]
              for v in recent["vol_z"]]
axes[0].bar(recent.index, recent["vol_z"], color=bar_colors, alpha=0.7, width=1)
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[0].axhline(2, color=PALETTE["amber"], linestyle="--", linewidth=1, label="+2σ")
axes[0].axhline(-2, color=PALETTE["amber"], linestyle="--", linewidth=1, label="-2σ")
axes[0].legend(loc="upper right")
panel(axes[0], "Volume z-score (90d rolling, log volume; proxy for execution pressure)")

# Intraday range z-score
axes[1].plot(recent.index, recent["range_z"], color=PALETTE["teal"],
             linewidth=1.0, alpha=0.8)
axes[1].fill_between(recent.index, recent["range_z"], 0,
                     where=(recent["range_z"] > 1.5),
                     color=PALETTE["amber"], alpha=0.3, label=">1.5σ range widening")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[1].legend(loc="upper right")
panel(axes[1], "Intraday range z-score (proxy for execution-cost spike risk)")

# VWAP deviation
axes[2].bar(recent.index, recent["vwap_dev"],
            color=[PALETTE["green"] if v > 0 else PALETTE["red"]
                   for v in recent["vwap_dev"]],
            alpha=0.65, width=1)
axes[2].axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(axes[2], "Close vs typical price deviation (VWAP proxy, in %)")
axes[2].set_xlabel("Date")

gtitle(fig, "S2: Market microstructure proxies -- last 180 days")
save(fig, "24_micro_dashboard.png")
plt.show()

# %% [markdown]
# Three panels cover execution health over the last six months. Volume z-scores near zero indicate normal throughput. Spikes above +2 signal that a surge in interest is absorbing the book (common at breakouts). A persistent negative z-score is a participation warning. Intraday range widening (above +1.5σ) signals execution stress: the book is not absorbing size cleanly. VWAP deviation measures how far the close sits from the day's typical price.
#
# > **What to look for.** Any of these moving sharply in the days before the report date is a risk to position sizing. In mid-2026, a healthy reading is vol-z near zero (no excess), range-z quiet (no execution stress), and VWAP deviation small.

# %% [markdown]
# ### 2.3 Section 3 -- Derivatives: funding and basis
#
# **Funding is the market's real-time vote on sentiment, priced in basis points.**
#
# Perpetual funding is structurally like an overnight rate: buyers pay to hold their position every eight hours. Unlike a survey, funding is skin-in-the-game -- respondents pay for their opinion with real money at every settlement. That makes it one of the most honest real-time sentiment gauges in any liquid market.
#
# The complication: funding extremes are not a directional signal on their own. High positive funding (crowded longs) is a contrarian warning in a fatigued uptrend, but the same reading early in a new bull run is just the market re-rating risk. The regime from Section 1 decides which read is correct.

# %%
# --- Load funding fixture (fixture-first) ------------------------------------
def load_funding():
    fp = DATA / "05_btc_funding.parquet"
    if fp.exists():
        df = pd.read_parquet(fp)
        if "rate" in df.columns:
            return df["rate"].rename("funding_rate")
        return df.iloc[:, 0].rename("funding_rate")
    print("  Funding fixture not found; generating synthetic placeholder.")
    idx = pd.date_range("2022-01-01", "2026-06-13", freq="D", tz="UTC")
    return pd.Series(rng.normal(0.0002, 0.0008, len(idx)), index=idx,
                     name="funding_rate")


funding = load_funding()
funding = funding[funding.index >= pd.Timestamp("2022-01-01", tz="UTC")]
print(f"Funding: {len(funding)} rows, {funding.index[0].date()} to {funding.index[-1].date()}")
print(f"  Mean: {funding.mean():.5f}  Std: {funding.std():.5f}")
print(f"  Min: {funding.min():.5f}  Max: {funding.max():.5f}")

# %%
# --- Funding analysis --------------------------------------------------------
def funding_z(series, window=270):
    m = series.rolling(window).mean()
    s = series.rolling(window).std()
    return (series - m) / s


fund_z = funding_z(funding, window=270)
# Cumulative sum of funding (proxy for carry cost to being long perpetually)
fund_cum = (1 + funding).cumprod()

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")

# Raw funding rate (annualised for readability)
# The fixture stores individual 8-hour funding-rate observations (3 per calendar day).
# Annualisation = rate_per_8h * 3 * 365 = rate * 1095.
ann = funding * 1095  # annualise 8h funding rate: 3 periods/day * 365 days
axes[0].plot(ann.index, ann * 100, color=PALETTE["blue"], linewidth=0.8, alpha=0.8)
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[0].axhline(ann.mean() * 100 + 2 * ann.std() * 100,
                color=PALETTE["amber"], linestyle="--", linewidth=1, label="+2σ")
axes[0].axhline(ann.mean() * 100 - 2 * ann.std() * 100,
                color=PALETTE["teal"], linestyle="--", linewidth=1, label="-2σ")
axes[0].legend(loc="upper right")
axes[0].set_ylabel("Annualised %")
panel(axes[0], "Perpetual funding rate (annualised, 8h averaged)")

# Funding z-score
axes[1].fill_between(fund_z.index, fund_z, 0,
                     where=(fund_z > 1.5), color=PALETTE["amber"], alpha=0.4,
                     label="Crowded long (>+1.5σ)")
axes[1].fill_between(fund_z.index, fund_z, 0,
                     where=(fund_z < -1.5), color=PALETTE["teal"], alpha=0.4,
                     label="Crowded short (<-1.5σ)")
axes[1].plot(fund_z.index, fund_z, color=PALETTE["ink"], linewidth=0.7, alpha=0.7)
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[1].legend(loc="upper right")
panel(axes[1], "Funding z-score (90-day rolling)")

# Cumulative funding (carry curve)
axes[2].plot(fund_cum.index, (fund_cum - 1) * 100, color=PALETTE["teal"], linewidth=1.2)
axes[2].axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(axes[2], "Cumulative funding carry (longs paid / paid by)")
axes[2].set_xlabel("Date")

gtitle(fig, "S3: Derivatives -- funding rate, sentiment z-score, carry curve")
save(fig, "24_funding_analysis.png")
plt.show()

# %% [markdown]
# Three panels tell the perpetual market sentiment story. The top panel shows the raw funding rate with ±2σ bands; readings above the amber line are historically associated with crowded longs and an elevated probability of a flush. The middle panel normalises by 90-day rolling stats, so short episodes stand out clearly. The bottom panel accumulates the carry: a persistently rising curve means longs have been paying shorts, a sign of sustained bullish positioning.
#
# **Applied reading.** A neutral funding z-score (between -0.5 and +0.5) means a funding-driven squeeze is possible in either direction but not imminent. Above +1.5, longs are crowded: a small adverse move can cascade into a liquidation flush. Below -1.5, shorts are crowded: a covering rally is the more likely direction of a sudden large move. The signal dashboard cell below prints the exact current reading.
#
# This feeds the scenario framework: a neutral funding z-score reduces the probability of the "Flush and reset" scenario (which needs crowded longs to unwind) and supports the "Continued bull" or "Chop" scenarios.
#
# > **Key takeaway.** Funding z-score above +1.5σ for more than a week is the market equivalent of everyone sitting on the same side of a small boat. The boat has not capsized yet, but you want to know which side you are on.

# %% [markdown]
# ### 2.4 Section 4 -- Options vol surface: implied risk premia
#
# **The options market prices tomorrow's risk today; reading it is cheaper than discovering it.**
#
# The vol surface answers: how much is the market paying to hedge against a sharp move, and in which direction?
#
# A steep skew (the difference in implied vol between out-of-the-money puts and calls) means puts are much more expensive than calls -- the market is buying protection against sharp downside. A flat surface means few strong directional views. The Deribit DVOL index gives the headline implied vol for 30-day options. Comparing it to realised vol over the same window shows whether the market is over- or under-pricing risk right now.

# %%
# --- Load DVOL fixture -------------------------------------------------------
def load_dvol():
    fp = DATA / "06_deribit_dvol.parquet"
    if fp.exists():
        df = pd.read_parquet(fp)
        if "close" in df.columns:
            return df["close"].rename("dvol")
        return df.iloc[:, 0].rename("dvol")
    print("  DVOL fixture not found; generating synthetic placeholder.")
    idx = pd.date_range("2024-06-13", "2026-06-13", freq="D", tz="UTC")
    return pd.Series(50 + 20 * np.sin(np.linspace(0, 4 * np.pi, len(idx))) +
                     rng.normal(0, 5, len(idx)), index=idx, name="dvol")


dvol = load_dvol()
print(f"DVOL: {len(dvol)} rows, {dvol.index[0].date()} to {dvol.index[-1].date()}")
print(f"  Mean: {dvol.mean():.1f}  Current: {dvol.iloc[-1]:.1f}")

# %%
# --- SYNTHETIC: vol surface skew (illustrative) -------------------------------
strikes_pct = np.linspace(70, 130, 50)      # as % of ATM
atm_iv = 60.0                                # ATM implied vol (%)

# Typical crypto skew: put-wing elevated, call-wing elevated but asymmetrically
def crypto_smile(k, atm_iv=60, put_skew=25, call_skew=10, curvature=0.001):
    moneyness = k - 100
    skew = np.where(moneyness < 0, put_skew * np.abs(moneyness / 30),
                    call_skew * moneyness / 30)
    return atm_iv + skew + curvature * moneyness ** 2


iv_1w = crypto_smile(strikes_pct, atm_iv=60, put_skew=30, call_skew=12)
iv_1m = crypto_smile(strikes_pct, atm_iv=58, put_skew=22, call_skew=10)
iv_3m = crypto_smile(strikes_pct, atm_iv=55, put_skew=15, call_skew=8)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")

# Vol smile by expiry
axes[0].plot(strikes_pct, iv_1w, color=PALETTE["red"], linewidth=2, label="1 week")
axes[0].plot(strikes_pct, iv_1m, color=PALETTE["blue"], linewidth=2, label="1 month")
axes[0].plot(strikes_pct, iv_3m, color=PALETTE["teal"], linewidth=2, label="3 months")
axes[0].axvline(100, color=PALETTE["grey"], linestyle="--", linewidth=1, label="ATM")
axes[0].set_xlabel("Strike (% of ATM)")
axes[0].set_ylabel("Implied vol (%)")
axes[0].legend()
panel(axes[0], "Vol smile by expiry (synthetic, illustrative)")

# DVOL time series with RV overlay
btc_rv30 = np.log(btc["close"] / btc["close"].shift(1)).rolling(30).std() * np.sqrt(365) * 100
dvol_aligned, rv_aligned = dvol.align(btc_rv30, join="inner")

axes[1].plot(dvol_aligned.index, dvol_aligned, color=PALETTE["blue"],
             linewidth=1.2, label="DVOL (implied)")
axes[1].plot(rv_aligned.index, rv_aligned, color=PALETTE["amber"],
             linewidth=1.0, alpha=0.85, label="30d RV (realised)")
axes[1].fill_between(dvol_aligned.index,
                     dvol_aligned, rv_aligned,
                     where=(dvol_aligned > rv_aligned),
                     alpha=0.15, color=PALETTE["blue"], label="VRP > 0 (IV > RV)")
axes[1].fill_between(dvol_aligned.index,
                     dvol_aligned, rv_aligned,
                     where=(dvol_aligned < rv_aligned),
                     alpha=0.15, color=PALETTE["red"], label="VRP < 0 (IV < RV)")
axes[1].legend(loc="upper right", fontsize=9)
axes[1].set_ylabel("Vol (%)")
panel(axes[1], "DVOL vs 30-day realised vol (VRP)")

gtitle(fig, "S4: Options vol -- synthetic smile (left) and DVOL vs RV (right)")
save(fig, "24_vol_surface.png")
plt.show()

# %% [markdown]
# The left panel shows the typical crypto vol smile: put wings are more expensive (the market pays more for downside protection) and the near-term smile is steeper. The right panel is live data -- Deribit's DVOL index (implied vol for 30-day options) against 30-day realised vol. The shaded regions are the volatility risk premium (VRP, the gap between implied and realised vol). Blue shading (implied vol above realised vol) means sellers of vol have been systematically compensated; red shading (realised above implied) means the market was caught off guard.
#
# > **What to look for.** A VRP that has stayed positive and stable (blue most of the time) is the normal regime: the options market over-prices risk on average and sellers collect a premium. A sudden collapse into red, where realised vol overshoots, is the crisis signal that options did not price.

# %% [markdown]
# ### Concept chart: what VRP decomposition looks like in calm vs crisis
#
# This chart makes VRP concrete by putting two synthetic scenarios side by side: (a) a *normal* period where implied vol consistently exceeds realised vol, so the vol seller earns a premium; and (b) a *crisis* episode where realised vol spikes above implied vol, meaning the options market was caught off-guard. Knowing which regime you are in before selling vol (or buying protection) is the whole practical lesson of Section 4.

# %%
# --- Chart: VRP concept -- calm vs crisis (synthetic illustrative) ------------
n_vrp = 90
t_vrp = pd.date_range("2025-09-01", periods=n_vrp, freq="D")
rng_v = np.random.default_rng(401)

# Calm period: IV ~ RV + small positive premium, both stable
iv_calm = 50 + rng_v.normal(0, 2, n_vrp)
rv_calm = 44 + rng_v.normal(0, 3, n_vrp)

# Crisis period: IV is elevated but RV spikes above it at the shock
shock_day = 60
iv_crisis = np.concatenate([
    50 + rng_v.normal(0, 2, shock_day),
    np.linspace(55, 85, n_vrp - shock_day) + rng_v.normal(0, 3, n_vrp - shock_day)
])
rv_crisis = np.concatenate([
    44 + rng_v.normal(0, 3, shock_day),
    np.linspace(45, 120, n_vrp - shock_day) + rng_v.normal(0, 5, n_vrp - shock_day)
])

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")

for ax, iv, rv, title_str in [
    (axes[0], iv_calm, rv_calm, "Normal: IV > RV (vol premium)"),
    (axes[1], iv_crisis, rv_crisis, "Crisis: RV spikes above IV (caught off-guard)"),
]:
    ax.fill_between(t_vrp, iv, rv,
                    where=(iv >= rv), alpha=0.3, color=PALETTE["blue"],
                    label="VRP > 0  (IV > RV, seller earns premium)")
    ax.fill_between(t_vrp, iv, rv,
                    where=(iv < rv), alpha=0.3, color=PALETTE["red"],
                    label="VRP < 0  (IV < RV, market caught off-guard)")
    ax.plot(t_vrp, iv, color=PALETTE["blue"],  linewidth=1.5, label="Implied vol (DVOL)")
    ax.plot(t_vrp, rv, color=PALETTE["amber"], linewidth=1.5, label="Realised vol (30d)")
    ax.set_ylabel("Vol (%)")
    ax.legend(fontsize=8, loc="upper left")
    panel(ax, title_str)

gtitle(fig, "VRP concept: calm vs crisis (synthetic, illustrative data)")
save(fig, "24_vrp_concept.png")
plt.show()

# %% [markdown]
# Two side-by-side panels. On the left, a calm period: implied vol (blue line) sits consistently above realised vol (amber), with blue shading filling the gap. That gap is the volatility risk premium -- the profit earned by systematically selling options. On the right, a crisis: realised vol explodes above implied vol (red shading) after a shock. The options market *did* raise its price beforehand (note IV rising) but not fast enough. The lesson: selling vol in the left panel earns a steady premium; selling at the start of the right panel pays out far more than it collected.
#
# In this report, when the live DVOL/RV chart above is mostly blue, the options market is functioning normally. When it flips to red, the regime has likely changed and the scenario probabilities should be re-evaluated.

# %% [markdown]
# ### 2.5 Section 5 -- On-chain valuation
#
# **The on-chain record knows the aggregate cost basis of every holder.**
#
# When market price is far above that aggregate cost basis, history shows the imbalance eventually corrects. MVRV-Z captures this: it measures how stretched market prices are relative to the aggregate cost basis of holders, normalised for the ratio's own volatility.
#
# The formula used here is a *rolling z-score of the MVRV ratio*, not the canonical Glassnode MVRV-Z. See the equations reference above for the distinction and what it means for threshold interpretation.
#
# **Important limitation (see Reference: key equations).** The rolling z-score normalises MVRV by its own 365-day rolling mean and standard deviation. A reading below 0 means only that the MVRV ratio is below its one-year rolling average -- not that market cap has fallen below realised cap. The MVRV ratio can still be well above 1.0 when the z-score is negative. The canonical Glassnode formula produces different scalings and different threshold levels; both measure the same idea but the numerical thresholds are not directly comparable.
#
# The thresholds used here: below 0 = below the 1-year average (fear / accumulation floor); 0 to 2 = normal bull range; 2 to 3.5 = elevated; above 3.5 = historical caution zone. In mid-2026, we check where we are.

# %%
# --- Load on-chain fixture (CoinMetrics community) ---------------------------
def load_onchain():
    fp = DATA / "btc_onchain_coinmetrics.parquet"
    if fp.exists():
        df = pd.read_parquet(fp)
        # CoinMetrics community export stores all columns as strings.
        # Convert the date index first, then coerce value columns to float.
        if "time" in df.columns:
            df["date"] = pd.to_datetime(df["time"], utc=True)
            df = df.set_index("date")
        df.index = pd.to_datetime(df.index, utc=True)
        # Coerce each column to numeric; non-parseable columns become NaN and are dropped.
        df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
        return df
    print("  On-chain fixture not found; generating synthetic MVRV-Z.")
    idx = pd.date_range("2020-01-01", "2026-06-13", freq="D", tz="UTC")
    z = 1.5 + 2.0 * np.sin(np.linspace(0, 3 * np.pi, len(idx))) + \
        rng.normal(0, 0.3, len(idx))
    return pd.DataFrame({"CapMVRVCur": z}, index=idx)


onchain = load_onchain()
print(f"On-chain: {onchain.shape}, columns: {list(onchain.columns[:8])}")

# Compute MVRV-Z if we have the raw market cap and realised cap
if "CapMVRVCur" in onchain.columns:
    mvrv = onchain["CapMVRVCur"].dropna()
    mvrv_z = (mvrv - mvrv.rolling(365).mean()) / mvrv.rolling(365).std()
    print(f"MVRV current: {mvrv.iloc[-1]:.2f}  MVRV-Z: {mvrv_z.iloc[-1]:.2f}")
else:
    mvrv = pd.Series(dtype=float)
    mvrv_z = pd.Series(dtype=float)
    print("  CapMVRVCur not found; MVRV-Z will be skipped.")

# %%
# --- Chart: MVRV and MVRV-Z --------------------------------------------------
if len(mvrv) > 100:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

    # MVRV ratio
    axes[0].plot(mvrv.index, mvrv, color=PALETTE["blue"], linewidth=1.2)
    axes[0].axhline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=1, label="MVRV = 1 (RV = MV)")
    axes[0].axhline(3.7, color=PALETTE["amber"], linestyle="--", linewidth=1, label="MVRV = 3.7 (watch level)")
    axes[0].legend(loc="upper left")
    panel(axes[0], "MVRV ratio (market cap / realised cap)")

    # MVRV-Z
    axes[1].plot(mvrv_z.index, mvrv_z, color=PALETTE["teal"], linewidth=1.0, alpha=0.9)
    axes[1].fill_between(mvrv_z.index, mvrv_z, 0,
                         where=(mvrv_z > 2), alpha=0.25, color=PALETTE["amber"],
                         label="Elevated (>+2σ)")
    axes[1].fill_between(mvrv_z.index, mvrv_z, 0,
                         where=(mvrv_z < -1), alpha=0.25, color=PALETTE["green"],
                         label="Undervalued (<-1σ)")
    axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
    axes[1].legend(loc="upper left")
    panel(axes[1], "MVRV-Z score (MVRV normalised by its own volatility)")
    axes[1].set_xlabel("Date")

    gtitle(fig, "S5: On-chain valuation -- MVRV ratio and MVRV-Z")
    save(fig, "24_onchain_mvrv.png")
    plt.show()
    print("MVRV-Z chart saved.")
else:
    print("Skipping MVRV-Z chart: insufficient data.")

# %% [markdown]
# Two panels: the MVRV ratio on top, the MVRV-Z below. The MVRV ratio crossing below 1 (BTC's market cap falling below its aggregate cost basis) marks deep bear periods. The MVRV-Z normalises for how extreme each reading is relative to history. Use the printed MVRV and MVRV-Z values from the cell output above to characterise the current cycle position, rather than relying on a generic statement.
#
# > **Key takeaway.** MVRV-Z is the on-chain "price relative to fair value" gauge. The historically meaningful thresholds: below -0.5 (deep fear, accumulation zone), 0 to 2 (normal bull range), above 3.5 (historical caution zone near cycle peaks).
# >
# > **Reminder:** the z-score here uses a rolling 365-day window, not the canonical Glassnode full-history formula. See the equations section for details.

# %% [markdown]
# ### Concept chart: MVRV-Z zone map against BTC cycle history
#
# The threshold levels (below 0, 0-2, 2-3.5, above 3.5) only have meaning plotted against actual BTC cycle history. This chart overlays the horizontal threshold bands on the MVRV-Z time series, so you can see where each past cycle peaked, troughed, and spent most of its time. Without it the thresholds are just numbers; with it they become a map of the cycle.

# %%
# --- Chart: MVRV-Z zone map against BTC cycle history ------------------------
if len(mvrv_z.dropna()) > 100:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, layout="constrained")

    # Top: BTC price on log scale
    axes[0].semilogy(mvrv.index, btc["close"].reindex(mvrv.index, method="ffill"),
                     color=PALETTE["ink"], linewidth=0.9, alpha=0.85, label="BTC close")
    axes[0].legend(loc="upper left")
    panel(axes[0], "BTC/USDT price (log scale) -- for cycle context")

    # Bottom: MVRV-Z with zone shading
    z = mvrv_z.dropna()
    # Zone bands (rolling z-score thresholds -- not canonical Glassnode levels)
    zone_defs = [
        (3.5,  10,  PALETTE["red"],   "Above 3.5 -- historical caution zone"),
        (2.0,  3.5, PALETTE["amber"], "2.0 to 3.5 -- elevated"),
        (0.0,  2.0, PALETTE["green"], "0 to 2.0 -- normal bull accumulation"),
        (-10,  0.0, PALETTE["grey"],  "Below 0 -- fear / accumulation floor"),
    ]
    for lo, hi, col, lbl in zone_defs:
        axes[1].axhspan(lo, hi, alpha=0.12, color=col, label=lbl)

    axes[1].plot(z.index, z, color=PALETTE["teal"], linewidth=1.0, alpha=0.9, zorder=3)
    axes[1].axhline(0,   color=PALETTE["grey"],  linewidth=0.9, linestyle="--")
    axes[1].axhline(2.0, color=PALETTE["amber"], linewidth=0.9, linestyle="--")
    axes[1].axhline(3.5, color=PALETTE["red"],   linewidth=0.9, linestyle="--")
    axes[1].set_ylim(-2.5, 5.5)
    axes[1].legend(loc="upper left", fontsize=8)
    panel(axes[1], "MVRV-Z zone map (rolling 365d z-score -- see equations section for formula)")
    axes[1].set_xlabel("Date")

    gtitle(fig, "S5 concept: MVRV-Z zone map -- thresholds against BTC cycle history")
    save(fig, "24_mvrv_zone_map.png")
    plt.show()
    print(f"MVRV-Z zone map saved. Current z-score: {mvrv_z.dropna().iloc[-1]:+.2f}")
else:
    print("Skipping MVRV-Z zone map: insufficient data.")

# %% [markdown]
# Two stacked panels sharing the time axis. The top panel shows BTC price on a log scale, so both the 2021 bull run and the subsequent bear market are visible in proportion. The bottom panel shows the MVRV-Z score with coloured zone bands:
#
# - **Grey band (below 0):** MVRV ratio below its own 1-year rolling average -- accumulation phase territory.
# - **Green band (0 to 2):** normal bull range -- market profitable on aggregate but not stretched.
# - **Amber band (2 to 3.5):** elevated -- price meaningfully above the aggregate cost basis.
# - **Red band (above 3.5):** historical caution zone -- all major cycle peaks in the data occurred here.
#
# The grey band does NOT mean market cap has fallen below realised cap; the MVRV ratio (and therefore market cap) can still be well above 1.0. This threshold is not directly comparable to the canonical Glassnode MVRV-Z level of 0. The amber band is where bulls should watch for distribution signals; the red band is where the scenario probability weights should be reviewed.
#
# The current reading (right edge) tells you which zone you are in today.
#
# > **Key takeaway.** The zone map is the on-chain "where in the cycle" gauge. A reading in the green band with a trend score above 0 (bull regime) is the most constructive combination. A reading entering the amber band should prompt a review of the scenario probability weights.

# %% [markdown]
# ### 2.6 Section 6 -- ETF flows: the institutional demand signal
#
# **ETF flows are a slow-moving but high-conviction demand signal.**
#
# A week of sustained net inflows tells you that the RIA channel and institutional allocators are actually buying. Each night, Farside publishes the create/redeem flows for every spot BTC ETF issuer. Price reflects everyone's opinion at once; flows reveal what large allocators are doing with money, not just with words.
#
# A reversal to outflows is a meaningful caution signal, especially if it persists for more than three consecutive days: the cohort that pushed the cycle higher is paring exposure.

# %%
# --- Load ETF flows fixture ---------------------------------------------------
def load_etf_flows():
    fp = DATA / "09_etf_flows_fixture.parquet"
    if fp.exists():
        df = pd.read_parquet(fp)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        return df
    print("  ETF flows fixture not found; generating synthetic placeholder.")
    dates = pd.date_range("2024-01-11", "2026-06-13", freq="B", tz="UTC")
    issuers = ["IBIT", "FBTC", "BITB", "GBTC"]
    rows = []
    for d in dates:
        for iss in issuers:
            rows.append({"date": d, "issuer": iss,
                         "flow_musd": rng.normal(50, 200)})
    return pd.DataFrame(rows)


etf_raw = load_etf_flows()
# Aggregate to daily total
etf_daily = (etf_raw
             .groupby("date")["flow_musd"]
             .sum()
             .rename("net_flow_musd"))
# Cumulative
etf_cum = etf_daily.cumsum()
print(f"ETF flows: {len(etf_daily)} trading days, "
      f"{etf_daily.index.min().date()} to {etf_daily.index.max().date()}")
print(f"  Total cumulative flow: ${etf_cum.iloc[-1]:,.0f}M")
print(f"  Recent 5-day net: ${etf_daily.tail(5).sum():,.0f}M")

# Staleness guard: warn if the fixture is more than 10 business days old.
REPORT_DT = pd.Timestamp("2026-06-13", tz="UTC")
etf_lag_days = (REPORT_DT - etf_daily.index.max()).days
ETF_STALE_THRESHOLD = 14   # calendar days; ~10 business days
if etf_lag_days > ETF_STALE_THRESHOLD:
    print(
        f"\n  WARNING: ETF flows fixture is {etf_lag_days} calendar days stale "
        f"(last observation: {etf_daily.index.max().date()}, report date: "
        f"{REPORT_DT.date()}).  The 5-day flow and streak figures below reflect "
        f"the fixture end date, NOT the report date.  Treat all ETF signal readings "
        f"as approximate.  Refresh the fixture from Farside.co.uk before publishing."
    )

# %%
# --- Streak analysis: consecutive inflow / outflow days ----------------------
def compute_streaks(series):
    """Return a signed streak count: +3 means three consecutive positive days,
    -2 means two consecutive negative days.  Zero-flow days extend no streak."""
    sign = np.sign(series)
    streaks = []
    cur_streak = 0
    cur_sign = 0
    for v in sign:
        if v == cur_sign and v != 0:
            # Same direction: increment by one (linear count, not exponential)
            cur_streak += int(cur_sign)
        else:
            cur_streak = int(v)
            cur_sign = v
        streaks.append(cur_streak)
    return pd.Series(streaks, index=series.index)

etf_streak = compute_streaks(etf_daily)

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")

# Daily flows as bars
bar_col = [PALETTE["green"] if v > 0 else PALETTE["red"] for v in etf_daily]
axes[0].bar(etf_daily.index, etf_daily, color=bar_col, alpha=0.7, width=1.5)
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[0].set_ylabel("$M USD")
panel(axes[0], "Daily ETF net flow (USD M)")

# Cumulative
axes[1].fill_between(etf_cum.index, etf_cum, color=PALETTE["blue"],
                     alpha=0.25, label="Cumulative flow")
axes[1].plot(etf_cum.index, etf_cum, color=PALETTE["blue"], linewidth=1.2)
axes[1].set_ylabel("$M USD")
panel(axes[1], "Cumulative net flow (USD M)")
axes[1].legend(loc="upper left")

# Streak
streak_col = [PALETTE["green"] if v > 0 else PALETTE["red"] for v in etf_streak]
axes[2].bar(etf_streak.index, etf_streak, color=streak_col, alpha=0.7, width=1.5)
axes[2].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[2].axhline(5, color=PALETTE["amber"], linestyle="--", linewidth=1,
                label="5-day inflow streak (strong demand)")
axes[2].axhline(-3, color=PALETTE["teal"], linestyle="--", linewidth=1,
                label="-3-day outflow streak (watch)")
axes[2].legend(loc="lower right")
panel(axes[2], "Daily inflow/outflow streak length")
axes[2].set_xlabel("Date")

gtitle(fig, "S6: ETF flows -- daily, cumulative, streak analysis")
save(fig, "24_etf_flows.png")
plt.show()

# %% [markdown]
# The top panel is the day-by-day flow story; the green/red pattern shows the cadence of institutional buying and selling. The middle panel makes the cumulative demand clear. The bottom panel converts the daily signal into a streak count: how many consecutive days of inflows (positive) or outflows (negative) are running? Streaks longer than five inflow days have historically gone with strong spot price momentum; three consecutive outflow days is the trigger for a closer look at the on-chain and funding signals.
#
# > **What to look for.** A high cumulative total but a recent reversal to outflow streaks is the classic "whales distributed into the ETF bid" pattern: the cumulative flows look healthy, but the flow is already turning. Read the streak count and the cumulative flow together.

# %% [markdown]
# ### 2.7 Section 7 -- DeFi and stablecoin dry powder
#
# **Stablecoin supply is the market's cash balance; when it rises while prices are flat, the powder is dry.**
#
# When stablecoin supply grows while BTC prices are flat or falling, allocators are either taking profits into stable positions or building a cash position for re-entry. The dry powder metric is the ratio of stablecoin supply to BTC market cap. A rising ratio means the sideline cash is large relative to the thing it might buy.

# %%
# --- Load stablecoin and TVL fixtures ----------------------------------------
def load_stablecoins():
    fp = DATA / "10_stablecoins_fixture.parquet"
    if fp.exists():
        df = pd.read_parquet(fp)
        df.index = pd.to_datetime(df.index, utc=True)
        if "total_supply_usd" in df.columns:
            return df["total_supply_usd"]
        return df.iloc[:, 0]
    print("  Stablecoin fixture not found; generating synthetic placeholder.")
    idx = pd.date_range("2020-01-01", "2026-06-13", freq="D", tz="UTC")
    base = 1e10
    return pd.Series(
        base * (1 + 0.003 * np.arange(len(idx))) + rng.normal(0, base * 0.01, len(idx)),
        index=idx)


def load_tvl():
    fp = DATA / "10_tvl_fixture.parquet"
    if fp.exists():
        df = pd.read_parquet(fp)
        df.index = pd.to_datetime(df.index, utc=True)
        if "tvl_usd" in df.columns:
            return df["tvl_usd"]
        return df.iloc[:, 0]
    print("  TVL fixture not found; generating synthetic placeholder.")
    idx = pd.date_range("2020-01-01", "2026-06-13", freq="D", tz="UTC")
    return pd.Series(
        5e10 * (1 + 0.002 * np.arange(len(idx))) + rng.normal(0, 5e9, len(idx)),
        index=idx)


stable = load_stablecoins()
tvl = load_tvl()
print(f"Stablecoins: {len(stable)} rows, latest=${stable.iloc[-1]/1e9:.1f}B")
print(f"TVL:         {len(tvl)} rows, latest=${tvl.iloc[-1]/1e9:.1f}B")

# %%
# --- Dry powder ratio --------------------------------------------------------
# Align stablecoin supply with BTC market cap proxy (price * ~19.7M coins in 2026)
BTC_SUPPLY_2026 = 19_700_000
btc_close_aligned = btc["close"].copy()
btc_close_aligned.index = pd.to_datetime(btc_close_aligned.index, utc=True)
btc_mcap = btc_close_aligned * BTC_SUPPLY_2026

stable_aligned, btc_mcap_aligned = stable.align(btc_mcap, join="inner")
dry_powder = stable_aligned / btc_mcap_aligned
# Z-score with 90-day window
dp_z = (dry_powder - dry_powder.rolling(90).mean()) / dry_powder.rolling(90).std()

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")

# Stablecoin supply
axes[0].plot(stable.index, stable / 1e9, color=PALETTE["blue"], linewidth=1.2)
axes[0].set_ylabel("USD B")
panel(axes[0], "Total stablecoin supply (USD billions)")

# TVL
axes[1].plot(tvl.index, tvl / 1e9, color=PALETTE["teal"], linewidth=1.2)
axes[1].set_ylabel("USD B")
panel(axes[1], "DeFi TVL (USD billions)")

# Dry powder ratio and z-score
ax2b = axes[2].twinx()
axes[2].fill_between(dry_powder.index, dry_powder * 100,
                     alpha=0.25, color=PALETTE["amber"])
axes[2].plot(dry_powder.index, dry_powder * 100, color=PALETTE["amber"],
             linewidth=1.0, label="Dry powder ratio (%)")
ax2b.plot(dp_z.index, dp_z, color=PALETTE["red"], linewidth=0.9,
          linestyle="--", alpha=0.8, label="z-score (right)")
ax2b.axhline(1.5, color=PALETTE["red"], linestyle=":", linewidth=0.8)
ax2b.axhline(-1.5, color=PALETTE["green"], linestyle=":", linewidth=0.8)
axes[2].set_ylabel("Dry powder (%)")
ax2b.set_ylabel("z-score")

lines1, labels1 = axes[2].get_legend_handles_labels()
lines2, labels2 = ax2b.get_legend_handles_labels()
axes[2].legend(lines1 + lines2, labels1 + labels2, loc="upper left")
panel(axes[2], "Dry powder ratio: stablecoins / BTC mcap")
axes[2].set_xlabel("Date")

gtitle(fig, "S7: DeFi and stablecoin dry powder")
save(fig, "24_dry_powder.png")
plt.show()

# %% [markdown]
# Three panels. The top two show absolute stablecoin supply and DeFi TVL, the macro picture of on-chain capital. The bottom panel plots the dry powder ratio (stablecoin supply as a fraction of BTC market cap) and its z-score. A rising ratio with a high z-score means cash is building relative to BTC value. That is either bearish (people cashing out) or bullish (powder is dry and can re-enter). The regime from Section 1 decides which read is correct: in a bull regime, high dry powder is refuelling capacity; in a bear regime, it is defensive positioning.
#
# > **Key takeaway.** The dry powder ratio gains its meaning from context. Always read it alongside the regime and funding signals. High dry powder + bull regime + neutral funding = constructive setup. High dry powder + bear regime + negative funding = risk-off positioning.

# %% [markdown]
# ---
#
# ## Part 3: The scenario outlook (Section 8)
#
# ### 3.1 Why scenarios rather than a point forecast
#
# **A point forecast is a single bet on the future; a scenario framework is an honest map of the paths.**
#
# A scenario framework forces the analyst to name the key uncertainties, assign rough probabilities (a commitment, not a decoration), and state what early evidence would confirm or refute each path. Four rules govern it:
#
# 1. Every scenario has a name, a probability, and a list of observable early signals.
# 2. Probabilities are a commitment: they must sum to 1 and be assigned before trigger rules are stated.
# 3. The framework is revisable when new evidence arrives; a point forecast is just right or wrong.
# 4. Update on a stated cadence. A scenario framework that is never updated is a static opinion, not a forecast.

# %%
# --- Build the scenario framework from the signals above ----------------------
# We extract the latest readings from each section and score them
# against named scenarios.

# Latest readings
latest_btc = btc["close"].iloc[-1]
latest_btc_date = btc.index[-1].date()
latest_regime = btc_r["regime"].iloc[-1]
latest_rv30 = btc_r["rv30"].iloc[-1] * 100
latest_funding_z = fund_z.dropna().iloc[-1]
latest_dvol = dvol.iloc[-1]
latest_mvrv = mvrv.iloc[-1] if len(mvrv) > 0 else float("nan")
latest_mvrv_z = mvrv_z.dropna().iloc[-1] if len(mvrv_z.dropna()) > 0 else float("nan")
latest_etf_5d = etf_daily.tail(5).sum()
latest_dp_z = dp_z.dropna().iloc[-1] if len(dp_z.dropna()) > 0 else float("nan")

print("=== SIGNAL DASHBOARD (as at report date) ===")
print(f"  BTC close         : ${latest_btc:,.0f}  (as at {latest_btc_date})")
print(f"  Regime            : {latest_regime}")
print(f"  30d RV            : {latest_rv30:.1f}%")
print(f"  Funding z-score   : {latest_funding_z:+.2f}")
print(f"  DVOL              : {latest_dvol:.1f}%")
if np.isnan(latest_mvrv):
    print(f"  MVRV ratio        : nan  [on-chain fixture missing or stale -- see load_onchain]")
else:
    print(f"  MVRV ratio        : {latest_mvrv:.2f}")
if np.isnan(latest_mvrv_z):
    print(f"  MVRV-Z            : nan  [on-chain fixture missing or stale -- MVRV-Z score unavailable]")
else:
    print(f"  MVRV-Z            : {latest_mvrv_z:+.2f}")
print(f"  ETF 5-day flow    : ${latest_etf_5d:+,.0f}M  (fixture ends {etf_daily.index.max().date()})")
print(f"  Dry powder z      : {latest_dp_z:+.2f}")

# Applied interpretation printed alongside the numbers
print()
print("=== APPLIED INTERPRETATION ===")
regime_word = "constructive" if "bull" in latest_regime else "cautious"
fund_interp = (
    "crowded longs -- flush risk elevated" if latest_funding_z > 1.5 else
    "crowded shorts -- squeeze risk elevated" if latest_funding_z < -1.5 else
    "neutral positioning -- no extreme squeeze in either direction"
)
mvrv_interp = (
    "N/A (data missing)" if np.isnan(latest_mvrv_z) else
    "caution zone -- historically near cycle peaks" if latest_mvrv_z > 3.5 else
    "elevated -- monitor for distribution" if latest_mvrv_z > 2.0 else
    "normal bull range -- no valuation extreme" if latest_mvrv_z > 0 else
    "below-average valuation zone -- MVRV is below its 1-year mean (rolling z-score formula)"
)
print(f"  Trend stance      : {regime_word} ({latest_regime})")
print(f"  Funding message   : {fund_interp}")
print(f"  On-chain valuation: {mvrv_interp}")
print()
print("  These readings feed directly into the scenario probability weights below.")

# %% [markdown]
# ### 3.1a Signal correlation and avoiding double-counting
#
# Two of the five signals move together: funding z and DVOL both reflect positioning crowdedness, so treat them as one voice. The same applies to the regime trend score and MVRV-Z, which both measure "how far above fair value is the market". Combining correlated signals as if they were independent doubles the weight given to a single underlying factor.
#
# The five signals fall into natural groups:
#
# - **Trend + MVRV-Z:** both measure "how far above fair value is the market", one from price technicals, one from on-chain cost basis. They are not independent: a bull regime nearly always comes with a higher MVRV. Give them moderate independent weight, not full weight each.
# - **Funding z + DVOL:** both proxy for positioning crowdedness and expected volatility. High funding often coincides with high DVOL (leveraged longs drive both). A reading where only one is elevated is weaker evidence than a reading where both are.
# - **ETF flow + dry powder:** these are more orthogonal -- ETF flows measure *actual* institutional buying, dry powder measures *potential* future buying. They can diverge (outflows + high dry powder = rotation, not exit). These two carry the most independent information.
#
# The scenario weights below account for this structure: the primary driver of the probability split is the ETF flow + regime combination (the two most independent signals), with the correlated pairs providing confirmation rather than extra independent weight. The weights are regime-conditional: a bear regime shifts probability mass from bull continuation toward chop and flush, before any case-specific evidence is applied.

# %% [markdown]
# ### 3.1b Base-rate calibration for the scenario probabilities
#
# The Tetlock/Superforecasting framework (cited in Further Reading) recommends anchoring probability estimates to historical base rates before adjusting for case-specific evidence. We compute a regime-conditional base rate: of the weeks in BTC history that share the *current* regime type (bull or bear), how often did BTC continue higher, chop sideways, or flush lower over the following 13 weeks (one quarter)? The qualifying filter uses the current regime family ("bull" or "bear"), so the calibration matches the live signal dashboard rather than some other regime.

# %%
# --- Base-rate computation for scenario probability calibration ---------------
# The filter matches the CURRENT regime family (bull or bear) so that the
# base rate is always calibrated to the regime the dashboard is actually showing.

FORWARD_WEEKS = 13    # one quarter
FLUSH_THRESH  = -0.15  # >15% drawdown from entry = flush
BULL_THRESH   =  0.10  # >10% gain = bull continuation
# chop = everything in between

btc_weekly = btc["close"].resample("W-FRI").last().dropna()
fund_z_weekly = fund_z.resample("W-FRI").last().reindex(btc_weekly.index, method="ffill")
regime_weekly = btc_r["regime"].resample("W-FRI").last().reindex(btc_weekly.index, method="ffill")

# Determine the current regime family from the live signal dashboard
_current_regime_family = "bull" if "bull" in latest_regime else "bear"

results = {"bull": 0, "chop": 0, "flush": 0}
total = 0

for i in range(len(btc_weekly) - FORWARD_WEEKS):
    reg  = regime_weekly.iloc[i]
    fz   = fund_z_weekly.iloc[i]
    if _current_regime_family in str(reg) and not pd.isna(fz):
        entry = btc_weekly.iloc[i]
        fwd   = btc_weekly.iloc[i + FORWARD_WEEKS]
        ret   = (fwd - entry) / entry
        if ret >= BULL_THRESH:
            results["bull"] += 1
        elif ret <= FLUSH_THRESH:
            results["flush"] += 1
        else:
            results["chop"] += 1
        total += 1

_base_rate_label = f"{_current_regime_family.upper()} regime weeks"
print(f"=== BASE-RATE CALIBRATION ({_base_rate_label}) ===")
print(f"Current regime (live): {latest_regime}  |  Qualifying family: {_current_regime_family}")
print(f"Qualifying weeks: {total}")
if total > 0:
    br = {k: v / total for k, v in results.items()}
    for outcome, count in results.items():
        pct = count / total * 100
        print(f"  {outcome:5s}: {count:3d} / {total}  = {pct:.0f}%")
    print()
    # Analyst weights will be set below; print a forward reference note
    print("Analyst scenario weights (regime-conditional, set in Section 3.2 below).")
    print("Interpretation: if the historical base rate for 'bull continuation' in")
    print("this regime family differs materially from the analyst weight, the note")
    print("should explain the gap. In a bear regime the base rate for bull")
    print("continuation is structurally lower, so the analyst weight should reflect")
    print("that before adjusting for case-specific signals (ETF flows, MVRV zone).")
else:
    br = {"bull": 0.33, "chop": 0.34, "flush": 0.33}  # uninformative prior
    print("  No qualifying weeks in the dataset -- uninformative prior used.")
    print("  This is expected if the full history is short (<2 years).")

# %% [markdown]
# A three-line table showing what percentage of historically similar setups (same regime family as the live dashboard) resulted in continuation, chop, or a flush over the following quarter. Because the filter matches the current regime family, a bear-regime dashboard draws on bear-regime history, not bull history. The analyst scenario weights (set in 3.2) should be consistent with these frequencies; where they diverge materially, the note should explain why. "We assign only 20% to bull continuation in a bear regime because both ETF flows and MVRV-Z are negative" is a defensible argument grounded in the base rate.
#
# This is the core of the Superforecasting approach applied to crypto research: start with base rates, then update with current evidence. The base rate is not the answer; it is the starting point.

# %% [markdown]
# ### 3.2 Named scenarios and probability weights
#
# **Rules for assigning scenario probabilities:**
#
# 1. They must sum to 1.0 (or 100%). If they do not, you are either double-counting a path or hiding a possibility.
# 2. They must be assigned *before* stating the trigger rules. Deriving probabilities from your preferred trigger rules is circular.
# 3. They must name early signals observable *before* the scenario fully plays out. "BTC went up" is not an early signal; "ETF flows turn net positive for five consecutive days" is.
# 4. They should be updated on a stated cadence (weekly in a live research product). A scenario framework that is never updated is a static opinion, not a forecast.

# %%
# --- Scenario table as a DataFrame (regime-conditional) ----------------------
# Probability weights and narratives are derived from the LIVE regime signal.
# A bear/low_vol regime shifts probability mass away from bull continuation
# and toward chop and flush before any case-specific adjustments are applied.
# This prevents the teaching flaw of applying bull-calibrated weights to a
# bear-regime dashboard.
#
# Two probability sets are defined:
#   _BULL_PROBS  -- base weights when latest_regime contains "bull"
#   _BEAR_PROBS  -- base weights when latest_regime contains "bear"
# Each set is then adjusted for case-specific evidence (net-negative ETF 5-day
# flow, fear-zone MVRV-Z) before building the scenarios DataFrame.

_BULL_PROBS = {"bull_cont": 0.45, "chop": 0.35, "flush": 0.20}
_BEAR_PROBS = {"bull_cont": 0.20, "chop": 0.40, "flush": 0.40}

_is_bear = "bear" in latest_regime
_base_probs = _BEAR_PROBS if _is_bear else _BULL_PROBS

# Case-specific adjustment: if ETF 5-day flow is net negative AND MVRV-Z is in
# the fear zone (< 0), shift 5 pp from bull continuation to flush, reflecting
# the combined bearish signal. (Cap adjustments so probabilities stay in [0,1].)
_etf_negative  = latest_etf_5d < 0
_mvrv_fear     = (not np.isnan(latest_mvrv_z)) and latest_mvrv_z < 0
_double_bear   = _etf_negative and _mvrv_fear and _is_bear

_p_bull  = _base_probs["bull_cont"]
_p_chop  = _base_probs["chop"]
_p_flush = _base_probs["flush"]

if _double_bear:
    # Double-bear adjustment: ETF outflow + MVRV fear zone in bear regime
    _shift = 0.05
    _p_bull  = max(0.05, _p_bull  - _shift)
    _p_flush = min(0.90, _p_flush + _shift)

# Renormalise to exactly 1.0 (avoids floating-point drift)
_total = _p_bull + _p_chop + _p_flush
_p_bull, _p_chop, _p_flush = _p_bull/_total, _p_chop/_total, _p_flush/_total

# Print the weight-selection rationale so the learner sees the logic
print("=== SCENARIO WEIGHT SELECTION ===")
print(f"  Live regime          : {latest_regime}  ({'bear' if _is_bear else 'bull'} family)")
print(f"  ETF 5-day flow       : ${latest_etf_5d:+,.0f}M  ({'negative' if _etf_negative else 'positive'})")
_mvrv_z_str = f"{latest_mvrv_z:+.2f}" if not np.isnan(latest_mvrv_z) else "nan"
print(f"  MVRV-Z               : {_mvrv_z_str}  ({'fear zone' if _mvrv_fear else 'normal/elevated'})")
print(f"  Regime base weights  : bull={_base_probs['bull_cont']:.0%}  "
      f"chop={_base_probs['chop']:.0%}  flush={_base_probs['flush']:.0%}")
if _double_bear:
    print("  Double-bear adj.     : ETF outflow + MVRV fear zone -> +5 pp to flush, -5 pp from bull")
print(f"  Final weights        : bull={_p_bull:.0%}  chop={_p_chop:.0%}  flush={_p_flush:.0%}")
print()

# Build narratives that are coherent with the live regime
if _is_bear:
    _bull_cont_narrative = (
        "Price recovers from the current bear/low-vol regime as a macro catalyst "
        "(e.g. Fed pivot, ETF inflow surge) resets trend. EMA-50 crosses back "
        "above EMA-200, signalling a regime change to bull. On-chain supply "
        "firms up (MVRV-Z rises toward 0 and then into positive territory) and "
        "ETF flows turn consistently net positive."
    )
    _chop_narrative = (
        "BTC consolidates below the EMA-200 in a low-volatility range. ETF flows "
        "remain mixed and close to zero. MVRV-Z stays in the fear zone (below 0) "
        "but does not deteriorate further. The market is digesting the bear regime "
        "without a disorderly flush; the range resolves with the next macro catalyst."
    )
    _flush_narrative = (
        "The bear regime deepens. A macro shock or leveraged unwind triggers a "
        "sharp additional leg down, driving MVRV-Z further negative and generating "
        "a multi-day ETF outflow streak. Funding goes sharply negative as longs "
        "capitulate. The flush resets positioning and sets up the next "
        "accumulation phase near historical on-chain support (MVRV-Z < -1)."
    )
else:
    _bull_cont_narrative = (
        "The bull regime holds. ETF inflows resume and the BTC/USD range expands "
        "toward the 2025 ATH zone. On-chain supply remains constructive "
        "(MVRV-Z below 3). Funding stays moderate. Note: the current MVRV-Z "
        "reading is in the normal accumulation zone, consistent with this path."
    )
    _chop_narrative = (
        "Vol compresses after the recent move. BTC enters a multi-week range. "
        "ETF flows are mixed; funding is close to zero. On-chain HODL waves "
        "show mid-tenure holders not yet distributing. The range resolves "
        "with the next macro catalyst."
    )
    _flush_narrative = (
        "A macro shock or leveraged unwind triggers a sharp pullback, taking "
        "BTC to the 200-day EMA and flushing overleveraged longs. Funding goes "
        "sharply negative. ETF flows see a three-day outflow streak. The flush "
        "is sharp but short (two to three weeks) and sets up the next "
        "accumulation phase."
    )

_regime_label = "bear: recovery" if _is_bear else "bull: accumulation extension"

scenarios = pd.DataFrame([
    {
        "scenario": f"Continued {_regime_label}",
        "prob":     _p_bull,
        "narrative": _bull_cont_narrative,
        "early_signals": (
            "EMA-50 turns up vs EMA-200; ETF 5-day flow > +$300M; "
            "MVRV-Z rises above 0; DVOL term structure moves into contango."
            if _is_bear else
            "ETF 5-day flow > +$500M; funding z-score stays below +1.5; "
            "MVRV-Z in 1-3 range; DVOL term structure in contango."
        ),
        "trigger_rule": (
            "Re-enter longs if EMA-50 crosses above EMA-200 AND ETF 5-day "
            "flow > +$300M for two consecutive weeks."
            if _is_bear else
            "Add to risk if ETF 5-day flow > +$500M AND funding z-score < +1.5."
        ),
        "falsifier": (
            "MVRV-Z falls below -2.0 OR ETF weekly flow < -$500M for "
            "three consecutive weeks."
            if _is_bear else
            "MVRV-Z > 3.5 OR funding z-score > +2.0 for >5 days."
        ),
    },
    {
        "scenario": "Chop: range-bound consolidation",
        "prob":     _p_chop,
        "narrative": _chop_narrative,
        "early_signals": (
            "DVOL falls below 40%; funding z-score in [-0.5, +0.5]; "
            "ETF 5-day flow in [-$200M, +$200M]; 30d RV below 45%."
        ),
        "trigger_rule": (
            "Reduce directional risk; sell vol if DVOL/RV spread > 15 ppt."
        ),
        "falsifier": (
            "ETF 5-day flow > +$1B for five consecutive days OR BTC breaks "
            "above EMA-200 with volume confirmation."
            if _is_bear else
            "ETF 5-day flow > +$1B OR BTC breaks above prior ATH by >5%."
        ),
    },
    {
        "scenario": "Flush and reset",
        "prob":     _p_flush,
        "narrative": _flush_narrative,
        "early_signals": (
            "Funding z-score < -1.5; ETF weekly flow < -$1B; MVRV-Z < -2.0; "
            "DVOL term structure inverts (short-end IV > long-end)."
            if _is_bear else
            "Funding z-score > +2.0; ETF weekly flow < -$1B; MVRV-Z > 3.0; "
            "DVOL term structure inverts (short-end IV > long-end)."
        ),
        "trigger_rule": (
            "Cut remaining longs if ETF flow turns net negative for 3 "
            "consecutive days. Re-enter near MVRV-Z = -1."
            if _is_bear else
            "Exit longs if funding z-score > +2 AND ETF flow turns "
            "net negative for 3 consecutive days. Re-enter near 200d EMA."
        ),
        "falsifier": (
            "BTC holds above prior bear-regime low and ETF flows stabilise."
            if _is_bear else
            "BTC holds above 200d EMA and ETF flows remain net positive."
        ),
    },
])

print("=== SCENARIO FRAMEWORK ===")
for _, row in scenarios.iterrows():
    print(f"\n[{row['prob']:.0%}] {row['scenario']}")
    print(f"  Narrative: {textwrap.fill(row['narrative'], 72, subsequent_indent='             ')}")
    print(f"  Signals:   {textwrap.fill(row['early_signals'], 72, subsequent_indent='             ')}")
    print(f"  Trigger:   {textwrap.fill(row['trigger_rule'], 72, subsequent_indent='             ')}")
    print(f"  Falsifier: {textwrap.fill(row['falsifier'], 72, subsequent_indent='             ')}")

print(f"\nProbabilities sum: {scenarios['prob'].sum():.2f}")

# %%
# --- Gate check: probabilities sum to 1 --------------------------------------
assert abs(scenarios["prob"].sum() - 1.0) < 1e-9, \
    f"Scenario probabilities sum to {scenarios['prob'].sum():.4f}, not 1.0 -- GATE FAIL"
print("Gate pass: scenario probabilities sum to 1.00")

# %%
# --- Chart: scenario framework dashboard -------------------------------------
fig = plt.figure(figsize=(14, 9))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.4)

# Panel A: Signal spider / bar chart
ax_sig = fig.add_subplot(gs[0, :2])
signal_names = ["Regime\n(bull=+1,bear=-1)", "Funding z", "MVRV-Z",
                "ETF 5d flow\n(norm)", "Dry powder z"]
# Normalise each signal to [-1, +1]; guard against NaN propagation so a missing
# on-chain series does not produce a spurious score.
regime_score = 1.0 if "bull" in latest_regime else -1.0
funding_score = max(-1, min(1, -latest_funding_z / 2))  # negative: high funding = risk
if np.isnan(latest_mvrv_z):
    mvrv_z_score = 0.0   # treat missing as neutral rather than silently wrong
else:
    mvrv_z_score = max(-1, min(1, -(latest_mvrv_z - 1.5) / 2))   # positive below 1.5
etf_score = max(-1, min(1, latest_etf_5d / 1000))  # +$1B -> +1
dp_score = 0.0 if np.isnan(latest_dp_z) else max(-1, min(1, -latest_dp_z / 2))

scores = [regime_score, funding_score, mvrv_z_score, etf_score, dp_score]
colors = [PALETTE["green"] if s > 0.2 else
          PALETTE["amber"] if s > -0.2 else
          PALETTE["red"] for s in scores]
bars = ax_sig.barh(signal_names, scores, color=colors, alpha=0.8)
ax_sig.axvline(0, color=PALETTE["grey"], linewidth=1)
ax_sig.set_xlim(-1.2, 1.2)
ax_sig.set_xlabel("Bearish <-- 0 --> Bullish")
panel(ax_sig, "Signal dashboard (normalised scores)")

for bar, score in zip(bars, scores):
    ax_sig.text(score + 0.05 if score >= 0 else score - 0.05,
                bar.get_y() + bar.get_height() / 2,
                f"{score:+.2f}", va="center",
                ha="left" if score >= 0 else "right", fontsize=9)

# Panel B: Scenario probability pie
ax_pie = fig.add_subplot(gs[0, 2])
pie_colors = [PALETTE["green"], PALETTE["amber"], PALETTE["red"]]
wedges, texts, autotexts = ax_pie.pie(
    scenarios["prob"],
    labels=[s.split(":")[0] for s in scenarios["scenario"]],
    autopct="%1.0f%%",
    colors=pie_colors,
    startangle=90,
    textprops={"fontsize": 9},
)
for at in autotexts:
    at.set_fontsize(9)
    at.set_color("white")
    at.set_fontweight("bold")
panel(ax_pie, "Scenario weights")

# Panel C: BTC price with scenario bands
ax_px = fig.add_subplot(gs[1, :])
cutoff_365 = btc.index[-1] - pd.Timedelta(days=365)
recent_px = btc[btc.index >= cutoff_365]
ax_px.semilogy(recent_px.index, recent_px["close"],
               color=PALETTE["ink"], linewidth=1.4, label="BTC close")
ax_px.semilogy(recent_px.index, btc_r.loc[recent_px.index, "ema_slow"],
               color=PALETTE["amber"], linewidth=1.2, linestyle="--", label="EMA-200")
ax_px.semilogy(recent_px.index, btc_r.loc[recent_px.index, "ema_fast"],
               color=PALETTE["blue"], linewidth=1.2, linestyle="--", label="EMA-50")
# Mark the report date
report_dt = btc.index[-1]
ax_px.axvline(report_dt, color=PALETTE["teal"], linestyle=":", linewidth=1.5,
              label="Report date")
ax_px.legend(loc="upper left")
panel(ax_px, "BTC last 12 months with report date marker")
ax_px.set_xlabel("Date")

gtitle(fig, "S8: Scenario outlook -- signal dashboard, probability weights and price context")
save(fig, "24_scenario_outlook.png")
plt.show()

# %% [markdown]
# Three panels. The top-left is the normalised signal dashboard: each of the five quantitative signals from Sections 1-7 is mapped to a [-1, +1] scale so they share a common axis. Green bars point bullish, red point bearish. The top-right shows the probability distribution across the three named scenarios. The bottom panel puts the current price in context with its EMAs and marks the report date.
#
# **A critical gate before publishing.** Read each signal score aloud with its scenario weight. If the dashboard is mostly red but the "bull continuation" scenario has 70% probability, something is inconsistent: either the signals are mis-scaled, or the probabilities were set before the signals were checked. The gate rule: *no scenario weight is final until all signal scores are computed and reviewed*.
#
# > **Key takeaway.** The scenario framework is where quantitative signals meet human judgement. It does not eliminate judgement; it forces that judgement to be explicit, named, assigned a probability, and stated falsifiably. That is what makes research revisable rather than merely opinionated.

# %% [markdown]
# ---
#
# ## Part 3 (continued): Point-in-time discipline, gates and leakage
#
# ### 3.3 Look-ahead bias in multi-section reports
#
# **In a research report, look-ahead is not just about data. It is about narrative.**
#
# A futures backtest that uses tomorrow's close to size today's position has a simple, well-known form of look-ahead bias. A research report can introduce a subtler and more damaging form: narrative look-ahead, where the conclusion is written first and the supporting analysis is selected to confirm it. The report *looks* rigorous -- the charts are real data, the statistical tests pass -- but the selection itself is forward-looking, because only the signals that agreed with the pre-formed view made it into the final document.
#
# The production process in Section 1 (the master outline, the QA gates, the falsifier list) is built to prevent this. The outline names the falsifiers before the data is looked at; the gate check verifies the signals before the scenario probabilities are set; the methodology appendix documents which signals were computed and what they showed, not just the ones that agreed with the view.

# %%
# --- SYNTHETIC: timeline showing narrative look-ahead risk (illustrative) -----
rng_pit = np.random.default_rng(242)
n_periods = 40
dates_pit = pd.date_range("2025-01-01", periods=n_periods, freq="W")

# True signal (known ex post): uptrend with a mid-period drop
true_signal = np.concatenate([
    np.linspace(0.3, 0.8, 20) + rng_pit.normal(0, 0.1, 20),
    np.linspace(0.8, 0.2, 20) + rng_pit.normal(0, 0.1, 20)
])
# Point-in-time estimate (uses only data up to each date)
pit_estimate = pd.Series(true_signal, index=dates_pit).rolling(8).mean()

# Biased "cherry-picked" estimate: a researcher who only reported weeks > 0.5
cherry = np.where(true_signal > 0.5, true_signal, np.nan)

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")

axes[0].plot(dates_pit, true_signal, color=PALETTE["blue"], linewidth=1.2,
             label="True signal (known ex post)")
axes[0].plot(pit_estimate.index, pit_estimate, color=PALETTE["amber"],
             linewidth=1.5, linestyle="--", label="PIT estimate (rolling 8-week mean)")
axes[0].axhline(0.5, color=PALETTE["grey"], linestyle=":", linewidth=0.8)
axes[0].legend()
panel(axes[0], "Honest PIT estimate vs true signal (synthetic illustrative)")

axes[1].plot(dates_pit, cherry, color=PALETTE["green"], linewidth=0, marker="o",
             markersize=5, label="Cherry-picked subset (> 0.5 only)")
axes[1].plot(dates_pit, true_signal, color=PALETTE["blue"], linewidth=1.0,
             alpha=0.3, label="True signal (for reference)")
axes[1].axhline(0.5, color=PALETTE["grey"], linestyle=":", linewidth=0.8)
axes[1].legend()
panel(axes[1], "What a narrative look-ahead looks like: only the supportive periods shown")

gtitle(fig, "PIT discipline: honest rolling estimate vs narrative cherry-pick (synthetic, illustrative)")
save(fig, "24_pit_discipline.png")
plt.show()

# %% [markdown]
# The top panel shows honest point-in-time analysis: the rolling estimate lags the true signal and catches the early stages of the drop without the benefit of hindsight. The bottom panel shows narrative look-ahead: only the periods where the signal supported the pre-formed bullish view are shown. The bottom-panel report looks rigorous (real data, real numbers) but is misleading, because the selection was made with knowledge of the outcome.
#
# > **Key takeaway.** Point-in-time discipline in a research report means: (a) name the signals before looking at them; (b) report what they show, not what you wish they showed; and (c) if a signal contradicts the thesis, report that too, then either update the thesis or explain explicitly why you weight the contradictory signal lower.

# %% [markdown]
# ---
#
# ## Part 3 (continued): The methodology appendix
#
# ### 3.4 What belongs in the methodology appendix and why
#
# **The methodology appendix is the reproducibility certificate.**
#
# When an auditor examines a company's accounts, the accounts do not include the full derivation of every number -- but the working papers do, and any qualified reviewer can request them. The methodology appendix is the working paper attached to the research report. Its audience is a skilled reader who wants to replicate a result, check an assumption, or understand a limitation. It does not replace the main report; it makes the main report defensible.
#
# A complete methodology appendix for a crypto market research report covers:
#
# **Data sources and freshness,** so any reader can verify the numbers came from the right place at the right time. For every time series: the source, the timestamp of the last observation used, and where the raw data is stored. If a series was imputed or proxied, state that explicitly.
#
# **Technique choices,** so a skilled reader can judge whether alternatives would change the conclusion. Where there are material alternatives (MVRV could use circulating or "active" supply; the regime classifier could be rule-based or GMM), state which was chosen and why.
#
# **Signal computation,** so the formulas can be reproduced independently. For every derived signal (funding z-score, MVRV-Z, dry powder ratio), write out the formula, state the window lengths, and note any look-ahead risk.
#
# **Known limitations,** so the reader knows where the analysis is weakest: where a proxy stood in for the ideal measure, where the sample is short, where the fixture data may be stale.
#
# **What would change the view,** so the analysis is falsifiable. The falsifiers from the outline, repeated in full.

# %%
# --- Methodology appendix as a structured document (printed, not markdown) ---
appendix_sections = [
    ("A1", "Data sources and freshness", [
        "BTC/USDT daily OHLCV: Binance public klines API, paginated, cached to "
        "data/BTCUSDT_1d*.parquet. Data current to report date (see output above).",
        "Perpetual funding rate: Binance/Bybit 8h funding history, cached to "
        "data/05_btc_funding.parquet. Current to report date.",
        "Deribit DVOL index: Deribit daily IV index (BTC), cached to "
        "data/06_deribit_dvol.parquet. Current to report date.",
        "ETF flows: Farside.co.uk public daily flow tables, cached to "
        "data/09_etf_flows_fixture.parquet.  WARNING: fixture ends 2025-12-31; "
        "data is approximately 6 months stale relative to the June 2026 report date. "
        "A staleness warning is printed at load time.  Refresh before publishing.",
        "On-chain: CoinMetrics community metrics, cached to "
        "data/btc_onchain_coinmetrics.parquet.",
        "Stablecoin supply and TVL: DeFiLlama public API, cached to "
        "data/10_stablecoins_fixture.parquet and data/10_tvl_fixture.parquet.",
    ]),
    ("A2", "Technique choices", [
        "Regime classification: rule-based EMA crossover (EMA-50 vs EMA-200) x "
        "realised vol quantile (30d, terciles). Chosen over GMM for interpretability "
        "and stability; GMM approach is documented in Module 15.",
        "Funding z-score: 90-day rolling normalisation (window=270 observations at "
        "8h granularity, equivalent to one calendar quarter). Window chosen to capture "
        "a full quarter of context; robust to single-day spikes.",
        "MVRV-Z: (MVRV ratio - 365d rolling mean) / 365d rolling std. This is a "
        "rolling z-score of the MVRV ratio, NOT the canonical Glassnode MVRV-Z "
        "(which uses full-history std of market cap). The two formulas produce "
        "different scalings; thresholds are not directly comparable. The rolling "
        "approach is chosen here for within-cycle sensitivity; the limitation is "
        "documented in the equations section above.",
        "Microstructure proxies: daily OHLCV-based (volume z-score, intraday range "
        "z-score, VWAP deviation). These are acknowledged proxies for module-level L2 "
        "metrics; a live dashboard would use Module 3 order-book captures.",
        "Dry powder ratio: total stablecoin supply / BTC market cap proxy "
        "(close * 19.7M supply). BTC supply figure is approximate.",
    ]),
    ("A3", "Signal computation", [
        "Regime: EMA-50 > EMA-200 -> bull; realised vol tercile -> low/mid/high.",
        "Funding z-score: (fund_rate - rolling_mean(270obs)) / rolling_std(270obs), where 270 obs = 90 calendar days at 3 obs/day (8h granularity).",
        "MVRV-Z: (MVRV - rolling_mean(365d)) / rolling_std(365d).",
        "ETF streak: cumulative count of consecutive same-sign daily flows.",
        "Dry powder z: (stable/btc_mcap - rolling_mean(90d)) / rolling_std(90d).",
        "All signals are point-in-time: only data up to the computation date is used.",
    ]),
    ("A4", "Known limitations", [
        "Microstructure proxies (daily OHLCV) are inferior to live L2 captures. "
        "For a live product, replace with Module 3 OFI and depth metrics.",
        "MVRV uses the CoinMetrics 'current' MVRV (circulating supply); the "
        "'thermo' MVRV (only coins that have moved) is a stronger signal but "
        "not in the community tier.",
        "ETF flows from Farside are T+1 (published the following business day). "
        "The 5-day flow figure therefore lags actual flows by one day.",
        "Scenario probabilities are subjective and analyst-assigned. They are not "
        "derived from a calibrated model; they are a structured judgement.",
        "DeFiLlama TVL includes all chains; a chain-specific decomposition would "
        "give a sharper signal.",
    ]),
    ("A5", "Falsifiers", FALSIFIERS),
]

print("=" * 70)
print("METHODOLOGY APPENDIX")
print("=" * 70)
for code, heading, items in appendix_sections:
    print(f"\n{code}. {heading}")
    for item in items:
        for line in textwrap.wrap(item, 68):
            print(f"   {line}")

# %%
# --- Chart: signal timeline summary (gates visualised) -----------------------
# The final report chart: a heatmap-style summary of each signal at each week
# over the last quarter, showing the evolution of the dashboard.

cutoff_90d = btc.index[-1] - pd.Timedelta(days=90)
last_q = btc[btc.index >= cutoff_90d].copy()
last_q.index = pd.to_datetime(last_q.index, utc=True)

def rolling_score(series, window=5):
    """Map a series to [-1, +1] using percentile ranking over a rolling window."""
    out = []
    for i in range(len(series)):
        lo = max(0, i - window + 1)
        window_data = series.iloc[lo:i+1]
        pct = stats.percentileofscore(window_data, series.iloc[i]) / 100.0
        out.append(pct * 2 - 1)  # [0,1] -> [-1,+1]
    return pd.Series(out, index=series.index)


# Build weekly signal grid (resample to weekly for readability)
btc_r_q = btc_r.loc[last_q.index]
fund_z_q = fund_z.reindex(last_q.index, method="ffill").fillna(0)
dvol_q = dvol.reindex(last_q.index, method="ffill").fillna(dvol.mean())

# Compute signal values at each weekly point
sig_vol   = (btc_r_q["rv30"] * 100).resample("W").last()
sig_fund  = fund_z_q.resample("W").last()
sig_dvol  = dvol_q.resample("W").last()
sig_dp    = dp_z.reindex(last_q.index, method="ffill").fillna(0).resample("W").last()
sig_etf   = etf_daily.reindex(last_q.index, fill_value=0).resample("W").sum()

# Normalise each to [-1, +1]: regime is rule-based
def normalise_col(col, lo_pct=10, hi_pct=90, invert=False):
    lo = np.nanpercentile(col, lo_pct)
    hi = np.nanpercentile(col, hi_pct)
    denom = max(hi - lo, 1e-9)
    out = (col - lo) / denom * 2 - 1
    out = np.clip(out, -1, 1)
    return -out if invert else out

grid = pd.DataFrame({
    "30d RV (low is\ncalm)": normalise_col(sig_vol, invert=True),
    "Funding z (low\nis relaxed)": normalise_col(sig_fund, invert=True),
    "DVOL (low is\ncalm)": normalise_col(sig_dvol, invert=True),
    "Dry powder z\n(high is bullish)": normalise_col(sig_dp, invert=False),
    "ETF 5d flow\n(high is bullish)": normalise_col(sig_etf, invert=False),
}, index=sig_vol.index)

import matplotlib.colors as mcolors
cmap = mcolors.LinearSegmentedColormap.from_list(
    "bearish_bullish",
    [PALETTE["red"], "#f7f7f7", PALETTE["green"]])

fig, ax = plt.subplots(figsize=(13, 4))
im = ax.imshow(grid.T.values, aspect="auto", cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(grid)))
ax.set_xticklabels([d.strftime("%b %d") for d in grid.index], rotation=45, ha="right",
                   fontsize=8)
ax.set_yticks(range(len(grid.columns)))
ax.set_yticklabels(grid.columns, fontsize=9)

# Annotate each cell with the raw normalised score
for r in range(len(grid.columns)):
    for c in range(len(grid)):
        val = grid.iloc[c, r]
        ax.text(c, r, f"{val:+.2f}", ha="center", va="center",
                fontsize=7, color="white" if abs(val) > 0.5 else PALETTE["ink"])

plt.colorbar(im, ax=ax, shrink=0.7, label="Bearish -1 ← 0 → +1 Bullish")
titled(ax, "Signal heatmap: last quarter, weekly",
       "Red = bearish signal; green = bullish; values are percentile-normalised to [-1, +1].")
save(fig, "24_signal_heatmap.png")
plt.show()

# %% [markdown]
# A heatmap grid: time runs left to right (weekly buckets over the last quarter), and each row is one of the five quantitative signals. Green cells mean the signal is in a historically bullish zone at that date; red means bearish. Reading across a row shows how a single signal evolved over the quarter. Reading down a column at any date shows how the full signal dashboard looked that week.
#
# This chart is the summary gate: it makes inconsistencies visible. If most rows are red but the scenario table assigns 70% probability to the bull path, the analyst has to articulate why. No algorithm resolves this; that is the craft.
#
# > **What to look for.** Consistency across signals at the current date (right edge). A mostly green dashboard supports a constructive scenario weight. A dashboard with three red and two green calls for a mixed scenario distribution, or an explicit discussion of the contradictions in the narrative.

# %% [markdown]
# ---
#
# ## Part 3 (continued): Publication readiness
#
# ### 3.5 The editing pass: from notebook to research note
#
# **A notebook is evidence; a research note is argument. The editing pass converts one into the other.**
#
# Every section has now run with the gates on. The scenario framework is built from the signals. The methodology appendix is complete. The editing pass has three jobs:
#
# 1. **The single-page summary.** Write the core thesis in four sentences: the regime, the primary finding, the scenario distribution, and the falsifiers. This goes at the top of the published document. If you cannot write it in four sentences, the report is not yet clear enough to publish.
#
# 2. **The "so what" blocks.** Every section ends with a callout that answers a portfolio manager's implicit question: "so what should I do with this?" These blocks do not make trading recommendations; they translate the signal reading into its implication for position sizing, hedging, or watchlist priority.
#
# 3. **The chart audit.** Every chart must pass three tests before it enters the published document: (a) does it answer the section question? (b) can a reader extract the key number in under ten seconds? (c) is it a chart, or a table wearing a chart costume? If a two-column table conveys the information better, use the table.

# %%
# --- The four-sentence summary (print, not chart) ----------------------------
print("=" * 70)
print("FOUR-SENTENCE EXECUTIVE SUMMARY")
print("=" * 70)
_ema_direction = (
    "above its 200-day EMA" if "bull" in latest_regime else "below its 200-day EMA"
)
_mvrv_sentence = (
    "on-chain MVRV data is unavailable in this run (fixture missing or stale)."
    if np.isnan(latest_mvrv) else
    f"the on-chain supply structure shows MVRV at {latest_mvrv:.2f}, "
    + ("in the historical caution zone (z > 3.5 -- near prior cycle peaks)." if latest_mvrv_z > 3.5 else
       "elevated above the normal range (z 2 to 3.5 -- monitor for distribution)." if latest_mvrv_z > 2.0 else
       "in the normal accumulation range (z 0 to 2)." if latest_mvrv_z > 0 else
       "below its 1-year average (below-mean valuation zone -- see MVRV-Z dashboard).")
)
_scenario0_label = scenarios.loc[0, "scenario"].split(":")[0]
_scenario1_label = scenarios.loc[1, "scenario"].split(":")[0]
_scenario2_label = scenarios.loc[2, "scenario"].split(":")[0]

# Regime-conditional falsifier sentence
if _is_bear:
    _falsifier_sentence = (
        f"The falsifiers that would retire the '{_scenario0_label}' scenario are: "
        "MVRV-Z falling below -2.0, ETF weekly flow below -$500M for three "
        "consecutive weeks, or EMA-50 failing to recover above EMA-200 within "
        "two calendar months."
    )
    _positioning_sentence = (
        f"The primary near-term factor is the on-chain signal: MVRV-Z at "
        f"{_mvrv_z_str} is below its 1-year rolling mean, indicating below-average "
        "valuation relative to recent history -- historically this marks either a "
        "bottom-formation zone or the early stage of a deeper bear leg; the ETF flow "
        "direction over the next two weeks is the key discriminant."
    )
else:
    _falsifier_sentence = (
        f"The falsifiers that would retire the '{_scenario0_label}' scenario are: "
        "MVRV-Z above 3.5, funding z-score above +2.0 for more than five days, "
        "or ETF weekly flow below -$1B."
    )
    _positioning_sentence = (
        "The primary near-term constraint is the funding environment: the "
        f"perpetual funding z-score is {latest_funding_z:+.2f}, indicating that "
        "longs are not yet historically crowded but have moved away from the "
        "extreme fear zone, which reduces the contrarian upside from a "
        "positioning squeeze."
    )

summary = f"""
As at {REPORT_DATE}, BTC is in a {latest_regime} regime: {_ema_direction}
with {latest_rv30:.0f}% annualised 30-day realised volatility, and {_mvrv_sentence}

{_positioning_sentence}

The scenario distribution -- calibrated to the current {_current_regime_family}
regime -- assigns {scenarios.loc[0, 'prob']:.0%} probability to
{_scenario0_label.lower()}, {scenarios.loc[1, 'prob']:.0%} to range-bound
consolidation, and {scenarios.loc[2, 'prob']:.0%} to a flush and reset; the
primary trigger for reassigning probability mass toward the flush scenario is a
sustained ETF outflow streak (three or more consecutive days) coinciding with
further MVRV-Z deterioration.

This framework will be updated weekly on the stated cadence; {_falsifier_sentence}
"""
for line in summary.strip().split("\n"):
    print(textwrap.fill(line.strip(), 70) if line.strip() else "")


# %%
# --- Chart: the summary dashboard (the one chart that goes on the cover page) -

fig = plt.figure(figsize=(14, 8))
gs2 = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)

ax_price  = fig.add_subplot(gs2[0, :2])
ax_pie2   = fig.add_subplot(gs2[0, 2])
ax_fund   = fig.add_subplot(gs2[1, 0])
ax_etf2   = fig.add_subplot(gs2[1, 1])
ax_mvrv   = fig.add_subplot(gs2[1, 2])

# BTC last 12 months
cutoff_12m = btc.index[-1] - pd.Timedelta(days=365)
last12 = btc[btc.index >= cutoff_12m]
ax_price.semilogy(last12.index, last12["close"],
                  color=PALETTE["ink"], linewidth=1.5)
ema50_  = last12["close"].ewm(span=50, adjust=False).mean()
ema200_ = last12["close"].ewm(span=200, adjust=False).mean()
ax_price.semilogy(last12.index, ema50_, color=PALETTE["blue"], linewidth=1,
                  linestyle="--", label="EMA-50")
ax_price.semilogy(last12.index, ema200_, color=PALETTE["amber"], linewidth=1,
                  linestyle="--", label="EMA-200")
ax_price.axvline(last12.index[-1], color=PALETTE["teal"], linestyle=":",
                 linewidth=1.2, label="Report date")
ax_price.legend(loc="upper left", fontsize=8)
panel(ax_price, f"BTC/USDT -- last 12 months")

# Scenario pie
wedges2, _, autotexts2 = ax_pie2.pie(
    scenarios["prob"],
    labels=["Bull", "Chop", "Flush"],
    autopct="%1.0f%%",
    colors=[PALETTE["green"], PALETTE["amber"], PALETTE["red"]],
    startangle=90,
    textprops={"fontsize": 9},
)
for at in autotexts2:
    at.set_fontsize(9)
    at.set_color("white")
    at.set_fontweight("bold")
panel(ax_pie2, "Scenario weights")

# Funding z-score (last 180d)
fund_cut180 = fund_z.index[-1] - pd.Timedelta(days=180)
fund_last180 = fund_z[fund_z.index >= fund_cut180]
ax_fund.fill_between(fund_last180.index, fund_last180, 0,
                     where=(fund_last180 > 0), alpha=0.35, color=PALETTE["amber"])
ax_fund.fill_between(fund_last180.index, fund_last180, 0,
                     where=(fund_last180 < 0), alpha=0.35, color=PALETTE["teal"])
ax_fund.plot(fund_last180.index, fund_last180, color=PALETTE["ink"],
             linewidth=0.8)
ax_fund.axhline(1.5, color=PALETTE["red"], linestyle="--", linewidth=0.8)
ax_fund.axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(ax_fund, "Funding z-score (180d)")

# ETF cumulative last 180d
etf_cut180 = etf_cum.index[-1] - pd.Timedelta(days=180)
etf_last180 = etf_cum[etf_cum.index >= etf_cut180]
ax_etf2.fill_between(etf_last180.index, etf_last180 - etf_last180.iloc[0],
                     color=PALETTE["blue"], alpha=0.2)
ax_etf2.plot(etf_last180.index, etf_last180 - etf_last180.iloc[0],
             color=PALETTE["blue"], linewidth=1.2)
ax_etf2.axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(ax_etf2, "ETF cum. flow (180d, $M)")
ax_etf2.set_ylabel("$M")

# MVRV
if len(mvrv) > 30:
    mvrv_cut180 = mvrv.index[-1] - pd.Timedelta(days=180)
    mvrv_last180 = mvrv[mvrv.index >= mvrv_cut180]
    ax_mvrv.plot(mvrv_last180.index, mvrv_last180, color=PALETTE["teal"],
                 linewidth=1.2)
    ax_mvrv.axhline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
    ax_mvrv.axhline(3.7, color=PALETTE["amber"], linestyle="--", linewidth=0.8)
    panel(ax_mvrv, "MVRV ratio (180d)")
else:
    ax_mvrv.text(0.5, 0.5, "Insufficient data", transform=ax_mvrv.transAxes,
                 ha="center", va="center", color=PALETTE["grey"])
    panel(ax_mvrv, "MVRV ratio")

gtitle(fig, f"BTC Market State: {REPORT_DATE} -- Cover page dashboard")
save(fig, "24_cover_dashboard.png")
plt.show()

# %% [markdown]
# The cover page dashboard delivers the report's headline in one glance: BTC price with its trend context (top-left), the scenario probability distribution (top-right), and the three key gauges across the bottom row -- funding sentiment, institutional flows, and on-chain valuation. A reader who sees only this figure knows the trend, the relative probabilities, and the three signals that will change those probabilities.
#
# > **Key takeaway.** The cover dashboard is not a summary of the charts; it is a summary of the *argument*. Every element earns its place by answering a specific question. Elements that answer no question get cut in the editing pass.

# %% [markdown]
# ---
#
# ## Lessons from the build
#
# ### 3.6 The three most common failure modes
#
# **Lesson 24.1: A section without a written question becomes a data dump.** Write the master outline before opening the notebook. It catches two failure modes early: sections without answerable questions, and sections without data sources (which become opinions dressed as analysis). If you cannot fill in the "question" field, that section does not belong.
#
# **Lesson 24.2: Scenario probabilities not checked against the signal dashboard are not probabilities; they are wishes.** The production gate in Section 3.2 -- signal dashboard computed before scenario weights are assigned -- is the difference between a framework that does real work and one that is post-hoc rationalisation. The gate is cheap to run (one cell) and expensive to skip (the report loses its falsifiability).
#
# **Lesson 24.3: A research report that does not state its data sources and signal formulas cannot be replicated, and therefore cannot be challenged.** The methodology appendix is written for the skilled reader who wants to audit the work, not for the portfolio manager reading the four-sentence summary. Its existence is the signal that the analyst has nothing to hide.

# %%
# --- Final gate: verify all expected assets are present ----------------------
expected_assets = [
    "24_production_schedule.png",
    "24_regime_scatter.png",
    "24_btc_eth_relative.png",
    "24_regime_context.png",
    "24_micro_snapshot_synthetic.png",
    "24_micro_dashboard.png",
    "24_funding_analysis.png",
    "24_vrp_concept.png",
    "24_vol_surface.png",
    "24_onchain_mvrv.png",
    "24_mvrv_zone_map.png",
    "24_etf_flows.png",
    "24_dry_powder.png",
    "24_scenario_outlook.png",
    "24_pit_discipline.png",
    "24_signal_heatmap.png",
    "24_cover_dashboard.png",
]

print("=== ASSET GATE ===")
all_ok = True
for fname in expected_assets:
    fpath = ASSETS / fname
    if fpath.exists():
        size_kb = fpath.stat().st_size / 1024
        print(f"  [OK] {fname}  ({size_kb:.0f} kB)")
    else:
        print(f"  [MISSING] {fname}")
        all_ok = False

if all_ok:
    print(f"\nAll {len(expected_assets)} assets present. Module 24 build complete.")
else:
    print("\nSome assets are missing -- check cells above for errors.")

# %% [markdown]
# ---
#
# ## Further reading and resources
#
# These are the canonical references behind the techniques and disciplines covered in
# this module. Links checked June 2026; where no stable URL exists, the
# author/title/year/venue is given so the paper is uniquely findable.
#
# **Research communication and report structure**
#
# - Minto, B. (1987). *The Pyramid Principle: Logic in Writing and Thinking*.
#   Financial Times/Prentice Hall. The foundational text on structured analytical
#   writing; the "so what first" discipline comes directly from here.
# - Tufte, E. R. (2001). *The Visual Display of Quantitative Information*, 2nd edition.
#   Graphics Press. The definitive reference on data visualisation. Chapter 4
#   (data-ink ratio) and Chapter 5 (chartjunk) are directly relevant to the chart
#   audit in Section 3.5.
# - Cleveland, W. S. (1993). *Visualizing Data*. Hobart Press. More practical than
#   Tufte for quantitative researchers; the sections on banking and perceptual tasks
#   inform the house-style chart choices throughout this handbook.
#
# **Scenario frameworks and probability calibration**
#
# - Tetlock, P. E., and Gardner, D. (2015). *Superforecasting: The Art and Science of
#   Prediction*. Crown Publishers. The empirical basis for why explicit probability
#   assignments and stated falsifiers lead to better forecasting outcomes. Chapter 6
#   (the superforecaster's toolkit) maps directly to the scenario framework in
#   Section 3.2.
# - Kahneman, D. (2011). *Thinking, Fast and Slow*. Farrar, Straus and Giroux.
#   Chapters 19-22 cover planning fallacy and narrative bias, the two cognitive errors
#   the master outline and the methodology appendix are specifically designed to
#   prevent.
# - Murphy, A. H. (1973). A new vector partition of the probability score.
#   *Journal of Applied Meteorology*, 12(4), 595-600. The original decomposition of
#   the Brier score into resolution and reliability; the theoretical basis for why
#   calibration matters in scenario forecasting.
#
# **On-chain valuation**
#
# - Glassnode Insights (2021). *The MVRV-Z Score: Identifying Bitcoin Market Tops
#   and Bottoms*. Published at glassnode.com/blog. The applied write-up of the
#   metric used in Section 2.5; the threshold levels cited (0.0, 3.5, 7.0) are
#   from this article.
# - CoinMetrics (2020). *Realised Capitalisation*. Published at coinmetrics.io.
#   The original documentation of the realised cap calculation underpinning MVRV.
#
# **ETF flows and institutional demand**
#
# - Farside Investors (ongoing). Bitcoin ETF flow data, updated daily at
#   farside.co.uk/bitcoin-etf/flow-table. The primary free source for US spot BTC
#   ETF flow data.
# - BlackRock Investment Institute (2024). *Digital Assets Outlook*. The most widely
#   cited institutional framing of the create/redeem ETF flow mechanics in the BTC
#   context; search for the document on BlackRock.com.
#
# **Perpetual funding and derivatives**
#
# - Avellaneda, M., and Stoikov, S. (2008). High-frequency trading in a limit order
#   book. *Quantitative Finance*, 8(3), 217-224. The theoretical background for order
#   book mechanics that underpins funding-rate analysis.
# - Deribit Research (2021). *BTC DVOL: a new volatility index for BTC options*.
#   Published at deribit.com/insights. The methodology document for the Deribit DVOL
#   index used in Section 2.4.
#
# **Production research workflow**
#
# - Peng, R. D. (2011). Reproducible research in computational science. *Science*,
#   334(6060), 1226-1227. doi:10.1126/science.1213847. The concise case for
#   reproducibility discipline in any computational research context; the argument
#   applies directly to quantitative finance notebooks.
# - Gentleman, R., and Temple Lang, D. (2007). Statistical analyses and reproducible
#   research. *Journal of Computational and Graphical Statistics*, 16(1), 1-23.
#   doi:10.1198/106186007X178663. The original "literate programming meets statistics"
#   argument; the Jupyter notebook + module pattern in this handbook is a direct
#   descendant.
#
# **Companion portfolio repo and cross-references**
#
# - Modules 0-23 of this handbook: the sections feeding into Module 24. Each module's
#   "Further reading" section cites the papers specific to its techniques; they are
#   not repeated here.
# - `verdict-gate` (Mike Marshall, 2024): the depth companion AI research layer;
#   Module 22 is the handbook breadth version, `verdict-gate` is the depth version
#   with full gating and golden tests.
# - `pymc-predictive` (Mike Marshall, 2024): the depth companion Bayesian
#   hierarchical volatility model; Module 17 is the handbook breadth version.
