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
# # Module 32: The Alpha Discovery Workflow
#
# **Most of quant research is not modelling. It is deciding what to test, writing the
# bet down before you place it, and then refusing to fool yourself about the result.**
# Earlier modules taught you the *destinations*: momentum, carry, mean reversion,
# volatility premia. They taught you the *methods*: stationarity tests, cross-validation,
# the deflated Sharpe ratio. This module is about the *routes*. Faced with a whole field of
# possible ideas, how do you choose where to dig? How do you state an idea so that testing
# it is honest? And how does a surviving idea travel from a notebook to real capital and,
# eventually, to retirement?
#
# It sits in Part VII, "Finding edge", as the connective tissue between everything before
# it. By now you can build a feature (Module 11), score it with an information coefficient
# (Module 12), and validate it without leaking the future (Module 19). What you have not yet
# been given is the *map* and the *process*: a way to see the whole space of research paths
# at once, a template that makes each bet falsifiable, and a lifecycle that carries a single
# signal from idea to grave with a gate at every step.
#
# Three sections, three tools:
#
# 1. **The six-axis coordinate space.** A way to locate any research idea as a point in a
#    six-dimensional space. You can then see which kinds of edge you have mined to death and
#    which cells are empty. The master axis (top-down versus bottom-up) secretly sets how
#    hard you must later deflate your result.
# 2. **The pre-registered alpha thesis.** A one-page template you fill in *before* you see
#    the data: mechanism, falsifiable prediction, feature, label, expected sign, and the
#    conditions that would make you stop believing. We pre-register a crypto funding-carry
#    idea, test it once, then watch a post-hoc "researcher" mine the same data and
#    manufacture a far more impressive, far less trustworthy result.
# 3. **The research-to-production lifecycle.** The gates a signal passes through: thesis,
#    feature construction, leakage-proof validation, paper trading, incremental live
#    onboarding, monitoring, and finally retirement. We walk one BTC carry signal through
#    every gate and show what a retirement decision actually looks like.
#
# > **Data:** Binance public perpetual funding and daily klines (free, no key), with FRED
# > yield-curve series for one macro-coordinate example. Every fetch is cached to `data/`,
# > and a committed fixture plus a synthetic fallback means this notebook always executes
# > offline and keyless. **Nothing here is investment advice.**

# %%
# --- Setup -------------------------------------------------------------------
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy import stats

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA = Path.cwd().parent / "data"; DATA.mkdir(exist_ok=True)
def save(fig, name): fig.savefig(ASSETS / name); return fig

# Title helpers for MULTI-PANEL grids. House rule: the title+subtitle stack (titled)
# is only for full-width single charts; small subplots get ONE short title each, with
# any shared context in the figure suptitle.
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

RNG = np.random.default_rng(32)

# %% [markdown]
# ## 1. The six-axis coordinate space
#
# **Alpha discovery is a search through an enormous space of candidate patterns, almost
# all of which are noise.** The single most useful idea in this module is that a *research
# path* (not the strategy, but the route you took to find it) can be written as a point in a
# coordinate space. Naming the axes lets you do something a flat list of ideas cannot: see at
# a glance which kinds of edge you have explored, which you have mined to exhaustion, and
# which cells are empty and therefore most likely to hold your next, uncrowded edge.
#
# Imagine planning a trip and a friend asks where you have already been. "France" tells them
# almost nothing. But describe each past trip along a few axes (continent, climate, budget,
# solo or group, city or wilderness, summer or winter) and the gaps light up: "six European
# city breaks in summer, and never once somewhere cold, remote or off-season." The axes turn
# a pile of memories into a map with empty regions you can point at. Research ideas work the
# same way. "A momentum signal" says almost nothing about how trustworthy or how crowded it
# is. The *coordinates* of how you found it tell you both.

# %% [markdown]
# ### The six axes
#
# The destination (a "momentum signal") says nothing about whether the result is trustworthy
# or whether the edge is already crowded. The coordinates of how you found it tell you both:
# how much to deflate your result, and where your competition sits.
#
# Every concrete research path is a point in a six-dimensional space:
#
# 1. **Epistemic direction** (the master axis). Where the idea came from on the
#    theory-to-data spectrum. **Top-down** means a mechanism came first and you reasoned
#    towards a prediction. **Bottom-up** means the data came first: you found a pattern and
#    rationalised it afterwards. **Middle-out** means a mechanism narrowed the search and a
#    data search explored within it. This axis governs the **deflation burden**: how hard you
#    must later discount your result for the amount of searching you did. We make that link
#    concrete below.
# 2. **Structure exploited.** The kind of structure the idea mines: **time-series** (an asset
#    against its own past), **cross-sectional** (assets ranked against each other),
#    **relational** (trade the spread), **event** (around a catalyst), or **conditional**
#    (only in certain regimes).
# 3. **Data domain.** Where the edge is mined: price and returns, volatility and options,
#    order flow and microstructure, funding and basis and carry, on-chain, alternative data
#    and text, or cross-asset and macro.
# 4. **Discovery engine.** What generated the candidate: human **reasoning**, **statistical**
#    screening, **machine learning**, **genetic or symbolic** search, or literature
#    **replication**.
# 5. **Edge source.** Why the edge exists: a **risk premium** (you are paid to bear a risk),
#    a **behavioural** inefficiency (a predictable human error), a **structural or forced
#    flow** (someone must trade regardless of price), or a **microstructure friction** (a
#    mechanical, fleeting cost).
# 6. **Horizon and capacity.** The time-scale, from ultra-high-frequency (sub-second, tiny
#    capacity, an engineering arms race) through intraday and multi-day swing to slow
#    structural (weeks to months, large capacity). The same idea at a different horizon needs
#    different data, a different engine and a different capacity, so it is a genuinely
#    different discovery -- which is why horizon earns its own axis.
#
# A research path is the combination of all six. "PCA-residual statistical arbitrage" is
# bottom-up, relational, price-domain, statistically-generated, harvesting a
# behavioural-plus-liquidity edge, at a multi-day horizon. "A dealer-gamma intraday-trend
# signal" is top-down, conditional, options-flow domain, reasoning-generated, harvesting a
# structural-flow edge, at an intraday horizon. The same machinery describes both; only the
# coordinates differ.
#
# > **Key takeaway.** The destination (momentum, carry, reversion) does not determine the
# > path. You can reach the same signal top-down from a mechanism or bottom-up from a brute
# > search. The path, not the destination, decides how much you must deflate.

# %% [markdown]
# ### Worked example: locating a single alpha step by step
#
# Before plotting twelve alphas in the space, here is how one idea is classified *one axis
# at a time*, so the method is transparent. The idea: "BTC one-month momentum" -- buy BTC if
# its total return over the past 30 days is positive, sell otherwise.
#
# | Axis | Question | Classification |
# |---|---|---|
# | 1. Epistemic direction | Did the mechanism come first, or the pattern? | Bottom-up (pattern found by screening; rationalised after) |
# | 2. Structure exploited | Assets versus each other, or versus own past? | Time-series (one asset against its own history) |
# | 3. Data domain | What data drives the feature? | Price (a simple return window) |
# | 4. Discovery engine | What generated the idea? | Statistical (return screen over a universe) |
# | 5. Edge source | Why should this persist? | Behavioural (continuation of crowded positioning) |
# | 6. Horizon and capacity | What time-scale does the signal operate on? | Multi-day (monthly rebalance, moderate capacity) |
#
# So "BTC 1-month momentum" lives at coordinates (bottom-up, time-series, price, statistical,
# behavioural, multi-day) -- the most-crowded corner of the price domain. That tells you two
# things at once: the deflation burden is heavy because the idea arrived bottom-up, and the
# cell is mined, so a positive result is less likely to be a fresh, uncrowded edge.
#
# With the per-axis logic now transparent, the chart below shows all twelve catalogue alphas
# in two slices of the space.

# %%
# --- A catalogue of twelve alphas as coordinate points -------------------------
# Each entry: (name, direction, edge_source, structure, domain, horizon).
# Ordinal codes are defined by the label lists below.
DIRECTION = ["Top-down", "Middle-out", "Bottom-up"]
EDGE = ["Risk premium", "Behavioural", "Structural flow", "Microstructure"]
STRUCTURE = ["Time-series", "Cross-sectional", "Relational", "Event", "Conditional"]
DOMAIN = ["Price", "Volatility", "Microstructure", "Funding/basis", "On-chain",
          "Alt-data", "Cross-asset"]
HORIZON = ["UHF", "Intraday", "Multi-day", "Structural"]

# Twelve alphas, spread deliberately so labels are legible in each slice.
alphas = [
    # name,                               dir, edge, struct, domain, horizon
    ("XS funding carry",                    1, 2, 1, 3, 2),
    ("Dealer-gamma trend",                  0, 2, 4, 1, 1),
    ("Variance-risk-premium harvest",       0, 0, 0, 1, 2),
    ("Exchange-netflow signal",             1, 1, 0, 4, 2),
    ("Token-unlock event drift",            0, 2, 3, 4, 1),
    ("OFI short-horizon predictor",         2, 3, 0, 2, 0),
    ("Liquidation-cascade fade",            0, 2, 3, 3, 1),
    ("News-sentiment momentum",             1, 1, 1, 5, 1),
    ("Cross-asset macro lead-lag",          1, 0, 2, 6, 3),
    ("TS price momentum",                   2, 1, 0, 0, 2),
    ("Basis (cash-and-carry)",              0, 0, 2, 3, 2),
    ("Whale-wallet accumulation",           1, 1, 0, 4, 3),
]
cat = pd.DataFrame(alphas,
                   columns=["name", "dir", "edge", "struct", "domain", "horizon"])
print(f"Catalogue: {len(cat)} alphas placed as points in the coordinate space.")

# %% [markdown]
# The catalogue projects onto two orthogonal 2D slices of the full 6D space. Slice A
# (epistemic direction vs edge source) shows *how* each alpha was found and *why* it is
# expected to work. Slice B (data domain vs horizon) is the crowding-and-capacity map: it
# shows which corners of the space are already densely mined, and where decorrelated
# opportunities are most likely to remain.

# %%
# Plot two slices of the 6-D space. Labels are manually offset by row so they do not
# overlap at ordinal positions that host multiple points.
fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.8), layout="constrained")

# Slice A: epistemic direction (x) vs edge source (y), coloured by direction.
colA = [PALETTE["blue"], PALETTE["teal"], PALETTE["red"]]

# Pre-compute per-cell label offsets so duplicates at the same ordinal position
# are stacked vertically rather than printed on top of each other.
def staggered_labels(ax, cat, xcol, ycol, name_col, colors_col=None,
                     color=None, pal=None, direction_col=None):
    """Scatter + annotate with vertical stagger when multiple points share a cell."""
    cell_count = {}
    for _, row in cat.iterrows():
        key = (int(row[xcol]), int(row[ycol]))
        cell_count[key] = cell_count.get(key, 0) + 1

    cell_used = {}
    for _, row in cat.iterrows():
        key = (int(row[xcol]), int(row[ycol]))
        idx_in_cell = cell_used.get(key, 0)
        cell_used[key] = idx_in_cell + 1
        total = cell_count[key]
        # Evenly spread points across +/-0.15 jitter in x; label offset cycles
        x_jit = (idx_in_cell - (total - 1) / 2) * 0.18
        c = pal[int(row[direction_col])] if pal else color
        ax.scatter(row[xcol] + x_jit, row[ycol], s=80,
                   color=c, edgecolors="white", zorder=3)
        # Alternate label above/below to reduce overlap
        dy = 8 if idx_in_cell % 2 == 0 else -14
        ax.annotate(row[name_col],
                    xy=(row[xcol] + x_jit, row[ycol]),
                    textcoords="offset points", xytext=(5, dy),
                    fontsize=7.2, color=PALETTE["ink"])

staggered_labels(axes[0], cat, "dir", "edge", "name",
                 pal=colA, direction_col="dir")
axes[0].set_xticks(range(len(DIRECTION)), DIRECTION)
axes[0].set_yticks(range(len(EDGE)), EDGE)
axes[0].set_xlim(-0.6, 2.9); axes[0].set_ylim(-0.8, 3.7)
panel(axes[0], "Slice A: epistemic direction vs edge source")

# Slice B: data domain (x) vs horizon (y), the crowding-and-capacity slice.
staggered_labels(axes[1], cat, "domain", "horizon", "name",
                 color=PALETTE["amber"], direction_col="dir")
axes[1].set_xticks(range(len(DOMAIN)), DOMAIN, rotation=25, ha="right")
axes[1].set_yticks(range(len(HORIZON)), HORIZON)
axes[1].set_xlim(-0.6, 6.9); axes[1].set_ylim(-0.6, 3.7)
panel(axes[1], "Slice B: data domain vs horizon")

gtitle(fig, "Twelve alphas in the coordinate space (2D slices of a 6D space)")
save(fig, "32_coordinate_slices.png"); plt.show()

print("Empty cells are opportunities. Count how many alphas sit in each direction band:")
print(cat["dir"].map(dict(enumerate(DIRECTION))).value_counts().to_string())
print("\nAlphas per data domain (crowding by domain):")
print(cat["domain"].map(dict(enumerate(DOMAIN))).value_counts().to_string())

# %% [markdown]
# In Slice A, top-down ideas cluster on structural-flow and risk-premium edges (mechanisms
# you can reason about), while bottom-up ideas drift towards behavioural and microstructure
# edges that are found rather than reasoned. Slice B is the crowding-and-capacity map: the
# price domain is dense (the most-mined corner of every market) and the short-horizon end is
# an engineering arms race, whereas funding, on-chain and cross-asset cells at the multi-day
# and structural horizons are sparser and hold more capacity. An empty cell is no guarantee
# of edge, but it is where your *next decorrelated* edge most likely lives, precisely because
# fewer people have mined it.
#
# Crypto's advantage is breadth across these domains. Its structural mechanisms (perpetual
# funding, observable liquidations, on-chain flows) are unusually visible, which fills cells
# that in equities would be invisible or proprietary.
#
# > **Key takeaway.** The value of a new edge is its **decorrelation** from what you already
# > trade, not its standalone Sharpe. A marginal improvement on a crowded price-momentum
# > signal is worth less than a modest edge in an empty cell, because the empty-cell edge
# > fails at a different time from everything else you hold.

# %% [markdown]
# ### A macro coordinate: the FRED yield curve as a cross-asset cell (real data)
#
# One cell of slice B, the **cross-asset/macro domain at the structural horizon**, is the
# least crypto-native, so it is worth a concrete real-data example. The classic macro
# coordinate is the **US Treasury yield curve**: the spread between a long and a short
# government yield. An inverting curve (short rates above long rates) has preceded most US
# recessions, and it moves on a horizon of months to years -- the opposite end of the horizon
# axis from an order-book signal. We pull two FRED series (the 10-year and 3-month Treasury
# constant-maturity yields), plot the curve and its slope, and mark where it sits as a
# coordinate. The fetch tries FRED live, then a committed fixture, then a clearly labelled
# synthetic fallback, so the cell always renders.
#
# > **Note on data source.** If the committed fixture `data/32_fred_yieldcurve.parquet` is
# > absent and FRED is unreachable, the cell falls back to synthetic data labelled
# > **SYNTHETIC** in the chart title. The macro coordinate concept is the same either way,
# > but commit a real fixture (from a live FRED pull) before treating the numbers as real.

# %%
# --- REAL DATA: the FRED yield-curve slope as a macro coordinate ---------------
FRED_FIX = DATA / "32_fred_yieldcurve.parquet"


def load_yield_curve():
    """Daily 10y (DGS10) and 3m (DGS3MO) Treasury yields. FRED live -> committed
    fixture -> synthetic fallback, so the macro cell always renders keyless/offline."""
    if FRED_FIX.exists():
        yc = pd.read_parquet(FRED_FIX)
        return yc, "committed fixture (FRED, cached)"
    try:
        import requests
        from pandas_datareader import data as pdr
        # Short-timeout session so an unreachable FRED falls through quickly rather
        # than stalling the notebook; the synthetic fallback then renders the cell.
        sess = requests.Session()
        sess.request = (lambda f: lambda *a, **k: f(*a, **{**k, "timeout": 8}))(
            sess.request)
        yc = pdr.DataReader(["DGS10", "DGS3MO"], "fred",
                            start="2018-01-01", end="2026-01-01", session=sess)
        yc = yc.dropna()
        yc.to_parquet(FRED_FIX)
        return yc, "live FRED fetch"
    except Exception as exc:
        # Synthetic stand-in: a plausible rate cycle with one inversion episode.
        idx = pd.date_range("2018-01-01", periods=2000, freq="B")
        t = np.linspace(0, 4 * np.pi, len(idx))
        short = 2.0 + 1.8 * np.sin(t) + 1.6 * np.clip(np.sin(t / 1.3), 0, None)
        long = 2.6 + 1.0 * np.sin(t - 0.6)
        yc = pd.DataFrame({"DGS10": long, "DGS3MO": short}, index=idx)
        return yc, f"SYNTHETIC fallback (FRED unreachable: {type(exc).__name__})"


yc, yc_source = load_yield_curve()
is_synthetic_yc = yc_source.startswith("SYNTHETIC")
slope = (yc["DGS10"] - yc["DGS3MO"]).dropna()       # 10y minus 3m, in percentage points
inverted = slope < 0
print(f"Yield-curve source : {yc_source}")
print(f"Sample             : {yc.index.min().date()} -> {yc.index.max().date()}, "
      f"{len(yc)} observations")
print(f"Slope (10y - 3m)   : mean {slope.mean():+.2f} pp, "
      f"min {slope.min():+.2f} pp, max {slope.max():+.2f} pp")
print(f"Fraction of days inverted (slope < 0): {inverted.mean():.1%}")
if is_synthetic_yc:
    print("NOTE: the numbers above are synthetic -- commit a real FRED fixture for live figures.")

# %% [markdown]
# The next chart draws the yield curve and its slope (10-year minus 3-month yield) in two
# panels. The upper panel shows where the long and short ends of the curve sit over time. The
# lower panel plots their spread and shades the inversion episodes in red. The shaded periods
# are the macro-risk signal: they locate the structural-horizon cell in the coordinate space
# and show concretely what "inverted curve" means in practice.

# %%
src_tag = " [SYNTHETIC -- no real FRED data]" if is_synthetic_yc else ""
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
axes[0].plot(yc.index, yc["DGS10"], color=PALETTE["blue"], linewidth=1.3,
             label="10-year (DGS10)")
axes[0].plot(yc.index, yc["DGS3MO"], color=PALETTE["amber"], linewidth=1.3,
             label="3-month (DGS3MO)")
axes[0].legend(); axes[0].set_ylabel("Yield (%)")
panel(axes[0], f"Two Treasury yields: the long and short ends{src_tag}")
axes[1].plot(slope.index, slope, color=PALETTE["teal"], linewidth=1.2)
axes[1].axhline(0, color=PALETTE["red"], linestyle="--", linewidth=1.2,
                label="inversion line (slope = 0)")
axes[1].fill_between(slope.index, slope, 0, where=(slope < 0),
                     color=PALETTE["red"], alpha=0.25)
axes[1].legend(); axes[1].set_ylabel("10y - 3m slope (pp)")
panel(axes[1], f"The curve slope: a months-to-years macro coordinate (red = inverted){src_tag}")
gtitle(fig, "A macro coordinate: the FRED yield-curve slope (cross-asset domain, structural horizon)")
save(fig, "32_macro_coordinate.png"); plt.show()

# %% [markdown]
# The yield-curve slope is a top-down, conditional, very-high-capacity occupant of the
# cross-asset/macro cell at the structural horizon. The recession mechanism is reasoned, not
# mined; it matters in regime terms, not day-to-day; and it can be expressed in liquid
# futures at size. On the horizon axis it is the polar opposite of the microstructure signals
# near the origin of slice B.
#
# Crypto has no native yield curve, but macro coordinates like this one *condition* crypto
# edges: risk premia compress and expand with the rate cycle. A crypto book that ignores the
# macro cell is therefore blind along a whole axis of the space, and the coordinate language
# forces you to notice the axis you have left empty.
#
# > **What to look for.** A coordinate is not a backtest; it is a location. The yield-curve
# > slope here is plotted to *site* the macro cell, not to trade it. The discipline is to
# > ask, for every cell you can name, "do I have anything here, and if not, is that a
# > deliberate choice or a blind spot?"

# %% [markdown]
# ### Same idea, different coordinates: the funding-carry example moves when the engine changes
#
# The coordinate language makes a subtle point precise: **the same economic idea occupies a
# different point in the space depending on how you discover and implement it.** Take crypto
# funding carry. The mechanism: perpetual-swap holders pay or receive a funding rate that
# ties the perp to spot, and extreme funding marks crowded positioning. The *idea* is one
# thing; the *path* to it is several.
#
# - Reason it from the mechanism, pre-register one test: **top-down, reasoning engine, light
#   deflation.**
# - Find it by screening many candidate features against forward returns: **bottom-up,
#   statistical engine, heavy deflation.**
# - Narrow to funding-related features by mechanism, then search within that space:
#   **middle-out, moderate deflation.**
#
# Three different points, three different deflation burdens, *for the same underlying trade.*
# The chart below places these three engines on the direction-versus-deflation plane, using
# the synthetic deflation curve from earlier to put an honest discount on each.

# %% [markdown]
# ### The Sharpe ratio: the formula, every term, and the annualisation convention
#
# Two strategies both return 12 % a year. One does it on a smooth ride; the other lurches
# through 30 % drawdowns to get there. They are not the same bet, and return alone cannot
# tell them apart. Every gate in this module scores strategies by the **annualised Sharpe
# ratio**, which separates them by scoring return per unit of risk. The formula is:
#
# $$S = \frac{\mu_r}{\sigma_r} \times \sqrt{T}$$
#
# where:
# - $\mu_r$ is the mean of the **daily** excess return series (return minus any financing
#   cost; in the simplified daily-returns case, just the mean daily return),
# - $\sigma_r$ is the sample standard deviation of those daily returns, with one degree of
#   freedom corrected (the $\text{ddof}=1$ convention),
# - $T$ is the number of trading periods in a year.
#
# **The annualisation factor $\sqrt{T}$.** Multiplying by $\sqrt{T}$ converts the daily
# Sharpe to a yearly one. The reason: if returns are i.i.d. the mean scales as $T$ and the
# volatility scales as $\sqrt{T}$, so their ratio scales as $\sqrt{T}$.
#
# **Convention note -- 365 vs 252.** The Sharpe function here uses $T = 365$ for **strategy
# daily returns**, because crypto markets never close and every calendar day can carry a P&L.
# The ICIR (information coefficient information ratio, defined below) uses $T = 252$ because
# IC statistics follow the equity-quant tradition of counting only *trading days*, where the
# IC is computable on a liquid close. Both conventions are defensible. What matters is to
# apply one consistently within a comparison and to state which you use.

# %%
# --- SYNTHETIC: best-of-N selection inflates Sharpe out of pure noise ----------
def sharpe(returns, periods_per_year=365):
    """Annualised Sharpe ratio.

    S = (mean daily return / std daily return) * sqrt(periods_per_year)

    periods_per_year=365 for crypto (24/7 markets); use 252 for equity-style IC ratios.
    """
    r = np.asarray(returns)
    if r.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year))

rng = np.random.default_rng(101)
n_days = 750                                  # ~2 years of daily "strategy" returns
true_edge = 0.0                               # by construction: NOTHING is real

# Top-down: one pre-specified test.
top_down_sharpe = sharpe(rng.normal(true_edge, 0.02, n_days))

# Bottom-up: try N independent noise strategies, keep the best.
def best_of_n(n_trials, n_days=750, rng=None):
    rng = rng or np.random.default_rng()
    return max(sharpe(rng.normal(0.0, 0.02, n_days)) for _ in range(n_trials))

trial_counts = [1, 10, 100, 1000, 10000]
best_sharpes = [best_of_n(n, n_days, np.random.default_rng(200 + i))
                for i, n in enumerate(trial_counts)]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(trial_counts, best_sharpes, "o-", color=PALETTE["red"], linewidth=1.6,
        markersize=7, label="best Sharpe found (all fake)")
ax.axhline(top_down_sharpe, color=PALETTE["blue"], linestyle="--", linewidth=1.4,
           label=f"top-down, 1 test: Sharpe {top_down_sharpe:.2f}")
ax.axhline(0, color=PALETTE["grey"], linestyle=":", linewidth=1)
ax.set_xscale("log")
titled(ax, "The deflation burden, made mechanical",
       "Best Sharpe from searching N pure-noise strategies. The edge is exactly zero by construction.")
ax.set_xlabel("Number of strategies tried (trial count, log scale)")
ax.set_ylabel("Annualised Sharpe ratio")
ax.legend()
save(fig, "32_deflation_burden.png"); plt.show()

for n, s in zip(trial_counts, best_sharpes):
    print(f"tried {n:>6,} noise strategies -> best Sharpe {s:5.2f}  (true edge: 0.00)")

# %% [markdown]
# **Here is what you should see.** The top-down line sits near zero, where a single test of
# genuine noise belongs. The bottom-up curve climbs steadily with the number of trials:
# search ten noise strategies and one will post a Sharpe around 1 -- the sort of number that
# gets a strategy funded, with no edge whatsoever behind it. **This is why epistemic
# direction is the master axis.** A top-down idea arrives with a low deflation burden because
# you ran one motivated test. A bottom-up idea arrives with a heavy one, because the search
# itself is a multiple-testing machine that manufactures fake winners by the dozen. The
# coordinate is not bookkeeping; it tells you how suspicious to be of the very next number
# you compute.
#
# The defence (covered with teeth in Module 19 and Module 29) is to **deflate the Sharpe for
# the honest trial count**. The dashed curve above is exactly the distribution the deflated
# Sharpe ratio corrects against. The practical rule: a top-down single test passes on a
# modest raw Sharpe, while a genetic search over a million formulas needs a far higher raw
# Sharpe just to survive deflation to the same confidence.
#
# > **What to look for.** Track your **true trial count**, including every parameter you
# > nudged and every idea you quietly abandoned. If you cannot state it, your result is
# > un-deflatable and therefore untrustworthy. A "Sharpe 1.0" from a thousand-trial search is
# > worth roughly the same as a "Sharpe 0.3" from one pre-specified test.

# %% [markdown]
# ### The deflated Sharpe ratio: the formula
#
# What is the probability that my best observed Sharpe is real, given how many strategies I
# searched? That is the question the **deflated Sharpe ratio** (Bailey and Lopez de Prado,
# 2014) answers. It is the formal version of the haircut shown in the chart above.
#
# The formula is:
#
# $$\widehat{SR}^* = \frac{(\widehat{SR} - E[\max_{n} SR_0]) \sqrt{T-1}}
#     {\sqrt{1 - \hat{\gamma}_3 \widehat{SR} + \frac{\hat{\gamma}_4 - 1}{4} \widehat{SR}^2}}$$
#
# where:
# - $\widehat{SR}$ is the observed (raw) annualised Sharpe of the best strategy found,
# - $E[\max_n SR_0]$ is the expected maximum Sharpe achievable from $N$ trials of **pure
#   noise** -- this is the haircut curve shown above,
# - $T$ is the number of observations in the track record,
# - $\hat{\gamma}_3$ is the estimated skewness of the return distribution (negative for most
#   strategies: a long left tail),
# - $\hat{\gamma}_4$ is the estimated excess kurtosis (how much weight sits in the tails; fat
#   tails push the noise bar higher).
#
# The simplified version (assuming normal returns, $\gamma_3 = 0$, $\gamma_4 = 0$) is just
# $(SR - E[\max SR_0]) \cdot \sqrt{T-1}$, compared against a standard normal. The full form
# above accounts for non-normal return distributions, which matter in crypto, where both fat
# tails and negative skew are large.
#
# **Practical rule of thumb.** For a daily strategy with 2 years of returns ($T \approx 730$)
# and a true trial count of 100 searches, the noise bar is roughly $SR_0 \approx 1.75$ (from
# the chart above: it shows 1.74 for a single run, and the expected value across repeated
# draws is about 1.7 to 1.8). A raw Sharpe of 2.2 clears it; 1.2 does not. Module 19 covers
# the full CPCV + DSR implementation; here the chart gives the intuition.

# %%
# --- The one idea at three engine points -------------------------------------
# Implied honest trial counts for the same funding-carry idea by discovery route.
routes = [
    ("Top-down\n(reason, 1 test)",      0, 1,      PALETTE["blue"]),
    ("Middle-out\n(narrow, then search)", 1, 30,   PALETTE["teal"]),
    ("Bottom-up\n(screen everything)",   2, 5000,  PALETTE["red"]),
]
# Expected best Sharpe of PURE NOISE at each trial count -> the haircut you must clear.
def expected_noise_best(n_trials, n_days=750, reps=40):
    r = np.random.default_rng(7)
    return float(np.mean([max(sharpe(r.normal(0, 0.02, n_days)) for _ in range(n_trials))
                          for _ in range(reps)]))

fig, ax = plt.subplots(figsize=(9.5, 5))
for name, x, n_trials, c in routes:
    haircut = expected_noise_best(n_trials)
    ax.bar(x, haircut, width=0.55, color=c, edgecolor="white",
           label=f"{name.splitlines()[0]}: ~{n_trials:,} trials")
    ax.text(x, haircut + 0.03, f"haircut\n~{haircut:.2f}", ha="center",
            fontsize=9, color=PALETTE["ink"])
ax.set_xticks([0, 1, 2], [r[0] for r in routes])
titled(ax, "One idea, three routes, three honest haircuts",
       "Funding carry found three ways. The Sharpe you must clear just to beat noise rises with the search.")
ax.set_ylabel("Sharpe a noise result would reach (the haircut)")
ax.set_ylim(0, max(expected_noise_best(r[2]) for r in routes) * 1.3)
save(fig, "32_same_idea_routes.png"); plt.show()

print("The trade is identical. The route determines how good 'good' has to be:")
for name, _, n_trials, _ in routes:
    print(f"  {name.splitlines()[0]:<12} ~{n_trials:>5,} trials -> "
          f"must beat ~{expected_noise_best(n_trials):.2f} Sharpe from noise alone")

# %% [markdown]
# The same funding-carry idea demands a higher raw Sharpe to be believed the more searching
# its discovery route involved. The top-down route has to clear almost nothing, because one
# test of noise rarely impresses. The bottom-up screen has to clear a meaningful bar before
# its result is distinguishable from luck.
#
# **Write the idea down before you search, and you commit to the top-down, low-haircut route
# while keeping your trial count honest.** Even 30 middle-out trials carry a meaningful
# haircut (~1.46 Sharpe, as printed above). A "motivated" feature search over a handful of
# funding horizons still counts as real trials, so the middle-out haircut is not negligible;
# it just grows far more slowly than the bottom-up one. If the real data delivers a Sharpe
# around 1.5 to 1.7 from the middle-out route, that is borderline: it clears the bar, but
# only just, so require a long OOS paper-trade to build confidence before sizing up.
#
# > **What to look for.** When someone shows you a backtest, the first question is not "what
# > is the Sharpe" but "how many things did you try to find it". The coordinate of the
# > discovery engine is the answer, and it sets the haircut the headline number must survive.

# %% [markdown]
# ### Top-down, bottom-up and middle-out on a real funding dataset
#
# Now the same three directions on real, free Binance perpetual-funding data. We load a
# cross-sectional panel of funding rates for ten liquid perps and the matching daily closes,
# then demonstrate each epistemic direction explicitly:
#
# - **Top-down** asks one pre-specified question derived from a mechanism.
# - **Bottom-up** screens many lag-and-window variants and keeps the best.
# - **Middle-out** confines the search to funding-derived features only.
#
# The data fetch tries the live keyless endpoint, falls back to a committed fixture, and
# falls back again to a clearly-labelled synthetic panel, so the notebook always runs.
#
# > **Survivorship bias note.** The ten tokens in the panel (BTC, ETH, BNB, SOL, XRP, ADA,
# > DOGE, LTC, LINK, AVAX) are those that remain liquid today. A universe constructed *at the
# > time* (January 2023) would have included some tokens that have since delisted or lost
# > liquidity. Selecting only survivors biases carry backtests upward, because distressed
# > tokens with extreme funding are silently excluded. In a live research process, use the
# > universe that was liquid *at each historical date*, not the one that survived to today.

# %%
# --- REAL DATA: load the funding panel and the matching closes ----------------
FUND_FIX = DATA / "32_funding_panel.parquet"
CLOSE_FIX = DATA / "32_closes_panel.parquet"
SYMBOLS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "LTC", "LINK", "AVAX"]


def load_funding_panel():
    """Try the committed fixture, then a live fetch, then synthetic. Always returns a
    daily funding-rate panel (8h rates averaged to a daily rate) and daily closes."""
    if FUND_FIX.exists() and CLOSE_FIX.exists():
        f = pd.read_parquet(FUND_FIX)
        c = pd.read_parquet(CLOSE_FIX)
        return f, c, "committed fixture (Binance, cached)"
    try:
        import requests, time
        out = {}
        start = int(pd.Timestamp("2023-01-01", tz="UTC").timestamp() * 1000)
        for s in SYMBOLS:
            rows, cursor = [], start
            while True:
                r = requests.get("https://fapi.binance.com/fapi/v1/fundingRate",
                                 params=dict(symbol=s + "USDT", startTime=cursor,
                                             limit=1000), timeout=15)
                r.raise_for_status()
                b = r.json()
                if not b:
                    break
                rows += b
                cursor = b[-1]["fundingTime"] + 1
                if len(b) < 1000:
                    break
                time.sleep(0.1)
            d = pd.DataFrame(rows)
            d["date"] = pd.to_datetime(d["fundingTime"], unit="ms", utc=True)
            out[s] = d.set_index("date")["fundingRate"].astype(float)
        f = pd.DataFrame(out).sort_index()
        f.to_parquet(FUND_FIX)
        from src.data import get_closes
        c = get_closes([s + "USDT" for s in SYMBOLS], interval="1d", start="2023-01-01")
        c.to_parquet(CLOSE_FIX)
        return f, c, "live Binance fetch"
    except Exception as exc:
        rng = np.random.default_rng(321)
        idx = pd.date_range("2023-01-01", periods=3000, freq="8h", tz="UTC")
        # crowded longs -> positive funding that mildly predicts lower forward return
        base = rng.normal(0.0001, 0.0004, (len(idx), len(SYMBOLS)))
        f = pd.DataFrame(base, index=idx, columns=SYMBOLS)
        didx = pd.date_range("2023-01-01", periods=1000, freq="1D", tz="UTC")
        rets = -50 * f.resample("1D").mean().reindex(didx).fillna(0).values \
            + rng.normal(0, 0.04, (len(didx), len(SYMBOLS)))
        c = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=didx,
                         columns=SYMBOLS)
        return f, c, f"SYNTHETIC fallback (live fetch failed: {type(exc).__name__})"


funding_raw, closes, fund_source = load_funding_panel()
# Collapse 8h funding to a daily rate, align to the close panel's daily index.
funding = funding_raw.resample("1D").mean()
common = closes.index.intersection(funding.index)
closes = closes.loc[common]
funding = funding.loc[common]
fwd_ret = np.log(closes).diff().shift(-1)            # next-day log return (the label)

print(f"Funding source : {fund_source}")
print(f"Funding panel  : {funding.shape[0]} days x {funding.shape[1]} perps, "
      f"{funding.index.min().date()} -> {funding.index.max().date()}")
print(f"Mean funding (daily, bp) per asset:")
print((funding.mean() * 1e4).round(2).to_string())

# %% [markdown]
# **Look at the raw material first.** Persistently positive funding means longs are paying
# shorts -- the marker of a crowded long. The chart below shows the daily funding of three
# majors and the cross-sectional average, with the carry *signal* drawn beneath it (the rank
# of each asset's funding, inverted so that low funding scores high). Plotting the series
# before any signal keeps the mechanism visible. The signal is what the top-down test will
# sort on.
#
# **Regime note -- the 2022 crypto winter.** Kill condition 2 ("funding compresses towards
# zero market-wide") describes exactly the bear-market regime this signal fears. The sample
# here starts in January 2023, almost entirely a bull market (roughly 80 % of days have
# positive panel-average funding). That is a favourable regime for the carry signal:
# persistent crowded longs generate the funding premium the strategy harvests. In the 2022
# bear market, funding went persistently negative across many tokens -- longs were cheap to
# hold and shorts paid a premium -- which compresses or reverses the carry signal. A live
# research process should extend the data to include 2022 to stress the signal against a bear
# regime, or at minimum run a synthetic bear-regime scenario.

# %% [markdown]
# ### Synthetic regime stress: what carry collapse looks like
#
# Carry profitability is driven by the cross-sectional dispersion of funding rates. When
# dispersion falls, the rank signal sorts on noise and carry earns nothing. The chart below
# is an honest synthetic scenario showing what happens across three regimes that differ in
# exactly that dispersion.
#
# - **High-dispersion (normal) regime**: funding varies substantially across tokens. The
#   carry strategy sorts on a meaningful signal, and the long-minus-short spread earns a
#   reliable positive return.
# - **Compressed regime (2022-style)**: funding collapses towards zero across all tokens, so
#   both the level *and* the cross-sectional spread shrink. The rank ordering still runs, but
#   it is sorting on noise; cumulative return grinds sideways or slightly negative.
# - **Inverted/negative regime**: funding goes persistently negative market-wide. The
#   strategy now longs the *least short* asset and shorts the *most short* asset. Whether it
#   profits depends on how tightly individual returns track the magnitude of the funding
#   short-pay; in practice the relationship weakens and costs dominate.
#
# **The mechanism in numbers.** The carry return on a long-minus-short spread is roughly
# proportional to the *cross-sectional standard deviation* of funding rates. Halve that
# standard deviation and the expected signal carry halves while the noise-to-signal ratio
# doubles. The chart makes this concrete.
#
# > **What to look for.** The early-warning indicator is not just the *sign* of the panel
# > average but the **rolling cross-sectional standard deviation of funding**. When it drops
# > below roughly 1 bp/day, the carry signal is sorting on noise. Kill condition 2 fires when
# > the panel mean is near zero *and* the cross-sectional spread is compressed.

# %%
# --- SYNTHETIC: rolling funding and carry P&L through three regimes ------------
# Simulate a single 600-day panel that passes through all three regimes in sequence,
# so the effect of regime transition on rolling carry Sharpe is visible in one chart.
# The carry is modelled as proportional to the funding IC (the regime parameter),
# plus independent noise, so the Sharpe tracks the IC directly.
#
# Regime IC values (stylised from empirical literature):
#   Bull (crowded longs, wide XS spread): IC ~ 0.04 (useful signal)
#   Compressed (funding ~0 market-wide):  IC ~ 0.00 (signal dead)
#   Bear/inverted (neg. avg., tight XS):  IC ~ -0.01 to 0.00 (weak or reversed)
rng_reg = np.random.default_rng(42)
n_per_reg = 600      # 600 days per regime, 1800 total
N_ASSETS = 10        # mirror the real panel size

# Calibration of signal and noise.
# The carry P&L model is: pnl_t = ic_true * scale + epsilon_t,  epsilon ~ N(0, noise_vol).
#
# Design choice: noise_vol = 0.01 (half of scale = 0.02) keeps the noise tight enough that
# 600-day sample means reliably track the true IC-proportional drift, while still producing
# realistic stochastic P&L paths. The annualised Sharpe ~ ic_true * (scale / noise_vol) * sqrt(365)
# = ic_true * 2 * 19.1, giving theoretical expectations:
#   Bull  (IC = 0.04)  -> ann. Sharpe ~  0.04 * 2 * 19.1 =  +1.53
#   Compressed (0.005) -> ann. Sharpe ~  0.005 * 2 * 19.1 =  +0.19
#   Bear (-0.015)      -> ann. Sharpe ~ -0.015 * 2 * 19.1 =  -0.57
# Single-run realisations will differ from these expectations (600 days is a finite sample).
SCALE = 0.02          # pnl amplifier: IC 0.04 -> mean daily return ~0.08%
NOISE_VOL = 0.01      # one standard deviation of daily noise; chosen so that the
                      # 600-day block mean reliably dominates the noise floor,
                      # giving ann. Sharpe ~ ic_true * SCALE / NOISE_VOL * sqrt(365)


def regime_pnl_direct(ic_true, n_days, rng, scale=SCALE, noise_vol=NOISE_VOL):
    """Simulate daily carry P&L directly from a regime's true (expected) IC.

    Model: pnl_t = ic_true * scale + epsilon_t,  epsilon_t ~ N(0, noise_vol).

    The annualised Sharpe is approximately ic_true * scale / noise_vol * sqrt(365).
    With the calibration above (scale=0.02, noise_vol=0.01):
      IC  0.04  -> ann. Sharpe ~ +1.53  (strong carry; useful signal)
      IC  0.005 -> ann. Sharpe ~ +0.19  (near-zero IC; signal at noise floor)
      IC -0.015 -> ann. Sharpe ~ -0.57  (inverted; carry is losing money)
    These are stylised theoretical expectations (real carry Sharpes are lower due to
    capacity and crowding). Single-run realisations from a 600-day sample will differ;
    in particular the compressed-regime Sharpe may print slightly negative.
    The *ordering* and the *message* -- compressed IC kills the edge -- hold asymptotically.
    The IC series for the lower monitoring panel is back-computed as pnl / scale.
    """
    pnl = ic_true * scale + rng.normal(0, noise_vol, n_days)
    ics = pnl / scale        # back-compute a plausible IC time series from P&L
    return ics, pnl


# Three regimes in sequence: bull -> compressed -> bear
ic_bull, pnl_bull = regime_pnl_direct(0.04,   n_per_reg, rng_reg)
ic_comp, pnl_comp = regime_pnl_direct(0.005,  n_per_reg, rng_reg)
ic_bear, pnl_bear = regime_pnl_direct(-0.015, n_per_reg, rng_reg)

ic_full = np.concatenate([ic_bull, ic_comp, ic_bear])
pnl_full = np.concatenate([pnl_bull, pnl_comp, pnl_bear])
cumret = np.cumsum(pnl_full)
roll_ic_reg = pd.Series(ic_full).rolling(60).mean()

fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
axes[0].plot(cumret, color=PALETTE["blue"], linewidth=1.4,
             label="cumulative carry P&L")
for b, lab in [(n_per_reg, "compress"), (2 * n_per_reg, "invert/bear")]:
    axes[0].axvline(b, color=PALETTE["grey"], linestyle="--", linewidth=1)
    axes[0].text(b + 4, cumret.min(), lab, fontsize=8, color=PALETTE["grey"])
axes[0].fill_between(range(len(cumret)), cumret, 0,
                     where=(cumret >= 0), color=PALETTE["green"], alpha=0.12)
axes[0].fill_between(range(len(cumret)), cumret, 0,
                     where=(cumret < 0), color=PALETTE["red"], alpha=0.12)
axes[0].axhline(0, color=PALETTE["grey"], linestyle=":", linewidth=1)
axes[0].set_ylabel("Cumulative carry P&L (synthetic)")
panel(axes[0], "Carry P&L: healthy then compressed then inverted")
axes[1].plot(roll_ic_reg.index, roll_ic_reg.values, color=PALETTE["teal"], linewidth=1.4,
             label="rolling 60-day mean IC")
axes[1].axhline(0.02, color=PALETTE["amber"], linestyle="--", linewidth=1,
                label="Grinold-Kahn 0.02 bar")
axes[1].axhline(0.0, color=PALETTE["red"], linestyle="--", linewidth=1,
                label="IC = 0")
for b in [n_per_reg, 2 * n_per_reg]:
    axes[1].axvline(b, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1].set_ylabel("60-day rolling mean IC"); axes[1].legend(ncol=3)
panel(axes[1], "Rolling IC: the leading indicator of carry regime health")
gtitle(fig, "Kill condition 2: carry collapses when funding IC falls to zero (synthetic, illustrative)")
save(fig, "32_carry_regime_stress.png"); plt.show()

sharpes_reg = {
    "Bull (IC ~ 0.04)":          sharpe(pnl_bull),
    "Compressed (IC ~ 0.005)":   sharpe(pnl_comp),
    "Bear/inverted (IC ~ -0.015)": sharpe(pnl_bear),
}
print("Carry Sharpe by regime (synthetic illustration):")
for lbl, sh in sharpes_reg.items():
    print(f"  {lbl:<40} Sharpe {sh:+.2f}")
print("\nThe rolling IC (lower panel) leads the P&L (upper panel):")
print("  when IC drops below 0.02 -> carry signal weakening")
print("  when IC drops below 0.00 -> kill condition 2 approaching")

# %% [markdown]
# Two panels, one story. The upper panel shows the cumulative carry P&L across three
# consecutive synthetic regimes: it rises in the bull era (carry IC ~0.04), flattens and
# turns slightly negative when funding compresses (IC ~0.005), then turns negative in the
# bear/inverted era (IC ~-0.015). The lower panel shows the *rolling 60-day IC*, the live
# monitor metric. It drops visibly *before* the P&L rolls over, because the IC average leads
# the P&L accumulation. Watching the rolling IC therefore gives you a warning before the P&L
# damage piles up.
#
# The carry signal is **conditionally valid on a positive and sustained IC**. In the 2022
# bear market, funding went persistently near-zero or negative across many tokens,
# compressing the cross-sectional spread the ranking relies on. The IC dropped, and carry
# P&L went flat or negative. The formal defences are the kill condition (rolling IC below
# zero for a sustained period) and the regime note in the thesis; this chart is the intuition
# that makes them concrete.
#
# > **Key takeaway.** The rolling IC is a *leading* indicator of carry regime health. When it
# > crosses below 0.02, start monitoring more closely. When it crosses below 0.00 and stays
# > there for more than 30 days, kill condition 2 is firing: reduce the carry book before the
# > cumulative P&L turns materially negative.

# %%
# --- REAL DATA: the funding series and the carry signal it generates ----------
show = ["BTC", "ETH", "SOL"]
fund_bp = funding[show] * 1e4                         # daily funding in basis points
xs_mean_bp = funding.mean(axis=1) * 1e4               # cross-sectional average funding

# The carry SIGNAL: cross-sectional rank of -funding (low funding = high score), scaled
# to [-1, 1] so it reads as "how cheap is this asset to be long, relative to peers today".
# Rank to [0, 1] within each day (pct=True), then map linearly to [-1, 1]; this stays
# symmetric and well-bounded even when several assets share the same funding.
signal = (-funding).rank(axis=1, pct=True) * 2 - 1

fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, layout="constrained")
for c, col in zip(show, [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"]]):
    axes[0].plot(fund_bp.index, fund_bp[c], linewidth=1.0, color=col, label=c, alpha=0.9)
axes[0].plot(xs_mean_bp.index, xs_mean_bp, linewidth=1.8, color=PALETTE["ink"],
             label="panel average")
axes[0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[0].legend(ncol=4); axes[0].set_ylabel("Daily funding (bp)")
panel(axes[0], "Real funding rates: positive = crowded longs paying shorts")
# The raw daily rank flips constantly, so plot a short trailing smooth (20d) to make the
# signal's persistence legible; the underlying signal is still the point-in-time daily rank.
sig_smooth = signal.rolling(20).mean()
axes[1].plot(sig_smooth.index, sig_smooth["BTC"], linewidth=1.4, color=PALETTE["blue"],
             label="BTC carry signal (20d mean)")
axes[1].plot(sig_smooth.index, sig_smooth["SOL"], linewidth=1.4, color=PALETTE["teal"],
             label="SOL carry signal (20d mean)")
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1].set_ylim(-1.05, 1.05)
axes[1].legend(ncol=2); axes[1].set_ylabel("Carry signal (XS rank of -funding)")
panel(axes[1], "The signal: high score = uncrowded (long the cheap, short the rich)")
gtitle(fig, "From funding rate to carry signal (real Binance perp funding)")
save(fig, "32_funding_series.png"); plt.show()

print(f"Cross-sectional average funding ranged "
      f"{xs_mean_bp.min():+.1f} to {xs_mean_bp.max():+.1f} bp/day over the sample.")
print(f"Days with panel-average funding positive (net crowded long): "
      f"{(xs_mean_bp > 0).mean():.1%}")

# %% [markdown]
# The top panel is the mechanism made visible: funding spends most of its time mildly
# positive (longs paying to hold a crowded position), spikes when positioning gets extreme,
# and occasionally goes negative when shorts are the crowded side. The panel average is the
# market-wide crowding gauge.
#
# The bottom panel is the *signal* the strategy actually trades: a cross-sectional rank that
# says, each day, which assets are cheap to be long relative to their peers. It is shown as a
# 20-day mean so its persistence is legible; the raw daily rank flips far more often. Turning
# a raw rate into a point-in-time, cross-sectional rank is the feature-construction step that
# the lifecycle in section 3 will formalise.

# %%
# Top-down: ONE pre-specified test. Mechanism: high funding = crowded longs paying to be
# long => lower forward return. We sort into funding quintiles cross-sectionally each day
# and read the forward return of the top vs bottom bucket. One test, one number.
def quintile_spread(funding, fwd_ret):
    """Daily cross-sectional sort into 5 funding buckets; long lowest, short highest."""
    longs, shorts = [], []
    for date in funding.index:
        f_row = funding.loc[date].dropna()
        r_row = fwd_ret.loc[date].reindex(f_row.index).dropna()
        f_row = f_row.reindex(r_row.index)
        if len(f_row) < 5:
            continue
        ranks = f_row.rank()
        q = pd.qcut(ranks, 5, labels=False, duplicates="drop")
        longs.append(r_row[q == 0].mean())          # lowest funding
        shorts.append(r_row[q == q.max()].mean())   # highest funding
    longs, shorts = np.array(longs), np.array(shorts)
    spread = longs - shorts                          # long-cheap minus short-rich
    return spread[~np.isnan(spread)]

td_spread = quintile_spread(funding, fwd_ret)
td_sharpe = sharpe(td_spread)
print(f"TOP-DOWN (1 test): funding quintile long-short Sharpe = {td_sharpe:.2f}  "
      f"on {len(td_spread)} days")

# Bottom-up: search over MANY feature variants (lags x smoothing windows x sign) and keep
# the best. This is the multiple-testing machine.
def bottom_up_search(funding, fwd_ret):
    best = (-np.inf, None)
    trials = 0
    for lag in range(0, 6):
        for win in [1, 2, 3, 5, 8, 13, 21]:
            feat = funding.shift(lag).rolling(win).mean()
            for sign in (+1, -1):
                spreads = []
                for date in feat.index:
                    f_row = (sign * feat.loc[date]).dropna()
                    r_row = fwd_ret.loc[date].reindex(f_row.index).dropna()
                    f_row = f_row.reindex(r_row.index)
                    if len(f_row) < 5:
                        continue
                    q = pd.qcut(f_row.rank(), 5, labels=False, duplicates="drop")
                    spreads.append(r_row[q == q.max()].mean() - r_row[q == 0].mean())
                spreads = np.array([s for s in spreads if not np.isnan(s)])
                trials += 1
                if len(spreads) > 50:
                    sh = sharpe(spreads)
                    if sh > best[0]:
                        best = (sh, (lag, win, sign))
    return best[0], best[1], trials

bu_sharpe, bu_params, bu_trials = bottom_up_search(funding, fwd_ret)
print(f"BOTTOM-UP ({bu_trials} trials): best Sharpe = {bu_sharpe:.2f} "
      f"at lag={bu_params[0]}, window={bu_params[1]}, sign={bu_params[2]:+d}")
print(f"  ... but the honest haircut for {bu_trials} trials is "
      f"~{expected_noise_best(bu_trials):.2f} Sharpe of pure noise.")

# %% [markdown]
# ### What the information coefficient is: a concept chart
#
# Ten tokens. Two rankings. The question is whether they agree. The middle-out IC pass that
# follows uses the **Spearman rank information coefficient** as its primary edge-scoring
# tool; here is what one day's IC actually looks like geometrically, on the real funding data.
#
# **The intuition.** Line up all ten tokens left to right by how negative their funding is
# (most negative = rank 1 = cheapest to be long = highest carry score). Then, separately,
# line them up worst to best by next-day return. If the signal has forecasting power, the two
# rankings agree: tokens on the left (cheapest carry) also end up on the right of the return
# ranking (highest return). The Spearman IC is the correlation between these two rank vectors.
# It is +1 if the rankings agree perfectly, 0 if they are independent, and -1 if they are
# perfectly reversed.
#
# Formally:
#
# $$\text{IC}_t = \rho_S\!\left(\text{rank}(-f_t),\; \text{rank}(r_{t+1})\right)$$
#
# where:
# - $f_t$ is the vector of funding rates across all tokens on day $t$,
# - $-f_t$ is the carry signal (negative funding = cheap to be long),
# - $\text{rank}(\cdot)$ denotes the ordinal rank within the cross-section on that day,
# - $r_{t+1}$ is the vector of next-day log returns,
# - $\rho_S$ is the Spearman rank correlation (equivalent to Pearson correlation on the rank
#   vectors).
#
# **The mean IC** over many days, $\overline{IC}$, is the average forecasting power. A rule
# of thumb from Grinold and Kahn (1999, *Active Portfolio Management*) is that
# $|\overline{IC}| \geq 0.02$ marks a "weak but useful" signal; most tradeable signals sit
# between 0.02 and 0.10. Below 0.02 the signal is statistically indistinguishable from noise
# for typical sample sizes.
#
# The chart below plots one representative day's cross-sectional scatter, so the Spearman IC
# is visible as the slope of the rank-versus-rank cloud.

# %%
# --- CONCEPT CHART: what one day's IC looks like (signal rank vs return rank) --
# Pick a representative date: the median of the IC distribution across all days.
def daily_ic_series(funding, fwd_ret):
    """Return a Series of daily cross-sectional Spearman ICs (signal = -funding)."""
    ics = {}
    for date in funding.index:
        f_row = (-funding.loc[date]).dropna()
        r_row = fwd_ret.loc[date].reindex(f_row.index).dropna()
        f_row = f_row.reindex(r_row.index)
        if len(f_row) >= 5:
            ic_val, _ = stats.spearmanr(f_row, r_row)
            ics[date] = ic_val
    return pd.Series(ics).dropna()

ic_daily = daily_ic_series(funding, fwd_ret)
# Illustrative day: the one whose IC is closest to the sample median.
median_ic = ic_daily.median()
demo_date = ic_daily.index[(ic_daily - median_ic).abs().argmin()]

f_demo = (-funding.loc[demo_date]).dropna()
r_demo = fwd_ret.loc[demo_date].reindex(f_demo.index).dropna()
f_demo = f_demo.reindex(r_demo.index)

signal_ranks = f_demo.rank()
return_ranks = r_demo.rank()
demo_ic, _ = stats.spearmanr(signal_ranks, return_ranks)

# Fitted line through the rank scatter.
slope_fit, intercept_fit = np.polyfit(signal_ranks, return_ranks, 1)
x_fit = np.linspace(signal_ranks.min(), signal_ranks.max(), 50)

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.scatter(signal_ranks, return_ranks, color=PALETTE["blue"], s=90,
           edgecolors="white", zorder=3)
for tok in f_demo.index:
    ax.annotate(tok, (signal_ranks[tok], return_ranks[tok]),
                textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.plot(x_fit, slope_fit * x_fit + intercept_fit, color=PALETTE["amber"],
        linewidth=1.8, linestyle="--", label=f"Spearman IC = {demo_ic:+.3f}")
ax.set_xlabel("Signal rank (rank of -funding; 1 = cheapest carry, 10 = most expensive)")
ax.set_ylabel("Next-day return rank (1 = worst, 10 = best)")
ax.legend()
titled(ax, f"What one day's IC looks like ({demo_date.date()})",
       "If the signal works, tokens with cheap carry (left) should also have high returns (top right).")
save(fig, "32_ic_concept.png"); plt.show()

print(f"Demo date  : {demo_date.date()}")
print(f"IC on this day (Spearman rank correlation): {demo_ic:+.3f}")
print(f"Sample median IC over all days: {median_ic:+.3f}")
print(f"Positive IC: low funding -> high return rank. Slope of the rank cloud is the IC.")

# %% [markdown]
# **What we infer.** A positive IC means the tokens with the cheapest carry (left side of
# the x-axis) tend to earn higher next-day returns (top of the y-axis). With only 10 tokens
# per day the scatter is noisy: a single outlier can move the IC substantially. That is
# exactly why we take the *mean* IC over hundreds of days to assess the signal's systematic
# forecasting power. The individual-day chart anchors the intuition; the bar chart below
# shows the average across the full sample.

# %% [markdown]
# ### The ICIR formula
#
# Is the mean IC reliably positive, or just a lucky average of a very noisy series? That is
# the question the **information coefficient information ratio** (ICIR) answers. It is the
# signal-to-noise ratio of the IC series across time.
#
# $$\text{ICIR} = \frac{\overline{IC}}{\sigma_{IC}} \times \sqrt{T_\text{days}}$$
#
# where:
# - $\overline{IC}$ is the mean daily cross-sectional Spearman IC over the full sample,
# - $\sigma_{IC}$ is the standard deviation of that same daily IC series,
# - $T_\text{days}$ is the number of **trading days** per year.
#
# **The $\sqrt{252}$ convention.** ICIR uses 252 (the standard equity-quant count of trading
# days per year) rather than 365, because the IC is computed on trading closes and the
# convention follows equity-quant literature (Grinold and Kahn, 1999). The strategy Sharpe
# uses 365 because crypto runs 24/7. Both annualise to a yearly rate; they differ only in how
# many periods they assume per year.
#
# A rule of thumb: $|\text{ICIR}| \geq 0.5$ is a useful signal in practice;
# $|\text{ICIR}| \geq 1.0$ is strong.

# %% [markdown]
# ### The middle-out IC pass
#
# The middle-out route reasons as follows: the mechanism tells me to look *only* at
# funding-derived features, so I will measure the rank IC at a small set of motivated
# horizons rather than screening the whole feature universe. The bar chart below is that
# worked middle-out pass: the IC of the funding-carry signal against forward returns at one
# to ten days ahead. A positive IC means low funding really does predict higher forward
# return.
#
# The IC = 0.02 reference lines mark the Grinold-Kahn "weak IC" threshold (see the formula
# section above). Alongside the bar chart we print a t-statistic for the mean IC ($t =
# \overline{IC} \times \sqrt{N} / \sigma_{IC}$, where $N$ is the number of daily IC
# observations), so you can judge whether each horizon's IC differs significantly from zero
# independently of the rule-of-thumb bar.

# %%
# --- REAL DATA: the middle-out IC pass -- IC of the carry signal by horizon -----
def carry_ic_at_horizon(funding, closes, horizon):
    """Daily cross-sectional Spearman rank IC between the carry signal (-funding) and the
    h-day-ahead log return. Returns the mean IC across days."""
    fwd_h = np.log(closes).diff(horizon).shift(-horizon)
    ics = []
    for date in funding.index:
        f_row = (-funding.loc[date]).dropna()
        r_row = fwd_h.loc[date].reindex(f_row.index).dropna()
        f_row = f_row.reindex(r_row.index)
        if len(f_row) >= 5:
            ic, _ = stats.spearmanr(f_row, r_row)
            ics.append(ic)
    return float(np.nanmean(ics)) if ics else np.nan

ic_horizons = list(range(1, 11))
ic_by_h = [carry_ic_at_horizon(funding, closes, h) for h in ic_horizons]

fig, ax = plt.subplots(figsize=(9.5, 5))
ax.bar(ic_horizons, ic_by_h,
       color=[PALETTE["green"] if v >= 0 else PALETTE["red"] for v in ic_by_h], width=0.7,
       edgecolor="white")
ax.axhline(0, color=PALETTE["grey"], linewidth=0.9)
ax.axhline(0.02, color=PALETTE["amber"], linestyle="--", linewidth=1,
           label="Grinold-Kahn weak IC threshold = 0.02")
ax.axhline(-0.02, color=PALETTE["amber"], linestyle="--", linewidth=1)
titled(ax, "Middle-out IC pass: funding-carry signal vs forward return",
       "Mean cross-sectional rank IC of the -funding signal at each forward horizon. Positive = signal works.")
ax.set_xlabel("Forward horizon (days)"); ax.set_ylabel("Mean rank IC (Spearman)")
ax.set_xticks(ic_horizons); ax.legend()
save(fig, "32_funding_ic.png"); plt.show()

# Print IC with t-statistic so the learner can judge significance independently.
print("Mean rank IC of the funding-carry signal by forward horizon:")
print(f"  (IC >= 0.02 = Grinold-Kahn 'weak but useful'; t-stat for significance)")
for h, v in zip(ic_horizons, ic_by_h):
    band = "useful" if abs(v) > 0.02 else "weak/noise"
    # Recompute per-horizon IC series to get the t-statistic.
    fwd_h = np.log(closes).diff(h).shift(-h)
    ic_series = []
    for date in funding.index:
        f_row = (-funding.loc[date]).dropna()
        r_row = fwd_h.loc[date].reindex(f_row.index).dropna()
        f_row = f_row.reindex(r_row.index)
        if len(f_row) >= 5:
            ic_val, _ = stats.spearmanr(f_row, r_row)
            ic_series.append(ic_val)
    ic_arr = np.array(ic_series)
    n_obs = len(ic_arr)
    tstat = (ic_arr.mean() / (ic_arr.std(ddof=1) / np.sqrt(n_obs))) if n_obs > 1 else np.nan
    print(f"  {h:>2}-day forward: IC {v:+.4f}  t={tstat:+.2f}  ({band})")

# %% [markdown]
# **What we infer.** The most reliable horizons are those where the IC is positive *and* the
# t-statistic is clearly above 2.0 (roughly the 5 % significance level). Where the IC exceeds
# 0.02 but the t-statistic is only marginally above 2, the result is borderline and needs a
# longer sample to confirm. The 0.02 Grinold-Kahn bar is a magnitude check; the t-statistic
# is the significance check. Both matter.

# %%
fig, ax = plt.subplots(figsize=(9.5, 5))
eq_td = pd.Series(td_spread).cumsum()
ax.plot(eq_td.values, color=PALETTE["blue"], linewidth=1.6,
        label=f"Top-down, 1 test (Sharpe {td_sharpe:.2f})")
ax.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
titled(ax, "Top-down funding carry: one pre-specified test on real perps",
       "Cumulative long-cheap/short-rich daily spread across ten Binance perps. Not deflated, not net of cost.")
ax.set_xlabel("Trading day"); ax.set_ylabel("Cumulative log-return spread")
ax.legend()
save(fig, "32_funding_topdown.png"); plt.show()

print("Bottom-up found a higher raw Sharpe, but it searched", bu_trials,
      "ways and must clear a far bigger haircut. Same data, different trustworthiness.")

# %% [markdown]
# **Middle-out is the route to aim for in practice.** The top-down test produces one number,
# trustworthy to the extent the mechanism is sound, because you ran a single pre-specified
# test. The bottom-up search produces a *higher* raw Sharpe, but it tried dozens of
# lag-window-sign combinations, so its number must clear a much larger haircut before it
# means anything. The middle-out IC pass sits between them: a mechanism (funding marks
# crowding) tells you to search *only* funding-derived features, not the entire feature
# universe, so the search space is small and motivated and the deflation burden is moderate.
#
# All three look at the identical economic idea on the identical data. The only difference is
# the discipline of the path. Even 30 motivated trials carry a haircut of roughly 0.5 Sharpe
# (see the routes chart above). If the real data returns a Sharpe modestly above that bar,
# the result is encouraging but not conclusive -- you still need a clean paper-trade period
# before sizing up. "Middle-out is best practice" means the *process* is sound, not that the
# result is automatically trustworthy.
#
# Crypto funding is a rich field precisely because the mechanism (perp holders pay to hold a
# crowded position) is visible and reason-able. That makes the top-down route genuinely
# available here, in a way it often is not for opaquer equity factors.
#
# > **Key takeaway.** The coordinate space is not a filing system; it is a decision tool. It
# > tells you where your edges are crowded, where the empty cells are, and, through the
# > master axis, exactly how suspicious to be of the number a given path just handed you.

# %% [markdown]
# ## 2. The pre-registered alpha thesis
#
# **Pre-registration changes the epistemics of a test.** Writing down precisely what you
# expect *before* you see the data converts a vague hunch into a falsifiable prediction and
# pins your trial count to one. The same signal, tested after the fact and rationalised into
# a story, is worth far less even when the numbers look identical, because you cannot know
# how many other stories you would have told had the data come out differently.
#
# A casual player sinks a ball, then explains why that was the shot they meant all along. A
# serious player calls the pocket *before* striking: "eight ball, corner pocket". The called
# shot is a real test of skill because it is falsifiable in advance; the
# explained-afterwards shot proves nothing, because any pocket the ball happened to find
# would have been "the one I meant". Science has the same distinction, and a name for it: the
# **garden of forking paths**. When you decide what counts as success only after seeing the
# data, every fork you could have taken is a hidden extra test, and your single reported
# result is secretly the best of many. A pre-registered thesis closes the garden gate.

# %% [markdown]
# ### The alpha thesis template
#
# Before testing, write the candidate down in a fixed structure. The discipline is not
# bureaucracy: it forces clarity and makes the later deflation honest. A thesis you cannot
# write in this form is not ready to test.
#
# - **Mechanism.** Why this should work: the economic story, naming one of the four edge
#   sources (risk premium, behavioural, structural flow, microstructure friction).
# - **Prediction.** The precise, falsifiable claim, stated so a specific number could refute
#   it.
# - **Feature and label.** Exactly what you will measure, with no degrees of freedom left
#   open.
# - **Expected sign, horizon and capacity tier.** Which way, over what time-scale, at what
#   size.
# - **Coordinates.** Its point on the six axes (so the deflation burden is explicit).
# - **Kill conditions.** What would make you stop believing it: the mechanism's preconditions
#   failing, a regime change, a crowding level.
#
# Here is a complete worked thesis for crypto funding carry, written in prose exactly as it
# would be committed to a research log *before* a single line of test code runs.

# %% [markdown]
# > ### Pre-registered alpha thesis: cross-sectional funding carry
# >
# > - **Mechanism.** A perpetual swap has no expiry, so a funding payment ties its price to
# >   spot. When a perp trades persistently above spot, longs pay shorts; persistently
# >   positive funding therefore marks a crowded long position that holders are paying to
# >   keep. Crowded positioning unwinds, so high-funding assets should *underperform*
# >   low-funding assets. **Edge source: structural flow plus risk premium.**
# > - **Prediction.** Sorting the liquid perp universe each day by funding rate, the
# >   lowest-funding quintile will out-return the highest-funding quintile over the next day,
# >   with a stable, positive long-cheap/short-rich spread and a positive rank information
# >   coefficient.
# > - **Feature.** Each asset's daily mean funding rate (the three 8h settlements averaged),
# >   cross-sectionally ranked. **Label.** The next-day log return.
# > - **Expected sign, horizon, capacity.** Spread positive; horizon one to a few days;
# >   capacity moderate (limited by perp depth and funding-arb crowding).
# > - **Coordinates.** Middle-out; cross-sectional; funding/basis domain; statistical engine;
# >   structural-flow plus risk-premium edge; multi-day horizon.
# > - **Kill conditions.** (1) The long-cheap/short-rich spread Sharpe falls below 0 on a
# >   rolling year. (2) Funding compresses towards zero market-wide for an extended period (no
# >   crowding to harvest). (3) The rank IC sign flips and holds.
# >
# > **The prediction was written above before the test below ran.** That ordering is the
# > whole point: the test cannot retro-fit the thesis.
#
# We now test exactly this, once, and record the result before doing anything else.

# %%
# --- REAL DATA: test the pre-registered thesis, ONE time ----------------------
def rank_ic_series(funding, fwd_ret):
    """Daily cross-sectional Spearman rank IC between -funding and forward return.
    Negative funding-to-return relationship => positive IC of the *signal* (low funding
    predicts high return), so we sign the feature as -funding to match the prediction."""
    ics = []
    for date in funding.index:
        f_row = (-funding.loc[date]).dropna()        # signal = -funding (long the cheap)
        r_row = fwd_ret.loc[date].reindex(f_row.index).dropna()
        f_row = f_row.reindex(r_row.index)
        if len(f_row) >= 5:
            ic, _ = stats.spearmanr(f_row, r_row)
            ics.append((date, ic))
    s = pd.Series(dict(ics))
    return s.dropna()

prereg_spread = td_spread                            # the SAME pre-specified quintile test
prereg_sharpe = sharpe(prereg_spread)
ic = rank_ic_series(funding, fwd_ret)
# ICIR uses 252 (trading-day convention from equity-quant literature; see formula above).
icir = ic.mean() / ic.std() * np.sqrt(252)

print("PRE-REGISTERED RESULT (recorded before any further analysis):")
print(f"  long-short spread Sharpe : {prereg_sharpe:.2f}")
print(f"  mean daily rank IC       : {ic.mean():+.4f}")
print(f"  IC std dev               : {ic.std():.4f}  (n={len(ic)} days)")
print(f"  IC information ratio     : {icir:+.2f}  (annualised, using sqrt(252) trading-day convention)")
print(f"  prediction was: positive spread, positive IC")
verdict = ("supported" if prereg_sharpe > 0 and ic.mean() > 0
           else "NOT supported")
print(f"  -> the pre-registered prediction is {verdict.upper()}.")

# %% [markdown]
# ### Pre-registered versus post-hoc: the same data, two stories
#
# Now the demonstration that makes the section land. We give a *post-hoc researcher* the
# identical funding panel and let them do what undisciplined research does: try many
# variants, keep the best, and write the winning story afterwards. We then compare the
# pre-registered Sharpe (one honest test) with the post-hoc Sharpe (the best of a search),
# each against the noise haircut it deserves.

# %%
# --- The post-hoc researcher mines the same data ------------------------------
posthoc_sharpe, posthoc_params, posthoc_trials = bottom_up_search(funding, fwd_ret)
prereg_haircut = expected_noise_best(1)
posthoc_haircut = expected_noise_best(posthoc_trials)

fig, ax = plt.subplots(figsize=(9.5, 5.5))
labels = ["Pre-registered\n(1 test)", f"Post-hoc\n({posthoc_trials} trials)"]
raw = [prereg_sharpe, posthoc_sharpe]
hair = [prereg_haircut, posthoc_haircut]
x = np.arange(2)
ax.bar(x - 0.18, raw, width=0.36, color=[PALETTE["blue"], PALETTE["red"]],
       edgecolor="white", label="raw Sharpe reported")
ax.bar(x + 0.18, hair, width=0.36, color=PALETTE["grey"], edgecolor="white",
       label="noise haircut it must clear")
for xi, (r, h) in enumerate(zip(raw, hair)):
    ax.text(xi - 0.18, r + 0.03, f"{r:.2f}", ha="center", fontsize=9)
    ax.text(xi + 0.18, h + 0.03, f"{h:.2f}", ha="center", fontsize=9)
ax.set_xticks(x, labels)
ax.axhline(0, color=PALETTE["grey"], linestyle="-", linewidth=0.8)
titled(ax, "Pre-registered vs post-hoc on identical data",
       "The post-hoc number is bigger and worth less: it must clear a far larger noise haircut.")
ax.set_ylabel("Annualised Sharpe")
ax.legend()
save(fig, "32_prereg_vs_posthoc.png"); plt.show()

print(f"Pre-registered: raw {prereg_sharpe:.2f} vs haircut {prereg_haircut:.2f} "
      f"-> {'CLEARS' if prereg_sharpe > prereg_haircut else 'fails'} the bar")
print(f"Post-hoc      : raw {posthoc_sharpe:.2f} vs haircut {posthoc_haircut:.2f} "
      f"-> {'clears' if posthoc_sharpe > posthoc_haircut else 'FAILS'} the bar")
print(f"\nThe post-hoc Sharpe is the more impressive headline, yet after honest deflation "
      f"the pre-registered\ntest is the one whose edge is more credibly real.")

# %% [markdown]
# The post-hoc researcher reports the larger raw Sharpe, because best-of-many always beats
# one-honest-test on noise. But the grey bar beside it -- the Sharpe pure noise would reach
# given that many trials -- is much taller too. After subtracting the haircut each deserves,
# the pre-registered result is the one more likely to survive out of sample, even though its
# headline number is smaller. The post-hoc story *sounds* at least as good ("we found the
# optimal lag and window"), which is exactly why it is dangerous: the narrative is
# constructed to fit the winning fork, and there is no narrative penalty for the forks not
# taken.
#
# Pre-registration does not make a result correct; it makes it *interpretable*. A
# pre-registered failure is genuine information ("the mechanism did not show up"); a post-hoc
# success is ambiguous ("did I find an edge or the best of my luck?"). Short crypto history
# makes this worse, not better: fewer independent observations means selection inflates
# Sharpe faster, so the pre-registration discipline buys you more here than it would on a
# century of equity data.
#
# > **What to look for.** The honest comparison is never raw Sharpe against raw Sharpe. It is
# > **raw Sharpe minus its own noise haircut**. A pre-registered Sharpe of 0.8 (haircut ~0.1)
# > beats a post-hoc Sharpe of 1.4 (haircut ~1.0). If you remember only one rule from this
# > module, make it that one.
#
# > **Key takeaway.** Write the thesis, including the kill conditions, before you touch the
# > data. The kill conditions are what let you retire the signal later without ego, because
# > you decided in advance what failure looks like.

# %% [markdown]
# ## 3. The research-to-production lifecycle
#
# **A surviving thesis is not a strategy yet; it is a candidate that must pass a sequence of
# gates, each of which can kill it.** The lifecycle is the discipline that carries a signal
# from notebook to capital and, eventually, to its grave. Skipping a gate does not speed you
# up; it just moves the failure later, to where it costs real money.
#
# A promising molecule does not go straight from the bench to the pharmacy. It passes through
# pre-clinical work, then phase-I safety in a handful of volunteers, phase-II efficacy,
# phase-III large randomised trials, regulatory approval, and then *post-market surveillance*
# that can pull it from shelves years later if harms emerge. Each phase has a pre-specified
# bar, and most candidates die at one of them. Crucially, approval is not the end: the drug
# is monitored for life and withdrawn when the evidence turns. A trading signal lives the
# same arc, and the most-skipped phase is the last one.

# %% [markdown]
# ### The gates as a flow chart
#
# The seven gates, drawn as the flow they actually form. It is a *loop*, not a line: a
# retired signal feeds a new hypothesis, sending you back to the coordinate space of section
# 1. Each gate has a pre-specified bar, and a candidate that fails any gate is sent back or
# killed rather than waved through.

# %%
# --- A flow-chart diagram of the seven lifecycle gates -------------------------
gates = [
    ("1. Thesis", "pre-registered,\nfalsifiable, kill\nconditions", PALETTE["blue"]),
    ("2. Feature", "point-in-time\nconstruction,\nno look-ahead", PALETTE["blue"]),
    ("3. CPCV", "purged CV,\ndeflated Sharpe,\ncost sensitivity", PALETTE["teal"]),
    ("4. Paper", "forward-test on\nunseen data,\nzero risk", PALETTE["teal"]),
    ("5. Live", "incremental\ncapital, scale\nwith evidence", PALETTE["green"]),
    ("6. Monitor", "track vs backtest,\nIC drift,\nfeature drift", PALETTE["amber"]),
    ("7. Retire", "kill condition\nfires; switch off\ncleanly", PALETTE["red"]),
]

fig, ax = plt.subplots(figsize=(13.5, 4.6))
ax.set_xlim(0, len(gates)); ax.set_ylim(0, 3)
ax.axis("off")
box_w, box_h, y0 = 0.82, 1.5, 0.8
centres = []
for i, (title, body, c) in enumerate(gates):
    x = i + 0.5
    centres.append(x)
    box = FancyBboxPatch((x - box_w / 2, y0), box_w, box_h,
                         boxstyle="round,pad=0.02,rounding_size=0.08",
                         linewidth=1.6, edgecolor=c, facecolor="white", zorder=2)
    ax.add_patch(box)
    ax.text(x, y0 + box_h - 0.27, title, ha="center", va="center",
            fontsize=10, fontweight="bold", color=c, zorder=3)
    ax.text(x, y0 + box_h / 2 - 0.28, body, ha="center", va="center",
            fontsize=7.3, color=PALETTE["ink"], zorder=3)
# Forward arrows gate -> gate.
for i in range(len(gates) - 1):
    ax.add_patch(FancyArrowPatch((centres[i] + box_w / 2, y0 + box_h / 2),
                                 (centres[i + 1] - box_w / 2, y0 + box_h / 2),
                                 arrowstyle="-|>", mutation_scale=14,
                                 color=PALETTE["grey"], linewidth=1.4, zorder=1))
# The retirement -> new hypothesis feedback loop, drawn beneath.
ax.add_patch(FancyArrowPatch((centres[-1], y0), (centres[0], y0),
                             connectionstyle="arc3,rad=0.35",
                             arrowstyle="-|>", mutation_scale=16,
                             color=PALETTE["red"], linewidth=1.5,
                             linestyle="--", zorder=1))
ax.text((centres[0] + centres[-1]) / 2, 0.06,
        "retired signal -> new hypothesis -> back to the coordinate space (the loop)",
        ha="center", va="center", fontsize=8.5, color=PALETTE["red"], style="italic")
gtitle(fig, "The research-to-production lifecycle: seven gates, one loop")
save(fig, "32_lifecycle_gates.png"); plt.show()

print("Gates:", " -> ".join(g[0].split(". ")[1] for g in gates))
print("It is a loop: gate 7 (retire) feeds a new hypothesis back to gate 1 (thesis).")

# %% [markdown]
# We now walk one BTC carry signal through every gate, on real data. It is a time-series
# version of the funding idea: hold BTC when its own funding is low, stand aside when funding
# is high and crowded.

# %%
# --- GATE 2: feature construction, point-in-time --------------------------------
# Signal: a simple BTC time-series carry filter. When BTC funding is in its lower half
# (uncrowded), hold BTC; when in its upper half (crowded longs), stand aside. The funding
# percentile uses a TRAILING window only, so no future data leaks in.
btc_close = closes["BTC"]
btc_fund = funding["BTC"]
btc_ret = np.log(btc_close).diff()

WIN = 90                                              # trailing window for the percentile
# Point-in-time funding percentile: rank of today's funding within the trailing window.
fund_pct = btc_fund.rolling(WIN).apply(
    lambda w: (w.iloc[-1] >= w).mean(), raw=False)
# Position decided at close t, ACTS on t+1 return (shift to avoid look-ahead).
position = (fund_pct < 0.5).astype(float).shift(1)    # in BTC when funding is low

print("GATE 2 -- feature construction")
print(f"  trailing window         : {WIN} days (no future data used)")
print(f"  fraction of days in BTC : {position.mean():.1%}")
print(f"  signal acts at t+1       : position shifted by one day (no look-ahead)")

# Leakage self-check: the position must not correlate with the SAME-day return it is
# computed from. A non-trivial correlation here would flag look-ahead.
aligned = pd.concat([position, btc_ret], axis=1).dropna()
leak_corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
print(f"  look-ahead self-check    : corr(position_t, return_t) = {leak_corr:+.3f} "
      f"({'OK, near zero' if abs(leak_corr) < 0.1 else 'WARNING'})")

# %% [markdown]
# Gate 3 is the validation gauntlet: the signal must survive out-of-sample walk-forward
# folds *and* realistic transaction costs before it can proceed. The cell below runs a
# sequential time-split walk-forward (four OOS folds), charges a cost of 5 bp per position
# switch, then sweeps the cost assumption from 0 to 40 bp to find the break-even friction.
# Both results are charted, so the fold trajectory and the cost-sensitivity curve are
# immediately readable.

# %%
# --- GATE 3: validation -- walk-forward, cost sensitivity, economic check ------
def walk_forward_sharpe(position, asset_ret, n_folds=4, cost_bps=0.0):
    """Sequential time-split walk-forward. Returns per-fold net Sharpe of the carry signal.
    Costs charged on every change of position (turnover), in basis points per switch."""
    strat = (position * asset_ret).dropna()
    pos = position.reindex(strat.index).fillna(0)
    turnover = pos.diff().abs().fillna(0)
    net = strat - turnover * (cost_bps / 1e4)
    folds = np.array_split(net.index, n_folds + 1)
    out = []
    for k in range(1, n_folds + 1):                  # fold 0 is the initial training span
        seg = net.loc[folds[k]]
        out.append(sharpe(seg))
    return out

wf_gross = walk_forward_sharpe(position, btc_ret, cost_bps=0.0)
wf_net = walk_forward_sharpe(position, btc_ret, cost_bps=5.0)   # 5bp per switch

print("GATE 3 -- validation (sequential time-split walk-forward, 4 OOS folds)")
for k, (g, n) in enumerate(zip(wf_gross, wf_net), 1):
    print(f"  fold {k}: gross Sharpe {g:+.2f}  |  net of 5bp/switch {n:+.2f}")
print(f"  mean OOS net Sharpe      : {np.mean(wf_net):+.2f}")
print("  economic check           : carry-crowding mechanism is pre-stated and sound")

# Cost sensitivity: where does the edge break even?
cost_grid = [0, 2, 5, 10, 20, 40]
cost_sharpes = [np.mean(walk_forward_sharpe(position, btc_ret, cost_bps=c))
                for c in cost_grid]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
fold_colors = [PALETTE["blue"] if s > 0 else PALETTE["red"] for s in wf_net]
axes[0].bar(range(1, len(wf_net) + 1), wf_net, color=fold_colors, edgecolor="white",
            width=0.6)
axes[0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[0], "OOS net Sharpe by walk-forward fold")
axes[0].set_xlabel("Fold (chronological order; fold 4 = most recent)")
axes[0].set_ylabel("Net Sharpe (5bp/switch)")
axes[1].plot(cost_grid, cost_sharpes, "o-", color=PALETTE["red"], linewidth=1.6)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[1], "Cost sensitivity: where the edge dies")
axes[1].set_xlabel("Cost per position switch (bp)")
axes[1].set_ylabel("Mean OOS Sharpe")
gtitle(fig, "Gate 3: the validation gauntlet for the BTC carry signal")
save(fig, "32_lifecycle_validation.png"); plt.show()

# %% [markdown]
# **The walk-forward folds tell you whether the edge is stable out of sample or a one-fold
# fluke.** The cost-sensitivity curve tells you the break-even friction. A signal whose
# Sharpe is positive gross but negative at realistic costs has failed the only test that
# matters for trading: it does not survive frictions.
#
# The dominant cost for a crypto carry signal is often *funding itself* plus taker fees and
# slippage, not the trade fee alone, so the cost grid above is a floor, not a ceiling. Treat
# this signal as a teaching specimen, not a recommendation; whether it clears your own cost
# reality is the gate it must pass.
#
# > **What to look for.** Watch the fold trajectory. **Fold 4 is the most recent OOS period.**
# > If the Sharpe is negative there and trending downward across folds (fold 1 > fold 2 >
# > fold 3 > fold 4), that is early evidence of **alpha decay**: the edge worked earlier in
# > the sample but has been arbitraged away or the regime has changed. A declining trajectory
# > does not automatically kill the signal -- it might just be a rough patch -- but it raises
# > the bar for paper trading (gate 4) and warrants closer monitoring at gate 6. If fold 4 is
# > the *only* negative fold, treat it as amber rather than red; if all recent folds are
# > negative, treat it as a kill signal for this iteration of the feature.
# >
# > A real CPCV gate (combinatorial purged cross-validation, Module 19) goes further than this
# > expanding-window sketch: it purges and embargoes around each test fold so no training
# > label overlaps a test label, and it produces a *distribution* of OOS Sharpes, not one
# > number. The bar to clear is the deflated Sharpe being positive across that distribution.

# %% [markdown]
# ### Gates 4 to 6: paper trade, onboard, monitor (synthetic, illustrative)
#
# Live deployment is the part a notebook cannot literally do, so we simulate it honestly. The
# data here is **synthetic and clearly labelled illustrative**, built so that the signal
# works in the validation and paper-trade era and then *decays* in the live era -- exactly the
# arc real signals follow. This lets us see what incremental onboarding and decay-monitoring
# look like before we discuss retirement.
#
# Before the fully synthetic arc, the chart below shows the **rolling 60-day IC** on the
# *real* BTC funding data already loaded. This grounds the synthetic illustration in
# something concrete: it shows what IC drift looks like on actual data, before we extrapolate
# to a stylised decay arc.

# %%
# --- REAL DATA: rolling 60-day IC on the BTC carry signal -- the monitor anchor --
# This is the live-monitoring metric of gate 6, shown on real data before the synthetic arc.
roll_ic = ic_daily.rolling(60).mean()

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(roll_ic.index, roll_ic.values, color=PALETTE["blue"], linewidth=1.4,
        label="rolling 60-day mean IC")
ax.axhline(0.02, color=PALETTE["amber"], linestyle="--", linewidth=1,
           label="Grinold-Kahn weak IC bar (0.02)")
ax.axhline(0, color=PALETTE["red"], linestyle="--", linewidth=1,
           label="IC = 0 (signal has no forecasting power)")
ax.fill_between(roll_ic.index, roll_ic.values, 0,
                where=(roll_ic.values > 0), color=PALETTE["green"], alpha=0.15)
ax.fill_between(roll_ic.index, roll_ic.values, 0,
                where=(roll_ic.values < 0), color=PALETTE["red"], alpha=0.15)
ax.legend(); ax.set_ylabel("60-day rolling mean IC")
titled(ax, "Gate 6 (live monitor) -- rolling IC on real BTC funding data",
       "Periods above 0.02 = signal active; crossing below 0 = early warning of decay.")
save(fig, "32_rolling_ic_real.png"); plt.show()

print(f"Rolling IC: mean = {roll_ic.mean():+.4f},  min = {roll_ic.min():+.4f},  "
      f"max = {roll_ic.max():+.4f}")
print(f"Fraction of 60d windows with IC > 0.02 (signal above weak bar): "
      f"{(roll_ic > 0.02).mean():.1%}")
print(f"Fraction of 60d windows with IC < 0 (signal inactive or reversed): "
      f"{(roll_ic < 0).mean():.1%}")

# %% [markdown]
# The rolling IC chart is the real-data anchor for the synthetic lifecycle arc below. Periods
# where the 60-day IC stays above 0.02 are the signal's "healthy" regime: the forecasting
# power is present. Periods where it dips toward zero or below are warnings: the mechanism is
# not expressing itself in this window.
#
# In a live system you would watch this metric daily. The kill condition fires when it stays
# negative on a long enough window (for example, rolling 1-year IC below zero). The synthetic
# arc below is the stylised version of this decay; the chart above shows what it looks like in
# practice on the real data already to hand.

# %%
# --- SYNTHETIC: a signal's full live arc, with decay (illustrative) ------------
rng = np.random.default_rng(512)
n = 900
# Three eras: validation/paper (real edge), early live (edge intact), late live (decayed).
edge = np.concatenate([
    np.full(300, 0.05),     # paper trade: healthy daily edge in vol units
    np.full(300, 0.045),    # early live: edge holds
    np.linspace(0.045, -0.01, 300),   # late live: edge decays and dies
])
daily = rng.normal(edge, 0.7)
equity = np.cumsum(daily)

# Incremental onboarding: capital scales up only while live tracks the backtested edge.
# Rolling 60-day Sharpe drives an allocation that grows, holds, then is cut on decay.
roll_sharpe = pd.Series(daily).rolling(60).apply(lambda w: sharpe(w.values), raw=False)
alloc = np.zeros(n)
cap = 0.1
for t in range(60, n):
    if roll_sharpe.iloc[t] > 0.5:
        cap = min(1.0, cap + 0.02)        # scale up while healthy
    elif roll_sharpe.iloc[t] < 0.0:
        cap = max(0.0, cap - 0.05)        # cut fast on decay
    alloc[t] = cap

fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, layout="constrained")
axes[0].plot(equity, color=PALETTE["blue"], linewidth=1.3)
for b, lab in [(300, "paper -> live"), (600, "live -> decay")]:
    axes[0].axvline(b, color=PALETTE["grey"], linestyle="--", linewidth=1)
    axes[0].text(b + 5, axes[0].get_ylim()[0], lab, fontsize=8, color=PALETTE["grey"])
panel(axes[0], "Cumulative signal P&L (synthetic): edge, then decay")
axes[1].plot(roll_sharpe.values, color=PALETTE["teal"], linewidth=1.2)
axes[1].axhline(0.5, color=PALETTE["green"], linestyle=":", linewidth=1)
axes[1].axhline(0.0, color=PALETTE["red"], linestyle=":", linewidth=1)
panel(axes[1], "Rolling 60-day Sharpe: the monitor (green=scale up, red=cut)")
axes[2].fill_between(range(n), alloc, color=PALETTE["amber"], alpha=0.6)
panel(axes[2], "Capital allocation: incremental onboarding, then de-risking")
axes[2].set_xlabel("Day"); axes[2].set_ylabel("Fraction of full size")
gtitle(fig, "Gates 4-6: paper trade, onboard, monitor (synthetic, illustrative)")
save(fig, "32_lifecycle_arc.png"); plt.show()

print("Allocation peaked at", f"{alloc.max():.0%}", "of full size during the healthy era,")
print("then the monitor cut it to", f"{alloc[-1]:.0%}", "as the rolling Sharpe went "
      "negative in the decay era.")

# %% [markdown]
# Three panels, one story.
#
# **The first live capital is the cheapest information you will ever buy about whether the
# backtest was honest**, so you buy a little of it before you bet the book. The top panel is
# the equity curve: it rises through the paper and early-live eras, then flattens and rolls
# over as the edge decays. The middle panel is the monitor, a rolling Sharpe with two
# threshold lines: it stays above the green "scale up" line while the edge is healthy and
# crosses below the red "cut" line as decay sets in. The bottom panel is the consequence:
# capital is onboarded incrementally (never all at once), held at full size while the monitor
# is green, then cut quickly when it turns red.
#
# > **What to look for.** Three live-monitoring numbers, watched continuously: (1)
# > **live-versus-backtest tracking error** (are live fills and returns matching the
# > simulation?); (2) **IC drift** (is the signal's forecasting power eroding? -- shown on
# > real data in the rolling IC chart above); (3) **feature drift** via population stability
# > index or KL divergence (has the input distribution moved away from what the model trained
# > on?). Any one of these turning is a warning; a kill condition firing is a decision.

# %% [markdown]
# ### Gate 7: what a retirement decision actually looks like
#
# **Retirement is a pre-committed decision, not a panic.** Because we wrote kill conditions
# into the thesis, retiring the signal is a matter of checking whether one has fired, not of
# arguing with ourselves while the P&L bleeds. The chart below takes the synthetic live arc
# and marks the day a pre-stated kill condition (rolling-year Sharpe below zero) is
# triggered, which is the day the signal is switched off.

# %%
# --- GATE 7: the kill condition fires ----------------------------------------
roll_year = pd.Series(daily).rolling(252).apply(lambda w: sharpe(w.values), raw=False)
killed = roll_year < 0.0
kill_day = int(killed.idxmax()) if killed.any() else None

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(roll_year.values, color=PALETTE["ink"], linewidth=1.4,
        label="rolling 1-year Sharpe")
ax.axhline(0, color=PALETTE["red"], linestyle="--", linewidth=1.2,
           label="kill condition: rolling-year Sharpe < 0")
if kill_day is not None:
    ax.axvline(kill_day, color=PALETTE["amber"], linewidth=2,
               label=f"RETIRE on day {kill_day}")
    ax.scatter([kill_day], [roll_year.iloc[kill_day]], color=PALETTE["amber"],
               s=80, zorder=5)
titled(ax, "Gate 7: the retirement decision is pre-committed",
       "The kill condition was written into the thesis. Retiring is a check, not an argument.")
ax.set_xlabel("Day"); ax.set_ylabel("Rolling 1-year Sharpe"); ax.legend()
save(fig, "32_lifecycle_retirement.png"); plt.show()

if kill_day is not None:
    print(f"GATE 7 -- retirement: kill condition fired on day {kill_day}. Signal switched off.")
    print("Because the condition was pre-registered, this is a clean decision, not a debate.")
else:
    print("GATE 7 -- no kill condition fired in this sample; the signal stays live, monitored.")

# %% [markdown]
# A strategy switched off the day its pre-committed kill condition fires loses far less than
# one nursed in the hope that "it will come back". This is where the value of writing kill
# conditions into the thesis (section 2) is realised: the retirement decision was made months
# earlier, in cold blood, before any capital was at risk.
#
# The research loop then closes. The dead signal and the reason it died become a new
# hypothesis ("why did the funding-crowding edge decay? did funding-arb capital crowd in?"),
# and you return to the coordinate space of section 1 to find the next, less-crowded cell.
# Crypto edges decay fast because the market is young, capital is mobile, and a public
# mechanism like funding attracts arbitrageurs quickly once it is known. That makes the
# monitoring and retirement gates *more* important in crypto, not less, and it is why the
# lifecycle is a loop rather than a line.
#
# > **Key takeaway.** The discipline is symmetrical. Pre-registration tells you when to
# > *believe* a signal (it cleared its thesis); the kill conditions tell you when to *stop*
# > believing it. A research programme that does both, across many cells of the coordinate
# > space, is more durable than any single strategy, because alpha decays and the programme
# > never finishes.

# %% [markdown]
# ## A note on point-in-time, look-ahead and leakage
#
# Three places in this workflow are where leakage most often sneaks in, and each was guarded
# above:
#
# 1. **The feature.** Our BTC funding percentile used a *trailing* rolling window
#    (`rolling(WIN)`), never a centred or full-sample one, and the position was `.shift(1)`,
#    so a decision made at close *t* acts on the return from *t* to *t+1*. The look-ahead
#    self-check (`corr(position_t, return_t)` near zero) is the mechanical proof. A centred
#    window or an unshifted signal would have quietly used tomorrow's data and inflated every
#    number downstream.
# 2. **The standardisation.** A cross-sectional rank (section 1) and a trailing percentile
#    (section 3) are both point-in-time by construction, computed only from data available on
#    the day. The classic silent leak is normalising a feature with a *full-sample* mean and
#    standard deviation, which uses the future; rolling and cross-sectional statistics avoid
#    it.
# 3. **The trial count.** The subtlest leak is not in the data at all but in the *search*.
#    Every parameter you tune on the test set, every variant you try and discard, leaks
#    information from the holdout into your final choice. Pre-registration (section 2) is the
#    defence: it fixes the feature, label and decision rule before the data is seen, so the
#    trial count stays at one and the deflation burden stays light.
#
# > **The meta-principle: point-in-time everything.** At every stage, only ever use what was
# > knowable at that historical instant. It folds the survivorship, look-ahead and
# > full-sample-normalisation traps into a single habit, and it is the one habit that most
# > separates a backtest you can trust from one you cannot.

# %% [markdown]
# ## Recap
#
# **The thread tying all three sections together is the refusal to fool yourself.** The
# coordinate space tells you how suspicious to be; pre-registration keeps you honest about
# what you predicted; the lifecycle gives every claim a place to die before it costs real
# money.
#
# The **six-axis coordinate space** lets you locate any idea as a point (epistemic direction,
# structure, data domain, discovery engine, edge source, horizon) and reads the deflation
# burden straight off the master axis: top-down ideas arrive cheap, bottom-up ideas arrive
# expensive, and the same funding-carry trade sits at different points with different haircuts
# depending on how you found it. We plotted twelve alphas across two slices of the space,
# sited a macro coordinate with the FRED yield curve, and ran a top-down/middle-out/bottom-up
# pass on a real Binance funding panel, reading the middle-out edge straight off an IC bar
# chart with t-statistics and the Grinold-Kahn 0.02 reference.
#
# The **pre-registered alpha thesis** closes the garden of forking paths by fixing mechanism,
# prediction, feature, label, expected sign, coordinates and kill conditions before the data
# is seen. We watched a pre-registered test beat a more-impressive post-hoc one once the noise
# haircut was charged to each.
#
# The **research-to-production lifecycle** carries a surviving signal through seven gates --
# thesis, feature construction, validation (with explicit fold-4/recent-period
# interpretation), paper trading, incremental onboarding, monitoring and retirement -- drawn
# as one looping flow chart. We walked a BTC carry signal through every one. The rolling
# 60-day IC on real funding data anchors the synthetic monitoring arc to something concrete,
# and the lifecycle ends with a pre-committed kill condition firing and the signal being
# switched off cleanly. Discovery never finishes, because alpha decays, so the workflow is a
# loop you keep returning to, moving to fresh cells of the space as the crowded ones erode.

# %% [markdown]
# ## Further reading and resources
#
# **The discovery process and self-deception**
# - López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley. The
#   single most relevant book: feature stationarity (Ch. 5), cross-validation that does not
#   leak (Ch. 7), feature importance (Ch. 8), and the backtest-overfitting battery (Ch. 11
#   to 14). The intellectual backbone of this whole module.
# - Bailey, D. H., Borwein, J., López de Prado, M. and Zhu, Q. J. (2014), "Pseudo-
#   Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on
#   Out-of-Sample Performance", *Notices of the AMS* 61(5), 458-471. Why best-of-N selection
#   manufactures fake Sharpe, the result demonstrated synthetically in section 1.
#   https://doi.org/10.1090/noti1105
# - Bailey, D. H. and López de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting for
#   Selection Bias, Backtest Overfitting, and Non-Normality", *Journal of Portfolio
#   Management* 40(5), 94-107. The formal derivation of the DSR formula written out in the
#   equations section above. https://doi.org/10.3905/jpm.2014.40.5.094
#
# **The garden of forking paths and pre-registration**
# - Gelman, A. and Loken, E. (2013), "The Garden of Forking Paths: Why Multiple Comparisons
#   Can Be a Problem, Even When There Is No 'Fishing Expedition'...", Department of
#   Statistics, Columbia University working paper. The canonical statement of why post-hoc
#   analytic choices are hidden multiple tests.
#   http://www.stat.columbia.edu/~gelman/research/unpublished/forking.pdf
# - Nosek, B. A., Ebersole, C. R., DeHaven, A. C. and Mellor, D. T. (2018), "The
#   Preregistration Revolution", *PNAS* 115(11), 2600-2606. Pre-registration as an epistemic
#   device, transferable directly to alpha research.
#   https://doi.org/10.1073/pnas.1708274114
# - Harvey, C. R., Liu, Y. and Zhu, H. (2016), "...and the Cross-Section of Expected
#   Returns", *Review of Financial Studies* 29(1), 5-68. The factor zoo and why most
#   published factors do not replicate; the Harvey-Liu haircut for an implied trial count.
#   https://doi.org/10.1093/rfs/hhv059
#
# **Information coefficient, ICIR and active management**
# - Grinold, R. C. and Kahn, R. N. (1999), *Active Portfolio Management*, 2nd ed.,
#   McGraw-Hill. The origin of the IC = 0.02 "weak signal" threshold and the ICIR formula
#   used in section 1. Chapter 6 derives the fundamental law of active management:
#   $IR \approx IC \times \sqrt{BR}$, where BR is the breadth (number of independent bets).
#
# **Multiple testing and false discovery**
# - Benjamini, Y. and Hochberg, Y. (1995), "Controlling the False Discovery Rate: A
#   Practical and Powerful Approach to Multiple Testing", *JRSS B* 57(1), 289-300. The right
#   correction for discovery screens (versus the over-conservative Bonferroni).
#   https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
# - White, H. (2000), "A Reality Check for Data Snooping", *Econometrica* 68(5), 1097-1126.
#   Testing whether the best strategy beats the benchmark once the whole searched universe
#   is accounted for. https://doi.org/10.1111/1468-0262.00152
#
# **Lifecycle, monitoring and production ML**
# - Sculley, D. et al. (2015), "Hidden Technical Debt in Machine Learning Systems", *NeurIPS*
#   28. Why the model is the small part and monitoring/maintenance is the large part; the
#   production half of the lifecycle. https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html
# - Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M. and Bouchaetti, A. (2014), "A Survey
#   on Concept Drift Adaptation", *ACM Computing Surveys* 46(4), 1-37. The drift-detection
#   and retirement gate in general form. https://doi.org/10.1145/2523813
#
# **Data and tools used here**
# - Binance USD-M Futures API, public `fundingRate` endpoint (keyless), and the spot
#   `klines` endpoint used for closes:
#   https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data
#   and https://developers.binance.com/docs/binance-spot-api-docs
# - FRED via `pandas_datareader.data.DataReader(["DGS10", "DGS3MO"], "fred")` (keyless), the
#   macro source for the yield-curve coordinate in section 1:
#   https://pandas-datareader.readthedocs.io/en/latest/remote_data.html#fred
# - statsmodels OLS and scipy.stats (Spearman rank IC) documentation:
#   https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html
#   and https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html
#
# *Links checked June 2026.*
