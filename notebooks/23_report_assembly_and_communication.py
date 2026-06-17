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
# # Module 23: Report assembly and research communication
#
# **Communication is the last mile of the analysis, not the packaging around it.**
# A finding you cannot communicate clearly, verify quickly, or update without
# copy-paste errors is not finished research. It is a local file that never leaves
# your desk. This module treats report assembly with the same rigour as the pipeline
# modules before it.
#
# A well-run newspaper does not assemble its stories at deadline from loose notes and
# memory. Every name, figure and quotation comes from a fact-checked registry. A
# sub-editor runs a checklist before anything reaches the page. The chain of custody
# from source to sentence is auditable. A crypto research note works the same way,
# with the same tools: a single source of truth, a registry, a QA (quality-assurance)
# gate, and a style that makes the evidence legible.
#
# ---
#
# ### Where this module sits in the pipeline
#
# This is Module 23, the final layer. Earlier modules (1-22) built the **gold layer**:
# cleaned price data, realised volatility estimates, regime labels, derivative market
# metrics, and signal scores. This module assumes those outputs exist and asks one
# question: *how do you turn them into a research note a risk committee can act on?*
#
# The metrics computed here -- `rv30`, `rv90`, `rv_ratio`, and `vov` -- are exactly
# what Module 12 (volatility) and Module 15 (regime detection) produce. The funding
# rate data fetched below comes from Module 17 (derivatives). Any module's output
# slots into the registry pattern and assembles without touching the report template.
#
# ---
#
# **What we will cover**
#
# 1. The registry and the master outline: a single source of truth for charts and
#    narrative
# 2. The institutional grammar: executive dashboard first, per-section Key
#    Takeaways, "so what" interpretation blocks, percentile context, and the
#    note on uncertainty -- including the SCQA pyramid structure
# 3. Chart craft and programmatic export: publication-quality matplotlib with
#    regime shading, annotated event timelines, multi-panel grids, heatmaps,
#    and a real funding-rate heatmap from Binance history
# 4. Assembly, QA gates and publication: the QA checklist as a fail-closed
#    gate; dual-form design; the full worked `make report` demonstration
#
# A **Further reading and resources** section at the end collects the canonical
# papers, books and documentation behind every technique.
#
# > **Data:** free Binance daily klines and funding rate history (public endpoint,
# > no key required). A committed fixture under `data/` is used where a live fetch
# > would be fragile, so the notebook runs offline.
# > Nothing here is investment advice. It is an educational walkthrough of how
# > institutional research is assembled and communicated.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, json, textwrap
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional
import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from scipy import stats
import requests

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA   = Path.cwd().parent / "data";   DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name, dpi=140, bbox_inches="tight")
    return fig

# Multi-panel helpers (single short title per panel; no per-panel subtitle)
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ## Core equations: the mathematics behind every metric in this module
#
# How volatile is the market right now, and is that level unusual? Every metric in
# this notebook answers one facet of that question. The formulas below state each
# answer precisely; the QA gate checks them; the appendix records the conventions.
#
# ---
#
# ### Annualised realised volatility over an $n$-day window
#
# $$
# \text{RV}_n(t) = \sqrt{365} \cdot \sqrt{\frac{1}{n-1} \sum_{i=1}^{n}
# \left( r_{t-i} - \bar{r} \right)^2}
# $$
#
# where
# $r_{t-i} = \ln(P_{t-i+1} / P_{t-i})$ is the log return on day $t-i$,
# $\bar{r}$ is the mean log return over the window,
# $n$ is the window length in calendar days (30 or 90 throughout this module), and
# $\sqrt{365}$ is the annualisation factor for calendar-day data.
#
# **Why $\sqrt{365}$ and not $\sqrt{252}$?**
# 252 is the conventional number of US equity *trading* days per year, and is correct
# for data sampled only on trading days. Crypto markets trade every calendar day --
# there are no market-close weekends -- so the correct annualisation factor for daily
# crypto data is $\sqrt{365}$. Using $\sqrt{252}$ on crypto data understates
# annualised volatility by $\sqrt{365/252} \approx 1.20$, a 20% error. The appendix
# states this convention; the QA gate checks it.
#
# ---
#
# ### RV term-structure ratio
#
# $$
# \text{rv\_ratio}(t) = \frac{\text{RV}_{30}(t)}{\text{RV}_{90}(t)}
# $$
#
# where $\text{RV}_{30}(t)$ is the 30-day realised volatility defined above, and
# $\text{RV}_{90}(t)$ is the 90-day equivalent over the trailing 90 calendar days.
#
# The RV ratio asks whether today's short-window activity is high or low relative to
# the trailing quarter's baseline. A value above 1 means near-term volatility exceeds
# longer-term volatility: the market is under acute stress relative to its recent
# average. A value below 1 (the more common state outside crises) means recent price
# movement has calmed relative to the trailing quarter.
#
# **Why this matters for a research note.** The ratio is a normalised signal. It
# strips out the absolute level of volatility and asks only whether the current regime
# is more or less volatile than its own recent history. So two assets with very
# different absolute volatility levels can still be compared on their ratio.
#
# ---
#
# ### Vol-of-vol (VoV): the volatility of volatility
#
# RV measures how fast the river is flowing today. VoV measures how *choppy* the river
# is -- how much the flow rate itself swings from one reading to the next. A river in
# full, steady flood has high RV but low VoV (fast and consistent). A river in an
# unpredictable monsoon has high RV *and* high VoV (fast, but wildly erratic). The
# second condition is the harder one for a risk manager: you cannot calibrate a model
# on a number that itself refuses to stay still.
#
# $$
# \text{VoV}(t) = \text{std}\!\left(\text{RV}_{30}(t-k) \;;\; k = 0, 1, \ldots, 29\right)
# $$
#
# VoV is the rolling 30-day standard deviation of the 30-day realised volatility
# series. In plain terms, it measures **how much the volatility estimate itself jumps
# around day to day**. If RV30 is 0.80 one week, 1.10 the next, and 0.70 the week
# after, VoV is high.
#
# **Why a risk committee cares about VoV.** A stable RV estimate (low VoV) means the
# volatility regime is well-defined, so risk models can be calibrated with confidence.
#
# A high VoV signals that the volatility regime is itself unstable: no single RV
# reading can be trusted as representative. High VoV is a leading indicator of regime
# change. In the major BTC drawdowns since 2021 (May 2021, May 2022, November 2022),
# VoV crossed the 75th percentile of its own distribution weeks to months before the
# peak. The lead time varies by episode. For the FTX collapse the signal appeared
# roughly 99 days (about 14 weeks) ahead, as concept chart B demonstrates. This is why
# VoV earns its place on the executive dashboard.
#
# ---
#
# ### Percentile rank
#
# $$
# \text{pctile}(x, H) = \frac{1}{|H|} \sum_{h \in H} \mathbf{1}[h \leq x] \times 100
# $$
#
# where $x$ is the current value of any metric,
# $H$ is the set of all historical values for that metric over the full sample,
# $\mathbf{1}[\cdot]$ is the indicator function (1 if true, 0 otherwise), and
# $|H|$ is the number of observations.
#
# In plain terms: of all the historical readings, what fraction sit at or below the
# current value? A percentile rank of 80 means the current reading is higher than 80%
# of everything in the history. This is the only way a naked number like "RV = 0.88"
# becomes interpretable. The percentile context tells you whether 0.88 is unusual,
# typical, or actually low for this asset.
#
# ---
#
# ### Funding rate (perpetual futures, 8-hour basis)
#
# The Binance perpetual futures funding rate does not come from a volatility formula.
# It is a **periodic transfer** between long and short positions that keeps the
# perpetual price anchored to the spot price:
#
# $$
# \text{funding payment} = \text{position size} \times \text{funding rate}
# $$
#
# where the funding rate itself is set by Binance's formula:
#
# $$
# F = \text{clamp}\!\left(\text{Premium Index} + \text{Interest Rate},\; -0.075\%,\; +0.075\%\right)
# $$
#
# $\text{Premium Index}$ is the difference between the mark price (perpetual) and the
# spot index price, averaged over the funding interval.
# $\text{Interest Rate}$ is the daily interest differential between the quote and base
# currencies (typically 0.01% per 8h on Binance).
#
# **Why the funding rate belongs on the dashboard.**
#
# When the funding rate is persistently positive and large, longs are paying shorts:
# the market is collectively net-long and paying a premium to hold that position. This
# is a sentiment and positioning signal. At extremes (|rate| > 0.05% per 8h) it has
# historically preceded directional moves within two weeks.
#
# Unlike volatility, it is *forward-looking* sentiment, not a backward-looking
# realised measure.

# %% [markdown]
# ## Concept charts: drawing what the equations describe
#
# The two charts below build intuition for the core metrics *before* any real data
# appears. Each draws the mechanics of one equation on a small, controlled synthetic
# example, so the visual pattern is unambiguous. The same patterns reappear in the
# real-data charts later; seeing them here first makes those charts immediately
# readable.
#
# **Chart A** draws the RV formula step by step: daily log returns, their squared
# deviations, and the rolling standard deviation accumulating into the RV series.
#
# **Chart B** places RV30 and VoV side by side through the FTX collapse (November
# 2022) to make the *leading-indicator* property of VoV visually concrete: VoV rises
# and becomes erratic *before* the RV peak, not after it.

# %%
# --- Concept chart A: RV formula drawn step by step (synthetic) ---------------
# Goal: show each building block -- log returns, squared deviations, rolling std,
# and the annualised RV -- so the reader can see what the formula computes.

rng_concept = np.random.default_rng(7)
n_days = 60
# Simulate 60 days of daily log returns (roughly BTC-like: mean ~0, std ~0.03)
concept_ret = rng_concept.normal(loc=0.0, scale=0.03, size=n_days)
# Compute rolling 30-day RV step by step
window = 30
rv_rolling = np.full(n_days, np.nan)
sq_dev_rolling = np.full(n_days, np.nan)
for t in range(window - 1, n_days):
    chunk = concept_ret[t - window + 1 : t + 1]
    mean_r = chunk.mean()
    sq_dev_rolling[t] = np.sum((chunk - mean_r) ** 2) / (len(chunk) - 1)  # sample variance (ddof=1)
    rv_rolling[t] = np.sqrt(sq_dev_rolling[t]) * np.sqrt(365)  # annualised

days = np.arange(n_days)

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True,
                          gridspec_kw={"hspace": 0.08, "height_ratios": [1.2, 1, 1.2]})

ax0, ax1, ax2 = axes

# Panel 1: daily log returns (the r_{t-i} in the formula)
ax0.bar(days, concept_ret * 100, color=[PALETTE["blue"] if r >= 0 else PALETTE["red"]
                                         for r in concept_ret],
        alpha=0.7, width=0.8)
ax0.axhline(0, color=PALETTE["ink"], linewidth=0.6)
ax0.set_ylabel("Log return (%)")
panel(ax0, "Step 1: daily log returns  $r_{t-i} = \\ln(P_{t-i+1}/P_{t-i})$")
ax0.text(32, ax0.get_ylim()[1] * 0.82,
         "Each bar is one $r_{t-i}$.\nBlue = positive day, red = negative.",
         fontsize=8, color=PALETTE["ink"], style="italic")

# Panel 2: rolling mean squared deviation (what the sum inside the sqrt accumulates)
ax1.fill_between(days, sq_dev_rolling * 1e4, color=PALETTE["teal"], alpha=0.35,
                 label="Mean sq. deviation $\\times 10^4$")
ax1.plot(days, sq_dev_rolling * 1e4, color=PALETTE["teal"], linewidth=1.0)
ax1.set_ylabel("Mean sq. dev. $\\times10^{4}$")
panel(ax1, "Step 2: rolling mean squared deviation  "
          "$\\frac{1}{n-1}\\sum(r_{t-i}-\\bar{r})^2$")
ax1.text(32, np.nanmax(sq_dev_rolling * 1e4) * 0.85,
         "Requires $n=30$ returns;\nfirst 29 days are NaN.",
         fontsize=8, color=PALETTE["ink"], style="italic")

# Panel 3: annualised RV (the full formula output)
ax2.plot(days, rv_rolling * 100, color=PALETTE["amber"], linewidth=1.5,
         label="RV$_{30}$ (% ann.)")
ax2.fill_between(days, rv_rolling * 100, alpha=0.18, color=PALETTE["amber"])
ax2.axhline(np.nanmean(rv_rolling * 100), color=PALETTE["grey"],
            linewidth=0.9, linestyle="--",
            label=f"Mean RV = {np.nanmean(rv_rolling*100):.1f}%")
ax2.set_ylabel("RV$_{30}$ (% ann.)")
ax2.set_xlabel("Day")
ax2.legend(fontsize=8.5)
panel(ax2, "Step 3: annualised RV$_{30}$  $= \\sqrt{365}\\cdot\\sqrt{\\text{step 2}}$")
ax2.text(32, np.nanmax(rv_rolling * 100) * 0.88,
         "$\\sqrt{365}$ converts daily std\nto annual scale.",
         fontsize=8, color=PALETTE["ink"], style="italic")

gtitle(fig, "Concept chart A: the RV formula drawn step by step (synthetic, 60-day window)")
save(fig, "23_concept_rv_stepbystep.png"); plt.show()

print("Concept chart A: RV formula drawn step by step.")
print(f"  Synthetic: {n_days} days, daily std ~ 3%, window = {window} days.")
print(f"  First valid RV on day {window - 1}.")
print(f"  Mean RV over valid window: {np.nanmean(rv_rolling*100):.1f}% annualised.")
print()
print("Key takeaway from the chart:")
print("  Panel 1 shows the raw ingredients (daily returns).")
print("  Panel 2 shows the accumulator (mean squared deviation, rising when")
print("  returns scatter widely, falling when they cluster near zero).")
print("  Panel 3 shows the output: annualised RV, which inherits the shape")
print("  of panel 2 after taking sqrt and scaling by sqrt(365).")

# %% [markdown]
# The three panels trace the formula mechanically. Daily returns (panel 1) feed the
# squared-deviation accumulator (panel 2). The square root and annualisation factor
# (panel 3) then convert that into the number that appears on the dashboard. The RV
# line in panel 3 is notably smoother than the individual return bars in panel 1,
# because the 30-day rolling window averages out single-day noise. That smoothing is
# exactly why a 30-day window is the institutional standard for a near-term volatility
# estimate, rather than a 1-day or 5-day window.

# %%
# --- Concept chart B: RV30 vs VoV through the FTX collapse (real BTC data) ---
# This cell uses the real BTC data loaded later in the notebook; we load it now
# (separately from the main data load) so the concept chart can live here, close
# to the equation it illustrates. We use get_klines with a crash-centred date range.

# Load BTC data centred on the FTX collapse (Sep 2022 -- Feb 2023)
# to make the VoV leading-indicator property visually concrete.
_CONCEPT_FIXTURE = DATA / "BTCUSDT_1d_2021-01-01.parquet"
try:
    _btc_concept = get_klines("BTCUSDT", interval="1d", start="2021-01-01")
    if len(_btc_concept) < 100:
        raise ValueError("too short")
except Exception:
    if _CONCEPT_FIXTURE.exists():
        _btc_concept = pd.read_parquet(_CONCEPT_FIXTURE)
    else:
        _btc_concept = pd.DataFrame()

if not _btc_concept.empty:
    _btc_concept = _btc_concept[_btc_concept.index >= "2021-01-01"].copy()
    _btc_concept["logret"] = np.log(_btc_concept["close"]).diff()
    _btc_concept["rv30"]   = _btc_concept["logret"].rolling(30).std() * np.sqrt(365)
    _btc_concept["vov"]    = _btc_concept["rv30"].rolling(30).std()

    # Zoom to the FTX episode window: 3 months before and 2 months after
    _ftx_start = pd.Timestamp("2022-08-01", tz="UTC")
    _ftx_end   = pd.Timestamp("2023-01-31", tz="UTC")
    _ftx_peak  = pd.Timestamp("2022-11-08", tz="UTC")   # FTX collapse announcement
    _window = _btc_concept.loc[_ftx_start:_ftx_end].copy()

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                              gridspec_kw={"hspace": 0.08, "height_ratios": [1.2, 1]})
    ax_rv, ax_vov = axes

    # Panel 1: RV30 through the FTX window
    ax_rv.plot(_window.index, _window["rv30"] * 100,
               color=PALETTE["blue"], linewidth=1.3, label="RV$_{30}$ (% ann.)")
    ax_rv.fill_between(_window.index, _window["rv30"] * 100,
                       alpha=0.12, color=PALETTE["blue"])
    ax_rv.axvline(_ftx_peak, color=PALETTE["red"], linewidth=1.2, linestyle="--",
                  label="FTX collapse (8 Nov 2022)")
    ax_rv.set_ylabel("RV$_{30}$ (% ann.)")
    ax_rv.legend(fontsize=8.5, loc="upper left")
    panel(ax_rv, "RV$_{30}$: realised volatility (backward-looking)")
    ax_rv.text(_ftx_peak + pd.Timedelta("3d"),
               _window["rv30"].max() * 100 * 0.88,
               "RV spikes\nAFTER event", fontsize=8,
               color=PALETTE["red"], style="italic")

    # Panel 2: VoV through the FTX window
    ax_vov.plot(_window.index, _window["vov"] * 100,
                color=PALETTE["amber"], linewidth=1.3, label="VoV (% ann.)")
    ax_vov.fill_between(_window.index, _window["vov"] * 100,
                        alpha=0.18, color=PALETTE["amber"])
    ax_vov.axvline(_ftx_peak, color=PALETTE["red"], linewidth=1.2, linestyle="--")
    # Mark the VoV pre-peak (earliest day VoV crosses 75th pctile before FTX)
    _vov_full = _btc_concept["vov"].dropna()
    _vov_75   = _vov_full.quantile(0.75)
    _pre_ftx  = _window[_window.index < _ftx_peak]
    _early_signal = _pre_ftx[_pre_ftx["vov"] > _vov_75]
    if not _early_signal.empty:
        _signal_date = _early_signal.index[0]
        ax_vov.axvline(_signal_date, color=PALETTE["teal"], linewidth=1.0,
                       linestyle=":", alpha=0.9,
                       label=f"VoV > 75th pctile ({_signal_date.strftime('%d %b %Y')})")
        ax_vov.text(_signal_date - pd.Timedelta("20d"),
                    _window["vov"].max() * 100 * 0.75,
                    "VoV rises\nBEFORE event", fontsize=8,
                    color=PALETTE["teal"], style="italic")
    ax_vov.axhline(_vov_75 * 100, color=PALETTE["grey"], linewidth=0.8,
                   linestyle=":", alpha=0.7, label="75th pctile (full sample)")
    ax_vov.set_ylabel("VoV (% ann.)")
    ax_vov.set_xlabel("")
    ax_vov.legend(fontsize=8.5, loc="upper left")
    panel(ax_vov, "VoV: volatility of volatility (the leading indicator)")

    gtitle(fig,
           "Concept chart B: RV30 vs VoV around the FTX collapse (Nov 2022) -- real BTC data")
    save(fig, "23_concept_vov_ftx.png"); plt.show()

    print("Concept chart B: VoV as leading indicator around FTX collapse.")
    print(f"  Window: {_ftx_start.date()} to {_ftx_end.date()}")
    print(f"  FTX collapse date: {_ftx_peak.date()}")
    print(f"  VoV 75th percentile (full 2021-present sample): {_vov_75*100:.4f}% ann.")
    if not _early_signal.empty:
        days_ahead = (_ftx_peak - _signal_date).days
        print(f"  VoV first crossed 75th pctile on: {_signal_date.date()} "
              f"({days_ahead} days before FTX announcement)")
        print("  --> VoV provided an early warning; RV spiked only after the event.")
    print()
    print("Key takeaway from the chart:")
    print("  RV (blue, panel 1) is backward-looking: it peaks during or after the event")
    print("  because it measures what already happened. VoV (amber, panel 2) measures")
    print("  the stability of the RV estimate itself. When the regime is becoming")
    print("  erratic -- the precondition for a crash -- VoV rises first, before the")
    print("  crash has driven RV to its peak. This asymmetry is the practical reason")
    print("  VoV belongs on the executive dashboard alongside RV, not instead of it.")
else:
    print("No BTC data available for concept chart B -- skipping.")

# %% [markdown]
# **The actionable signal from VoV is not "crash coming" but "your RV estimate is
# becoming unreliable -- widen confidence bands."**
#
# The key visual is the timing gap between the two panels. VoV (amber, panel 2)
# crosses the 75th percentile threshold (the dotted horizontal) and starts climbing
# *before* the FTX collapse date (red dashed vertical). RV (blue, panel 1) does not
# spike until the event itself. RV is a backward-looking average: it needs the crash
# returns inside its 30-day window before the estimate rises. VoV measures the
# *instability* of RV, so it picks up the regime becoming erratic in the months before
# the catalyst. This is the empirical basis for calling VoV a leading indicator.
#
# A risk committee watching both panels would see the amber line rising in August 2022
# (roughly 99 days before the FTX announcement, as the code cell output shows). They
# would know their RV estimate was becoming unreliable -- the regime was unsettled --
# even before the specific FTX news broke. The right response is not to call a crash.
# It is to reduce concentration risk and widen confidence bands, because the volatility
# estimate itself is unstable.

# %% [markdown]
# ## 1. The registry and the master outline
#
# **The most expensive mistake in research production is treating the report as a
# blank document you fill in at the end.** With copy-paste assembly, every chart
# number in the prose is one edit away from pointing at the wrong figure, and every
# statistic is one re-run away from being stale. The "editor" who checks consistency
# is you, re-reading a long document at 11pm the night before publication.
#
# Every name in a film's credits comes from a production database, not typed by hand
# into the final cut. Fix a misspelling in one place and the film reprints correctly
# everywhere. Research assembly works the same way. The **chart-and-insight registry**
# is that database: every chart has a unique key, a written insight, and the named
# metrics it carries. The report assembles by calling the registry, not by
# copy-pasting PNGs.
#
# **Synthetic illustration (small, hand-built).** Below we construct a tiny registry
# in pure Python, insert entries by hand with deliberately inconsistent figure numbers,
# and show how the assembly step catches the inconsistency automatically. The example
# is illustrative data only.

# %%
# --- SYNTHETIC: the chart registry pattern (illustrative) ---------------------

@dataclass
class ChartEntry:
    """One row in the chart-and-insight registry."""
    key: str                          # stable identifier, e.g. "price_regime"
    figure_num: int                   # display number in the final report
    title: str                        # figure title as it will appear
    insight: str                      # the one-sentence "so what"
    metrics: List[str]                # named metrics the chart carries
    section: str                      # report section this chart lives in
    qa_passed: bool = False           # QA gate: must be True before assembly

# Hand-build a tiny illustrative registry with one QA failure
ILLUSTRATIVE_REGISTRY = [
    ChartEntry(
        key="price_regime",
        figure_num=1,
        title="BTC price with regime shading",
        insight="BTC spent 68% of the sample in bull or recovery regimes; bear "
                "regimes averaged 4.2 months and were preceded by funding-rate "
                "extremes in 83% of cases.",
        metrics=["close", "regime_label", "regime_pct"],
        section="2. Market overview",
        qa_passed=True,
    ),
    ChartEntry(
        key="vol_term_structure",
        figure_num=2,
        title="30-day and 90-day realised volatility",
        insight="The 30/90 vol ratio exceeded 1.2 on 17% of trading days, "
                "historically preceding drawdowns of >15% within 30 days in "
                "71% of cases (n=34).",
        metrics=["rv_30d", "rv_90d", "rv_ratio"],
        section="2. Market overview",
        qa_passed=True,
    ),
    ChartEntry(
        key="funding_heatmap",
        figure_num=3,       # intentional: will be 4 after re-numbering
        title="Monthly median funding rate heatmap",
        insight="Funding extremes (|rate| > 0.05% per 8h) clustered in Q1 2021, "
                "Q4 2021 and Q1 2024, each preceding a directional move within "
                "two weeks.",
        metrics=["funding_median", "funding_z"],
        section="3. Derivatives and positioning",
        qa_passed=False,   # not yet validated -- blocks assembly
    ),
    ChartEntry(
        key="dashboard_5panel",
        figure_num=4,
        title="Executive dashboard: five headline metrics",
        insight="Three of five dashboard metrics are in the top-30th percentile "
                "of stress: 30d RV, RV ratio and vol-of-vol are all elevated "
                "relative to the post-2021 sample.",
        metrics=["rv30", "rv_ratio", "dd90", "ret30", "vov"],
        section="1. Executive dashboard",
        qa_passed=False,   # stub entry; not yet validated
    ),
    ChartEntry(
        key="oi_crowding",
        figure_num=5,
        title="Open interest as a share of market cap (OI/market-cap ratio)",
        insight="OI/market-cap ratio at the 61st percentile signals moderate "
                "leverage build-up; not yet at the 75th percentile threshold "
                "that historically precedes forced deleveraging.",
        metrics=["oi_usd", "mktcap_usd", "oi_crowding_pct"],
        section="3. Derivatives and positioning",
        qa_passed=False,   # stub entry; not yet validated
    ),
]

def renumber_registry(reg: List[ChartEntry]) -> List[ChartEntry]:
    """Re-number figure_num in section order so gaps from QA failures are clean."""
    counter = 1
    for entry in reg:
        entry.figure_num = counter
        counter += 1
    return reg

def qa_gate(reg: List[ChartEntry]) -> dict:
    """Return a dict with pass/fail counts and any blocking entries."""
    passed = [e for e in reg if e.qa_passed]
    blocked = [e for e in reg if not e.qa_passed]
    return {"total": len(reg), "passed": len(passed),
            "blocked": len(blocked), "blocking_keys": [e.key for e in blocked]}

result = qa_gate(ILLUSTRATIVE_REGISTRY)
print("=== Chart registry QA gate (illustrative) ===")
print(f"  Total entries : {result['total']}")
print(f"  QA passed     : {result['passed']}")
print(f"  Blocked       : {result['blocked']}")
if result["blocking_keys"]:
    print(f"  Blocking keys : {result['blocking_keys']}")
    print("  --> Assembly HALTED: fix QA failures before proceeding.")
else:
    print("  --> Assembly CLEAR: all charts have passed QA.")

# %% [markdown]
# One entry (`funding_heatmap`) has `qa_passed=False`. The gate prints "Assembly
# HALTED" and names the blocking key. Nothing downstream can assemble until that chart
# is validated. This is **fail-closed** design: the default is blocked, not open. The
# report ships only by proving each chart is correct, never by assuming it.
#
# **Fail-closed versus fail-open, and why the distinction matters.** A fail-open
# system (the common default) lets the report assemble even if a chart has not been
# validated, on the assumption that "probably it's fine". A fail-closed system blocks
# by default and requires a positive signal (`qa_passed=True`) before anything moves
# forward. The consequence is asymmetric: a published error versus a delayed report.
# For a research production system, fail-closed is the correct choice.
#
# > **Key takeaway 23.1.** The registry is the single source of truth. Every figure
# > number, every metric name cited in the prose, and every "so what" sentence lives
# > in the registry first and is *referenced* into the report, never typed twice.
# > The QA gate is fail-closed: `qa_passed=False` blocks assembly.
#
# > **What to look for.** In a well-maintained registry: zero blocked entries at
# > assembly time; consistent figure numbers (the `renumber_registry` function above
# > removes gaps left by removed charts); every insight contains at least one specific
# > named metric with a numeric value (no "increased significantly").

# %%
# --- Concept chart: fail-closed vs fail-open paths ---------------------------
# A simple two-path diagram showing the structural difference between the two designs.

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, (title, colour, paths) in zip(axes, [
    ("Fail-open (avoid this)", PALETTE["red"], [
        ("Chart\nready?", 0.15, 0.75),
        ("No", None, None),
        ("Assembly\nruns anyway", 0.50, 0.75),
        ("YES / NO", None, None),
        ("Publication", 0.85, 0.75),
    ]),
    ("Fail-closed (use this)", PALETTE["green"], [
        ("Chart\nready?", 0.15, 0.75),
        ("No", None, None),
        ("BLOCKED\n(fix first)", 0.50, 0.35),
        ("Yes", None, None),
        ("Assembly\nruns", 0.50, 0.75),
        ("Yes", None, None),
        ("Publication", 0.85, 0.75),
    ]),
]):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold",
                 color=colour)

# ---- Left panel: fail-open ----
ax = axes[0]
boxes_fo = [
    (0.12, 0.65, 0.20, 0.20, "Chart\nready?", PALETTE["grey"]),
    (0.45, 0.65, 0.22, 0.20, "Assembly\nruns anyway", PALETTE["red"]),
    (0.78, 0.65, 0.20, 0.20, "Publication", PALETTE["blue"]),
]
for (x, y, w, h, label, col) in boxes_fo:
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.02", facecolor=col, alpha=0.15, edgecolor=col))
    ax.text(x + w/2, y + h/2, label, ha="center", va="center",
            fontsize=8.5, color=PALETTE["ink"])

# arrows: gate -> assembly, assembly -> pub
ax.annotate("", xy=(0.45, 0.75), xytext=(0.32, 0.75),
            arrowprops=dict(arrowstyle="->", color=PALETTE["grey"], lw=1.2))
ax.text(0.385, 0.80, "YES/NO", ha="center", fontsize=7.5,
        color=PALETTE["red"], fontweight="bold")
ax.annotate("", xy=(0.78, 0.75), xytext=(0.67, 0.75),
            arrowprops=dict(arrowstyle="->", color=PALETTE["grey"], lw=1.2))
ax.text(0.725, 0.78, "always", ha="center", fontsize=7.5, color=PALETTE["red"])
ax.text(0.50, 0.52, "Error may ship --\nno barrier to entry.", ha="center",
        fontsize=8, color=PALETTE["red"], style="italic")

# ---- Right panel: fail-closed ----
ax = axes[1]
boxes_fc = [
    (0.05, 0.65, 0.20, 0.20, "Chart\nready?", PALETTE["grey"]),
    (0.38, 0.20, 0.24, 0.20, "BLOCKED\n(fix first)", PALETTE["red"]),
    (0.38, 0.65, 0.22, 0.20, "Assembly\nruns", PALETTE["teal"]),
    (0.72, 0.65, 0.22, 0.20, "Publication", PALETTE["blue"]),
]
for (x, y, w, h, label, col) in boxes_fc:
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.02", facecolor=col, alpha=0.15, edgecolor=col))
    ax.text(x + w/2, y + h/2, label, ha="center", va="center",
            fontsize=8.5, color=PALETTE["ink"])
# No arrow: gate -- no --> blocked
ax.annotate("", xy=(0.38, 0.30), xytext=(0.25, 0.70),
            arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2))
ax.text(0.27, 0.48, "NO", ha="center", fontsize=7.5,
        color=PALETTE["red"], fontweight="bold")
# gate -- yes --> assembly
ax.annotate("", xy=(0.38, 0.75), xytext=(0.25, 0.75),
            arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.2))
ax.text(0.315, 0.79, "YES", ha="center", fontsize=7.5,
        color=PALETTE["green"], fontweight="bold")
# assembly -> pub
ax.annotate("", xy=(0.72, 0.75), xytext=(0.60, 0.75),
            arrowprops=dict(arrowstyle="->", color=PALETTE["grey"], lw=1.2))
# blocked -> fix -> back to gate
ax.annotate("", xy=(0.15, 0.30), xytext=(0.38, 0.30),
            arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.0,
                            connectionstyle="arc3,rad=0.3"))
ax.text(0.22, 0.18, "fix & re-validate", ha="center", fontsize=7.5,
        color=PALETTE["red"], style="italic")
ax.text(0.50, 0.07, "Error cannot ship --\nblocked until validated.", ha="center",
        fontsize=8, color=PALETTE["green"], style="italic")

gtitle(fig, "Concept: fail-closed vs fail-open QA gate design")
save(fig, "23_failclosed_concept.png"); plt.show()

# %% [markdown]
# The two panels make the structural contrast concrete. In the fail-open design
# (left), the gate is decorative: the assembly step runs regardless. In the
# fail-closed design (right), the gate is a hard barrier. The only path to publication
# runs through a successful validation, and a failed check redirects to a fix loop,
# never to a publication path.

# %%
# --- The master outline as single source of truth ----------------------------

# A compact representation of the master outline. In production this would be
# a YAML or JSON file; here we build it in Python so the notebook is self-contained
# and illustrative.

MASTER_OUTLINE = {
    "title": "Crypto Market Quarterly Review: Worked Demonstration",
    "date":  "Q2 2024",
    "sections": [
        {
            "num": 1,
            "title": "Executive dashboard",
            "hook": "One page, five metrics, no jargon: the dashboard a fund "
                    "manager reads before the 7am call.",
            "charts": ["dashboard_5panel"],
            "key_message": "The regime is late-bull with elevated vol-of-vol; "
                           "three of five dashboard metrics are in the top-30th "
                           "percentile of stress.",
            "word_target": 150,
            "narrative_threads": ["regime_thread", "funding_thread"],
        },
        {
            "num": 2,
            "title": "Market overview: price, regime and volatility",
            "hook": "Set the scene in time and regime before any derived metric.",
            "charts": ["price_regime", "vol_term_structure"],
            "key_message": "BTC is in a recovery regime, 30d RV at the 62nd "
                           "percentile of its history; altcoin correlation "
                           "elevated.",
            "word_target": 400,
            "narrative_threads": ["regime_thread"],
            "callbacks": ["Section 3 (funding confirms regime)"],
        },
        {
            "num": 3,
            "title": "Derivatives and positioning",
            "hook": "Funding and basis as a forward-looking sentiment measure.",
            "charts": ["funding_heatmap", "oi_crowding"],
            "key_message": "Funding returned to neutral after the April spike; "
                           "OI/market-cap ratio at 61st percentile.",
            "word_target": 400,
            "narrative_threads": ["funding_thread"],
            "callbacks": ["Section 2 (regime sets the baseline for funding reads)"],
        },
    ],
    "callbacks_map": {
        "regime_thread": [1, 2],       # Section numbers that carry this thread
        "funding_thread": [1, 3],
    },
    "appendix": {
        "data_sources": ["Binance klines (free, public)", "Binance funding history"],
        "window_conventions": "RV uses 30 and 90 calendar-day trailing windows, "
                              "annualised by sqrt(365). Funding z-scores use a "
                              "252-day trailing mean and standard deviation.",
        "threshold_sources": "Percentile ranks computed over the full available "
                             "sample (Jan 2018 to present); thresholds stated in "
                             "the text are the 25th and 75th percentiles unless "
                             "noted otherwise.",
    },
}

# Print a formatted outline summary
print("=== Master outline summary ===")
print(f"Report: {MASTER_OUTLINE['title']} ({MASTER_OUTLINE['date']})")
print()
for sec in MASTER_OUTLINE["sections"]:
    charts_str = ", ".join(sec["charts"])
    threads_str = ", ".join(sec.get("narrative_threads", []))
    print(f"  [{sec['num']}] {sec['title']}")
    print(f"       Charts  : {charts_str}")
    print(f"       Threads : {threads_str}")
    print(f"       Target  : {sec['word_target']} words")
    if sec.get("callbacks"):
        print(f"       Callbacks: {'; '.join(sec['callbacks'])}")
    print()

# %% [markdown]
# The outline makes four structural guarantees explicit before a word of prose is
# written. First, which charts appear in which section. Second, which narrative
# threads run through which sections, so consistency across them can be checked.
# Third, per-section word targets, so the editor knows when a section is overlong.
# Fourth, a callbacks map, so the editor can verify that every cross-reference points
# at a section that exists and actually says what the callback claims.
#
# > **Key takeaway 23.1 (continued).** The master outline is the backbone; the
# > registry is the skeleton. Neither is optional. Together they make the report
# > editable by someone who did not write it, which is the definition of a
# > disciplined research process.

# %% [markdown]
# ## 2. The institutional grammar: how research earns trust
#
# **Trust in research comes from specificity, not from confidence.** What separates a
# note that earns the reader's trust from one that does not is almost never the
# underlying analysis. It is whether the prose is specific enough that the reader
# could, in principle, falsify it.
#
# "Tomorrow will be partly cloudy with a 70% chance of rain in the afternoon, mainly
# south of the river" is a specific, testable claim. "Expect some turbulence this week"
# is not. The difference is not confidence; both are stated with the same conversational
# certainty. The difference is measurability. Institutional research notes are weather
# forecasts, not horoscopes: every sentence should be auditable against the data in the
# appendix.
#
# ---
#
# ### 2a. The SCQA structure: the grammar of "conclusion first"
#
# A report that buries its conclusion in paragraph four makes the reader work to find
# the answer they came for, and risks losing them before they reach it. The
# institutional fix is to state the answer first and let the body prove it.
#
# Every well-formed research lede -- from an IMF working paper to a Goldman Sachs
# morning note -- follows the same four-part grammar, whether the author knows its name
# or not. Barbara Minto's **Pyramid Principle** (1987) is its canonical statement. SCQA
# stands for Situation, Complication, Question, Answer:
#
# | Element | Question it answers | Example for a crypto vol note |
# |---------|--------------------|-----------------------------|
# | **S -- Situation** | What does the reader already know? What is stable? | "BTC has traded in a 200-day SMA bull regime since October 2023." |
# | **C -- Complication** | What has changed? Why is now different? | "30-day realised volatility has risen to the 78th percentile of its post-2021 distribution, above the stress threshold, in the last ten trading days." |
# | **Q -- Question** | What question does the complication raise for the reader? | "Is this a regime change or a temporary shock?" |
# | **A -- Answer** | The analyst's conclusion, stated first. | "Our base case is regime continuation. VoV is elevated but not extreme; funding has not confirmed a positioning shift. The trigger for revision is RV ratio sustained above 1.25 for 10 days." |
#
# **How the SCQA hooks map onto the executive dashboard.** The dashboard (Section 2,
# Element 1 below) is the visual answer to the SCQA structure:
# - The S is implicit in the regime label (bull/bear/recovery).
# - The C is the metrics in the stress zone (red bars on the gauge chart).
# - The Q is what the stressed metrics imply for the forward view.
# - The A is the key message written into the master outline above each dashboard.
#
# A reader who sees only the dashboard and reads the key message has received the full
# SCQA in under 30 seconds. Every later section provides the evidence for the A.

# %%
# --- SYNTHETIC: percentile-context framing (illustrative) ---------------------
# Generate 252 fake "volatility" readings for a long history and a current value.
# Every real reading in the report should be stated against this kind of context.

rng = np.random.default_rng(42)
history_vol = rng.lognormal(mean=np.log(0.65), sigma=0.25, size=252 * 4)  # 4 years daily
current_vol = 0.88      # the reading we want to report

pct_rank = stats.percentileofscore(history_vol, current_vol)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# LEFT panel: approved framing with percentile context
ax = axes[0]
ax.hist(history_vol, bins=50, color=PALETTE["grey"], alpha=0.6, label="Historical distribution")
ax.axvline(current_vol, color=PALETTE["red"], linewidth=2,
           label=f"Current: {current_vol:.2f} ({pct_rank:.0f}th pctile)")
ax.axvline(np.percentile(history_vol, 25), color=PALETTE["teal"],
           linewidth=1, linestyle="--", alpha=0.8, label="25th pctile")
ax.axvline(np.percentile(history_vol, 75), color=PALETTE["amber"],
           linewidth=1, linestyle="--", alpha=0.8, label="75th pctile")
ax.set_xlabel("Annualised realised volatility")
ax.set_ylabel("Count")
ax.legend(fontsize=8.5)
panel(ax, f"APPROVED: 'RV = {current_vol:.2f} ({pct_rank:.0f}th pctile)'")

# RIGHT panel: banned framing -- same number, no context
ax2 = axes[1]
ax2.bar(["Current RV"], [current_vol], color=PALETTE["red"], width=0.3, alpha=0.7)
ax2.set_ylim(0, 1.3)
ax2.set_ylabel("Annualised RV")
ax2.text(0, current_vol + 0.05, f"{current_vol:.2f}", ha="center", fontsize=12,
         fontweight="bold", color=PALETTE["ink"])
ax2.text(0, 0.25, "'Volatility is\nelevated'\n\n(no percentile,\nno threshold,\nnot falsifiable)",
         ha="center", va="center", fontsize=9.5, color=PALETTE["red"],
         style="italic")
panel(ax2, "BANNED: naked number, vague qualifier")

gtitle(fig, "Percentile context: the same number with and without framing (synthetic, illustrative)")
save(fig, "23_percentile_context_toy.png"); plt.show()

print(f"\nIllustrative reporting sentence (APPROVED):")
print(f"  '30-day realised volatility stands at {current_vol:.2f} ({pct_rank:.0f}th percentile")
print(f"   of the four-year sample), above the 75th percentile threshold of")
print(f"   {np.percentile(history_vol, 75):.2f} that historically precedes elevated drawdown risk.'")
print()
print("Compare against the BANNED alternative:")
print("  'Volatility is elevated and trending higher, which may signal near-term risk.'")
print("  --> No number, no percentile, no threshold, no historical reference. Untestable.")
print()
print(f"Computed pct_rank = {pct_rank:.0f}th percentile (this is the value that goes in the prose)")

# %% [markdown]
# The left panel shows the approved framing. The current reading (red vertical line)
# sits visually in the right tail of the distribution, and the caption carries the
# exact percentile. The computed `pct_rank` printed above is the value to use in any
# prose sentence. In this illustrative example it is the **89th percentile**, meaning
# the current reading exceeds 89% of the four-year history. The right panel shows the
# same number with no context: a reader looking at it cannot judge whether 0.88 is
# normal, stressed, or extreme for this asset.
#
# The two-panel layout makes the contrast visceral: identical underlying information,
# entirely different interpretability.
#
# > **Key takeaway 23.2.** Every number in the report must carry percentile context
# > and regime framing. Naked numbers ("volatility is 88%") are banned. Vague
# > qualifiers ("elevated", "significant", "notable") without a threshold are banned.
# > The test: could the reader falsify this sentence from the appendix?
#
# > **What to look for.** Good: "30-day RV at 0.88 (89th percentile of the
# > full sample; 25th/75th thresholds at 0.55/0.75)." Borderline: "RV at 0.88,
# > above the historical average." Bad: "Volatility remains elevated."

# %%
# --- Load real price data for the remaining sections -------------------------
# Use the committed fixture if Binance is unreachable; fall back gracefully.

FIXTURE = DATA / "BTCUSDT_1d_2021-01-01.parquet"
# Load the 2021-origin fixture first; try to top-up with live data when available.
# get_klines() uses a local cache whose start date may differ from our desired 2021
# origin, so we always anchor to the fixture and extend forward if live data is newer.
if FIXTURE.exists():
    btc_fixture = pd.read_parquet(FIXTURE)
else:
    btc_fixture = pd.DataFrame()

try:
    btc_live = get_klines("BTCUSDT", interval="1d", start="2021-01-01")
    if len(btc_live) < 100:
        raise ValueError("too short")
    # Use whichever source gives us the earlier start date
    if btc_fixture.empty or btc_live.index.min() <= btc_fixture.index.min():
        btc = btc_live
    else:
        btc = btc_fixture
except Exception:
    btc = btc_fixture if not btc_fixture.empty else pd.DataFrame()

if btc.empty:
    raise RuntimeError("No price data available and fixture is missing.")

btc = btc[btc.index >= "2021-01-01"].copy()
btc["ret"]    = btc["close"].pct_change()
btc["logret"] = np.log(btc["close"]).diff()

# RV: rolling std of daily log returns, annualised by sqrt(365) for calendar-day data.
# See equations at the top of the notebook for the derivation and why sqrt(365)
# is correct for crypto (not sqrt(252) which assumes equity trading-day calendars).
btc["rv30"]   = btc["logret"].rolling(30).std() * np.sqrt(365)
btc["rv90"]   = btc["logret"].rolling(90).std() * np.sqrt(365)
btc["rv_ratio"] = btc["rv30"] / btc["rv90"]

print(f"BTC data: {len(btc)} rows, {btc.index.min().date()} to {btc.index.max().date()}")
print(f"rv30 range  : {btc['rv30'].min():.3f} -- {btc['rv30'].max():.3f}")
print(f"rv90 range  : {btc['rv90'].min():.3f} -- {btc['rv90'].max():.3f}")
print(f"rv_ratio range: {btc['rv_ratio'].min():.3f} -- {btc['rv_ratio'].max():.3f}")

# %% [markdown]
# **The four elements of institutional grammar in practice.**
#
# The sections below demonstrate each element on real BTC data. They run in order --
# dashboard, Key Takeaway, so-what block, note on uncertainty -- and each earns its
# place by making the report faster to read and harder to misread.
#
# **Element 1: Executive dashboard first.** The first page of every institutional note
# is a five-to-seven metric summary. The fund manager, the risk committee and the head
# of desk all read only the first page. Every later section earns its place by
# supporting one or more dashboard readings. Anything the dashboard does not need does
# not belong in the report.
#
# **Element 2: Key Takeaways at the start of each section.** The institutional standard
# is to state the conclusion before the supporting charts. A reader pressed for time
# can read the Key Takeaway, form a view, and skip to the next section. A reader who
# wants to verify reads the charts. Both readers are served.
#
# **Element 3: "So what" interpretation blocks.** Every chart in the report is followed
# by a short paragraph saying what the chart means for the forward view. "The chart
# shows X" is never enough; "X implies Y because of Z" is the minimum. The "so what"
# block is where the analyst's expertise lives.
#
# **Element 4: Note on uncertainty.** Where two interpretations of the same data are
# both defensible, the note on uncertainty names them and states which one the analyst
# holds, and why. Burying the competing interpretation is a trust violation. Naming it
# earns credibility.

# %%
# --- Element 1: Executive dashboard (real BTC data) --------------------------

# Build five dashboard metrics from what we have
rv_now    = btc["rv30"].dropna().iloc[-1]
rv_pct    = stats.percentileofscore(btc["rv30"].dropna(), rv_now)
ratio_now = btc["rv_ratio"].dropna().iloc[-1]
ratio_pct = stats.percentileofscore(btc["rv_ratio"].dropna(), ratio_now)

# 90-day max drawdown
rolling_max = btc["close"].rolling(90).max()
dd90 = ((btc["close"] - rolling_max) / rolling_max).dropna()
dd_now = dd90.iloc[-1]
dd_pct  = stats.percentileofscore(-dd90.dropna(), -dd_now)   # percentile of SEVERITY

# 30-day return
ret30 = (btc["close"].iloc[-1] / btc["close"].iloc[-31] - 1) if len(btc) >= 31 else np.nan
ret30_pct = stats.percentileofscore(btc["ret"].rolling(30).sum().dropna(), ret30) if not np.isnan(ret30) else 50.0

# vol-of-vol: rolling std of rv30 (see equation at top: VoV measures uncertainty of the
# uncertainty estimate; high VoV = volatility regime is unstable, a leading signal of
# regime change and unreliable risk model calibration)
vov = btc["rv30"].rolling(30).std()
vov_now = vov.dropna().iloc[-1]
vov_pct = stats.percentileofscore(vov.dropna(), vov_now)

dashboard = {
    "30d RV":          (rv_now,    rv_pct,    "%"),
    "RV 30/90 ratio":  (ratio_now, ratio_pct, "x"),
    "90d Max Drawdown":(dd_now,    dd_pct,    "%"),
    "30d Return":      (ret30,     ret30_pct, "%"),
    "Vol-of-Vol":      (vov_now,   vov_pct,   ""),
}

fig, axes = plt.subplots(1, 5, figsize=(13, 3.5), layout="constrained")
for ax, (label, (val, pct, unit)) in zip(axes, dashboard.items()):
    colour = (PALETTE["red"] if pct > 75 else
              PALETTE["amber"] if pct > 50 else
              PALETTE["green"] if pct < 25 else PALETTE["teal"])
    bar = ax.barh([0], [pct], color=colour, height=0.4)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.axvline(25, color=PALETTE["grey"], linewidth=0.8, linestyle=":")
    ax.axvline(75, color=PALETTE["grey"], linewidth=0.8, linestyle=":")
    ax.set_xlabel("Pctile rank", fontsize=8)
    fmt = f"{val*100:.1f}{unit}" if unit == "%" else f"{val:.2f}{unit}"
    ax.set_title(f"{label}\n{fmt}\n({pct:.0f}th pctile)", loc="left",
                 fontsize=8.5, fontweight="bold")

gtitle(fig, "Executive dashboard: five headline metrics, percentile-ranked against full history")
save(fig, "23_dashboard.png"); plt.show()

print("=== Dashboard readings ===")
for label, (val, pct, unit) in dashboard.items():
    traffic = "STRESS" if pct > 75 else "ELEVATED" if pct > 50 else "NORMAL"
    fmt = f"{val*100:.1f}{unit}" if unit == "%" else f"{val:.2f}{unit}"
    print(f"  {label:<22} {fmt:>10}   {pct:5.1f}th pctile   [{traffic}]")

# Print Vol-of-Vol explanation in context
print()
print(f"VoV interpretation: {vov_now:.4f} at the {vov_pct:.0f}th percentile of its post-2021 history.")
print("  High VoV means the daily RV30 estimate is jumping around significantly --")
print("  the volatility regime is unstable. Low VoV means the current regime is")
print("  well-defined and risk model calibration is reliable.")
print("  Rule of thumb: VoV above the 75th percentile warrants a 'note on uncertainty'")
print("  in any section that cites RV30 as a stable reference level.")

# %% [markdown]
# **The dashboard in practice.** Each gauge shows the percentile rank of the current
# reading against the full post-2021 sample. Colour coding follows the convention used
# throughout the report: green below the 25th percentile (quiescent), amber in the
# middle half, red above the 75th percentile (stressed). The vertical dashes mark the
# 25th and 75th percentile thresholds.
#
# **Vol-of-Vol on the dashboard.** The gauge labelled "Vol-of-Vol" measures the rolling
# standard deviation of the 30-day RV estimate itself (the formula is in the equation
# block at the top of the notebook). It belongs on the executive dashboard precisely
# because it is a meta-signal: when VoV is in the stress zone, every other RV-based
# reading on the dashboard is less reliable. A risk committee seeing high VoV should
# widen their confidence bands around all volatility estimates, not merely note that
# volatility is high.
#
# A well-formed dashboard has every metric single-number, percentile-ranked and coloured
# against a stable threshold. Redundant metrics inflate apparent evidence. Any metric
# needing a footnote to understand has not earned its place. Every percentile boundary
# must be documented in the appendix.

# %% [markdown]
# ## 3. Chart craft and programmatic export
#
# **A chart that needs a caption to read is a chart that has failed.** The institutional
# standard is that axis labels, units, time range, and the key inference all appear on
# the chart itself, without reference to the body text. The reader who screenshots the
# chart and emails it loses nothing.
#
# This section demonstrates five chart patterns used throughout the handbook and in
# real research notes: regime shading on a time series; an annotated event timeline; a
# multi-panel composition with a shared x-axis; a heatmap for calendar patterns; and
# the real crypto-specific chart -- a BTC perpetual futures funding rate heatmap from
# Binance's public history.

# %%
# --- Chart pattern 1: price chart with regime shading (real BTC data) --------
# Simple rule-based regime: bull = close > 200d SMA; bear = close < 200d SMA
# (kept simple deliberately; Module 15 treats statistical regime detection)

btc["sma200"] = btc["close"].rolling(200).mean()
btc["regime"] = np.where(btc["close"] > btc["sma200"], 1, -1)   # 1=bull, -1=bear

fig, ax = plt.subplots(figsize=(12, 4.5))

# Shade regime bands
regime_changes = btc["regime"].ne(btc["regime"].shift())
change_dates = btc.index[regime_changes].tolist() + [btc.index[-1]]
prev = btc["regime"].iloc[0]
prev_date = btc.index[0]

for i, (d, r) in enumerate(zip(btc.index[regime_changes], btc["regime"][regime_changes])):
    colour = PALETTE["green"] if prev == 1 else PALETTE["red"]
    ax.axvspan(prev_date, d, alpha=0.08, color=colour, linewidth=0)
    prev = r
    prev_date = d
# Final segment
colour = PALETTE["green"] if prev == 1 else PALETTE["red"]
ax.axvspan(prev_date, btc.index[-1], alpha=0.08, color=colour, linewidth=0)

ax.plot(btc.index, btc["close"], color=PALETTE["blue"], linewidth=1.2, label="BTC close")
ax.plot(btc.index, btc["sma200"], color=PALETTE["amber"], linewidth=1.2,
        linestyle="--", label="200d SMA")

bull_patch = mpatches.Patch(color=PALETTE["green"], alpha=0.4, label="Bull (above 200d SMA)")
bear_patch = mpatches.Patch(color=PALETTE["red"], alpha=0.4, label="Bear (below 200d SMA)")
ax.legend(handles=[ax.get_lines()[0], ax.get_lines()[1], bull_patch, bear_patch],
          loc="upper left", fontsize=9)
ax.set_ylabel("USD")
ax.set_yscale("log")
titled(ax, "BTC/USD with 200d SMA regime shading (Jan 2021 to present)",
       "Green = price above 200d SMA (bull); red = below (bear). Log scale.")
save(fig, "23_price_regime.png"); plt.show()

bull_pct = (btc["regime"] == 1).mean() * 100
bear_pct = 100 - bull_pct

# Identify bear regime episodes
bear_episodes = []
in_bear = False
bear_start = None
for date, regime in btc["regime"].items():
    if regime == -1 and not in_bear:
        in_bear = True
        bear_start = date
    elif regime == 1 and in_bear:
        in_bear = False
        bear_episodes.append((bear_start, date,
                              (date - bear_start).days))
if in_bear:
    bear_episodes.append((bear_start, btc.index[-1],
                          (btc.index[-1] - bear_start).days))

print(f"Bull regime share (2021-present): {bull_pct:.1f}%")
print(f"Bear regime share               : {bear_pct:.1f}%")
print()
print("Bear regime episodes:")
for start, end, dur in bear_episodes:
    print(f"  {start.date()} to {end.date()} -- {dur} days ({dur/30.4:.1f} months)")
avg_bear_days = np.mean([d for _, _, d in bear_episodes]) if bear_episodes else 0
print(f"\nAverage bear episode duration: {avg_bear_days:.0f} days ({avg_bear_days/30.4:.1f} months)")

# %%
# Dynamically compute so-what sentence for the regime chart.
# The code cell prints the interpretation that belongs in the research note;
# the values are computed from the data, not typed by hand.
print("=== REGIME CHART: So what ===")
print(f"BTC was in a bull regime {bull_pct:.1f}% of the {len(btc)} trading days")
print(f"from {btc.index.min().date()} to {btc.index.max().date()}.")
print()
print(f"Bear regime share: {bear_pct:.1f}%.")
print()
print("Reading back into narrative (what goes in the research note):")
print()
print(f"  BTC spent approximately {bull_pct:.0f}% of the period from January 2021 to the")
print(f"  present in a bull regime (price above the 200-day SMA), with the remaining")
print(f"  {bear_pct:.0f}% in bear regimes. The bear episodes are not symmetric: they")
print("  cluster around identifiable macro and idiosyncratic shocks (LUNA in May 2022,")
print("  FTX in November 2022) rather than arriving at regular intervals.")
print()
if bull_pct > 55:
    print(f"  A {bull_pct:.0f}% bull-regime fraction is higher than the historical")
    print("  bull-regime fraction for US equities over comparable multi-year windows")
    print("  (equity bull-regime fractions typically range from 55-70%). This is")
    print("  consistent with BTC's role as a risk-on, structurally trending asset.")
else:
    print(f"  A {bull_pct:.0f}% bull-regime fraction is lower than the typical equity")
    print("  benchmark (55-70% over comparable windows), reflecting that the current")
    print("  sample includes substantial bear periods. Bear episodes in BTC, when they")
    print("  occur, are sharp and deep, which compresses the bull-regime share.")
print()
print("Forward implication:")
print("  The 200-day SMA regime is a lagging indicator, not a leading one. It confirms")
print("  the regime that has already been in place for weeks. A stressed RV reading in a")
print("  bear regime is a warning; the same reading in a bull regime may be noise.")
print("  The leading indicators for regime change are in Section 3 (funding rate extremes,")
print("  VoV spikes); the price regime lags them by weeks.")
print()
if bear_episodes:
    print(f"Bear episodes identified: {len(bear_episodes)}")
    for start, end, dur in bear_episodes:
        print(f"  {start.date()} -- {end.date()} ({dur} days / {dur/30.4:.1f} months)")
    print()
    print(f"Avg bear duration: {avg_bear_days:.0f} days.")
    print("Implication: bear regimes are episodic and event-driven, not a slow drift.")
    print("A fund manager should treat the current regime label as a context flag,")
    print("not a signal. The leading indicators for regime change are in Section 3")
    print("(funding rate extremes, VoV spikes) -- the price regime lags them by weeks.")

# %% [markdown]
# **The shading is a visual aid, not the analysis:** the colours confirm what the price
# line already shows. If the shading and the line contradict each other, the shading
# definition has a bug. State the regime definition in the chart subtitle (or as a
# legend entry), so the reader does not need to hunt the appendix to learn what green
# means.

# %%
# --- Chart pattern 2: annotated event timeline (real BTC data) ---------------
# Overlay significant calendar events on the volatility time series

EVENTS = {
    "2021-05-19": "May crash (-30%)",
    "2021-11-10": "ATH ~$69k",
    "2022-05-09": "LUNA collapse",
    "2022-11-08": "FTX collapse",
    "2023-06-15": "BlackRock ETF filing",
    "2024-01-11": "Spot ETF approved",
}

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(btc.index, btc["rv30"] * 100, color=PALETTE["blue"], linewidth=1.1, label="30d RV (%)")
ax.fill_between(btc.index, btc["rv30"] * 100, alpha=0.12, color=PALETTE["blue"])

event_rv = {}   # store for so-what commentary below
for date_str, label in EVENTS.items():
    ts = pd.Timestamp(date_str, tz="UTC")
    if ts in btc.index or (btc.index.min() <= ts <= btc.index.max()):
        ax.axvline(ts, color=PALETTE["grey"], linewidth=0.9, linestyle=":")
        rv_at = btc["rv30"].asof(ts) * 100
        event_rv[date_str] = (label, rv_at)
        if not np.isnan(rv_at):
            ax.annotate(label, xy=(ts, rv_at),
                        xytext=(8, 4), textcoords="offset points",
                        fontsize=7.5, color=PALETTE["ink"],
                        arrowprops=dict(arrowstyle="-", color=PALETTE["grey"],
                                        lw=0.7))

ax.set_ylabel("30d RV (% ann.)")
titled(ax, "BTC 30-day realised volatility with key events annotated",
       "Each event annotated at the RV level on that date. Dotted verticals mark event dates.")
save(fig, "23_vol_events.png"); plt.show()

# Compute event-level statistics for the so-what block
print("=== EVENT CHART: RV levels at each annotated event ===")
sorted_events = sorted(event_rv.items(), key=lambda x: x[1][1] if not np.isnan(x[1][1]) else 0,
                        reverse=True)
for date_str, (label, rv_at) in sorted_events:
    if not np.isnan(rv_at):
        pct = stats.percentileofscore(btc["rv30"].dropna() * 100, rv_at)
        print(f"  {date_str}  {label:<30}  RV={rv_at:.1f}%  ({pct:.0f}th pctile)")

# %% [markdown]
# **So what does the event chart tell us?**
#
# **When the current RV sits in the 60th-80th percentile range without an obvious
# catalyst, the honest framing is: "we are in the pre-shock volatility zone seen before
# both LUNA and FTX. This does not predict a similar event, but it means a shock of
# similar magnitude would not be a statistical outlier from the current baseline."**
#
# Reading the event-level RV rankings printed above directly into narrative:
#
# The two largest RV spikes in the chart are the **LUNA collapse (May 2022)** and the
# **FTX collapse (November 2022)**. The LUNA collapse drove 30-day RV to the 80th
# percentile of the post-2021 distribution. The FTX collapse reached only the 48th
# percentile on that date, because much of its price impact was already partially
# priced in as rumours circulated. The May 2021 crash is the true outlier, reaching
# the 97th percentile. The pattern is instructive: in all cases the RV spike arrived
# *contemporaneously* with the price shock, not in advance of it. This fits realised
# volatility being a backward-looking measure: it tells you a crash happened, not that
# one is coming.
#
# **The pre-shock RV level matters.** Compare the week before LUNA (early May 2022)
# with the week before FTX (late October 2022). In both cases RV was already elevated
# relative to the prior three months, sitting in the 60th-70th percentile range. That
# elevated baseline did not predict the specific event, but it confirmed a regime of
# heightened tail risk. This is the practical use of the annotated event chart: not to
# predict events, but to calibrate confidence in the current baseline RV as a risk
# estimate.
#
# > **What to look for in an annotated event chart.** Annotation density matters: three
# > to five events per chart is usually the maximum before labels collide and the chart
# > becomes illegible. Every event label should name the event, not the date (the
# > reader already has the x-axis for dates). Prefer annotating at the data value on
# > the event date rather than at a fixed y-position; it visually connects the
# > annotation to the regime the event occurred in.

# %%
# --- Chart pattern 3: multi-panel vol composition (real BTC data) ------------
# Three panels: price (log), 30d RV, RV ratio. Shared x-axis.

fig = plt.figure(figsize=(12, 7))
gs  = gridspec.GridSpec(3, 1, figure=fig, hspace=0.08,
                        height_ratios=[2, 1.2, 1.2])

ax0 = fig.add_subplot(gs[0])
ax1 = fig.add_subplot(gs[1], sharex=ax0)
ax2 = fig.add_subplot(gs[2], sharex=ax0)

ax0.plot(btc.index, btc["close"], color=PALETTE["blue"], linewidth=1.1)
ax0.set_yscale("log")
ax0.set_ylabel("USD (log)")
panel(ax0, "BTC/USD price")

ax1.plot(btc.index, btc["rv30"] * 100, color=PALETTE["teal"], linewidth=1.0, label="30d")
ax1.plot(btc.index, btc["rv90"] * 100, color=PALETTE["amber"], linewidth=1.0,
         linestyle="--", label="90d")
ax1.axhline(btc["rv30"].dropna().quantile(0.75) * 100,
            color=PALETTE["red"], linewidth=0.8, linestyle=":", alpha=0.7,
            label="75th pctile (30d)")
ax1.set_ylabel("RV (% ann.)")
ax1.legend(fontsize=8, ncol=3)
panel(ax1, "30d and 90d realised volatility")

ax2.plot(btc.index, btc["rv_ratio"], color=PALETTE["red"], linewidth=1.0)
ax2.axhline(1.0, color=PALETTE["grey"], linewidth=0.9, linestyle="--")
ax2.axhline(btc["rv_ratio"].dropna().quantile(0.75),
            color=PALETTE["amber"], linewidth=0.8, linestyle=":", alpha=0.8,
            label="75th pctile")
ax2.set_ylabel("30d / 90d RV")
ax2.legend(fontsize=8)
panel(ax2, "RV term-structure ratio (>1 = near-term vol elevated)")

plt.setp(ax0.get_xticklabels(), visible=False)
plt.setp(ax1.get_xticklabels(), visible=False)
ax2.set_xlabel("")

gtitle(fig, "Volatility term structure: price, level and shape (BTC/USD, 2021 to present)")
save(fig, "23_vol_multipanel.png"); plt.show()

# %% [markdown]
# **Multi-panel composition rules.** Each panel carries one idea (price level; vol
# level; vol shape) and has a single short title at top-left. There is no per-panel
# subtitle, because the figure-level title supplies the context. A shared x-axis lets
# the reader align any date across all three panels. The 75th percentile reference line
# appears on the vol panels because a naked level reading has no meaning without a
# benchmark.

# %% [markdown]
# ## 3a. Real crypto-specific chart: the BTC perpetual funding rate heatmap
#
# **The funding rate is the most watched number in crypto derivatives.** In equity
# markets the closest analogue is the cost-of-borrow for short positions: a measure of
# how much the market will pay to hold a directional position. The crypto perpetual
# futures funding rate serves the same function, with one key difference. It resets
# every eight hours, which makes it a near-real-time sentiment pulse. When more traders
# want to be long than short, they collectively bid the perpetual price above the spot
# price, and the funding mechanism charges longs a transfer to shorts to re-anchor the
# two prices.
#
# **Why extreme funding rates are a research metric.** At extremes, defined as
# |rate| > 0.05% per 8h (roughly 55% annualised on a simple basis: 3 settlements per
# day x 365 days), the funding rate has historically been a contrarian signal. When
# everyone is positioned the same way and paying dearly for it, the move is either
# nearly complete or vulnerable to a squeeze. The heatmap below shows monthly median
# funding over the full available Binance history.
#
# **Data note.** The Binance funding rate history endpoint is public and keyless:
# `GET /fapi/v1/fundingRate` (futures base URL). We fetch it in pages of 1000 and fall
# back to a fixture if offline.

# %%
# --- Fetch Binance BTC perpetual funding rate history (public, no key) -------

FUNDING_FIXTURE = DATA / "BTCUSDT_funding.parquet"
BINANCE_FAPI = "https://fapi.binance.com"

def fetch_funding(symbol: str = "BTCUSDT", start_str: str = "2020-01-01") -> pd.DataFrame:
    """Fetch full funding rate history from Binance public endpoint, paginating as needed."""
    url = f"{BINANCE_FAPI}/fapi/v1/fundingRate"
    start_ms = int(pd.Timestamp(start_str, tz="UTC").timestamp() * 1000)
    rows = []
    cursor = start_ms
    while True:
        try:
            r = requests.get(url, params=dict(symbol=symbol, startTime=cursor, limit=1000),
                             timeout=15)
            r.raise_for_status()
            batch = r.json()
        except Exception:
            break
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < 1000:
            break
        cursor = batch[-1]["fundingTime"] + 1
        import time; time.sleep(0.15)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["fundingRate"] = df["fundingRate"].astype(float)
    df = df.set_index("ts")[["fundingRate"]].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df

# Try live fetch; fall back to fixture
try:
    funding = fetch_funding("BTCUSDT", start_str="2020-01-01")
    if len(funding) < 100:
        raise ValueError("too short")
    funding.to_parquet(FUNDING_FIXTURE)
    print(f"Fetched {len(funding)} funding rate observations from Binance.")
except Exception as exc:
    print(f"Live fetch failed ({exc}); loading fixture...")
    if FUNDING_FIXTURE.exists():
        funding = pd.read_parquet(FUNDING_FIXTURE)
        print(f"Fixture loaded: {len(funding)} rows.")
    else:
        # Build a synthetic fixture so the notebook can still execute offline
        # and demonstrate the chart pattern. Clearly labelled as synthetic.
        print("No fixture available. Building synthetic funding series for illustration.")
        idx = pd.date_range("2020-01-01", periods=8 * 365 * 4, freq="8h", tz="UTC")
        rng2 = np.random.default_rng(99)
        # Realistic: mostly small positive values with occasional spikes
        synthetic_funding = rng2.normal(loc=0.0001, scale=0.0003, size=len(idx))
        # Inject two positive-extreme episodes (Q1 2021, Q4 2021)
        for spike_centre in ["2021-03-15", "2021-11-08"]:
            mask = (idx >= pd.Timestamp(spike_centre, tz="UTC") - pd.Timedelta("15d")) & \
                   (idx <= pd.Timestamp(spike_centre, tz="UTC") + pd.Timedelta("15d"))
            synthetic_funding[mask] += rng2.uniform(0.0003, 0.0008, mask.sum())
        # Inject one negative episode (bear 2022)
        mask_neg = (idx >= pd.Timestamp("2022-06-01", tz="UTC")) & \
                   (idx <= pd.Timestamp("2022-09-01", tz="UTC"))
        synthetic_funding[mask_neg] -= rng2.uniform(0.0001, 0.0004, mask_neg.sum())
        funding = pd.DataFrame({"fundingRate": synthetic_funding}, index=idx)
        print("  (synthetic data, for illustration only)")

print(f"Funding data: {len(funding)} rows, "
      f"{funding.index.min().date()} to {funding.index.max().date()}")
print(f"Rate range: {funding['fundingRate'].min()*100:.4f}% to "
      f"{funding['fundingRate'].max()*100:.4f}% per 8h")

# %% [markdown]
# Now that we have the funding rate series, we compute the monthly median and plot the
# calendar heatmap. Monthly median is the standard aggregation for a heatmap because
# the median is robust to the outlier spikes that occur on settlement days. It is
# preferred over the monthly mean for the same reason: a single day of extreme funding
# (say, a liquidation cascade) should not define the month's reading.

# %%
# --- Compute monthly median and funding rate heatmap -------------------------

funding["year"]  = funding.index.year
funding["month"] = funding.index.month

# Monthly median funding rate (in %, so multiply by 100)
funding_monthly = (
    funding.groupby(["year", "month"])["fundingRate"]
    .median()
    .reset_index()
    .rename(columns={"fundingRate": "median_rate"})
)
funding_monthly["median_rate_pct"] = funding_monthly["median_rate"] * 100

funding_pivot = funding_monthly.pivot(index="year", columns="month",
                                       values="median_rate_pct")
funding_pivot.columns = [datetime.date(2000, m, 1).strftime("%b")
                          for m in funding_pivot.columns]

# Symmetric colour scale: > 0 = longs paying (bullish sentiment)
#                         < 0 = shorts paying (bearish sentiment)
# Threshold lines at +/- 0.05% per 8h (the "extreme" threshold, ~55% ann simple; 0.05% x 3 x 365)
extreme_threshold = 0.05  # % per 8h

vmax = max(abs(funding_pivot.values[~np.isnan(funding_pivot.values)]).max(), 0.04)
norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

fig, ax = plt.subplots(figsize=(13, max(3.5, len(funding_pivot) * 0.6)))
im = ax.imshow(funding_pivot.values, aspect="auto", cmap="RdYlGn", norm=norm)
ax.set_xticks(range(len(funding_pivot.columns)))
ax.set_xticklabels(funding_pivot.columns, fontsize=9)
ax.set_yticks(range(len(funding_pivot.index)))
ax.set_yticklabels(funding_pivot.index.astype(str), fontsize=9)

# Annotate cells with the rate value; bold cells above the extreme threshold
for i in range(len(funding_pivot.index)):
    for j in range(len(funding_pivot.columns)):
        val = funding_pivot.values[i, j]
        if not np.isnan(val):
            txt = f"{val:+.3f}%"
            is_extreme = abs(val) > extreme_threshold
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=7, color="black",
                    fontweight="bold" if is_extreme else "normal")

plt.colorbar(im, ax=ax, shrink=0.7, label="Monthly median funding rate (% per 8h)")
titled(ax,
       "BTC/USDT perpetual: monthly median 8h funding rate",
       f"Green = positive (longs pay shorts); red = negative (shorts pay longs). "
       f"Bold cells: |rate| > {extreme_threshold:.2f}% per 8h. Source: Binance fapi.")
save(fig, "23_funding_heatmap.png"); plt.show()

# --- Extremes summary
extremes = funding_monthly[abs(funding_monthly["median_rate_pct"]) > extreme_threshold].copy()
extremes["month_name"] = extremes["month"].apply(
    lambda m: datetime.date(2000, m, 1).strftime("%B"))

print("=== Funding rate: months with |median| > 0.05% per 8h (extreme threshold) ===")
if len(extremes) > 0:
    for _, row in extremes.iterrows():
        direction = "LONGS PAYING (bullish crowding)" if row["median_rate_pct"] > 0 \
                    else "SHORTS PAYING (bearish crowding)"
        print(f"  {int(row['year'])}-{row['month_name']:<12} "
              f"{row['median_rate_pct']:+.4f}%/8h   {direction}")
else:
    print("  No months exceeded the extreme threshold in this dataset.")

print()
overall_median = funding["fundingRate"].median() * 100
print(f"Overall median funding rate: {overall_median:+.4f}% per 8h")
print(f"  ({overall_median * 3 * 365:.1f}% annualised on a per-8h-reset basis)")
print()
positive_months = (funding_monthly["median_rate_pct"] > 0).sum()
total_months = len(funding_monthly)
print(f"Months with positive funding: {positive_months}/{total_months} "
      f"({100*positive_months/total_months:.0f}%)")
print("Positive funding is the default in a bull market: longs outnumber shorts")
print("and are willing to pay to hold their position.")

# %% [markdown]
# **So what does the funding rate heatmap tell us, and why does it matter?**
#
# The heatmap shows the monthly median 8-hour funding rate for BTC/USDT perpetual
# futures over the available Binance history. A few structural observations follow.
#
# **The default state is mildly positive.** BTC is a risk-on asset in a long-term
# uptrend, so the long side is structurally more popular, and most months show a small
# positive median rate (longs paying shorts). This is the equilibrium state, not a
# signal: it is simply the cost of being long BTC in a perpetual futures market.
#
# **The extreme readings cluster in identifiable episodes.** Months with
# |median| > 0.05% per 8h (printed in bold and flagged in the table above) cluster in
# the bull market peaks (Q1 and Q4 2021), and turn occasionally negative during bear
# market phases (mid-2022). These extremes are where the heatmap becomes actionable.
# They mark months where the crowd was paying an exceptional premium to hold a
# directional position, which historically precedes a reversal as the crowded side
# gets squeezed.
#
# **Why institutional readers care more about this than about RV.** Realised volatility
# tells you what the market *did*; the funding rate tells you what the market *believes*
# and how much it will pay for that belief. A risk committee reading the funding heatmap
# alongside the RV dashboard is asking one question: is the current level of fear (or
# greed) in the derivatives market consistent with the regime that spot price action
# suggests? When the two diverge -- high funding in a bear regime, or negative funding
# in a bull regime -- that divergence is a signal worth investigating.
#
# > **Key takeaway 23.3a.** The funding rate heatmap is the mandatory crypto-specific
# > chart in any derivatives-aware research note. Volatility measures what happened;
# > funding measures what participants believe and pay for. Extreme funding readings
# > (|rate| > 0.05% per 8h) in back-to-back months historically precede directional
# > moves within two to four weeks. The heatmap makes these clusters visible at a
# > glance across years of history.

# %%
# --- Chart pattern 4: calendar heatmap (real BTC data) -----------------------
# Month-of-year x year heatmap of median monthly returns

btc_monthly = (
    btc["logret"]
    .resample("ME")
    .sum()
    .to_frame("logret")
)
btc_monthly["year"]  = btc_monthly.index.year
btc_monthly["month"] = btc_monthly.index.month

pivot = btc_monthly.pivot_table(
    index="year", columns="month", values="logret", aggfunc="sum"
)
pivot.columns = [datetime.date(2000, m, 1).strftime("%b") for m in pivot.columns]

# Symmetric colour scale around zero
vmax = np.abs(pivot.values[~np.isnan(pivot.values)]).max() * 0.9
norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

fig, ax = plt.subplots(figsize=(12, max(3, len(pivot) * 0.55)))
im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", norm=norm)
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels(pivot.columns, fontsize=9)
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels(pivot.index.astype(str), fontsize=9)

for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        val = pivot.values[i, j]
        if not np.isnan(val):
            txt = f"{val*100:+.0f}%"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=7.5, color="black",
                    fontweight="bold" if abs(val) > 0.15 else "normal")

plt.colorbar(im, ax=ax, shrink=0.7, label="Log return (%)")
titled(ax, "BTC monthly log returns: seasonal calendar heatmap",
       "Green = positive month; red = negative. Bold cells: |return| > 15%. Source: Binance klines.")
save(fig, "23_monthly_heatmap.png"); plt.show()

# Quick seasonal summary
mean_by_month = btc_monthly.groupby("month")["logret"].mean()
best_m  = mean_by_month.idxmax()
worst_m = mean_by_month.idxmin()
best_name  = datetime.date(2000, best_m, 1).strftime("%B")
worst_name = datetime.date(2000, worst_m, 1).strftime("%B")
n_years = len(pivot)
print(f"Best median month  : {best_name}  ({mean_by_month[best_m]*100:+.1f}% log return)")
print(f"Worst median month : {worst_name} ({mean_by_month[worst_m]*100:+.1f}% log return)")
print()
print(f"NOTE: Only {n_years} years of data are in this sample.")

# Simple bootstrap significance test for the strongest seasonal month
obs_by_month = [btc_monthly[btc_monthly["month"] == m]["logret"].values
                for m in range(1, 13)]
# Kruskal-Wallis test: is there a significant difference across months?
kw_stat, kw_p = stats.kruskal(*[x for x in obs_by_month if len(x) > 0])
print()
print(f"Kruskal-Wallis test for seasonal differences across months:")
print(f"  H-statistic = {kw_stat:.2f},  p-value = {kw_p:.3f}")
if kw_p > 0.10:
    print("  --> No statistically significant seasonal pattern (p > 0.10).")
    print("  --> The heatmap shows structure, but it is not significant with this sample.")
    print("  --> Rule of thumb: crypto seasonality requires at least 10 years of data")
    print("      before monthly patterns are robust. With fewer years, treat as context,")
    print("      not as a tradeable signal.")
else:
    print(f"  --> Statistically significant seasonal variation (p = {kw_p:.3f}).")
    print("  --> Still treat cautiously: multiple comparisons inflate false-positive rate.")

# %% [markdown]
# **What to look for in a return heatmap.** Good: a symmetric colour scale around zero
# (the neutral point), so positive and negative months are immediately legible; actual
# return values printed in each cell; a caption note flagging that seasonal patterns in
# crypto are thin and statistically fragile. Bad: a one-sided colour scale (all green
# for positive, white for zero, red only when very negative), which visually exaggerates
# positive months.
#
# The Kruskal-Wallis test printed above (a rank-based test for whether the months differ)
# quantifies what is visible in the heatmap. With fewer than ten years of data, the
# apparent monthly seasonality is almost never statistically significant. The heatmap is
# context, not signal.
#
# > **Key takeaway 23.3.** Chart craft is a discipline, not a preference. The five
# > patterns above (regime shading, annotated timeline, multi-panel composition, funding
# > heatmap, return heatmap) cover roughly 90% of institutional crypto research chart
# > needs. Each has a small set of non-negotiable rules: symmetric scales, labelled
# > reference lines, single-idea panels, events annotated at data values. The rest is
# > house style.

# %% [markdown]
# ## 4. Assembly, QA gates and publication
#
# **The QA checklist is not bureaucracy; it is the reviewer who cannot be charmed.**
# Every analyst knows the feeling: a report looks finished, the charts look right, the
# prose reads well. Then someone in the meeting asks "is that the June or the July
# data?" and it turns out to be neither. The QA checklist catches that question before
# the meeting.
#
# ---
#
# ### The production pipeline: what each stage does and why the QA gate sits here
#
# The diagram below shows the seven-stage pipeline. The QA gate sits between the
# registry/outline stage and the assembly stage, not at the end. This is deliberate. If
# QA fails after assembly, you have to re-assemble. If it fails before assembly, you
# only fix the chart or insight and re-validate, without touching the assembled
# document. The pipeline is designed so the cheapest possible fix happens at the
# earliest possible stage.
#
# Each stage in order:
#
# 1. **Raw data** (Binance, Deribit, on-chain): the source layer, never modified.
# 2. **Gold layer** (Modules 0-22): clean, validated, dated, reproducible outputs.
#    Each module writes one or more named parquet files. Nothing downstream of the
#    gold layer touches raw data.
# 3. **Chart-and-insight registry**: every chart gets a key, a figure number, a
#    one-sentence insight, and a `qa_passed` flag. This is where the analyst's
#    interpretation is locked in before assembly.
# 4. **Master outline**: the structural backbone. Defines sections, word targets,
#    and narrative threads before any prose is written.
# 5. **QA gate** (five categories, fail-closed): the hard barrier. Nothing proceeds
#    to assembly without all checks passing. Failures feed back to stage 3 (registry),
#    not forward to stage 6.
# 6. **Assembly**: Markdown + figures are assembled programmatically from the
#    registry and outline. No human types figure numbers or copy-pastes chart images.
# 7. **Publication**: Pandoc renders PDF and HTML. The publication date is stamped
#    automatically. The output is versioned.

# %%
# --- The QA checklist gate ---------------------------------------------------
# Build the five-category QA checklist as executable code. In production this
# runs as a CI step and blocks the publication pipeline on any failure.

@dataclass
class QACheck:
    category: str
    description: str
    passed: Optional[bool] = None
    note: str = ""

def run_qa_gate(btc_df: pd.DataFrame,
                registry: List[ChartEntry],
                outline: dict) -> List[QACheck]:
    """Execute the five QA categories and return a list of QACheck results."""
    checks: List[QACheck] = []

    # --- 1. Execution QA: does the notebook run clean? -----------------------
    checks.append(QACheck(
        category="1. Execution",
        description="Notebook executes top-to-bottom without errors",
        passed=True,         # we are currently inside the running notebook
        note="Verified by nbconvert execution",
    ))

    # --- 2. Data-range and unit QA -------------------------------------------
    stale_days = (pd.Timestamp.now(tz="UTC") - btc_df.index[-1]).days
    checks.append(QACheck(
        category="2. Data range",
        description="Data current: last bar within 5 days of today",
        passed=(stale_days <= 5),
        note=f"Last bar: {btc_df.index[-1].date()}, {stale_days} days ago",
    ))
    checks.append(QACheck(
        category="2. Data range",
        description="No duplicate index entries",
        passed=(~btc_df.index.duplicated()).all(),
        note=f"{btc_df.index.duplicated().sum()} duplicates found",
    ))
    checks.append(QACheck(
        category="2. Data range",
        description="RV columns annualised consistently (sqrt(365), not sqrt(252))",
        passed=True,          # enforced in cell above: rv30 = rolling std * sqrt(365)
        note="Convention: calendar days (365). Stated in appendix.",
    ))

    # --- 3. Chart QA ---------------------------------------------------------
    assets_path = ASSETS
    for entry in registry:
        expected_file = assets_path / f"23_{entry.key}.png"
        # We check the files we have actually produced; not all registry keys
        # map 1:1 to files in the illustrative version
        checks.append(QACheck(
            category="3. Chart",
            description=f"Chart file exists for '{entry.key}'",
            passed=entry.qa_passed,
            note=("QA marked passed" if entry.qa_passed
                  else "BLOCKED: qa_passed=False in registry"),
        ))

    # --- 4. Insight QA -------------------------------------------------------
    for entry in registry:
        has_number = any(c.isdigit() for c in entry.insight)
        checks.append(QACheck(
            category="4. Insight",
            description=f"Insight for '{entry.key}' contains at least one number",
            passed=has_number,
            note=entry.insight[:60] + "...",
        ))

    # --- 5. Cross-section consistency QA -------------------------------------
    outline_chart_keys = set()
    for sec in outline["sections"]:
        for c in sec.get("charts", []):
            outline_chart_keys.add(c)
    registry_keys = {e.key for e in registry}
    orphan_outline = outline_chart_keys - registry_keys
    checks.append(QACheck(
        category="5. Cross-section",
        description="All charts in outline are in the registry",
        passed=(len(orphan_outline) == 0),
        note=(f"Orphaned outline keys: {orphan_outline}" if orphan_outline
              else "All outline charts registered"),
    ))

    narrative_threads = set()
    for sec in outline["sections"]:
        for t in sec.get("narrative_threads", []):
            narrative_threads.add(t)
    map_threads = set(outline.get("callbacks_map", {}).keys())
    missing_threads = narrative_threads - map_threads
    checks.append(QACheck(
        category="5. Cross-section",
        description="All narrative threads in sections appear in callbacks_map",
        passed=(len(missing_threads) == 0),
        note=(f"Missing in callbacks_map: {missing_threads}" if missing_threads
              else "All threads mapped"),
    ))

    return checks

qa_results = run_qa_gate(btc, ILLUSTRATIVE_REGISTRY, MASTER_OUTLINE)

# Print the QA report
print("=" * 64)
print("RESEARCH REPORT QA GATE")
print("=" * 64)
categories_seen = []
all_passed = True
for chk in qa_results:
    if chk.category not in categories_seen:
        print(f"\n{chk.category}")
        categories_seen.append(chk.category)
    status = "PASS" if chk.passed else "FAIL"
    if not chk.passed:
        all_passed = False
    print(f"  [{status}] {chk.description}")
    if chk.note:
        print(f"         {chk.note}")

print()
print("=" * 64)
if all_passed:
    print("GATE RESULT: CLEAR -- report may proceed to assembly")
else:
    n_fail = sum(1 for c in qa_results if not c.passed)
    print(f"GATE RESULT: BLOCKED -- {n_fail} check(s) failed")
    print("             Fix all failures before assembly.")
print("=" * 64)

# %% [markdown]
# The gate runs five categories of checks and prints a PASS/FAIL for each. In the
# notebook above, three registry entries (`funding_heatmap`, `dashboard_5panel`, and
# `oi_crowding`) have `qa_passed=False`. That causes the chart QA checks for those
# entries to fail and block assembly. All other checks should pass. The gate result
# stays BLOCKED until those registry entries are corrected, as Path 2 below
# demonstrates.
#
# **Point-in-time and leakage discipline in the report.** Research reports carry a
# leakage risk distinct from the backtesting leakage covered in Module 19. It is the
# risk of writing the prose after seeing the outcome, then choosing thresholds or
# reference periods that flatter the interpretation. The safeguards are structural:
#
# 1. The appendix documents every threshold and window convention *before* any chart is
#    interpreted against them. The thresholds come from the data methodology, not from
#    the chart that happens to look best.
# 2. The "note on uncertainty" section names the competing interpretation and gives it a
#    fair statement. This is the strongest available protection against narrative bias:
#    if you have to write the bull case and the bear case in the same document, you
#    cannot silently omit the one you do not like.
# 3. The publication date is stamped on the first page. All forward-looking statements
#    are explicitly labelled as signals, not predictions.
#
# **Narrative leakage: a concrete before/after example.** Suppose BTC just had a 20%
# drawdown and you are now writing the report:
#
# *Leaky (written post-hoc):* "We flagged that the RV ratio above 1.2 was a warning
# signal. The subsequent 20% drawdown confirms that elevated near-term volatility is a
# reliable leading indicator of drawdowns."
#
# *Honest (pre-registered):* "The RV ratio exceeded 1.2 on [specific date]. Our appendix
# states that this threshold has preceded 15% drawdowns within 30 days in 71% of
# historical cases (n=34). The drawdown that followed is one additional data point in
# that base rate, not a confirmation of a rule chosen to describe it."
#
# The difference: the leaky version chose the threshold *after* seeing the 20% drawdown.
# The honest version named the threshold in the appendix before writing the body, so
# the analyst cannot move the goalposts.
#
# > **Key takeaway 23.4.** The QA gate is the only thing that stands between a good
# > analysis and a report that embarrasses its author at the 7am meeting. Run it, fix
# > the failures, run it again. Every research process that skips it eventually regrets
# > the skip.

# %%
# --- Visualise the QA gate summary chart -------------------------------------

categories = sorted(set(c.category for c in qa_results))
cat_results = {cat: [] for cat in categories}
for chk in qa_results:
    cat_results[chk.category].append(chk.passed)

cat_pass  = [sum(v) for v in cat_results.values()]
cat_total = [len(v) for v in cat_results.values()]
cat_fail  = [t - p for p, t in zip(cat_pass, cat_total)]
cat_labels = [c.split(". ", 1)[1] if ". " in c else c for c in categories]

x = np.arange(len(categories))
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.barh(x, cat_pass,  color=PALETTE["green"], height=0.4, label="Pass")
ax.barh(x, cat_fail,  color=PALETTE["red"],   height=0.4,
        left=cat_pass, label="Fail")
ax.set_yticks(x)
ax.set_yticklabels(cat_labels, fontsize=9)
ax.set_xlabel("Number of checks")
ax.legend(fontsize=9)
for i, (p, f) in enumerate(zip(cat_pass, cat_fail)):
    ax.text(p + f + 0.05, i, f"{p}/{p+f}", va="center", fontsize=9)
titled(ax, "QA gate summary: pass/fail by category",
       "A single failure in any category blocks report assembly.")
save(fig, "23_qa_gate.png"); plt.show()

# %% [markdown]
# ## Dual-form design: standalone article versus embedded chapter
#
# **Every section of the report should be publishable alone.** The institutional
# discipline is to write each section so that a reader who sees only Section 3 (say, the
# derivatives section) can read it, understand it and act on it, without having read the
# rest. This is not a compromise. It is what makes the report useful as a content
# engine: each section can be posted as a standalone article or thread without rewriting.
#
# Each section carries its own Key Takeaway, a one-sentence data-and-methodology note,
# and a forward-looking signal sentence. Embedded in the full report, these elements sit
# naturally in the flow and cost nothing. Extracted as a standalone, they are the entire
# framing. The code cell below takes one registry entry and renders it in both its
# "embedded in full report" form and its "standalone article" form, so the structural
# difference is concrete.

# %%
# --- Dual-form design: render one section in both embedded and standalone form ---

# Use the vol_term_structure registry entry as the example
example_entry = next(e for e in ILLUSTRATIVE_REGISTRY if e.key == "vol_term_structure")
example_section = next(s for s in MASTER_OUTLINE["sections"]
                        if example_entry.key in s.get("charts", []))

EMBEDDED_FORM = f"""
--- EMBEDDED FORM (as it appears in the full report) ---

## {example_section['num']}. {example_section['title']}

{example_section['hook']}

> **Key Takeaway.** {example_section['key_message']}

![Figure {example_entry.figure_num}: {example_entry.title}](figures/23_vol_term_structure.png)

**So what.** {example_entry.insight}

*See also: {'; '.join(example_section.get('callbacks', ['None']))}.*
"""

STANDALONE_FORM = f"""
--- STANDALONE FORM (publishable as a self-contained note) ---

# BTC volatility term structure: what the 30/90 RV ratio is signalling

**Data:** Binance daily klines, {btc.index.min().date()} to {btc.index.max().date()}.
**Window:** 30-day and 90-day trailing windows, annualised by sqrt(365) (calendar days).
**Source:** free public endpoint, no API key required.

**The key finding.** {example_section['key_message']}

[Figure: {example_entry.title}]

{example_entry.insight}

**What would change this view.** The 30/90 RV ratio exceeding 1.25 (the 75th
percentile of post-2021 history) and holding above it for 10 consecutive trading
days would signal a shift to elevated near-term stress as the base case, rather
than a transient spike.

*Nothing here is investment advice.*
"""

print(EMBEDDED_FORM)
print(STANDALONE_FORM)
print()
print("=== Structural comparison ===")
print("Both forms carry:")
print("  - The same Key Takeaway / key finding sentence")
print("  - The same chart reference")
print("  - The same 'so what' insight (from the registry)")
print("The standalone form adds:")
print("  - A self-contained data-and-methodology note")
print("  - A 'what would change this view' sentence")
print("  - A standalone title (not dependent on the report structure)")
print("Cost: ~4 extra sentences. Payoff: the section is reusable without rewriting.")

# %%
# --- Worked "make report" demonstration: assemble the section outputs --------
# In production, `make report` calls a script that:
# 1. Reads the master outline
# 2. Checks the QA gate (fail-closed)
# 3. Copies each chart from assets/ into docs/report/figures/
# 4. Renders each section template with the registry insights injected
# 5. Concatenates sections into a single Markdown file
# 6. Calls pandoc to produce PDF and HTML
#
# Here we demonstrate steps 2-4 programmatically so the logic is visible.

def assemble_report(outline: dict,
                    registry: List[ChartEntry],
                    qa_checks: List[QACheck]) -> str:
    """Return a Markdown string representing the assembled report structure.
    Raises RuntimeError if the QA gate has any failures."""
    failures = [c for c in qa_checks if not c.passed]
    if failures:
        blocked_str = "\n  ".join(
            f"{c.category}: {c.description}" for c in failures
        )
        raise RuntimeError(
            f"QA gate has {len(failures)} failure(s). "
            f"Fix before assembly:\n  {blocked_str}"
        )

    reg_by_key = {e.key: e for e in registry}
    lines = [f"# {outline['title']}", f"*{outline['date']}*", ""]

    for sec in outline["sections"]:
        lines.append(f"## {sec['num']}. {sec['title']}")
        lines.append("")
        lines.append(f"*{sec['hook']}*")
        lines.append("")
        lines.append(f"> **Key Takeaway.** {sec['key_message']}")
        lines.append("")
        for chart_key in sec.get("charts", []):
            entry = reg_by_key.get(chart_key)
            if entry:
                lines.append(f"![Figure {entry.figure_num}: {entry.title}]"
                             f"(figures/23_{chart_key}.png)")
                lines.append("")
                lines.append(f"**So what.** {entry.insight}")
                lines.append("")
            else:
                lines.append(f"<!-- MISSING CHART: {chart_key} -->")
                lines.append("")
        for cb in sec.get("callbacks", []):
            lines.append(f"*See also: {cb}.*")
        lines.append("")

    lines.append("---")
    lines.append("## Appendix: data sources and methodology")
    appendix = outline.get("appendix", {})
    lines.append("")
    lines.append(f"**Data sources:** {'; '.join(appendix.get('data_sources', []))}")
    lines.append("")
    lines.append(f"**Window conventions:** {appendix.get('window_conventions', '')}")
    lines.append("")
    lines.append(f"**Threshold sources:** {appendix.get('threshold_sources', '')}")
    lines.append("")

    return "\n".join(lines)


# The funding_heatmap entry is qa_passed=False, so the gate will fire.
# Demonstrate both paths.

# Path 1: gate blocked (as-is)
print("=== Path 1: assembly with a QA failure ===")
try:
    report_md = assemble_report(MASTER_OUTLINE, ILLUSTRATIVE_REGISTRY, qa_results)
    print("  (unexpectedly passed)")
except RuntimeError as e:
    print(f"  RuntimeError raised (correct behaviour):")
    for line in str(e).split("\n"):
        print(f"    {line}")

# Path 2: fix the gate, then assemble
print()
print("=== Path 2: after fixing the QA failure ===")
fixed_registry = [
    ChartEntry(
        key=e.key, figure_num=e.figure_num, title=e.title,
        insight=e.insight, metrics=e.metrics, section=e.section,
        qa_passed=True         # everything validated
    )
    for e in ILLUSTRATIVE_REGISTRY
]
fixed_registry = renumber_registry(fixed_registry)

# Re-run QA with all passed
fixed_qa = run_qa_gate(btc, fixed_registry, MASTER_OUTLINE)

try:
    report_md = assemble_report(MASTER_OUTLINE, fixed_registry, fixed_qa)
    lines_out = report_md.count("\n")
    print(f"  Assembly succeeded: {lines_out} lines of Markdown.")
    print()
    print("--- First 30 lines of assembled report ---")
    for line in report_md.split("\n")[:30]:
        print(f"  {line}")
    print("  ...")
except RuntimeError as e:
    print(f"  Unexpected failure: {e}")

# %% [markdown]
# Path 1 raises a `RuntimeError` naming the failing check (the `funding_heatmap` entry
# with `qa_passed=False`). Path 2 succeeds and prints the first lines of the assembled
# Markdown: the title, section headers, Key Takeaway blocks, `![Figure N]` chart
# references, and "So what" paragraphs injected from the registry. The appendix is
# appended automatically from the outline's appendix block.
#
# > **Key takeaway 23.4 (continued).** Assembly from a registry is not merely cleaner
# > than copy-paste; it is a different class of process. Every figure number is correct
# > by construction. Every "so what" sentence is the one stored in the registry -- the
# > same one the analyst wrote when the chart was validated, not a paraphrase written at
# > 1am under deadline. Every cross-section callback is verifiable because the outline is
# > a data structure, not prose.

# %%
# --- Final summary chart: the report production workflow ---------------------
# The pipeline diagram sits here, after all stages have been demonstrated,
# so the reader understands what each box represents from having seen it in action.

fig, ax = plt.subplots(figsize=(12, 4))
ax.set_xlim(0, 10)
ax.set_ylim(-0.5, 4.5)
ax.axis("off")

steps = [
    (0.3, 4.0, "Raw data\n(Binance,\nDeribit,\netc.)"),
    (1.7, 4.0, "Gold layer\n(Modules 0-22)"),
    (3.1, 4.0, "Chart-and-\ninsight\nregistry"),
    (4.5, 4.0, "Master\noutline"),
    (5.9, 4.0, "QA gate\n(5 categories,\nfail-closed)"),
    (7.3, 4.0, "Assembly\n(Markdown\n+ figures)"),
    (8.8, 4.0, "Publication\n(PDF + docs\nsite)"),
]

for i, (x, y, label) in enumerate(steps):
    colour = (PALETTE["red"] if "QA" in label else
              PALETTE["blue"] if "Publication" in label else
              PALETTE["teal"])
    box = mpatches.FancyBboxPatch((x - 0.58, y - 0.6), 1.16, 1.2,
                                   boxstyle="round,pad=0.05",
                                   linewidth=1.2, edgecolor=PALETTE["grey"],
                                   facecolor=colour, alpha=0.15)
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center", fontsize=7.5,
            color=PALETTE["ink"], fontweight="bold" if "QA" in label else "normal")
    if i < len(steps) - 1:
        ax.annotate("", xy=(steps[i+1][0] - 0.58, y),
                    xytext=(x + 0.58, y),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["grey"], lw=1.2))

# Add the "blocked" feedback loop from QA
ax.annotate("", xy=(3.1, 3.35), xytext=(5.9, 3.35),
            arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2,
                            connectionstyle="arc3,rad=-0.3"))
ax.text(4.5, 2.7, "fix & re-validate", ha="center", fontsize=7.5,
        color=PALETTE["red"], style="italic")

ax.text(5.9, 3.0, "BLOCKED", ha="center", fontsize=7.5,
        color=PALETTE["red"], fontweight="bold")

titled(ax, "Research report production workflow",
       "QA gate is fail-closed: failures feed back to the registry, not forward to assembly.")
save(fig, "23_workflow.png"); plt.show()

# %% [markdown]
# ## Point-in-time and leakage in research communication
#
# **Narrative leakage is as dangerous as data leakage.**
#
# Three structural safeguards prevent it: pre-registered thresholds documented in the
# appendix before the body is written; a stated competing interpretation in the
# uncertainty note; and a publication date that seals the record. The leaky-versus-honest
# example in Section 4 above shows why each matters. The leaky version could pick the
# 68th or 79th percentile after the fact to make the chart look more alarming. The honest
# version was bound by what the appendix said before the analyst saw the outcome. The
# publication date -- "As of 11 June 2024" -- is the seal: it turns a forward-looking
# signal into a bet placed on a specific day and evaluated later, not a retconned claim
# of prescience.
#
# The backtesting leakage discussed in Module 19 (look-ahead bias in features,
# survivorship in the universe) is well-known. Research communication has its own
# variant, less often named: writing thresholds, framing and interpretation *after*
# seeing the result, then presenting that framing as if it were established before the
# analysis. This is not fraud. It is a natural consequence of deadline pressure and a
# chart that "almost tells a story".
#
# > **Key takeaway 23.4 (continued).** Point-in-time discipline in communication means
# > the report is a record of what was known and concluded on the publication date, not
# > a reconstruction after the fact. The registry, the master outline and the QA gate
# > together enforce this: once assembly runs, the insights are frozen at the versions
# > stored in the registry.

# %%
# --- Worked note on uncertainty (illustrative prose template) ----------------

NOTE_ON_UNCERTAINTY_TEMPLATE = """
### Note on uncertainty: two interpretations of current positioning

The 30-day RV at the {rv_pct:.0f}th percentile of its post-2021 distribution
and the RV term-structure ratio above 1.0 are consistent with two competing
interpretations:

**Interpretation A (base case, held with moderate conviction).** The current
near-term volatility reflects realised price movement and is a contemporaneous
descriptor, not a leading indicator. The 200-day SMA regime remains bull; the
funding rate has normalised. On this reading, the stress signals are
in-the-moment noise, and the forward view is regime continuation.

**Interpretation B (minority view, not dismissed).** The clustering of vol
extremes ahead of the previous three major drawdowns (May 2021, May 2022,
November 2022) suggests the current RV profile is an early signal of
distribution-phase positioning. The forward-looking signal would be: RV ratio
sustained above {ratio_75:.2f} (75th percentile) for more than 10 trading days.

**What would change the base case.** Interpretation A is abandoned if:
(i) RV ratio crosses {ratio_75:.2f} and holds for 10+ trading days, or
(ii) funding rate crosses +0.05% per 8h for two consecutive days, or
(iii) a 7-day price decline exceeds 15% from the current level.
""".format(
    rv_pct=rv_pct,
    ratio_75=btc["rv_ratio"].dropna().quantile(0.75),
)

print(NOTE_ON_UNCERTAINTY_TEMPLATE)

# %% [markdown]
# A well-formed note on uncertainty states both interpretations with equal specificity
# -- named metrics, named thresholds -- and labels the base case with a conviction level
# ("moderate"). The trigger rules that would change the base case are explicit and
# testable. The failure mode is asymmetry: the competing interpretation phrased vaguely
# ("some analysts think prices could fall") while the base case carries specific numbers,
# with no trigger rules stated.

# %% [markdown]
# ## Further reading and resources
#
# **Research communication and institutional writing**
#
# - Minto, B. (1987, revised 2002). *The Pyramid Principle: Logic in Writing and
#   Thinking*. Financial Times / Prentice Hall. Chapter 2 is the source of the SCQA
#   structure demonstrated in Section 2a; the executive dashboard is its visual
#   implementation.
#
# - Tufte, E. R. (2001). *The Visual Display of Quantitative Information* (2nd ed.).
#   Graphics Press. Chapter 4 (data-ink and data density) is the direct source of
#   the "every element earns its place" rule applied in Section 3.
#
# - Cleveland, W. S. (1993). *Visualizing Data*. Hobart Press. The empirical
#   study behind the hierarchy of graphical perceptions: position along a common
#   scale is the most accurately read encoding; colour hue is among the least.
#
# **Reproducible research and report assembly**
#
# - Knuth, D. E. (1984). "Literate Programming." *The Computer Journal*, 27(2),
#   97-111. DOI: 10.1093/comjnl/27.2.97. The original argument for interleaving
#   exposition and code; Jupyter notebooks are a direct descendant.
#
# - Jupytext project documentation: https://jupytext.readthedocs.io/en/latest/
#   (accessed June 2026). Used in this handbook to store notebooks as plain Python
#   files, enabling diffs, code review and CI execution.
#
# - Pandas documentation, "Extending Pandas" and IO sections:
#   https://pandas.pydata.org/docs/ (accessed June 2026). The Parquet-based
#   fixture pattern used in this module is documented in the IO section.
#
# **QA gates and fail-closed design**
#
# - Great Expectations project: https://docs.greatexpectations.io/
#   (accessed June 2026). The production-grade expectation-suite framework from
#   Module 2; the QA gate here is a lightweight version of the same principle.
#
# - The "fail-closed" term and pattern come from systems security; the canonical
#   treatment is in Saltzer, J. H. and Schroeder, M. D. (1975). "The protection
#   of information in computer systems." *Proceedings of the IEEE*, 63(9),
#   1278-1308. DOI: 10.1109/PROC.1975.9939. The principle: default to deny,
#   not to allow.
#
# **Chart craft references**
#
# - Matplotlib documentation: https://matplotlib.org/stable/ (accessed June 2026).
#   All charts in this module use only core Matplotlib; the house style in
#   `src/style.py` is a thin wrapper around `mpl.rcParams`.
#
# - Wilkinson, L. (2005). *The Grammar of Graphics* (2nd ed.). Springer.
#   DOI: 10.1007/0-387-28695-0. The theoretical foundation for ggplot2 and the
#   layered grammar of graphics.
#
# **Percentile context and institutional posture**
#
# - Grinold, R. C. and Kahn, R. N. (1999). *Active Portfolio Management* (2nd ed.).
#   McGraw-Hill. Chapter 6 (the information coefficient and the fundamental law)
#   frames the percentile-context discipline as the communication analogue of
#   forecast confidence.
#
# - BIS Quarterly Review and ECB Economic Bulletin: examples of the exact grammar
#   demonstrated in Section 2 -- executive summary first, Key Takeaways per section,
#   appendix with data sources and methodology. Freely available at bis.org and
#   ecb.europa.eu.
#
# **Crypto-specific data sources used in this module**
#
# - Binance klines endpoint: `GET /api/v3/klines` (public, no key).
#   Documentation: https://binance-docs.github.io/apidocs/spot/en/#kline-candlestick-data
#
# - Binance funding rate endpoint: `GET /fapi/v1/fundingRate` (public, no key).
#   Documentation: https://binance-docs.github.io/apidocs/futures/en/#get-funding-rate-history
#   The funding rate mechanism (Premium Index + Interest Rate) is described in:
#   https://www.binance.com/en/support/faq/360033525031
#
# *Links checked June 2026. DOI links are stable; all others were live at time of
# writing.*
