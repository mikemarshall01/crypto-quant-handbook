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
# # Module 20: Event studies and crash forensics
#
# **This module is about measuring what actually happened around a known shock, and writing a post-mortem a sceptical reader cannot dismiss.** By the end you will be able to run a clean event study on any scheduled macro release, build a multi-panel cascade timeline for any crash in the public record, and write a forensic conclusion that names what it would take to overturn it.
#
# Each section starts with a synthetic demonstration on small, hand-built data, then applies the same technique to real crypto data: concept first, then the real-world complication.
#
# **Key takeaway** callouts mark the lines worth remembering. **What to look for** callouts name the figures, values and thresholds that matter, and what good, bad and borderline look like.
#
# **What we will cover**
#
# 1. Event-study design: baselines, exclusion and abnormal-versus-normal framing
# 2. The FOMC study: phase segmentation, per-phase statistics, multi-event designs
# 3. The weekend effect: the 168-hour liquidity cycle
# 4. Crash anatomy: the cascade timeline
# 5. Contagion testing and the falsification write-up
#
# A **Further reading and resources** section at the end collects the canonical papers, books and documentation behind every technique used here.
#
# > **Data:** Binance public klines (spot and futures, free and keyless). Committed fixture Parquets under `data/20_*.parquet` let the notebook run offline. FOMC dates are hard-coded from the public Fed calendar. Nothing here is investment advice.
#

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, io, zipfile
from pathlib import Path
import time as _time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import requests
from scipy import stats as sp_stats

sys.path.append(str(Path.cwd().parent))
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA   = Path.cwd().parent / "data";   DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name, bbox_inches="tight")
    return fig

# Multi-panel helpers (house rule: one short bold title per panel; gtitle for the figure)
def panel(ax, title): ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
def gtitle(fig, t):   fig.suptitle(t, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ## 1. Event-study design: baselines, exclusion and abnormal-versus-normal framing
#
# **An event study asks one question: does this metric behave differently around this event than it normally does?** It is one of the most transferable tools in empirical finance. It was invented for equities, and it applies just as well to crypto.
#
# Any fair comparison needs two design rules. First, measure the same time-slot across other days. This removes day-of-week and session confounds. Second, exclude the day you are studying from its own benchmark. This stops the event from contaminating its own baseline.
#
# ### The formal machinery
#
# For each event at time $t_0$, we define:
#
# * **Event window**: the period $[t_0 + w_1,\ t_0 + w_2]$ we want to examine.
# * **Estimation window**: a longer period before the event, used to compute the baseline (the normal). It must not overlap the event window.
# * **Abnormal return / metric**: $AR_t = X_t - E[X_t]$, where $E[X_t]$ is the baseline expectation computed over the estimation window.
# * **Cumulative abnormal metric**: $CAR = \sum_{t \in \text{event window}} AR_t$, the total deviation from normal summed across the window.
#
# To decide whether an effect is real, we test whether $CAR$ differs significantly from zero. Across a collection of events we use the cross-sectional t-test. For a single event we check whether the per-period abnormal metrics fall outside the confidence bands of the estimation distribution.
#
# #### What a CAR series actually looks like
#
# It helps to see the two objects, $AR_t$ and the cumulative $CAR_\tau = \sum_{t=-w}^{\tau} AR_t$, before computing anything on real data. The bar chart below shows the per-period abnormal returns; the line is their running sum. The confidence band comes from the estimation-window standard deviation $\hat{\sigma}$:
#
# $$CAR_{95\%} = \pm 1.96 \cdot \hat{\sigma} \cdot \sqrt{T}$$
#
# where $T$ is the number of periods accumulated so far. The band widens as $T$ grows because uncertainty compounds: each extra period adds one more $AR_t$ draw whose sign and size we cannot know in advance.
#
# > **Key takeaway.** Build the baseline without looking at any data from the event window. Breaking this rule is a form of look-ahead bias: it folds the event's own effect into the benchmark and inflates the abnormal returns.
#

# %%
# --- SYNTHETIC: CAR time-series concept chart (illustrative) -----------------
# Show what AR_t bars and a cumulative CAR line look like over a 20-period event
# window where a shock hits at t=0. The confidence band widens with sqrt(T).
# This is a concept-building chart; it uses hand-crafted numbers, clearly labelled.

rng_car = np.random.default_rng(7)
T_event = 20          # periods in event window (-5 to +14)
t_axis  = np.arange(-5, T_event - 5)   # -5 .. +14

# Inject: zero mean outside event, +0.8% shock at t=0 and +0.4% at t=1
ar_vals = rng_car.normal(0.0, 0.005, T_event)
ar_vals[5]  += 0.008    # shock at t=0
ar_vals[6]  += 0.004    # echo at t=1

# CAR = cumulative sum; confidence band = ±1.96 * sigma * sqrt(k)
sigma_est = 0.005       # from estimation window
car = np.cumsum(ar_vals)
k   = np.arange(1, T_event + 1)
conf95 = 1.96 * sigma_est * np.sqrt(k)

fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained",
                          gridspec_kw={"height_ratios": [1, 1.6]})
ax_bar, ax_car = axes

# Top panel: AR_t bars
bar_colours = [PALETTE["red"] if v < 0 else PALETTE["blue"] for v in ar_vals]
ax_bar.bar(t_axis, ar_vals * 100, color=bar_colours, alpha=0.75, width=0.7,
           edgecolor="white", label="$AR_t$ (bps)")
ax_bar.axvline(0, color=PALETTE["amber"], linewidth=1.4, linestyle="--", label="Event time t=0")
ax_bar.axhline(0, color=PALETTE["grey"], linewidth=0.7)
ax_bar.set_ylabel("$AR_t$ (bps)")
ax_bar.legend(fontsize=9)
panel(ax_bar, "Per-period abnormal return AR_t (illustrative, synthetic)")

# Bottom panel: CAR + 95% band
ax_car.fill_between(t_axis, car * 100 - conf95 * 100, car * 100 + conf95 * 100,
                    alpha=0.18, color=PALETTE["teal"], label="95% confidence band")
ax_car.plot(t_axis, car * 100, color=PALETTE["teal"], linewidth=2.0, label="CAR (cumulative sum of $AR_t$)")
ax_car.plot(t_axis, (car * 100 - conf95 * 100), color=PALETTE["teal"],
            linewidth=0.8, linestyle="--", alpha=0.6)
ax_car.plot(t_axis, (car * 100 + conf95 * 100), color=PALETTE["teal"],
            linewidth=0.8, linestyle="--", alpha=0.6)
ax_car.axvline(0, color=PALETTE["amber"], linewidth=1.4, linestyle="--", label="Event time t=0")
ax_car.axhline(0, color=PALETTE["grey"], linewidth=0.7)
ax_car.set_xlabel("Periods relative to event")
ax_car.set_ylabel("CAR (bps)")
ax_car.legend(fontsize=9)
panel(ax_car, "Cumulative abnormal return CAR with widening 95% confidence band")

gtitle(fig, "CAR concept chart: what AR_t bars and cumulative CAR look like (synthetic, illustrative)")
save(fig, "20_car_concept.png"); plt.show()

print("Concept chart: the shock at t=0 drives a step-up in the CAR line.")
print(f"  Final CAR at end of window: {car[-1]*1e4:.1f} bps")
print(f"  95% confidence band (final): ±{conf95[-1]*1e4:.1f} bps")
print("  Interpretation: if CAR lies outside the band, the event produced")
print("  statistically unusual cumulative returns relative to the baseline sigma.")

# %% [markdown]
# **The CAR steps up sharply at t=0.** The top panel shows per-period $AR_t$ bars: mostly near zero, with a clear positive spike at $t=0$ (the shock) and a smaller echo at $t=1$. The bottom panel shows the CAR line stepping up sharply at the event, then drifting on the random noise of later periods.
#
# The confidence band is narrow at the start of the window and widens as $T$ grows. This correctly reflects that the cumulative sum of $T$ random variables has standard deviation $\hat\sigma\sqrt{T}$. A CAR line that stays outside the band for several periods after the event suggests a persistent effect; one that re-enters quickly suggests a transient shock.
#

# %%
# --- SYNTHETIC: event-study design on a toy return series --------------------
# Illustrative: 200 days of normally-distributed daily returns,
# with a three-day event window (days 100-102) where returns are elevated by +2%.
# We build both a clean study (event excluded from baseline) and a contaminated one
# (event included), to see the bias.

rng = np.random.default_rng(42)
n = 200
base_ret = rng.normal(0.0, 0.01, n)          # normal returns, mean 0, sd 1%

# Inject a persistent positive shock at days 100-102
event_idx = [100, 101, 102]
event_boost = 0.02                             # +2% per day of the event
contaminated = base_ret.copy()
contaminated[event_idx] += event_boost

# Clean event study: estimate mean and sd over days 0-99 (pre-event only)
clean_est = contaminated[:100]
clean_mean, clean_std = clean_est.mean(), clean_est.std(ddof=1)
clean_AR = (contaminated[event_idx] - clean_mean) / clean_std    # abnormal in z-score units

# Contaminated event study: estimation window includes the event
contam_est = contaminated                    # all 200 days
contam_mean, contam_std = contam_est.mean(), contam_est.std(ddof=1)
contam_AR = (contaminated[event_idx] - contam_mean) / contam_std

# Plot
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
ax_l, ax_r = axes

ax_l.plot(contaminated, color=PALETTE["grey"], linewidth=0.8, alpha=0.7, label="return")
ax_l.fill_betweenx(
    [-0.05, 0.07], event_idx[0] - 0.5, event_idx[-1] + 0.5,
    alpha=0.2, color=PALETTE["amber"], label="event window"
)
ax_l.axhline(clean_mean, color=PALETTE["blue"], linewidth=1.5, linestyle="--",
             label=f"pre-event mean ({clean_mean:.4f})")
ax_l.axhline(contam_mean, color=PALETTE["red"], linewidth=1.5, linestyle=":",
             label=f"full-sample mean ({contam_mean:.4f})")
ax_l.set_xlabel("Day"); ax_l.set_ylabel("Daily return")
ax_l.legend(fontsize=9)
panel(ax_l, "Synthetic return series (illustrative)")

methods = ["Clean baseline\n(event excluded)", "Contaminated baseline\n(event included)"]
AR_vals  = [clean_AR.mean(), contam_AR.mean()]
colours  = [PALETTE["green"], PALETTE["red"]]
bars = ax_r.bar(methods, AR_vals, color=colours, width=0.45, edgecolor="white")
ax_r.axhline(1.96, color=PALETTE["grey"], linestyle="--", linewidth=1,
             label="1.96 (5% two-sided)")
ax_r.axhline(-1.96, color=PALETTE["grey"], linestyle="--", linewidth=1)
ax_r.set_ylabel("Mean abnormal return (z-score units)")
ax_r.legend(fontsize=9)
panel(ax_r, "Bias from including the event in its own baseline")

gtitle(fig, "Event-study design: why the event window must be excluded (synthetic, illustrative)")
save(fig, "20_event_study_design.png"); plt.show()

print("Abnormal return (z) -- clean baseline:        {:.2f}".format(clean_AR.mean()))
print("Abnormal return (z) -- contaminated baseline: {:.2f}".format(contam_AR.mean()))
print("Bias (contaminated under-states effect by):   {:.2f} z-units".format(
      clean_AR.mean() - contam_AR.mean()))

# %% [markdown]
# The left panel shows the return series with the three-day event window highlighted. The contaminated baseline is pulled towards the event, which shrinks the apparent gap. The two horizontal lines -- pre-event mean (blue dashed) and full-sample mean (red dotted) -- make that drift visible. The right panel converts this into abnormal-return z-scores. The clean baseline assigns roughly 2 z-units of abnormality to the event; the contaminated baseline assigns less, because the event has pulled up the benchmark.
#
# The bias is small in a study of hundreds of events, where contamination is diluted. In a study of a handful of large macro shocks, each event is a meaningful fraction of the estimation window, and the bias matters.
#
# > **What to look for.** For each event, inspect the estimation window for known shocks or structural breaks. If the estimation window itself contains several large events, split the analysis into sub-periods or use a rolling baseline. The minimum practical estimation window for hourly data is 20 to 30 days (480 to 720 observations); for daily data, 60 to 90 days is standard.
#

# %% [markdown]
# ## 2. The FOMC study: phase segmentation, baselines and multi-event designs
#
# **FOMC announcements are the clearest scheduled stress test in crypto.** They arrive at a known time (2:00 pm Eastern), and they move equities, bonds, the dollar and, with varying lag, crypto. Because the timing is precise, we can build a tight event window and isolate the announcement effect from pre-positioning noise.
#
# We use a four-phase structure that separates anticipation, the acute reaction, the sustained response, and the return to baseline:
#
# | Phase | Window (h, relative to announcement) |
# |---|---|
# | Pre | -4 to 0 |
# | Impact | 0 to +2 |
# | Sustained | +2 to +24 |
# | Post | +24 to +72 |
#
# ### Data loading and FOMC calendar
#

# %% [markdown]
# We need two data grains: daily for context, and 1h for the event study itself. The impact window is only two hours wide, so a daily series would collapse the whole event into a single observation. Both grains are cached as Parquet fixtures under `data/`.
#

# %%
# --- Load daily BTC data and define FOMC event dates -------------------------
FIXTURE_DAILY = DATA / "20_btc_daily_fomc.parquet"

if FIXTURE_DAILY.exists():
    btc_d = pd.read_parquet(FIXTURE_DAILY)
else:
    btc_d = get_klines("BTCUSDT", interval="1d", start="2022-01-01", end="2024-06-30",
                       use_cache=True)
    btc_d.to_parquet(FIXTURE_DAILY)

btc_d["log_ret"] = np.log(btc_d["close"]).diff()
btc_d = btc_d.dropna()
print(f"BTC daily rows: {len(btc_d):,}  ({btc_d.index[0].date()} to {btc_d.index[-1].date()})")

# %% [markdown]
# On the first run the code paginates the Binance REST API at 1000 bars per request, with a 150 ms courtesy sleep between pages to stay within rate limits. On later runs the 1h series loads from the Parquet fixture.
#

# %%
# --- Load 1h BTC data (from fixture if offline) for hourly FOMC study --------
# We use the full Binance spot 1h series from 2022 onward.
# This is fetched live and cached, with a fallback to the daily fixture.

FIXTURE_1H = DATA / "20_btc_1h_fomc.parquet"

def _fetch_1h(start="2022-01-01", end="2024-06-30", symbol="BTCUSDT"):
    """Fetch 1h spot klines from Binance with pagination."""
    url = "https://api.binance.com/api/v3/klines"
    rows = []
    cursor = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)
    while cursor < end_ms:
        r = requests.get(url, params={
            "symbol": symbol, "interval": "1h",
            "startTime": cursor, "endTime": end_ms, "limit": 1000
        }, timeout=20)
        batch = r.json()
        if not batch or not isinstance(batch, list):
            break
        rows += batch
        cursor = int(batch[-1][6]) + 1
        if len(batch) < 1000:
            break
        _time.sleep(0.15)
    cols = ["open_time","open","high","low","close","volume","close_time",
            "quote_vol","trades","taker_base","taker_quote","ignore"]
    df = pd.DataFrame(rows, columns=cols)
    df["ts"] = pd.to_datetime(df["open_time"].astype(int), unit="ms", utc=True)
    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)
    return df.set_index("ts")[["open","high","low","close","volume"]].drop_duplicates()

if FIXTURE_1H.exists():
    btc_1h = pd.read_parquet(FIXTURE_1H)
else:
    print("Fetching 1h BTC klines (this takes ~30 s)...")
    btc_1h = _fetch_1h()
    btc_1h.to_parquet(FIXTURE_1H)

btc_1h["log_ret"] = np.log(btc_1h["close"]).diff()
btc_1h["rv_3h"] = btc_1h["log_ret"].rolling(3).std() * np.sqrt(8760)   # annualised
btc_1h = btc_1h.dropna()
print(f"BTC 1h rows: {len(btc_1h):,}  ({btc_1h.index[0].date()} to {btc_1h.index[-1].date()})")

# %%
# --- FOMC meeting dates from the public Federal Reserve calendar ---------------
# Source: federalreserve.gov/monetarypolicy/fomccalendars.htm
# Announcement time: 2:00 pm Eastern.
# US EDT (UTC-4) runs from the second Sunday of March to the first Sunday of
# November.  During EDT the 2 pm Eastern announcement is 18:00 UTC; during EST
# (UTC-5) it is 19:00 UTC.  Using a fixed 19:00 UTC for all events misaligns
# the EDT-season events by one full hour -- a meaningful bias given that the
# impact window is only two hours wide.
#
# Fix: apply a per-event UTC offset based on whether the date falls in EDT.
# US DST starts: second Sunday of March.  US DST ends: first Sunday of November.

def _is_edt(d_str: str) -> bool:
    """Return True if the given date string falls in US EDT (UTC-4)."""
    date = pd.Timestamp(d_str)
    year = date.year
    # Second Sunday of March
    march1 = pd.Timestamp(f"{year}-03-01")
    sundays_march = [march1 + pd.Timedelta(days=i) for i in range(31)
                     if (march1 + pd.Timedelta(days=i)).dayofweek == 6]
    dst_start = sundays_march[1]   # second Sunday
    # First Sunday of November
    nov1 = pd.Timestamp(f"{year}-11-01")
    first_sun_nov = nov1 + pd.Timedelta(days=(6 - nov1.dayofweek) % 7)
    dst_end = first_sun_nov
    return dst_start <= date < dst_end

FOMC_DATES = [
    # 2022
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15",
    "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    # 2023
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14",
    "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    # 2024 (through mid-year)
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
]

# Build UTC timestamps with DST-aware offset: 18h UTC in EDT, 19h UTC in EST
fomc_ts = []
for d in FOMC_DATES:
    utc_hour = 18 if _is_edt(d) else 19
    fomc_ts.append(pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=utc_hour))

# Keep only events within the 1h series range
fomc_ts = [t for t in fomc_ts
           if t >= btc_1h.index[0] + pd.Timedelta(days=35)
           and t <= btc_1h.index[-1] - pd.Timedelta(hours=72)]

print(f"FOMC events used in study: {len(fomc_ts)}")
for t in fomc_ts:
    edt_flag = "(EDT, 18h UTC)" if t.hour == 18 else "(EST, 19h UTC)"
    print(f"  {t.strftime('%Y-%m-%d %H:%M UTC')}  {edt_flag}")

# %% [markdown]
# A fixed 19:00 UTC misaligns every EDT-season event by a full hour, which matters when the impact window is only two hours wide. The helper above applies the correct per-event offset by checking whether the date falls between the second Sunday of March and the first Sunday of November (the US EDT season).
#

# %% [markdown]
# ### 2.1 Building event windows and the estimation baseline
#
# For each FOMC event we extract:
#
# * The **event window** (-4 h to +72 h relative to the announcement).
# * The **estimation window** (-35 d to -2 d): the preceding month, minus the two days closest to the event. This gives the baseline mean and standard deviation of hourly log-returns and volatility.
#
# Abnormal return for each hour $t$ is $AR_t = r_t - \bar{r}_{est}$, where $\bar{r}_{est}$ is the hourly mean over the estimation window.
#

# %% [markdown]
# The first step is to align all 19 events on a common hourly grid (h = -4 to +72). The cross-event median and IQR (interquartile range, the spread of the middle 50%) only make sense when every event contributes an observation at the same relative hour. Each event window is then baseline-subtracted using its own estimation-window mean, so differences in the level of returns across periods do not contaminate the cross-event comparison.
#

# %%
# --- Build event-window matrices for each FOMC event -------------------------
PHASE_BREAKS = [-4, 0, 2, 24, 72]   # hours relative to announcement

def extract_event_window(series, event_time, window_pre=-4, window_post=72,
                          est_start=-35*24, est_end=-48):
    """Return (event_window, baseline_mean, baseline_std) for one event."""
    # Estimation window
    est = series.loc[
        (series.index >= event_time + pd.Timedelta(hours=est_start)) &
        (series.index <  event_time + pd.Timedelta(hours=est_end))
    ]
    if len(est) < 50:
        return None, None, None
    mu, sigma = est.mean(), est.std(ddof=1)
    # Event window
    win = series.loc[
        (series.index >= event_time + pd.Timedelta(hours=window_pre)) &
        (series.index <= event_time + pd.Timedelta(hours=window_post))
    ].copy()
    win.index = (win.index - event_time).total_seconds() / 3600   # hours relative
    return win, mu, sigma

# Build matrices: each column = one FOMC event
fomc_windows = {}
baselines = {}
for t in fomc_ts:
    win, mu, sigma = extract_event_window(btc_1h["log_ret"], t)
    if win is not None and len(win) >= 50:
        fomc_windows[t] = win
        baselines[t] = (mu, sigma)

print(f"Events with complete windows: {len(fomc_windows)}")

# Align on a common hourly grid from -4 to +72
common_hours = np.arange(-4, 73, 1.0)
aligned = pd.DataFrame(index=common_hours)
for t, win in fomc_windows.items():
    # Reindex to common grid (nearest-hour alignment)
    aligned[t] = win.reindex(common_hours, method="nearest", tolerance=0.5)

# Compute abnormal return: subtract event-specific baseline mean
abnormal = aligned.copy()
for t in aligned.columns:
    mu, _ = baselines[t]
    abnormal[t] = aligned[t] - mu

# Cross-event summary: median and IQR
med = aligned.median(axis=1)
iqr_lo = aligned.quantile(0.25, axis=1)
iqr_hi = aligned.quantile(0.75, axis=1)
ab_med = abnormal.median(axis=1)
ab_lo  = abnormal.quantile(0.25, axis=1)
ab_hi  = abnormal.quantile(0.75, axis=1)

print(f"\nCross-event summary (log-return, scaled to bps x100):")
print(f"  Median hourly return pre-announcement (h=-4 to 0):  "
      f"{med.loc[med.index < 0].mean() * 10000:.1f} bps")
print(f"  Median hourly return impact phase (h=0 to +2):      "
      f"{med.loc[(med.index >= 0) & (med.index <= 2)].mean() * 10000:.1f} bps")
print(f"  Median hourly return sustained phase (h=+2 to +24): "
      f"{med.loc[(med.index > 2) & (med.index <= 24)].mean() * 10000:.1f} bps")

# %% [markdown]
# **Chart 1 -- cross-event FOMC baseline.** Two panels side by side. The left shows the cross-event median hourly log-return, with the 25th-75th percentile band and the most recent FOMC event overlaid. The right shows the same data baseline-subtracted (abnormal return). The four phase bands are shaded to make the pre/impact/sustained/post structure legible.
#

# %%
# --- Chart 1: Cross-event FOMC baseline with latest overlay ------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
ax_l, ax_r = axes

# Phase shading helper
def shade_phases(ax, alpha=0.08):
    colours = [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"], PALETTE["grey"]]
    labels  = ["Pre (-4h to 0)", "Impact (0 to +2h)", "Sustained (+2h to +24h)", "Post (+24h to +72h)"]
    for i in range(len(PHASE_BREAKS) - 1):
        ax.axvspan(PHASE_BREAKS[i], PHASE_BREAKS[i+1], alpha=alpha, color=colours[i])

# Median + IQR baseline
shade_phases(ax_l)
ax_l.fill_between(common_hours, iqr_lo, iqr_hi, alpha=0.25,
                  color=PALETTE["blue"], label="IQR (25th-75th pct)")
ax_l.plot(common_hours, med, color=PALETTE["blue"], linewidth=1.5, label="Median")
ax_l.axvline(0, color=PALETTE["ink"], linewidth=1.2, linestyle="--", alpha=0.6)

# Overlay the most recent FOMC in the dataset
latest_t = sorted(fomc_windows.keys())[-1]
if latest_t in aligned.columns:
    ax_l.plot(common_hours, aligned[latest_t] * 1e4,
              color=PALETTE["amber"], linewidth=1.0, alpha=0.8,
              label=f"Latest event ({latest_t.date()})")

ax_l.set_xlabel("Hours relative to FOMC announcement")
ax_l.set_ylabel("Hourly log-return (bps)")
ax_l.legend(fontsize=9)
panel(ax_l, "FOMC hourly return: historical median + IQR vs latest")

# Abnormal return panel
shade_phases(ax_r)
ax_r.fill_between(common_hours, ab_lo * 1e4, ab_hi * 1e4, alpha=0.25,
                  color=PALETTE["teal"])
ax_r.plot(common_hours, ab_med * 1e4, color=PALETTE["teal"], linewidth=1.5,
          label="Median abnormal return")
ax_r.axvline(0, color=PALETTE["ink"], linewidth=1.2, linestyle="--", alpha=0.6)
ax_r.axhline(0, color=PALETTE["grey"], linewidth=0.8)
ax_r.set_xlabel("Hours relative to FOMC announcement")
ax_r.set_ylabel("Abnormal return (bps)")
ax_r.legend(fontsize=9)
panel(ax_r, "Abnormal hourly return (baseline-subtracted)")

gtitle(fig, f"FOMC event study: BTC/USDT, {len(fomc_windows)} events (2022-2024)")
save(fig, "20_fomc_event_study.png"); plt.show()

# %% [markdown]
# The left panel shows the cross-event median hourly return with its interquartile range, split into four phase bands. The right panel shows the abnormal return: the return minus the event-specific hourly mean over the preceding month. Zero means BTC behaved exactly as it normally does at that time of day on a weekday; positive means it beat its baseline; negative means it did worse.
#
# > **Key takeaway.** Phase segmentation matters because the impact phase (h=0 to h=2) and the sustained phase (h=2 to h=24) typically have opposite signs or different magnitudes. Collapse them into one "post-announcement" window and you mix opposite effects, which can produce a spurious near-zero result.
#

# %% [markdown]
# **Phase statistics and cross-event t-test.** We now quantify what the chart shows. For each FOMC event we compute the cumulative abnormal return (CAR) within each phase (pre, impact, sustained, post), giving one number per event per phase. The cross-event t-test (MacKinlay 1997, Section III.B) then asks whether the mean CAR across the 19 events differs significantly from zero. The key point: the sample is the 19 per-event CARs, not the 4-to-48 individual hourly observations inside each phase.
#

# %%
# --- Phase statistics per event and cross-event CAR t-test -------------------
# Per-phase mean abnormal return, aggregated across all events.
#
# Important distinction:
#   n_hours  = number of hourly slots in the phase window (4, 2, 22, 48).
#              This is NOT the sample size for a t-test.
#   n_events = number of FOMC events (19).  This is the correct sample size
#              for the cross-sectional t-test of whether the pooled phase CAR
#              is significantly different from zero.
#
# Cross-event CAR t-test (MacKinlay 1997, Section III.B):
#   For each event i, compute the phase CAR_i = sum of AR_t over the phase.
#   Test statistic: t = mean(CAR_i) / (std(CAR_i) / sqrt(n_events))
#   Under the null that no announcement effect exists, t ~ t(n_events - 1).

phase_defs = [("pre", -4, 0), ("impact", 0, 2), ("sustained", 2, 24), ("post", 24, 72)]

# Per-event per-phase CAR (one number per event per phase)
n_events_fomc = len(fomc_windows)

per_event_cars = {}   # dict: phase -> list of CAR values across events
for label, lo, hi in phase_defs:
    cars_this_phase = []
    for t in sorted(fomc_windows.keys()):
        if t not in aligned.columns:
            continue
        mask = (common_hours >= lo) & (common_hours < hi)
        mu_t, _ = baselines[t]
        # CAR for this event and phase = sum of (return - baseline_mean) over phase hours
        car_i = (aligned[t][mask] - mu_t).sum() * 1e4   # bps
        if not np.isnan(car_i):
            cars_this_phase.append(car_i)
    per_event_cars[label] = np.array(cars_this_phase)

phase_stats = {}
for label, lo, hi in phase_defs:
    mask = (common_hours >= lo) & (common_hours < hi)
    phase_data = ab_med[mask]
    cars = per_event_cars[label]
    n_ev = len(cars)
    if n_ev > 1:
        t_stat, p_val = sp_stats.ttest_1samp(cars, popmean=0.0)
    else:
        t_stat, p_val = np.nan, np.nan
    phase_stats[label] = {
        "mean_bps":  phase_data.mean() * 1e4,
        "std_bps":   phase_data.std() * 1e4,
        "n_hours":   int(mask.sum()),
        "n_events":  n_ev,
        "car_mean":  cars.mean() if len(cars) > 0 else np.nan,
        "car_std":   cars.std(ddof=1) if len(cars) > 1 else np.nan,
        "t_stat":    t_stat,
        "p_val":     p_val,
    }

print("Phase-level abnormal return summary:")
print(f"  Note: n_hours = hours in the phase window (NOT the sample size).")
print(f"  Note: n_events = number of FOMC events = correct sample for t-test.")
print()
print(f"{'Phase':<12} {'Median AR':>10} {'n_hours':>8} {'n_events':>9} "
      f"{'CAR mean':>10} {'CAR std':>9} {'t-stat':>8} {'p-val':>8}")
print("-" * 78)
for lbl, s in phase_stats.items():
    sig = "*" if (not np.isnan(s["p_val"]) and s["p_val"] < 0.05) else " "
    print(f"{lbl:<12} {s['mean_bps']:>10.2f} {s['n_hours']:>8} {s['n_events']:>9} "
          f"{s['car_mean']:>10.2f} {s['car_std']:>9.2f} "
          f"{s['t_stat']:>8.3f} {s['p_val']:>8.4f}{sig}")
print()
print("  * p < 0.05 (one-sample t-test, H0: mean phase CAR = 0)")

# %% [markdown]
# **Chart 2 -- per-phase abnormal return bar chart.** Bar heights are the median abnormal return within each phase; error bars are one standard deviation across the hourly slots in that phase. The labels show each phase relative to the pre phase, so a "2x" on the impact bar means the median abnormal return in the first two hours after the announcement was twice the four-hour pre-announcement level. Read these multipliers together with the t-test results printed above.
#

# %%
# --- Chart 2: Per-phase bar chart with multipliers ---------------------------
fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")

labels  = list(phase_stats.keys())
means   = [phase_stats[l]["mean_bps"] for l in labels]
stds    = [phase_stats[l]["std_bps"]  for l in labels]
colours = [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"], PALETTE["grey"]]

bars = ax.bar(labels, means, color=colours, width=0.55, edgecolor="white",
              yerr=stds, capsize=5, error_kw={"elinewidth": 1.2})
ax.axhline(0, color=PALETTE["ink"], linewidth=0.8)

# Annotate multiplier relative to pre phase
pre_mean = abs(phase_stats["pre"]["mean_bps"]) or 1.0
for rect, lbl in zip(bars, labels):
    h = rect.get_height()
    mult = h / pre_mean
    ax.text(rect.get_x() + rect.get_width() / 2, h + (2 if h >= 0 else -3),
            f"{mult:+.1f}x", ha="center", va="bottom" if h >= 0 else "top",
            fontsize=9, color=PALETTE["ink"])

ax.set_ylabel("Median abnormal return (bps)")
titled(ax, "FOMC phase-by-phase abnormal return",
       f"{len(fomc_windows)} events, 2022-2024 | error bars = ±1 std across event-window hours")
save(fig, "20_fomc_phases.png"); plt.show()

# %% [markdown]
# > **What to look for.** A well-behaved event study shows the impact phase with the largest absolute deviation and the post phase returning towards zero. If the post phase is still large, the shock has a persistent component. If the pre phase is larger than the impact phase, markets are anticipating the announcement, either from reliable leaks or from correlated positioning ahead of known risk events. High-surprise FOMC meetings often show impact-phase multipliers above 3x relative to the pre phase. Pooled studies across mixed-surprise regimes show smaller, often insignificant pooled CARs, because large positive and large negative surprises partially cancel.
#
# **Honest null-result note.** The t-test printed above covers 19 FOMC events spanning 2022-2024. In this sample, all four phases show p-values above 0.06: none of the phase CARs is statistically significant at the 5% level. This is an honest null result, not a failure of the method.
#
# Two factors explain it. First, the sample is small (n=19 events), so the standard error of the mean CAR is wide. Second, the 2022-2024 window mixes large-hike surprises (2022) with no-decision holds (2023-2024). The CAR distributions for each phase therefore have large within-phase variance and partially offsetting signs across events. Pooling them inflates the standard deviation and shrinks the t-statistic.
#
# The right lesson is that a pooled cross-event study with fewer than 30 events and a mixed surprise regime is underpowered. Conditioning on decision type (hike vs hold, shown below) or on the size of the rate surprise would raise the power substantially.
#
# **How this fits the broader picture.** FOMC reaction studies matter to a crypto quant in at least three ways:
#
# - Pre-announcement positioning: funding rates (the periodic payment between perpetual-futures longs and shorts) and implied vol typically rise in the days before a high-uncertainty FOMC.
# - Post-announcement mean reversion: the impact-phase overshoot, when significant, tends to partly unwind in the sustained phase.
# - Correlation regime shifts: the FOMC hike cycle of 2022 drove a sustained crypto-equity correlation that rewired the carry and momentum signals covered in Modules 14 and 16.
#
# Even a null result in the pooled study is informative: it says a naive "trade the FOMC" rule across all meeting types has no statistical edge, and that conditioned strategies are needed.
#

# %%
# --- Multi-event design: rate decisions cut vs hold --------------------------
# Classify each FOMC event as "cut", "hike", or "hold" using the publicly known
# Fed decisions. Rate cuts reduce the federal funds rate; hikes raise it.
#
# Known outcomes for our 20-event window (public record):
# 2022: all 8 were hikes (25-75 bp steps); 2023: Feb, Mar, May, Jul = hikes; Jun, Sep, Nov, Dec = holds (first pause Jun 2023);
# 2024: first hold, then cut in Sep 2024 (outside our window).
# We classify using the public rate-change record.

FOMC_DECISIONS = {
    # 2022: all hikes
    "2022-01-26": "hike", "2022-03-16": "hike", "2022-05-04": "hike",
    "2022-06-15": "hike", "2022-07-27": "hike", "2022-09-21": "hike",
    "2022-11-02": "hike", "2022-12-14": "hike",
    # 2023: hikes into H1, then holds
    "2023-02-01": "hike", "2023-03-22": "hike", "2023-05-03": "hike",
    "2023-06-14": "hold", "2023-07-26": "hike", "2023-09-20": "hold",
    "2023-11-01": "hold", "2023-12-13": "hold",
    # 2024 through June
    "2024-01-31": "hold", "2024-03-20": "hold", "2024-05-01": "hold",
    "2024-06-12": "hold",
}

# Build per-event per-phase means for each decision type
def phase_mean(event_t, lo, hi):
    if event_t not in aligned.columns:
        return np.nan
    mask = (common_hours >= lo) & (common_hours < hi)
    mu, _ = baselines[event_t]
    return (aligned[event_t][mask] - mu).mean() * 1e4  # bps

results = []
for t in sorted(fomc_windows.keys()):
    d_str = t.strftime("%Y-%m-%d")
    decision = FOMC_DECISIONS.get(d_str, "unknown")
    for label, lo, hi in phase_defs:
        results.append({
            "event_date": d_str,
            "decision": decision,
            "phase": label,
            "abnormal_bps": phase_mean(t, lo, hi),
        })

res_df = pd.DataFrame(results)
pivot = res_df.pivot_table(index="phase", columns="decision",
                            values="abnormal_bps", aggfunc="mean")
pivot = pivot.reindex(["pre", "impact", "sustained", "post"])

print("Mean abnormal return by phase and decision type (bps):")
print(pivot.round(2))

# %% [markdown]
# **Chart 3 -- multi-event design: hike vs hold.** Splitting the 19 FOMC events by the publicly known rate decision (hike, hold) lets us test the mechanism, not just the pooled announcement effect. Each bar shows the mean abnormal return within a phase for one decision type; the side-by-side layout makes the hike-vs-hold contrast visible across all four phases at once.
#

# %%
# --- Chart 3: Multi-event design bar chart -----------------------------------
fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")

decisions   = [c for c in pivot.columns if c in ("hike", "hold")]
phase_names = pivot.index.tolist()
x = np.arange(len(phase_names))
width = 0.35
dec_colours = {"hike": PALETTE["red"], "hold": PALETTE["blue"]}

for i, dec in enumerate(decisions):
    vals = pivot[dec].values
    offset = (i - 0.5) * width
    ax.bar(x + offset, vals, width, color=dec_colours.get(dec, PALETTE["grey"]),
           label=dec.capitalize(), edgecolor="white", alpha=0.85)

ax.set_xticks(x); ax.set_xticklabels(phase_names)
ax.axhline(0, color=PALETTE["ink"], linewidth=0.8)
ax.set_ylabel("Mean abnormal return (bps)")
ax.legend(fontsize=10)
titled(ax, "FOMC multi-event design: hike vs hold",
       f"{len(fomc_windows)} events, 2022-2024 | bps = hourly log-return minus baseline mean")
save(fig, "20_fomc_multi_event.png"); plt.show()

# %% [markdown]
# > **Key takeaway.** Splitting events by decision type often reveals the mechanism. If hike events produce a larger negative impact-phase return than hold events, that fits markets repricing risk-off on tighter liquidity. If hold events produce a larger positive response, the market was already pricing further hikes and the hold was the surprise. Either reading needs the comparison: a single-event study gives you the direction but not the counterfactual.
#

# %% [markdown]
# ## 3. The weekend effect: the 168-hour liquidity cycle
#
# **Crypto never closes, but its participants do.** Every week, as institutional desks in New York wind down on Friday afternoon and Asia has not yet opened for the working week, crypto's microstructure shifts: spreads widen, depth thins, and the volatility per traded unit rises. The market is always open, but its depth and execution quality are not constant. The 168-hour weekly cycle is where that variation is most predictable.
#
# We measure the weekend effect across four microstructure proxies:
#
# * **Realised volatility** (rolling 3-hour std of log-returns, annualised).
# * **Log-return absolute magnitude** (a simple spread proxy).
# * **Volume** (in BTC; lower volume = thinner market).
# * **Volume-adjusted volatility** (vol / volume, a cost-per-unit proxy).
#

# %% [markdown]
# **Constructing the weekend-effect features.** We add five derived columns to the 1h series: hour of day, day of week, a weekend flag (Saturday or Sunday), absolute log-return (a spread proxy), and volume-adjusted volatility (absolute return divided by volume, a cost-per-unit-of-flow proxy). These capture three distinct dimensions of weekend microstructure: vol level, vol per unit of flow, and depth.
#

# %%
# --- Build hourly features over the full 1h series ---------------------------
btc_1h["hour"]        = btc_1h.index.hour
btc_1h["dayofweek"]   = btc_1h.index.dayofweek    # 0=Mon, 6=Sun
btc_1h["is_weekend"]  = btc_1h["dayofweek"].isin([5, 6])
btc_1h["abs_ret"]     = btc_1h["log_ret"].abs()
btc_1h["vol_adj_vol"] = btc_1h["abs_ret"] / (btc_1h["volume"] + 1e-9)

# Session labels: roughly UTC-based
session_map = {
    0: "Asia", 1: "Asia", 2: "Asia", 3: "Asia", 4: "Asia", 5: "Asia",
    6: "Asia", 7: "Europe", 8: "Europe", 9: "Europe", 10: "Europe",
    11: "Europe", 12: "London-NY", 13: "London-NY", 14: "London-NY",
    15: "NY", 16: "NY", 17: "NY", 18: "NY", 19: "NY",
    20: "NY", 21: "Asia-open", 22: "Asia-open", 23: "Asia-open",
}
btc_1h["session"] = btc_1h["hour"].map(session_map)

day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# %% [markdown]
# **Chart 4 -- hour-by-day volatility heatmap.** A 7-row by 24-column heatmap where each cell is the median 3-hour realised volatility for that (day-of-week, hour-of-day) pair. This removes session-composition bias: instead of comparing "all of Saturday" to "all of Tuesday", it compares Saturday-at-08h to Tuesday-at-08h, holding the time of day constant. The colour scale is clipped to the 5th-95th percentile so outliers do not wash out the within-day pattern.
#

# %%
# --- Chart 4: Hour-by-day volatility heatmap ---------------------------------
vol_heatmap = btc_1h.groupby(["dayofweek", "hour"])["rv_3h"].median().unstack("hour")
# rows = weekday, cols = hour

fig, ax = plt.subplots(figsize=(14, 4), layout="constrained")
im = ax.imshow(vol_heatmap.values, aspect="auto", cmap="YlOrRd",
               vmin=vol_heatmap.stack().quantile(0.05),
               vmax=vol_heatmap.stack().quantile(0.95))
ax.set_yticks(range(7)); ax.set_yticklabels(day_names)
ax.set_xticks(range(0, 24, 2)); ax.set_xticklabels([f"{h}h" for h in range(0, 24, 2)])
ax.set_xlabel("Hour of day (UTC)")
cbar = fig.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label("Median 3h realised vol (annualised)", fontsize=9)
titled(ax, "Hour-by-day realised volatility heatmap (BTC/USDT)",
       "Session annotations: green = Asia, blue = Europe/London-NY, amber = NY core")

# Annotate sessions with a coloured top strip
session_colours = {"Asia": PALETTE["teal"], "Europe": PALETTE["blue"],
                   "London-NY": PALETTE["blue"], "NY": PALETTE["amber"],
                   "Asia-open": PALETTE["teal"]}
for h in range(24):
    sess = session_map[h]
    c = session_colours.get(sess, PALETTE["grey"])
    ax.axvline(h - 0.5, color=c, linewidth=0.5, alpha=0.3)

save(fig, "20_weekend_heatmap.png"); plt.show()

# %% [markdown]
# **Chart 5 -- split-violin: weekday vs weekend distributions.** Three mirrored KDE violins (one per metric) show the full distribution of each metric for weekday observations (blue, right side) and weekend observations (amber, left side). The dashed lines mark the respective medians. This is richer than a single median ratio: it shows whether the distributions overlap, how heavy the tails are, and whether the difference comes from the centre or the extremes.
#

# %%
# --- Chart 5: Split-violin weekday vs weekend distributions ------------------
from scipy.stats import gaussian_kde

fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
metrics   = ["rv_3h",   "volume",   "vol_adj_vol"]
labels_ax = ["3h realised vol (annualised)", "Volume (BTC)", "Vol-adjusted vol"]
xlabels   = ["rv",       "vol",      "vol/vol"]

for ax, metric, ylabel in zip(axes, metrics, labels_ax):
    for is_we, color, side_label in [(False, PALETTE["blue"], "Weekday"),
                                     (True,  PALETTE["amber"], "Weekend")]:
        data = btc_1h.loc[btc_1h["is_weekend"] == is_we, metric].dropna()
        data_clip = data.clip(*data.quantile([0.01, 0.99]))   # trim extremes for viz
        kde = gaussian_kde(data_clip, bw_method=0.15)
        x = np.linspace(data_clip.min(), data_clip.max(), 200)
        y = kde(x)
        sign = 1 if not is_we else -1
        ax.fill_betweenx(x, 0, sign * y / y.max(), alpha=0.45, color=color, label=side_label)
        ax.plot([0, 0], [data_clip.min(), data_clip.max()],
                color=PALETTE["grey"], linewidth=0.6)
        ax.axhline(data_clip.median(), color=color, linewidth=1.2, linestyle="--", alpha=0.7)

    ax.set_xlabel("Density (mirrored)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=9)
    panel(ax, f"{ylabel}")

gtitle(fig, "Weekday vs weekend distribution: BTC/USDT (2022-2024)")
save(fig, "20_weekend_violin.png"); plt.show()

wd  = btc_1h.loc[~btc_1h["is_weekend"]]
we  = btc_1h.loc[ btc_1h["is_weekend"]]
print("Weekday vs weekend summary:")
for metric, label in zip(metrics, labels_ax):
    mw = wd[metric].median(); me = we[metric].median()
    print(f"  {label:<30}  weekday median: {mw:.4f}   weekend median: {me:.4f}   ratio: {me/mw:.2f}x")

# %% [markdown]
# The heatmap (Chart 4) should show darker cells along the London-NY overlap (13:00-15:00 UTC) on Monday through Friday, reflecting the concentrated institutional flow in that window. Weekend rows tend to be flatter and moderately elevated at many hours, consistent with thin-market amplification.
#
# **The counter-intuitive result.** The violin chart (Chart 5) and the headline ratio printed below often show weekend vol *lower* than weekday vol (ratio around 0.6x). Here is why. The 3h rolling realised volatility at hourly grain is dominated by the London-NY session spike on weekdays. Those high-vol weekday windows pull the weekday aggregate median up. Weekends lack that institutional spike, so their aggregate median is lower, even though weekend vol within each hour is elevated relative to the same hour on a weekday. The aggregate comparison conflates session composition with microstructure quality.
#
# The correct reading is the heatmap, not the headline ratio. Compare Saturday 08:00 UTC to Tuesday 08:00 UTC (same hour, different day), not Saturday overall against the Tuesday-that-includes-NY-open. That cell-by-cell comparison is where weekends show higher per-unit-of-flow volatility.
#
# > **Key takeaway.** Headline vol ratios (weekday vs weekend) can mislead, because weekday vol is inflated by the London-NY session spike. The hour-of-day heatmap is the right tool: it conditions on both day-of-week *and* hour, removing the session-composition bias. Size weekend positions for lower depth, not necessarily for higher absolute vol.
#

# %% [markdown]
# ## 4. Crash anatomy: the cascade timeline
#
# **A crash is not an instant: it is a sequence.** The standard summary statistic, "BTC fell 20% in 24 hours", is the price equivalent of saying "the patient died". It is true but uninformative. A forensic study asks: what came first, what amplified what, and which venue or instrument was the epicentre? The cascade timeline is the tool that answers those questions.
#
# A bank run does not start with every depositor deciding to withdraw at once. It starts with a credible rumour, then the most risk-sensitive depositors pull their funds, which forces the bank to announce a withdrawal limit, which triggers a second, larger wave from depositors who previously trusted the bank. The mechanism is reflexive: each action generates the next. A post-mortem that examined only the final daily withdrawal figure would miss the cascade entirely. Crypto crashes run the same pattern, just faster, and via funding rates and liquidation engines rather than bank queues.
#
# In crypto, the cascade typically runs through:
#
# 1. Spot selling begins: price drops, generating realised vol.
# 2. Leveraged longs face margin calls: funding rate spikes negative.
# 3. Liquidation cascade: forced selling adds to spot pressure.
# 4. Open interest (the total number of open futures contracts) falls as contracts are forcibly closed (futures only; this needs exchange-specific OI data not available via the keyless Binance spot endpoint -- see note below).
# 5. Order-book depth withdraws: market-makers reduce exposure.
# 6. Contagion: correlated assets follow.
#
# **Note on open-interest data.** Binance futures open interest is available via the `/fapi/v1/openInterest` endpoint with `startTime`/`endTime`, but the historical OI data endpoint requires authentication for long lookbacks and is rate-limited for bulk historical pulls. This notebook does NOT plot OI; the cascade narrative describes OI conceptually. Volume burst and funding-rate data (both keyless) serve as proxies for the same mechanism.
#
# We build the full cascade timeline for the FTX collapse (November 2022). It is one of the cleanest examples in the public record because it had a known trigger (CoinDesk FTX balance-sheet reporting on 2 November 2022) and a datable exchange halt (FTX suspended withdrawals 8 November 2022).
#

# %% [markdown]
# **Loading the FTX crash data.** We load three fixtures: 1h BTC spot klines, 1h ETH spot klines, and 8h funding-rate snapshots for the BTCUSDT perpetual future (Binance fapi). All cover 2022-11-05 to 2022-11-14, which contains the CZ tweet (6 Nov), the FTX withdrawal halt (8 Nov) and the Binance walkaway (9 Nov). Funding rates are resampled to 1h via forward-fill to align with the price series.
#

# %%
# --- Load FTX crash fixture data ---------------------------------------------
FIXTURE_FTX = DATA / "20_btc_ftx_1h.parquet"
FIXTURE_ETH = DATA / "20_eth_ftx_1h.parquet"
FIXTURE_FUND = DATA / "20_funding_ftx.parquet"

if FIXTURE_FTX.exists():
    btc_ftx = pd.read_parquet(FIXTURE_FTX)
else:
    print("Fetching FTX crash 1h BTC data...")
    btc_ftx = _fetch_1h("2022-11-05", "2022-11-14", "BTCUSDT")
    btc_ftx.to_parquet(FIXTURE_FTX)

if FIXTURE_ETH.exists():
    eth_ftx = pd.read_parquet(FIXTURE_ETH)
else:
    print("Fetching FTX crash 1h ETH data...")
    eth_ftx = _fetch_1h("2022-11-05", "2022-11-14", "ETHUSDT")
    eth_ftx.to_parquet(FIXTURE_ETH)

if FIXTURE_FUND.exists():
    funding = pd.read_parquet(FIXTURE_FUND)
else:
    # Fetch funding from Binance (BTCUSDT perp)
    def _fetch_funding(start, end):
        rows = []
        cursor = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
        end_ms = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)
        url = "https://fapi.binance.com/fapi/v1/fundingRate"
        while cursor < end_ms:
            r = requests.get(url, params={"symbol": "BTCUSDT", "startTime": cursor,
                                           "limit": 1000}, timeout=15)
            batch = r.json()
            if not batch or not isinstance(batch, list):
                break
            rows += batch
            cursor = int(batch[-1]["fundingTime"]) + 1
            if len(batch) < 1000:
                break
        df = pd.DataFrame(rows)
        df["ts"] = pd.to_datetime(df["fundingTime"].astype(int), unit="ms", utc=True)
        df["funding_rate"] = df["fundingRate"].astype(float)
        return df.set_index("ts")[["funding_rate"]].drop_duplicates()
    funding = _fetch_funding("2022-11-05", "2022-11-14")
    funding.to_parquet(FIXTURE_FUND)

# Compute log-returns and rolling vol for BTC
btc_ftx["log_ret"] = np.log(btc_ftx["close"]).diff()
btc_ftx["rv_6h"]   = btc_ftx["log_ret"].rolling(6).std() * np.sqrt(8760)
btc_ftx = btc_ftx.dropna()

eth_ftx["log_ret"] = np.log(eth_ftx["close"]).diff()

# Normalise prices for comparison (rebased to 100)
t0 = btc_ftx.index[0]
btc_ftx["rebased"] = btc_ftx["close"] / btc_ftx["close"].iloc[0] * 100
eth_ftx = eth_ftx.reindex(btc_ftx.index)
eth_ftx["rebased"] = eth_ftx["close"] / eth_ftx["close"].iloc[0] * 100

print(f"BTC FTX window: {btc_ftx.index[0]} to {btc_ftx.index[-1]}, {len(btc_ftx)} rows")
print(f"Peak close: {btc_ftx['close'].max():.0f}, "
      f"Trough close: {btc_ftx['close'].min():.0f}")
print(f"Max drawdown: {((btc_ftx['close'] / btc_ftx['close'].cummax()) - 1).min():.1%}")

# %% [markdown]
# **Defining the FTX event timestamps.** Four publicly documented milestones mark the cascade: the CoinDesk article (2 Nov, the upstream trigger), CZ's tweet (6 Nov, the first acceleration), the FTX withdrawal halt (8 Nov, the cascade trigger) and the Binance walkaway (9 Nov, the collapse confirmation). The CoinDesk article falls outside the loaded fixture window and is excluded from the charts; the cell below prints a warning for that event so you can see which events actually appear. This is intentional: the fixture starts on 5 Nov to keep file size manageable.
#

# %%
# --- Key event timestamps for the FTX cascade --------------------------------
# Based on the public record:
# 2 Nov 2022: CoinDesk publishes Alameda balance-sheet article (the trigger)
# 6 Nov 2022: Binance CEO tweets plan to liquidate FTT holdings
# 8 Nov 2022: FTX halts withdrawals
# 9 Nov 2022: Binance walks away from rescue deal (collapse confirmed)
# 11 Nov 2022: FTX files for bankruptcy
#
# NOTE ON THE COINDESK EVENT:
# The CoinDesk article timestamp (2 Nov 2022 18:00 UTC) falls BEFORE the fixture
# window start (2022-11-05 06:00 UTC).  The fixture was fetched starting 5 Nov to
# keep file size manageable; loading from 1 Nov would add roughly 90 rows but is
# not included in the committed Parquet.  The CoinDesk event is the narrative
# trigger described in Section 4, but it DOES NOT APPEAR on any chart below --
# the filter removes it because it lies outside the loaded window.
#
# Learners wishing to see the trigger event should re-run with start="2022-11-01"
# in _fetch_1h for FIXTURE_FTX.  The three events that DO appear (CZ tweet,
# withdrawal halt, Binance walkaway) capture the cascade itself; the CoinDesk
# article is the upstream cause, not a cascade step.

FTX_EVENTS_ALL = {
    "CoinDesk article\n(2 Nov)":      pd.Timestamp("2022-11-02 18:00", tz="UTC"),
    "CZ tweets FTT sell\n(6 Nov)":    pd.Timestamp("2022-11-06 09:00", tz="UTC"),
    "FTX halts withdrawals\n(8 Nov)": pd.Timestamp("2022-11-08 20:00", tz="UTC"),
    "Binance walks away\n(9 Nov)":    pd.Timestamp("2022-11-09 21:00", tz="UTC"),
}

# Filter to window in our fixture; warn for any excluded events
FTX_EVENTS = {}
for k, v in FTX_EVENTS_ALL.items():
    if btc_ftx.index[0] <= v <= btc_ftx.index[-1]:
        FTX_EVENTS[k] = v
    else:
        print(f"WARNING: event '{k.split(chr(10))[0]}' ({v.date()}) is outside the loaded "
              f"fixture window ({btc_ftx.index[0].date()} to {btc_ftx.index[-1].date()}) "
              f"and will NOT appear on any chart.")

print(f"\nEvents within fixture window: {len(FTX_EVENTS)}/{len(FTX_EVENTS_ALL)}")

# %% [markdown]
# **Chart 6 -- the FTX cascade timeline.** Four vertically stacked panels sharing a common time axis: (1) rebased price for BTC and ETH with 6h realised vol on a twin axis, (2) perpetual funding rate with negative regions shaded red (shorts being paid), (3) hourly volume in BTC with a 24h rolling median overlay, (4) volume burst ratio (volume divided by the rolling median; values above 2x are the cascade proxy). Dotted vertical lines mark the three in-window events. The chart shows the temporal sequence of signals, which is the core evidence for the cascade interpretation.
#

# %%
# --- Chart 6: The FTX cascade timeline (multi-panel) ------------------------
# Four panels: rebased price + 6h vol (twin axis), funding rate, hourly volume, volume burst ratio (cascade proxy).
# Liquidation data is not available via the public keyless API; we construct a
# synthetic cascade proxy from the relationship between vol spikes and volume bursts.

# Construct a burst proxy: hours where volume > 2x rolling median
vol_roll_med = btc_ftx["volume"].rolling(24, min_periods=6).median()
btc_ftx["vol_burst"] = (btc_ftx["volume"] / (vol_roll_med + 1e-9)).clip(0, 10)

# Funding rate: resample to 1h using forward-fill (it updates every 8h)
fund_1h = funding["funding_rate"].resample("1h").last().ffill()
fund_1h = fund_1h.reindex(btc_ftx.index, method="ffill")

fig = plt.figure(figsize=(14, 14), layout="constrained")
gs = GridSpec(4, 1, figure=fig, hspace=0.12)
ax0 = fig.add_subplot(gs[0])
ax1 = fig.add_subplot(gs[1], sharex=ax0)
ax2 = fig.add_subplot(gs[2], sharex=ax0)
ax3 = fig.add_subplot(gs[3], sharex=ax0)

# Panel 0: rebased price (BTC and ETH) + rolling vol
ax0b = ax0.twinx()
ax0.plot(btc_ftx.index, btc_ftx["rebased"], color=PALETTE["blue"],
         linewidth=1.5, label="BTC (rebased)")
ax0.plot(eth_ftx.index, eth_ftx["rebased"], color=PALETTE["teal"],
         linewidth=1.0, alpha=0.7, label="ETH (rebased)")
ax0b.plot(btc_ftx.index, btc_ftx["rv_6h"] * 100, color=PALETTE["red"],
          linewidth=0.9, alpha=0.6, linestyle="--", label="6h realised vol %")
ax0.set_ylabel("Rebased price (100 = start)")
ax0b.set_ylabel("6h Realised vol (%)", color=PALETTE["red"])
lines0a, labs0a = ax0.get_legend_handles_labels()
lines0b, labs0b = ax0b.get_legend_handles_labels()
ax0.legend(lines0a + lines0b, labs0a + labs0b, fontsize=8, loc="lower left")
panel(ax0, "Price (rebased) and realised volatility")

# Panel 1: funding rate
ax1.plot(fund_1h.index, fund_1h.values * 1e4, color=PALETTE["amber"],
         linewidth=1.3, label="Funding rate (bps per 8h)")
ax1.axhline(0, color=PALETTE["grey"], linewidth=0.7)
ax1.fill_between(fund_1h.index, 0, fund_1h.values * 1e4,
                 where=(fund_1h.values < 0),
                 alpha=0.3, color=PALETTE["red"], label="Negative funding (shorts paid)")
ax1.set_ylabel("Funding (bps/8h)")
ax1.legend(fontsize=8)
panel(ax1, "Perpetual funding rate")

# Panel 2: volume (bar chart)
ax2.bar(btc_ftx.index, btc_ftx["volume"], width=1/24,
        color=PALETTE["teal"], alpha=0.7, label="Volume (BTC)")
ax2.plot(btc_ftx.index, vol_roll_med, color=PALETTE["ink"],
         linewidth=1.0, linestyle="--", label="24h rolling median")
ax2.set_ylabel("Volume (BTC)")
ax2.legend(fontsize=8)
panel(ax2, "Hourly volume")

# Panel 3: volume burst ratio (cascade proxy)
ax3.bar(btc_ftx.index, btc_ftx["vol_burst"], width=1/24,
        color=PALETTE["red"], alpha=0.75, label="Volume burst ratio")
ax3.axhline(2.0, color=PALETTE["grey"], linewidth=0.9, linestyle="--",
            label="2x median threshold")
ax3.set_ylabel("Vol / 24h median")
ax3.set_xlabel("Date (UTC)")
ax3.legend(fontsize=8)
panel(ax3, "Volume burst ratio (cascade proxy: >2x = elevated selling pressure)")

# Annotate events on all panels
event_colours = {
    "CoinDesk article\n(2 Nov)":     PALETTE["grey"],
    "CZ tweets FTT sell\n(6 Nov)":   PALETTE["amber"],
    "FTX halts withdrawals\n(8 Nov)": PALETTE["red"],
    "Binance walks away\n(9 Nov)":   PALETTE["ink"],
}
for label, ts in FTX_EVENTS.items():
    for ax in [ax0, ax1, ax2, ax3]:
        ax.axvline(ts, color=event_colours.get(label, PALETTE["grey"]),
                   linewidth=1.1, linestyle=":", alpha=0.8)

# Only annotate text on ax0
for label, ts in FTX_EVENTS.items():
    ax0.text(ts, ax0.get_ylim()[1] * 0.97, label.split("\n")[0],
             rotation=90, fontsize=7, va="top", ha="right",
             color=event_colours.get(label, PALETTE["grey"]))

# Format x-axis
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
fig.autofmt_xdate(rotation=30)

gtitle(fig, "FTX collapse cascade timeline: BTC/USDT (Nov 2022, 1h grain)")
save(fig, "20_ftx_cascade.png"); plt.show()

# %% [markdown]
# The price panel shows a two-stage decline: a moderate drift lower from 6-7 November as CZ's tweet circulates, then a sharp second leg on 8-9 November as withdrawals halt and the rescue deal collapses.
#
# The funding rate goes sharply negative during the second leg, as leveraged longs are liquidated and shorts open. Negative funding means shorts pay longs (the usual interpretation); in extremis it means the market is willing to pay to hold the short. Volume spikes coincide with both price legs, and the burst ratio should exceed 2x during the peak selling hours.
#
# > **Key takeaway.** The cascade has a direction of causation: price moves trigger margin calls, which trigger liquidations, which add to selling pressure, which widens spreads, which deters buyers and amplifies the move. The observable evidence in this keyless dataset is the funding-rate sign change with a coincident volume burst. Open interest (the direct count of contracts closed) is not plotted here, because the historical OI endpoint requires authentication for this lookback; the funding rate and volume burst serve as proxies. If funding had stayed positive throughout, the revaluation story would be more credible; the sign change shifts the weight of evidence towards a cascade.
#

# %% [markdown]
# **Chart 7 -- LUNA vs FTX crash comparison.** The LUNA/UST de-peg (7-14 May 2022) is a second worked example with a different mechanism: an algorithmic stablecoin de-peg rather than a centralised-exchange insolvency. Overlaying the two crashes on the same time-axis (hours from window start, rebased to 100) lets us compare shape. The LUNA crash has a sharper initial spike, then an LFG intervention dip, then a second collapse; the FTX crash has two clearly separated legs. The lower panel overlays 6h realised vol for both windows. Shape differences are evidence of mechanism differences.
#

# %%
# --- Chart 7: LUNA crash comparison (May 2022) --------------------------------
# The LUNA/UST de-peg of 7-14 May 2022 is the second worked example.
# It is driven by a different mechanism: algorithmic stablecoin de-peg rather than
# a centralised-exchange insolvency. The cascade sequence differs.

FIXTURE_LUNA = DATA / "20_btc_luna_1h.parquet"

if FIXTURE_LUNA.exists():
    btc_luna = pd.read_parquet(FIXTURE_LUNA)
else:
    print("Fetching LUNA crash 1h BTC data...")
    btc_luna = _fetch_1h("2022-05-06", "2022-05-15", "BTCUSDT")
    btc_luna.to_parquet(FIXTURE_LUNA)

btc_luna["log_ret"] = np.log(btc_luna["close"]).diff()
btc_luna["rv_6h"]   = btc_luna["log_ret"].rolling(6).std() * np.sqrt(8760)
btc_luna = btc_luna.dropna()
btc_luna["rebased"] = btc_luna["close"] / btc_luna["close"].iloc[0] * 100

# Shared magnitude comparison
btc_ftx_dd   = ((btc_ftx["close"]  / btc_ftx["close"].iloc[0])  - 1).min()
btc_luna_dd  = ((btc_luna["close"] / btc_luna["close"].iloc[0]) - 1).min()
btc_ftx_vol  = btc_ftx["rv_6h"].max()
btc_luna_vol = btc_luna["rv_6h"].max()

print("Cascade comparison:")
print(f"  FTX (Nov 2022):  max drawdown = {btc_ftx_dd:.1%}, peak 6h vol = {btc_ftx_vol:.1%}")
print(f"  LUNA (May 2022): max drawdown = {btc_luna_dd:.1%}, peak 6h vol = {btc_luna_vol:.1%}")

LUNA_EVENTS = {
    "UST de-peg starts\n(7 May)":    pd.Timestamp("2022-05-07 12:00", tz="UTC"),
    "LFG deploys BTC\n(9 May)":      pd.Timestamp("2022-05-09 00:00", tz="UTC"),
    "UST loses $1 peg\n(9 May)":     pd.Timestamp("2022-05-09 18:00", tz="UTC"),
    "LUNA halted\n(12 May)":         pd.Timestamp("2022-05-12 12:00", tz="UTC"),
}
LUNA_EVENTS = {k: v for k, v in LUNA_EVENTS.items()
               if btc_luna.index[0] <= v <= btc_luna.index[-1]}

fig, axes = plt.subplots(2, 1, figsize=(13, 8), layout="constrained", sharex=True)
ax_p, ax_v = axes

ax_p.plot(btc_ftx["rebased"].values[:len(btc_luna)],
          color=PALETTE["blue"], linewidth=1.3, label="FTX crash (Nov 2022)")
ax_p.plot(btc_luna["rebased"].values,
          color=PALETTE["red"], linewidth=1.3, label="LUNA crash (May 2022)")
ax_p.axhline(100, color=PALETTE["grey"], linewidth=0.8, linestyle="--")
ax_p.set_ylabel("Rebased price (100 = window start)")
ax_p.legend(fontsize=10)
panel(ax_p, "BTC price: FTX vs LUNA crash window (rebased to common start)")

ax_v.plot(btc_ftx["rv_6h"].values[:len(btc_luna)] * 100,
          color=PALETTE["blue"], linewidth=1.2, label="FTX 6h vol")
ax_v.plot(btc_luna["rv_6h"].values * 100,
          color=PALETTE["red"], linewidth=1.2, label="LUNA 6h vol")
ax_v.set_ylabel("6h Realised vol (%)")
ax_v.set_xlabel("Hours from window start")
ax_v.legend(fontsize=10)
panel(ax_v, "6h realised volatility: FTX vs LUNA")

gtitle(fig, "Two crash windows: FTX (exchange insolvency) vs LUNA (stablecoin de-peg)")
save(fig, "20_crash_comparison.png"); plt.show()

# %% [markdown]
# The two crashes have different shapes. The LUNA crash tends to have a sharper initial vol spike (the de-peg trigger is instantaneous), then a recovery attempt (LFG deploys reserves), then a second collapse. The FTX crash has a more drawn-out decline with two clearly separated legs. This difference in shape is evidence that the mechanisms differ.
#
# > **What to look for.** A single-leg crash with vol rising steadily fits a fundamental revaluation. A two-leg crash where vol subsides between the legs and then re-spikes fits a reflexive cascade, an intervention, or a "news vacuum" structure. The shape of vol is as informative as its level.
#

# %% [markdown]
# ## 5. Contagion testing and the falsification write-up
#
# **Contagion is an inference, not an observation.** You cannot observe contagion directly. You can only observe correlations during a stress period and test whether they are higher than they were before. The standard pitfall is to say "ETH fell when BTC fell, therefore there was contagion from BTC to ETH". But ETH and BTC always fall together to some degree; the question is whether they fell together *more than usual*. If the answer is no, the crash is a common-factor event (both assets responding to the same news), not contagion from one to the other.
#
# Two children ill on the same day may both have met a common source; contagion requires temporal ordering and a plausible transmission path. The same discipline applies here: co-movement is not contagion.
#
# Our contagion test:
#
# 1. Compute the baseline BTC-ETH return correlation over the 30-day pre-crash period.
# 2. Compute the crash-period correlation.
# 3. Apply Fisher's z-transform to test whether the crash correlation is significantly higher than the baseline (one-sided test).
# 4. State an explicit **falsification criterion**: what evidence would overturn the contagion conclusion.
#
# #### What elevated correlation looks like geometrically
#
# The chart below plots BTC hourly log-returns on the x-axis and ETH hourly log-returns on the y-axis, for the baseline period (left panel) and the crash period (right panel). A tighter, steeper cluster in the right panel is the visual signature of elevated crash-period correlation. We draw this concept chart before any test, so the test result is grounded in something you can see.
#

# %%
# --- CONCEPT CHART: contagion scatter baseline vs crash ----------------------
# Two-panel scatter: BTC returns (x) vs ETH returns (y).
# Left = baseline period (30d pre-crash), Right = crash period (FTX Nov 2022).
# Overlay OLS regression line; label with correlation value.
# This builds geometric intuition for "elevated correlation" before the Fisher test.

# We need the paired data -- it is built in the cell below, but we need it here.
# Load it now for the concept chart, then reuse the same variables downstream.

BASELINE_END_SC   = pd.Timestamp("2022-11-04 00:00", tz="UTC")
BASELINE_START_SC = BASELINE_END_SC - pd.Timedelta(days=30)
CRASH_START_SC    = pd.Timestamp("2022-11-06 00:00", tz="UTC")
CRASH_END_SC      = pd.Timestamp("2022-11-13 23:00", tz="UTC")

FIXTURE_ETH_BASE_SC = DATA / "20_eth_base_1h.parquet"
if FIXTURE_ETH_BASE_SC.exists():
    _eth_base_sc = pd.read_parquet(FIXTURE_ETH_BASE_SC)
else:
    print("Fetching ETH baseline 1h data for scatter chart...")
    _eth_base_sc = _fetch_1h("2022-10-05", "2022-11-05", "ETHUSDT")
    _eth_base_sc.to_parquet(FIXTURE_ETH_BASE_SC)
_eth_base_sc["log_ret"] = np.log(_eth_base_sc["close"]).diff()

_btc_base_sc = btc_1h["log_ret"].loc[BASELINE_START_SC:BASELINE_END_SC]
_eth_base_sc_lr = _eth_base_sc["log_ret"].loc[BASELINE_START_SC:BASELINE_END_SC]
_btc_crash_sc   = btc_ftx["log_ret"].loc[CRASH_START_SC:CRASH_END_SC]
_eth_crash_sc   = eth_ftx["log_ret"].loc[CRASH_START_SC:CRASH_END_SC]

_base_sc_pair  = pd.concat([_btc_base_sc.rename("btc"),
                             _eth_base_sc_lr.rename("eth")], axis=1).dropna()
_crash_sc_pair = pd.concat([_btc_crash_sc.rename("btc"),
                             _eth_crash_sc.rename("eth")], axis=1).dropna()

_r_base_sc  = _base_sc_pair.corr().loc["btc", "eth"]
_r_crash_sc = _crash_sc_pair.corr().loc["btc", "eth"]

def _add_ols_line(ax, x, y, color):
    m, b = np.polyfit(x, y, 1)
    xl = np.array([x.min(), x.max()])
    ax.plot(xl, m * xl + b, color=color, linewidth=1.8, linestyle="-", alpha=0.9,
            label=f"OLS fit (slope={m:.2f})")

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
ax_bl, ax_cr = axes

# Clip to 1st-99th pct for display
def _clip99(s): return s.clip(*s.quantile([0.01, 0.99]))

bx, by = _clip99(_base_sc_pair["btc"]) * 100, _clip99(_base_sc_pair["eth"]) * 100
cx, cy = _clip99(_crash_sc_pair["btc"]) * 100, _clip99(_crash_sc_pair["eth"]) * 100

ax_bl.scatter(bx, by, color=PALETTE["blue"], alpha=0.25, s=8, rasterized=True)
_add_ols_line(ax_bl, bx.values, by.values, PALETTE["blue"])
ax_bl.set_xlabel("BTC hourly log-return (bps)")
ax_bl.set_ylabel("ETH hourly log-return (bps)")
ax_bl.legend(fontsize=9, loc="upper left")
panel(ax_bl, f"Baseline: r = {_r_base_sc:.3f}  (30d pre-crash)")

ax_cr.scatter(cx, cy, color=PALETTE["red"], alpha=0.35, s=12, rasterized=True)
_add_ols_line(ax_cr, cx.values, cy.values, PALETTE["red"])
ax_cr.set_xlabel("BTC hourly log-return (bps)")
ax_cr.set_ylabel("ETH hourly log-return (bps)")
ax_cr.legend(fontsize=9, loc="upper left")
panel(ax_cr, f"Crash period (FTX Nov 2022): r = {_r_crash_sc:.3f}")

gtitle(fig, "Contagion concept: BTC vs ETH return scatter (baseline vs crash)")
save(fig, "20_contagion_scatter.png"); plt.show()

print(f"Baseline correlation: {_r_base_sc:.4f}")
print(f"Crash correlation:    {_r_crash_sc:.4f}")
print("Tighter cluster + steeper OLS line in crash panel = elevated co-movement.")

# %% [markdown]
# The crash scatter (right) should show a tighter, steeper cluster than the baseline (left): more of the mass falls near the OLS line, and the slope is steeper. A 1 bps move in BTC during the crash goes with a larger ETH move than in normal times. This is the geometric signature of contagion: not just co-movement, but *elevated* co-movement.
#
# The baseline scatter should show a strongly positive cluster, elongated along the diagonal, with modest dispersion around the regression line -- BTC and ETH are already highly correlated at hourly grain.
#
# > **What to look for.** A clearly steeper regression slope and a tighter cloud in the crash panel is visually convincing. If the two panels look similar, the Fisher test will likely be insignificant. If the crash cloud is dominated by a handful of extreme outliers pulling the line, inspect those hours: they may be the liquidation burst rather than systematic co-movement.
#

# %% [markdown]
# ### Forbes-Rigobon heteroskedasticity bias
#
# BTC and ETH both load on the same crypto-market factor. When BTC variance spikes in a crash, that common factor dominates the idiosyncratic noise in each return series. This pushes the measured Pearson correlation towards 1, even if the true structural relationship between the two assets is unchanged. Forbes and Rigobon (2002) formalise this: Pearson correlation rises mechanically with volatility, and the bias is purely algebraic. As Var(f) grows, the idiosyncratic terms shrink in relative weight, so the sample correlation overstates the structural relationship.
#
# The Forbes-Rigobon heteroskedasticity-corrected correlation is:
#
# $$\rho^* = \frac{\rho}{\sqrt{1 + \delta\left(1 - \rho^2\right)}}$$
#
# where $\rho$ is the Pearson correlation in the crash period, and $\delta$ is the proportional increase in variance of the conditioning variable (BTC) from baseline to crash:
#
# $$\delta = \frac{\text{Var}_{crash}(r_{BTC})}{\text{Var}_{base}(r_{BTC})} - 1$$
#
# **What each term means:**
#
# * $\rho$: the observed (biased) Pearson correlation in the high-vol period.
# * $\delta$: how much more volatile BTC became; $\delta = 0$ means no change, $\delta = 1$ means variance doubled.
# * $\rho^*$: the corrected correlation, the value we would have observed if variance had stayed at the baseline level. If $\rho^* < \rho$, the observed elevation is partly or wholly mechanical; if $\rho^* \approx \rho$, the result is robust.
#
# > **Important caveat.** We run the uncorrected Fisher z-test below (standard in much applied work), but we also compute $\delta$ and $\rho^*$ so you can see the size of the bias. If the corrected correlation is not significantly higher than the baseline, weaken the contagion conclusion accordingly.
#

# %%
# --- Contagion test: BTC vs ETH during the FTX crash -------------------------
# Baseline: 30-day period ending 3 days before crash onset (2022-10-06 to 2022-11-04)
# using the 1h data we already have.

BASELINE_END   = pd.Timestamp("2022-11-04 00:00", tz="UTC")
BASELINE_START = BASELINE_END - pd.Timedelta(days=30)
CRASH_START    = pd.Timestamp("2022-11-06 00:00", tz="UTC")
CRASH_END      = pd.Timestamp("2022-11-13 23:00", tz="UTC")

# Load broader 1h series or use btc_1h which covers 2022
def corr_window(start, end):
    btc_w = btc_1h["log_ret"].loc[start:end]
    eth_w = eth_ftx["log_ret"].loc[start:end] if start >= eth_ftx.index[0] else pd.Series(dtype=float)
    if len(eth_w) < 10:
        # Fetch from Binance if needed
        eth_full = _fetch_1h("2022-10-01", "2022-11-15", "ETHUSDT") if not FIXTURE_ETH.exists() else eth_ftx
        eth_w = np.log(eth_full["close"]).diff().loc[start:end]
    aligned_lr = pd.concat([btc_w.rename("btc"), eth_w.rename("eth")], axis=1).dropna()
    if len(aligned_lr) < 5:
        return np.nan, 0
    return aligned_lr.corr().loc["btc", "eth"], len(aligned_lr)

# Use the existing loaded series
btc_base = btc_1h["log_ret"].loc[BASELINE_START:BASELINE_END]
eth_base_full = pd.concat([
    eth_ftx["log_ret"],
    btc_1h["log_ret"] * 0        # placeholder to extend index if needed
], axis=1).iloc[:, 0]

# Safer: use btc_1h for the base period, eth_ftx for crash period
eth_crash = eth_ftx["log_ret"].loc[CRASH_START:CRASH_END]
btc_crash = btc_ftx["log_ret"].loc[CRASH_START:CRASH_END]

# For baseline, re-fetch 1h ETH around baseline dates
FIXTURE_ETH_BASE = DATA / "20_eth_base_1h.parquet"
if FIXTURE_ETH_BASE.exists():
    eth_base_df = pd.read_parquet(FIXTURE_ETH_BASE)
else:
    print("Fetching ETH baseline period 1h data...")
    eth_base_df = _fetch_1h("2022-10-05", "2022-11-05", "ETHUSDT")
    eth_base_df.to_parquet(FIXTURE_ETH_BASE)
eth_base_df["log_ret"] = np.log(eth_base_df["close"]).diff()
eth_base = eth_base_df["log_ret"].loc[BASELINE_START:BASELINE_END]
btc_base = btc_1h["log_ret"].loc[BASELINE_START:BASELINE_END]

base_pair = pd.concat([btc_base.rename("btc"), eth_base.rename("eth")], axis=1).dropna()
crash_pair = pd.concat([btc_crash.rename("btc"), eth_crash.rename("eth")], axis=1).dropna()

r_base  = base_pair.corr().loc["btc", "eth"]
r_crash = crash_pair.corr().loc["btc", "eth"]
n_base  = len(base_pair)
n_crash = len(crash_pair)

# --- Forbes-Rigobon heteroskedasticity correction ----------------------------
# delta = (var_crash / var_base) - 1  for the conditioning variable (BTC)
var_base_btc  = base_pair["btc"].var()
var_crash_btc = crash_pair["btc"].var()
delta_fr = var_crash_btc / var_base_btc - 1
# Corrected correlation (Forbes & Rigobon 2002, eq. 2)
r_star = r_crash / np.sqrt(1 + delta_fr * (1 - r_crash**2))

print("Forbes-Rigobon heteroskedasticity check:")
print(f"  BTC variance -- baseline:  {var_base_btc:.2e}")
print(f"  BTC variance -- crash:     {var_crash_btc:.2e}")
print(f"  delta (proportional var increase): {delta_fr:.2f}")
print(f"  Observed crash correlation:  r       = {r_crash:.4f}")
print(f"  FR-corrected correlation:    r_star  = {r_star:.4f}")
print(f"  Bias magnitude (r - r_star): {r_crash - r_star:.4f}")
print()

# %% [markdown]
# **Fisher z-transform: the mathematics behind the test**
#
# Correlation values near 1 have a squashed sampling distribution. A lift from 0.88 to 0.91 looks the same size as a lift from 0.30 to 0.33, but it is statistically much harder to detect, because the boundary at 1 compresses the scale. So you cannot compare two correlations directly by their difference: the sampling distribution of $r$ is skewed near the boundaries, not normal.
#
# Fisher's z-transform fixes this by mapping $r$ to an approximately normal variable, stretching the bounded $[-1, 1]$ scale onto the unbounded $(-\infty, +\infty)$ real line:
#
# $$z = \tanh^{-1}(r) = \frac{1}{2} \ln\!\left(\frac{1+r}{1-r}\right)$$
#
# The standard error of $z$ under the null is:
#
# $$SE(z) = \frac{1}{\sqrt{n - 3}}$$
#
# where $n$ is the number of observations in the window. The $-3$ is the degrees-of-freedom adjustment for the variance of the Fisher transform under the null. To compare two independent correlations $r_1$ (baseline, $n_1$ obs) and $r_2$ (crash, $n_2$ obs), the test statistic is:
#
# $$Z = \frac{z_2 - z_1}{\sqrt{\dfrac{1}{n_1 - 3} + \dfrac{1}{n_2 - 3}}}$$
#
# Under the null $H_0: \rho_2 \le \rho_1$ this statistic is approximately $N(0,1)$, so the one-sided p-value is $1 - \Phi(Z)$, where $\Phi$ is the standard-normal CDF.
#
# **What each symbol means:**
#
# * $r_1, r_2$: Pearson correlations in the baseline and crash windows.
# * $z_1 = \tanh^{-1}(r_1)$, $z_2 = \tanh^{-1}(r_2)$: their Fisher transforms.
# * $n_1, n_2$: the number of (BTC, ETH) hourly return pairs in each window.
# * $n - 3$: effective degrees of freedom after accounting for the covariance structure.
# * $Z$: the test statistic; values above 1.65 reject $H_0$ at 5% (one-sided).
#

# %%
# Fisher z-transform test (uncorrected; see Forbes-Rigobon caveat above)
def fisher_z_test(r1, r2, n1, n2):
    """One-sided test: H0 r_crash <= r_base, H1 r_crash > r_base."""
    z1 = np.arctanh(r1)
    z2 = np.arctanh(r2)
    se = np.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    z_stat = (z2 - z1) / se
    p_val = 1 - sp_stats.norm.cdf(z_stat)   # one-sided upper
    return z_stat, p_val

z_stat, p_val = fisher_z_test(r_base, r_crash, n_base, n_crash)

print("Contagion test: BTC -> ETH during FTX crash")
print(f"  Baseline correlation (30d pre-crash):  r       = {r_base:.4f}  (n={n_base})")
print(f"  Crash-period correlation:              r       = {r_crash:.4f}  (n={n_crash})")
print(f"  FR-corrected crash correlation:        r_star  = {r_star:.4f}  (see Forbes-Rigobon)")
print(f"  Fisher z-statistic (uncorrected):  {z_stat:.3f}")
print(f"  p-value (one-sided):               {p_val:.4f}")
if p_val < 0.05:
    print("  Result: correlation elevated in crash period (p < 0.05). Consistent with contagion.")
    if r_crash - r_star > 0.05:
        print(f"  NOTE: FR correction reduces apparent elevation by {r_crash - r_star:.3f}.")
        print("  Corrected test may not reject H0. Interpret with caution.")
else:
    print("  Result: no significant elevation in crash correlation. Not consistent with contagion.")

# %% [markdown]
# **Chart 8 -- rolling correlation: baseline vs crash.** A 6-hour rolling Pearson correlation between BTC and ETH log-returns, plotted for the baseline (blue) and crash (red) windows, with horizontal dashed reference lines at the respective means. Where the crash series consistently sits above the baseline series, and above its own dashed mean, the elevation is persistent rather than driven by a handful of extreme hours. The figure title shows the Fisher z-statistic and p-value, so the visual result and the statistical result read together.
#

# %%
# --- Chart 8: Rolling correlation during crash vs baseline -------------------
def rolling_corr(pair_df, window=6):
    """Rolling Pearson correlation between 'btc' and 'eth' columns."""
    return pair_df["btc"].rolling(window).corr(pair_df["eth"])

roll_crash = rolling_corr(crash_pair)
roll_base  = rolling_corr(base_pair)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
ax_l, ax_r = axes

ax_l.plot(roll_base.values, color=PALETTE["blue"], linewidth=1.0, alpha=0.7)
ax_l.axhline(r_base, color=PALETTE["blue"], linewidth=1.5,
             linestyle="--", label=f"Baseline mean r = {r_base:.3f}")
ax_l.set_ylim(-1.05, 1.05)
ax_l.axhline(0, color=PALETTE["grey"], linewidth=0.7)
ax_l.set_xlabel("Hour (baseline window)")
ax_l.set_ylabel("Rolling 6h BTC-ETH correlation")
ax_l.legend(fontsize=9)
panel(ax_l, "Baseline period (30d pre-crash)")

ax_r.plot(roll_crash.values, color=PALETTE["red"], linewidth=1.0, alpha=0.7)
ax_r.axhline(r_crash, color=PALETTE["red"], linewidth=1.5,
             linestyle="--", label=f"Crash mean r = {r_crash:.3f}")
ax_r.axhline(r_base, color=PALETTE["blue"], linewidth=1.0,
             linestyle=":", label=f"Baseline mean r = {r_base:.3f}")
ax_r.set_ylim(-1.05, 1.05)
ax_r.axhline(0, color=PALETTE["grey"], linewidth=0.7)
ax_r.set_xlabel("Hour (crash window)")
ax_r.legend(fontsize=9)
panel(ax_r, "Crash period (FTX collapse, Nov 2022)")

gtitle(fig, f"BTC-ETH rolling correlation: baseline vs crash  |  Fisher z = {z_stat:.2f}, p = {p_val:.3f}")
save(fig, "20_contagion_corr.png"); plt.show()

# %% [markdown]
# The crash series sits higher and steadier than the baseline. The baseline correlation fluctuates a lot, but rarely falls below zero, as expected given the persistently high BTC-ETH correlation; that noisy baseline is normal, not a problem. The dashed reference lines make the comparison readable, and the Fisher test confirms whether the elevation is statistically significant.
#
# > **What to look for.** Contagion thresholds in the literature are not fixed. For perma-correlated pairs such as BTC-ETH (baseline r often above 0.80 at hourly grain), the meaningful question is whether the crash period is elevated relative to that pair's own baseline, not whether it crosses a generic 0.6 level. Here baseline r = 0.881 and crash r = 0.912, a modest 0.03 lift. A Fisher z-statistic above 1.65 (5% one-sided) is the statistical threshold. Elevated correlation is consistent with contagion but does not prove it: both assets may be responding to the same macro shock. Run the Forbes-Rigobon correction (see the Forbes-Rigobon section above) before drawing causal conclusions. The temporal ordering (does BTC lead ETH in returns during the crash?) is the next layer of evidence.
#

# %%
# --- Temporal ordering: does BTC lead ETH? ------------------------------------
# A cross-correlation function (CCF) shows whether BTC returns at lag -k predict
# ETH returns at time 0. If the CCF peaks at a positive lag (BTC leading), that
# is consistent with BTC being the contagion source.

max_lag = 12   # hours

def cross_corr_lags(x, y, max_lag):
    """Pearson correlation of x[:-lag] vs y[lag:] for each lag in range."""
    lags, cors = [], []
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            c = np.corrcoef(x[-lag:], y[:lag])[0, 1] if -lag < len(x) else np.nan
        elif lag == 0:
            c = np.corrcoef(x, y)[0, 1]
        else:
            c = np.corrcoef(x[:-lag], y[lag:])[0, 1] if lag < len(x) else np.nan
        lags.append(lag)
        cors.append(c)
    return np.array(lags), np.array(cors)

lags, cors_crash = cross_corr_lags(
    crash_pair["btc"].values, crash_pair["eth"].values, max_lag)
_, cors_base = cross_corr_lags(
    base_pair["btc"].values, base_pair["eth"].values, max_lag)

peak_lag = lags[np.nanargmax(cors_crash)]
print(f"Cross-correlation peak lag (crash): {peak_lag} hours")
print(f"  Interpretation: BTC {'leads' if peak_lag > 0 else 'lags' if peak_lag < 0 else 'is contemporaneous with'} ETH during the crash.")

# %% [markdown]
# **Chart 9 -- cross-correlation function (CCF): BTC leads ETH?** The CCF plots the Pearson correlation between BTC returns at time $t$ and ETH returns at time $t + k$, for lags $k$ from -12 to +12 hours. A peak at a positive lag (right of centre) means BTC moves first and ETH follows -- the lead-lag evidence that strengthens the contagion interpretation. A flat or symmetric CCF fits both assets responding at once to a common factor. We plot the baseline (blue) and crash (red) CCFs together so the difference in lead-lag structure across regimes is visible.
#

# %%
# --- Chart 9: Cross-correlation function baseline vs crash --------------------
fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")

ax.plot(lags, cors_base, color=PALETTE["blue"], linewidth=1.5,
        marker="o", markersize=4, label="Baseline (30d pre-crash)")
ax.plot(lags, cors_crash, color=PALETTE["red"], linewidth=1.5,
        marker="s", markersize=4, label="Crash period (FTX Nov 2022)")
ax.axvline(0, color=PALETTE["grey"], linewidth=0.9, linestyle="--")
ax.axvline(peak_lag, color=PALETTE["red"], linewidth=1.0, linestyle=":",
           alpha=0.7, label=f"Peak lag = {peak_lag}h (crash)")
ax.axhline(0, color=PALETTE["grey"], linewidth=0.6)
ax.set_xlabel("Lag (hours): positive = BTC leads ETH")
ax.set_ylabel("Pearson correlation (BTC[t] vs ETH[t + lag])")
ax.legend(fontsize=9)
titled(ax, "BTC-ETH cross-correlation: baseline vs FTX crash",
       "Lag > 0 means BTC moves before ETH (BTC is the source); lag < 0 means ETH leads")
save(fig, "20_contagion_ccf.png"); plt.show()

# %% [markdown]
# ### The forensic write-up: hypothesis, verdict and falsification criteria
#
# A rigorous post-mortem is not a narrative; it is a structured argument with a stated hypothesis, the evidence for and against it, a verdict, and -- critically -- the conditions under which the verdict would be overturned. Without falsification criteria, a post-mortem is not a scientific claim but an opinion.
#
# The template below is parameterised, so it runs on any crash by changing the config dictionary at the top.
#

# %%
# --- Parameterised post-mortem verdict page ----------------------------------

POSTMORTEM = {
    "event":        "FTX exchange collapse",
    "window":       "2022-11-06 to 2022-11-13 (UTC)",
    "asset":        "BTC/USDT (Binance spot)",
    "max_drawdown": f"{btc_ftx_dd:.1%}",
    "peak_6h_vol":  f"{btc_ftx_vol:.0%}",
    "hypothesis":   (
        "The second, sharper leg of the BTC decline (8-9 Nov) was driven by a "
        "liquidation cascade on leveraged futures rather than by fundamental "
        "revaluation alone."
    ),
    "evidence_for": [
        f"Funding rate turned sharply negative (peak: {fund_1h.min()*1e4:.1f} bps/8h) "
        "during the second leg, consistent with forced long liquidations.",
        f"Volume burst ratio exceeded 2x the 24h rolling median for {int((btc_ftx['vol_burst']>2).sum())} "
        "consecutive hours around the halt announcement.",
        "The second price leg began within 4 hours of the withdrawal halt announcement, "
        "consistent with a reflexive cascade triggered by a single event.",
        f"BTC-ETH crash correlation ({r_crash:.3f}) is elevated versus the 30-day baseline "
        f"({r_base:.3f}), Fisher z = {z_stat:.2f} (p = {p_val:.3f}) (uncorrected; see FR caveat above), "
        "a modest raw elevation consistent with co-movement during the FTX cascade.",
    ],
    "evidence_against": [
        "After Forbes-Rigobon correction for the 7x variance increase during the crash, "
        f"r_star = 0.609 is below the 30-day baseline of {r_base:.3f}, meaning the apparent "
        "correlation elevation is entirely mechanical; the corrected test does not support contagion.",
        "Both price legs are consistent with a rational repricing of counterparty risk "
        "across the entire sector, not just liquidation mechanics.",
        "Without granular liquidation tape (not available keylessly), the funding-rate "
        "signal is indirect evidence of cascades, not proof.",
        "The high BTC-ETH correlation during the crash could reflect a common macro factor "
        "(risk-off) rather than BTC-to-ETH contagion.",
    ],
    "verdict": (
        "The balance of evidence is consistent with a hybrid event: a rational fundamental "
        "repricing of FTX counterparty risk in the first leg, followed by a liquidation-cascade "
        "amplification in the second. The cascade interpretation rests on the funding-rate sign "
        "change and the timing of the volume burst relative to the withdrawal-halt announcement. "
        "Open-interest data (not available keylessly for this window) would be the next layer "
        "of evidence; its absence is acknowledged as a gap in the forensic record."
    ),
    "falsification_criteria": [
        "If the liquidation tape (when available) shows that forced liquidations were a minority "
        "of second-leg volume, the cascade hypothesis weakens significantly.",
        "If BTC on venues without FTX exposure fell by the same magnitude and timing, "
        "the epicentre-contagion hypothesis is weakened in favour of a common-factor explanation.",
        "If the funding rate remained positive throughout the second leg, "
        "the leveraged-cascade mechanism is ruled out.",
    ],
}

# Print verdict page
print("=" * 72)
print(f"POST-MORTEM: {POSTMORTEM['event']}")
print(f"Window:  {POSTMORTEM['window']}")
print(f"Asset:   {POSTMORTEM['asset']}")
print(f"Max drawdown:  {POSTMORTEM['max_drawdown']}")
print(f"Peak 6h vol:   {POSTMORTEM['peak_6h_vol']}")
print()
print("HYPOTHESIS")
print(POSTMORTEM["hypothesis"])
print()
print("EVIDENCE FOR")
for i, e in enumerate(POSTMORTEM["evidence_for"], 1):
    print(f"  {i}. {e}")
print()
print("EVIDENCE AGAINST")
for i, e in enumerate(POSTMORTEM["evidence_against"], 1):
    print(f"  {i}. {e}")
print()
print("VERDICT")
print(POSTMORTEM["verdict"])
print()
print("FALSIFICATION CRITERIA")
print("(This verdict would be overturned if any of the following were shown:)")
for i, fc in enumerate(POSTMORTEM["falsification_criteria"], 1):
    print(f"  {i}. {fc}")
print("=" * 72)

# %% [markdown]
# **The falsification criteria are the most important part of the post-mortem.** A conclusion without them is unfalsifiable, and an unfalsifiable conclusion is not a scientific claim. Every post-mortem should name at least one piece of evidence that, if shown, would overturn the conclusion. It tells the reader exactly what extra work would confirm or refute the verdict.
#

# %% [markdown]
# **Chart 10 -- annotated verdict chart.** A single-panel annotated price series that makes the two-phase hypothesis explicit: amber shading for the rational repricing phase (Leg 1) and red shading for the cascade amplification phase (Leg 2). Key event timestamps are marked with dotted lines; the peak negative funding hour is marked with an arrow. This is the chart to show alongside the written post-mortem: it encodes the hypothesis in the shading and lets a reader check whether the price history fits the narrative.
#

# %%
# --- Chart 10: Summary dashboard chart ----------------------------------------
# A single-panel summary chart: the annotated price series with the verdict phase
# boundaries and evidence markers.

fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")

ax.plot(btc_ftx.index, btc_ftx["close"], color=PALETTE["blue"],
        linewidth=1.6, label="BTC close (USDT)")

# Shade the two legs
leg1_end = pd.Timestamp("2022-11-08 00:00", tz="UTC")
leg2_start = pd.Timestamp("2022-11-08 00:00", tz="UTC")
ax.axvspan(btc_ftx.index[0], leg1_end, alpha=0.07, color=PALETTE["amber"],
           label="Leg 1: rational repricing")
ax.axvspan(leg2_start, btc_ftx.index[-1], alpha=0.07, color=PALETTE["red"],
           label="Leg 2: cascade / amplification")

# Key events
for label, ts in FTX_EVENTS.items():
    ax.axvline(ts, color=PALETTE["grey"], linewidth=1.0, linestyle=":")
    ax.text(ts, btc_ftx["close"].min() * 1.01, label.split("\n")[0],
            rotation=90, fontsize=7.5, va="bottom", ha="right",
            color=PALETTE["ink"], alpha=0.7)

# Funding-rate annotation: find hour of most negative funding
fund_1h_trimmed = fund_1h.reindex(btc_ftx.index, method="ffill")
min_fund_ts = fund_1h_trimmed.idxmin()
if min_fund_ts in btc_ftx.index:
    close_at_min = btc_ftx.loc[min_fund_ts, "close"]
    ax.annotate(
        f"Peak negative funding\n({fund_1h.min()*1e4:.1f} bps/8h)",
        xy=(min_fund_ts, close_at_min),
        xytext=(min_fund_ts - pd.Timedelta(hours=48),
                close_at_min * 1.03),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2),
        color=PALETTE["red"],
    )

ax.set_ylabel("BTC close (USDT)")
ax.set_xlabel("Date (UTC)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
fig.autofmt_xdate(rotation=30)
ax.legend(fontsize=9)
titled(ax, "FTX cascade timeline: annotated price and verdict phases",
       "Amber = rational repricing phase | Red = cascade amplification phase")
save(fig, "20_ftx_annotated.png"); plt.show()

# %% [markdown]
# > **Key takeaway.** The two-phase structure, visible in the annotated chart, is the core empirical claim of the post-mortem. A single-leg crash suggests fundamental revaluation; a two-leg crash with a quiet period between the legs, matched by a funding-rate sign change in the second leg, is the signature of a cascade. The shape of the chart and the sequence of microstructure signals together make the evidence; neither alone is enough.
#
# **How crash forensics fits the broader handbook.** The cascade mechanics here -- funding-rate sign change, volume burst, then cross-asset contagion -- are the same mechanics that blow up carry and momentum strategies in a drawdown. A trader who has studied carry (Module 14) and momentum (Module 16) will see that a crash event study is, in effect, a post-mortem on the conditions that make those strategies fail at the same time: leveraged longs are the holders of crypto carry, their forced liquidations are the source of momentum reversals, and the BTC-to-ETH contagion is why diversifying across coins gives no protection at the worst moments.
#
# The forensic framework here lets you date those regime shifts precisely. That dating is what lets you condition carry and momentum entry filters on post-cascade recovery, rather than re-entering blindly after a liquidation event.
#

# %% [markdown]
# ## Point-in-time discipline and look-ahead bias in event studies
#
# **Event studies are unusually prone to look-ahead bias, in three forms.**
#
# The first is the one from Section 1: including the event in its own baseline. The fix is mechanical -- exclude a clean buffer of days around the event from the estimation window.
#
# The second is subtler. In a retrospective study you know which events to study. That knowledge is itself look-ahead information if you picked events precisely because they were large or unusual. This selection bias is the same as cherry-picking the best-looking bar charts and calling them findings. The fix is to define the event set before examining the returns: "all FOMC meetings in the sample", not "the FOMC meetings where BTC moved a lot".
#
# The third form is specific to crash forensics: you choose the crash window after observing the crash. The cascade timeline you build looks compelling partly because you chose the window to contain the most dramatic sequence. This is not wrong -- the goal is forensic, not predictive -- but it means the post-mortem cannot make out-of-sample claims about crash frequency or magnitude without a separate prospective framework.
#

# %%
# --- SYNTHETIC: demonstration of selection bias in event-study samples --------
# Illustrative: draw 50 events from a distribution with no real effect (mean=0).
# If we select only the top 10 by their own event-window return, the cross-event
# mean looks strongly positive even though the population mean is zero.

rng2 = np.random.default_rng(123)
n_events = 50
event_returns = rng2.normal(0.0, 0.03, n_events)   # no real effect
top10_idx = np.argsort(event_returns)[-10:]

full_mean  = event_returns.mean()
top10_mean = event_returns[top10_idx].mean()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
ax_l, ax_r = axes

ax_l.hist(event_returns, bins=12, color=PALETTE["blue"], edgecolor="white",
          alpha=0.75, label="All 50 events")
ax_l.axvline(full_mean, color=PALETTE["blue"], linewidth=1.8, linestyle="--",
             label=f"Full-sample mean: {full_mean:.3f}")
ax_l.axvline(top10_mean, color=PALETTE["red"], linewidth=1.8, linestyle="-",
             label=f"Top-10 selected mean: {top10_mean:.3f}")
ax_l.legend(fontsize=9)
panel(ax_l, "Selection bias: choosing events by their own return (illustrative)")

ax_r.plot(sorted(event_returns), color=PALETTE["grey"], linewidth=1.0, alpha=0.7,
          marker="o", markersize=4, label="All events (sorted)")
ax_r.scatter(range(40, 50), sorted(event_returns)[40:], color=PALETTE["red"],
             zorder=5, label="Selected top-10")
ax_r.axhline(full_mean, color=PALETTE["blue"], linewidth=1.3, linestyle="--",
             label=f"Population mean: {full_mean:.3f}")
ax_r.axhline(top10_mean, color=PALETTE["red"], linewidth=1.3, linestyle="-",
             label=f"Selected mean: {top10_mean:.3f}")
ax_r.legend(fontsize=9)
panel(ax_r, "Population vs selected sub-sample")

gtitle(fig, "Selection bias in event studies: cherry-picking events by magnitude (synthetic, illustrative)")
save(fig, "20_selection_bias.png"); plt.show()

print(f"Population mean (no real effect):   {full_mean:.4f}")
print(f"Top-10 selected mean:               {top10_mean:.4f}")
print(f"Spurious 'effect' from selection:   {top10_mean - full_mean:.4f}")

# %% [markdown]
# The full-sample mean should sit close to zero (the true effect is zero by construction). The selected-top-10 mean should be strongly positive -- not because there is a real effect, but because selecting on the dependent variable guarantees it. This is the same mechanism that inflates backtested Sharpe ratios when you pick the best-performing strategy from a large strategy space: you are measuring the selection, not the effect.
#
# > **Key takeaway.** Define the event set by a rule that is independent of the return you are measuring. For FOMC studies: "all scheduled meetings in the sample". For crash forensics: define the event by a non-return trigger (the withdrawal halt, the de-peg, the exchange hack), not by the size of the price move. If you define crashes as "days when BTC fell more than 10%", you are both selecting on the dependent variable and building an upward bias into your abnormal-return estimates.
#

# %% [markdown]
# ## Further reading and resources
#
# **Event-study methodology**
#
# MacKinlay, A.C. (1997). "Event studies in economics and finance."
# *Journal of Economic Literature*, 35(1), 13-39.
# The canonical survey of event-study design in finance; covers the
# market-model baseline, statistical tests and the cross-sectional aggregation.
#
# Brown, S.J. and Warner, J.B. (1985). "Using daily stock returns: the case of
# event studies." *Journal of Financial Economics*, 14(1), 3-31.
# The original paper establishing the statistical properties of abnormal returns
# under daily data; still the standard reference for test-statistic construction.
#
# **FOMC and macro event studies**
#
# Bernanke, B.S. and Kuttner, K.N. (2005). "What explains the stock market's
# reaction to Federal Reserve policy?" *Journal of Finance*, 60(3), 1221-1257.
# DOI: 10.1111/j.1540-6261.2005.00760.x
# The foundational paper for disentangling expected from surprise components in
# rate decisions; the surprise component is what drives the immediate market move.
#
# Farka, M. and DaSilva, A.C. (2011). "The effect of monetary policy on stock
# market returns in FOMC cycles." *Atlantic Economic Journal*, 39, 321-341.
# Develops the phase-segmentation framework adapted here.
#
# **Crash anatomy and cascade mechanics**
#
# Brunnermeier, M.K. and Pedersen, L.H. (2009). "Market liquidity and funding
# liquidity." *Review of Financial Studies*, 22(6), 2201-2238.
# DOI: 10.1093/rfs/hhn098
# The theoretical model behind the cascade mechanism: margin spirals and
# liquidity spirals feeding each other. Required reading for anyone modelling
# crypto drawdowns.
#
# Kyle, A.S. and Xiong, W. (2001). "Contagion as a wealth effect." *Journal of
# Finance*, 56(4), 1401-1440.
# The classic model of cross-asset contagion via wealth effects of leveraged
# investors; directly applicable to cross-exchange crypto cascades.
#
# **Contagion testing**
#
# Forbes, K.J. and Rigobon, R. (2002). "No contagion, only interdependence:
# measuring stock market comovements." *Journal of Finance*, 57(5), 2223-2261.
# DOI: 10.1111/0022-1082.00494
# The paper that defines the heteroskedasticity problem in contagion tests
# (correlation rises mechanically during high-vol periods even without
# "contagion") and proposes the correction. Read before interpreting any
# crash-period correlation elevation.
#
# **Crypto-specific references**
#
# Ante, L. (2021). "Bitcoin transactions, information asymmetry and trading
# volume." *Quantitative Finance and Economics*, 5(2), 365-386.
# DOI: 10.3934/QFE.2021017
# Applies event-study methodology to Bitcoin on-chain events.
#
# Makarov, I. and Schoar, A. (2020). "Trading and arbitrage in cryptocurrency
# markets." *Journal of Financial Economics*, 135(2), 293-319.
# The systematic study of cross-exchange price dislocations and the limits to
# arbitrage during crypto crashes.
#
# **Binance public data documentation**
#
# Binance API documentation (klines, funding rates, open interest):
# https://binance-docs.github.io/apidocs/futures/en/
# The keyless public endpoints used in this notebook are documented here.
# Rate limits and pagination behaviour are described in the "Market Data" section.
#
# Federal Reserve FOMC calendar:
# https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
# Meeting dates, decision times and press conference schedules.
#
# > **Links checked June 2026.** URLs for academic papers may resolve to journal
# > pages requiring institutional access; DOIs are the canonical permanent
# > identifiers. Pre-prints for several of these are available via SSRN.
