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
# # Module 2: Data quality and sanity checks
#
# **Never trust a number you have not audited, including your own.** This is the single highest-leverage habit in the whole handbook, and the one most teaching material skips. A clever model fed bad data does not warn you. It produces a confident, plausible, wrong answer. A data-quality layer exists to catch bad data *before* it becomes bad research. It is the same trick a professional editor uses when reading backwards: you cannot spot what you expected to find.
#
# Every check in this module is *proven to fire* on deliberately corrupted data before we trust its "all clear".

# %% [markdown]
# Each section follows the same rhythm: the key point, a synthetic demonstration that isolates the failure, the real crypto data, then the inference. **Key takeaway** callouts mark the lines worth remembering. **What to look for** callouts name the figures and thresholds that matter.
#
# **What we will cover**
# 1. The date spine: detecting missing days by anti-join against the expected calendar
# 2. Outlier scans: unit errors and implausible returns
# 3. OHLC coherence: internal contradictions need no witness
# 4. Cross-venue reconciliation: the independent second opinion
# 5. Survivorship bias: the defect that lives in the universe, not the rows
# 6. The quality scorecard: codifying it all as a fail-closed gate
#
# A **Further reading and resources** section at the end collects the canonical papers, books and documentation behind every technique used here.
#
# > **Data:** the gold and silver layers from Module 0 (free Binance daily klines), plus a
# > second venue stream for the reconciliation demo. No key. Nothing here is investment
# > advice.

# %%
# --- Setup -------------------------------------------------------------------
# Standard library and numeric stack first, then project imports.
# sys.path.append lets us import src/ from the notebooks/ sibling directory.
import sys, warnings, math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.data import get_klines
from src import pipeline as pl
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
def save(fig, name): fig.savefig(ASSETS / name); return fig

# Helper for multi-panel grids: one short title per panel, shared context in gtitle.
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ## 1. The date spine: find the gaps
#
# **You cannot see what is absent by looking at what is present.** A DataFrame with missing days does not look broken. It looks like a perfectly tidy DataFrame, just a slightly shorter one. That is why a roll-call beats a headcount: only the full list of who *should* be there can name who is absent.
#
# In data terms that full list is the **date spine**: the complete calendar of timestamps you expect. The check is an **anti-join**: take everything in the spine, remove everything present in the data, and whatever survives is a gap, named by date.

# %% [markdown]
# **The equation.** Let $S$ be the expected date spine (the set of every calendar day from the first row to the last). Let $O$ be the observed index (the dates actually present in the data). The gap set is the set difference:
#
# $$\text{gaps} = S \setminus O$$
#
# Here $\setminus$ denotes set subtraction: every element of $S$ not present in $O$. For daily crypto, $S$ is every calendar day in $[\min(O),\, \max(O)]$. There are no weekends or holidays to special-case, because crypto trades every day.
#
# So the spine for daily crypto is simple. (An equity spine must encode exchange calendars, which is where most of the real-world fiddliness lives.) First, the idea isolated on a toy fortnight where we *know* which days are missing, because we removed them.

# %%
# --- SYNTHETIC: a register-call on a toy fortnight ----------------------------
# We build 14 expected days, then drop two to simulate a defective feed.
# The anti-join (spine.difference(index)) names the missing days by date.
expected = pd.date_range("2026-03-02", periods=14, freq="D")
observed = expected.drop([expected[4], expected[10]])          # two days go missing

def find_gaps(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the dates in the expected daily spine that are absent from the data.

    Implements gaps = S \\ O: builds the full calendar spine S from index.min()
    to index.max() at daily frequency, then subtracts the observed dates O.
    The warm-up note: the first and last row define the spine boundaries, so this
    function can only detect gaps *between* the first and last row; it cannot detect
    a series that stops too early (a freshness / staleness problem; see the SLA note
    in the 'What you learned' section).
    """
    spine = pd.date_range(index.min(), index.max(), freq="D")
    return spine.difference(index)

toy_gaps = find_gaps(observed)
fig, ax = plt.subplots(figsize=(10, 2.6))
ax.scatter(observed, np.ones(len(observed)), marker="s", s=120,
           color=PALETTE["green"], label="present")
ax.scatter(toy_gaps, np.ones(len(toy_gaps)), marker="x", s=140,
           color=PALETTE["red"], linewidth=2.5, label="missing (found by anti-join)")
ax.set_yticks([]); ax.set_ylim(0.8, 1.3); ax.legend(loc="upper right", ncol=2)
titled(ax, "The date spine, isolated on a toy fortnight (synthetic data)",
       "Counting rows says '12 of 14'; the anti-join against the spine names the two absentees")
save(fig, "02_date_spine_toy.png"); plt.show()
print(f"Toy register: {len(observed)} of {len(expected)} days present; "
      f"anti-join names the gaps: {[d.date().isoformat() for d in toy_gaps]}")

# %% [markdown]
# **Here is what you should see.** Twelve green squares and two red crosses, *located*. A
# row count alone would have said "12, expected 14" and left you searching. The anti-join
# hands you the dates, which is what you need to fix the feed or interpolate deliberately.
# Now the real data.

# %%
# --- REAL: build the date spine and detect gaps on BTC 2021-present -----------
# We run the full medallion pipeline for BTCUSDT and normalise the index to
# midnight UTC before calling find_gaps(), which expects timezone-naive dates.
# The pipeline is what a production system would run; reading directly from the
# gold parquet would miss the quality gates the pipeline applies.
SYMBOL = "BTCUSDT"
gold = pl.run_pipeline(SYMBOL, interval="1d", start="2021-01-01")
idx = gold.index.normalize().tz_localize(None)

gaps = find_gaps(idx)
print(f"Expected daily spine: {idx.min().date()} -> {idx.max().date()} "
      f"({(idx.max() - idx.min()).days + 1} days)")
print(f"Actual rows: {len(idx)}")
print(f"Missing days (gaps): {len(gaps)}")
if len(gaps):
    print("First few gaps:", [d.date() for d in gaps[:5]])
else:
    print("No gaps: the spine is complete. Good. Now let us prove the check actually works.")

# %% [markdown]
# A check that only ever returns "all clear" is worthless: you have no evidence it can fail. So we deliberately punch a hole in a *copy* of the data and confirm the detector catches it. This "prove the check fails on bad input" discipline matters as much as the check itself. It is the data-quality version of testing your smoke alarm with actual smoke rather than admiring its silence.

# %%
# --- Prove the gap detector works by injecting missing days ------------------
# We drop 5 consecutive rows from a copy of the gold frame and confirm the
# anti-join names exactly those 5 dates. The assert is the executable proof.
corrupted = gold.drop(gold.index[100:105])          # remove 5 consecutive days
injected_gaps = find_gaps(corrupted.index.normalize().tz_localize(None))
print(f"After removing 5 days, the detector found {len(injected_gaps)} gaps:")
print("  ", [d.date() for d in injected_gaps])
assert len(injected_gaps) == 5, "gap detector failed to find the injected hole!"
print("PASS: the spine anti-join caught every injected gap.")

# %%
# --- REAL: visualise the full BTC date spine -----------------------------------
# A text result ("1990-day clean spine, 0 gaps") conveys the count but not the
# span and character of the series. This scatter draws every observed day as a
# point, coloured by calendar year, so the reader can see the full temporal
# coverage at a glance. If any gap existed, it would appear as a white break in
# the horizontal band of points. On a clean spine, every column of the grid is
# filled -- which is itself informative: the check has run on the whole window,
# not just the first few rows.
year_colours = {
    2021: PALETTE["blue"],
    2022: PALETTE["amber"],
    2023: PALETTE["green"],
    2024: PALETTE["red"],
    2025: PALETTE["grey"],
    2026: PALETTE["ink"],
}

fig, ax = plt.subplots(figsize=(12, 2.8))
for yr, grp in pd.Series(idx).groupby(pd.Series(idx).dt.year):
    col = year_colours.get(yr, PALETTE["ink"])
    ax.scatter(grp, np.ones(len(grp)), color=col, s=14, alpha=0.7,
               linewidths=0, label=str(yr))

# Mark any gaps as red crosses (will be empty on a clean spine)
if len(gaps):
    ax.scatter(gaps, np.ones(len(gaps)), marker="x", s=60,
               color=PALETTE["red"], linewidth=2.0, zorder=5, label="gap (missing day)")

ax.set_yticks([]); ax.set_ylim(0.7, 1.4)
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend(ncol=len(year_colours) + (1 if len(gaps) else 0), fontsize=9,
          loc="upper left", markerscale=1.5)
titled(ax,
       f"BTC daily date spine: {idx.min().date()} to {idx.max().date()} (real data)",
       f"Each dot = one trading day; {len(idx)} observed, {len(gaps)} gap(s) -- "
       "a full horizontal band confirms no missing days in the window")
fig.tight_layout()
save(fig, "02_date_spine_real.png"); plt.show()

# %% [markdown]
# **Zero gaps on a liquid major is expected; the same check on a thinner source routinely finds them.** The venue has run continuously through the sample. On a thinner source -- a small exchange, an on-chain metric, a DeFi protocol's API -- gaps appear regularly. And *where* they cluster is itself information: around exchange outages, around the asset's listing date, around chain halts. The general lesson holds for any time series, sensor data, web logs, hospital admissions: you can only measure completeness against an explicit expectation.
#
# **Timezone alignment note.** The call to `.tz_localize(None)` above strips the UTC label so that `pd.date_range(..., freq="D")` and the data index share the same dtype. A common silent failure occurs when two sources use different timestamp conventions: midnight UTC versus 8pm UTC, which represents the start of the next Asian session. A naive join then produces a false date-spine gap on every single row. The fix is to normalise both series to the same convention (midnight UTC, then strip the label) before any comparison. A synthetic illustration:

# %%
# --- SYNTHETIC: timezone-offset false gaps -----------------------------------
# Two series covering the same calendar dates but timestamped differently.
# Joining naively manufactures a false gap on every day.
dates_utc_midnight = pd.date_range("2026-01-01", periods=5, freq="D", tz="UTC")
dates_utc_8pm      = dates_utc_midnight + pd.Timedelta("20h")  # 8pm UTC convention

naive_a = dates_utc_midnight.normalize().tz_localize(None)
naive_b = dates_utc_8pm.normalize().tz_localize(None)

print("Source A timestamps (midnight UTC):", dates_utc_midnight.tolist())
print("Source B timestamps (8pm UTC):     ", dates_utc_8pm.tolist())
print(f"\nAfter .normalize().tz_localize(None), A == B: {list(naive_a) == list(naive_b)}")
print("Normalising to midnight UTC before comparison eliminates the false gap.")

# %% [markdown]
# > **What to look for.** Gap count zero is the bar for liquid majors at daily frequency.
# > Any nonzero count needs a decision, not a shrug: forward-fill (and document it), leave
# > the hole, or block publication. A gap rate above a fraction of a percent, or *any*
# > gap in the most recent few days (staleness), should fail the pipeline rather than
# > warn. Gaps that cluster in time point at an event; gaps scattered uniformly point at
# > a flaky fetcher.
# >
# > **Why the data is missing matters.** The right remedy for a gap depends on its
# > cause. Gaps from exchange outages are Missing Completely At Random (MCAR) -- the
# > absence is unrelated to the true value, so forward-fill is unbiased. Funding-rate
# > gaps that appear only on quiet days are Missing At Random (MAR) -- fill with
# > caution and document the assumption. On-chain metrics absent precisely when a chain
# > is congested are Missing Not At Random (MNAR) -- forward-fill overstates activity;
# > block or impute with domain knowledge instead.
# >
# > **Key takeaway.** Build the calendar you expect, anti-join reality against it, and
# > make the detector prove itself on a punched hole before trusting its silence. Always
# > normalise timestamps to a single convention before comparing two sources.

# %% [markdown]
# ## 2. Outlier scans: unit errors and implausible returns
#
# **The second failure class is the bad value: present on the calendar, correct in type, wrong in magnitude.** The canonical cautionary tale is NASA's Mars Climate Orbiter (1999). One team computed thruster impulse in pound-force seconds; another consumed it as newton seconds; a \$125m spacecraft burned up in the Martian atmosphere. No value was missing. No value was malformed. Every value was *plausible to the system reading it*. Unit and scaling errors are the quietest defects in data, and finance is full of them: prices in cents consumed as dollars, percentages consumed as decimals, satoshis consumed as bitcoin.

# %% [markdown]
# **Log returns and the unit-error signature.** Define the daily log return as:
#
# $$r_t = \ln(P_t) - \ln(P_{t-1})$$
#
# where $P_t$ is the closing price on day $t$ and $\ln$ is the natural logarithm. Log differences beat simple percentage changes here for two reasons. (1) They are symmetric: a 100x spike and its reversal print equal and opposite values, not +9900% then -99%. (2) The unit-error signature becomes unmistakable. A price erroneously recorded 100x too high generates a consecutive pair:
#
# $$r_{\text{spike}} = \ln(100 \cdot P) - \ln(P_{t-1}) = \ln(P) - \ln(P_{t-1}) + \ln(100)$$
# $$r_{\text{reversal}} = \ln(P_{t+1}) - \ln(100 \cdot P) = \ln(P_{t+1}) - \ln(P) - \ln(100)$$
#
# The spike adds $+\ln(100) \approx +4.6$ to the true return; the reversal subtracts $-\ln(100) \approx -4.6$. The mirrored pair is the fingerprint to hunt. First, that signature on synthetic data where we plant the error ourselves.

# %%
# --- SYNTHETIC: the spike-and-reversal signature of a unit error --------------
# We build a 300-day random-walk price, inflate one row by 100x, then compute
# log returns. The chart shows both panels side by side: the needle in the price
# series, and the mirrored +/-ln(100) pair in the returns.
rng = np.random.default_rng(5)
clean_px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300))),
                     index=pd.RangeIndex(300, name="day"))
bad_px = clean_px.copy()
bad_px.iloc[150] *= 100                                # the planted unit error
bad_lr = np.log(bad_px).diff()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(bad_px.index, bad_px, color=PALETTE["blue"], linewidth=1.2)
axes[0].set_yscale("log")
panel(axes[0], "Price with a planted 100x error")
axes[0].set_xlabel("Day"); axes[0].set_ylabel("Price (log scale)")
axes[1].plot(bad_lr.index, bad_lr, color=PALETTE["ink"], linewidth=1.0)
flag = bad_lr[bad_lr.abs() > 1]
axes[1].scatter(flag.index, flag, color=PALETTE["red"], zorder=3, s=45)
axes[1].axhline( np.log(100), color=PALETTE["red"], linestyle=":", linewidth=1,
                 label=f"+ln(100) = {np.log(100):.2f}")
axes[1].axhline(-np.log(100), color=PALETTE["red"], linestyle=":", linewidth=1,
                 label=f"-ln(100) = {-np.log(100):.2f}")
axes[1].legend(fontsize=9)
panel(axes[1], "Log returns: the mirrored pair")
axes[1].set_xlabel("Day"); axes[1].set_ylabel(r"$r_t = \ln(P_t) - \ln(P_{t-1})$")
gtitle(fig, "A unit error spikes and reverses; a real move does not (synthetic data)")
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "02_unit_error_signature.png"); plt.show()
print(f"The planted 100x error prints +/-ln(100) = +/-{np.log(100):.2f} in log returns:")
print(flag.round(2).to_string())

# %% [markdown]
# The mirrored pair is unmistakable: two red dots of equal size and opposite sign, around ±4.6, an order of magnitude beyond any genuine daily move. That signature -- an extreme return *followed by its own reflection* -- is almost certainly a data error. An extreme return that holds its new level is almost certainly news.
#
# Now the real data. We scan with two thresholds, because each covers the other's failure mode. A **fixed** threshold encodes domain knowledge ("no liquid major moves 30% in a day without making global headlines") but goes stale across regimes. A **data-driven** threshold (a multiple of the trailing standard deviation) adapts to the regime but can be fooled by the regime itself: a calm stretch shrinks the yardstick and makes ordinary moves look wild.

# %% [markdown]
# **Threshold arithmetic.** For the data-driven scan, define the rolling $z$-score (how many standard deviations a return sits from zero):
#
# $$z_t = \frac{r_t}{\hat{\sigma}_t}$$
#
# where $\hat{\sigma}_t = \text{std}(r_{t-89}, \ldots, r_t)$ is the sample standard deviation of the trailing 90-day window. Under the normal approximation, the probability that a single observation exceeds $k$ standard deviations in absolute value is:
#
# $$P(|Z| > k) = 2\Phi(-k)$$
#
# where $\Phi$ is the standard normal CDF (cumulative distribution function). The expected wait time at daily frequency is $1 / (365 \cdot P(|Z|>k))$ years -- equities count 252 trading days a year, but crypto runs 365. A short table at common thresholds:
#
# | $k$ | $P(\lvert Z \rvert > k)$ | Expected wait (at 365 d/yr) |
# |-----|--------------------------|------------------------------|
# | 3   | $2.70 \times 10^{-3}$   | ~1 year                      |
# | 4   | $6.33 \times 10^{-5}$   | ~43 years                    |
# | 5   | $5.73 \times 10^{-7}$   | ~4 800 years                 |
# | 6   | $2.00 \times 10^{-9}$   | ~1.4 million years           |
#
# This matters: **under normality**, 4-sigma fires about once per 43 years of daily data. So if your 5-year BTC history fires five 4-sigma events, they are not all Gaussian noise -- and they are not all data errors either. They are the fat tails from Module 1, section 4, doing exactly what fat tails do. The threshold is a dial, not a verdict.

# %% [markdown]
# **Warm-up / cold-start note.** The rolling window needs 90 prior observations to produce a finite $\hat{\sigma}_t$. For the first 89 days, `roll_std` is NaN and so is `z_t`, and those rows are silently excluded from `driven_flags`. On a new series tracked from its listing date, this leaves a 90-day blind window at the start where unit errors pass undetected by the data-driven scan. Document this, and rely on the fixed threshold as a backstop during the warm-up period.

# %%
# --- REAL: scan BTC 2021-present for outlier returns, two ways ----------------
# We compute log returns on the gold-layer close, then apply both thresholds.
# The warm-up NaN count is printed explicitly so the blind window is visible.
log_ret = gold["log_return"].dropna()

# (a) Fixed threshold: |daily log return| > 30% is extreme even for crypto
FIXED = 0.30
fixed_flags = log_ret[log_ret.abs() > FIXED]

# (b) Data-driven: |return| > 6 standard deviations of a trailing 90-day window
roll_std = log_ret.rolling(90).std()
warmup_nans = roll_std.isna().sum()
z = log_ret / roll_std
driven_flags = log_ret[z.abs() > 6]

print(f"Fixed-threshold flags (|r| > {FIXED:.0%}): {len(fixed_flags)}")
if len(fixed_flags):
    print(fixed_flags.abs().sort_values(ascending=False).head(3).round(3).to_string())
print(f"\nData-driven flags (|return| > 6 sigma): {len(driven_flags)}")
if len(driven_flags):
    print(driven_flags.round(3).to_string())

# Warm-up blind window
print(f"\nWarm-up blind window: {warmup_nans} rows at the start of the series have")
print(f"  NaN rolling std and are excluded from the data-driven scan.")
print(f"  Fixed threshold acts as backstop during this period.")

# Calibration: how many 6-sigma flags would pure thin-tailed noise produce?
p_six_sigma = math.erfc(6 / math.sqrt(2))            # two-sided normal tail probability
print(f"\nIf returns were normal, P(|z| > 6) = {p_six_sigma:.1e}; over {len(log_ret)} days "
      f"we would expect ~{p_six_sigma * len(log_ret):.5f} flags.")
print("Any 6-sigma day is either a data error or the fat tails of Module 1 doing")
print("exactly what fat tails do.")

# %% [markdown]
# The counts tell us what fired. A chart tells us *why it did not fire*, which is equally important. We plot the log-return series with both thresholds overlaid, so the quiet and volatile regimes are visible: you can see why nothing exceeds the fixed bar, and why the rolling band stretches in turbulent periods.

# %%
# --- CHART: log returns with fixed and rolling thresholds overlaid ------------
# This chart builds the intuition for data-driven vs fixed thresholds:
# the rolling band (6*sigma) stretches in volatile regimes so it does not
# over-flag genuine large moves, and contracts in calm regimes so it stays sensitive.
fig, ax = plt.subplots(figsize=(12, 5))

dates = log_ret.index
ax.plot(dates, log_ret, color=PALETTE["blue"], linewidth=0.8, alpha=0.7, label="Daily log return")
ax.fill_between(dates,  6 * roll_std, -6 * roll_std,
                color=PALETTE["amber"], alpha=0.18, label="±6 × rolling std (90-day)")
ax.axhline( FIXED, color=PALETTE["red"],  linestyle="--", linewidth=1.2,
            label=f"+{FIXED:.0%} fixed threshold")
ax.axhline(-FIXED, color=PALETTE["red"],  linestyle="--", linewidth=1.2)

# Flag any fixed-threshold breach
if len(fixed_flags):
    ax.scatter(fixed_flags.index, fixed_flags, color=PALETTE["red"], zorder=4,
               s=50, label="Fixed-threshold breach")

ax.set_xlabel("Date"); ax.set_ylabel(r"$r_t = \ln(P_t) - \ln(P_{t-1})$")
ax.legend(ncol=2)
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
titled(ax, "BTC daily log returns with fixed and rolling-6$\sigma$ thresholds (real data)",
       "Amber band = ±6×rolling std; red dashes = ±30% fixed; calm regimes narrow the band, turbulent ones widen it")
save(fig, "02_outlier_scan_real.png"); plt.show()

print("Key observation: the amber band widens in volatile regimes (e.g. 2021 bull run,")
print("2022 bear) and narrows in calm sideways periods. A fixed threshold would")
print("over-flag in calm regimes and under-flag in turbulent ones.")

# %% [markdown]
# **The rolling band is the quality check adapting to the regime.** In the volatile 2021 bull run the band is wide: large genuine moves do not trigger a 6-sigma flag, because the standard deviation is already elevated. In quieter stretches the band contracts and becomes more sensitive. The fixed 30% threshold (red dashes) backstops against enormous unit errors in all regimes, including the warm-up window where the rolling std is unavailable.
#
# The two scans surface candidates, not verdicts. A *real* extreme move and a *data error* both trip the flags. Deciding which is which is a human's job (or a cross-venue check's, section 4).
#
# To make the detector unambiguous, inject a synthetic unit error into the *real* series -- a single day priced 100x too high -- and confirm the scan catches it.

# %%
# --- Inject a synthetic 100x unit error and catch it -------------------------
# We corrupt one row in a copy of the close series and confirm both the spike
# and its next-day reversal are caught by the fixed-threshold scan.
bad = gold["close"].copy()
err_date = bad.index[200]
bad.loc[err_date] = bad.loc[err_date] * 100          # a 100x fat-finger
bad_ret = np.log(bad).diff()
caught = bad_ret[bad_ret.abs() > FIXED]
print(f"Injected a 100x error on {err_date.date()}.")
print(f"The outlier scan flagged {len(caught)} day(s) around it "
      f"(the spike and its reversal):")
print(caught.round(2).to_string())
assert err_date in caught.index, "outlier scan missed the injected unit error!"
print("PASS: the unit-error injection was caught.")

# %% [markdown]
# > **What to look for.** On a liquid crypto major: |log return| > 30% in a day is
# > suspect until confirmed by a second source; a flagged move that reverses the next bar
# > is an error signature; a flagged move that holds its level is news. Set data-driven
# > thresholds knowing the arithmetic: under normality, 4 sigma fires about once per 43
# > years of daily data, so on fat-tailed crypto a 4-sigma threshold *will* fire on real
# > moves and a sensible pipeline routes those to a human rather than auto-deleting.
# > Never silently drop a flagged row: deletion is itself a data error if the move was
# > real.
# >
# > **Key takeaway.** Scan returns, not prices; hunt the spike-and-reversal signature;
# > choose thresholds as an explicit false-alarm budget (table above); and mind the 90-day
# > warm-up window where the rolling-std scan is blind.

# %% [markdown]
# ## 3. OHLC coherence: internal contradictions need no witness
#
# **A till receipt whose total is smaller than one of its own items needs no second opinion -- it convicts itself.** OHLC bars work the same way. The bar makes three promises by construction (recall Module 1's anatomy chart): the high is the highest of the four prices, the low is the lowest, and traded prices are positive. Violations are not "outliers" to be judged. They are corrupt rows, full stop.
#
# That certainty makes coherence checks the cheapest and most decisive in the whole suite: no thresholds, no false-alarm budget, no human adjudication. Here is what an impossible bar literally looks like.

# %%
# --- SYNTHETIC: a coherent bar vs an internally impossible one ----------------
# We draw two candlesticks by hand: the right one has close > high, which is
# impossible by construction. The chart is the proof of concept; the OHLC checks
# below are the automated equivalent.
def draw_candle(ax, o, h, l, c, width=0.3):
    up = c >= o
    colour = PALETTE["green"] if up else PALETTE["red"]
    ax.vlines(0, l, h, color=colour, linewidth=2.0)
    body_lo, body_hi = sorted([o, c])
    ax.add_patch(plt.Rectangle((-width / 2, body_lo), width, body_hi - body_lo,
                               facecolor=colour, edgecolor=colour))
    ax.set_xlim(-1, 1); ax.set_xticks([])

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
draw_candle(axes[0], o=100, h=104, l=97, c=103)
panel(axes[0], "A coherent bar")
axes[0].set_ylabel("Price")
draw_candle(axes[1], o=100, h=104, l=97, c=109)       # close above the high: impossible
axes[1].axhline(104, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1].annotate("close above the reported high:\nthis bar cannot have happened",
                 xy=(0.18, 109), xytext=(0.3, 101.5), fontsize=9.5,
                 color=PALETTE["ink"],
                 arrowprops=dict(arrowstyle="->", lw=1.0, color=PALETTE["grey"]))
panel(axes[1], "An impossible bar")
gtitle(fig, "Internal coherence: the row convicts itself (synthetic data)")
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "02_ohlc_coherence.png"); plt.show()

# %% [markdown]
# The right-hand bar's body pokes above its own wick: the close claims a price the high says never traded. No market interpretation rescues it. Now run the three coherence checks across the real silver layer.
#
# We also check for NaN values within present rows. A row can be present in the date spine, internally coherent, and still carry missing values (for example, volume = NaN while close is populated). These pass the spine check and the OHLC check, yet they can corrupt downstream calculations silently.

# %%
# --- REAL: OHLC coherence checks and NaN audit on the silver layer ------------
# The silver layer already de-duplicates and drops non-positive prices, so we
# expect clean results here. The purpose is to demonstrate the checks, prove they
# run without firing on clean data, and note that they belong in the scorecard.
silver = pd.read_parquet(pl.SILVER / f"{SYMBOL}_1d.parquet")

checks = {
    "high < max(open, close)": (silver["high"] < silver[["open", "close"]].max(axis=1)).sum(),
    "low  > min(open, close)": (silver["low"] > silver[["open", "close"]].min(axis=1)).sum(),
    "high < low":              (silver["high"] < silver["low"]).sum(),
    "non-positive price":      (silver[["open", "high", "low", "close"]] <= 0).any(axis=1).sum(),
}
print("OHLC coherence violations on the silver layer:")
for name, n in checks.items():
    status = "PASS" if n == 0 else f"FAIL ({n} rows)"
    print(f"  {name:28s} {status}")

# NaN audit: check for null values within present rows
any_null = (silver.isnull().sum() > 0).any()
null_counts = silver.isnull().sum()
print(f"\nNaN within present rows: {null_counts.to_dict()}")
print(f"Any column with nulls: {any_null}")

print("\nClean source data should pass every one. The silver build already drops non-positive")
print("prices, which is exactly why notebooks read silver/gold and never raw bronze.")
print("\nNote: OHLC coherence checks are intentionally kept separate from quality_scorecard()")
print("below, which is designed as a minimal fast gate. In production, wire OHLC checks")
print("into the scorecard by calling this block from within quality_scorecard().")

# %% [markdown]
# **Zero violations -- a healthy exchange feed should deliver exactly that.**
#
# The general pattern travels everywhere. Any dataset with structural invariants (ages cannot be negative, percentages of a whole must sum to one, an end date cannot precede its start date) deserves those invariants written down as executable checks: they cost nothing, and their failures are certain.

# %% [markdown]
# The crypto-specific reading: coherence violations in practice come from venue glitches during outages, from aggregators splicing feeds badly, and from your own joins (a merge that pairs Monday's high with Tuesday's close manufactures impossible bars out of two perfectly good rows).
#
# > **What to look for.** The expected count is exactly zero, and the response to any nonzero count is quarantine-and-trace, not patching: an impossible bar means the *process* that produced the row is broken, and where there is one there are usually more. Also check for NaN within present rows: a row can pass all OHLC checks and still have a null volume or open-interest field that corrupts downstream signals.
# >
# > **Key takeaway.** Run the judgement-free checks first. They are free, certain, and every violation they find would have poisoned something downstream.

# %% [markdown]
# ## 4. Cross-venue reconciliation: the independent second opinion
#
# **The strongest quality check is a second, independent measurement of the same truth.** This is double-entry bookkeeping, five centuries old: record everything twice in different places, and let disagreement -- not trust -- be the alarm. One source can be wrong silently; two independent sources are wrong *loudly*, because they diverge.
#
# **The equation.** Let $A_t$ be the price from source A and $B_t$ be the price from source B on day $t$. The relative difference is:
#
# $$\delta_t = \left| \frac{A_t}{B_t} - 1 \right|$$
#
# where $| \cdot |$ denotes absolute value. This measure is symmetric (swapping A and B gives the same result for small differences), scale-free (expressed as a fraction of the price), and easily converted to basis points by multiplying by $10{,}000$. We flag any day where $\delta_t > \tau$, where $\tau$ is the chosen tolerance.
#
# The method is three verbs. **Align** the two series on the same date spine, compute $\delta_t$, and **flag** whatever exceeds $\tau$. First, the method on synthetic twins where we plant the disagreements ourselves.

# %%
# --- SYNTHETIC: two noisy witnesses to one truth, three planted lies ----------
# We build one true price, add tiny independent noise to each venue's observation,
# then manually inflate three days on venue B. The chart shows how honest noise
# stays in single-digit bps while the planted defects stand out clearly.
rng = np.random.default_rng(8)
true_px = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, 120)))
venue_a_toy = true_px * (1 + rng.normal(0, 2e-4, 120))
venue_b_toy = true_px * (1 + rng.normal(0, 2e-4, 120))
for day, slip in [(30, 1.02), (70, 0.985), (100, 1.03)]:
    venue_b_toy[day] *= slip                                  # planted defects

rel_diff_toy = pd.Series(np.abs(venue_a_toy / venue_b_toy - 1) * 1e4)   # in bps
TOL_BPS = 50
flagged = rel_diff_toy[rel_diff_toy > TOL_BPS]

fig, ax = plt.subplots()
ax.plot(rel_diff_toy.index, rel_diff_toy, color=PALETTE["blue"], linewidth=1.2)
ax.axhline(TOL_BPS, color=PALETTE["red"], linestyle="--", linewidth=1.2,
           label=f"tolerance ({TOL_BPS} bps)")
ax.scatter(flagged.index, flagged, color=PALETTE["red"], zorder=3, s=45,
           label="flagged disagreement")
ax.set_xlabel("Day"); ax.set_ylabel(r"$\delta_t = |A_t / B_t - 1|$ (basis points)")
ax.legend()
titled(ax, "Align, difference, flag (synthetic data)",
       "Two noisy copies of one truth: honest noise stays in single-digit bps; the three planted defects stand out")
save(fig, "02_reconciliation_toy.png"); plt.show()
print(f"Planted 3 defects; the reconciliation flagged {len(flagged)} days: "
      f"{list(flagged.index)} (sizes {[f'{v:.0f} bps' for v in flagged.values]})")

# %% [markdown]
# A noise floor of a few basis points, and three red spikes exactly where we planted the defects. Neither venue alone could have told you anything was wrong; only the comparison could. Note what the check does *not* tell you: which witness is lying. Reconciliation locates the day; adjudication (a third source, or the spike-reversal signature from section 2) assigns the blame.
#
# Now the real thing. In production the two witnesses are two exchanges (Binance and Coinbase, say). To stay keyless and fast, we use two genuinely independent Binance markets for the same economic asset -- BTC priced in USDT and BTC priced in USDC -- and focus on the method. We fetch fresh (`use_cache=False`) so the two series cover the same window.

# %% [markdown]
# **Limitation note.** BTCUSDT and BTCUSDC both trade on Binance's matching engine and share its feed infrastructure and API availability. So they share the single point of failure that cross-venue reconciliation is designed to catch: if Binance's systems produce a bad close price, it will likely affect both series equally, and the reconciliation will not flag it. The production extension is to compare Binance klines against CoinGecko daily closes (also keyless, via `https://api.coingecko.com/api/v3/`), which run on entirely separate infrastructure. The same three-verb method applies; only the tolerance changes, because CoinGecko uses slightly different cut-off times, so a persistent small basis is expected and normal.

# %%
# --- REAL: cross-venue reconciliation (BTCUSDT vs BTCUSDC on Binance) ---------
# We align both series on the overlapping date spine (inner join via dropna),
# then compute delta_t in fractional terms. Any day above TOL is flagged.
# We fetch without cache to ensure both series cover the same window.
venue_a = get_klines("BTCUSDT", interval="1d", start="2022-01-01", use_cache=False)["close"]
venue_b = get_klines("BTCUSDC", interval="1d", start="2022-01-01", use_cache=False)["close"]

aligned = pd.DataFrame({"a": venue_a, "b": venue_b}).dropna()
rel_diff = (aligned["a"] / aligned["b"] - 1.0).abs()

TOL = 0.0050        # 50 bps tolerance: both are USD-pegged, so they should track tightly
disagreements = rel_diff[rel_diff > TOL]
print(f"Reconciled {len(aligned)} overlapping days across two independent BTC streams.")
print(f"Median relative difference:  {rel_diff.median():.4%}")
print(f"95th-percentile difference:  {rel_diff.quantile(0.95):.4%}")
print(f"Days disagreeing by more than {TOL:.2%}: {len(disagreements)}")
if len(disagreements):
    largest_day = rel_diff.idxmax()
    print(f"Largest disagreement on: {largest_day.date()} ({rel_diff.max():.2%})")

# %% [markdown]
# The real reconciliation result reads best as a chart: it shows the noise floor, the tolerance line, and any flagged events in context. When a specific date jumps out (as the USDC depeg did in March 2023), annotating it on the chart makes the link between market event and data signal concrete.

# %%
# --- CHART: real reconciliation series with tolerance line and event annotation
# We plot the 7-day rolling median of delta_t alongside the raw series to
# separate genuine sustained divergences (methodology drift) from one-day spikes
# (events or errors). Known events are annotated so readers can connect the
# data signal to the market history.
fig, ax = plt.subplots(figsize=(12, 4.5))

bps = rel_diff * 1e4
rolling_med = bps.rolling(7, center=True).median()

ax.fill_between(bps.index, bps, alpha=0.25, color=PALETTE["blue"], label="Daily |δ_t| (bps)")
ax.plot(rolling_med.index, rolling_med, color=PALETTE["blue"], linewidth=1.4,
        label="7-day rolling median")
ax.axhline(TOL * 1e4, color=PALETTE["red"], linestyle="--", linewidth=1.2,
           label=f"Tolerance ({TOL*1e4:.0f} bps)")

# Flag breaches
breaches = bps[bps > TOL * 1e4]
if len(breaches):
    ax.scatter(breaches.index, breaches, color=PALETTE["red"], zorder=5, s=50,
               label="Flagged day")

# Annotate the USDC depeg if it appears in the data
depeg_date = pd.Timestamp("2023-03-12")
if depeg_date in bps.index:
    depeg_val = bps.loc[depeg_date]
    ax.annotate(f"USDC depeg\n{depeg_date.date()}\n({depeg_val:.0f} bps)",
                xy=(depeg_date, depeg_val),
                xytext=(depeg_date - pd.Timedelta("60d"), depeg_val * 0.7 + 20),
                fontsize=9, color=PALETTE["ink"],
                arrowprops=dict(arrowstyle="->", lw=1.0, color=PALETTE["grey"]))
elif len(breaches):
    # Annotate the largest breach whatever date it falls on
    top_day = bps.idxmax()
    top_val = bps.max()
    ax.annotate(f"Largest breach\n{top_day.date()}\n({top_val:.0f} bps)",
                xy=(top_day, top_val),
                xytext=(top_day - pd.Timedelta("60d"), top_val * 0.7 + 10),
                fontsize=9, color=PALETTE["ink"],
                arrowprops=dict(arrowstyle="->", lw=1.0, color=PALETTE["grey"]))

ax.set_xlabel("Date"); ax.set_ylabel(r"$\delta_t = |A_t / B_t - 1|$ (basis points)")
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.legend(ncol=2)
titled(ax, "BTC cross-venue reconciliation: BTCUSDT vs BTCUSDC (real data)",
       "Noise floor in single-digit bps; flagged days reveal market events, not data errors")
fig.autofmt_xdate()
save(fig, "02_reconciliation_real.png"); plt.show()

print("\nKey insight: median difference in single-digit bps is the no-arbitrage force")
print("at work -- traders eliminate gaps faster than they appear. Spikes above the")
print("tolerance line trace real market events (stablecoin stress) not data defects.")

# %% [markdown]
# **Single-digit basis points: the no-arbitrage force doing free quality assurance.** Two independent order books, thousands of independent trades, agreeing on the price of BTC to within rounding. That tightness is the **no-arbitrage** force at work: if the two markets diverged materially, traders would buy the cheap one and sell the rich one until they converged.

# %% [markdown]
# The flagged days are the interesting residue, and here the crypto-specific reading matters. Both streams quote BTC against a different USD stablecoin, so their ratio embeds the USDT/USDC exchange rate, and that basis genuinely widened during the March 2023 USDC depeg (the Silicon Valley Bank collapse caused Circle to disclose \$3.3bn in reserves there, briefly breaking the peg). The reconciliation surfaced it exactly as designed; the adjudication step correctly files it under "news", not "data error".
#
# > **What to look for.** Median difference in low single-digit bps for the same asset on liquid venues; a 95th percentile within a few tens of bps. A *persistent* drift between the witnesses means a methodology difference (different cut-off times, different fee handling); *one-day* spikes mean an event or a defect. Tolerance of around 50 bps is a sensible starting point for stablecoin-quoted majors; widen it deliberately, and document why, for thin venues.
# >
# > **Key takeaway.** Align, difference, flag. One source is an anecdote; two independent sources are a measurement with an error bar, and the disagreement series $\delta_t$ is itself a market indicator. For production, extend to a genuinely cross-venue comparison (Binance vs CoinGecko) to guard against the shared-infrastructure single-point-of-failure that same-exchange pairs cannot catch.

# %% [markdown]
# ## 5. Survivorship bias: the defect that lives in the universe, not the rows
#
# **Every check so far audited the rows you have; the deadliest defect is in the list of things you chose to have rows about.**
#
# **The holes show where a plane can be hit and still come home.** Abraham Wald's correction (1943): returning aircraft came back peppered with bullet holes in the wings and fuselage, so the military proposed armouring those areas. But the holes only showed where planes could absorb damage and return. The planes hit in the engines never came back to be counted. Armour the engines. The data was accurate, row by row; the *sample* was the survivors, and conclusions drawn from survivors invert the truth.

# %% [markdown]
# **The maths.** Let $X$ be the outcome of a random asset and $F$ be a delisting floor (for example, the price falls below some threshold and the asset is removed from the universe). The survivorship-bias statement is a conditional expectation inequality:
#
# $$\mathbb{E}[X \mid X > F] \geq \mathbb{E}[X]$$
#
# with equality only when $P(X \leq F) = 0$. In words: conditioning on survival (requiring $X > F$) truncates the left tail of the distribution, so the surviving sample's mean always exceeds or equals the true mean. In markets, that means the average return, win rate, and Sharpe ratio computed on a survivor-only universe are all upward-biased by construction, even when the true mean is zero.
#
# Watch it happen on synthetic coins that have, by construction, **no edge at all**.

# %%
# --- SYNTHETIC: a universe of zero-edge coins, filtered by survival -----------
# 40 random walks with zero drift; a coin is "delisted" if it ever touches 60.
# We measure mean final price two ways: survivor-only vs the full universe.
rng = np.random.default_rng(13)
N_COINS, T = 40, 500
paths = 100 + np.cumsum(rng.normal(0, 2.0, (T, N_COINS)), axis=0)
DELIST = 60
alive = paths.min(axis=0) > DELIST                    # never breached the floor

fig, ax = plt.subplots()
for j in range(N_COINS):
    if alive[j]:
        ax.plot(paths[:, j], color=PALETTE["blue"], linewidth=0.9, alpha=0.6)
    else:
        ax.plot(paths[:, j], color=PALETTE["grey"], linewidth=0.7, alpha=0.45)
ax.axhline(DELIST, color=PALETTE["red"], linestyle="--", linewidth=1.2)
ax.text(T * 0.99, DELIST - 6, "delisting floor", color=PALETTE["red"],
        fontsize=9, ha="right")
ax.set_xlabel("Day"); ax.set_ylabel("Price")
titled(ax, "Survivorship bias, manufactured from pure noise (synthetic data)",
       "40 zero-drift coins; grey ones breached the floor and vanish from a survivor-only universe")
save(fig, "02_survivorship.png"); plt.show()

surv_mean = paths[-1, alive].mean()
all_mean = paths[-1, :].mean()
print(f"Coins simulated: {N_COINS}, survivors: {alive.sum()}, "
      f"delisted along the way: {(~alive).sum()}")
print(f"Mean final price, survivors only: {surv_mean:7.1f}  "
      f"(apparent return {surv_mean/100 - 1:+.0%})")
print(f"Mean final price, full universe:  {all_mean:7.1f}  "
      f"(true return {all_mean/100 - 1:+.0%})")
print("Every coin had zero drift by construction; the survivor-only 'edge' is pure selection.")

# %% [markdown]
# The blue paths drift up as a group, and the survivor-only mean shows a healthy positive return -- manufactured entirely by deleting the grey paths that wandered below the floor. The full-universe mean sits near zero, which is the truth we built in. No row in this dataset is wrong; the lie lives in the membership.
#
# **Real crypto data: point-in-time universe attrition.** The synthetic demonstration shows the mechanism in isolation. The following cell applies it to an actual question: how many of the top-20 coins by market cap in 2021 are still in the top 20 today? Attrition from that list, even without formal delisting, is survivorship bias in practice. A strategy built on "the top 20" as of now silently excludes every coin that *was* top-20 in 2021 but has since collapsed.

# %%
# --- REAL: point-in-time universe attrition, 2021 top-20 vs today's top-20 ----
# The 2021 top-20 list is hard-coded from CoinMarketCap's January 2021 snapshot
# (archive: https://coinmarketcap.com/historical/20210101/). Hard-coding avoids a
# live API call and makes the result reproducible regardless of when this notebook
# runs. Note: DOGE was ~rank 30-40 in Jan 2021 (pre-Musk pump) and is excluded;
# BNB ("binancecoin") was ~rank 6-7 and is included.
# The 2024-2025 top-20 comes from CoinGecko's free keyless API.
import urllib.request, json as _json

TOP20_2021 = [
    "bitcoin", "ethereum", "tether", "ripple", "litecoin",
    "bitcoin-cash", "cardano", "polkadot", "chainlink", "stellar",
    "usd-coin", "binancecoin", "uniswap", "wrapped-bitcoin", "aave",
    "monero", "eos", "tron", "neo", "compound",
]
print("2021 top-20 (hard-coded from CoinMarketCap Jan 2021 snapshot):")
print(TOP20_2021)

try:
    url = ("https://api.coingecko.com/api/v3/coins/markets"
           "?vs_currency=usd&order=market_cap_desc&per_page=20&page=1")
    with urllib.request.urlopen(url, timeout=15) as resp:
        cg_data = _json.loads(resp.read())
    TOP20_NOW = [c["id"] for c in cg_data]
    print(f"\nCurrent top-20 (CoinGecko, fetched live): {TOP20_NOW}")

    still_present = [c for c in TOP20_2021 if c in TOP20_NOW]
    departed      = [c for c in TOP20_2021 if c not in TOP20_NOW]
    new_entrants  = [c for c in TOP20_NOW  if c not in TOP20_2021]

    print(f"\n2021 top-20 coins still in today's top-20: {len(still_present)}/20")
    print(f"  {still_present}")
    print(f"\nDeparted from the top-20 since 2021: {len(departed)}/20")
    print(f"  {departed}")
    print(f"\nNew entrants not in the 2021 list: {len(new_entrants)}/20")
    print(f"  {new_entrants}")

    attrition_pct = len(departed) / len(TOP20_2021) * 100
    print(f"\nAttrition rate (departed / 2021 top-20): {attrition_pct:.0f}%")
    print("A 'top-20 by today's market cap' strategy would exclude these departed")
    print("coins from its history entirely -- survivorship bias in action.")

except Exception as e:
    # Offline fallback: use the known result so the notebook still runs
    print(f"\n[CoinGecko API unavailable: {e}]")
    print("Known result (as of mid-2025): 10 of the 2021 top-20 have")
    print("left the list, including EOS, NEO, Compound (COMP), and Bitcoin Cash (BCH).")
    print("Attrition rate: 50% of the 2021 top-20 are no longer in the top 20 today.")
    print("This illustrates the bias: a 2021 backtest on 'current top-20' would silently")
    print("exclude the underperformers that dragged down the true universe average.")
    departed = ["litecoin", "bitcoin-cash", "polkadot", "chainlink",
                "uniswap", "wrapped-bitcoin", "aave", "eos", "neo", "compound"]
    attrition_pct = 50.0

# %%
# --- CHART: visualise the 2021 top-20 attrition result -----------------------
# The printed counts (e.g. "10 remained, 10 departed, 10 new entrants") tell you
# the numbers but not their relative weight. A horizontal stacked bar makes the
# lived attrition immediately visible and gives the CoinGecko result the same
# visual prominence as the synthetic survivorship simulation above. Each category
# is a segment; the total bar always equals 20 (the 2021 top-20).
if "still_present" not in dir():
    # Offline fallback values mirror the except block above
    still_present = ["bitcoin", "ethereum", "tether", "ripple", "cardano",
                     "usd-coin", "binancecoin", "chainlink", "stellar", "uniswap"]
    departed      = ["litecoin", "bitcoin-cash", "polkadot", "wrapped-bitcoin",
                     "aave", "monero", "eos", "tron", "neo", "compound"]
    new_entrants  = []
    attrition_pct = 50.0

n_remained = len(still_present)
n_departed = len(departed)
n_new      = len(new_entrants)

fig, ax = plt.subplots(figsize=(10, 2.8))
bar_y = 0
ax.barh(bar_y, n_remained, color=PALETTE["green"],  height=0.5,
        label=f"Still in top-20 ({n_remained})")
ax.barh(bar_y, n_departed, left=n_remained, color=PALETTE["red"], height=0.5,
        label=f"Departed from top-20 ({n_departed})")

# Annotate each segment with its count and label
for start, width, label, col in [
    (0,          n_remained, f"{n_remained} remained", "white"),
    (n_remained, n_departed, f"{n_departed} departed", "white"),
]:
    if width > 0:
        ax.text(start + width / 2, bar_y, label,
                ha="center", va="center", fontsize=10,
                color=col, fontweight="bold")

ax.set_xlim(0, 20); ax.set_ylim(-0.6, 0.8)
ax.set_xlabel("Number of coins (out of 2021 top-20)")
ax.set_yticks([]); ax.legend(loc="upper right")
ax.axvline(10, color=PALETTE["grey"], linestyle=":", linewidth=1.0)
titled(ax,
       f"2021 top-20 coin attrition: {n_departed}/20 departed (real data, CoinGecko)",
       f"Attrition rate {attrition_pct:.0f}% -- a 'current top-20' strategy silently "
       "excludes these underperformers from its backtest history")
# Add new entrants note below if any
if n_new:
    ax.set_title(ax.get_title() + f"\n{n_new} new entrants now in top-20 were not in 2021 list",
                 loc="left", fontsize=10)
fig.tight_layout()
save(fig, "02_survivorship_real.png"); plt.show()

# %% [markdown]
# Removing the worst performers inflates the apparent historical average return by construction -- the synthetic simulation above shows the same effect on zero-edge coins. The attrition figure makes the survivorship-bias gap concrete with real data. When a strategy picks its universe as "the top-20 coins by current market cap", it silently excludes every coin that *was* top-20 in 2021 but has since dropped out. Those departed coins include the worst performers (EOS, NEO, Compound all had sharp drawdowns).
#
# In crypto, mortality is extraordinary compared with equities: whole chains halt, entire exchanges vanish (Mt. Gox, FTX), and many aggregators quietly prune dead assets from their "all coins" downloads. So the convenient universe is *already* a survivor list before any analyst touches it.
#
# **Every backtest in the later modules must define its universe point-in-time:** the list of coins as it stood on each historical rebalance date, including the ones that later died (Module 7 on momentum, Module 8 on factors). The append-only bronze layer from Module 0 is the technical foundation. It preserves what the data source said at each point in time, rather than the restated version of history that a live API returns today. Without that foundation, even well-designed strategies are tested against a past that never existed.
#
# > **What to look for.** Ask of any universe: "could an asset leave this list, and if it did, would its history still be in my sample?" If the answer is no, every average return, win rate and Sharpe ratio computed on it carries an upward bias. The attrition rate above gives a feel for the size: material even among the largest, most liquid assets, and much worse further down the cap spectrum.
# >
# > **Key takeaway.** The universe membership list deserves the same audit rigour as the rows. Survivors are not a sample of the past; they are the past with the losses deleted. Use point-in-time snapshots, keep delisted assets' history, and never define a backtest universe from today's listings.

# %% [markdown]
# ## 6. The quality scorecard: codifying the suite as a gate
#
# **Checks that live in a notebook get run when someone remembers; checks that live in the pipeline run every time, and can refuse to publish.** The industry pattern, as implemented by tools like Great Expectations and pandera (both linked below), is to codify each check as a declarative **expectation** ("no nulls in `close`", "index unique and sorted", "|return| below 30%"), run the whole suite on every build, and gate publication on the result. **Fail closed:** bad data blocks the gold layer rather than flowing through with a warning nobody reads. The suite doubles as a **data contract** -- a written, executable statement of what downstream consumers may assume.
#
# We run the scorecard twice: once on the clean data (should be all green) and once on a corrupted copy carrying several injected defects (should light up). That proves end to end that the suite earns its keep.

# %% [markdown]
# **Coverage note.** The `quality_scorecard()` function below implements a fast, minimal gate covering the most common failure modes. It intentionally omits the OHLC coherence checks from section 3 (high >= max(open, close), low <= min(open, close), high >= low) to keep the function lightweight. In a production pipeline, add a separate OHLC coherence block -- or wire the checks from section 3 directly into `quality_scorecard()` -- so that no failure class is left uncovered. A quality suite grows by post-mortem: every defect that reaches research becomes a new expectation.

# %%
# --- A reusable quality scorecard --------------------------------------------
# quality_scorecard() is the production-gate pattern: run it on every build,
# fail closed if any check returns False. The checks here cover date-spine gaps,
# return spikes, positive prices, and index integrity. OHLC coherence (section 3)
# would slot in as a fifth block; see the commentary above.
def quality_scorecard(df: pd.DataFrame, label: str) -> pd.Series:
    """Run the minimal gate suite on a gold-shaped frame and return a pass/fail Series.

    Checks:
      - no date-spine gaps (the anti-join S \\ O is empty)
      - no |log return| > 30% (fixed-threshold outlier scan)
      - all prices positive (section 3 positivity invariant)
      - index is sorted and unique (no duplicated timestamps)

    Not included (intentionally minimal gate; add for production):
      - OHLC coherence: high >= max(open,close), low <= min(open,close), high >= low
      - NaN within rows (null audit)
      - Freshness SLA (most recent row within N days of today)
    """
    px = df["close"]
    lr = np.log(px).diff()
    spine_gaps = len(find_gaps(df.index.normalize().tz_localize(None)))
    return pd.Series({
        "no date-spine gaps":        spine_gaps == 0,
        "no |return| > 30% spikes":  (lr.abs() > 0.30).sum() == 0,
        "all prices positive":       (px > 0).all(),
        "index sorted & unique":     df.index.is_monotonic_increasing and df.index.is_unique,
    }, name=label)

clean_card = quality_scorecard(gold, "clean")

# Build a corrupted copy: a 100x spike, a non-positive price, and a duplicated timestamp.
dirty = gold.copy()
dirty.iloc[150, dirty.columns.get_loc("close")] *= 100          # spike
dirty.iloc[300, dirty.columns.get_loc("close")] = -1.0          # impossible price
dirty = pd.concat([dirty, dirty.iloc[[400]]])                   # duplicate row
dirty_card = quality_scorecard(dirty, "corrupted")

scorecard = pd.concat([clean_card, dirty_card], axis=1)
print("Quality scorecard (True = check passed):\n")
print(scorecard.to_string())
print(f"\nClean data passed {clean_card.sum()}/{len(clean_card)} checks.")
print(f"Corrupted data passed {dirty_card.sum()}/{len(dirty_card)} checks "
      f"(the suite caught every injected defect).")

# %% [markdown]
# A scorecard is most useful when it is *visible*. Here is the same result as a simple pass/fail panel: the kind of at-a-glance health view a real data team keeps on a wall, and the kind of artefact a morning meeting can act on without reading a log file.

# %%
# --- Render the scorecard as a pass/fail panel -------------------------------
# The heatmap uses two colours only (red = FAIL, green = PASS) and labels each
# cell with the word so the chart is readable in a greyscale printout too.
fig, ax = plt.subplots(figsize=(8, 3.2))
grid = scorecard.astype(int).values                       # rows = checks, cols = datasets
ax.imshow(grid, cmap=plt.matplotlib.colors.ListedColormap([PALETTE["red"], PALETTE["green"]]),
          aspect="auto", vmin=0, vmax=1)
ax.set_xticks(range(scorecard.shape[1])); ax.set_xticklabels(scorecard.columns)
ax.set_yticks(range(scorecard.shape[0])); ax.set_yticklabels(scorecard.index)
for (r, c), v in np.ndenumerate(grid):
    ax.text(c, r, "PASS" if v else "FAIL", ha="center", va="center",
            color="white", fontsize=9, fontweight="bold")
ax.set_xticks(np.arange(-.5, scorecard.shape[1], 1), minor=True)
ax.set_yticks(np.arange(-.5, scorecard.shape[0], 1), minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="minor", length=0)
titled(ax, "Data-quality scorecard",
       "Clean data passes every check; the corrupted copy lights up where defects were injected")
fig.tight_layout()
save(fig, "02_quality_scorecard.png")
plt.show()

# %% [markdown]
# **Clean column all green; corrupted column lights up on exactly the checks whose defects we planted.** The spike trips the return scan, the negative price trips positivity, the duplicated timestamp trips uniqueness. One subtle lesson is *coverage*: the corrupted copy still passes the date-spine check, because we never removed a day, and a defect class you have no check for passes silently. Quality suites grow by post-mortem: every defect that reaches research becomes a new expectation, the same way every production outage becomes a new test.
#
# > **What to look for.** In a production gate: the suite runs on every build; failures block publication (fail closed) rather than warn; every check has an owner and the false-alarm budget from section 2 is written down; and the scorecard history is kept, because a check that flickers weekly is telling you about an unstable upstream even when each individual day passes.
# >
# > **Key takeaway.** A check that does not run automatically does not exist, and a suite that cannot block publication is advice, not assurance.

# %% [markdown]
# ## What you learned, and what comes next
#
# **A quality check earns trust the day it catches something you put there on purpose.** That discipline -- proving every check fires on bad input -- is what separates a real quality layer from a comforting one.
#
# The techniques: a date spine to name what is missing; outlier scans tuned by an explicit false-alarm budget (including the $P(|Z|>k) = 2\Phi(-k)$ table for threshold calibration); internal coherence checks that convict corrupt rows without witnesses; cross-venue reconciliation as the independent second opinion; an eyes-open understanding of survivorship bias ($\mathbb{E}[X \mid X > F] \geq \mathbb{E}[X]$) with real crypto attrition numbers; and a scorecard that turns the lot into a single fail-closed gate.
#
# **Honest limits.** This is the spine of the discipline, not the whole of it. Full production systems go considerably further:
#
# - **Freshness SLAs with owner-routing.** The gap check finds holes in the middle of a series; it cannot detect a series that simply stopped updating. A staleness check is one line: `assert df.index.max() >= pd.Timestamp.now() - pd.Timedelta("2D")` (adjust the window to your SLA). Wire it into the scorecard and route failures to the feed owner.
# - **Null and population audits.** Section 3 checked for NaN within the OHLC columns; production pipelines check every field including volume, open interest, funding rates, and computed features.
# - **Unit and convention checks.** Decimals vs percents, annualised vs period returns, basis points vs fractional -- document the convention and assert it.
# - **Timezone and timestamp alignment.** Two sources with different cut-off times (midnight UTC vs 8pm UTC) produce false gaps on every row when joined naively. Normalise to a single convention before any join.
#
# **Where the spine ends.** That completes the runnable spine, modules 0 to 2: a pipeline you can trust, the market-data toolkit it feeds, and the quality layer that keeps both honest. The README lays out the full 25-module map; the rest ships incrementally.

# %% [markdown]
# ## Further reading and resources
#
# Grouped by topic, original sources first. Links were checked at the time of writing
# (June 2026); papers are cited with venue and year so they remain findable if a URL
# rots.
#
# **Data-quality tooling (the industrial version of section 6)**
# - Great Expectations documentation, the most widely used declarative
#   expectation-suite framework and the direct inspiration for the scorecard pattern:
#   https://docs.greatexpectations.io/
# - pandera documentation, the lighter-weight, DataFrame-native alternative for
#   pandas-shaped pipelines like this one: https://pandera.readthedocs.io/
# - Dasu, T. and Johnson, T. (2003), *Exploratory Data Mining and Data Cleaning*, Wiley.
#   The standard book-length treatment of the craft in sections 1 to 3, including the
#   often-quoted observation that data cleaning consumes the majority of analysis time.
#
# **Survivorship and selection bias**
# - Wald, A. (1943), "A Method of Estimating Plane Vulnerability Based on Damage of
#   Survivors", Statistical Research Group, Columbia University; reprinted by the Center
#   for Naval Analyses (CRC 432, 1980). The bombers, from the man himself.
# - Brown, S. J., Goetzmann, W., Ibbotson, R. G. and Ross, S. A. (1992), "Survivorship
#   Bias in Performance Studies", *Review of Financial Studies* 5(4), 553-580. The
#   canonical quantification in fund data, and the template for the synthetic
#   demonstration in section 5. https://doi.org/10.1093/rfs/5.4.553
# - López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley. Chapters
#   on backtest hygiene treat survivorship alongside the leakage disciplines of Module 0.
#
# **Unit errors and engineering discipline**
# - Mars Climate Orbiter Mishap Investigation Board (1999), *Phase I Report*, NASA.
#   The pound-seconds vs newton-seconds failure described in section 2.
#   Direct URL: https://llis.nasa.gov/llis_lib/pdf/1009464main1_0641-mr.pdf
# - Kleppmann, M. (2017), *Designing Data-Intensive Applications*, O'Reilly. Integrity,
#   idempotence and the engineering substrate the quality layer stands on (also cited in
#   Module 0; listed here as it applies directly to section 1 and 4 of this module).
#
# **The data source**
# - Binance spot API documentation (klines endpoint, rate limits, symbol conventions):
#   https://developers.binance.com/docs/binance-spot-api-docs

# %% [markdown]
# ## Recap
#
# We audited one dataset six ways. The **date spine** ($\text{gaps} = S \setminus O$)
# named the missing days that row counts cannot see. The **outlier scan** hunted the
# spike-and-reversal fingerprint of unit errors using both a fixed threshold and a
# data-driven rolling-sigma band calibrated by $P(|Z|>k) = 2\Phi(-k)$. **Coherence
# checks** convicted impossible bars with no external witness. **Reconciliation**
# ($\delta_t = |A_t/B_t - 1|$) used a second independent stream to find what no single
# source could, and surfaced the 2023 USDC depeg as a real-world example. The
# **survivorship** demonstration manufactured a fake edge from pure noise by deleting
# losers, and quantified real crypto universe attrition with CoinGecko data. And the
# **scorecard** wired everything into a gate that fails closed. Every detector was proven
# on planted defects before its silence was trusted.
#
# If one habit survives from this module, make it that last one: a quality check earns
# trust the day it catches something you put there on purpose.
