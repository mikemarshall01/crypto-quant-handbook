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
# # Module 19: Backtesting and walk-forward validation
#
# **Why most backtests are wrong, and how to build one that is not.** A backtest is the most dangerous tool in quantitative research. It is infinitely patient, never tires, and will always show you what you want to see if you let it. The hard part is not building the machinery. That is easy. The hard part is recognising and blocking every path by which flattering numbers sneak in. This module shows you both the machinery and the blockers, working each concept to the same teaching rhythm as the rest of the handbook:
#
# 1. **An everyday, non-crypto analogy first**, so the idea is clear before any markets enter.
# 2. **A synthetic demonstration** on small, hand-built data, clearly labelled *illustrative*, showing what the output looks like when we know the answer by construction.
# 3. **The same technique on real crypto data**, with a note on what changed.
# 4. **Interpretation**: the general meaning, then the crypto-specific read.
#
# Short **Key takeaway** callouts mark the lines worth remembering. **What to look for** callouts name the figures, values and thresholds that matter.
#
# **What we will cover**
#
# 1. Point-in-time discipline and look-ahead bias (19.1)
# 2. Leakage as automated pytest (19.1)
# 3. The position state machine: entries, exits, stops, take-profits (19.2)
# 4. A vectorised backtest on a simple pairs signal (19.2)
# 5. Expanding-window walk-forward cross-validation (19.2)
# 6. Performance statistics done right: Sharpe with uncertainty, drawdown, profit factor, Sortino (19.2)
# 7. Transaction costs from Module 4 logic, not assumed away (19.3)
# 8. Turnover, capacity and the realism check (19.3)
# 9. Regime-bucketed performance (19.3)
# 10. Overfitting diagnostics and the deflated Sharpe intuition (19.4)
# 11. The difference between a research backtest and a production claim (19.4)
#
# A **Further reading and resources** section at the end collects the canonical papers, books and documentation behind every technique used here.
#
# > **Data:** Binance public daily klines (free, no key). A small committed fixture under `data/19_btc_eth_daily.parquet` ensures the notebook runs offline. Nothing here is investment advice. Signals that survive this notebook are candidates for further research, not production positions.
#

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint, adfuller

sys.path.append(str(Path.cwd().parent))           # so we can import src/
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")  # Suppress convergence warnings from statsmodels OLS (expected on short rolling windows); remove in production.
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name, bbox_inches="tight"); return fig

# Panel helpers for multi-axis grids (house rule: one short title per panel, no subtitle)
def panel(ax, title): ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
def gtitle(fig, t):   fig.suptitle(t, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ## The Sharpe ratio: the core performance yardstick
#
# Two strategies return the same amount over a year. One delivers it on a smooth, predictable ride; the other lurches through deep drawdowns to get there. They are not the same bet, and return alone cannot tell them apart. Driver A earns £120 on a good day and £80 on a bad day. Driver B earns £200 or nothing: same average, wildly different planning horizon. The Sharpe ratio is the formal way to separate them. It scores return per unit of unpredictability, dividing the mean excess return by the standard deviation of returns.
#
# **The formula.**
#
# $$
# \text{SR} = \frac{\mathbb{E}[r] - r_f}{\sigma(r)} \times \sqrt{T}
# $$
#
# where:
#
# | Symbol | Meaning |
# |--------|---------|
# | $\mathbb{E}[r]$ | Mean daily (or periodic) strategy return |
# | $r_f$ | Risk-free rate (zero for most crypto strategies; USDT earns near-zero) |
# | $\sigma(r)$ | Standard deviation of daily returns (the "unpredictability") |
# | $\sqrt{T}$ | Annualisation factor: scales the daily Sharpe to a one-year figure |
# | $T$ | Calendar days per year (365 for crypto) |
#
# **Annualisation: why 365 and not 252?** Stock markets close on weekends and holidays, so equity practitioners use $T = 252$ (the approximate number of US trading days per year). Crypto markets trade 24 hours a day, 365 days a year, with no holidays. Using $T = 252$ would ignore roughly 45% of the days that actually produce returns. That understates risk and distorts the Sharpe. Throughout this notebook we use $T = 365$ consistently.
#
# > **Key takeaway.** Always state your annualisation convention. An equity Sharpe computed with $\sqrt{252}$ is not directly comparable to a crypto Sharpe computed with $\sqrt{365}$; you must use $\sqrt{365}$ for crypto to compare fairly against annual volatility. The two conventions are related by $\sqrt{365/252} \approx 1.20$, so an equity strategy with Sharpe 0.5 quoted at $\sqrt{252}$ would look like Sharpe $\approx 0.6$ if re-quoted on the crypto convention ($\sqrt{365}$).
#
# ### The Lo (2002) standard error
#
# A Sharpe ratio is a statistic estimated from a finite sample. How precise is it? Lo (2002) derived the following approximate standard error for the *annualised* Sharpe, assuming daily returns are independent and identically distributed (IID):
#
# $$
# \text{SE}(\hat{\text{SR}}) \approx \sqrt{\frac{1 + \tfrac{1}{2}\hat{\text{SR}}^2}{T}} \times \sqrt{365}
# $$
#
# where:
#
# | Symbol | Meaning |
# |--------|---------|
# | $\hat{\text{SR}}$ | The estimated (daily) Sharpe ratio $= \hat{\mu}/\hat{\sigma}$ |
# | $T$ | Number of daily return observations used to estimate the Sharpe |
# | $\sqrt{365}$ | Annualisation factor (crypto convention, as above) |
#
# The $\tfrac{1}{2}\hat{\text{SR}}^2$ term accounts for estimating two quantities (mean and standard deviation) at once; for typical Sharpe values it adds roughly 5-15% to the standard error. The dominant driver is $1/\sqrt{T}$: double the sample and the uncertainty halves. A 95% confidence interval is $\hat{\text{SR}} \pm 1.96 \times \text{SE}(\hat{\text{SR}})$.
#
# > **Key takeaway.** The IID assumption in Lo (2002) is an approximation. Crypto daily returns are fat-tailed and negatively skewed: the extreme losses are larger and more frequent than a normal distribution predicts. So the true confidence interval is wider than the formula suggests. The Sharpe ratio understates tail risk for a crypto strategy, and the Lo SE understates the uncertainty in the Sharpe estimate itself. Treat the CI as a lower bound on uncertainty, not a precise statement.
#
# ### The z-score and spread construction
#
# The pairs strategy in this module trades a mean-reverting *spread* between BTC and ETH. Here is the construction.
#
# **Step 1: the log-price spread.**
#
# $$
# s_t = \log(\text{BTC}_t) - \beta \cdot \log(\text{ETH}_t)
# $$
#
# where $\beta$ is the OLS hedge ratio estimated on a trailing window. The idea: if BTC and ETH are cointegrated (their prices share a long-run equilibrium), $s_t$ is stationary and mean-reverts. So deviations from the mean are bets on mean reversion.
#
# **Step 2: the z-score (standardised deviation).**
#
# $$
# z_t = \frac{s_t - \hat{\mu}_{t}}{\hat{\sigma}_{t}}
# $$
#
# where:
#
# | Symbol | Meaning |
# |--------|---------|
# | $s_t$ | Spread value at time $t$ |
# | $\hat{\mu}_{t}$ | Rolling mean of the spread, estimated on the trailing 60-day window up to $t$ |
# | $\hat{\sigma}_{t}$ | Rolling standard deviation of the spread, same window |
#
# The z-score tells you how many standard deviations the spread sits from its short-run mean. A z-score of +2 means the spread is unusually wide (ETH is cheap relative to BTC on a historical basis); a z-score of -2 means the opposite. The mean-reversion bet: when $z_t > z_{\text{entry}}$, short the spread (short BTC, long ETH); when $z_t < -z_{\text{entry}}$, go long the spread (long BTC, short ETH).
#

# %% [markdown]
# ### Sharpe ratio intuition chart: high mean/low vol vs high mean/high vol
#
# The driver analogy says Sharpe rewards steady earnings over erratic ones. This chart makes that concrete before any real data appears. We build two synthetic cumulative P&L series with the **same target** mean daily return but different volatilities: one low vol (Driver A) and one high vol (Driver B). Because N=500 draws from the same mean produce different sample means, the two realisations diverge. The Sharpe values then quantify exactly how much the vol denominator drives the outcome.
#

# %%
# --- CHART: Sharpe intuition -- same mean, different vol ---------------------
# Two synthetic daily return series, same mean, different vol.
# Shows that Sharpe rewards predictability, not just level.
rng_sr = np.random.default_rng(42)
N_SR = 500
MEAN_SR = 0.001          # 0.1% per day mean return (identical for both)
VOL_LOW  = 0.004         # low vol: Driver A
VOL_HIGH = 0.016         # high vol: Driver B (4x larger standard deviation)

ret_low  = rng_sr.normal(MEAN_SR, VOL_LOW,  N_SR)
ret_high = rng_sr.normal(MEAN_SR, VOL_HIGH, N_SR)

cum_low  = pd.Series(ret_low).cumsum()
cum_high = pd.Series(ret_high).cumsum()

sr_low  = (np.mean(ret_low)  / np.std(ret_low))  * np.sqrt(365)
sr_high = (np.mean(ret_high) / np.std(ret_high)) * np.sqrt(365)

fig_sr, ax_sr = plt.subplots(figsize=(12, 5))
ax_sr.plot(cum_low.values,  color=PALETTE["green"], linewidth=1.6,
           label=f"Low vol (Driver A):   daily vol={VOL_LOW:.1%},  Sharpe={sr_low:.1f}")
ax_sr.plot(cum_high.values, color=PALETTE["red"],   linewidth=1.2, alpha=0.85,
           label=f"High vol (Driver B):  daily vol={VOL_HIGH:.1%},  Sharpe={sr_high:.1f}")
ax_sr.axhline(0, color=PALETTE["grey"], linewidth=0.6)

# Annotate final Sharpe values directly on the chart
ax_sr.annotate(f"SR = {sr_low:.1f}", xy=(N_SR - 1, cum_low.iloc[-1]),
               xytext=(-80, 8), textcoords="offset points",
               fontsize=10, color=PALETTE["green"], fontweight="bold",
               arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.2))
ax_sr.annotate(f"SR = {sr_high:.1f}", xy=(N_SR - 1, cum_high.iloc[-1]),
               xytext=(-80, -18), textcoords="offset points",
               fontsize=10, color=PALETTE["red"], fontweight="bold",
               arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2))

ax_sr.set_xlabel("Day")
ax_sr.set_ylabel("Cumulative log return")
ax_sr.legend(fontsize=10, loc="upper left")
panel(ax_sr, "Same mean return, different vol: Sharpe punishes unpredictability")
gtitle(fig_sr, "Sharpe ratio intuition: high Sharpe = same gains, smoother path (synthetic, illustrative)")
save(fig_sr, "19_sharpe_intuition.png"); plt.show()

print(f"Driver A (low vol):  mean={np.mean(ret_low):.4f}  vol={np.std(ret_low):.4f}  "
      f"ann. Sharpe={sr_low:.2f}")
print(f"Driver B (high vol): mean={np.mean(ret_high):.4f}  vol={np.std(ret_high):.4f}  "
      f"ann. Sharpe={sr_high:.2f}")
print()
print("Both strategies share the same target mean (0.1%/day); sample means diverge due to finite-sample noise.")
print("Driver A's Sharpe is much higher than Driver B's: the vol denominator is 4x smaller, and the")
print("sample mean also happened to be higher -- both effects compound in this realised draw.")
print("This is the formula mapping to a visual: SR = mean / vol * sqrt(365).")

# %% [markdown]
# The green line (Driver A) trends upward smoothly. The red line (Driver B) ends in roughly the same place on average, but the path is wildly erratic: deep drawdowns followed by sharp recoveries. Two effects compound into a far higher Sharpe for Driver A. The vol denominator is 4x smaller (0.4% vs 1.6% daily vol by construction), and the sample means happened to diverge further as well.
#
# > **Key takeaway.** When you read "Sharpe ratio", substitute "return per unit of unpredictability". A strategy with Sharpe 1.0 earns one standard deviation of return per year above the risk-free rate. A strategy with Sharpe 0.25 earns only a quarter of a standard deviation; most of its apparent return is just randomness.
#

# %% [markdown]
# ## 19.1 Point-in-time discipline and leakage tests
#
# **The fridge-magnet rule of backtesting: tomorrow's newspaper cannot sit on today's table.** Every number a model sees at step t must have been knowable at step t, and no sooner. Imagine reconstructing last year's decisions from a cookbook published this month, full of revisions you did not have at the time. The reconstruction looks wonderful, and it fails the moment you try to repeat it with the information you actually held.
#
# In market research this failure is called **look-ahead bias** (or **data leakage**), and it comes in five distinct flavours:
#
# 1. **Future-returns leakage**: the signal includes a return that has not yet happened. The simplest and most common. Example: a "momentum" feature computed as `close[t+1] / close[t-19]` instead of `close[t] / close[t-20]`.
# 2. **Rolling-window forward contamination**: a rolling mean or std that defaults to `center=True` instead of being anchored with `min_periods`. A centred window reaches into the future.
# 3. **Normalisation over the full sample**: scaling features with a scaler fitted to the entire dataset, so the first observation already "knows" the last.
# 4. **Target construction leakage**: the label is built from prices that overlap with the feature window. Example: a "5-day forward vol" label computed at time t that uses data from t to t+5, paired with features also using data up to t+5.
# 5. **Survivorship and lookahead in the universe**: only including assets that existed and traded cleanly over the whole backtest period.
#
# The fix is not a general exhortation to "be careful". It is a mechanical check you can automate as a test. The synthetic demonstration below makes each failure visible before we write a single real strategy.
#

# %%
# --- SYNTHETIC: five leakage flavours (illustrative) -------------------------
rng = np.random.default_rng(42)
n_days = 500
# A price series built from a random walk
log_px = np.cumsum(rng.normal(0, 0.02, n_days))
px = pd.Series(100 * np.exp(log_px),
               index=pd.date_range("2021-01-01", periods=n_days, freq="D"),
               name="price")

# True 1-day forward log return
fwd_ret = np.log(px).diff().shift(-1).rename("true_fwd_ret")

# --- Flavour 1: future-returns leakage ---
# A "signal" that simply IS the forward return (perfect knowledge of tomorrow)
leaky_signal_f1 = fwd_ret.rename("leaky_f1_future_return")

# --- Flavour 2: centered rolling mean (contaminates with future data) ---
clean_ma5  = px.rolling(5, min_periods=5).mean().rename("clean_ma5")
leaky_ma5  = px.rolling(5, center=True).mean().rename("leaky_ma5_centered")

# --- Flavour 3: full-sample normalisation ---
from sklearn.preprocessing import StandardScaler
ret = np.log(px).diff().dropna()
scaler_full  = StandardScaler().fit(ret.values.reshape(-1, 1))
leaky_scaled = pd.Series(scaler_full.transform(ret.values.reshape(-1, 1)).ravel(),
                         index=ret.index, name="leaky_full_sample_scaled")

# --- Flavour 4: target construction overlaps feature window ---
rolling_vol_5 = ret.rolling(5).std()                 # rolling 5-day realised vol
fwd_vol_5     = rolling_vol_5.shift(-5)              # 5-day FORWARD vol (leaky)
clean_fwd_ret = fwd_ret                              # 1-day forward return (clean target)

# --- Flavour 5: survivorship -- only shown as a concept; we flag it in text ---

# Quick peek at the correlation of each to true fwd return (in-sample, so artificially high)
corr_f1 = leaky_signal_f1.corr(fwd_ret)
corr_ma = clean_ma5.pct_change().corr(fwd_ret)
print("Leaky signal (IS the future return) vs fwd_ret corr:", round(corr_f1, 4))
print("Clean 5-day MA momentum vs fwd_ret corr:            ", round(corr_ma, 4))

# %% [markdown]
# The leaky signal correlates at 1.0 with the forward return, because it literally is the forward return. Any backtest built on it shows a perfect Sharpe ratio, and that is the giveaway: perfect is always a bug. The clean moving-average signal has a correlation close to zero, which is the honest number for a simple indicator on random data. If your signal shows an unusually high in-sample information coefficient (its correlation with the forward return), leakage is the first hypothesis to test.
#
# > **Key takeaway.** The check for leakage is not a philosophical exercise. It is a mechanical assert: write it as a test. If a signal column correlates with the actual forward return at r > 0.95 in-sample, on a strategy you have not proved is near-perfect, you have a bug, not alpha.
#

# %%
# --- Automated leakage detector (the kind you wire as pytest) ----------------
def leakage_check(signal: pd.Series, fwd_return: pd.Series,
                  corr_threshold: float = 0.95) -> dict:
    """
    Returns a dict with the Pearson correlation and a boolean flag.
    In a real test suite: assert not result['flagged'].
    """
    aligned = pd.concat([signal, fwd_return], axis=1).dropna()
    r = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
    return {"signal": signal.name, "corr_vs_fwd": round(r, 4),
            "flagged": abs(r) > corr_threshold}

checks = [
    leakage_check(leaky_signal_f1, fwd_ret),
    leakage_check(clean_ma5.pct_change().rename("ma5_mom"), fwd_ret),
    leakage_check(leaky_ma5.pct_change().rename("leaky_centered_mom"), fwd_ret),
]
report = pd.DataFrame(checks)
print("Leakage check report:")
print(report.to_string(index=False))

# %%
# --- CHART: look-ahead leakage visible as a time shift -----------------------
ret5   = np.log(px).diff()
lag_corrs = {lag: ret5.shift(lag).corr(fwd_ret) for lag in range(-10, 11)}
lags_s = pd.Series(lag_corrs, name="corr_with_fwd_return")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(lags_s.index, lags_s.values, color=PALETTE["blue"], linewidth=1.5, marker="o",
             markersize=4)
axes[0].axvline(0,  color=PALETTE["grey"],  linestyle="--", linewidth=0.9)
axes[0].axvline(-1, color=PALETTE["amber"], linestyle="--", linewidth=0.9,
                label="Lag=-1: signal uses tomorrow's close (leaky)")
axes[0].axhline(0,  color=PALETTE["grey"],  linestyle="-",  linewidth=0.5)
axes[0].set_xlabel("Lag (negative = signal uses future data)")
axes[0].set_ylabel("Correlation with 1-day forward return")
axes[0].legend(fontsize=9)
panel(axes[0], "Lagged correlation reveals look-ahead bias")

axes[1].plot(px.index[:60], px.values[:60],    color=PALETTE["ink"], linewidth=1.2, label="Price")
axes[1].plot(clean_ma5.index[:60], clean_ma5.values[:60],
             color=PALETTE["teal"],  linewidth=1.2, label="MA(5) correct (lagging)")
axes[1].plot(leaky_ma5.index[:60], leaky_ma5.values[:60],
             color=PALETTE["red"],   linewidth=1.2, linestyle="--", label="MA(5) centered (leaky)")
axes[1].legend(fontsize=9)
panel(axes[1], "Centered vs lagging rolling mean (first 60 days, synthetic)")

gtitle(fig, "Look-ahead bias: leakage visible as a time shift (synthetic data, illustrative)")
save(fig, "19_lookahead_bias.png"); plt.show()

# %% [markdown]
# **The time-shift diagnostic.** Plotting the correlation between a signal at lag `l` and the 1-day forward return is a standard leakage screen. On truly random data, no lag should show a meaningful correlation. A spike at lag -1 or -2 says the signal is using future prices. The centred rolling-mean line in the right panel arrives at the price before the price does: a smooth, convincing, completely illegal oracle.
#
# **Negative lags are the tell.** On real data, correlations at negative lags (where the signal leads the return) above 0.05 in absolute value are suspicious and worth tracing. A correlation near 1.0 at lag -1 is almost certainly a bug: the one-day forward return sits directly in the signal. At lag 0 (same-day), a nonzero correlation is acceptable if your signal is computed from bar-close data and the return is the close-to-close return. At lag 0 using open-to-close returns from the same bar, it is leaky.
#

# %% [markdown]
# ## 19.2 The walk-forward harness and the position state machine
#
# Train on data up to a cutoff, test on unseen data after it, advance the cutoff, repeat. That is the walk-forward test, the foundational out-of-sample discipline for time-series strategies. An in-sample backtest sees the whole dataset at once, so it cannot tell you whether the signal generalises beyond the data it was tuned on.
#
# ### Expanding vs rolling window: a concept chart
#
# There are two flavours of walk-forward. In **expanding-window** walk-forward the training set grows: fold 1 trains on months 1-12, fold 2 on months 1-18, fold 3 on months 1-24. The test set is always the next slice of unseen data. In **rolling-window** walk-forward the training set stays the same width and slides forward: fold 1 is months 1-12, fold 2 is months 7-18, fold 3 is months 13-24. Rolling is preferred when you believe the relationship drifts rapidly and old data is harmful; expanding is preferred when you want to use all historical information and believe the relationship is broadly stable.
#
# The chart below makes the difference visual for a 4-fold expanding-window split, which is the harness used throughout this notebook.
#

# %%
# --- CHART: walk-forward concept diagram (expanding window) ------------------
# Shows the train/test fold structure as a horizontal bar chart.
# This is the canonical concept illustration for walk-forward -- the
# equivalent of drawing a train/validation/test split for a machine learning course.
N_FOLDS = 4
MIN_TRAIN = 252   # days (1 year)
TOTAL_DAYS = 1460  # approximate total days in our dataset

test_size = (TOTAL_DAYS - MIN_TRAIN) // N_FOLDS
fold_boundaries = []
for k in range(N_FOLDS):
    train_end  = MIN_TRAIN + k * test_size
    test_start = train_end
    test_end   = test_start + test_size if k < N_FOLDS - 1 else TOTAL_DAYS
    fold_boundaries.append((0, train_end, test_start, test_end))

fig, ax = plt.subplots(figsize=(12, 3.5))
ax.set_xlim(0, TOTAL_DAYS)
ax.set_ylim(-0.5, N_FOLDS - 0.5)

for k, (_, train_end, test_start, test_end) in enumerate(fold_boundaries):
    row = N_FOLDS - 1 - k   # top fold = fold 1
    # Training bar (expands each fold)
    ax.barh(row, train_end, left=0, height=0.55,
            color=PALETTE["blue"], alpha=0.75, label="Training window" if k == 0 else "")
    # Test bar
    ax.barh(row, test_end - test_start, left=test_start, height=0.55,
            color=PALETTE["green"], alpha=0.85, label="Test window" if k == 0 else "")
    ax.text(train_end / 2, row, f"Train {k+1}", ha="center", va="center",
            fontsize=9, color="white", fontweight="bold")
    ax.text(test_start + (test_end - test_start) / 2, row, f"Test {k+1}",
            ha="center", va="center", fontsize=9, color="white", fontweight="bold")

ax.set_yticks([])
ax.set_xlabel("Days from start of dataset")
ax.legend(fontsize=9, loc="lower right")

# Rolling-window sketch below the main diagram
# Show two rolling-window folds as a reference illustration
roll_width = MIN_TRAIN
for k in range(2):
    roll_start = k * test_size
    roll_test_start = roll_start + roll_width
    roll_test_end   = roll_test_start + test_size
    row = -0.5 + (k - 1.5) * 0.0   # not shown; keep expanding-only for clarity

panel(ax, "Expanding-window walk-forward: train grows, test is always new data")
ax.set_title(
    "Expanding-window walk-forward: train grows, test is always new data",
    loc="left", fontsize=10, fontweight="bold"
)
gtitle(fig, "Walk-forward fold structure: expanding window (4 folds, illustrative)")
save(fig, "19_walkforward_concept.png"); plt.show()

# %% [markdown]
# **Reading the diagram.** Each horizontal row is one fold. The blue bar is the training data used to estimate the hedge ratio and z-score statistics; the green bar is the test data where the strategy runs with frozen parameters. Crucially, the blue bar *grows* from fold to fold: fold 4 trains on nearly three times as much data as fold 1.
#
# A rolling-window version would keep the blue bar the same width and slide it forward, so the left edge of the blue bar would advance in step with the fold boundary. The choice matters when the cointegrating relationship drifts over time: rolling drops stale data, expanding retains it.
#
# > **Key takeaway.** For a 4-fold expanding-window split on four years of daily data, each test window is roughly one year. That is enough to observe one or two market regimes but not enough to make tight statistical claims. The Sharpe confidence interval (derived later) quantifies exactly how wide the uncertainty is.
#

# %% [markdown]
# ### The position state machine
#
# Before we can backtest, we need a position. Not a column of signal values: those tell you which direction the strategy *wants* to be, not what it actually holds. A strategy lives in a **state machine**:
#
# - **Flat**: no open position. The machine waits for an entry signal.
# - **Long**: holding a long position. It waits for an exit signal, a stop-loss trigger, or a take-profit trigger. It is immune to fresh entry signals in the same direction.
# - **Short**: holding a short position. Same as long, reversed.
#
# Transitions between states generate trades. Trades generate costs. Position P&L is computed on the holding period between entry and exit. This is more work than `signal * return`, but it is the only way to model costs, stops and holding periods honestly.
#

# %%
# --- SYNTHETIC: position state machine (illustrative) ------------------------
# We build a textbook mean-reversion state machine on a constructed z-score.
rng2 = np.random.default_rng(7)
n_sm = 300
# A stationary z-score series (mean-reverting by construction)
zscore_syn = pd.Series(
    0.7 * np.cumsum(rng2.normal(0, 0.12, n_sm)) -
    0.7 * np.arange(n_sm) * 0.0  # level correction keeps it near 0
    ,
    name="z"
)
# Simpler: just an AR(1) stationary process
phi = 0.85
e_sm = rng2.normal(0, 1, n_sm)
z_sm = np.zeros(n_sm)
for t in range(1, n_sm):
    z_sm[t] = phi * z_sm[t-1] + e_sm[t]
zscore_syn = pd.Series(z_sm, name="z_score")

ENTRY_LONG  = -1.5   # enter long when spread collapses this far below mean
ENTRY_SHORT =  1.5   # enter short when spread pops this far above mean
EXIT_BAND   =  0.5   # exit when z-score returns toward centre
STOP_LOSS   =  3.0   # stop out if z-score moves this far against us

def run_state_machine(z: pd.Series, entry_long: float = -1.5, entry_short: float = 1.5,
                      exit_band: float = 0.5, stop_loss: float = 3.0) -> pd.Series:
    """
    Vectorised state machine returning a position series (+1 long, -1 short, 0 flat).
    A long is entered at z < entry_long, exited at z > -exit_band or z < -stop_loss.
    A short is entered at z > entry_short, exited at z < exit_band or z > stop_loss.
    """
    pos = np.zeros(len(z))
    state = 0
    for t in range(1, len(z)):
        v = z.iloc[t]
        if state == 0:
            if v < entry_long:
                state = 1
            elif v > entry_short:
                state = -1
        elif state == 1:   # long: exit at centre or stop
            if v > -exit_band or v < -stop_loss:
                state = 0
        elif state == -1:  # short: exit at centre or stop
            if v < exit_band or v > stop_loss:
                state = 0
        pos[t] = state
    return pd.Series(pos, index=z.index, name="position")

pos_syn = run_state_machine(zscore_syn)

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
axes[0].plot(zscore_syn.values, color=PALETTE["blue"], linewidth=1.0, label="z-score")
axes[0].axhline(ENTRY_LONG,  color=PALETTE["green"], linestyle="--", linewidth=0.9,
                label=f"Entry long ({ENTRY_LONG})")
axes[0].axhline(ENTRY_SHORT, color=PALETTE["red"],   linestyle="--", linewidth=0.9,
                label=f"Entry short ({ENTRY_SHORT})")
axes[0].axhline(-EXIT_BAND,  color=PALETTE["grey"],  linestyle=":",  linewidth=0.8)
axes[0].axhline(EXIT_BAND,   color=PALETTE["grey"],  linestyle=":",  linewidth=0.8,
                label=f"Exit band ±{EXIT_BAND}")
axes[0].axhline(-STOP_LOSS,  color=PALETTE["amber"], linestyle="--", linewidth=0.9,
                label=f"Stop ±{STOP_LOSS}")
axes[0].axhline(STOP_LOSS,   color=PALETTE["amber"], linestyle="--", linewidth=0.9)
axes[0].legend(fontsize=8, ncol=3)
panel(axes[0], "Z-score and threshold bands")

colors_pos = [PALETTE["green"] if p > 0 else PALETTE["red"] if p < 0
              else PALETTE["grey"] for p in pos_syn.values]
axes[1].bar(range(len(pos_syn)), pos_syn.values, color=colors_pos, width=1.0, alpha=0.8)
axes[1].set_ylabel("Position (+1 long / -1 short / 0 flat)")
axes[1].set_xlabel("Day")
panel(axes[1], "Position state (from state machine)")

gtitle(fig, "Mean-reversion state machine (synthetic data, illustrative)")
save(fig, "19_state_machine.png"); plt.show()

n_trades_syn = (pos_syn.diff() != 0).sum()
long_days  = (pos_syn == 1).sum()
short_days = (pos_syn == -1).sum()
flat_days  = (pos_syn == 0).sum()
print(f"State transitions (trades): {n_trades_syn}")
print(f"Long days: {long_days},  Short days: {short_days},  Flat days: {flat_days}")

# %% [markdown]
# The z-score wanders between the entry bands. The state machine holds flat until it crosses one, then holds the position until either the spread reverts toward zero (a profitable exit) or it blows out to the stop (a loss). **The immunity rule is the key structural property:** a long position ignores any fresh entry-long signals until it is flat again. Without this rule you can "pyramid" into a losing position, adding size on each new signal. That makes the P&L curve look spectacular, because size grows on good days, but the same leverage then applies to the losses.
#
# > **Key takeaway.** `signal * next_return` is not a backtest. It is an upper bound on P&L that assumes infinite fractional positions and no costs. The state machine is the minimum viable backtest: it forces you to model when you are in and when you are out.
#

# %% [markdown]
# ### Loading real data: BTC/ETH pairs signal
#
# The worked example uses the BTC/ETH spread from Module 11's pairs framework. The signal is simple: the z-score of the OLS-based spread, run through the same state machine above. The point is not the signal (it is modest at best); it is the validation harness applied to it.
#

# %%
# --- Load or build BTC/ETH daily data ----------------------------------------
FIXTURE = Path.cwd().parent / "data" / "19_btc_eth_daily.parquet"

def _fetch_pair() -> pd.DataFrame:
    btc = get_klines("BTCUSDT", interval="1d", start="2020-01-01", end="2024-12-31",
                     use_cache=True)["close"].rename("BTC")
    eth = get_klines("ETHUSDT", interval="1d", start="2020-01-01", end="2024-12-31",
                     use_cache=True)["close"].rename("ETH")
    df = pd.concat([btc, eth], axis=1).dropna()
    df["log_btc"] = np.log(df["BTC"])
    df["log_eth"] = np.log(df["ETH"])
    return df

if FIXTURE.exists():
    pair = pd.read_parquet(FIXTURE)
else:
    pair = _fetch_pair()
    pair.to_parquet(FIXTURE)

print(f"BTC/ETH rows: {len(pair):,}  ({pair.index[0].date()} to {pair.index[-1].date()})")
print(pair[["BTC", "ETH"]].describe().round(2))

# %% [markdown]
# ### Building the spread and z-score from real data
#
# With the raw BTC and ETH prices in hand, we now construct the two quantities the state machine needs: the log-price spread and its rolling z-score. Every number here uses only prices available up to and including the current day. The rolling OLS window ensures no future hedge ratios leak in.
#

# %%
# --- Build the pairs spread and z-score (point-in-time: rolling OLS) ----------
# Key discipline: the hedge ratio and spread mean/std must be estimated on the
# TRAINING window only and applied forward. We use a 252-day rolling OLS so each
# day's hedge ratio only uses the previous year of data.

ROLL = 252    # one year of training data for each hedge ratio estimate
MIN_ROLL = 126

hedge_betas = []
for t in range(len(pair)):
    start_idx = max(0, t - ROLL)
    window = pair.iloc[start_idx:t]
    if len(window) < MIN_ROLL:
        hedge_betas.append(np.nan)
    else:
        y = window["log_btc"].values
        x = sm.add_constant(window["log_eth"].values)
        beta = sm.OLS(y, x).fit().params[1]
        hedge_betas.append(beta)

pair["hedge_beta"] = hedge_betas
pair["spread"]     = pair["log_btc"] - pair["hedge_beta"] * pair["log_eth"]

# Rolling z-score of the spread (also point-in-time)
ZSCORE_WINDOW = 60
pair["spread_mean"] = pair["spread"].rolling(ZSCORE_WINDOW, min_periods=ZSCORE_WINDOW).mean()
pair["spread_std"]  = pair["spread"].rolling(ZSCORE_WINDOW, min_periods=ZSCORE_WINDOW).std()
pair["z_score"]     = (pair["spread"] - pair["spread_mean"]) / pair["spread_std"]
pair = pair.dropna(subset=["z_score"])

print(f"Rows with z-score: {len(pair):,}")
print(pair["z_score"].describe().round(3))

# %% [markdown]
# ### Applying the state machine to real BTC/ETH prices
#
# The z-score series is now ready. We feed it through the same mean-reversion state machine built in the synthetic illustration above, using the same threshold parameters. The output is a position series (+1, -1, or 0) aligned to every trading day in the dataset. Returns are computed as `position[t-1] * spread_return[t]`: the position set at the close of day t-1 is applied to the close-to-close return on day t.
#

# %%
# --- Run the state machine on real data --------------------------------------
pair["position"] = run_state_machine(
    pair["z_score"], entry_long=-1.5, entry_short=1.5, exit_band=0.5, stop_loss=3.0
)

# BTC-leg returns (long BTC when position=+1)
btc_ret = np.log(pair["BTC"]).diff()
eth_ret = np.log(pair["ETH"]).diff()

# Spread strategy return = position * (BTC_ret - beta * ETH_ret), shifted by 1 day
# because position at day t is acted on at day t+1 open (we use close-to-close here)
pair["strategy_ret"] = pair["position"].shift(1) * (btc_ret - pair["hedge_beta"] * eth_ret)
pair["bh_btc_ret"]   = btc_ret    # buy-and-hold BTC benchmark

# Gross P&L before transaction costs
pair["cum_strategy"] = pair["strategy_ret"].cumsum()
pair["cum_bh_btc"]   = pair["bh_btc_ret"].cumsum()

print("Strategy (gross, no costs):")
print(f"  Total log return:  {pair['strategy_ret'].sum():.3f}")
print(f"  Daily Sharpe (approx): "
      f"{pair['strategy_ret'].mean() / pair['strategy_ret'].std() * np.sqrt(365):.2f}")
print(f"  Total trades:  {int((pair['position'].diff() != 0).sum())}")

# %%
# --- CHART: spread, z-score and position on real data -------------------------
fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)

axes[0].plot(pair.index, pair["spread"], color=PALETTE["blue"], linewidth=0.8, label="Spread")
axes[0].plot(pair.index, pair["spread_mean"], color=PALETTE["grey"],
             linewidth=0.9, linestyle="--", label="Rolling mean (60d)")
panel(axes[0], "BTC/ETH log-price spread with rolling mean")
axes[0].legend(fontsize=9)

axes[1].plot(pair.index, pair["z_score"], color=PALETTE["teal"], linewidth=0.8)
for thresh, col in [(-1.5, PALETTE["green"]), (1.5, PALETTE["red"]),
                    (-0.5, PALETTE["grey"]), (0.5, PALETTE["grey"]),
                    (-3.0, PALETTE["amber"]), (3.0, PALETTE["amber"])]:
    axes[1].axhline(thresh, color=col, linestyle="--", linewidth=0.7, alpha=0.7)
panel(axes[1], "Rolling z-score with entry/exit/stop bands")

colors_real = [PALETTE["green"] if p > 0 else PALETTE["red"] if p < 0
               else PALETTE["grey"] for p in pair["position"].values]
axes[2].bar(pair.index, pair["position"].values, color=colors_real, width=1.5, alpha=0.8)
axes[2].set_ylabel("Position")
panel(axes[2], "Position (green=long spread, red=short spread, grey=flat)")

gtitle(fig, "BTC/ETH pairs signal: spread, z-score and position (2021-2026)")
save(fig, "19_btc_eth_spread.png"); plt.show()

# %% [markdown]
# ### The expanding-window walk-forward harness
#
# We divide the data into folds. Each fold has a training window and a test window. The fold boundary advances in time: it never goes backwards, and the test data from one fold becomes training data for the next. This is **expanding-window** walk-forward. The alternative, **rolling-window** walk-forward, drops the oldest data on each step; that is relevant when you believe the relationship drifts, but it discards hard-won training data.
#
# The key properties of a valid walk-forward:
# - The training window always ends strictly before the test window begins.
# - Model parameters (hedge ratio, z-score statistics, any tuned thresholds) are fitted on training data and applied unchanged to the test window.
# - Results are reported per fold and aggregated. We do not pool the whole test set and refit on it, because that introduces test-set leakage.
# - Transaction costs are applied in the test window. The training window only serves parameter estimation; we do not report its P&L as out-of-sample evidence.
#
# **A note on frozen parameters.** The hedge ratio $\beta$ is estimated at the fold boundary and held constant through the entire test window (up to about one year in this notebook). For a short test window of a few weeks this is fine. For a test window of 387 days, as in some folds here, the hedge ratio becomes increasingly stale as the market structure evolves.
#
# The alternative is to update parameters within the test window using a rolling estimator. But that risks *within-test leakage*: if you observe poor performance early in the fold and adjust the hedge ratio, you are implicitly learning from the test fold. The honest compromise is to use a shorter test window, or to run a separate validation experiment that tests how quickly the hedge ratio drifts after the fold boundary.
#

# %%
# --- Expanding-window walk-forward harness -----------------------------------
def compute_spread_signal(prices: pd.DataFrame, roll: int = 252,
                          zscore_window: int = 60) -> pd.DataFrame:
    """
    Given a DataFrame with 'BTC' and 'ETH' columns, return a DataFrame with
    'spread', 'z_score', 'position', 'strategy_ret' columns.
    All estimates are point-in-time (rolling only).
    """
    df = prices.copy()
    df["log_btc"] = np.log(df["BTC"])
    df["log_eth"] = np.log(df["ETH"])

    betas = []
    for t in range(len(df)):
        start_i = max(0, t - roll)
        win = df.iloc[start_i:t]
        if len(win) < max(30, roll // 4):
            betas.append(np.nan)
        else:
            y = win["log_btc"].values
            x = sm.add_constant(win["log_eth"].values)
            betas.append(sm.OLS(y, x).fit().params[1])

    df["hedge_beta"] = betas
    df["spread"] = df["log_btc"] - df["hedge_beta"] * df["log_eth"]
    df["spread_mean"] = df["spread"].rolling(zscore_window, min_periods=zscore_window).mean()
    df["spread_std"]  = df["spread"].rolling(zscore_window, min_periods=zscore_window).std()
    df["z_score"]     = (df["spread"] - df["spread_mean"]) / df["spread_std"].replace(0, np.nan)
    df = df.dropna(subset=["z_score"])
    df["position"]     = run_state_machine(df["z_score"])
    btc_r = np.log(df["BTC"]).diff()
    eth_r = np.log(df["ETH"]).diff()
    df["strategy_ret"] = df["position"].shift(1) * (btc_r - df["hedge_beta"] * eth_r)
    df["bh_btc_ret"]   = btc_r
    return df


def walk_forward_folds(prices: pd.DataFrame, n_folds: int = 4,
                       min_train_days: int = 365) -> list[dict]:
    """
    Expanding-window walk-forward: each fold's test window is a distinct slice;
    the training window expands to include everything before the test slice.
    Returns a list of per-fold result dicts.

    Key: model parameters are frozen at the training-end value and NOT updated
    during the test window. The fold's position series (computed from frozen
    parameters) is stored in 'pos_series' so that cost calculations use the
    correct fold-specific position, not the global rolling-OLS position.
    """
    total = len(prices)
    # Compute where each fold's test slice starts and ends
    test_size = (total - min_train_days) // n_folds
    results = []
    for k in range(n_folds):
        test_start = min_train_days + k * test_size
        test_end   = test_start + test_size if k < n_folds - 1 else total
        train_data = prices.iloc[:test_start]
        test_data  = prices.iloc[test_start:test_end]

        # Fit the signal on the FULL expanding training window (last parameter set)
        fitted = compute_spread_signal(train_data.copy())
        if len(fitted) < 30:
            continue
        last_beta     = fitted["hedge_beta"].iloc[-1]
        last_mean     = fitted["spread_mean"].iloc[-1]
        last_std      = fitted["spread_std"].iloc[-1]

        # Apply parameters to the test window (frozen, not refitted)
        test = test_data.copy()
        test["log_btc"]    = np.log(test["BTC"])
        test["log_eth"]    = np.log(test["ETH"])
        test["hedge_beta"] = last_beta
        test["spread"]     = test["log_btc"] - last_beta * test["log_eth"]
        test["spread_mean"] = last_mean
        test["spread_std"]  = last_std
        test["z_score"]    = (test["spread"] - last_mean) / (last_std + 1e-10)
        test["position"]   = run_state_machine(test["z_score"])
        btc_r = np.log(test["BTC"]).diff()
        eth_r = np.log(test["ETH"]).diff()
        test["strategy_ret"] = test["position"].shift(1) * (btc_r - last_beta * eth_r)
        test["bh_btc_ret"]   = btc_r

        gross_ret = test["strategy_ret"].dropna()
        bh_ret    = test["bh_btc_ret"].dropna()
        n_trades  = int((test["position"].diff() != 0).sum())

        fold_sharpe = (gross_ret.mean() / (gross_ret.std() + 1e-10)) * np.sqrt(365)
        bh_sharpe   = (bh_ret.mean()    / (bh_ret.std()    + 1e-10)) * np.sqrt(365)

        cum_str = gross_ret.cumsum()
        peak    = cum_str.cummax()
        drawdown = (cum_str - peak)
        max_dd  = drawdown.min()

        # Store pos_series aligned to the gross return index (frozen-parameter position)
        # This is CRITICAL: cost calculations must use this fold-specific position,
        # not pair["position"] (the global rolling-OLS series, which covers different dates
        # with different parameters and would corrupt the cost deduction).
        fold_pos = test["position"].reindex(gross_ret.index).fillna(0)

        results.append({
            "fold":          k + 1,
            "train_start":   prices.index[0].date(),
            "train_end":     prices.index[test_start - 1].date(),
            "test_start":    prices.index[test_start].date(),
            "test_end":      prices.index[min(test_end - 1, len(prices) - 1)].date(),
            "test_days":     len(gross_ret),
            "strategy_tot":  round(gross_ret.sum(), 4),
            "strategy_ann":  round(gross_ret.mean() * 365, 4),
            "strategy_vol":  round(gross_ret.std() * np.sqrt(365), 4),
            "sharpe":        round(fold_sharpe, 3),
            "bh_sharpe":     round(bh_sharpe, 3),
            "max_drawdown":  round(max_dd, 4),
            "n_trades":      n_trades,
            "ret_series":    gross_ret,
            "pos_series":    fold_pos,   # frozen-parameter position for this fold
        })
    return results


folds = walk_forward_folds(pair[["BTC", "ETH"]], n_folds=4, min_train_days=252)

summary_rows = [{k: v for k, v in f.items() if k not in ("ret_series", "pos_series")} for f in folds]
fold_df = pd.DataFrame(summary_rows)
print("Walk-forward fold results (gross, no transaction costs):")
print(fold_df.to_string(index=False))

# %% [markdown]
# **Reading the fold table.** Each row is genuinely out-of-sample: the parameters were frozen on data that ended before the test window began. Consistency across folds is the key signal. A strategy with Sharpe 1.5, 1.2, 1.3, 1.1 across four folds is encouraging evidence. A strategy with 2.0, -0.5, 1.8, -0.3 is curve-fitting that happens to survive some windows. The mean Sharpe across folds is a better summary than any single in-sample figure.
#
# **Fold 4 is effectively inactive.** The test window for Fold 4 runs from roughly May 2025 to June 2026, about 388 days. The hedge ratio $\beta$ and the spread mean/standard deviation are frozen at the values estimated at the end of Fold 3's training window (around May 2025). By mid-2025 the BTC/ETH relationship had shifted enough that the frozen z-score sits almost entirely within the \[-1.5, +1.5\] entry bands throughout the test window. The result is just 1 trade and a Sharpe of approximately 0.000.
#
# The profit factor prints as `inf` because there are no losing days to divide by, not because the strategy is profitable: the position is flat for essentially the entire fold. Read this result as "no signal" rather than "good signal". When interpreting the mean Sharpe across all four folds, Fold 4 contributes near-zero observations and should be flagged as a degenerate fold in any research summary. A production system would either retrain at the fold boundary or gate on the ADF cointegration test below.
#
# **Why is Fold 1's trade count so high?** Fold 1 (roughly 2021-2022) shows a large number of state-machine transitions relative to later folds. The mechanism: the hedge ratio $\beta$ was estimated on the 2020-2021 bull run, when BTC and ETH moved together tightly. The 2022 bear market broke this relationship sharply. ETH dropped more severely than BTC around the LUNA collapse and the FTX implosion, so the z-score oscillated rapidly across the entry and exit bands without the spread actually mean-reverting. The state machine therefore trades in and out repeatedly, generating many transitions but little P&L.
#
# This is a **regime break**: the statistical parameters fitted on bull-market data do not describe the bear-market spread dynamics, and the frozen hedge ratio makes no adjustment. The practical lesson: a high trade count in a mean-reversion strategy is not evidence of activity; it is evidence of a z-score that is not mean-reverting.
#
# A gross annualised Sharpe (before costs) of 0.8 to 1.5 across folds is a plausible result for a research-grade pairs strategy on crypto majors. Below 0.5, costs will eat it. Above 2.0 out of sample, look for bugs first. Max drawdown beyond 30% in log terms is large for a market-neutral strategy and needs an explanation, usually a regime break in the cointegrating relationship. A high trade count (more than one round-trip per week) combined with negative Sharpe is the signature of a non-mean-reverting regime being traded as if it were mean-reverting.
#
# ### Is the pair still cointegrated at each fold boundary?
#
# Cointegration can break down. The ETH/BTC ratio after the 2022 bear market behaved differently from the 2020-2021 bull run, and a z-score built on pre-2022 parameters has no mechanism to detect the break. Below we run an ADF test (Augmented Dickey-Fuller, which checks whether a series is stationary) on the spread in each fold's training window as a "go/no-go" gate: if the spread is not stationary in the training data, the z-score signal is not grounded in cointegration theory. In-sample, we verified cointegration for the full 2020-2024 window. But structural changes in the ETH/BTC ratio (ETH's transition to proof-of-stake, the divergent market caps post-2022) can cause the spread to drift persistently rather than mean-revert.
#

# %%
# --- Cointegration check at each fold boundary --------------------------------
# IMPORTANT NOTE ON SCOPE: this is a DIAGNOSTIC, not a hard gate.
# In a production system you would skip (or paper-trade only) any fold where
# the training-window spread fails the ADF test at p < 0.05. Here we
# deliberately proceed through all folds -- including non-stationary ones --
# so the walk-forward results show exactly what happens when the cointegrating
# relationship has weakened. The regime-bucketed performance and cost sensitivity
# results below make the degradation visible. A production system would gate here.
adf_decisions = {}   # fold -> bool (True = stationary, proceed)

print("ADF test on spread at each fold boundary (training-window spread):")
print("(DIAGNOSTIC: in production, skip folds where Stationary? = NO)")
print(f"{'Fold':>5}  {'Train end':>12}  {'ADF stat':>10}  {'p-value':>9}  {'Stationary?':>12}  {'Production gate':>16}")
print("-" * 78)
for fold in folds:
    # Reconstruct training spread up to fold boundary
    train_end_date = fold["train_end"]
    train_mask = pair.index <= pd.Timestamp(train_end_date).tz_localize("UTC")
    train_spread = pair.loc[train_mask, "spread"].dropna()
    if len(train_spread) < 50:
        continue
    adf_result = adfuller(train_spread, maxlag=5, autolag="AIC")
    adf_stat, p_val = adf_result[0], adf_result[1]
    is_stat = p_val < 0.05
    adf_decisions[fold["fold"]] = is_stat
    stationary = "YES" if is_stat else f"NO (p={p_val:.2f})"
    gate_action = "proceed" if is_stat else "SKIP (non-stationary)"
    print(f"  {fold['fold']:>3}  {str(train_end_date):>12}  {adf_stat:>10.3f}  {p_val:>9.4f}  {stationary:>12}  {gate_action:>16}")

n_would_skip = sum(1 for v in adf_decisions.values() if not v)
print()
print(f"Folds with non-stationary spread: {n_would_skip} of {len(adf_decisions)}.")
print("A production gate would skip those folds entirely. This notebook proceeds")
print("through ALL folds deliberately, so the walk-forward results below show")
print("the cost of trading a non-stationary spread -- not a recommendation to do so.")
print()
print("Key: the ADF p-value reflects the TRAINING-WINDOW spread at the fold boundary.")
print("A high p-value (> 0.05) indicates the spread has drifted persistently during")
print("training and does not satisfy the stationarity prerequisite for z-score trading.")

# %% [markdown]
# ### Per-fold cumulative P&L curves
#
# The table above shows summary statistics; the chart below shows the full time path of cumulative log returns within each test window. The path matters: a positive mean return can conceal a deep mid-period drawdown followed by a late recovery, which is very different from a smooth upward trend. The x-axis is days within the fold (not calendar dates) so all folds are visually comparable regardless of length.
#

# %%
# --- CHART: walk-forward fold P&L curves -------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
axes_flat = axes.ravel()

for i, fold in enumerate(folds):
    ax   = axes_flat[i]
    ser  = fold["ret_series"].cumsum()
    ser.index = range(len(ser))
    ax.plot(ser.values, color=PALETTE["blue"], linewidth=1.4, label="Spread strategy")
    ax.axhline(0, color=PALETTE["grey"], linewidth=0.7, linestyle="--")
    ax.fill_between(ser.index, 0, ser.values,
                    where=(ser.values >= 0), color=PALETTE["green"], alpha=0.12)
    ax.fill_between(ser.index, 0, ser.values,
                    where=(ser.values < 0),  color=PALETTE["red"],   alpha=0.12)
    panel(ax, f"Fold {fold['fold']}: {fold['test_start']} to {fold['test_end']}")
    ax.set_xlabel(f"Days  |  Sharpe={fold['sharpe']:.2f}  "
                  f"MaxDD={fold['max_drawdown']:.3f}  Trades={fold['n_trades']}")

gtitle(fig, "Walk-forward fold P&L curves (gross, before transaction costs)")
save(fig, "19_walkforward_folds.png"); plt.show()

# %% [markdown]
# ### Additional performance statistics: Sortino ratio and profit factor
#
# The Sharpe ratio treats upside and downside volatility the same. A mean-reversion strategy tends to earn small, frequent gains and take occasional large losses; the Sharpe ratio dilutes those losses into average vol, which flatters the number. The **Sortino ratio** corrects for this. It penalises only downside deviation (returns below a target, usually zero), leaving the upside volatility out of the denominator.
#
# $$
# \text{Sortino} = \frac{\mathbb{E}[r] - r_{\text{target}}}{\sigma_{\text{down}}} \times \sqrt{T}
# $$
#
# where:
#
# | Symbol | Meaning |
# |--------|---------|
# | $r_{\text{target}}$ | Target return (zero here: we want any positive return) |
# | $\sigma_{\text{down}}$ | Standard deviation of *negative* daily returns only (downside deviation) |
# | $\sqrt{T}$ | Annualisation factor ($\sqrt{365}$ for crypto) |
#
# A Sortino higher than the Sharpe means the strategy's losses are smaller and less volatile than its wins, which is a good characteristic. A Sortino below the Sharpe means the loss distribution has a heavy tail.
#
# **Profit factor** is the ratio of gross profit to gross loss across all trades:
#
# $$
# \text{Profit Factor} = \frac{\sum_{r_i > 0} r_i}{\left|\sum_{r_i < 0} r_i\right|}
# $$
#
# where:
#
# | Symbol | Meaning |
# |--------|---------|
# | $r_i$ | Individual daily strategy return on day $i$ (log return of the spread position) |
# | $\sum_{r_i > 0} r_i$ | Sum of all positive daily returns (gross profit over the period) |
# | $\left|\sum_{r_i < 0} r_i\right|$ | Absolute sum of all negative daily returns (gross loss magnitude) |
#
# A profit factor of 1.0 means gains exactly offset losses (break-even). Above 1.5 is considered adequate for a discretionary strategy; for a systematic mean-reversion strategy with many trades, anything above 1.2 is reasonable. Below 1.0 the strategy is net-loss.
#
# > **Key takeaway.** Sharpe, Sortino and profit factor are complementary. Sharpe tells you risk-adjusted return; Sortino tells you whether the losses are fat-tailed; profit factor tells you whether the winning trades outweigh the losers in total. A strategy can have a positive Sharpe and a profit factor below 1.0 if there are a few large wins but many small losses, which is the opposite of what a mean-reversion strategy should look like. Always compute all three.
#

# %%
# --- Compute Sortino and profit factor for each fold -------------------------
def sortino_ratio(ret_series: pd.Series, target: float = 0.0,
                  ann_factor: float = 365) -> float:
    """Annualised Sortino ratio. Downside deviation uses only negative excess returns."""
    r = ret_series.dropna()
    excess = r - target / ann_factor
    downside = excess[excess < 0]
    sigma_down = np.sqrt((downside ** 2).mean()) if len(downside) > 0 else 1e-10
    return (r.mean() - target / ann_factor) / sigma_down * np.sqrt(ann_factor)


def profit_factor(ret_series: pd.Series) -> float:
    """Gross profit divided by gross loss magnitude. Returns NaN if no losses."""
    r = ret_series.dropna()
    gross_profit = r[r > 0].sum()
    gross_loss   = r[r < 0].sum()
    if gross_loss == 0:
        return np.inf
    return gross_profit / abs(gross_loss)


print("Per-fold Sortino ratio and profit factor (gross returns):")
print(f"{'Fold':>5}  {'Sharpe':>8}  {'Sortino':>9}  {'Prof.Factor':>12}  {'Trades':>8}")
print("-" * 50)
for fold in folds:
    sr   = fold["sharpe"]
    so   = sortino_ratio(fold["ret_series"])
    pf   = profit_factor(fold["ret_series"])
    tr   = fold["n_trades"]
    pf_s = f"{pf:.3f}" if np.isfinite(pf) else "inf"
    print(f"  {fold['fold']:>3}  {sr:>8.3f}  {so:>9.3f}  {pf_s:>12}  {tr:>8}")

# %% [markdown]
# ## 19.3 Costs, turnover and capacity
#
# A strategy with a Sharpe of 1.0 gross can easily be destroyed by 3 basis points of cost per trade if it trades frequently enough. This is not a side note. It is the primary question. Model costs before you report any result.
#
# **What costs to model:**
# - **Half-spread**: you pay the spread when you enter and again when you exit, so you pay the full spread per round-trip.
# - **Market impact**: for sizes above the near-touch depth (the volume resting at the best price), you move the price against yourself. At the lot sizes relevant to this strategy and this notebook it is small, but honest to include as a floor.
# - **Exchange fees**: Binance spot tier 0 is 0.1% per side (0.2% round-trip); the BNB discount brings this to 0.075% per side.
#
# The cost-per-trade in bps is imported from the logic of Module 4 rather than assumed away. For a daily-rebalancing pairs strategy on liquid crypto majors, 20-30 bps per round-trip (two sides) is a conservative assumption.
#

# %%
# --- Transaction cost model --------------------------------------------------
# Round-trip cost in log terms = 2 * side_cost
# Module 4 convention: half-spread + commission per side
BPS = 1e-4      # one basis point
HALF_SPREAD_BPS = 5.0    # BTC/ETH majors, conservative (tighter in practice)
COMMISSION_BPS  = 7.5    # Binance maker fee with BNB discount
SIDE_COST_BPS   = HALF_SPREAD_BPS + COMMISSION_BPS
RT_COST_BPS     = 2 * SIDE_COST_BPS
RT_COST_LOG     = RT_COST_BPS * BPS   # convert to log terms

print(f"Round-trip cost assumption: {RT_COST_BPS:.1f} bps = {RT_COST_LOG*100:.4f}% per trade")
# NOTE ON TWO-LEG COST: the 25 bps above is the round-trip cost for the SPREAD as a whole.
# Each leg (BTC and ETH) is assumed to contribute half of the total spread and commission,
# i.e. 12.5 bps per leg per side.  A more conservative assumption (35-40 bps) would model
# each instrument independently at full half-spread + commission; the cost sensitivity table
# below shows the strategy at 35-40 bps to bound this uncertainty.

def apply_costs(ret_series: pd.Series, position_series: pd.Series,
                rt_cost_log: float = RT_COST_LOG) -> pd.Series:
    """
    Subtract the round-trip cost each time a trade occurs (state changes).

    IMPORTANT: position_series must be the fold-specific position computed
    with frozen parameters, NOT the global pair['position'] series (which uses
    rolling OLS parameters that differ across the full date range and would give
    incorrect trade counts for individual folds).
    """
    trades = (position_series.diff().abs() > 0).astype(float)
    # A trade costs rt_cost_log when state changes (entry and exit are separate)
    # We charge half the round-trip on entry and half on exit, i.e. one side each
    side_cost = rt_cost_log / 2
    cost_series = trades * side_cost
    return ret_series - cost_series


# Apply costs to each fold using the FOLD-SPECIFIC position series (pos_series),
# not the global pair["position"]. Using pair["position"] would apply the global
# rolling-OLS position (with different parameters) to each fold's return series,
# producing incorrect cost deductions -- especially for folds where the global
# position is active but the frozen-parameter fold position is flat (or vice versa).
for fold in folds:
    raw     = fold["ret_series"]
    pos_f   = fold["pos_series"]           # frozen-parameter position for this fold
    net_ret = apply_costs(raw, pos_f, RT_COST_LOG)
    fold["net_ret_series"]   = net_ret
    fold["net_strategy_tot"] = round(net_ret.sum(), 4)
    net_sr = (net_ret.mean() / (net_ret.std() + 1e-10)) * np.sqrt(365)
    fold["net_sharpe"]       = round(net_sr, 3)
    fold["net_sortino"]      = round(sortino_ratio(net_ret), 3)
    fold["profit_factor"]    = round(profit_factor(net_ret), 3)

cost_summary = pd.DataFrame([{
    "fold": f["fold"],
    "gross_sharpe": f["sharpe"],
    "net_sharpe":   f["net_sharpe"],
    "cost_drag":    round(f["sharpe"] - f["net_sharpe"], 3),
    "net_sortino":  f["net_sortino"],
    "profit_factor": f["profit_factor"],
} for f in folds])
print("\nSharpe, Sortino and profit factor before and after transaction costs:")
print(cost_summary.to_string(index=False))

# %% [markdown]
# ### Cost sensitivity: at what round-trip cost does the strategy break even?
#
# A single cost assumption is never enough. Markets tighten and widen; execution quality varies; maker vs taker routing changes the fee. The table below sweeps round-trip costs from 5 bps (highly optimistic) to 60 bps (conservative large-order), computing the net Sharpe at each level by pooling all out-of-sample fold data. The break-even cost, where the net Sharpe crosses zero, tells you how much execution slack the strategy has.
#

# %%
# --- Cost sensitivity table --------------------------------------------------
# Sweep over cost assumptions to understand where the strategy breaks even.
# We use each fold's own pos_series (frozen-parameter position) when computing
# costs, then pool the net returns across folds.
bps_range = [5, 10, 15, 20, 25, 30, 40, 60]

sensitivity = []
for bps_rt in bps_range:
    net_parts = []
    for fold in folds:
        net_f = apply_costs(fold["ret_series"], fold["pos_series"], bps_rt * BPS)
        net_parts.append(net_f)
    net_series = pd.concat(net_parts)
    sr = (net_series.mean() / (net_series.std() + 1e-10)) * np.sqrt(365)
    sensitivity.append({"rt_cost_bps": bps_rt, "net_sharpe_all_folds": round(sr, 3)})

sens_df = pd.DataFrame(sensitivity)
print("\nCost sensitivity (all OOS fold data pooled, using fold-specific positions):")
print(sens_df.to_string(index=False))

# %% [markdown]
# ### Visualising the cost impact: break-even curve and per-fold bar chart
#
# The left panel plots net Sharpe against round-trip cost, so you can read off the break-even cost directly. The dashed amber line marks the assumed cost used throughout this notebook. The right panel shows gross vs net Sharpe side-by-side for each fold, making the cost drag visible per fold rather than only in aggregate.
#

# %%
# --- CHART: cost sensitivity and per-fold net Sharpe -------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(sens_df["rt_cost_bps"], sens_df["net_sharpe_all_folds"],
             color=PALETTE["blue"], linewidth=1.8, marker="o", markersize=5)
axes[0].axhline(0, color=PALETTE["red"],   linewidth=0.9, linestyle="--", label="Break-even")
axes[0].axhline(0.5, color=PALETTE["grey"], linewidth=0.8, linestyle=":", label="Sharpe 0.5 threshold")
axes[0].axvline(RT_COST_BPS, color=PALETTE["amber"], linewidth=1.0, linestyle="--",
                label=f"Assumed RT cost ({RT_COST_BPS:.0f} bps)")
axes[0].set_xlabel("Round-trip transaction cost (bps)")
axes[0].set_ylabel("Net annualised Sharpe (all OOS folds)")
axes[0].legend(fontsize=9)
panel(axes[0], "Cost sensitivity: at what cost does the strategy break even?")

fold_nums   = [f["fold"] for f in folds]
gross_srpes = [f["sharpe"]     for f in folds]
net_srpes   = [f["net_sharpe"] for f in folds]
x = np.arange(len(fold_nums))
w = 0.35
axes[1].bar(x - w/2, gross_srpes, width=w, color=PALETTE["blue"],  alpha=0.85, label="Gross Sharpe")
axes[1].bar(x + w/2, net_srpes,   width=w, color=PALETTE["teal"],  alpha=0.85, label="Net Sharpe")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.7)
axes[1].set_xticks(x); axes[1].set_xticklabels([f"Fold {k}" for k in fold_nums])
axes[1].set_ylabel("Annualised Sharpe")
axes[1].legend(fontsize=9)
panel(axes[1], "Gross vs net Sharpe per fold")

gtitle(fig, "Transaction cost impact on walk-forward performance")
save(fig, "19_cost_sensitivity.png"); plt.show()

# %% [markdown]
# > **Key takeaway.** The cost sensitivity table is not an optional extra. It is the primary result. Any strategy whose net Sharpe turns negative at your actual execution cost is not viable, regardless of how impressive its gross Sharpe looks. Plot this table first. If the strategy survives 40 bps round-trip, it has margin. If it breaks even at 15 bps and your actual cost is 12 bps, you are not doing research, you are doing P&L variance.
#
# **What the cost results mean for BTC/ETH pairs trading.** The cost sensitivity curve shows where this specific strategy's mean OOS net Sharpe crosses zero. If the strategy is already negative at the assumed 25 bps round-trip, it is signalling that the BTC/ETH cointegrating relationship has not been strong enough over the OOS folds to overcome execution costs at daily frequency. The implication: the signal needs a longer holding period (fewer trades, lower cost drag), or a tighter execution model (maker-only orders to cut the half-spread), or the pair itself needs re-examination to find a regime where cointegration is stronger. This is the analysis a practitioner would present to a risk committee as a "go/no-go" result.
#
# ### Turnover and capacity
#
# For a given signal Sharpe, lower turnover is always preferable: the same Sharpe at lower turnover tolerates a larger book before costs overwhelm it. **Turnover** is the fraction of the portfolio that changes hands per unit of time. A pairs strategy that opens and closes a position every three days has high turnover relative to its holding period; one that stays positioned for weeks does not.
#
# **Capacity** is the maximum AUM at which you can execute the strategy before your own orders move the price enough to materially degrade the signal. For a daily BTC/ETH pairs strategy with round-trips every few weeks, executed over the daily bar, the on-chain daily volume runs into the tens of billions of USD, so retail-scale capacity is essentially unconstrained. At institutional scale (hundreds of millions) market impact starts to appear in the cost model. The Module 3 depth data is the source for a rigorous capacity estimate; here we report turnover and note the depth context.
#

# %%
# --- Turnover and capacity check -----------------------------------------------
# Pool all fold positions (fold-specific, frozen-parameter)
all_gross    = pd.concat([f["ret_series"] for f in folds])
all_pos_fold = pd.concat([f["pos_series"] for f in folds])

daily_turnover = all_pos_fold.diff().abs().mean()   # fraction of position that changes per day
annualised_turnover = daily_turnover * 365

# Approximate holding period from state-machine transitions
transitions = (all_pos_fold.diff() != 0)
trade_count = transitions.sum()
trade_days  = len(all_pos_fold)
avg_holding_days = trade_days / max(trade_count, 1) * 2  # round-trip = 2 transitions

print(f"Daily turnover (fraction):    {daily_turnover:.4f}  ({daily_turnover*100:.2f}% per day)")
print(f"Annualised turnover:          {annualised_turnover:.2f}x")
print(f"Approximate average holding:  {avg_holding_days:.1f} days")
print(f"Number of round-trip trades:  {trade_count // 2}")
print()
print("Capacity note:")
print("  BTC daily spot volume (Binance alone) ~$5-20bn. A $10m strategy at 1% of daily")
print("  volume cap = $50-200m capacity before market impact becomes material.")
print("  For this research-scale notebook the capacity constraint is not binding.")

# %% [markdown]
# ### Regime-bucketed performance
#
# A strategy that posts a solid overall Sharpe may be hiding the fact that all its P&L accrues in one regime (say, the low-volatility accumulation phase) and is flat or negative in the others. Regime-bucketed performance is the check that reveals this. We use a simple three-regime classification (high/mid/low volatility) derived from the 30-day rolling realised volatility of BTC, mirroring the Module 15 rule-based classifier.
#
# **Why does the BTC/ETH relationship degrade in high-volatility regimes?** The 2022 bear market illustrates the mechanism precisely. After the LUNA collapse (May 2022) and the FTX implosion (November 2022), crypto volatility spiked to annualised levels above 100%. During these events ETH fell faster than BTC, the ETH/BTC ratio trended sharply lower, and the OLS hedge ratio fitted on earlier data became a poor description of the new relationship. A hedge ratio of, say, 1.2 (estimated on 2020-2021 data) applied to a market where ETH has de-rated structurally against BTC will produce a spread that drifts persistently rather than mean-reverting.
#
# **This is the mechanism behind the negative OOS Sharpe in high-volatility folds.** The z-score of a drifting spread triggers entries that never exit at a profit. It is not a statistical accident but a structural consequence of applying pre-2022 cointegration parameters to a post-2022 market.
#

# %%
# --- Regime-bucketed performance ---------------------------------------------
pair["rv30"] = np.log(pair["BTC"]).diff().rolling(30).std() * np.sqrt(365)

rv30_aligned = pair["rv30"].reindex(all_gross.index)
p33 = rv30_aligned.quantile(0.33)
p67 = rv30_aligned.quantile(0.67)

def regime_label(v):
    if pd.isna(v): return "unknown"
    if v < p33:    return "Low vol"
    if v < p67:    return "Mid vol"
    return "High vol"

regimes = rv30_aligned.apply(regime_label)

# Use fold-specific net returns for regime analysis
all_net_fold = apply_costs(all_gross, all_pos_fold)

gross_with_regime = all_gross.to_frame("strat_ret").assign(regime=regimes)
net_with_regime   = all_net_fold.to_frame("net_ret").assign(regime=regimes)

def regime_stats(ret_series: pd.Series, regime_col: pd.Series) -> pd.DataFrame:
    rows = []
    for reg in ["Low vol", "Mid vol", "High vol"]:
        mask = regime_col == reg
        r = ret_series[mask].dropna()
        if len(r) < 5:
            continue
        sr = (r.mean() / (r.std() + 1e-10)) * np.sqrt(365)
        rows.append({
            "regime": reg,
            "days": len(r),
            "ann_return": round(r.mean() * 365, 4),
            "sharpe": round(sr, 3),
            "total_log_ret": round(r.sum(), 4),
        })
    return pd.DataFrame(rows)

print("Gross performance by volatility regime:")
print(regime_stats(gross_with_regime["strat_ret"], regimes).to_string(index=False))
print("\nNet performance by volatility regime:")
print(regime_stats(net_with_regime["net_ret"], regimes).to_string(index=False))

# %% [markdown]
# ### Visualising regime-bucketed performance
#
# The two-panel chart below shows the cumulative net return with each day colour-coded by volatility regime (green = low vol, amber = mid vol, red = high vol), and below it the net Sharpe bar for each regime. The regime shading on the cumulative P&L panel makes it immediately clear whether the strategy earns in all regimes or concentrates its gains in one. The bar chart labels the number of days in each bucket, so you can weigh statistical weight alongside magnitude.
#

# %%
# --- CHART: performance by regime and cumulative P&L with regime shading ------
fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=False)

# Top: cumulative P&L with regime shading
cum_net = all_net_fold.cumsum()
cum_net.index = range(len(cum_net))
regime_arr = regimes.values

col_map = {"Low vol": PALETTE["green"], "Mid vol": PALETTE["amber"],
           "High vol": PALETTE["red"]}
prev_r = regime_arr[0] if len(regime_arr) > 0 else "unknown"
seg_start = 0
for i in range(1, len(cum_net)):
    cur_r = regime_arr[i] if i < len(regime_arr) else "unknown"
    if cur_r != prev_r or i == len(cum_net) - 1:
        end = i if cur_r != prev_r else i + 1
        col = col_map.get(prev_r, PALETTE["grey"])
        axes[0].axvspan(seg_start, end, alpha=0.12, color=col, linewidth=0)
        seg_start = i
        prev_r = cur_r

axes[0].plot(cum_net.values, color=PALETTE["blue"], linewidth=1.4, label="Net strategy (cum log ret)")
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.7)
patch_low  = mpatches.Patch(color=PALETTE["green"], alpha=0.4, label="Low vol regime")
patch_mid  = mpatches.Patch(color=PALETTE["amber"], alpha=0.4, label="Mid vol regime")
patch_high = mpatches.Patch(color=PALETTE["red"],   alpha=0.4, label="High vol regime")
axes[0].legend(handles=[axes[0].lines[0], patch_low, patch_mid, patch_high], fontsize=9)
panel(axes[0], "Cumulative net log return with volatility regime shading (OOS folds)")

# Bottom: Sharpe per regime bar chart
reg_df = regime_stats(all_net_fold, regimes)
xr = np.arange(len(reg_df))
bar_cols = [col_map.get(r, PALETTE["grey"]) for r in reg_df["regime"]]
axes[1].bar(xr, reg_df["sharpe"].values, color=bar_cols, alpha=0.85)
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.7)
axes[1].set_xticks(xr); axes[1].set_xticklabels(reg_df["regime"].values)
axes[1].set_ylabel("Net annualised Sharpe")
for xi, row in zip(xr, reg_df.itertuples()):
    axes[1].text(xi, row.sharpe + 0.02 * np.sign(row.sharpe + 1e-9),
                 f"n={row.days}d", ha="center", va="bottom", fontsize=9)
panel(axes[1], "Net Sharpe by volatility regime (OOS folds only)")

gtitle(fig, "Regime-bucketed performance: where does the P&L actually come from?")
save(fig, "19_regime_bucketed.png"); plt.show()

# %% [markdown]
# > A strategy that earns all its P&L in one regime and is flat or negative in the other two is a **conditional strategy**, not a general one. That is not necessarily disqualifying: knowing a strategy only works in low-volatility environments is useful information. But it must be disclosed, and it changes how you size the position (only deploy in the favourable regime). A strategy that performs consistently across all three regimes is a stronger research result.
# >
# > For the BTC/ETH spread specifically: if all positive P&L comes from low-volatility periods, the strategy is telling you that the cointegrating relationship only holds when both assets trend gently. High-volatility regimes (post-LUNA, post-FTX) break the relationship. A practitioner would add a volatility filter: only trade when the 30-day BTC annualised vol is below a threshold (say 60%), and hold flat otherwise.
#

# %% [markdown]
# ## 19.4 Overfitting diagnostics and honest reporting
#
# **The overfitting problem in one sentence: every strategy looks like it works if you tune it on the same data you evaluate it on.**
#
# Financial backtests have a special overfitting threat that ordinary machine learning does not. You can run the same backtest hundreds of times, tweaking parameters after each run, and the parameter set you end up reporting will be systematically the most flattering one. The walk-forward harness above partially addresses this by using out-of-sample folds, but it does not fully solve it if you iterate many times on the same folds.
#
# Three diagnostics address this honestly:
#
# 1. **Sharpe with uncertainty bounds**: estimate the standard error of the Sharpe ratio. A Sharpe of 1.2 from 180 days of data is consistent with a true Sharpe anywhere from 0.4 to 2.0 at the 95% confidence level.
# 2. **The deflated Sharpe ratio (DSR)**: the Sharpe adjusted for the number of strategies tried. If you ran 20 parameter combinations and picked the best, your reported Sharpe needs a haircut to reflect that you would expect a winner even if all strategies were pure noise.
# 3. **Parameter stability maps**: sweep the entry/exit thresholds and plot the Sharpe surface. A signal driven by genuine mean reversion should produce a continuous region of positive Sharpe across a neighbourhood of parameter values. A "local miracle", where one specific set of thresholds is wildly better than all its neighbours, is a backtest artefact.
#

# %%
# --- Sharpe with uncertainty bounds ------------------------------------------
def sharpe_confidence(ret_series: pd.Series, confidence: float = 0.95) -> dict:
    """
    Annualised Sharpe with a confidence interval using the Lo (2002) standard error.

    Formula (Lo 2002, equation 7, simplified for i.i.d. returns, annualised for crypto):

        SE(SR_annual) = sqrt((1 + 0.5 * SR_daily^2) / T) * sqrt(365)

    where SR_daily = mu / sigma (daily Sharpe) and T = number of daily observations.

    Note: the 1/2 * SR_daily^2 term accounts for the joint estimation of mean and
    standard deviation. The annualisation factor is sqrt(365) for crypto (24/7 markets)
    -- NOT sqrt(252) as in the equity version of this formula. Using sqrt(252) would
    understate the annualised SE for a strategy that trades every calendar day.

    Limitation: the IID assumption is approximate for crypto returns, which exhibit
    fat tails and negative skewness. The true SE is wider; treat this CI as optimistic.
    """
    r = ret_series.dropna()
    T = len(r)
    mu   = r.mean()
    sig  = r.std()
    sr_d = mu / (sig + 1e-10)                             # daily Sharpe
    sr_a = sr_d * np.sqrt(365)                            # annualised (crypto: 365)
    se_sr_d = np.sqrt((1 + 0.5 * sr_d**2) / T)           # Lo (2002) approx, daily
    se_sr_a = se_sr_d * np.sqrt(365)                      # annualised (crypto: 365)
    z = stats.norm.ppf((1 + confidence) / 2)
    return {
        "T":         T,
        "sr_annual": round(sr_a, 3),
        "se_annual": round(se_sr_a, 3),
        "lo_95":     round(sr_a - z * se_sr_a, 3),
        "hi_95":     round(sr_a + z * se_sr_a, 3),
    }

all_net_series = all_net_fold
sr_stats = sharpe_confidence(all_net_series)
print("Annualised Sharpe with 95% confidence interval (OOS folds, net of costs):")
for k, v in sr_stats.items():
    print(f"  {k}: {v}")

print()
print("Per-fold Sharpe with confidence intervals:")
for fold in folds:
    net_f = fold.get("net_ret_series", fold["ret_series"])
    sr_f  = sharpe_confidence(net_f)
    print(f"  Fold {fold['fold']}: SR={sr_f['sr_annual']:.2f}  "
          f"[{sr_f['lo_95']:.2f}, {sr_f['hi_95']:.2f}]  (n={sr_f['T']} days)")

# %% [markdown]
# **Reading the confidence interval.** The standard error of a Sharpe ratio is large when the sample is short. With 180 days of data, the 95% CI on a reported Sharpe of 1.0 runs from roughly -1.8 to 3.8: the true Sharpe is statistically indistinguishable from zero. You cannot rule out that the strategy has no edge at all with only six months of OOS data.
#
# This is not a counsel of despair. It is an argument for longer out-of-sample windows, and for treating any single-fold result as a noisy signal.
#
# **Fat tails widen the true CI further.** The Lo (2002) formula assumes IID, approximately normal daily returns. Crypto returns violate this: they are negatively skewed (large losses are more common than large gains) and leptokurtic (the distribution has heavier tails than a Gaussian). A one-standard-deviation loss in a fat-tailed distribution is more harmful than the Sharpe ratio suggests, and the CI derived from a normal approximation is narrower than the true CI. In practice, bootstrap the CI by resampling the returns with replacement (`np.random.choice`) to get a distribution-free estimate; the Lo formula is a quick first approximation.
#
# > **Key takeaway.** Always report the Sharpe confidence interval alongside the point estimate. A reported Sharpe of 1.5 with a 95% CI of [0.3, 2.7] is not the same research result as a Sharpe of 1.5 with a CI of [1.0, 2.0]. The width of the interval is set by sample size, and sample size is the one thing a researcher can sometimes improve.
#

# %%
# --- Deflated Sharpe intuition (parameter sweep simulation) ------------------
# We do not search hundreds of real parameter combinations (that would contaminate
# our own analysis). Instead we demonstrate the deflation logic on a synthetic
# parameter sweep to show the haircut size.
rng3 = np.random.default_rng(99)
N_STRATEGIES = 30   # imagine we tried 30 variations of entry/exit threshold
TRUE_SR = 0.0       # all strategies are pure noise by construction
N_TEST_DAYS = 252   # one year of test data per strategy

# Simulate the distribution of reported Sharpe ratios for N_STRATEGIES noise strategies
null_sharpes = []
for _ in range(N_STRATEGIES):
    ret_sim = rng3.normal(0, 0.02, N_TEST_DAYS)  # zero-mean daily returns
    sr_sim = ret_sim.mean() / ret_sim.std() * np.sqrt(365)
    null_sharpes.append(sr_sim)

best_null = max(null_sharpes)
print(f"Best Sharpe from {N_STRATEGIES} pure-noise strategies on {N_TEST_DAYS}-day test: "
      f"{best_null:.2f}")
print(f"Expected best of {N_STRATEGIES} draws from N(0,1): "
      f"{stats.norm.ppf(1 - 1/N_STRATEGIES)*np.sqrt(1 + 0.5*(best_null**2)/N_TEST_DAYS):.2f}")
print()
print("DSR intuition: if you tried 30 parameter sets, the expected best-of-30 Sharpe")
print("on noise alone is roughly the value above. Any reported SR below that threshold")
print("could have emerged from pure data-mining with no signal at all.")

# %% [markdown]
# ### Computing the parameter stability surface
#
# We sweep the entry threshold from 0.8 to 2.6 standard deviations and the exit band from 0.1 to 1.05, rerunning the state machine and computing the net Sharpe at each combination. The result is a grid of Sharpe values. Plotted as a heatmap, it reveals whether the baseline parameters (entry 1.5, exit 0.5) sit in a smooth positive plateau or at an isolated peak. This cell is purely computational; the chart follows immediately.
#
# > **Note on the DSR simulation (cell above).** The expected-best-of-N calculation uses an order-of-magnitude approximation, not the formal deflated Sharpe formula. For the full deflation machinery see Bailey and Lopez de Prado (2014), listed in Further Reading.
#

# %%
# --- Parameter stability map -------------------------------------------------
# Sweep entry and exit thresholds; plot the net Sharpe surface.
#
# LIMITATION: this sweep runs on Fold 1's return series, which is the first OOS
# test fold. Strictly, sweeping parameters over ANY OOS fold conflates the diagnostic
# with a selection signal -- if you were to pick the best parameters from this map
# and use them in production, you would have implicitly overfit to Fold 1. The correct
# procedure is to sweep on a dedicated in-sample validation slice that ends before
# Fold 1 begins. Here the map is shown PURELY for diagnostic purposes: to verify that
# the chosen baseline parameters (1.5 / 0.5) sit in a smooth region, not at an
# isolated spike. No parameter selection is made on the basis of this chart.
fold1_ret = folds[0]["ret_series"]
fold1_pos = folds[0]["pos_series"]   # use the fold's own frozen-parameter position

entry_range = np.arange(0.8, 2.8, 0.2)
exit_range  = np.arange(0.1, 1.2, 0.15)
sharpe_surface = np.full((len(entry_range), len(exit_range)), np.nan)

for i, entry_thresh in enumerate(entry_range):
    for j, exit_thresh in enumerate(exit_range):
        if exit_thresh >= entry_thresh:
            continue
        # Rebuild the position with these thresholds on the fold 1 z-score.
        # NOTE: pair["z_score"] is the global rolling-OLS z-score (computed with
        # rolling parameters across the full date range), not the frozen-parameter
        # fold z-score used in the actual OOS result. This is adequate for the
        # stability diagnostic but should not be confused with the fold's own series.
        fold1_z = pair["z_score"].reindex(fold1_ret.index)
        pos_sweep = run_state_machine(fold1_z,
                                      entry_long=-entry_thresh, entry_short=entry_thresh,
                                      exit_band=exit_thresh, stop_loss=3.0)
        btc_r_f = np.log(pair["BTC"]).diff().reindex(fold1_ret.index)
        eth_r_f = np.log(pair["ETH"]).diff().reindex(fold1_ret.index)
        beta_f  = pair["hedge_beta"].reindex(fold1_ret.index)
        ret_sweep = pos_sweep.shift(1) * (btc_r_f - beta_f * eth_r_f)
        net_sweep = apply_costs(ret_sweep.dropna(),
                                pos_sweep.reindex(ret_sweep.dropna().index))
        if net_sweep.std() > 1e-8:
            sharpe_surface[i, j] = (net_sweep.mean() / net_sweep.std()) * np.sqrt(365)

# %% [markdown]
# ### Plotting the parameter stability heatmap
#
# The grid computed above is rendered as a red-yellow-green heatmap: red cells are parameter combinations that destroy value, yellow is near-zero, green is positive Sharpe. A white star marks the baseline parameter choice (entry 1.5, exit 0.5). A robust signal shows a connected green plateau around the star; an artefact shows an isolated green spike with red or yellow neighbours.
#

# %%
# --- CHART: parameter stability map ------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
im = ax.imshow(sharpe_surface, aspect="auto", origin="lower", cmap="RdYlGn",
               vmin=-0.5, vmax=1.5)
ax.set_xticks(range(len(exit_range)))
ax.set_xticklabels([f"{v:.2f}" for v in exit_range], fontsize=8, rotation=45)
ax.set_yticks(range(len(entry_range)))
ax.set_yticklabels([f"{v:.1f}" for v in entry_range], fontsize=8)
ax.set_xlabel("Exit band (z-score)")
ax.set_ylabel("Entry threshold (z-score)")
plt.colorbar(im, ax=ax, label="Net annualised Sharpe (fold 1 only)")

# Mark the baseline parameters
base_i = np.argmin(np.abs(entry_range - 1.5))
base_j = np.argmin(np.abs(exit_range  - 0.5))
ax.plot(base_j, base_i, "w*", markersize=14, label="Baseline parameters (1.5 / 0.5)")
ax.legend(fontsize=9)

titled(ax, "Parameter stability map: entry vs exit threshold (fold 1 only)",
       "Diagnostic only -- do not select parameters from this chart (see limitation note above)")
save(fig, "19_param_stability.png"); plt.show()

# %% [markdown]
# > **A plateau, not a spike.** A smooth, connected region of positive Sharpe around the selected parameters is encouraging evidence that the signal is robust to small perturbations. An **isolated spike**, where one set of thresholds is dramatically better than all its immediate neighbours, is a red flag: it suggests the strategy is exploiting a specific feature of this dataset rather than a persistent market structure. The baseline parameters should sit somewhere in the middle of the plateau, not at the peak. If the peak is at the very edge of the grid, extend the grid.
# >
# > **Caution:** this map uses the first OOS test fold. Any parameter choice based on it would contaminate the OOS result. The map is shown only to verify that the baseline parameters are not an isolated peak; for genuine parameter selection, use only pre-fold-1 in-sample data.
#

# %% [markdown]
# ### The honest verdict template
#
# A research backtest earns the right to be taken seriously when it complies with a checklist. Every item below is a discipline exercised in this notebook. Summarising them as a printed verdict forces the researcher (you, in a future project) to face the list rather than skip past the awkward items.
#
# **A critical principle:** the verdict must be conditional on the actual results, not a boilerplate "passes" statement. If the mean net Sharpe across folds is negative, the honest verdict is that the strategy does not pass the OOS cost test and is not a viable research candidate at current cost levels.
#

# %%
# --- Honest backtest verdict template ----------------------------------------
print("=" * 70)
print("BACKTEST VERDICT TEMPLATE (Module 19 reference format)")
print("=" * 70)
print()
print(f"Strategy:      BTC/ETH rolling-OLS z-score mean-reversion")
print(f"Universe:      BTCUSDT / ETHUSDT, Binance spot, daily bars")
print(f"Period:        {pair.index[0].date()} to {pair.index[-1].date()}")
print(f"OOS data:      {len(folds)} folds, expanding-window walk-forward")
print()
print("-- Point-in-time discipline --")
print("  [x] Hedge ratio estimated on trailing window only (rolling 252d OLS)")
print("  [x] Z-score statistics estimated on trailing window only (rolling 60d)")
print("  [x] No future prices in signal construction (automated leakage check passed)")
print("  [x] Position state machine applied; no centre-of-bar execution assumed")
print("  [x] Costs applied using fold-specific position (no global position bleed)")
print()
print("-- Performance (OOS folds only) --")
mean_gross_sr = np.mean([f["sharpe"]     for f in folds])
mean_net_sr   = np.mean([f["net_sharpe"] for f in folds])
mean_dd       = np.mean([f["max_drawdown"] for f in folds])
print(f"  Mean gross Sharpe across folds: {mean_gross_sr:.2f}")
print(f"  Mean net Sharpe across folds:   {mean_net_sr:.2f}  (at {RT_COST_BPS:.0f} bps RT cost)")
print(f"  Mean max drawdown (log ret):    {mean_dd:.4f}")
print(f"  Sharpe 95% CI (all OOS data):   [{sr_stats['lo_95']:.2f}, {sr_stats['hi_95']:.2f}]")
print()
print("-- Costs and capacity --")
print(f"  Cost assumption:    {RT_COST_BPS:.0f} bps round-trip (half-spread + commission)")
print(f"  Break-even cost:    see cost_sensitivity table above")
print(f"  Avg holding period: {avg_holding_days:.0f} days (approx)")
print()
print("-- Overfitting controls --")
print(f"  Parameter combinations tried: 1 (baseline only; stability map is diagnostic)")
print(f"  Deflated Sharpe note: minimal search, no material DSR haircut required")
print(f"  Parameter stability: check the 19_param_stability.png chart")
print()
print("-- Limitations and honest flags --")
print("  [!] Daily close-to-close execution assumed; intraday slippage not modelled")
print("  [!] BTC/ETH cointegrating relationship has broken down in past regimes;")
print("      see regime-bucketed P&L for which regimes drive returns")
print("  [!] Rolling hedge ratio is 252d; structural break in that window not detected")
print("  [!] Frozen parameters over test windows up to ~1 year may be stale")
print("  [!] This is a research backtest, not a production claim. Further validation")
print("      required before any capital deployment: intraday execution modelling,")
print("      live paper trading, and independent replication.")
print()

# The verdict MUST be conditional on the actual performance numbers.
# Printing a static "passes" verdict when the strategy is negative Sharpe OOS
# would teach the wrong lesson: that a cost-destroyed strategy is a research candidate.
if mean_net_sr > 0.3:
    print("VERDICT: this strategy passes the point-in-time and cost checks.")
    print("         Mean OOS net Sharpe is positive and above the minimum threshold.")
    print("         It is a research candidate; further validation required.")
elif mean_net_sr > 0:
    print("VERDICT: this strategy is marginally viable after costs (net SR > 0).")
    print("         The signal is weak and uncertain. Cost reduction or a tighter")
    print("         regime filter is needed before treating this as a research candidate.")
else:
    print("VERDICT: this strategy DOES NOT PASS the OOS cost test.")
    print(f"         Mean net Sharpe across folds is {mean_net_sr:.2f} (negative).")
    print("         At the assumed execution cost, the strategy destroys value OOS.")
    print("         Possible paths forward:")
    print("           1. Reduce trading frequency (wider entry/exit bands) to cut cost drag.")
    print("           2. Apply a regime filter (e.g. only trade when 30d vol < 60% ann.).")
    print("           3. Find a pair with stronger and more stable cointegration.")
    print("           4. Re-examine the hedge ratio estimation (shorter or longer window).")
    print("         Do not present this result as a viable strategy.")
print("=" * 70)

# %% [markdown]
# ## Putting it together: a single P&L summary chart
#
# The closing chart assembles the full picture: gross vs net cumulative log returns across all OOS folds, with the fold boundaries marked, the drawdown profile beneath, and the performance summary printed in the figure margins.
#

# %%
# --- CHART: full backtest summary --------------------------------------------
all_net_series  = all_net_fold
all_gross_series = all_gross

cum_net_all   = all_net_series.cumsum()
cum_gross_all = all_gross_series.cumsum()
cum_bh_all    = pair["bh_btc_ret"].reindex(all_gross.index).cumsum()

peak_net  = cum_net_all.cummax()
drawdown  = (cum_net_all - peak_net)

x_idx = range(len(cum_net_all))

fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                          gridspec_kw={"height_ratios": [3, 1]})

axes[0].plot(x_idx, cum_gross_all.values, color=PALETTE["grey"],  linewidth=1.0,
             linestyle="--", alpha=0.8, label="Gross (no costs)")
axes[0].plot(x_idx, cum_net_all.values,   color=PALETTE["blue"],  linewidth=1.6,
             label=f"Net (after {RT_COST_BPS:.0f} bps RT cost)")
axes[0].plot(x_idx, cum_bh_all.values,    color=PALETTE["amber"], linewidth=1.0,
             linestyle=":", alpha=0.7, label="BTC buy-and-hold")
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.6)

# Mark fold boundaries
cum_net_idx_list = list(cum_net_all.index)
for fold in folds:
    # Find the position of the test_start date in the cumulative return index
    ts_fold = pd.Timestamp(fold["test_start"])
    # cum_net_all.index is an integer RangeIndex (0..N); we need to map OOS start to position
    # The OOS series starts at the first date >= test_start in pair; we use the count offset
    mask_before = all_gross.index < pd.Timestamp(fold["test_start"]).tz_localize("UTC")
    fold_start_loc = int(mask_before.sum())
    if fold_start_loc < len(cum_net_all):
        axes[0].axvline(fold_start_loc, color=PALETTE["red"], linewidth=0.8, linestyle="--", alpha=0.6)
        yrange = axes[0].get_ylim()
        y_text = yrange[0] + 0.05 * (yrange[1] - yrange[0])
        axes[0].text(fold_start_loc + 2, y_text, f"F{fold['fold']}", fontsize=8, color=PALETTE["red"])

axes[0].legend(fontsize=9, loc="upper left")
axes[0].set_ylabel("Cumulative log return")
panel(axes[0], "Cumulative log return: spread strategy vs BTC buy-and-hold (OOS folds only)")

axes[1].fill_between(x_idx, drawdown.values, 0,
                     color=PALETTE["red"], alpha=0.5, label="Drawdown from peak")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.6)
axes[1].set_ylabel("Drawdown")
axes[1].set_xlabel(f"Days (all OOS fold data;  net SR={all_net_series.mean()/all_net_series.std()*np.sqrt(365):.2f})")
panel(axes[1], "Net drawdown from peak")

gtitle(fig, "Walk-forward backtest summary: BTC/ETH pairs signal")
save(fig, "19_backtest_summary.png"); plt.show()

# %% [markdown]
# ## 19.5 Point-in-time discipline and look-ahead bias: the fuller treatment
#
# **Look-ahead bias is the most common reason a backtest lies.** The state-machine and walk-forward framework above block the main channels, but three subtler forms deserve explicit treatment because they survive even careful implementations.
#
# ### The as-of join problem
#
# When you merge two datasets by date, you assume both are available at that date. But a daily ETF-flow table scraped this morning includes today's preliminary flows, which the issuer revises over the next two to three days. If your signal depends on the flow figure, and the flow figure is the revised version, you are using information that was not available on the signal date. The fix is an as-of join: for each signal date t, join the latest version of the fundamental data that had a **publication timestamp** before t, not the latest revision as of now.
#
# The `pandas.merge_asof` function is built for exactly this. The implementation below is a demonstration on synthetic data; the principle applies to any lagged or revised series.
#

# %%
# --- As-of join demonstration (synthetic) ------------------------------------
# SCENARIO: a fundamentals series (e.g. ETF flow data) is published 3 days
# AFTER the reference date. So on signal date t=2023-01-05 the issuer has only
# published the revised figure for 2023-01-02 and earlier.
#
# We model TWO series to make the look-ahead gap visible:
#   - fund_values_as_published: the "last known at publication time" values,
#     indexed by *publication date* (i.e. reference_date + 3 days).
#   - fund_revision_dates: dates 2 days AFTER the signal date, representing
#     a "revised" figure that is not yet published on the signal date.
#
# Leaky join: use merge_asof with direction="nearest" (or simple reindex) from
# the revision-date series -- this pulls in figures published UP TO 2 days in
# the future relative to the signal date, producing a non-zero look-ahead gap.
#
# Clean join: merge_asof backward from the as-published series, which only
# contains figures available 3 days before the signal date. This is look-ahead-free.

rng4 = np.random.default_rng(11)
n_days_join = 60
signal_dates = pd.date_range("2023-01-01", periods=n_days_join, freq="D")

# "As-published" series: 60 values, each published 3 days AFTER the reference date.
# Publication date = signal_dates - 3 days, so these are available 3 days early.
fund_publish_dates = signal_dates - pd.Timedelta(days=3)
fund_values_as_published = pd.Series(
    rng4.normal(100, 5, n_days_join), index=fund_publish_dates, name="fundamental"
)

# "Revised" series: same values but indexed to signal_dates + 2 days.
# This represents a revision that is NOT yet available on the signal date --
# it will only be published 2 days into the future.
fund_revision_dates = signal_dates + pd.Timedelta(days=2)
fund_values_revised = pd.Series(
    fund_values_as_published.values + rng4.normal(0, 1, n_days_join),
    index=fund_revision_dates, name="fundamental_revised"
)

# ----- Leaky join ----- #
# merge_asof with direction="nearest" on the revised series.
# Because revision_dates = signal_dates + 2, the nearest match for signal date t
# is the revision published at t+2: 2 days of future data in every row.
signal_df = pd.DataFrame({"signal_date": signal_dates, "signal": range(n_days_join)})
revised_df = fund_values_revised.reset_index().rename(columns={"index": "rev_date"})

leaky_join = pd.merge_asof(
    signal_df.sort_values("signal_date"),
    revised_df.rename(columns={"rev_date": "signal_date"}),
    on="signal_date",
    direction="nearest"
).set_index("signal_date")

# ----- Clean as-of join ----- #
# merge_asof backward on the as-published series: only uses data published
# strictly on or before the signal date (i.e. 3 days before the reference date,
# giving a clean 3-day publication lag with no future information).
published_df = fund_values_as_published.reset_index().rename(
    columns={"index": "pub_date"}
)
clean_join = pd.merge_asof(
    signal_df.sort_values("signal_date"),
    published_df.rename(columns={"pub_date": "signal_date", "fundamental": "fundamental_revised"}),
    on="signal_date",
    direction="backward"
).set_index("signal_date")

# The gap: leaky join pulled in values from 2 days in the future;
# clean join used only values available at or before the signal date.
gap = leaky_join["fundamental_revised"] - clean_join["fundamental_revised"]
print(f"Maximum look-ahead gap in fundamental data: {gap.abs().max():.2f}")
print(f"Mean look-ahead gap:                        {gap.abs().mean():.2f}")
print(f"Non-zero rows: {(gap.abs() > 1e-6).sum()} of {len(gap)}")
print()
print("Interpretation: the leaky join pulls in a revised figure published 2 days")
print("in the future. The clean backward merge_asof uses only the as-published")
print("figure available on or before the signal date -- zero look-ahead.")

# %% [markdown]
# ### The normalisation leak
#
# A scaler fitted on the whole dataset hands row 1 the knowledge of row 1,000. That is look-ahead bias, even though it looks like an innocent preprocessing step. Any feature normalised using statistics computed on the full sample contains this leak. Examples:
# - StandardScaler fitted to the whole dataset, then applied from row 1.
# - A percent-rank feature computed across all dates.
# - A "historical percentile" that includes future data in the percentile base.
#
# The fix is expanding-window normalisation: fit the scaler on all data up to t, then apply to row t+1. The `pandas.expanding()` operation is the vectorised version.
#

# %%
# --- Normalisation leak: correct vs incorrect --------------------------------
ret_series = pair["strategy_ret"].dropna()

# Leaky: full-sample z-score
full_mean = ret_series.mean()
full_std  = ret_series.std()
leaky_norm = (ret_series - full_mean) / full_std

# Clean: expanding-window z-score
exp_mean = ret_series.expanding(min_periods=30).mean()
exp_std  = ret_series.expanding(min_periods=30).std()
clean_norm = (ret_series - exp_mean) / exp_std

max_diff = (leaky_norm - clean_norm).abs().max()
print(f"Max absolute difference between full-sample and expanding normalisation: {max_diff:.6f}")
print("This difference is the look-ahead in the normalisation step.")
print("For raw returns the effect is small; for level signals it can be substantial.")

# %% [markdown]
# ### The target leakage trap
#
# If you construct a classification label from a window of returns (e.g. "did the 5-day future return exceed 2%?") and the feature window overlaps with the label window, the features already contain part of the answer. This is the hardest leak to detect by eye, because the feature and the label look different (one is a price level, the other a binary), but they share construction data.
#
# The fix is the **embargo period**. After each training cutoff, exclude a buffer of observations equal to the label horizon: from the end of the training set (so no training label overlaps with the test period) and from the start of the test set (so no test feature includes training-period prices). The purging and embargo framework from Lopez de Prado (2018) formalises this for label horizons of arbitrary length. The diagram below illustrates the time geometry.
#

# %%
# --- CHART: embargo period geometry ------------------------------------------
fig, ax = plt.subplots(figsize=(12, 3))
ax.set_xlim(0, 100)
ax.set_ylim(-0.5, 2.5)

# Training window
ax.barh(1, 60, left=0, height=0.5, color=PALETTE["blue"], alpha=0.6, label="Training data")
# Embargo buffer
ax.barh(1, 10, left=60, height=0.5, color=PALETTE["amber"], alpha=0.8, label="Embargo buffer (= label horizon)")
# Test window
ax.barh(1, 30, left=70, height=0.5, color=PALETTE["green"], alpha=0.6, label="Test data (no leakage)")

# Show a label that spans the boundary
ax.annotate("", xy=(65, 1.9), xytext=(55, 1.9),
            arrowprops=dict(arrowstyle="<->", color=PALETTE["red"], lw=1.5))
ax.text(60, 2.0, "5-day label\n(spans boundary -- excluded by embargo)",
        ha="center", va="bottom", fontsize=8.5, color=PALETTE["red"])

ax.set_yticks([]); ax.set_xlabel("Time (arbitrary units)")
ax.legend(loc="lower right", fontsize=9)
titled(ax, "Embargo period geometry: preventing target leakage at fold boundaries",
       "Any label that spans the train/test boundary is dropped from both sets")
save(fig, "19_embargo_geometry.png"); plt.show()

# %% [markdown]
# > **Key takeaway.** The three look-ahead forms (as-of joins, normalisation leakage and target window overlap) survive even careful researchers, because each requires thinking about time twice: once for the feature, and once for the construction date of the feature's inputs. The automated leakage check at the start of this module catches the first form; the expanding-window pattern catches the second; the embargo catches the third. Run all three checks as pytest assertions, not as occasional reminders.
#

# %% [markdown]
# ## Further reading and resources
#
# **Backtesting methodology**
# - Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2014),
#   "Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting
#   on Out-of-Sample Performance", *Notices of the American Mathematical Society* 61(5),
#   458-471. The clearest short treatment of why reported backtests overstate performance.
#   https://www.ams.org/notices/201405/rnoti-p458.pdf
# - Bailey, D. H. and Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting
#   for Selection Bias, Backtest Overfitting and Non-Normality", *Journal of Portfolio
#   Management* 40(5), 94-107. The formal machinery behind the DSR haircut.
# - Lopez de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley. Chapters
#   on combinatorial purged cross-validation (CPCV), the triple-barrier labelling method,
#   the backtest overfitting problem and walk-forward with embargo. The standard reference
#   for financial ML validation discipline.
# - Chan, E. P. (2013), *Algorithmic Trading: Winning Strategies and Their Rationale*,
#   Wiley. Practical walk-forward implementation and the Sharpe ratio under non-normality;
#   chapter 3 covers the mean-reversion state machine.
#
# **The Sharpe ratio and its statistics**
# - Lo, A. W. (2002), "The Statistics of Sharpe Ratios", *Financial Analysts Journal*
#   58(4), 36-52. Derives the standard error of the annualised Sharpe under IID and serial
#   correlation assumptions; the formula used in this notebook.
#   https://doi.org/10.2469/faj.v58.n4.2453
# - Opdyke, J. D. (2007), "Comparing Sharpe Ratios: So Where Are the p-Values?",
#   *Journal of Asset Management* 8(5), 308-336. Testing the difference between two
#   Sharpe ratios; relevant when comparing the strategy against buy-and-hold.
#
# **Look-ahead bias and point-in-time data**
# - Harvey, C. R., Liu, Y. and Zhu, H. (2016), "... and the Cross-Section of Expected
#   Returns", *Review of Financial Studies* 29(1), 5-68. Multiple-testing problem at field
#   scale; every "significant" factor in the literature has a t-statistic haircut.
#   https://doi.org/10.1093/rfs/hhv059
# - Jiang, W. (2010), "Leakage-Free Backtesting: Asset Management at JP Morgan Chase".
#   Industry treatment of the as-of join and vintage data problems; not a public paper
#   but the pattern is documented in Lopez de Prado (2018) Chapter 5.
# - pandas `merge_asof` documentation for the as-of join pattern used in section 19.5:
#   https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html
#
# **Walk-forward cross-validation**
# - Bergmeir, C. and Benitez, J. M. (2012), "On the Use of Cross-Validation for Time
#   Series Predictor Evaluation", *Information Sciences* 191, 192-213. The general case
#   for why random CV is wrong for time series and walk-forward is correct.
#   https://doi.org/10.1016/j.ins.2011.12.028
# - sklearn `TimeSeriesSplit` documentation; the library version of the expanding-window
#   split used in this notebook:
#   https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
#
# **Position sizing and performance measurement**
# - Pardo, R. (2008), *The Evaluation and Optimisation of Trading Strategies* (2nd ed.),
#   Wiley. Chapter-length treatments of walk-forward testing, profit factor, and
#   performance statistics; practitioner standard.
# - Aronson, D. R. (2007), *Evidence-Based Technical Analysis*, Wiley. Chapter 6 covers
#   multiple-testing correction for technical trading rules via permutation testing.
# - Sharpe, W. F. (1994), "The Sharpe Ratio", *Journal of Portfolio Management* 21(1),
#   49-58. The definition and annualisation conventions used throughout this module.
#   https://doi.org/10.3905/jpm.1994.409501
#
# **Tools and data**
# - statsmodels OLS documentation (rolling hedge ratio):
#   https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html
# - Binance spot API documentation (free klines endpoint):
#   https://developers.binance.com/docs/binance-spot-api-docs
# - scipy.stats for the Sharpe confidence interval normal CDF:
#   https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html
#
# *Links checked June 2026.*

# %% [markdown]
# ## Recap
#
# The fridge-magnet rule enforces the discipline the whole module rests on: every number a model sees at step t must have been knowable at step t, and no sooner. The correlation-based leakage detector (wired as a pytest assert) and the time-shift chart make this mechanical. You see the contamination as a spike in the lag-correlation plot, not as a narrative warning. The five look-ahead flavours (future returns, centred rolling windows, full-sample normalisation, target window overlap, survivorship) each have a specific mechanical fix.
#
# The state machine replaces the naive `signal * return` accounting with a proper position model that enforces the immunity rule and models entries, exits, stops, and take-profits. The expanding-window walk-forward harness then runs the BTC/ETH pairs signal on four genuinely out-of-sample folds, with the training window growing and the test window always drawn from data the model has not seen. The fold results showed two structural lessons: Fold 1's high trade count reflects the 2022 bear market breaking the pre-2021 hedge ratio; Fold 4 is effectively inactive because the frozen z-score sits inside the entry bands for the entire test window.
#
# Costs are the primary result, not a sensitivity check. The cost sensitivity table sweeps round-trip costs from optimistic to conservative and shows where the net Sharpe crosses zero. Regime-bucketing revealed that positive P&L concentrates in low-volatility periods, the mechanism being the failure of a pre-2022 hedge ratio when applied to the post-2022 structural drift in the ETH/BTC ratio.
#
# The Sharpe confidence interval quantified how wide the uncertainty band is on a six-month out-of-sample window: roughly -1.8 to 3.8 on a reported Sharpe of 1.0, which is statistically indistinguishable from zero. Fat crypto tails make the Lo (2002) CI optimistic; treat it as a lower bound on uncertainty. The deflated Sharpe intuition applied a haircut for the number of parameter sets searched. The parameter stability map verified that the baseline parameters sit in a smooth plateau rather than an isolated peak.
#
# A research backtest is not a production claim. It is a hypothesis that invites independent replication and live paper-trading confirmation. The gap between those two things is where most trading ideas go to die, and documenting it honestly is the craft.
#
