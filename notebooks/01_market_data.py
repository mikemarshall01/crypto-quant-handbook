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
# # Module 1: Market data, returns and realised volatility
#
# **The toolkit every later module assumes.** Before you can do anything clever with market data, you need the basics done *correctly*: what a price bar contains, how to turn prices into returns, why log returns are the natural unit, how fat the tails of real returns are, how to measure volatility honestly, and how rolling statistics turn one number into a story over time.
#
# None of this is advanced. But these are the steps people get subtly wrong, and a subtle error here contaminates everything downstream. So each section keeps the same rhythm: the key point first, then an everyday intuition with no markets in it, then a synthetic example that isolates the concept, then the real crypto data, then what to infer. Short **Key takeaway** callouts mark the lines worth remembering; **What to look for** callouts name the figures and thresholds that matter.
#
# **What we will cover**
# 1. OHLCV: the anatomy of a bar
# 2. From prices to returns: why returns at all
# 3. Simple vs log returns (and why log wins)
# 4. The shape of returns: fat tails
# 5. Volatility, the square root of time, and the annualisation convention
# 6. Rolling statistics: windows, lag and regime change
# 7. Drawdown: the honest measure of pain
# 8. The headline chart
#
# A **Further reading and resources** section at the end collects the papers, books and documentation behind every technique used here.
#
# > **Data:** the gold layer built in Module 0 (free Binance daily klines, no key). If you have not run Module 0, that is fine: this notebook rebuilds the gold layer on demand. Nothing here is investment advice.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats as scipy_stats
from statsmodels.graphics.tsaplots import plot_acf

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src import pipeline as pl
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
def save(fig, name): fig.savefig(ASSETS / name); return fig

# Title helpers for multi-panel grids.
# House rule: titled() is for full-width single charts; small subplots get ONE
# short title each, shared context goes in the figure suptitle.
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ## 1. OHLCV: the anatomy of a bar
#
# **A bar compresses one day of trading into five numbers** -- open, high, low, close, volume. The high and low are the day's maximum and minimum price; the volume is how much actually traded.
#
# That compression is both the point and the price you pay. Bars make years of data comparable and cheap to store. But everything that happened *between* the five numbers is gone: the order of events inside the day, how long the price sat at the high, whether volume arrived in one burst or steadily. Later handbook modules on microstructure recover some of that from finer data. For daily research the bar is the standard unit, and the **close** is its anchor: it is the one price at which the day is definitively summarised, and the price from which returns are conventionally computed.
#
# Before any real data, here is the anatomy on a small synthetic series, drawn the way every trading screen draws it. This is a candlestick: the thin wick spans low to high, the thick body spans open to close (filled green when the close is above the open, red when below).

# %%
# --- SYNTHETIC: the anatomy of a candlestick bar ------------------------------
# Illustrative toy data: five hand-made OHLC bars, built to be internally coherent.
# The final bar is set by hand with well-separated prices so its anatomy is legible.
rng = np.random.default_rng(3)
o = 100 + np.cumsum(rng.normal(0, 1.5, 5))
c = o + rng.normal(0, 1.8, 5)
h = np.maximum(o, c) + np.abs(rng.normal(0, 0.9, 5))
l = np.minimum(o, c) - np.abs(rng.normal(0, 0.9, 5))
toy = pd.DataFrame({"open": o, "high": h, "low": l, "close": c})
toy.loc[4, ["open", "high", "low", "close"]] = [97.5, 103.0, 94.0, 101.0]

def draw_candles(ax, df, width=0.5):
    """Draw simple candlesticks: wick = low..high, body = open..close."""
    for i, row in df.reset_index(drop=True).iterrows():
        up = row["close"] >= row["open"]
        colour = PALETTE["green"] if up else PALETTE["red"]
        ax.vlines(i, row["low"], row["high"], color=colour, linewidth=1.3)
        body_lo, body_hi = sorted([row["open"], row["close"]])
        ax.add_patch(plt.Rectangle((i - width / 2, body_lo), width,
                                   max(body_hi - body_lo, 1e-9),
                                   facecolor=colour, edgecolor=colour))

fig, ax = plt.subplots()
draw_candles(ax, toy)
k = 4   # annotate the hand-set bar's anatomy, labels in the clear space to its right
for label, y in [("high: top of the wick", toy.loc[k, "high"]),
                 ("close: top of the body (green = closed up)", toy.loc[k, "close"]),
                 ("open: bottom of the body", toy.loc[k, "open"]),
                 ("low: bottom of the wick", toy.loc[k, "low"])]:
    ax.annotate(label, xy=(k + 0.3, y), xytext=(k + 1.0, y),
                fontsize=10, color=PALETTE["ink"], va="center",
                arrowprops=dict(arrowstyle="->", lw=1.0, color=PALETTE["grey"]))
ax.set_xlim(-0.8, 9.5); ax.set_xlabel("Bar"); ax.set_ylabel("Price")
titled(ax, "The anatomy of an OHLC bar (synthetic data)",
       "Wick spans low to high; body spans open to close; green close-up, red close-down")
save(fig, "01_bar_anatomy.png"); plt.show()

# %% [markdown]
# Each bar's wick contains its body by construction: the high is the highest of the four prices, the low the lowest. That containment is not a convention but a logical necessity, which is exactly what makes it a free data-quality check (Module 2 weaponises it).
#
# Now the real thing, from the gold layer Module 0 built. Calling the pipeline is idempotent, so it is safe whether or not you ran Module 0 first: it builds the layer if missing and does nothing expensive if it already exists.

# %%
# --- Load the gold layer for our headline asset ------------------------------
SYMBOL = "BTCUSDT"
gold = pl.run_pipeline(SYMBOL, interval="1d", start="2021-01-01")
print(f"{gold.shape[0]} daily bars, {gold.index.min().date()} -> {gold.index.max().date()}")
gold.tail(3)

# %% [markdown]
# One row per calendar day (crypto trades every day, weekends included -- a fact that returns in section 5). The `close` and `volume` come straight from the exchange; the `log_return` and `rv_30` columns were derived by Module 0. We will rebuild the derived columns by hand below, because the point of this module is to *understand* them, not just consume them.

# %%
# --- REAL: BTC price and volume -- completing the OHLCV anatomy lesson -------
# Volume (how many BTC traded each day) is the fifth element of the bar.
# Plotting it alongside price shows two things:
#   1. the bar really is five numbers for a whole day's activity, and
#   2. volume spikes often accompany large price moves (explored in later modules).
px = gold["close"]
vol = gold["volume"]

fig, (ax_p, ax_v) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                  gridspec_kw={"height_ratios": [2, 1]})
ax_p.plot(px.index, px.values, color=PALETTE["blue"], linewidth=1.2)
ax_p.set_ylabel("Close (USD)")
panel(ax_p, f"{SYMBOL[:-4]} close price")

ax_v.bar(vol.index, vol.values, width=1.0, color=PALETTE["teal"],
         alpha=0.7, linewidth=0)
ax_v.set_ylabel("Volume (BTC)")
ax_v.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}k"))
panel(ax_v, "Daily volume: the fifth number in the bar")

gtitle(fig, f"OHLCV in practice -- {SYMBOL[:-4]} daily bars")
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "01_ohlcv_price_volume.png"); plt.show()

# %% [markdown]
# > **Key takeaway.** A bar is five numbers standing in for thousands of trades. Know what it keeps (the range, the endpoints, the activity) and what it discards (everything about sequence), and anchor daily analysis on the close.

# %% [markdown]
# ## 2. From prices to returns: why returns at all
#
# **Prices are not comparable; changes in prices are not comparable; *proportional* changes are.** A £2 rise means everything for a £10 share and nothing for a £1,000 one. The same problem appears across time for a single asset: a $500 daily move in BTC was enormous when BTC traded at $5,000 and is routine at $100,000. Any analysis done on raw prices quietly weights the expensive eras and the expensive assets more heavily.
#
# Returns fix this by measuring change *relative to the level*. Everything becomes a percentage, on one scale, comparable across assets and across decades.
#
# There is a deeper statistical reason too, which Module 3 makes rigorous: prices **wander without a stable average** -- they are *non-stationary* -- while returns hover around a stable level. A non-stationary series has a rolling mean that keeps drifting; a stationary one has a rolling mean that stays flat. Almost every statistical tool (means, standard deviations, correlations, regressions) behaves sensibly on stationary data and misbehaves on non-stationary data. The chart below makes the difference *visible* before Module 3 introduces the ADF test.

# %%
# --- CONCEPT CHART: stationarity -- rolling mean of prices (drifts) vs returns (flat) ---
# We compute 90-day rolling means of both the price level and the log return.
# If prices are non-stationary the rolling mean wanders; if returns are stationary
# the rolling mean stays near zero regardless of where we are in the price cycle.
log_ret = np.log(px).diff().dropna()
W = 90
price_roll_mean = px.rolling(W).mean().dropna()
ret_roll_mean   = log_ret.rolling(W).mean().dropna()
common_idx = price_roll_mean.index.intersection(ret_roll_mean.index)

fig, (ax_pr, ax_rr) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax_pr.plot(px.loc[common_idx], color=PALETTE["blue"], linewidth=1.1, alpha=0.4,
           label="price level")
ax_pr.plot(price_roll_mean.loc[common_idx], color=PALETTE["amber"], linewidth=1.8,
           label=f"{W}-day rolling mean")
ax_pr.set_ylabel("Price (USD)")
ax_pr.legend()
panel(ax_pr, "Price: non-stationary -- the rolling mean never settles")

ax_rr.bar(log_ret.loc[common_idx].index, log_ret.loc[common_idx].values,
          width=1.0, color=PALETTE["grey"], alpha=0.5, linewidth=0)
ax_rr.plot(ret_roll_mean.loc[common_idx], color=PALETTE["red"], linewidth=1.8,
           label=f"{W}-day rolling mean")
ax_rr.axhline(0, color=PALETTE["ink"], linewidth=0.8)
ax_rr.set_ylabel("Log return")
ax_rr.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax_rr.legend()
panel(ax_rr, "Log return: stationary -- the rolling mean stays near zero")

gtitle(fig, "Why returns, not prices? Stationarity -- the rolling mean test")
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "01_stationarity.png"); plt.show()

# %% [markdown]
# In the upper panel the rolling mean drifts: it sat at a completely different level in 2021 than in 2023, and it will be somewhere else again in 2025. It has no anchor. In the lower panel the rolling mean of log returns hugs zero throughout the entire sample, whether the price is high or low, rising or falling. That stability is what "stationary" means, and it is why almost every statistical technique in this handbook is applied to returns rather than to prices.
#
# > **Key takeaway.** Convert to returns first, analyse second. Statistics computed directly on prices are the most common beginner error in quantitative finance. The rolling-mean chart above is the visual version of the ADF unit-root test that Module 3 will make rigorous.

# %% [markdown]
# ## 3. Simple vs log returns
#
# **There are two ways to write down a return, and the difference matters more than it first appears.**
#
# **Why simple returns mislead: the asymmetry trap.** Suppose your portfolio loses 50% one year and gains 50% the next. "Minus 50 plus 50, so I am flat"? No. £100 falls to £50, then rises 50% *of £50* to £75. You are down a quarter, yet the two simple returns average to zero. Simple returns do not add over time; they compound. Our instinct to add them is wrong exactly when moves are large.
#
# ### Simple return
#
# $$r_t = \frac{P_t}{P_{t-1}} - 1$$
#
# | Symbol | Meaning |
# |--------|----------|
# | $r_t$ | simple (arithmetic) return at time $t$ |
# | $P_t$ | closing price at time $t$ |
# | $P_{t-1}$ | closing price at the previous time step |
#
# Intuitive: "the price rose 4%."
#
# ### Log (continuous compound) return
#
# $$r_t^{\log} = \ln\!\left(\frac{P_t}{P_{t-1}}\right) = \ln P_t - \ln P_{t-1}$$
#
# | Symbol | Meaning |
# |--------|----------|
# | $r_t^{\log}$ | log return at time $t$ |
# | $\ln(\cdot)$ | natural logarithm |
# | $P_t, P_{t-1}$ | prices at consecutive time steps |
#
# Less intuitive, but the natural unit for quantitative work.
#
# Log returns repair both defects at once:
#
# 1. **Additivity.** The log return over a week is the *sum* of the daily log returns, because $\ln(P_5/P_0) = \ln(P_1/P_0) + \ln(P_2/P_1) + \cdots$ telescopes. Sums are what statistics is built on: means, standard deviations and central-limit arguments all assume you can add observations.
# 2. **Symmetry.** In log space, the same move in opposite directions exactly cancels. A $-50\%$ simple loss ($\ln(0.5) \approx -0.693$) is only fully undone by a $+100\%$ gain -- a doubling ($\ln(2) \approx +0.693$) -- not by a mere $+50\%$. That asymmetry, invisible to arithmetic instinct, is precisely the trap.
#
# ### When do the two conventions agree?
#
# For small moves, $\ln(1 + r) \approx r$ (the first-order Taylor expansion), so the two conventions agree to the fourth decimal place when $|r|$ is small. The divergence grows with $|r|$. That is precisely why it matters in crypto, where double-digit daily moves are part of the historical record.

# %%
# --- SYNTHETIC: where log and simple returns agree, and where they part ------
# We plot ln(1+r) against the identity line r to see the divergence directly.
r = np.linspace(-0.6, 1.0, 400)
fig, ax = plt.subplots()
ax.plot(r, r, color=PALETTE["grey"], linestyle="--", linewidth=1.2,
        label="simple return (identity)")
ax.plot(r, np.log(1 + r), color=PALETTE["blue"], linewidth=1.6,
        label=r"log return  $\ln(1 + r)$")
ax.fill_between(r, r, np.log(1 + r), color=PALETTE["amber"], alpha=0.25,
                label="the divergence")
ax.axvline(0, color=PALETTE["grey"], linewidth=0.8)
for x in (-0.5, 0.5):
    ax.annotate(f"simple {x:+.0%} = log {np.log(1+x):+.1%}",
                xy=(x, np.log(1 + x)), xytext=(x + 0.06, np.log(1 + x) - 0.18),
                fontsize=9, color=PALETTE["ink"],
                arrowprops=dict(arrowstyle="->", lw=0.9, color=PALETTE["grey"]))
ax.set_xlabel("Simple return $r$"); ax.set_ylabel("Return value")
ax.legend()
titled(ax, "Log and simple returns: identical when small, different when it matters",
       r"Synthetic curve of $\ln(1+r)$ against $r$: near zero they coincide; at crypto-sized moves they part")
save(fig, "01_log_vs_simple.png"); plt.show()

# %% [markdown]
# The two lines are indistinguishable near zero and peel apart as moves grow: by $\pm$5% the gap is a rounding error, by $\pm$20% it is visible, by $\pm$50% it changes the answer. The log curve is also *asymmetric about zero in exactly the right way*: it punishes a halving ($\ln(0.5) \approx -0.69$) more than it rewards an equal-looking $+50\%$ ($\ln(1.5) \approx +0.41$). That is the honest accounting the $-50\%/+50\%$ trap demands.
#
# Now the real data: both conventions on BTC, and a check of the additivity property.

# %%
# --- REAL: compute simple and log returns on BTC, and compare ----------------
# px is already defined above (gold["close"]).
# log_ret was also computed above; simple_ret is computed here for comparison.
simple_ret = px.pct_change()
# log_ret already computed: log_ret = np.log(px).diff().dropna()

compare = pd.DataFrame({"simple": simple_ret, "log": log_ret}).dropna()
print("Daily returns, simple vs log:")
print(compare.describe().loc[["mean", "std", "min", "max"]].round(4))
print(f"\nLargest single-day move: simple {compare['simple'].abs().max():.1%}, "
      f"log {compare['log'].abs().max():.1%}")

# Additivity, demonstrated exactly: summed daily log returns = log of total price ratio.
total_from_sum = log_ret.sum()
total_direct = np.log(px.iloc[-1] / px.iloc[0])
print(f"\nSum of daily log returns:        {total_from_sum:+.6f}")
print(f"ln(last price / first price):    {total_direct:+.6f}   (identical, by telescoping)")

# %% [markdown]
# For small moves (|r| below ~1--2%) the two conventions agree to the fourth decimal, and on the biggest days in the sample they visibly part -- exactly as the synthetic curve predicted. The additivity check is exact to floating-point precision: the whole sample's log return is literally the sum of its days. That is what lets us treat daily returns as addable observations in everything that follows.
#
# > **What to look for.** Below $|5\%|$ daily, the choice of convention is cosmetic; above $|20\%|$, results computed under the two conventions genuinely differ, and crypto serves such days routinely. The `mean` of daily returns is tiny relative to the `std` (drift is a whisper, volatility is a shout), which is why so much of quant research is about the second moment rather than the first.
#
# > **Key takeaway.** Standardise on log returns: they add across time, they are symmetric, and they only disagree with simple returns when ignoring the difference would mislead you. Convert back to simple returns at the end if a stakeholder needs "percent".

# %% [markdown]
# ## 4. The shape of returns: fat tails
#
# **Real returns are not bell-curved.** Extreme days happen far more often than the normal distribution allows, and risk management built on normality fails on exactly the days it is needed.
#
# The distinction is between thin-tailed and fat-tailed distributions. Human height is thin-tailed: nobody is 3 m tall. Wealth is fat-tailed: billionaires sit thousands of times above the median, and they are rare but not astronomically so. Daily returns are wealth-like. Modelling them with a height-like distribution means treating the 20%-down day as effectively impossible.
#
# ### Kurtosis: measuring tail weight with a number
#
# The maths handle on this is **kurtosis** (how much weight sits in the tails), defined as the standardised fourth central moment:
#
# $$\kappa = \frac{E\!\left[(r - \mu)^4\right]}{\sigma^4}$$
#
# | Symbol | Meaning |
# |--------|----------|
# | $\kappa$ | kurtosis of the return distribution |
# | $r$ | a single daily log return observation |
# | $\mu = E[r]$ | mean (expected value) of daily log returns |
# | $\sigma^2 = E[(r-\mu)^2]$ | variance of daily log returns |
# | $E[\cdot]$ | expectation (sample average in practice) |
#
# For a normal distribution $\kappa = 3$. The **excess kurtosis** reported by pandas subtracts 3, so a normal distribution scores exactly 0. Positive excess kurtosis means the fourth moment is larger than a normal distribution of the same variance would produce -- that is, the tails are fatter.

# %%
# --- CONCEPT CHART: fat tails -- what kurtosis looks like as a curve ---------
# The Student-t distribution with degrees of freedom df has heavier tails than normal.
# As df grows, the t-distribution converges to normal. Plotting the family shows
# how "fat tails" is not just a visual impression but a tunable parameter (df ~ 3-5
# fits crypto returns empirically).
x = np.linspace(-6, 6, 600)
fig, ax = plt.subplots()
ax.plot(x, scipy_stats.norm.pdf(x), color=PALETTE["ink"], linewidth=2.0,
        label="Normal  (excess kurt = 0)")
for df, colour in [(30, "grey"), (5, "amber"), (3, "red")]:
    kurt_excess = 6 / (df - 4) if df > 4 else float("inf")
    label = (f"t, df={df}  (excess kurt = {kurt_excess:.1f})"
             if df > 4 else f"t, df={df}  (excess kurt = undefined; 4th moment does not exist)")
    ax.plot(x, scipy_stats.t.pdf(x, df), color=PALETTE[colour],
            linewidth=1.6, linestyle="--", label=label)
ax.set_yscale("log"); ax.set_ylim(1e-5, None)
ax.set_xlabel("Standard deviations from mean"); ax.set_ylabel("PDF (log scale)")
ax.legend(fontsize=9)
titled(ax, "Kurtosis is tail weight: Student-t family vs normal (PDF overlay, log scale)",
       "Lower degrees of freedom = heavier tails = higher kurtosis; the gap at 4-5 sigma is the 'fat tail'")
save(fig, "01_kurtosis_concept.png"); plt.show()

# %% [markdown]
# On a log-scale y-axis, a normal distribution's tails fall off as a downward-curving parabola. The $t$-distributions with small degrees of freedom have tails that are nearly *straight lines* on this plot: they fall off much more slowly, so events at 4, 5, or 6 standard deviations are orders of magnitude more probable. That gap between the normal curve and the $t$ curve is exactly what excess kurtosis measures.

# %%
# --- SYNTHETIC vs REAL: same mean and std, very different tails --------------
# We simulate a normal series with identical mu and sigma to BTC's actual returns,
# then compare the two histograms on a log-scaled axis (the honest way to see tails).
# We also overlay a fitted normal PDF and t-distribution PDF on the BTC histogram
# to show the 'gap between the model and reality' as a readable curve, not just bars.
lr = log_ret.dropna()
rng = np.random.default_rng(7)
synthetic_normal = pd.Series(rng.normal(lr.mean(), lr.std(), len(lr)))

bins = np.linspace(min(lr.min(), synthetic_normal.min()),
                   max(lr.max(), synthetic_normal.max()), 80)
bin_width = bins[1] - bins[0]
x_pdf = np.linspace(bins[0], bins[-1], 400)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, (series, label, colour) in zip(
        axes, [(synthetic_normal, "Synthetic normal returns", PALETTE["grey"]),
               (lr, "Real BTC daily returns", PALETTE["blue"])]):
    counts, _, _ = ax.hist(series, bins=bins, color=colour, alpha=0.75, density=False)
    ax.set_yscale("log")
    panel(ax, label)
    ax.set_xlabel("Daily log return")

    # Overlay normal PDF scaled to match histogram count
    n_obs = len(series)
    pdf_normal = scipy_stats.norm.pdf(x_pdf, series.mean(), series.std()) * n_obs * bin_width
    ax.plot(x_pdf, pdf_normal, color=PALETTE["ink"], linewidth=1.8,
            linestyle="--", label="Fitted normal PDF")

    # For the real BTC panel also overlay a fitted t-distribution
    if colour == PALETTE["blue"]:
        df_fit, loc_fit, scale_fit = scipy_stats.t.fit(series, floc=series.mean())
        pdf_t = scipy_stats.t.pdf(x_pdf, df_fit, loc_fit, scale_fit) * n_obs * bin_width
        ax.plot(x_pdf, pdf_t, color=PALETTE["red"], linewidth=1.8,
                linestyle="-", label=f"Fitted t-distribution (df={df_fit:.1f})")
    ax.legend(fontsize=9)

axes[0].set_ylabel("Days (log scale)")
gtitle(fig, "Same mean, same standard deviation, very different tails")
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "01_fat_tails.png"); plt.show()

print(f"{'':24s} {'excess kurtosis':>16s} {'skew':>8s} {'worst day (sigmas)':>20s}")
for name, s in [("synthetic normal", synthetic_normal), ("BTC daily", lr)]:
    worst_sig = (s - s.mean()).abs().max() / s.std()
    print(f"{name:24s} {s.kurtosis():16.2f} {s.skew():8.2f} {worst_sig:20.1f}")

# %% [markdown]
# **The gap between the dashed PDF and the histogram bars is the point.** In the BTC panel the dashed normal PDF falls off far more steeply than the actual histogram bars in the tails. Those stubborn bars out at $\pm$0.15 and beyond are exactly the days the normal model says almost never happen. The red fitted $t$-distribution tracks the actual histogram much more faithfully. The printed degrees-of-freedom from the $t$-fit are typically 3--5 for crypto, meaning the tails decay like a power law, not an exponential: every extra sigma is much less improbable than the normal model would have you believe.
#
# **The general reading:** any model assuming normal returns (classic value-at-risk, naive position sizing, anything scaled only by standard deviation) understates the probability of ruin-sized days. **The crypto-specific reading:** crypto sits at the fat end even among financial assets. Thinner liquidity, 24/7 trading with no closing auction to absorb shocks, leverage cascades and depegs all manufacture tail days.
#
# **Size positions for the tails you have seen plus the ones you have not.**

# %%
# --- BONUS: aggregational normality -- fat tails thin as horizon lengthens ---
# Cont (2001) identifies this as a canonical stylised fact: daily returns are
# fat-tailed, but if you aggregate to weekly or monthly returns the kurtosis falls.
# This is because the central limit theorem slowly kicks in as you sum more
# independent-ish draws, even if each draw is fat-tailed. It does NOT mean tails
# disappear at long horizons -- only that they become relatively thinner.
horizons = {"Daily": lr,
            "Weekly": lr.resample("W").sum().dropna(),
            "Monthly": lr.resample("ME").sum().dropna()}
print("Aggregational normality: kurtosis shrinks as horizon grows")
print(f"{'Horizon':10s} {'N obs':>6s} {'excess kurtosis':>16s} {'skew':>8s}")
for horizon_name, series in horizons.items():
    print(f"{horizon_name:10s} {len(series):6d} {series.kurtosis():16.2f} {series.skew():8.2f}")

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
for ax, (horizon_name, series) in zip(axes, horizons.items()):
    ax.hist(series, bins=30, color=PALETTE["blue"], alpha=0.75, density=True)
    x_h = np.linspace(series.min(), series.max(), 300)
    ax.plot(x_h, scipy_stats.norm.pdf(x_h, series.mean(), series.std()),
            color=PALETTE["red"], linewidth=1.8, linestyle="--")
    panel(ax, f"{horizon_name}  (kurt={series.kurtosis():.1f})")
    ax.set_xlabel("Log return")
    ax.set_ylabel("Density" if ax == axes[0] else "")
gtitle(fig, "Aggregational normality: tails thin as horizon grows (red = fitted normal)")
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "01_aggregational_normality.png"); plt.show()

# %% [markdown]
# Excess kurtosis shrinks as you move from daily to weekly to monthly returns, and the fitted normal PDF tracks the monthly histogram noticeably better than the daily one. The implication: models calibrated on daily returns *do not* import their fat-tail problems unchanged to monthly horizons, but the problems do not vanish either. A common learner error is believing long-horizon risk is well-described by a normal distribution; the monthly histogram above shows the tails are still non-trivial.
#
# > **What to look for.** Excess kurtosis: 0 is normal, anything persistently above ~1 is materially fat-tailed, and liquid crypto majors typically print well above that. Skew: negative means the big days are crashes more often than rallies. And any observation beyond 5 sigmas in a few years of daily data is, by itself, near-proof that the normal model is wrong -- not that you witnessed a once-per-million-years event.
#
# > **Key takeaway.** Means and standard deviations describe the middle of the distribution; risk lives in the tails. Always look at the tails on a log axis before trusting any statistic that assumes they are thin. Fat tails diminish at longer horizons (aggregational normality) but never fully disappear in crypto data.

# %% [markdown]
# ## 5. Volatility, the square root of time, and the annualisation convention
#
# **Volatility is the standard deviation of returns: a single number for how violently the price swings.** "Realised" volatility means we measure it from actual historical returns over some window, rather than implying it from option prices (a later module's job).
#
# ### The square-root-of-time rule
#
# The first subtlety is annualisation. We quote volatility as an annual figure for the same reason a car's speed is quoted in km/h even on a ten-minute drive: a common unit makes different horizons comparable. Returns scale with the **square root** of time, not with time itself.
#
# Formally, for independent returns with daily variance $\sigma_d^2$, variances add:
#
# $$\sigma_n = \sigma_d \cdot \sqrt{n}$$
#
# | Symbol | Meaning |
# |--------|----------|
# | $\sigma_n$ | standard deviation of the $n$-day cumulative return |
# | $\sigma_d$ | daily standard deviation of log returns |
# | $n$ | number of trading days in the horizon |
#
# To annualise daily volatility, substitute $n = $ (trading days per year):
#
# $$\sigma_{\text{annual}} = \sigma_d \cdot \sqrt{n_{\text{year}}}$$
#
# Here crypto differs from equities in a way that silently biases every comparison if missed:
#
# - **Equities** trade roughly 252 days a year, so the convention is $\sqrt{252}$.
# - **Crypto never closes**: it trades every calendar day, so the honest factor is $\sqrt{365}$.
#
# Use the equity convention on crypto and you understate annualised volatility by about $1 - \sqrt{252/365} \approx 17\%$. Not enormous in absolute terms, but a meaningful systematic bias in any cross-asset comparison.

# %%
# --- SYNTHETIC: dispersion grows with the square root of time ----------------
# Illustrative toy data: 2000 random walks with known daily volatility of exactly 1%.
# We watch the cross-sectional dispersion grow and check it against the sqrt rule.
rng = np.random.default_rng(11)
DAILY_SIGMA, T, N = 0.01, 64, 2000
walks = np.cumsum(rng.normal(0, DAILY_SIGMA, (T, N)), axis=0)
horizon = np.arange(1, T + 1)
dispersion = walks.std(axis=1)

fig, ax = plt.subplots()
ax.plot(horizon, dispersion, color=PALETTE["blue"], linewidth=1.6,
        label="measured dispersion across 2000 walks")
ax.plot(horizon, DAILY_SIGMA * np.sqrt(horizon), color=PALETTE["amber"],
        linestyle="--", linewidth=1.6, label=r"sqrt-of-time rule: $\sigma_d \cdot \sqrt{n}$")
ax.set_xlabel("Horizon (days)"); ax.set_ylabel("Std of cumulative return")
ax.legend()
titled(ax, "The square-root-of-time rule, watched emerging (synthetic data)",
       r"2000 simulated walks with known 1% daily vol: dispersion tracks $\sqrt{n}$, not $n$")
save(fig, "01_sqrt_time.png"); plt.show()
for h in (1, 4, 16, 64):
    print(f"horizon {h:3d} days: dispersion {walks[h-1].std():.4f}  "
          f"(sqrt rule predicts {DAILY_SIGMA*np.sqrt(h):.4f})")

# %% [markdown]
# The measured curve hugs the dashed $\sqrt{n}$ rule: quadrupling the horizon roughly doubles the dispersion. (Check the printed 1, 4, 16, 64-day values. The first two steps are essentially exact; the 64-day ratio comes in at ~1.91 rather than 2.0, which is finite-sample Monte Carlo noise with T=64 and N=2000.) If risk grew linearly with time, the curve would be a straight line four times higher at the right edge. The bend *is* the diversification of one day against the next.

# %%
# --- REAL: BTC realised volatility, annualised correctly for crypto ----------
TRADING_DAYS = 365                         # crypto trades every calendar day
daily_vol = log_ret.std()
ann_vol = daily_vol * np.sqrt(TRADING_DAYS)

print(f"Daily volatility (std of log returns): {daily_vol:.4f}")
print(f"Annualised (x sqrt 365):               {ann_vol:.1%}")
print(f"If we wrongly used sqrt 252:           {daily_vol * np.sqrt(252):.1%}  <- understated")

# %% [markdown]
# BTC's full-sample annualised volatility -- printed in the output above -- is far above what equity investors consider normal.

# %%
# --- REAL: BTC vs SPY volatility -- putting the crypto number in context -----
# A common claim: "crypto is 3-4x more volatile than equities."
# Let us verify it with real data rather than reciting a prose figure.
# yfinance is used here for SPY; it requires internet access and is optional.
try:
    import yfinance as yf
    spy_px = yf.download("SPY", start="2021-01-01", progress=False, auto_adjust=True)["Close"].squeeze()
    spy_log_ret = np.log(spy_px).diff().dropna()
    spy_ann_vol = spy_log_ret.std() * np.sqrt(252)   # equities: sqrt(252)
    btc_ann_vol = log_ret.std() * np.sqrt(365)        # crypto: sqrt(365)
    vol_ratio = btc_ann_vol / spy_ann_vol

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(["SPY (equities)\nsqrt(252)", f"BTC-USD (crypto)\nsqrt(365)"],
                  [spy_ann_vol, btc_ann_vol],
                  color=[PALETTE["grey"], PALETTE["blue"]], width=0.45)
    for bar, val in zip(bars, [spy_ann_vol, btc_ann_vol]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.0%}", ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_ylabel("Annualised realised volatility")
    titled(ax,
           f"BTC is {vol_ratio:.1f}x more volatile than SPY (same sample, correct convention each)",
           "Note the different annualisation factors: sqrt(252) for equities, sqrt(365) for crypto")
    save(fig, "01_btc_vs_spy_vol.png"); plt.show()
    print(f"SPY annualised vol (sqrt 252): {spy_ann_vol:.1%}")
    print(f"BTC annualised vol (sqrt 365): {btc_ann_vol:.1%}")
    print(f"Ratio: {vol_ratio:.1f}x")
    print(f"Mixing conventions (BTC with sqrt 252): {log_ret.std()*np.sqrt(252):.1%}  "
          f"-- understated by {(btc_ann_vol - log_ret.std()*np.sqrt(252))/btc_ann_vol:.1%}")
except Exception as e:
    print(f"yfinance unavailable ({e}); skipping SPY comparison.")
    print(f"BTC annualised vol (sqrt 365): {ann_vol:.1%}")
    print("For context: broad equity indices typically realise 15-20% annual vol.")

# %% [markdown]
# The two-bar chart concretises the "BTC is 3-4x more volatile" claim that prose alone cannot make credible. It also makes the $\sqrt{252}$ vs $\sqrt{365}$ choice *visible*: apply $\sqrt{252}$ to BTC and the BTC bar would be about 17% shorter -- which matters when you are putting the two assets on the same chart for a direct comparison.
#
# One honest caveat: $\sqrt{n}$-of-time scaling assumed *independent* returns. Real returns are not quite independent -- volatile days cluster (next section) -- so long-horizon risk scaled up from daily figures is, if anything, understated in stressed regimes.
#
# > **What to look for.** The annualisation factor first (365 for crypto, 252 for equities; mixing them is a ~17% silent systematic error). Then the level: an annualised volatility in the teens reads "index-like", 20-40% "single-stock-like", and the figures crypto majors print are a regime of their own.
#
# > **Key takeaway.** Volatility scales with the square root of time because random moves partly cancel. Annualise daily crypto volatility with $\sqrt{365}$, and remember the result is a unit conversion built on an independence assumption that breaks exactly when markets do.

# %% [markdown]
# ## 6. Rolling statistics: windows, lag and regime change
#
# **A single full-sample statistic answers "what was typical, on average, ever"; a rolling statistic answers "what is typical *now*", which is the question trading actually asks.** A rolling statistic recomputes over a sliding window, one value per day. Window length is a lag-versus-noise dial: a short window reacts fast but is jumpy; a long window is smooth but slow to notice a genuine change.
#
# This matters because volatility is the textbook example of a quantity with **regimes**: extended calm periods and extended violent ones, with genuine transitions between them. The stylised fact is called **volatility clustering**: quiet days follow quiet days, wild days follow wild days. The standard way to *demonstrate* clustering, rather than merely state it, is the autocorrelation function of squared returns -- which comes after the regime-change chart below.

# %%
# --- SYNTHETIC: three windows meet an engineered volatility regime change ----
# We build a series where the daily volatility doubles at a known date,
# then watch how quickly each rolling window detects the change.
rng = np.random.default_rng(5)
T, BREAK = 1000, 500
true_vol = np.where(np.arange(T) < BREAK, 0.01, 0.03)        # the regime change we built
syn_ret = pd.Series(rng.normal(0, 1, T) * true_vol)

fig, ax = plt.subplots()
ax.plot(np.arange(T), true_vol * np.sqrt(365), color=PALETTE["ink"], linewidth=1.2,
        linestyle=":", label="true vol (known, we built it)")
for w, colour in zip((7, 30, 90), ("amber", "blue", "teal")):
    est = syn_ret.rolling(w).std() * np.sqrt(365)
    ax.plot(np.arange(T), est, color=PALETTE[colour], linewidth=1.2, label=f"{w}-day rolling")
ax.axvline(BREAK, color=PALETTE["red"], linewidth=1.0, linestyle="--")
ax.text(BREAK + 8, ax.get_ylim()[1] * 0.93, "regime change", color=PALETTE["red"], fontsize=9)
ax.set_xlabel("Day"); ax.set_ylabel("Annualised volatility estimate")
ax.legend()
titled(ax, "Window length is a lag-versus-noise dial (synthetic regime change)",
       "Daily vol steps from 1% to 3% at day 500: the 7-day window reacts in days, the 90-day takes a quarter")
save(fig, "01_window_tradeoff.png"); plt.show()

# %% [markdown]
# Before the break, all three windows hover around the true 1% (annualised ~19%), the 7-day one noisily, the 90-day one smoothly. At day 500 the truth jumps instantly. The 7-day estimate catches it within a week, the 30-day within a month, and the 90-day is still climbing a quarter later. None of the windows is wrong; each answers a different question. The error is using a long window to answer a short-window question, or trusting a short window's every wiggle.

# %%
# --- REAL: rolling realised volatility at three windows ----------------------
roll = pd.DataFrame({
    f"rv_{w}": log_ret.rolling(w).std() * np.sqrt(TRADING_DAYS)
    for w in (7, 30, 90)
}).dropna()

print("Rolling annualised volatility, recent values:")
print(roll.tail(3).round(3))
print(f"\nCalmest 30-day window: {roll['rv_30'].min():.0%}  "
      f"| Most violent: {roll['rv_30'].max():.0%}  "
      f"| Ratio: {roll['rv_30'].max() / roll['rv_30'].min():.1f}x")

# %%
# --- Rolling volatility chart -------------------------------------------------
fig, ax = plt.subplots()
for w, colour in zip((7, 30, 90), ("amber", "blue", "teal")):
    ax.plot(roll.index, roll[f"rv_{w}"], label=f"{w}-day", color=PALETTE[colour],
            linewidth=1.0 if w == 7 else 1.6, alpha=0.9 if w == 7 else 1.0)
ax.set_ylabel("Annualised volatility")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.legend(title="Window")
titled(ax, f"{SYMBOL[:-4]} rolling realised volatility",
       "Short windows react fast but are noisy; long windows are smooth but lag")
save(fig, "01_rolling_vol.png")
plt.show()

# %% [markdown]
# The printed ratio between the calmest and most violent 30-day window is the headline: the market's "temperature" varies by a multiple, not by a few percent, within a single sample. Now we demonstrate clustering more rigorously.

# %%
# --- CONCEPT CHART: volatility clustering via ACF of returns vs ACF of squared returns ---
# Volatility clustering means: today's |return| predicts tomorrow's |return|.
# The standard proof is the autocorrelation function (ACF):
#   - ACF of raw returns: near zero at all lags (returns are hard to forecast).
#   - ACF of SQUARED returns: strongly positive at short lags (volatility IS forecastable).
# This is the empirical signature that motivated the ARCH/GARCH model family (Engle 1982).
lr_clean = log_ret.dropna()
lr_sq = lr_clean ** 2

fig, (ax_ret, ax_sq) = plt.subplots(1, 2, figsize=(12, 4))

plot_acf(lr_clean, lags=30, ax=ax_ret, color=PALETTE["blue"],
         alpha=0.05, title="")
ax_ret.axhline(0, color=PALETTE["ink"], linewidth=0.8)
panel(ax_ret, "ACF of log returns: no predictable pattern (good)")
ax_ret.set_xlabel("Lag (days)"); ax_ret.set_ylabel("Autocorrelation")

plot_acf(lr_sq, lags=30, ax=ax_sq, color=PALETTE["red"],
         alpha=0.05, title="")
ax_sq.axhline(0, color=PALETTE["ink"], linewidth=0.8)
panel(ax_sq, "ACF of squared returns: strong clustering (volatility IS predictable)")
ax_sq.set_xlabel("Lag (days)"); ax_sq.set_ylabel("")

gtitle(fig, "Volatility clustering: ACF(returns) vs ACF(returns²)")
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "01_acf_clustering.png"); plt.show()

# %% [markdown]
# In the left panel the autocorrelations of raw returns are all near zero and mostly within the shaded 95% confidence bands: returns are essentially unpredictable from their own past (the efficient-market baseline). In the right panel the autocorrelations of *squared* returns are clearly and persistently positive for many lags: yesterday's large move predicts today's large move.
#
# That persistent positive autocorrelation in squared returns is the statistical definition of volatility clustering, and it is what GARCH-family models are designed to capture. Every risk system and position sizer that uses rolling volatility is implicitly betting on this regularity.
#
# > **What to look for.** The max/min ratio of 30-day volatility over a few years (the figure printed above); the 7-day line crossing above the 90-day line as a regime flag; and the ACF chart to confirm clustering is genuine in your data and at which lag it decays (a half-life of ACF(r²) around 5-15 days is typical for daily crypto).
#
# > **Key takeaway.** Volatility clusters into regimes, so "the" volatility is always a statement about a window. Choose the window to match the question's horizon, and never trust a parameter tuned in one regime to survive the next.

# %% [markdown]
# ## 7. Drawdown: the honest measure of pain
#
# **Volatility measures wiggle; drawdown measures loss as a human actually experiences it: how far below your best-ever level are you right now?**
#
# Two routes with the same average gradient can feel utterly different if one spends three hours walking downhill. Depth and duration are separate dimensions, and drawdown captures both.
#
# ### The drawdown formula
#
# $$DD_t = \frac{P_t}{\max_{s \le t} P_s} - 1$$
#
# | Symbol | Meaning |
# |--------|----------|
# | $DD_t$ | drawdown at time $t$ (always $\le 0$) |
# | $P_t$ | asset price (or portfolio value) at time $t$ |
# | $\max_{s \le t} P_s$ | the **high-water mark**: the highest price ever seen up to time $t$ |
# | $-1$ | so that drawdown is zero at new highs and negative when below the peak |
#
# It is always zero or negative, hence the trader's phrase "underwater".
#
# ### The recovery arithmetic
#
# Recovery is nonlinear. To recover from a drawdown of depth $d$ (e.g., $d = -0.50$ for a 50% loss), the required gain is:
#
# $$\text{required gain} = \frac{1}{1 + d} - 1$$
#
# | $d$ (loss) | Required gain to recover |
# |-----------|-------------------------|
# | $-10\%$ | $+11\%$ |
# | $-20\%$ | $+25\%$ |
# | $-50\%$ | $+100\%$ |
# | $-80\%$ | $+400\%$ |
#
# This is the log-return symmetry of section 3 wearing its scariest outfit. Let us draw it as a curve so the asymmetry is felt, not just read.

# %%
# --- CONCEPT CHART: recovery arithmetic -- the asymmetric cost of a loss -----
# For each drawdown depth d, the portfolio is at level (1+d) relative to peak.
# To recover to 1.0, the required gain from the trough is 1/(1+d) - 1.
d_range = np.linspace(-0.01, -0.95, 400)
required_gain = 1 / (1 + d_range) - 1

fig, ax = plt.subplots()
ax.plot(d_range * 100, required_gain * 100, color=PALETTE["red"], linewidth=2.0)
# Annotate key landmarks
for d, label in [(-0.10, "-10%"), (-0.20, "-20%"), (-0.50, "-50%"), (-0.80, "-80%")]:
    rg = 1 / (1 + d) - 1
    ax.scatter([d * 100], [rg * 100], color=PALETTE["ink"], zorder=5, s=40)
    ax.annotate(f"lose {-d:.0%}\nneed +{rg:.0%}",
                xy=(d * 100, rg * 100),
                xytext=(d * 100 + 4, rg * 100 + 15),
                fontsize=8.5, color=PALETTE["ink"],
                arrowprops=dict(arrowstyle="->", lw=0.8, color=PALETTE["grey"]))
ax.set_xlabel("Drawdown depth (%)")
ax.set_ylabel("Required recovery gain (%)")
titled(ax, "The asymmetric cost of loss: recovery arithmetic",
       "Required gain to return to the high-water mark grows super-linearly with loss depth")
save(fig, "01_recovery_arithmetic.png"); plt.show()

# %% [markdown]
# The curve is convex and steep: losing 10% requires only +11% to recover, but the slope accelerates sharply -- losing 50% requires +100%, and losing 80% requires +400%. This is one of the most counter-intuitive and important facts in investing: the pain of losses is not symmetric with the joy of gains.

# %%
# --- SYNTHETIC: drawdown anatomy on a toy equity curve ------------------------
toy_eq = pd.Series([100, 105, 112, 108, 95, 90, 97, 110, 118, 112, 121],
                   index=pd.RangeIndex(11, name="day"), name="toy")
toy_peak = toy_eq.cummax()
toy_dd = toy_eq / toy_peak - 1

fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(toy_eq.index, toy_eq, color=PALETTE["blue"], linewidth=1.8, marker="o")
axes[0].plot(toy_peak.index, toy_peak, color=PALETTE["grey"], linewidth=1.2,
             linestyle="--", label="running peak (high-water mark)")
axes[0].annotate("peak", xy=(2, 112), xytext=(2.3, 117),
                 arrowprops=dict(arrowstyle="->", lw=0.9, color=PALETTE["grey"]))
axes[0].annotate("trough: the max drawdown", xy=(5, 90), xytext=(5.5, 96),
                 arrowprops=dict(arrowstyle="->", lw=0.9, color=PALETTE["grey"]))
axes[0].annotate("new high: recovered", xy=(8, 118), xytext=(8.2, 106),
                 arrowprops=dict(arrowstyle="->", lw=0.9, color=PALETTE["grey"]))
panel(axes[0], "A toy equity curve and its high-water mark")
axes[0].set_ylabel("Value"); axes[0].legend(loc="lower right")
axes[1].fill_between(toy_dd.index, toy_dd, 0, color=PALETTE["red"], alpha=0.45)
panel(axes[1], "Its drawdown: depth below the best ever seen")
axes[1].set_ylabel("Drawdown"); axes[1].set_xlabel("Day")
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0%}"))
gtitle(fig, "Drawdown anatomy (synthetic data)")
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "01_drawdown_anatomy.png"); plt.show()
after_trough = toy_dd[toy_dd.index > toy_dd.idxmin()]
rec_day = after_trough[after_trough == 0].index[0]
print(f"Toy series: max drawdown {toy_dd.min():.1%} at day {toy_dd.idxmin()}, "
      f"recovered (new high) by day {rec_day}")

# %% [markdown]
# The drawdown panel is zero while the curve sets new highs, dives as the curve falls away from the dashed high-water mark, and only returns to zero when a *new* high is set -- not merely when the price stops falling. Depth and duration are separate dimensions of pain: a quick 20% dip and a two-year 20% grind have the same depth and very different lived experience.

# %%
# --- REAL: BTC price, running peak and drawdown -------------------------------
running_peak = px.cummax()
drawdown = px / running_peak - 1.0

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(px.index, px, color=PALETTE["blue"], linewidth=1.2)
axes[0].plot(running_peak.index, running_peak, color=PALETTE["grey"],
             linewidth=1.0, linestyle="--")
axes[0].set_yscale("log")
panel(axes[0], f"{SYMBOL[:-4]} close and its high-water mark")
axes[0].set_ylabel("Price (USD, log scale)")
axes[1].fill_between(drawdown.index, drawdown, 0, color=PALETTE["red"], alpha=0.45)
panel(axes[1], "Drawdown from the running peak")
axes[1].set_ylabel("Drawdown"); axes[1].set_xlabel("Date")
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0%}"))
gtitle(fig, "The honest picture of pain")
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "01_drawdown.png"); plt.show()

print(f"Worst drawdown in sample: {drawdown.min():.1%} on {drawdown.idxmin().date()}")
print(f"Current drawdown from peak: {drawdown.iloc[-1]:.1%}")
print(f"Share of days spent 20% or more underwater: {(drawdown <= -0.20).mean():.0%}")

# %%
# --- REAL: maximum drawdown DURATION (the "how long was the grind") ----------
# Depth and duration are separate dimensions of pain.
# The maximum drawdown duration is the longest stretch of consecutive days
# where the drawdown was strictly negative (i.e., not at a new all-time high).
# A long duration means holders waited years for relief -- a very different experience
# from a sharp crash that recovers quickly.
is_underwater = drawdown < 0
runs = []
current_run = 0
for uw in is_underwater:
    if uw:
        current_run += 1
    else:
        if current_run > 0:
            runs.append(current_run)
        current_run = 0
if current_run > 0:
    runs.append(current_run)   # include an ongoing drawdown if present

max_duration_days = max(runs) if runs else 0
required_recovery = 1 / (1 + drawdown.min()) - 1
print(f"Maximum drawdown depth:           {drawdown.min():.1%}")
print(f"Required gain to recover:         {required_recovery:.0%}")
print(f"Longest time below a prior high:  {max_duration_days} days "
      f"({max_duration_days/365:.1f} years)")
print(f"Share of days underwater (>0%):   {is_underwater.mean():.0%}")
print(f"Share of days 20%+ underwater:    {(drawdown <= -0.20).mean():.0%}")

# %% [markdown]
# The headline number is the worst drawdown depth, but the most sobering statistic is the maximum duration: BTC holders have endured multi-year periods without seeing a new all-time high. The required-recovery arithmetic makes the depth concrete.
#
# Drawdown, not volatility, is what forces capitulation, margin calls and career risk, so strategies are sized to survivable drawdown first. BTC's history includes peak-to-trough falls well beyond half -- events equity index investors would call a generational crash and crypto has simply called a cycle. Any crypto allocation or strategy must be sized assuming such an episode happens again.
#
# > **What to look for.** Three numbers per strategy or asset: maximum drawdown depth (and the recovery arithmetic: $-50\%$ needs $+100\%$), the longest time between highs (printed above in days), and the share of days spent more than $20\%$ underwater. For context, diversified equity indices historically see $-50\%$ only in severe crises; crypto majors have repeatedly gone deeper.
#
# > **Key takeaway.** Report drawdown beside volatility, always. Volatility is the statistician's risk; drawdown is the investor's.

# %% [markdown]
# ## 8. The headline chart
#
# The headline figure puts price on top (log scale, because over years a linear axis crushes the early history into the floor and makes every old move look small), with the daily log returns underneath, where **volatility clustering** -- calm stretches punctuated by bursts -- is visible to the naked eye. Every element was built in the sections above; this chart assembles them into one figure a research note could use as-is.

# %%
# --- The headline price + returns chart --------------------------------------
# Note: the return y-axis is formatted as percent, consistent with all earlier charts.
fig, (ax_p, ax_r) = plt.subplots(
    2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

ax_p.plot(px.index, px.values, color=PALETTE["blue"], linewidth=1.3)
ax_p.set_yscale("log")
ax_p.set_ylabel("Close (USD, log scale)")
panel(ax_p, f"{SYMBOL[:-4]} price")

colours = np.where(log_ret.values >= 0, PALETTE["green"], PALETTE["red"])
ax_r.bar(log_ret.index, log_ret.values, color=colours, width=1.0, linewidth=0)
ax_r.axhline(0, color=PALETTE["grey"], linewidth=0.8)
ax_r.set_ylabel("Daily log return")
ax_r.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0%}"))
panel(ax_r, "Daily log returns: volatility arrives in clusters")

gtitle(fig, f"{SYMBOL[:-4]} price and daily log returns "
       f"({px.index.min().date()} to {px.index.max().date()})")
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "01_price_returns.png")
plt.show()

# %% [markdown]
# In the lower panel the tall bars bunch together: a violent day is far more likely to neighbour other violent days than to sit alone in a calm stretch. That is volatility clustering, one of the most robust *stylised facts* (empirical regularities that hold across markets and decades) in all of finance. It is why rolling volatility (section 6) carries real information about tomorrow while the rolling *mean* return carries almost none. The ACF of squared returns in section 6 gave us the statistical proof; this chart gives the visual intuition.

# %% [markdown]
# ## What you learned, and what comes next
#
# The module covered the core market-data toolkit in three groups.
#
# **Data primitives.** The bar as a five-number compression of a trading day (open, high, low, close, volume); close-to-close log returns as the natural, additive, symmetric unit; the rolling-mean stationarity chart that makes "non-stationary prices vs stationary returns" visible rather than asserted.
#
# **Returns and distributions.** The fat-tailed truth (kurtosis defined as the standardised fourth moment; PDF overlays showing the gap between the normal model and reality); aggregational normality, showing that fat tails thin at longer horizons; the simple-vs-log comparison and why the asymmetry trap matters in crypto.
#
# **Volatility and risk.** Realised volatility annualised with $\sqrt{365}$ and the $\sqrt{n}$ logic behind it; a BTC vs SPY comparison that makes the volatility difference concrete; rolling statistics as a lag-versus-noise dial; the ACF of squared returns as the statistical proof of volatility clustering; drawdown defined formally with its formula and recovery arithmetic; and maximum drawdown duration as the "how long was the grind" statistic.
#
# **A caveat worth stating.** Close-to-close realised volatility throws away the high and the low of each bar, which carry information. Range-based estimators (Parkinson, Garman-Klass, cited below) use the whole bar and are markedly more efficient. We kept close-to-close here because the goal is fluency in the fundamentals first.
#
# ### A note on intraday data and realised variance
#
# Section 5 above computes daily volatility from close-to-close returns. Andersen et al. (2003, cited below) developed the **realised variance** estimator, which uses intraday returns instead:
#
# $$\hat{\sigma}^2_{\text{RV}} = \sum_{i=1}^{M} r_{i,\text{intraday}}^2$$
#
# | Symbol | Meaning |
# |--------|----------|
# | $\hat{\sigma}^2_{\text{RV}}$ | realised variance for one day |
# | $M$ | number of intraday intervals (e.g., 288 for 5-minute bars in a 24h crypto day) |
# | $r_{i,\text{intraday}}$ | log return of the $i$-th intraday interval |
#
# Because the mean return over a short interval is negligible, the estimator needs no expected-return estimate -- it just sums squared intraday returns. With $M = 288$ intervals per day instead of 1, it is far more statistically efficient than close-to-close. A later handbook module treats intraday data and realised variance properly; this note is here so you understand *why* intraday data helps before you need it.
#
# **Next:** Module 2 does the thing every trusting analyst skips -- it *audits* this same data for the gaps, outliers, incoherent bars and survivorship traps that would otherwise quietly poison every number above.

# %% [markdown]
# ## Further reading and resources
#
# Grouped by topic, original sources first. Links were checked at the time of writing (June 2026); papers are cited with journal and year so they remain findable if a URL rots.
#
# **Returns and their distribution (the stylised facts)**
# - Cont, R. (2001), "Empirical Properties of Asset Returns: Stylized Facts and Statistical Issues", *Quantitative Finance* 1(2), 223-236. The standard catalogue of what real returns look like: fat tails, volatility clustering, aggregational normality. The empirical backbone of sections 4 and 6.
#   https://doi.org/10.1080/713665670
# - Mandelbrot, B. (1963), "The Variation of Certain Speculative Prices", *Journal of Business* 36(4), 394-419. The paper that first demolished the normal-returns assumption, on cotton prices, decades before crypto made the point unmissable.
# - Engle, R. F. (1982), "Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation", *Econometrica* 50(4), 987-1007. The ARCH paper: volatility clustering made into a model, and a Nobel prize.
#   https://doi.org/10.2307/1912773
#
# **Volatility measurement**
# - Parkinson, M. (1980), "The Extreme Value Method for Estimating the Variance of the Rate of Return", *Journal of Business* 53(1), 61-65. The high-low range estimator trailed in the closing caveat.
# - Garman, M. B. and Klass, M. J. (1980), "On the Estimation of Security Price Volatilities from Historical Data", *Journal of Business* 53(1), 67-78. The full-bar OHLC estimator, the practical successor to Parkinson.
# - Andersen, T. G., Bollerslev, T., Diebold, F. X. and Labys, P. (2003), "Modeling and Forecasting Realized Volatility", *Econometrica* 71(2), 579-625. The modern realised-volatility framework built from intraday returns.
#   https://doi.org/10.1111/1468-0262.00418
#
# **Textbooks and gentler treatments**
# - Tsay, R. S. (2010), *Analysis of Financial Time Series* (3rd edition), Wiley. The standard graduate text covering returns, volatility models and fat tails.
# - Hyndman, R. J. and Athanasopoulos, G., *Forecasting: Principles and Practice* (3rd edition), free online. Gentle, well-illustrated grounding in time series, rolling statistics and decomposition. https://otexts.com/fpp3/
#
# **Tools and data**
# - pandas window operations documentation (the rolling machinery used throughout):
#   https://pandas.pydata.org/docs/user_guide/window.html
# - statsmodels documentation (the time-series toolkit later modules build on):
#   https://www.statsmodels.org/
# - Binance spot API documentation (the free klines endpoint behind the gold layer):
#   https://developers.binance.com/docs/binance-spot-api-docs

# %% [markdown]
# ## Recap
#
# We started from the bar -- a five-number compression of a trading day, with volume charted against price -- and established **log returns** as the unit that adds across time and stays symmetric (with both formulas in LaTeX and term glosses). The rolling-mean stationarity chart makes "non-stationary prices vs stationary returns" visible rather than asserted.
#
# We then compared a synthetic normal series against real BTC to see **fat tails** on a log axis, with PDF overlays (normal and $t$-distribution) showing the gap, and demonstrated **aggregational normality** -- fat tails thin at longer horizons. The **square-root-of-time** rule emerged from two thousand simulated walks before we applied the $\sqrt{365}$ crypto convention and showed the BTC vs SPY volatility comparison with the correct annualisation factor for each.
#
# We then engineered a volatility **regime change** to understand the rolling-window lag-versus-noise dial, proved **volatility clustering** via the ACF of squared returns, and dissected **drawdown** on a toy curve (with the formula and recovery-arithmetic curve) before measuring the real one, including maximum drawdown duration. Synthetic first, real second, interpretation always: that rhythm repeats through the whole handbook.
