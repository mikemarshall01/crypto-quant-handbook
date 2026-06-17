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
# # Module 29: Advanced validation and the overfitting firewall
#
# **A backtest is a confession extracted under torture: question the data long enough and it will tell you whatever you want to hear.** Module 19 built the honest backtest: point-in-time data, the position state machine, walk-forward folds, a cost sweep, and a first look at the deflated Sharpe ratio. This module is the firewall that sits behind it. It answers the question Module 19 left open: given that I tried more than one thing, how much of my best result is skill, and how much is the luckiest ticket in a lottery I ran without admitting it?
#
# Three disciplines do the work, one per section.
#
# 1. **The selection-bias battery (29.1).** The **probabilistic Sharpe ratio (PSR)** turns a Sharpe number into a probability statement. The **deflated Sharpe ratio (DSR)** discounts that probability for the number of strategies you tried. The **probability of backtest overfitting (PBO)**, computed by **combinatorially symmetric cross-validation (CSCV)**, estimates how often your in-sample winner becomes an out-of-sample loser.
# 2. **Leakage-proof scaling (29.2).** The most common machine-learning leak in market research is fitting a scaler (or a PCA, or any normaliser) on the whole sample before splitting. We measure the inflation it causes, on crypto and on equities, then wire the correct pipeline so the leak cannot recur.
# 3. **Training-serving skew (29.3).** A feature computed one way in the research notebook and another way in the live handler is a strategy that was never really tested. We build a one-hour VWAP feature in batch and again in a streaming handler, surface the numerical gap, and trace it through to live profit and loss.
#
# Key takeaway callouts mark the lines worth remembering. A Further reading section at the end collects the canonical papers behind every technique.
#
# > **Assumes:** Module 19 (backtesting and walk-forward), Module 12 (machine learning for signals) and Module 11 (statistics and signals). We reuse their vocabulary: Sharpe ratio, walk-forward folds, look-ahead bias, the information coefficient.
# >
# > **Data:** Binance public klines and aggTrades (free, no key); yfinance for SPY (equities). Small committed fixtures under `data/29_*.parquet`, with a synthetic fallback, mean the notebook always runs offline.
# > Nothing here is investment advice. It is an education in not fooling yourself.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

sys.path.append(str(Path.cwd().parent))           # so we can import src/
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA = Path.cwd().parent / "data"; DATA.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(ASSETS / name, bbox_inches="tight"); return fig


# Panel helpers for multi-axis grids. House rule: one short title per panel, no per-panel
# subtitle; any shared context goes in the figure suptitle via gtitle().
def panel(ax, title): ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
def gtitle(fig, t):   fig.suptitle(t, x=0.01, ha="left", fontsize=13, fontweight="bold")


# A common annual factor. Crypto trades every day, so we annualise daily statistics with
# sqrt(365) rather than the equity convention sqrt(252). We use the matching factor per asset.
ANN_CRYPTO = np.sqrt(365)
ANN_EQUITY = np.sqrt(252)
print("Setup complete. numpy", np.__version__, "| pandas", pd.__version__)

# %% [markdown]
# ### Data loading, with a fixture and a synthetic fallback
#
# Every series below follows the same three-step rule. It loads from a small committed Parquet fixture if one is present. If the fixture is missing and the network is up, it fetches live and caches the result. If both fail, it falls back to a clearly labelled synthetic series. That last branch is what lets this notebook run in an offline grader.
#
# The synthetic fallbacks are built to have the *qualitative* properties each section needs: a heavy-tailed daily return, a tick stream with realistic clustering. The teaching still lands. Each fallback prints a loud `SYNTHETIC FALLBACK` banner, so a reader is never misled about what they are seeing.

# %%
# --- Loaders -----------------------------------------------------------------
def _synthetic_banner(what: str):
    print(f"  [SYNTHETIC FALLBACK] {what}: live fetch and fixture both unavailable; "
          "using a labelled synthetic series.")


def load_btc_daily() -> pd.DataFrame:
    """BTC daily close and volume, 2018-2024. Fixture -> live -> synthetic."""
    fix = DATA / "29_btc_daily.parquet"
    if fix.exists():
        return pd.read_parquet(fix)
    try:
        df = get_klines("BTCUSDT", interval="1d", start="2018-01-01",
                        end="2024-12-31", use_cache=True)[["close", "volume"]]
        df.to_parquet(fix); return df
    except Exception:
        _synthetic_banner("BTC daily")
        rng = np.random.default_rng(0)
        n = 2557
        idx = pd.date_range("2018-01-01", periods=n, freq="D", tz="UTC")
        # Student-t shocks give the heavy tails real crypto returns have.
        r = rng.standard_t(4, n) * 0.035
        close = 14000 * np.exp(np.cumsum(r))
        vol = np.abs(rng.normal(3e4, 1e4, n))
        return pd.DataFrame({"close": close, "volume": vol}, index=idx)


def load_spy_daily() -> pd.DataFrame:
    """SPY daily close and volume, 2010-2024. Fixture -> live -> synthetic."""
    fix = DATA / "29_spy_daily.parquet"
    if fix.exists():
        return pd.read_parquet(fix)
    try:
        import yfinance as yf
        df = yf.download("SPY", start="2010-01-01", end="2024-12-31",
                         interval="1d", progress=False, auto_adjust=True)
        df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]
        df = df[["close", "volume"]].dropna()
        df.index = pd.to_datetime(df.index, utc=True)
        df.to_parquet(fix); return df
    except Exception:
        _synthetic_banner("SPY daily")
        rng = np.random.default_rng(1)
        n = 3773
        idx = pd.bdate_range("2010-01-04", periods=n, tz="UTC")
        r = rng.standard_t(6, n) * 0.011 + 0.0003     # equities: lighter tails, small drift
        close = 110 * np.exp(np.cumsum(r))
        vol = np.abs(rng.normal(8e7, 2e7, n))
        return pd.DataFrame({"close": close, "volume": vol}, index=idx)


def load_btc_ticks() -> pd.DataFrame:
    """One clean hour of BTC aggregated trades (tick stream). Fixture -> synthetic.

    We do not fetch live here by default: the live aggTrades window is non-deterministic,
    so the committed fixture is the canonical source. The synthetic fallback reproduces
    trade clustering and a gently trending price so the VWAP skew demo still works.
    """
    fix = DATA / "29_btc_aggtrades.parquet"
    if fix.exists():
        return pd.read_parquet(fix)
    _synthetic_banner("BTC aggTrades")
    rng = np.random.default_rng(2)
    # ~28k trades over one hour, clustered (bursty) arrivals, mild drift.
    n = 28000
    base = pd.Timestamp("2024-12-01 23:00:00", tz="UTC")
    # inter-arrival times from an exponential gives Poisson-like clustering
    dt = rng.exponential(3600.0 / n, n).cumsum()
    dt = dt / dt[-1] * (3600 - 1e-3)               # scale to fill the hour
    ts = base + pd.to_timedelta(dt, unit="s")
    price = 96000 + np.cumsum(rng.normal(0, 1.5, n))
    qty = rng.gamma(1.2, 0.02, n)                  # right-skewed trade sizes
    maker = rng.random(n) < 0.5
    return pd.DataFrame({"ts": ts, "price": price, "qty": qty, "buyer_maker": maker})


btc = load_btc_daily()
spy = load_spy_daily()
print(f"BTC daily : {len(btc):,} rows, {btc.index[0].date()} -> {btc.index[-1].date()}")
print(f"SPY daily : {len(spy):,} rows, {spy.index[0].date()} -> {spy.index[-1].date()}")

# %% [markdown]
# ## 29.1 The selection-bias battery: PSR, DSR and PBO
#
# A backtest is a sweepstake you ran without admitting it. Forty colleagues each pick a football score at random; one of them wins and announces they have "an eye for the game". The claim is absurd because somebody had to win. The right question is not "did this person win" but "did they win by more than the luckiest of forty random guessers would be expected to". The selection-bias battery is the set of tools that asks that question: how good is this result, given how many tickets I bought?
#
# Three instruments, in increasing sophistication. The **probabilistic Sharpe ratio (PSR)** converts a Sharpe estimate into a probability that the true Sharpe clears a benchmark, accounting for the sample length and the non-normality of returns. The **deflated Sharpe ratio (DSR)** is the PSR evaluated against a benchmark that is itself raised to reflect how many strategies you tried. The **probability of backtest overfitting (PBO)** sidesteps formulas entirely: by resampling, it measures how often your in-sample best becomes an out-of-sample dud.

# %% [markdown]
# ### The Sharpe ratio is an estimate, so it has error bars
#
# Two strategies can post an identical Sharpe ratio yet represent radically different amounts of evidence. One ran for three years with well-behaved returns; the other ran for six months with a fat left tail. The Sharpe number cannot tell them apart. The **probabilistic Sharpe ratio (PSR)**, from Bailey and López de Prado (2012), solves this by converting the Sharpe estimate into a probability statement: **what is the probability that the true Sharpe exceeds some benchmark `SR*`, given the estimate, the sample size, and the shape of the returns?**
#
# The foundation is Lo (2002)'s standard error of the Sharpe under returns that may be skewed and heavy-tailed. Plugging it into a normal CDF gives:
#
# $$
# \text{PSR}(\widehat{SR}^*) = \Phi\!\left(
#   \frac{(\widehat{SR} - \widehat{SR}^*)\,\sqrt{T-1}}
#        {\sqrt{1 - \gamma_3\,\widehat{SR} + \tfrac{\gamma_4-1}{4}\,\widehat{SR}^2}}
# \right)
# $$
#
# where each term means:
#
# | Symbol | Meaning |
# |--------|-------|
# | $\widehat{SR}$ | Per-observation sample Sharpe ratio (not annualised), $\bar{r}/\hat{\sigma}$ |
# | $\widehat{SR}^*$ | Benchmark: the minimum Sharpe the strategy must beat (often 0) |
# | $T$ | Number of return observations in the sample |
# | $\gamma_3$ | Sample skewness of returns (negative = left tail, rare blow-ups) |
# | $\gamma_4$ | Sample *non-excess* kurtosis (how much weight sits in the tails; 3.0 for a normal, higher = fatter tails) |
# | $\Phi(\cdot)$ | Standard normal CDF |
#
# Read the formula in two halves. The numerator grows with the gap $\widehat{SR} - \widehat{SR}^*$ and with sample length $T$: more data, more confidence. The denominator is the adjusted standard error of the Sharpe. It grows when returns are left-skewed ($\gamma_3 < 0$, so $-\gamma_3\widehat{SR} > 0$ for positive $\widehat{SR}$) or fat-tailed ($\gamma_4$ large). That correctly penalises a Sharpe earned by a strategy that sells insurance and blows up rarely. A Sharpe of 1.5 from a smooth equity curve and a Sharpe of 1.5 from a series with one enormous lucky month are not the same evidence, and the PSR knows it.

# %%
# --- PSR and the Sharpe standard error ---------------------------------------
def sharpe_per_obs(returns: np.ndarray) -> float:
    """Per-observation (not annualised) Sharpe ratio."""
    r = np.asarray(returns, dtype=float)
    sd = r.std(ddof=1)
    return r.mean() / sd if sd > 0 else 0.0


def probabilistic_sharpe_ratio(returns: np.ndarray, sr_benchmark: float = 0.0) -> float:
    """PSR: probability the true (per-obs) Sharpe exceeds sr_benchmark.

    sr_benchmark is in per-observation units, the same units as sharpe_per_obs.
    Uses the skewness/kurtosis-adjusted standard error of Bailey & Lopez de Prado (2012).
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    T = len(r)
    if T < 3:
        return np.nan
    sr = sharpe_per_obs(r)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)            # non-excess kurtosis (3.0 for normal)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    if denom <= 0:
        return np.nan
    z = (sr - sr_benchmark) * np.sqrt(T - 1) / denom
    return float(stats.norm.cdf(z))


# %% [markdown]
# **Synthetic first: the same Sharpe, three different levels of confidence.** We build three return series, all with an annualised Sharpe of exactly 1.0 by construction, but with different sample lengths and tail shapes. Sample size is the dominant lever on the PSR: a short sample cannot be confident, whatever its Sharpe. Tail shape is a secondary adjustment, working through the standard error. So we expect identical Sharpes to give very different PSRs, with the short sample punished hardest and the long heavy-tailed sample in between.

# %%
# --- SYNTHETIC: PSR separates equal Sharpes by sample and tail shape ----------
rng = np.random.default_rng(7)
TARGET_SR_OBS = 1.0 / np.sqrt(252)                   # per-day Sharpe matching SR_ann = 1.0


def force_sharpe(shape_draw: np.ndarray, target_sr_obs: float) -> np.ndarray:
    """Affine-rescale a draw so its SAMPLE per-obs Sharpe equals the target exactly,
    leaving its skewness and kurtosis untouched. This lets us hold the headline Sharpe
    fixed and vary only sample size and tail shape."""
    z = (shape_draw - shape_draw.mean()) / shape_draw.std(ddof=1)   # mean 0, unit sd
    return z + target_sr_obs                                         # mean = SR (sd = 1)


# A: long sample, near-normal returns
A = force_sharpe(rng.normal(0, 1, 2000), TARGET_SR_OBS)
# B: short sample, near-normal returns
B = force_sharpe(rng.normal(0, 1, 150), TARGET_SR_OBS)
# C: medium sample, strongly left-skewed and heavy-tailed (sells insurance, rare blow-ups)
C = force_sharpe(-rng.gamma(1.0, 1.0, 600), TARGET_SR_OBS)
for name, series in [("A long & normal", A), ("B short & normal", B),
                     ("C medium & heavy-tail", C)]:
    sr_ann = sharpe_per_obs(series) * np.sqrt(252)
    g3, g4 = stats.skew(series), stats.kurtosis(series, fisher=False)
    psr0 = probabilistic_sharpe_ratio(series, 0.0)
    print(f"{name:22s}: SR_ann={sr_ann:5.2f}  T={len(series):4d}  "
          f"skew={g3:6.2f}  kurt={g4:5.2f}  PSR(>0)={psr0:.3f}")

# %% [markdown]
# ### Visualising PSR: how confidence builds with time, and falls with fat tails
#
# Before running any real data, it is worth seeing the PSR equation in purely geometric terms. Fix the annualised Sharpe at 1.0 and the benchmark at 0, then ask two questions. As the observation count T grows from 50 to 2000 daily observations (roughly two months to eight years), how fast does PSR rise? And how do fat tails shift the whole curve down?
#
# Three curves: normally distributed returns (kurtosis = 3), moderate fat tails (kurtosis = 6, roughly what you see in crypto daily returns), and extreme fat tails (kurtosis = 12, a strategy with occasional very large returns). Kurtosis acts as a permanent downward shift because it lives in the denominator of the z-statistic: fatter tails mean the same Sharpe is harder to distinguish from noise.

# %%
# --- CHART: PSR vs T for three kurtosis levels (concept-builder) --------------
T_grid = np.arange(50, 2001, 10)
SR_OBS = 1.0 / np.sqrt(252)      # SR_ann=1.0 as per-observation equivalent
SKEW = 0.0                         # neutral skew so we isolate the kurtosis effect

def psr_formula(sr_hat, sr_star, T, g3, g4):
    """Direct application of the PSR formula for a grid -- no scipy required."""
    denom = np.sqrt(1 - g3 * sr_hat + (g4 - 1) / 4 * sr_hat ** 2)
    z = (sr_hat - sr_star) * np.sqrt(T - 1) / denom
    return stats.norm.cdf(z)

kurtosis_scenarios = [
    (3.0,  "Normal (kurtosis=3)",          PALETTE["blue"]),
    (6.0,  "Moderate fat tails (kurt=6)",  PALETTE["amber"]),
    (12.0, "Extreme fat tails (kurt=12)",  PALETTE["red"]),
]

fig, ax = plt.subplots(figsize=(10, 4.8))
for g4, label, col in kurtosis_scenarios:
    psr_vals = psr_formula(SR_OBS, 0.0, T_grid, SKEW, g4)
    ax.plot(T_grid, psr_vals, color=col, linewidth=1.9, label=label)

ax.axhline(0.95, color=PALETTE["grey"], linestyle=":", linewidth=1.2,
           label="0.95 confidence threshold")
ax.axhline(0.50, color=PALETTE["grey"], linestyle="--", linewidth=0.9,
           label="0.50 coin-flip")
ax.set_xlabel("Observations T (daily bars)")
ax.set_ylabel("PSR (probability true SR > 0)")
ax.set_ylim(0, 1.02)
ax.legend(fontsize=9.5)
panel(ax, "PSR vs sample size: fixed SR_ann=1.0, three kurtosis levels")
gtitle(fig, "Concept chart: PSR grows with T, falls with fat tails (illustrative, SR_ann=1.0)")
save(fig, "29_psr_vs_T.png"); plt.show()

print("Key thresholds (SR_ann=1.0, zero skew):")
for g4, label, _ in kurtosis_scenarios:
    psr_grid = psr_formula(SR_OBS, 0.0, T_grid, SKEW, g4)
    t95 = T_grid[np.argmax(psr_grid >= 0.95)]
    print(f"  {label}: PSR passes 0.95 at T={t95} obs "
          f"(~{t95/252:.1f} yrs daily, ~{t95/365:.1f} yrs crypto)")

# %% [markdown]
# **Fat tails impose a permanent downward shift on the PSR curve.** All three curves rise monotonically as T grows -- more data always helps -- but the fat-tailed curves sit permanently lower.
#
# For a normally distributed strategy with SR_ann=1.0, you cross PSR=0.95 after roughly 690 daily observations (~2.7 years of equity data, or ~1.9 years of crypto data). For a crypto-realistic, moderately fat-tailed strategy the penalty at SR_ann=1.0 is modest. For an extreme tail strategy (high excess kurtosis) the threshold shifts only slightly higher, by roughly 10 observations in this chart. At any fixed T the fat-tailed strategy has lower confidence than its normally distributed counterpart.
#
# > **What to look for.** For a strategy with a plausible annualised Sharpe in the 0.7-1.5 range, PSR < 0.90 is normal for any sample under 100 to 150 daily observations.
# >
# > If you see PSR > 0.99 on a 60-day backtest, check your kurtosis input: either the returns are implausibly smooth, or there is a bug. The PSR is most useful as an early-stopping guide: run your live strategy until PSR(>0) crosses 0.95, and only then start scaling.

# %% [markdown]
# ### Minimum track record length: how long until I can be confident?
#
# The PSR answers "given my track record so far, how confident am I?". Its natural companion is the **minimum track record length (MTRL)**: "how long do I need to run this strategy at Sharpe SR_hat to reach PSR(SR*) = c?" Bailey and López de Prado (2012) derive the closed form by inverting the PSR equation for T:
#
# $$
# \text{MTRL}(\widehat{SR}, \widehat{SR}^*, c) = 1 +
# \left(\frac{\Phi^{-1}(c)}{\widehat{SR} - \widehat{SR}^*}\right)^2
# \Bigl(1 - \gamma_3\,\widehat{SR} + \tfrac{\gamma_4-1}{4}\,\widehat{SR}^2\Bigr)
# $$
#
# where each term means:
#
# | Symbol | Meaning |
# |--------|---------|
# | $\widehat{SR}$ | Estimated per-obs Sharpe ratio of the strategy |
# | $\widehat{SR}^*$ | Benchmark the strategy must beat (e.g. 0, or the DSR's SR*) |
# | $c$ | Target confidence level, e.g. 0.95 |
# | $\Phi^{-1}(c)$ | Normal quantile at confidence $c$: $\Phi^{-1}(0.95) \approx 1.645$ |
# | $\gamma_3, \gamma_4$ | Skewness and non-excess kurtosis of strategy returns |
#
# MTRL is the minimum number of *observations* (at the same frequency as SR is measured) before you can claim PSR $\geq c$ at the given Sharpe. It answers the practitioner's question: "when can I start scaling this strategy?"

# %%
# --- Minimum Track Record Length (MTRL) -- function and generic table ---------
def min_track_record_length(sr_hat_obs: float, sr_star_obs: float, confidence: float,
                             g3: float, g4: float) -> float:
    """MTRL: minimum observations needed for PSR(sr_star) >= confidence.

    All SR arguments are per-observation (not annualised). g4 is non-excess kurtosis.
    Returns np.inf if the strategy cannot reach confidence (e.g. sr_hat <= sr_star).
    """
    if sr_hat_obs <= sr_star_obs:
        return np.inf
    z_c = stats.norm.ppf(confidence)
    se2 = 1 - g3 * sr_hat_obs + (g4 - 1) / 4 * sr_hat_obs ** 2
    if se2 <= 0:
        return np.nan
    return 1 + (z_c / (sr_hat_obs - sr_star_obs)) ** 2 * se2


# Generic MTRL table: vary the annualised Sharpe and the tail shape, target PSR=0.95.
# The BTC MA winner application appears after best_returns is defined, below.
confidence_target = 0.95
mtrl_rows = []
for sr_ann_val in [0.5, 0.75, 1.0, 1.5, 2.0]:
    sr_obs = sr_ann_val / np.sqrt(252)    # convert to per-day
    for label, g3_val, g4_val in [
            ("Normal (g3=0, g4=3)",   0.0, 3.0),
            ("Neg-skew fat-tail (g3=-0.5, g4=6)", -0.5, 6.0),
    ]:
        days = min_track_record_length(sr_obs, 0.0, confidence_target, g3_val, g4_val)
        mtrl_rows.append({
            "SR_ann": sr_ann_val,
            "Tail shape": label,
            "MTRL (days)": int(np.ceil(days)) if np.isfinite(days) else "inf",
            "MTRL (years)": f"{days/365:.1f}" if np.isfinite(days) else "inf",
        })

mtrl_df = pd.DataFrame(mtrl_rows)
print(f"Minimum Track Record Length to reach PSR(>0) = {confidence_target} (daily observations):")
print(mtrl_df.to_string(index=False))

# %% [markdown]
# **High-Sharpe strategies reach confidence much faster.** The MTRL reveals two things that raw Sharpe ratios hide. First, the improvement is quadratic in the Sharpe gap: doubling SR roughly quarters MTRL, because the relationship is inverse-square in the per-observation Sharpe. Second, fat-tailed returns meaningfully increase the waiting time: a negative-skewed, fat-tailed strategy needs roughly 20-45 more daily observations than a normally distributed strategy at the same Sharpe, with the gap largest at lower Sharpe.
#
# > **Key takeaway.** Use MTRL at strategy inception, not at strategy review. Before you trade, ask "how long at this Sharpe before I can be confident the edge is real?" The answer is the minimum live-testing period before you should scale. A strategy with MTRL of 500 days should not be sized up after 90 days, however good the in-sample backtest looks.

# %% [markdown]
# All three series carry an annualised Sharpe of 1.0, yet the probability that the true Sharpe is above zero differs sharply. Series A (long, well-behaved) is near-certain to be genuinely positive. Series B (short) is far less certain: 150 observations is simply not enough to be confident a Sharpe of 1.0 is not noise. Sample size sets the floor on confidence.
#
# Series C (medium length, sharply left-skewed and fat-tailed) sits in between: its heavy kurtosis widens the standard error and pulls the PSR down from where a clean sample of its length would land.
#
# **A subtlety on skew direction is worth getting exactly right.** The denominator of the z-statistic is `sqrt(1 - g3*SR_hat + (g4-1)/4 * SR_hat^2)`. When the strategy has a *positive* Sharpe (`SR_hat > 0`) and is *left-skewed* (`g3 < 0`), the term `-g3*SR_hat` is **positive**. That makes the denominator **larger**, the z-statistic **smaller**, and the PSR **lower**. Left skew therefore *penalises* a positive-Sharpe strategy: it widens the standard error and lowers the PSR. Conversely, right skew (`g3 > 0`) shrinks the denominator and *raises* the PSR.
#
# The intuition: a left-skewed strategy earns its Sharpe by selling insurance and occasionally blowing up, and the PSR recognises the extra estimation uncertainty that tail-blow risk creates. Fat tails (`g4` large) always add to the second term and always widen the standard error. The headline is unchanged: the PSR is the honest Sharpe, carrying sample size and distribution shape with it, and sample size is the biggest lever.
#
# > **Key takeaway.** A Sharpe ratio without a sample size and a tail-shape adjustment is half a number. The PSR is the other half: the probability that the Sharpe is real. Left skew and fat tails both lower the PSR for a positive-Sharpe strategy, and both for the same reason: they make the denominator of the z-statistic larger.

# %% [markdown]
# ### Deflating for the number of trials
#
# **PSR treats each strategy in isolation; it cannot account for the lottery you ran to find this one.** Suppose you tried $N$ independent strategies that all genuinely had zero skill. The *best* of them would still post a positive Sharpe by luck alone, and the size of that lucky best-of-$N$ is predictable. The **deflated Sharpe ratio (DSR)** from Bailey and López de Prado (2014) puts a number on it. First, compute the expected maximum Sharpe under the null:
#
# $$
# \widehat{SR}^* = \sqrt{\widehat{\text{Var}}(SR_N)}\;
#   \Bigl[(1-\gamma)\,\Phi^{-1}\!\left(1-\tfrac{1}{N}\right)
#         + \gamma\,\Phi^{-1}\!\left(1-\tfrac{1}{N\,e}\right)\Bigr]
# $$
#
# where each term means:
#
# | Symbol | Meaning |
# |--------|-------|
# | $N$ | Number of independent strategies tried (the honest trial count) |
# | $\widehat{\text{Var}}(SR_N)$ | Sample variance of per-obs Sharpe ratios across all $N$ trials |
# | $\gamma \approx 0.5772$ | Euler-Mascheroni constant |
# | $\Phi^{-1}(\cdot)$ | Inverse standard normal CDF (the normal quantile function) |
# | $e$ | Euler's number, $\approx 2.718$ |
#
# The **deflated Sharpe ratio is then simply the PSR evaluated against this raised benchmark**: $\text{DSR} = \text{PSR}(\widehat{SR}^*)$. The more strategies you tried ($N$ up), and the more they varied ($\widehat{\text{Var}}$ up), the higher $\widehat{SR}^*$ climbs, and the harder your winner has to work to clear it.
#
# **Independence assumption.** The formula above treats the $N$ strategies as if they were drawn independently. In practice, strategy families built on the same underlying asset -- like the BTC moving-average crossover variants below -- are highly correlated: all 19 variants share the same daily BTC return series. When strategies are correlated, the *effective* $N$ is less than the count of variants. A family of 19 correlated strategies acts like perhaps 5 to 8 independent ones, so using the raw count of 19 understates the true SR* and makes the DSR too optimistic.
#
# This is a real risk in practice. The right response is to use a conservative effective-$N$ estimate, or to flag the DSR below as a best-case (most optimistic) bound for a correlated family.

# %%
# --- DSR machinery -----------------------------------------------------------
EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(n_trials: int, var_sr_trials: float) -> float:
    """Expected maximum (per-obs) Sharpe under the null of zero skill, across n_trials."""
    if n_trials < 2 or var_sr_trials <= 0:
        return 0.0
    e = np.e
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / n_trials * (1.0 / e))
    return np.sqrt(var_sr_trials) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def deflated_sharpe_ratio(best_returns: np.ndarray, all_sharpes_per_obs: np.ndarray) -> dict:
    """DSR for the best strategy, given the per-obs Sharpes of every trial that produced it.

    all_sharpes_per_obs should be the per-observation Sharpe of each of the N strategies
    tried. The benchmark SR* is the expected best-of-N under the null.
    """
    sr_trials = np.asarray(all_sharpes_per_obs, dtype=float)
    n_trials = len(sr_trials)
    var_sr = sr_trials.var(ddof=1) if n_trials > 1 else 0.0
    sr_star = expected_max_sharpe(n_trials, var_sr)
    dsr = probabilistic_sharpe_ratio(best_returns, sr_star)
    return {"n_trials": n_trials, "var_sr_trials": var_sr,
            "sr_star_per_obs": sr_star, "psr_vs_zero": probabilistic_sharpe_ratio(best_returns, 0.0),
            "dsr": dsr}


# %% [markdown]
# **Real data: a family of moving-average crossover strategies on BTC.** A moving-average crossover holds a long position while a fast moving average sits above a slow one, and goes flat otherwise. It has two parameters, the fast and slow windows, so a grid over both is a small but honest example of a parameter search. We build the whole family on BTC daily log returns, lag the signal by one day to avoid look-ahead, and record each variant's Sharpe. The point is not the strategy itself: a long-only trend filter on a sample that contains two large BTC bull runs is flattered by construction. The point is what the DSR does to the winner as we admit to a larger search.

# %%
# --- REAL DATA: build the MA-crossover family on BTC daily --------------------
btc_ret = np.log(btc["close"]).diff().rename("ret")

FAST_GRID = [5, 10, 20, 30, 50]
SLOW_GRID = [50, 100, 150, 200]
combos = [(f, s) for f in FAST_GRID for s in SLOW_GRID if f < s]


def ma_crossover_returns(prices: pd.Series, ret: pd.Series, fast: int, slow: int) -> pd.Series:
    f = prices.rolling(fast).mean()
    s = prices.rolling(slow).mean()
    pos = (f > s).astype(float).shift(1)            # long when fast>slow, acted next day
    return (pos * ret).dropna()


strat_returns = {f"MA{f}x{s}": ma_crossover_returns(btc["close"], btc_ret, f, s)
                 for f, s in combos}
sr_per_obs = {k: sharpe_per_obs(v.values) for k, v in strat_returns.items()}
sr_ann = {k: v * ANN_CRYPTO for k, v in sr_per_obs.items()}

ranked = sorted(sr_ann.items(), key=lambda kv: -kv[1])
print(f"Tried {len(combos)} moving-average crossover variants on BTC daily.")
print("Top 3 by in-sample annualised Sharpe:")
for k, v in ranked[:3]:
    print(f"  {k}: SR_ann = {v:.2f}")
print("Bottom 3:")
for k, v in ranked[-3:]:
    print(f"  {k}: SR_ann = {v:.2f}")

best_name = ranked[0][0]
best_returns = strat_returns[best_name].values
all_sr_obs = np.array(list(sr_per_obs.values()))

# %% [markdown]
# **The three named strategies, and the deflation as trials accumulate.** The task here is to compute the DSR for strategies discovered under different trial counts. We take the in-sample winner and ask: had we honestly admitted to trying 1, 3, 10, or all 19 variants, what would its deflated Sharpe be? The benchmark `SR*` rises with the trial count, so the DSR (the probability the winner beats that benchmark) falls.

# %%
# --- DSR vs trial count for the BTC winner -----------------------------------
# Methodology note on variance estimation: we always estimate Var(SR_trials) from the
# FULL set of strategies (all_sr_obs), and vary only N in expected_max_sharpe(N, ...).
# This is the correct approach: the variance across the whole family represents the spread
# of a realistic search, and the N parameter models how many of those trials you are
# admitting to. Using only the top-N strategies to estimate the variance would
# systematically understate Var (selecting the best subset is a biased upward sample of
# Sharpes and a biased downward sample of variance), making SR* smaller and DSR too
# optimistic.
#
# Edge case: when N==1 the DSR degenerates to the PSR against SR*=0 (no deflation is
# applied when you claim to have run exactly one strategy, because one strategy produces no
# inter-trial variance from which to estimate SR*).
trial_counts = [1, 3, 10, len(combos)]
dsr_rows = []
full_var_sr = all_sr_obs.var(ddof=1)  # estimated from the full set of all strategies
for n in trial_counts:
    if n == 1:
        # Degenerate case: claiming one trial means no inter-trial variance exists.
        # SR* = 0 and DSR = PSR(>0). Documented here so the table is self-consistent.
        var_sr = 0.0
        sr_star = 0.0
    else:
        # Use the full-family variance but scale expected-max by N trials admitted.
        var_sr = full_var_sr
        sr_star = expected_max_sharpe(n, var_sr)
    psr0 = probabilistic_sharpe_ratio(best_returns, 0.0)
    dsr = probabilistic_sharpe_ratio(best_returns, sr_star)
    dsr_rows.append({"trials_admitted": n,
                     "winner_SR_ann": round(sr_ann[best_name], 2),
                     "PSR(>0)": round(psr0, 3),
                     "SR*_ann": round(sr_star * ANN_CRYPTO, 3),
                     "DSR": round(dsr, 3)})
dsr_df = pd.DataFrame(dsr_rows)
print(f"Winner: {best_name}  (in-sample annualised Sharpe {sr_ann[best_name]:.2f})")
print(dsr_df.to_string(index=False))

# %% [markdown]
# ### MTRL applied to the real BTC winner
#
# With `best_returns` now in hand, we can ask the MTRL question for a real strategy. How long would a new quant have needed to run this BTC MA strategy before reaching PSR(>0) = 0.95, and does the actual history already exceed that?

# %%
# --- MTRL for the actual BTC MA winner (applied after best_returns is defined) ---
sr_best_obs = sharpe_per_obs(best_returns)
g3_best = stats.skew(best_returns)
g4_best = stats.kurtosis(best_returns, fisher=False)
mtrl_best = min_track_record_length(sr_best_obs, 0.0, 0.95, g3_best, g4_best)
print(f"Actual BTC MA winner ({best_name}):")
print(f"  SR_ann={sr_ann[best_name]:.2f}, skew={g3_best:.2f}, kurt(non-excess)={g4_best:.2f}")
print(f"  MTRL to PSR(>0) = 0.95: {int(np.ceil(mtrl_best))} days "
      f"({mtrl_best/365:.1f} years)")
print(f"  Actual history: {len(best_returns)} days  "
      f"-- {'above' if len(best_returns) >= mtrl_best else 'BELOW'} MTRL threshold")
print(f"  PSR(>0) with current sample: {probabilistic_sharpe_ratio(best_returns, 0.0):.4f}")
print()
print("Crypto-specific note: the BTC MA family has relatively normal-looking daily returns")
print("(Student-t tails exist but SR_ann is high enough that MTRL is short). A strategy")
print("with SR_ann=0.5 on the same asset would need roughly 3-5x the history to be confident.")

# %%
# --- CHART: PSR/DSR deflation and the trial-count haircut ---------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")

# Left: the Sharpe distribution across all variants, with the winner and SR* marked
all_sr_ann_vals = np.array(list(sr_ann.values()))
axes[0].hist(all_sr_ann_vals, bins=10, color=PALETTE["teal"], edgecolor="white")
axes[0].axvline(sr_ann[best_name], color=PALETTE["blue"], linewidth=1.8,
                label=f"winner ({sr_ann[best_name]:.2f})")
sr_star_full = expected_max_sharpe(len(combos), all_sr_obs.var(ddof=1)) * ANN_CRYPTO
axes[0].axvline(sr_star_full, color=PALETTE["red"], linewidth=1.8, linestyle="--",
                label=f"SR* expected best-of-{len(combos)} ({sr_star_full:.2f})")
axes[0].legend(fontsize=8.5)
axes[0].set_xlabel("Annualised Sharpe")
panel(axes[0], "In-sample Sharpe across 19 MA variants")

# Right: DSR falling as we admit to more trials
axes[1].plot(dsr_df["trials_admitted"], dsr_df["DSR"], color=PALETTE["blue"],
             linewidth=1.8, marker="o", markersize=6)
axes[1].axhline(0.95, color=PALETTE["green"], linestyle=":", linewidth=1.2,
                label="0.95 confidence")
axes[1].axhline(0.5, color=PALETTE["amber"], linestyle=":", linewidth=1.2,
                label="0.50 coin-flip")
axes[1].set_xscale("log")
axes[1].set_xticks(trial_counts); axes[1].set_xticklabels(trial_counts)
axes[1].set_xlabel("Number of trials admitted"); axes[1].set_ylabel("Deflated Sharpe (DSR)")
axes[1].set_ylim(0, 1.02); axes[1].legend(fontsize=8.5)
panel(axes[1], "DSR falls as the honest trial count rises")

gtitle(fig, "Deflated Sharpe ratio: the trial-count haircut (BTC daily, real data)")
save(fig, "29_dsr_deflation.png"); plt.show()

# %% [markdown]
# **DSR falls as admitted trials rise -- but only as far as the evidence justifies.** The left panel shows the winner sitting above the pack; the expected best-of-19 under pure noise (`SR*`, red dashed) climbs a meaningful way up towards it as trials accumulate. The right panel is the lesson: the benchmark the winner must beat rises with every trial admitted. `SR*` annualised is 0 at one trial (the degenerate case, where a single admitted strategy implies no inter-trial variance), rising to 0.13 at three trials and nearly 0.3 at nineteen. So the DSR falls.
#
# Here it falls only modestly, from about 0.998 to 0.983, because a Sharpe of 1.08 measured over more than 2500 days is strong evidence that survives a 19-trial haircut. That is the honest outcome for a long sample with a clear in-sample winner, and it is worth seeing: the DSR is often caricatured as always destroying results.
#
# It does not. It destroys *weak* results found by *wide* searches. Halve the sample, or pick a winner only marginally above the pack, and the same machinery would push the DSR towards the coin-flip line. The deflation you get is the deflation your evidence and your honesty jointly earn.
#
# Crypto-specifically: trend filters on BTC are flattered by a sample dominated by two large bull markets, so the in-sample Sharpe near 1.0 is partly a market-beta artefact, not a market-neutral edge. The DSR does not fix that, because it is about selection, not beta. This is why the regime-bucketing and cost checks of Module 19 remain necessary alongside it.
#
# > **What to look for.** Read the DSR as a probability. **DSR > 0.95** is the conventional bar for "this survives the selection I admit to". **DSR between 0.5 and 0.95** is borderline: the result is plausible but not established, and you should either gather more out-of-sample data or admit you are not confident. **DSR < 0.5** means the winner is no better than the luckiest of your trials under the null, i.e. probably data-mined. The single most common mistake is under-counting trials: every parameter you swept, every feature you dropped, and every variant a colleague tried on the same data counts towards `N`.

# %% [markdown]
# ### PBO: how often does the in-sample winner lose out of sample?
#
# If your selection procedure has no predictive power, the in-sample best is a coin flip out of sample. The **probability of backtest overfitting (PBO)** measures exactly how often that happens. Across many splits of history, how often is the strategy that looked best *in sample* worse than the median strategy *out of sample*? A PBO near 0.5 means your selection process has no predictive power. A PBO near 0 means the in-sample best reliably stays good.
#
# **The method: combinatorially symmetric cross-validation (CSCV)**, from Bailey, Borwein, López de Prado and Zhu (2017). A single train/test split gives you one fragile verdict. CSCV instead uses *all* symmetric splits of the timeline and is therefore far harder to fool. The recipe:
#
# 1. Lay out a matrix `M` of shape `T x N`: `T` time periods (rows) by `N` strategies (columns). Each cell is that strategy's return in that period.
# 2. Split the `T` rows into `S` contiguous, equal blocks (we use `S = 10`).
# 3. For every way of choosing `S/2` blocks as the in-sample (IS) set, with the remaining `S/2` as out-of-sample (OOS), find the strategy with the best IS Sharpe, then look up its *rank* among all strategies OOS.
# 4. Convert that OOS rank to a relative rank `omega` in (0, 1) and its logit `lambda = ln(omega / (1 - omega))`. The PBO is the fraction of splits where the IS winner landed in the bottom half OOS (`omega < 0.5`).
#
# The distribution of `lambda` across all splits is itself diagnostic: centred well above zero means the IS winner reliably stays strong; centred near zero means selection is worthless.

# %%
# --- CSCV / PBO implementation -----------------------------------------------
def cscv_pbo(perf_matrix: np.ndarray, n_splits: int = 10) -> dict:
    """Probability of backtest overfitting via combinatorially symmetric CV.

    perf_matrix: T x N array of per-period returns (rows=time, cols=strategies).
    Returns the PBO, the array of logits lambda, and the count of splits evaluated.
    """
    M = np.asarray(perf_matrix, dtype=float)
    T, N = M.shape
    block = T // n_splits
    M = M[:block * n_splits]                         # trim so blocks are equal
    blocks = [M[i * block:(i + 1) * block] for i in range(n_splits)]
    half = n_splits // 2

    def sharpe_cols(X):
        sd = X.std(axis=0, ddof=1)
        return np.where(sd > 0, X.mean(axis=0) / sd, 0.0)

    logits, n_below, total = [], 0, 0
    for combo in combinations(range(n_splits), half):
        is_idx = list(combo)
        oos_idx = [i for i in range(n_splits) if i not in combo]
        IS = np.vstack([blocks[i] for i in is_idx])
        OOS = np.vstack([blocks[i] for i in oos_idx])
        is_sr = sharpe_cols(IS)
        oos_sr = sharpe_cols(OOS)
        n_star = int(np.argmax(is_sr))               # IS winner
        oos_ranks = stats.rankdata(oos_sr)           # 1=worst .. N=best
        omega = oos_ranks[n_star] / (N + 1)          # relative OOS rank in (0,1)
        omega = min(max(omega, 1e-6), 1 - 1e-6)
        logits.append(np.log(omega / (1 - omega)))
        if omega < 0.5:
            n_below += 1
        total += 1
    return {"pbo": n_below / total, "logits": np.array(logits), "n_splits_evaluated": total}


# %% [markdown]
# **Synthetic first: noise should give PBO near 0.5, a real edge near 0.** We build two performance matrices. The first is `N` pure-noise strategies, each with zero true Sharpe; selecting the in-sample best should be useless, so PBO should land near 0.5. The second is the same but with one strategy carrying a persistent edge; CSCV should reliably pick it, so PBO should collapse towards 0.

# %%
# --- SYNTHETIC: PBO under noise vs a genuine edge -----------------------------
rng_pbo = np.random.default_rng(0)                    # dedicated generator for reproducibility
T_syn, N_syn = 1200, 20

# A single CSCV run is itself a noisy estimate of PBO, so we average over several
# independent all-noise matrices for the headline figure, and keep one run for the
# logit histogram below.
noise_pbos = []
for _ in range(25):
    M = rng_pbo.normal(0, 0.01, (T_syn, N_syn))
    noise_pbos.append(cscv_pbo(M, n_splits=10)["pbo"])
M_noise = rng_pbo.normal(0, 0.01, (T_syn, N_syn))
res_noise = cscv_pbo(M_noise, n_splits=10)            # one run, for the histogram

M_real = rng_pbo.normal(0, 0.01, (T_syn, N_syn))
M_real[:, 0] += 0.0045                                # one column with a real edge
res_real = cscv_pbo(M_real, n_splits=10)

print(f"All-noise matrices  : mean PBO over 25 draws = {np.mean(noise_pbos):.3f} "
      f"(expected ~0.5), single-run range "
      f"[{min(noise_pbos):.2f}, {max(noise_pbos):.2f}]")
print(f"One-real-edge matrix: PBO = {res_real['pbo']:.3f}  (expected ~0)")

# %% [markdown]
# **The all-noise PBO lands near 0.5 when averaged over many draws -- selecting the in-sample best is no better than a coin flip when no strategy has skill.** That is the correct verdict for a baseline where nothing has skill. Note the single-run range printed alongside it: one CSCV run on 20 strategies is itself a noisy estimate, so a single PBO near 0.4 or 0.6 on genuinely skill-free strategies is well within expectation. The one-real-edge matrix yields a PBO close to 0: the genuine strategy is reliably identified in-sample and stays on top out-of-sample. CSCV distinguishes the two without ever being told which is which.

# %%
# --- REAL DATA: PBO of the BTC MA-crossover family ----------------------------
# Align all strategy return series on a common index, then build the T x N matrix.
strat_df = pd.DataFrame(strat_returns).dropna()
M_btc = strat_df.values
res_btc = cscv_pbo(M_btc, n_splits=10)
print(f"BTC MA-crossover family: {strat_df.shape[1]} strategies, {strat_df.shape[0]} aligned days")
print(f"PBO = {res_btc['pbo']:.3f}  across {res_btc['n_splits_evaluated']} symmetric splits")
print(f"Median logit lambda = {np.median(res_btc['logits']):.2f}  "
      "(>0 means IS winner tends to stay above median OOS)")

# %%
# --- CHART: PBO logit distributions -------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), sharey=True, layout="constrained")
for ax, res, ttl, c in [
        (axes[0], res_noise, f"All noise: mean PBO={np.mean(noise_pbos):.2f}", PALETTE["red"]),
        (axes[1], res_real,  f"One real edge: PBO={res_real['pbo']:.2f}", PALETTE["green"]),
        (axes[2], res_btc,   f"BTC MA family: PBO={res_btc['pbo']:.2f}", PALETTE["blue"])]:
    ax.hist(res["logits"], bins=20, color=c, edgecolor="white", alpha=0.85)
    ax.axvline(0, color=PALETTE["ink"], linewidth=1.2, linestyle="--")
    ax.set_xlabel("logit lambda (OOS rank of IS winner)")
    panel(ax, ttl)
axes[0].set_ylabel("Count of splits")
gtitle(fig, "Probability of backtest overfitting via CSCV (synthetic, then real BTC)")
save(fig, "29_pbo_cscv.png"); plt.show()

# %% [markdown]
# **A low PBO from a bull-heavy BTC trend filter reflects shared beta, not market-neutral skill.** The noise panel piles up around `lambda = 0` (the IS winner is a coin flip OOS); the real-edge panel sits firmly to the right of zero (the IS winner stays good OOS).
#
# The BTC panel is the interesting one to read on your own run. A trend filter on a bull-heavy BTC sample tends to produce a *low* PBO, not because the rule is clever but because all variants share the same long-BTC exposure. Whichever looks best in-sample is highly correlated with the others, so it stays middling-to-good out-of-sample.
#
# That is a subtle but important caveat: **a low PBO confirms your selection is not pure overfitting, but it does not confirm the strategy has a market-neutral edge**. The MA family's apparent robustness is mostly shared beta to a rising market. Crypto-specifically, this beta-masquerading-as-skill pattern is acute in crypto, where a single dominant market factor drives most assets. Always pair a PBO with a regime split (Module 19) and a market-neutral benchmark before concluding you have alpha.
#
# > **What to look for.** **PBO below ~0.2** is encouraging: the in-sample selection generalises. **PBO around 0.5** is the data-mining signature: your search has no predictive power and the reported backtest is the luckiest split. **PBO above 0.5** is worse than useless: the in-sample best is *systematically* an out-of-sample loser, which happens when the strategy fits transient noise that then mean-reverts. Pair the PBO with the logit histogram: a tight distribution far from zero is stronger evidence than a wide one that merely averages above zero.
#
# > **Key takeaway.** PSR tells you if one Sharpe is real; DSR tells you if the *best of N* is real; PBO tells you if your *selection procedure* generalises at all. Report all three, and report the true `N`. A backtest that omits its trial count is not a result, it is an advertisement.

# %% [markdown]
# ## 29.2 Leakage-proof scaling: the scaler that reads the future
#
# Fitting a feature scaler on the whole dataset before splitting into train and test is like grading this year's exam on a curve built partly from next year's students. The parameters look beautifully calibrated until next year arrives and the curve is wrong. The scaler's parameters (means, standard deviations, minima, maxima, quantile boundaries) are fitted using the test rows, so every training example has quietly "seen" the test set's distribution.
#
# This is the single most common machine-learning leak in market research, and it has a nasty property: it is invisible. The code looks clean, the model trains, the test score is reported, and nobody notices that `scaler.fit(X)` ran before `train_test_split`. The fix is mechanical and unglamorous: **the scaler is part of the model, so it must be fitted only on training data and applied unchanged to test data**, every fold, every time.
#
# What follows: a synthetic demonstration where the leak is large and visible; the same check on real BTC and SPY return prediction; and the correct pipeline that makes the leak structurally impossible.

# %% [markdown]
# ### Synthetic: when the leak is large
#
# The leak bites hardest when three things line up:
#
# 1. A **scale-sensitive model** -- here a support vector regressor, whose RBF kernel is built from distances.
# 2. A **scaler whose parameters are sensitive to extremes** -- here min-max, which is set by the single largest and smallest values.
# 3. A **future regime the training era never saw** -- here, large outliers that appear only in the test block, as a later volatility spike would.
#
# A full-sample min-max scaler lets those future outliers compress all the in-distribution training data into a narrow band. The model's apparent test score is flattered because the scaler already knew how big the future would get.

# %%
# --- SYNTHETIC: a min-max scaler that reads future outliers (illustrative) ----
from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score

rng = np.random.default_rng(5)
n_syn, p_syn = 600, 4
Xs = rng.normal(0, 1, (n_syn, p_syn))
beta_syn = np.array([1.0, -0.8, 0.5, 0.0])
ys = Xs @ beta_syn + rng.normal(0, 1.0, n_syn)
split = 400
# Inject extreme values only in the TEST era (a later vol spike / fat tail).
X_test_block = Xs[split:].copy()
X_test_block[::20] *= 12.0
Xs[split:] = X_test_block
Xtr_s, Xte_s = Xs[:split], Xs[split:]
ytr_s, yte_s = ys[:split], ys[split:]


def fit_score(leaky: bool) -> float:
    if leaky:
        scaler = MinMaxScaler().fit(np.vstack([Xtr_s, Xte_s]))   # LEAK: fit on train+test
    else:
        scaler = MinMaxScaler().fit(Xtr_s)                       # clean: fit on train only
    Xtr_t = scaler.transform(Xtr_s)
    Xte_t = scaler.transform(Xte_s)
    model = SVR(C=10, gamma="scale").fit(Xtr_t, ytr_s)
    return r2_score(yte_s, model.predict(Xte_t))


r2_leaky_syn = fit_score(leaky=True)
r2_clean_syn = fit_score(leaky=False)
print(f"Synthetic OOS R^2 with leaky full-sample scaler : {r2_leaky_syn:.4f}")
print(f"Synthetic OOS R^2 with clean train-only scaler   : {r2_clean_syn:.4f}")
print(f"Inflation from the leak: {r2_leaky_syn - r2_clean_syn:+.4f} R^2")

# %% [markdown]
# **The leaky scaler reports a higher OOS R^2. That gap is pure fiction.** It is performance the model could not have achieved live, because live it would not have known the size of the future outliers when it normalised today's features. The number you would have published (the leaky one) is the number you would never reproduce in production.
#
# > **Key takeaway.** Leakage does not always flatter (Module 19 showed a leak that *hurt* a backtest), but a scaler leak usually does, because the model gets a normalisation it could not have computed in real time. The direction is unpredictable; the dishonesty is guaranteed.

# %% [markdown]
# ### Real data: the leak on BTC and SPY return prediction
#
# Now the same experiment on real next-day return prediction, on BTC (crypto) and SPY (equities), using a proper **expanding-window walk-forward**: at each fold the scaler and model are fitted on all data up to the fold, then applied to the unseen fold. We compare fitting the scaler once on the full sample (leaky) against refitting it on each training window (clean). The features are lagged returns, a short realised-volatility term, and a trend-distance term, all lagged so the features themselves carry no look-ahead.

# %%
# --- Feature construction (point-in-time) ------------------------------------
def make_features(prices: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Lagged-return / vol / trend features predicting next-day log return.
    Every feature uses only past data (explicit .shift), so the only leakage we are
    studying is the SCALER leak, not feature look-ahead."""
    ret = np.log(prices).diff()
    feats = pd.DataFrame(index=prices.index)
    for k in [1, 2, 3, 5, 10]:
        feats[f"ret_lag{k}"] = ret.shift(k)
    feats["vol20"] = ret.rolling(20).std().shift(1)
    feats["trend60"] = (np.log(prices) - np.log(prices).rolling(60).mean()).shift(1)
    target = ret                                     # next-day return (features are lagged)
    df = pd.concat([feats, target.rename("y")], axis=1).dropna()
    return df.drop(columns="y"), df["y"]


def walk_forward_scaler_test(prices: pd.Series, n_folds: int = 8,
                             ann: float = ANN_CRYPTO) -> dict:
    """Expanding-window walk-forward. Returns per-fold OOS R^2 for leaky vs clean scaling."""
    X, y = make_features(prices)
    n = len(X)
    start = n // 3
    size = (n - start) // n_folds
    full_scaler = StandardScaler().fit(X.values)     # LEAK: fitted on the whole sample
    r2_leaky, r2_clean = [], []
    for k in range(n_folds):
        te0 = start + k * size
        te1 = te0 + size if k < n_folds - 1 else n
        Xtr, ytr = X.iloc[:te0], y.iloc[:te0]
        Xte, yte = X.iloc[te0:te1], y.iloc[te0:te1]
        # Leaky: transform with the full-sample scaler
        m1 = Ridge(alpha=10.0).fit(full_scaler.transform(Xtr.values), ytr.values)
        r2_leaky.append(r2_score(yte.values, m1.predict(full_scaler.transform(Xte.values))))
        # Clean: refit the scaler on the training window only
        sc = StandardScaler().fit(Xtr.values)
        m2 = Ridge(alpha=10.0).fit(sc.transform(Xtr.values), ytr.values)
        r2_clean.append(r2_score(yte.values, m2.predict(sc.transform(Xte.values))))
    return {"r2_leaky": np.array(r2_leaky), "r2_clean": np.array(r2_clean),
            "n_features": X.shape[1], "n_obs": n}


res_btc_scaler = walk_forward_scaler_test(btc["close"], ann=ANN_CRYPTO)
res_spy_scaler = walk_forward_scaler_test(spy["close"], ann=ANN_EQUITY)
for label, res in [("BTC", res_btc_scaler), ("SPY", res_spy_scaler)]:
    gap = res["r2_leaky"].mean() - res["r2_clean"].mean()
    print(f"{label}: mean OOS R^2  leaky={res['r2_leaky'].mean():+.5f}  "
          f"clean={res['r2_clean'].mean():+.5f}  gap={gap:+.5f}  "
          f"({res['n_obs']} obs, {res['n_features']} features)")

# %%
# --- CHART: the synthetic leak (large) and the real leak (small) --------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")

# Left: synthetic, leak is large and visible
axes[0].bar([0, 1], [r2_clean_syn, r2_leaky_syn],
            color=[PALETTE["blue"], PALETTE["red"]], width=0.6, alpha=0.9)
axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["clean\n(train-only)", "leaky\n(train+test)"])
axes[0].set_ylabel("Out-of-sample R^2")
for x, v in [(0, r2_clean_syn), (1, r2_leaky_syn)]:
    axes[0].text(x, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
panel(axes[0], "Synthetic: MinMax + SVR + future outliers (leak is large)")

# Right: real BTC and SPY per-fold leaky-minus-clean gap
x = np.arange(len(res_btc_scaler["r2_leaky"]))
w = 0.38
gap_btc = res_btc_scaler["r2_leaky"] - res_btc_scaler["r2_clean"]
gap_spy = res_spy_scaler["r2_leaky"] - res_spy_scaler["r2_clean"]
axes[1].bar(x - w / 2, gap_btc, width=w, color=PALETTE["amber"], alpha=0.9, label="BTC")
axes[1].bar(x + w / 2, gap_spy, width=w, color=PALETTE["teal"], alpha=0.9, label="SPY")
axes[1].axhline(0, color=PALETTE["ink"], linewidth=0.8)
axes[1].set_xlabel("Walk-forward fold"); axes[1].set_ylabel("OOS R^2 gap (leaky - clean)")
axes[1].legend(fontsize=9)
panel(axes[1], "Real returns: StandardScaler leak per fold (small)")

gtitle(fig, "Scaler leakage: large when it bites, small on near-random returns")
save(fig, "29_scaler_leakage.png"); plt.show()

# %% [markdown]
# **Both BTC and SPY walk-forward runs produce OOS R^2 near or below zero.** This is not a bug; it is the honest result for next-day return prediction with simple lagged features. Negative R^2 means the model's out-of-sample predictions have higher mean squared error than simply predicting the sample mean every day. In other words, a naive "always predict zero return" baseline beats the fitted model. This is the norm for daily return forecasting: returns are close to unpredictable at a one-day horizon, so a linear model trained on lagged returns and volatility cannot do better than the mean.
#
# The walk-forward here is not meant to show a working predictor. Its purpose is to **measure the leak gap**: leaky R^2 minus clean R^2. That gap is the fiction the scaler introduces, and it is visible even when both numbers are negative.
#
# The synthetic panel shows the leak at full strength. The real panel shows it is usually small for *linear* scaling of *near-random* daily returns, for two reasons. A StandardScaler only shifts and rescales: it cannot reorder points or invent signal. And next-day returns are close to unpredictable, so the model's R^2 hovers near zero whether or not the scaler cheated. This is the honest, and slightly anticlimactic, truth that Module 19 flagged.
#
# The danger is not that the leak is always huge; it is that the leak is **silent and unbounded**. Swap the StandardScaler for a quantile transform, a PCA, a min-max, or a target encoder; add a scale-sensitive model (KNN, SVM, gradient boosting on raw splits); or shorten the sample. Any of these can turn the small gap on the right into the large gap on the left, with no warning in the code.
#
# Crypto-specifically: crypto feature distributions shift violently across regimes (a 2021-vol feature and a 2023-vol feature live on different scales), so a full-sample scaler leaks *more* future information here than in equities, where distributions are steadier. The BTC bars are typically a touch larger than the SPY bars for exactly this reason.
#
# > **What to look for.** Run the leaky and clean versions side by side as a test. **A gap of essentially zero** (as for linear scaling of returns) means the leak is not currently material, but the structural fix is still mandatory because the next model change can make it material. **A gap you can see** (more than a percent or two of R^2, or any visible Sharpe difference downstream) means the published number is fiction. The cheapest insurance is never to compute the leaky number at all: wire the scaler inside the pipeline so it cannot see the test set.

# %% [markdown]
# ### The correct pipeline: make the leak structurally impossible
#
# The fix is not vigilance, it is architecture. scikit-learn's `Pipeline` binds the scaler and the model into a single estimator. When that estimator is `.fit()` on a training fold, the scaler is fitted on that fold only. When it `.predict()`s on the test fold, the scaler merely *applies* the training-fold parameters. There is no API by which the test rows can reach `scaler.fit`. Combined with a time-ordered split (never a shuffled one for time series), this closes the leak by construction.

# %%
# --- The leak-proof pipeline pattern -----------------------------------------
from sklearn.model_selection import TimeSeriesSplit

X_btc, y_btc = make_features(btc["close"])

# The scaler lives INSIDE the estimator, so cross_val cannot leak it across folds.
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=10.0)),
])

tscv = TimeSeriesSplit(n_splits=6)
pipe_r2 = []
for tr_idx, te_idx in tscv.split(X_btc):
    pipe.fit(X_btc.iloc[tr_idx].values, y_btc.iloc[tr_idx].values)   # scaler fit on train only
    pred = pipe.predict(X_btc.iloc[te_idx].values)                   # scaler applied to test
    pipe_r2.append(r2_score(y_btc.iloc[te_idx].values, pred))
print("Leak-proof Pipeline + TimeSeriesSplit, per-fold OOS R^2:")
print("  ", np.round(pipe_r2, 5).tolist())
print(f"   mean = {np.mean(pipe_r2):+.5f}")
print()
print("The Pipeline guarantees the scaler is fitted on train folds only. This is the")
print("pattern to use everywhere: scaler, imputer, PCA, encoder -- all inside the Pipeline,")
print("never fitted before the split. Pair it with TimeSeriesSplit so folds respect time.")

# %% [markdown]
# > **Key takeaway.** Any data-dependent transform (scaling, imputation, PCA, feature selection, target encoding) is part of the model and must be fitted inside the cross-validation loop, on training data only. Put it in a `Pipeline`, split by time, and the leak becomes impossible rather than merely discouraged. "Be careful" is not a control; the Pipeline is.

# %% [markdown]
# ## 29.3 Training-serving skew: the feature that changes between lab and live
#
# A feature computed over a DataFrame in the research notebook and computed tick-by-tick in the live handler can produce two different numbers for the same trade, for reasons that never show up in the backtest. **Training-serving skew** is this gap between how a feature is computed in research (batch, with the whole history in a DataFrame) and how it is computed live (streaming, one event at a time, under latency and memory constraints). The model was trained on one version of the feature and is served another, so the live performance does not match the backtest.
#
# The classic offender is a volume-weighted average price (VWAP) feature. In the notebook it is one line of pandas over a column of trades. In the live handler it is a running accumulator updated tick by tick, and the person who wrote the handler took a shortcut (or made a rounding choice, or handled the bar boundary differently) that the notebook author never saw. We build both, measure the gap, and trace it into profit and loss.

# %% [markdown]
# ### The two implementations of a one-hour VWAP
#
# **Batch (research).** Group every trade into its minute, compute the true trade-weighted VWAP per minute (`sum(price * qty) / sum(qty)`), then take a rolling window of the minute-level trade-weighted figures. This is the "ground truth" the model was trained on.
#
# **Streaming (production).** The live handler receives ticks in a firehose. A very common shortcut is to keep a deque of recent *minute-close prices* and average them with equal weight, because storing every tick's volume is more work and the coder reasoned "close enough". It is not close enough: it silently drops the volume weighting, so a minute with one giant block trade is treated the same as a quiet minute. The two series will agree most of the time and disagree exactly when volume is lumpy -- which is exactly when prices move.

# %%
# --- REAL DATA: batch vs streaming one-hour-ish VWAP on BTC ticks -------------
ticks = load_btc_ticks().sort_values("ts").reset_index(drop=True)
print(f"BTC aggTrades: {len(ticks):,} trades, "
      f"{ticks['ts'].iloc[0]} -> {ticks['ts'].iloc[-1]}")

tk = ticks.set_index("ts")
minute = tk.index.floor("1min")

# Batch: true trade-weighted VWAP per minute, and the minute close.
batch_minute_vwap = tk.groupby(minute).apply(lambda d: (d["price"] * d["qty"]).sum()
                                             / d["qty"].sum()).rename("vwap")
minute_close = tk.groupby(minute)["price"].last().rename("close")

# Window: the fixture holds one hour, so a full 60-minute rolling VWAP would have a single
# value. We use a 10-minute rolling window to expose the mechanism with several points.
WIN = 10
num = (tk["price"] * tk["qty"]).resample("1min").sum()
den = tk["qty"].resample("1min").sum()
batch_rolling_vwap = (num.rolling(WIN).sum() / den.rolling(WIN).sum()).rename("batch")

# Streaming shortcut: equal-weighted mean of recent minute VWAPs (drops volume weighting).
stream_rolling_vwap = batch_minute_vwap.rolling(WIN).mean().rename("stream")

skew = (stream_rolling_vwap - batch_rolling_vwap).dropna()
rel_bps = (skew.abs() / batch_rolling_vwap.reindex(skew.index)).median() * 1e4
print(f"Rolling {WIN}-min VWAP skew (streaming minus batch):")
print(f"  max absolute : {skew.abs().max():.2f} USD")
print(f"  mean absolute: {skew.abs().mean():.2f} USD")
print(f"  median relative skew: {rel_bps:.2f} bps")

# %%
# --- CHART: the two VWAP series and their skew --------------------------------
fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, layout="constrained")
axes[0].plot(batch_rolling_vwap.index, batch_rolling_vwap.values,
             color=PALETTE["blue"], linewidth=1.6, label="batch (trade-weighted, research)")
axes[0].plot(stream_rolling_vwap.index, stream_rolling_vwap.values,
             color=PALETTE["red"], linewidth=1.4, linestyle="--",
             label="streaming (equal-weighted shortcut, live)")
axes[0].legend(fontsize=9); axes[0].set_ylabel("Rolling VWAP (USD)")
panel(axes[0], f"BTC {WIN}-min rolling VWAP: research vs live implementation")

axes[1].fill_between(skew.index, skew.values, 0,
                     color=PALETTE["amber"], alpha=0.6)
axes[1].axhline(0, color=PALETTE["ink"], linewidth=0.8)
axes[1].set_ylabel("Skew (USD)"); axes[1].set_xlabel("Time")
panel(axes[1], "Streaming minus batch: the skew is largest when volume is lumpy")
gtitle(fig, "Training-serving skew in a VWAP feature (real BTC aggTrades)")
save(fig, "29_vwap_skew.png"); plt.show()

# %% [markdown]
# **The skew spikes precisely where the minute mix of volume is uneven -- which is exactly why it passes code review. In dollar terms it looks like rounding.** The two VWAP lines track each other closely but not exactly, and the skew panel makes the disagreement visible. The next cell shows why a fraction of a basis point is not negligible when it sits inside a trading signal.

# %% [markdown]
# ### Tracing the skew into profit and loss
#
# A feature error matters only through the decisions it changes. We attach a simple mean-reversion rule to the VWAP feature: when the minute close sits above the rolling VWAP, go short for the next minute (betting on reversion to VWAP); when below, go long. We run the identical rule twice, once on the batch feature (what the backtest used) and once on the streaming feature (what production computes), and compare. The lesson is not the absolute P&L -- one hour of one asset is far too short to mean anything. It is that **the same strategy produces two different P&L paths because the feature differs**, and the backtest only ever saw one of them.

# %%
# --- P&L impact of the skew (real BTC) ----------------------------------------
def reversion_pnl(rolling_vwap: pd.Series, close: pd.Series) -> pd.Series:
    dev = (close - rolling_vwap).dropna()
    pos = -np.sign(dev).shift(1)                     # trade next minute on prior signal
    ret = close.pct_change().reindex(pos.index)
    return (pos * ret).fillna(0.0)


pnl_batch = reversion_pnl(batch_rolling_vwap, minute_close)
pnl_stream = reversion_pnl(stream_rolling_vwap, minute_close)

sign_batch = np.sign((minute_close - batch_rolling_vwap).dropna())
sign_stream = np.sign((minute_close - stream_rolling_vwap).dropna())
common = sign_batch.index.intersection(sign_stream.index)
disagreement = (sign_batch.reindex(common) != sign_stream.reindex(common)).mean()

print(f"Cumulative P&L over the hour (toy reversion rule):")
print(f"  on batch feature    : {pnl_batch.sum() * 1e4:+.2f} bps")
print(f"  on streaming feature: {pnl_stream.sum() * 1e4:+.2f} bps")
print(f"  signal-direction disagreement: {disagreement * 100:.1f}% of minutes")
print("The backtest reported the batch number; production would realise the streaming one.")
print()
print("INTERPRETATION OF NEGATIVE P&L:")
print("  A negative cumulative P&L from this toy reversion rule over one hour is expected.")
print("  At 1-minute bars, the mean-reversion effect is too weak to overcome the bid-ask")
print("  spread and the tendency for BTC to trend within short windows. The feature-skew")
print("  lesson does not depend on the strategy being profitable: the point is that the")
print("  gap between the two P&L paths (batch vs streaming) is entirely due to the feature")
print("  difference, not to market conditions. Both paths are negative -- but they are")
print("  negative by different amounts, and that difference is the skew's footprint.")

# %% [markdown]
# **Interpreting the real BTC P&L result.** Both the batch and streaming P&L are negative over this one-hour window; this is the expected and honest result. A naive mean-reversion rule at one-minute bars loses to the bid-ask spread and to BTC's tendency to trend rather than revert at this frequency.
#
# The teaching purpose is not to demonstrate a profitable strategy but to show that **the gap between the two P&L numbers is caused entirely by the feature implementation difference**. Both paths are negative, but they diverge: one path is what the backtest would report, the other is what live production would deliver. That gap -- even if small in dollar terms here -- is the quantitative signature of training-serving skew, and it would persist even if the underlying strategy were genuinely profitable.
#
# ### Synthetic at scale: how the skew compounds, and the cross-asset view
#
# One hour is too short to see the skew's cumulative cost, and intraday equity ticks are only available for a few recent days from free sources (and are non-deterministic, so they make a poor committed fixture). So we generate two long synthetic tick streams, one with crypto-like bursty volume and fat tails, one with calmer equity-like microstructure. We run the identical batch-vs-streaming VWAP and the same reversion rule on both, then watch the P&L paths diverge. The mechanism is identical to the real BTC demonstration; only the length and the asset character change.

# %%
# --- SYNTHETIC: long tick streams, two asset characters (illustrative) --------
def synth_ticks(n_minutes: int, trades_per_min: int, vol_burstiness: float,
                tail_df: float, seed: int) -> pd.DataFrame:
    """Build a synthetic trade stream. vol_burstiness > 1 makes volume lumpier (crypto-like);
    tail_df is the Student-t dof for price shocks (lower = fatter tails)."""
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    rows = []
    price = 100.0
    for m in range(n_minutes):
        k = max(5, int(rng.gamma(1.0 / vol_burstiness, trades_per_min * vol_burstiness)))
        secs = np.sort(rng.uniform(0, 59.999, k))
        shocks = rng.standard_t(tail_df, k) * 0.02
        prices = price + np.cumsum(shocks)
        # lumpy sizes: occasional block trades
        qty = rng.gamma(1.1, 0.5, k) * np.where(rng.random(k) < 0.03, 25.0, 1.0)
        ts = base + pd.to_timedelta(m * 60 + secs, unit="s")
        rows.append(pd.DataFrame({"ts": ts, "price": prices, "qty": qty}))
        price = prices[-1]
    return pd.concat(rows, ignore_index=True)


def batch_stream_pnl(ticks_df: pd.DataFrame, win: int = 30) -> dict:
    tk = ticks_df.set_index("ts")
    num = (tk["price"] * tk["qty"]).resample("1min").sum()
    den = tk["qty"].resample("1min").sum()
    mvwap = (num / den)                              # per-minute trade VWAP
    close = tk["price"].resample("1min").last()
    batch_roll = (num.rolling(win).sum() / den.rolling(win).sum())
    stream_roll = mvwap.rolling(win).mean()          # equal-weight shortcut
    pb = reversion_pnl(batch_roll, close)
    ps = reversion_pnl(stream_roll, close)
    return {"batch": pb.cumsum() * 1e4, "stream": ps.cumsum() * 1e4,
            "skew_bps": ((stream_roll - batch_roll).abs() / batch_roll).median() * 1e4}


crypto_like = synth_ticks(600, 80, vol_burstiness=2.5, tail_df=3, seed=11)
equity_like = synth_ticks(600, 80, vol_burstiness=1.1, tail_df=8, seed=12)
res_cl = batch_stream_pnl(crypto_like)
res_eq = batch_stream_pnl(equity_like)
print(f"Crypto-like stream: median VWAP skew {res_cl['skew_bps']:.2f} bps")
print(f"Equity-like stream: median VWAP skew {res_eq['skew_bps']:.2f} bps")

# %%
# --- CHART: P&L divergence from the skew, two asset characters ----------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, layout="constrained")
for ax, res, ttl in [(axes[0], res_cl, "Crypto-like: bursty volume, fat tails"),
                     (axes[1], res_eq, "Equity-like: calmer microstructure")]:
    bx = np.arange(len(res["batch"]))
    ax.plot(bx, res["batch"].values, color=PALETTE["blue"], linewidth=1.5,
            label="backtest (batch feature)")
    ax.plot(bx, res["stream"].values, color=PALETTE["red"], linewidth=1.5,
            linestyle="--", label="live (streaming feature)")
    ax.axhline(0, color=PALETTE["grey"], linewidth=0.8)
    ax.set_xlabel("Minute"); ax.legend(fontsize=9)
    panel(ax, ttl)
axes[0].set_ylabel("Cumulative P&L (bps)")
gtitle(fig, "Same strategy, two feature implementations: P&L diverges (synthetic, illustrative)")
save(fig, "29_skew_pnl.png"); plt.show()

# %% [markdown]
# **The P&L paths diverge because the feature differs, not because the market changed.** The two P&L curves start together and walk apart; the gap is the part of your live result that the backtest could never predict. The divergence grows with the skew, and the skew grows with volume lumpiness.
#
# Crypto-specifically: the crypto-like panel diverges more than the equity-like panel, because bursty volume and fat tails are exactly the conditions under which a volume-weighting shortcut goes wrong, and crypto has both in abundance. This is why crypto desks that run the same code path for research and production (one VWAP function, called identically offline and online) outperform desks that maintain a tidy notebook implementation and a separate "fast" live one.
#
# > **What to look for.** The diagnostic is a **parity test**: replay a slice of live ticks through the batch feature function and through the streaming handler, and assert the two agree to within a tight tolerance (sub-basis-point for a price feature). **Agreement to machine precision** is the goal, and is achievable when both call the same function. **A persistent gap** means you have two implementations and therefore two strategies; the one you tested is not the one you are running. **A gap that appears only under high volume or volatility** is the most dangerous kind, because it hides in calm backtests and surfaces in exactly the stressed conditions where you can least afford surprises.
#
# > **Key takeaway.** Train and serve from one implementation. The most reliable fix for training-serving skew is not a better test, it is deleting the second implementation: the live handler and the research notebook should import and call the *same* feature function. A parity test then guards against drift between them. Two code paths for one feature is two strategies wearing one name.

# %% [markdown]
# ## Further reading and resources
#
# Grouped by section, original sources first and practitioner material after. Links were
# checked in June 2026; papers carry journal/venue and year so they remain findable if a
# URL rots.
#
# **Probabilistic and deflated Sharpe ratios (29.1)**
# - Bailey, D. H. and López de Prado, M. (2012), "The Sharpe Ratio Efficient Frontier",
#   *Journal of Risk* 15(2), 3-44. Introduces the probabilistic Sharpe ratio (PSR) and the
#   minimum track record length. https://doi.org/10.21314/JOR.2012.255
# - Bailey, D. H. and López de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting for
#   Selection Bias, Backtest Overfitting and Non-Normality", *Journal of Portfolio
#   Management* 40(5), 94-107. The DSR and the expected-maximum-Sharpe formula used here.
#   https://doi.org/10.3905/jpm.2014.40.5.094
# - Lo, A. W. (2002), "The Statistics of Sharpe Ratios", *Financial Analysts Journal*
#   58(4), 36-52. The standard error of the Sharpe ratio under non-IID returns; the
#   foundation of the PSR denominator. https://doi.org/10.2469/faj.v58.n4.2453
#
# **Backtest overfitting and CSCV / PBO (29.1)**
# - Bailey, D. H., Borwein, J. M., López de Prado, M. and Zhu, Q. J. (2017), "The
#   Probability of Backtest Overfitting", *Journal of Computational Finance* 20(4), 39-69.
#   The CSCV method and the PBO statistic implemented in this module.
#   https://doi.org/10.21314/JCF.2016.322
# - Bailey, D. H., Borwein, J. M., López de Prado, M. and Zhu, Q. J. (2014),
#   "Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on
#   Out-of-Sample Performance", *Notices of the American Mathematical Society* 61(5),
#   458-471. The short, sharp argument behind the whole module.
#   https://www.ams.org/notices/201405/rnoti-p458.pdf
# - Harvey, C. R. and Liu, Y. (2015), "Backtesting", *Journal of Portfolio Management*
#   42(1), 13-28. A Sharpe haircut for multiple testing, complementary to the DSR.
#   https://doi.org/10.3905/jpm.2015.42.1.013
# - López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley. Chapters 11
#   to 14 cover CSCV, the deflated Sharpe, purged/embargoed cross-validation and the
#   backtest-overfitting problem in depth. The standard reference for financial ML
#   validation.
#
# **Data leakage and leakage-proof scaling (29.2)**
# - Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012), "Leakage in Data Mining:
#   Formulation, Detection, and Avoidance", *ACM Transactions on Knowledge Discovery from
#   Data* 6(4), 1-21. The canonical taxonomy of leakage, including preprocessing leakage.
#   https://doi.org/10.1145/2382577.2382579
# - Bergmeir, C. and Benítez, J. M. (2012), "On the Use of Cross-Validation for Time Series
#   Predictor Evaluation", *Information Sciences* 191, 192-213. Why random CV is wrong for
#   time series and walk-forward is correct. https://doi.org/10.1016/j.ins.2011.12.028
# - scikit-learn user guide, "Common pitfalls and recommended practices: Data leakage" and
#   the `Pipeline` documentation, the mechanism that makes the scaler leak impossible:
#   https://scikit-learn.org/stable/common_pitfalls.html and
#   https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
# - scikit-learn `TimeSeriesSplit` documentation (time-ordered folds):
#   https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
#
# **Training-serving skew and feature engineering for production (29.3)**
# - Sculley, D. et al. (2015), "Hidden Technical Debt in Machine Learning Systems", *NeurIPS
#   28*. Names training-serving skew and the cost of duplicated feature pipelines.
#   https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html
# - Google, "Rules of Machine Learning: Best Practices for ML Engineering" (Zinkevich),
#   rules 29 and 31 on training-serving skew and reusing feature code across offline and
#   online paths. https://developers.google.com/machine-learning/guides/rules-of-ml
# - Breck, E., Cai, S., Nielsen, E., Salib, M. and Sculley, D. (2017), "The ML Test Score:
#   A Rubric for ML Production Readiness and Technical Debt Reduction", *IEEE Big Data*.
#   Includes the training-serving parity test used in 29.3.
#   https://research.google/pubs/pub46555/
# - Binance spot API documentation (the keyless klines and aggTrades endpoints behind the
#   data in this module): https://developers.binance.com/docs/binance-spot-api-docs
#
# *Links checked June 2026.*

# %% [markdown]
# ## Recap
#
# **None of this makes a weak strategy strong. It makes an honest strategy honest, which is the only kind worth deploying.**
#
# This module built the firewall that sits behind Module 19's honest backtest. Three disciplines, each demonstrated on synthetic data where the answer is known, then on real free data across crypto and equities.
#
# **The selection-bias battery (29.1).** The probabilistic Sharpe ratio turned a Sharpe number into a probability that carries the sample size and the tail shape with it; the synthetic A/B/C series showed identical Sharpes splitting into very different confidences.
#
# The deflated Sharpe ratio discounted the winner of a search by the expected best-of-N under the null, raising the benchmark the winner must clear as the admitted trial count grew. On the long BTC moving-average sample the deflation was real but modest -- the honest outcome when a strong in-sample Sharpe meets a wide sample -- with the reminder that a weaker winner or shorter sample would deflate towards a coin flip.
#
# The probability of backtest overfitting, via combinatorially symmetric cross-validation, measured how often the in-sample best stays good out of sample: near 0.5 for pure noise, near zero for a genuine edge, and a cautionary middling value for a trend filter whose apparent robustness is mostly shared market beta.
#
# **Leakage-proof scaling (29.2).** A min-max scaler fitted on train-plus-test, with a scale-sensitive model and future outliers, inflated out-of-sample R^2 with pure fiction. On real BTC and SPY return prediction the StandardScaler leak was small, because linear scaling of near-random returns cannot manufacture much signal. But the mechanism is silent and unbounded, so the fix is architectural: put every data-dependent transform inside a `Pipeline`, split by time, and the leak becomes impossible rather than merely discouraged.
#
# **Training-serving skew (29.3).** A one-hour VWAP feature computed two ways, trade-weighted in batch and equal-weighted in a streaming shortcut, differed by a fraction of a basis point on real BTC ticks, disagreed on signal direction a few percent of the time, and produced two different P&L paths from one strategy. Long synthetic streams showed the divergence compounding, and worse for bursty, fat-tailed crypto-like data than for calmer equity-like data. The fix is to delete the second implementation: train and serve from one feature function, guarded by a parity test.
#
# The thread through all three is the same as Module 19's: a backtest is an experiment you have already contaminated, and the skill is knowing exactly how. PSR, DSR and PBO measure the contamination from selection; the Pipeline removes the contamination from preprocessing; the parity test removes the contamination from the lab-to-live gap.
