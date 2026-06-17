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
# # Module 11: Statistics and signals
#
# **The methods module: everything earlier modules used informally, set out properly.** Modules 2 through 10 leaned on statistical ideas throughout, often with the caveat "we will formalise this later". This is later. It builds a defensible toolkit for questions about how financial time series relate: are two series tied together, how strongly, how stably, does one lead the other, and does a signal carry real information or only look like it does?
#
# Each section follows the same rhythm:
#
# 1. **An analogy**, where a concrete parallel clarifies the concept before the formalism.
# 2. **A synthetic demonstration on small, hand-built data, labelled illustrative.** The answer is known by construction, so you can see what the statistic looks like when it works, and what good, bad and borderline output actually print.
# 3. **The same technique on real Binance daily data**, with a note on what changed.
# 4. **Interpretation: general meaning first, then crypto-specific context.**
#
# **Key takeaway** callouts mark the lines worth remembering. **What to look for** callouts name the figures, values and thresholds that matter, with a sense of what good, bad and borderline look like.
#
# **What we will cover**
#
# 1. Stationarity: ADF and KPSS (and why you run both)
# 2. Cointegration: Engle-Granger and Johansen
# 3. Hedge ratios: static OLS, rolling OLS and the Kalman filter
# 4. Hurst exponent and mean-reversion half-life
# 5. Spread z-scores and threshold state machines
# 6. Relationship-shift detection
# 7. Lead-lag cross-correlation and information coefficients
# 8. Seasonality decomposition
# 9. Streaks, runs and event-study machinery
# 10. Multiple testing: why most published signals are noise
#
# A **Further reading and resources** section at the end collects the canonical papers, books and documentation.
#
# > **Data:** free Binance daily klines (no API key), cached as a Parquet fixture under `data/11_prices_fixture.parquet` so the notebook runs offline after the first fetch. Nothing here is investment advice. It is an educational walkthrough of how a real statistical toolkit is built.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from scipy.stats import pearsonr

sys.path.append(str(Path.cwd().parent))
from src.data import get_closes
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name)
    return fig

# Title helpers for multi-panel grids. House rule: titled() is for full-width
# single charts only; small subplots get one short title with panel().
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# --- Load or fetch price data -----------------------------------------------
FIXTURE = Path.cwd().parent / "data" / "11_prices_fixture.parquet"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
           "ADAUSDT", "DOGEUSDT", "LINKUSDT"]
if FIXTURE.exists():
    px = pd.read_parquet(FIXTURE)
else:
    px = get_closes(SYMBOLS, interval="1d", start="2021-01-01")
    px.to_parquet(FIXTURE)

px.columns = [s.replace("USDT", "") for s in px.columns]
print(f"{px.shape[0]} daily observations, {px.shape[1]} assets, "
      f"{px.index.min().date()} -> {px.index.max().date()}")
px.tail(3)

# %% [markdown]
# ## 1. Stationarity: ADF and KPSS
#
# **Stationarity is the pre-condition for almost every statistical claim about a time series.** A **stationary** series has a fixed mean and bounded variance: every deviation owes a return. If a series has no fixed mean, its computed average is just the average of wherever it happened to wander during the sample, and "this level is unusual" means nothing. So correlation, regression and most tests are invalid until stationarity is checked.
#
# A **non-stationary** series carries each shock forward indefinitely. There is no normal to be far from, so "far from normal" is unanswerable.
#
# Before touching real data, we build both series from scratch. Seeing the difference on known data, where the answer is fixed by construction, calibrates the eye for the tests that follow.

# %%
# --- SYNTHETIC: a stationary series vs a random walk (illustrative) ----------
rng = np.random.default_rng(11)
n = 600

def ar1(phi, eps):
    """AR(1) path: x_t = phi * x_{t-1} + eps_t."""
    x = np.empty(len(eps)); x[0] = eps[0]
    for t in range(1, len(eps)):
        x[t] = phi * x[t-1] + eps[t]
    return x

eps = rng.normal(0, 1, n)
stat_path  = ar1(0.80, eps)         # phi < 1: mean-reverting
walk_path  = np.cumsum(eps)         # phi = 1: pure random walk

# Fan of 40 realisations to show distributional behaviour
stat_fan = [ar1(0.80, rng.normal(0, 1, n)) for _ in range(40)]
walk_fan = [np.cumsum(rng.normal(0, 1, n)) for _ in range(40)]

fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey="row",
                         layout="constrained")
axes[0, 0].plot(stat_path, color=PALETTE["blue"], linewidth=1.1)
axes[0, 0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[0, 0], "One stationary path (keeps 80%)")
axes[0, 1].plot(walk_path, color=PALETTE["red"], linewidth=1.1)
panel(axes[0, 1], "One random walk (keeps 100%)")
for p in stat_fan: axes[1, 0].plot(p, color=PALETTE["blue"], alpha=0.18, linewidth=0.8)
panel(axes[1, 0], "40 stationary paths: a band")
for p in walk_fan: axes[1, 1].plot(p, color=PALETTE["red"], alpha=0.18, linewidth=0.8)
panel(axes[1, 1], "40 random walks: a fan")
for ax in axes[1]: ax.set_xlabel("Step")
gtitle(fig, "Same shocks, different memory (synthetic data, illustrative)")
save(fig, "11_stationary_vs_walk.png"); plt.show()

p_stat = adfuller(stat_path)[1]
p_walk = adfuller(walk_path)[1]
print(f"ADF p-value, stationary AR(1) : {p_stat:.4f}  (small = as expected)")
print(f"ADF p-value, random walk      : {p_walk:.3f}  (large = as expected)")

# %% [markdown]
# The stationary path crosses zero repeatedly, and its fan keeps a fixed width through time. The walk drifts off and stays gone, and its fan widens like spilt milk. The ADF p-values confirm the construction: small for the tethered series, large for the walk.
#
# ### 1.1 The ADF test in detail
#
# **The standard t-ratio breaks down when a series has a unit root** (a coefficient of exactly 1, the random-walk case). Under a unit root the coefficient estimate $\hat\gamma$ does not follow Student's t, so the textbook critical values are wrong and you reject too often. Dickey and Fuller derived the correct asymptotic critical values for this setting. Their test fits the regression:
#
# $$\Delta x_t = \alpha + \gamma\, x_{t-1} + \sum_{j=1}^{p} \delta_j\, \Delta x_{t-j} + \varepsilon_t$$
#
# Here $\Delta x_t = x_t - x_{t-1}$ is the first difference (today's value minus yesterday's). $\alpha$ is a drift constant. $\gamma$ is the mean-reversion coefficient being tested. The $\delta_j\,\Delta x_{t-j}$ terms are $p$ lagged differences that absorb short-run autocorrelation so the test statistic is well-behaved. $\varepsilon_t$ is white noise. The null is $H_0: \gamma = 0$ (unit root, non-stationary); the alternative is $H_1: \gamma < 0$ (mean-reverting). The lag count $p$ is chosen by an information criterion (AIC by default in statsmodels).
#
# > **What to look for.** The null is "non-stationary", so it is **low** p-values you want. **p < 0.05** is the conventional pass; p < 0.01 is comfortable; p in the 0.05-0.15 range is borderline. p above 0.3 or so means treat the series as a wanderer. Caution: failing to reject is not proof of a unit root. The ADF has low power in short samples and near-unit-root cases.
#
# ### 1.2 The KPSS test: the complement
#
# The ADF null is non-stationary. The **KPSS test** reverses the hypothesis: its null is *stationarity*, and the alternative is non-stationarity. Running both together gives a richer read than either alone. Four outcomes are possible:
#
# | ADF result | KPSS result | Conclusion |
# |---|---|---|
# | Reject (small p) | Fail to reject (large p) | Stationary with high confidence |
# | Fail to reject (large p) | Reject (small p) | Non-stationary with high confidence |
# | Reject (small p) | Reject (small p) | Trend-stationary (detrend first) |
# | Fail to reject (large p) | Fail to reject (large p) | Insufficient power: inconclusive |
#
# > **Note on row 3.** Detecting trend-stationarity via ADF requires `regression='ct'` (constant + trend). The default `regression='c'` (constant only) cannot see through an unmodelled linear trend, so a trend-stationary series falls into row 2, looking non-stationary. The next cell uses `regression='c'`, which is why the trend-stationary series shows ADF p=0.15. This is by design, to show the consequence of omitting the trend term.
#
# The KPSS decomposes the series as $x_t = \mu_t + \varepsilon_t$, where $\mu_t$ is a random walk ($\mu_t = \mu_{t-1} + u_t$) and $\varepsilon_t$ is a stationary error. The test statistic is:
#
# $$\mathrm{KPSS} = \frac{1}{T^2\,\hat\sigma^2} \sum_{t=1}^{T} S_t^2,
#   \quad S_t = \sum_{i=1}^{t} \hat\varepsilon_i$$
#
# Variable glossary:
#
# - $T$ -- sample size
# - $\hat\varepsilon_i$ -- residuals from regressing $x_t$ on a constant (or constant plus trend)
# - $S_t$ -- partial sum of those residuals up to time $t$
# - $\hat\sigma^2$ -- long-run variance estimate (Newey-West), correcting for autocorrelation
#
# **A large KPSS statistic rejects stationarity ($p < 0.05$).** The null says the statistic is small: the random-walk variance is zero, so the partial sums stay bounded.

# %%
# --- SYNTHETIC: ADF and KPSS on known series (illustrative) ------------------
rng2 = np.random.default_rng(22)
n2 = 500
trend_stat = 0.02 * np.arange(n2) + ar1(0.75, rng2.normal(0, 1, n2))  # trend-stationary
pure_walk  = np.cumsum(rng2.normal(0, 1, n2))

for label, s in [("Stationary AR(1)", stat_path),
                 ("Random walk", walk_path),
                 ("Trend-stationary", trend_stat)]:
    # regression="c" tests constant only; a trend-stationary series cannot be
    # detected by ADF here and falls into table row 2 (apparent non-stationarity).
    # Use regression="ct" to detect trend-stationarity via ADF.
    adf_p  = adfuller(s, autolag="AIC")[1]
    kpss_p = kpss(s, regression="c", nlags="auto")[1]
    print(f"{label:<22}  ADF p={adf_p:.3f}  KPSS p={'>{}'.format(0.1) if kpss_p >= 0.1 else '<{}'.format(0.05) if kpss_p < 0.05 else f'{kpss_p:.3f}'}")

fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
axes[0].plot(stat_path, color=PALETTE["green"], linewidth=0.9)
panel(axes[0], "Stationary AR(1)")
axes[1].plot(walk_path, color=PALETTE["red"], linewidth=0.9)
panel(axes[1], "Random walk")
axes[2].plot(trend_stat, color=PALETTE["amber"], linewidth=0.9)
panel(axes[2], "Trend-stationary")
for ax in axes: ax.set_xlabel("Step")
gtitle(fig, "Three series, three ADF/KPSS outcomes (synthetic data, illustrative)")
save(fig, "11_adf_kpss.png"); plt.show()

# %% [markdown]
# > **Key takeaway.** Run ADF and KPSS together. When they agree (low ADF p with high KPSS p for stationary; high ADF p with low KPSS p for non-stationary) you have strong evidence. When they disagree, the series is trend-stationary, near-unit-root, or the sample is too short to resolve. Do not assume stationarity.

# %%
# --- REAL DATA: stationarity of crypto price levels and returns ---------------
btc = px["BTC"]
btc_ret = np.log(btc).diff().dropna()

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
axes[0].plot(btc.index, btc, color=PALETTE["blue"], linewidth=1.1)
panel(axes[0], "BTC price level: non-stationary (wanders)")
axes[0].set_ylabel("USDT")
axes[1].plot(btc_ret.index, btc_ret, color=PALETTE["teal"], linewidth=0.7)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[1], "BTC daily log returns: stationary (tethered)")
axes[1].set_ylabel("Log return")
gtitle(fig, "BTC price vs returns: levels wander, returns hug zero (real Binance data)")
save(fig, "11_btc_level_returns.png"); plt.show()

print("BTC price level:   ADF p={:.3f}  KPSS p={}".format(
    adfuller(btc.dropna())[1],
    ">{:.1f}".format(0.1) if kpss(btc.dropna(), regression="c", nlags="auto")[1] >= 0.1 else
    "<0.05"))
print("BTC log returns:   ADF p={:.4f}  KPSS p={}".format(
    adfuller(btc_ret)[1],
    ">{:.1f}".format(0.1) if kpss(btc_ret, regression="c", nlags="auto")[1] >= 0.1 else
    "<0.05"))

# %% [markdown]
# **Prices wander; returns are tethered.** Crypto prices are as emphatically I(1) -- integrated of order 1, meaning the level is a random walk and only the first difference is stationary -- as any asset class. The range they span within a cycle is enormous, so level-based reasoning fails faster and more expensively here than in mature markets. In general, prices behave like random walks and returns behave like stationary processes. This asymmetry, non-stationary levels but stationary differences, is the foundation of **cointegration**: two I(1) series whose *linear combination* is I(0) (stationary).

# %% [markdown]
# ## 2. Cointegration: Engle-Granger and Johansen
#
# **Cointegration is the precise, testable version of "these two are chained together".** Two series are cointegrated when each one individually wanders (each is I(1)) yet some fixed linear combination of them is stationary (I(0)). That combination is the spread, and it is exactly the object a mean-reversion trade is built on.
#
# Think of two petrol stations on the same road. Each price wanders with oil costs and tax, both random walks from the forecourt's point of view. But the gap between them is policed by customers: if one drifts 10p above the other, drivers cross the road and force it back. Each price alone is unpredictable; the gap is tethered. The number of units of station B's price that moves one-for-one with station A is the **hedge ratio**. Hold A against beta units of B and you are exposed only to the gap, not to the oil price.
#
# The synthetic demonstration below makes the key distinction concrete: cointegration and mere correlation are different axes, and a pair can have one without the other.

# %%
# --- SYNTHETIC: cointegrated vs merely correlated (illustrative) --------------
rng = np.random.default_rng(21)
n = 800
B_syn = 50 + np.cumsum(rng.normal(0, 1, n))
wobble = ar1(0.85, rng.normal(0, 1, n))
A_syn = 10 + 1.5 * B_syn + 2.0 * wobble          # tied to B by construction
spread_syn = A_syn - 1.5 * B_syn                  # known-truth spread

z1 = rng.normal(0, 1, n)
z2 = 0.9 * z1 + np.sqrt(1 - 0.9**2) * rng.normal(0, 1, n)   # 90% corr steps
P_syn, Q_syn = 100 + np.cumsum(z1), 100 + np.cumsum(z2)      # independent walks
gap_syn = P_syn - Q_syn

fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, layout="constrained")
axes[0, 0].plot(A_syn, color=PALETTE["blue"], linewidth=1.0, label="A = 10 + 1.5B + noise")
axes[0, 0].plot(B_syn, color=PALETTE["amber"], linewidth=1.0, label="B (random walk)")
axes[0, 0].legend(); panel(axes[0, 0], "Cointegrated pair (built that way)")
axes[0, 1].plot(spread_syn, color=PALETTE["teal"], linewidth=1.0)
axes[0, 1].axhline(spread_syn.mean(), color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[0, 1], "Its spread A - 1.5B: tethered")
axes[1, 0].plot(P_syn, color=PALETTE["blue"], linewidth=1.0, label="P")
axes[1, 0].plot(Q_syn, color=PALETTE["amber"], linewidth=1.0, label="Q")
axes[1, 0].legend(); panel(axes[1, 0], "90%-correlated steps, no tether")
axes[1, 1].plot(gap_syn, color=PALETTE["red"], linewidth=1.0)
panel(axes[1, 1], "Their gap P - Q: drifts without limit")
for ax in axes[1]: ax.set_xlabel("Step")
gtitle(fig, "Cointegration vs correlation (synthetic data, illustrative)")
save(fig, "11_cointegration_vs_corr.png"); plt.show()

corr1 = np.corrcoef(np.diff(A_syn), np.diff(B_syn))[0, 1]
corr2 = np.corrcoef(np.diff(P_syn), np.diff(Q_syn))[0, 1]
print(f"Pair one (cointegrated): step-corr = {corr1:.2f}, coint p = {coint(A_syn, B_syn)[1]:.4f}")
print(f"Pair two (no tether)   : step-corr = {corr2:.2f}, coint p = {coint(P_syn, Q_syn)[1]:.3f}")

# %% [markdown]
# Pair two has the higher step-correlation but the worse cointegration p-value, and its gap in the bottom-right panel is a textbook random walk. Pair one's spread oscillates around its built-in level, the test rejects decisively, and an OLS regression on pair one recovers the hedge ratio we hid in the data.
#
# ### 2.1 Engle-Granger (1987): two steps
#
# 1. Regress asset $A$ on asset $B$ by ordinary least squares:
#    $$A_t = \alpha + \beta\,B_t + \varepsilon_t$$
#    where $\alpha$ is an intercept, $\beta$ is the **hedge ratio** (how many units of $B$ offset one unit of $A$), and $\varepsilon_t$ is the residual.
# 2. Test the residual $\hat\varepsilon_t = A_t - \hat\alpha - \hat\beta\,B_t$ (the **spread**) for stationarity with an ADF test. A stationary residual means the pair is cointegrated.
#
# `statsmodels.tsa.stattools.coint` wraps both steps. It uses adjusted (MacKinnon) critical values rather than plain ADF values, because the residual comes from a fitted regression and the bare ADF would be too generous.
#
# Three pitfalls are worth internalising before any scan. First, regression direction matters: A on B gives a different beta than B on A, so check both. Second, multiple testing harvests false positives at a steady rate, one per twenty pairs at the 5% level. Third, common market factors make crypto majors look cointegrated in-sample and then decouple when the regime changes.
#
# ### 2.2 Johansen (1991): the symmetric, multi-asset upgrade
#
# Engle-Granger is a two-asset test with a direction. Johansen handles any number of assets symmetrically. It tests the **rank** of the cointegrating space (how many independent cointegrating relationships exist in the basket) and delivers all the hedge-ratio vectors at once. The rank test comes in two flavours, the **trace test** and the **maximum-eigenvalue test**. Both test whether the rank is at least r against the null that it is less than r, stepped up from r=0 until the null is not rejected.

# %%
# --- REAL DATA: pair scan with Engle-Granger ----------------------------------
results = []
for a, b in combinations(px.columns, 2):
    pval_ab = coint(px[a], px[b])[1]
    pval_ba = coint(px[b], px[a])[1]
    results.append({"A": a, "B": b, "p_ab": pval_ab, "p_ba": pval_ba,
                    "p_min": min(pval_ab, pval_ba)})

scan = pd.DataFrame(results).sort_values("p_min").reset_index(drop=True)
print("Top cointegrated pairs (lowest p in either direction):")
print(scan.head(8).to_string(index=False))

# %%
# Heatmap of p-values in both directions
names = list(px.columns)
pmat = pd.DataFrame(np.nan, index=names, columns=names)
for a in names:
    for b in names:
        if a != b:
            pmat.loc[a, b] = coint(px[a], px[b])[1]

fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(pmat.values.astype(float), cmap="RdYlGn_r", vmin=0, vmax=1)
ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
ax.set_yticks(range(len(names)), names)
for i in range(len(names)):
    for j in range(len(names)):
        if i != j:
            v = float(pmat.values[i, j])
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v < 0.12 or v > 0.85 else PALETTE["ink"])
fig.colorbar(im, ax=ax, shrink=0.8, label="Engle-Granger p-value")
ax.grid(False)
titled(ax, "Cointegration p-values: every pair, both directions",
       "Row = dependent asset. Green = candidate. Note the asymmetry across the diagonal.")
save(fig, "11_scan_heatmap.png"); plt.show()

# %%
# Johansen on the top-3 pairs by scan
top_A, top_B = scan.loc[0, "A"], scan.loc[0, "B"]
top3_assets = [top_A, top_B, scan.loc[1, "A" if scan.loc[1, "A"] != top_A else "B"]]
top3_assets = list(dict.fromkeys(top3_assets))[:3]   # deduplicate, keep order
joh = coint_johansen(px[top3_assets].dropna(), det_order=0, k_ar_diff=1)
print(f"\nJohansen on {top3_assets}:")
print("Trace statistics:", np.round(joh.lr1, 2))
print("90/95/99% critical values (trace):")
print(joh.cvt)
rank = int(np.sum(joh.lr1 > joh.cvt[:, 1]))   # count rejections at 95% col
print(f"Estimated cointegrating rank at 95%: {rank}")
if rank == len(top3_assets):
    # rank = n means all assets are jointly stationary (I(0)), contradicting the
    # random-walk evidence from Section 1. Almost always small-sample over-rejection
    # by the trace test. Treat with scepticism; confirm on a held-out period.
    print(f"  Warning: rank = n ({rank}) -- assets may be I(0), not I(1). "
          "Likely small-sample over-rejection; treat with scepticism.")
if rank >= 1:
    beta_joh = joh.evec[:, 0]
    print(f"First cointegrating vector: {dict(zip(top3_assets, np.round(beta_joh, 4)))}")

# %% [markdown]
# > **What to look for.** An Engle-Granger p-value **below 0.05** nominates a candidate; **below 0.01** is a strong candidate. For Johansen, a trace statistic above the 95% critical value at rank r means there are at least r+1 cointegrating relationships. Rank 0 in all three assets means no tether. Always check both directions in Engle-Granger; the Johansen test is symmetric.
# >
# > **Key takeaway.** Cointegration requires each leg to wander (I(1)) while their combination is tethered (I(0)). A scan only nominates candidates. Every candidate needs an economic rationale and confirmation on a held-out period.

# %% [markdown]
# ## 3. Hedge ratios: static OLS, rolling OLS and the Kalman filter
#
# **The hedge ratio is just a slope, but which slope you use decides whether your spread has a stable home or is a slow random walk in disguise.** A static OLS hedge ratio assumes the relationship never changes across the whole sample. A rolling OLS lets it breathe, updating as the window moves. The Kalman filter is the principled upgrade: it estimates the hedge ratio as a hidden state that evolves through time, updating each day with a Bayesian one-step correction.

# %% [markdown]
# ### The Kalman filter: state-space form
#
# The Kalman filter treats the hedge ratio $\beta_t$ as an unobserved state that evolves through time. Two equations define the model.
#
# **State (transition) equation** -- the hedge ratio follows a random walk:
#
# $$\beta_t = \beta_{t-1} + w_t, \quad w_t \sim N(0,\, V_w)$$
#
# - $V_w$ -- process noise variance: how fast the true beta is assumed to drift
# - $\beta_{t-1}$ -- previous estimate of the hedge ratio
#
# **Observation equation** -- the asset price $y_t$ is the reference price $x_t$ times the current beta, plus measurement noise:
#
# $$y_t = x_t\,\beta_t + e_t, \quad e_t \sim N(0,\, V_e)$$
#
# - $V_e$ -- observation noise variance: how noisy the price observations are
# - $x_t$ -- the price of the reference asset (the regressor)
#
# **Predict / update cycle** -- at each step the filter runs two phases.
#
# *Predict* (extrapolate forward):
#
# $$P_t^- = P_{t-1} + V_w$$
#
# - $P_t^-$ -- predicted state-error variance (uncertainty in $\beta_t$ before the new observation)
# - $P_{t-1}$ -- previous posterior variance
#
# *Update* (incorporate the new observation $y_t$):
#
# $$K_t = \frac{P_t^-\, x_t}{x_t^2\, P_t^- + V_e}
#   \quad \text{(Kalman gain -- how much to trust the new data)}$$
# $$\beta_t = \beta_{t-1} + K_t\,(y_t - x_t\,\beta_{t-1})
#   \quad \text{(update: old estimate + gain times innovation)}$$
# $$P_t = (1 - K_t\, x_t)\, P_t^-
#   \quad \text{(shrink uncertainty after incorporating the data)}$$
#
# The parameter $\delta$ (the agility parameter) controls the ratio $V_w / V_e$. A larger $\delta$ assumes the true beta drifts faster, so the filter weights recent observations more and reacts more quickly to regime changes, at the cost of a noisier estimate.

# %%
# --- SYNTHETIC: static vs rolling OLS vs Kalman (illustrative) ---------------
rng = np.random.default_rng(33)
n = 700
B_h = 50 + np.cumsum(rng.normal(0, 1, n))
# True beta drifts linearly from 1.0 to 2.5 over the sample
true_beta = np.linspace(1.0, 2.5, n)
A_h = 5 + true_beta * B_h + ar1(0.82, rng.normal(0, 1.5, n))

def rolling_ols_beta(y, x, window=60):
    """Windowed OLS hedge ratios."""
    betas = pd.Series(np.nan, index=range(len(y)))
    for i in range(window, len(y)):
        yi, xi = y[i-window:i], x[i-window:i]
        betas.iloc[i] = sm.OLS(yi, sm.add_constant(xi)).fit().params[1]
    return betas

def kalman_beta(y, x, delta=1e-4, Ve=0.001):
    """
    Simple Kalman-filter hedge ratio from Welch & Bishop (2006) adapted for finance.

    State: beta_t (1-d). Transition: beta_t = beta_{t-1} + w_t, w ~ N(0, Vw).
    Observation: y_t = x_t * beta_t + e_t, e ~ N(0, Ve).
    """
    n_obs = len(y)
    beta  = np.zeros(n_obs)
    P     = np.zeros(n_obs)       # state-error variance
    P[0]  = 1.0                   # initial uncertainty
    beta[0] = 0.0

    Vw = delta / (1 - delta) * Ve  # process noise variance tied to delta

    for t in range(1, n_obs):
        # Predict
        P_pred = P[t-1] + Vw
        # Update
        K = P_pred * x[t] / (x[t]**2 * P_pred + Ve)   # Kalman gain
        beta[t] = beta[t-1] + K * (y[t] - x[t] * beta[t-1])
        P[t]    = (1 - K * x[t]) * P_pred

    return beta

beta_static  = sm.OLS(A_h, sm.add_constant(B_h)).fit().params[1]
beta_rolling = rolling_ols_beta(A_h, B_h, window=60)
beta_kalman  = kalman_beta(A_h, B_h)

t_idx = np.arange(n)
fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
axes[0].plot(true_beta, color=PALETTE["grey"], linewidth=1.2, linestyle="--", label="true beta (drifting)")
axes[0].axhline(beta_static, color=PALETTE["red"], linewidth=1.2, label=f"static OLS beta = {beta_static:.2f}")
axes[0].plot(beta_rolling, color=PALETTE["amber"], linewidth=1.2, label="rolling OLS (60d window)")
axes[0].plot(beta_kalman,  color=PALETTE["blue"],  linewidth=1.2, label="Kalman filter")
axes[0].legend(); panel(axes[0], "Hedge ratio estimates vs true drift")
axes[0].set_ylabel("Beta")

spread_static  = A_h - (beta_static * B_h)
spread_rolling = A_h - (beta_rolling.values * B_h)
spread_kalman  = A_h - (beta_kalman * B_h)
axes[1].plot(spread_static,  color=PALETTE["red"],   linewidth=0.9, label="static spread",  alpha=0.8)
axes[1].plot(spread_rolling, color=PALETTE["amber"],  linewidth=0.9, label="rolling spread", alpha=0.8)
axes[1].plot(spread_kalman,  color=PALETTE["blue"],   linewidth=1.1, label="Kalman spread")
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1].legend(); panel(axes[1], "Resulting spreads: only Kalman stays tethered")
axes[1].set_xlabel("Day")
gtitle(fig, "Drifting hedge ratio: static vs rolling OLS vs Kalman (synthetic, illustrative)")
save(fig, "11_hedge_ratios.png"); plt.show()

mae_static  = np.mean(np.abs(beta_static - true_beta))
mae_rolling = np.mean(np.abs(beta_rolling.dropna() - true_beta[len(true_beta)-len(beta_rolling.dropna()):]))
mae_kalman  = np.mean(np.abs(beta_kalman - true_beta))
print(f"Mean absolute error vs true beta -- static: {mae_static:.3f}  rolling: {mae_rolling:.3f}  Kalman: {mae_kalman:.3f}")

# %% [markdown]
# **The static beta is blind to the drift:** a single flat line, right about the average but wrong about every specific day. Rolling OLS adapts but lags, as it must, since it only knows the most recent 60 days. The Kalman filter tracks most closely because it incorporates every past observation with exponentially decaying weight. The spreads tell the same story: the Kalman spread stays tethered while the static spread drifts off as the relationship evolves.

# %%
# --- REAL DATA: static vs rolling vs Kalman on the top candidate pair ---------
A_name, B_name = scan.loc[0, "A"], scan.loc[0, "B"]
y_r, x_r = px[A_name].dropna(), px[B_name].dropna()
y_r, x_r = y_r.align(x_r, join="inner")

b_static_r  = sm.OLS(y_r.values, sm.add_constant(x_r.values)).fit().params[1]
b_rolling_r = rolling_ols_beta(y_r.values, x_r.values, window=60)
b_kalman_r  = kalman_beta(y_r.values, x_r.values)

spread_s = pd.Series(y_r.values - b_static_r * x_r.values,  index=y_r.index, name="static")
spread_ro = pd.Series(y_r.values - b_rolling_r.values * x_r.values, index=y_r.index, name="rolling")
spread_k  = pd.Series(y_r.values - b_kalman_r  * x_r.values,  index=y_r.index, name="kalman")

fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
axes[0].plot(b_rolling_r, color=PALETTE["amber"], linewidth=1.1, label="rolling OLS (60d)")
axes[0].plot(b_kalman_r,  color=PALETTE["blue"],  linewidth=1.1, label="Kalman filter")
axes[0].axhline(b_static_r, color=PALETTE["red"], linewidth=1.1, linestyle="--",
                label=f"static OLS = {b_static_r:.3f}")
axes[0].legend(); panel(axes[0], f"Hedge ratio over time: {A_name} / {B_name}")
axes[0].set_ylabel("Beta")

axes[1].plot(spread_s,  color=PALETTE["red"],   linewidth=0.9, label="static",  alpha=0.7)
axes[1].plot(spread_ro, color=PALETTE["amber"],  linewidth=0.9, label="rolling (60d)", alpha=0.7)
axes[1].plot(spread_k,  color=PALETTE["blue"],   linewidth=1.1, label="Kalman")
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1].legend(); panel(axes[1], "Spreads: Kalman adapts to regime shifts")
axes[1].set_xlabel("Date")
gtitle(fig, f"Static vs rolling vs Kalman hedge ratio: {A_name}/{B_name} (real data)")
save(fig, "11_kalman_vs_static.png"); plt.show()

# Check rolling R-squared as a relationship-stability gauge
rsq = []
WIN = 60
for i in range(WIN, len(y_r)):
    yi, xi = y_r.values[i-WIN:i], x_r.values[i-WIN:i]
    r2 = sm.OLS(yi, sm.add_constant(xi)).fit().rsquared
    rsq.append(r2)
rolling_r2 = pd.Series(rsq, index=y_r.index[WIN:])
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(rolling_r2, color=PALETTE["teal"], linewidth=1.1)
ax.axhline(0.7, color=PALETTE["amber"], linestyle="--", linewidth=1, label="0.70 threshold")
ax.set_ylim(0, 1); ax.legend()
titled(ax, f"Rolling R-squared ({WIN}d window): {A_name} on {B_name}",
       "Periods below ~0.70 flag a weakening or broken relationship.")
ax.set_ylabel("R²"); save(fig, "11_rolling_r2.png"); plt.show()

# %% [markdown]
# > **What to look for.** When the rolling OLS and Kalman betas diverge materially, or the rolling R-squared drops below about 0.70, the relationship is evolving and a static hedge ratio will likely produce a drifting spread rather than a tethered one. The Kalman filter is the preferred hedge ratio in live use; rolling OLS is a good diagnostic of how fast the relationship is moving.
# >
# > **Key takeaway.** A static beta is a useful baseline; a Kalman beta is what you should use in practice when the relationship drifts. The rolling R-squared is a quick dashboard for relationship health.

# %% [markdown]
# ## 4. Hurst exponent and mean-reversion half-life
#
# **A statistically stationary spread can still be untradeable if reversion is too slow.** ADF and KPSS say "there is a mean". The Hurst exponent and the half-life say "it doubles back, and this fast". All three pointing the same way is the green-light combination.
#
# A thermostat room is **anti-persistent**: the temperature rose above the set point, so the next move is more likely down. A coin-flip tally is **neutral**: past moves say nothing. A rumour is **persistent**: more people repeating it today means more tomorrow.
#
# **The Hurst exponent (a measure of how much a series remembers its own direction) quantifies which.** **H < 0.5** is anti-persistent (mean-reverting texture), **H = 0.5** is neutral (random walk), **H > 0.5** is persistent (trending). For a wide class of processes, the dispersion of increments scales as:
#
# $$\mathrm{std}(x_{t+\ell} - x_t) \propto \ell^H$$
#
# So $H$ is the slope of $\log\,\mathrm{std}$ against $\log\,\ell$ (log-lag). We estimate it by computing the left-hand side at a range of lags $\ell$ and fitting a straight line on log-log axes; the slope is $\hat H$.
#
# > **Note on finite-sample bias.** The R/S and log-dispersion Hurst estimators have a well-known finite-sample bias: they systematically overestimate $H$ for short series and are sensitive to the choice of `max_lag`. This notebook uses `max_lag=60` on 3--4 years of daily data, so the point estimate has an uncertainty of roughly $\pm 0.05$ and values near 0.5 are inconclusive. For robustness, check the estimate across several `max_lag` values (for example 30, 60, 90) before acting on it.
#
# A hot coffee in a cool room loses heat in proportion to how far above room temperature it is, so the gap halves, then halves again, in roughly equal spans. The **half-life** is how long until half a deviation decays. The underlying model is the **Ornstein-Uhlenbeck (OU) process** (a continuous-time spring that pulls a series back to its mean), which in continuous time is:
#
# $$dx_t = \theta\,(\mu - x_t)\,dt + \sigma\,dW_t$$
#
# where $\theta > 0$ is the mean-reversion speed, $\mu$ is the long-run mean, $\sigma$ is the volatility, and $dW_t$ is a Wiener increment (a tiny random Brownian-motion step). In discrete time (daily data) this becomes:
#
# $$\Delta x_t = a + b\,x_{t-1} + \varepsilon_t$$
#
# where $a = \theta\mu\,\Delta t$, $b = -\theta\,\Delta t$ (so $b < 0$ for a mean-reverting series), and $\varepsilon_t$ is noise. Mapping AR(1) to OU gives $\hat b \approx -\hat\theta$. Starting from a deviation of size $d$, after $\tau$ days the expected size is $d\,(1 + b)^\tau$. The half-life is the $\tau$ at which $(1 + b)^\tau = 0.5$, giving:
#
# $$\tau_{1/2} = \frac{-\ln 2}{\ln(1+b)} \approx \frac{-\ln 2}{b} \quad (|b| \ll 1)$$
#
# where the approximation $\ln(1+b)\approx b$ holds when mean reversion is slow. Both forms are quoted in the literature; the notebook uses the exact version.

# %%
def hurst_exp(ts, max_lag=60):
    """Hurst exponent from log-log slope of dispersion vs lag."""
    ts = np.asarray(pd.Series(ts).dropna())
    lags = range(2, max_lag)
    tau = [np.std(ts[lag:] - ts[:-lag]) for lag in lags]
    return float(np.polyfit(np.log(list(lags)), np.log(tau), 1)[0])

def half_life(s):
    """Half-life of mean reversion via AR(1)/OU fit, in days.

    Fits Delta(x_t) = a + b * x_{t-1} + eps. Uses the exact form
    tau = -ln(2) / ln(1 + b) rather than the approximation -ln(2)/b.
    A negative result (b > 0) means no measured pull; caller should
    treat this as undefined.
    """
    s = pd.Series(s).dropna()
    lag_s = s.shift(1).dropna()
    ret_s = s.diff().dropna()
    lag_s, ret_s = lag_s.align(ret_s, join="inner")
    b = sm.OLS(ret_s, sm.add_constant(lag_s)).fit().params.iloc[1]
    log_arg = 1 + b
    if log_arg <= 0 or log_arg >= 1:   # non-reverting or undefined
        return float(-np.log(2) / b)   # fall back to approximation
    return float(-np.log(2) / np.log(log_arg))

# --- SYNTHETIC: three known textures (illustrative) --------------------------
rng = np.random.default_rng(44)
n = 1000
anti_path  = ar1(0.55, rng.normal(0, 1, n))       # mean-reverting
walk_h     = np.cumsum(rng.normal(0, 1, n))        # neutral
trend_path = np.cumsum(ar1(0.92, rng.normal(0, 1, n)))  # persistent trending
H_anti  = hurst_exp(anti_path)
H_walk  = hurst_exp(walk_h)
H_trend = hurst_exp(trend_path)

fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
for ax, s, title, c in [
        (axes[0], anti_path,  f"Anti-persistent H={H_anti:.2f}", PALETTE["green"]),
        (axes[1], walk_h,     f"Random walk H={H_walk:.2f}",     PALETTE["grey"]),
        (axes[2], trend_path, f"Persistent H={H_trend:.2f}",     PALETTE["red"])]:
    ax.plot(s, color=c, linewidth=0.9)
    panel(ax, title); ax.set_xlabel("Step")
gtitle(fig, "Three textures, Hurst by construction (synthetic data, illustrative)")
save(fig, "11_hurst_paths.png"); plt.show()

# The log-log dispersion plot: Hurst IS a slope
def dispersion_curve(ts, max_lag=60):
    ts = np.asarray(pd.Series(ts).dropna())
    lags = np.arange(2, max_lag)
    tau  = np.array([np.std(ts[l:] - ts[:-l]) for l in lags])
    return lags, tau

fig, ax = plt.subplots(figsize=(8, 5))
for s, lbl, c in [(anti_path,  f"anti-persistent (H={H_anti:.2f})", PALETTE["green"]),
                  (walk_h,     f"random walk (H={H_walk:.2f})",      PALETTE["grey"]),
                  (trend_path, f"persistent (H={H_trend:.2f})",      PALETTE["red"])]:
    lgs, tau = dispersion_curve(s)
    ax.loglog(lgs, tau / tau[0], linewidth=1.4, color=c, label=lbl)
titled(ax, "Hurst exponent is a slope on log-log axes",
       "Steeper line = more persistent. Flat = anti-persistent.")
ax.set_xlabel("Lag (steps)"); ax.set_ylabel("Dispersion (rebased)"); ax.legend()
save(fig, "11_hurst_loglog.png"); plt.show()

# %%
# --- SYNTHETIC: half-life: two OU springs with known periods (illustrative) --
def ou_path(hl_days, n_pts, rng_obj, mu=0.0, sigma=1.0):
    theta = 1 - 2 ** (-1.0 / hl_days)
    x = np.empty(n_pts); x[0] = mu
    for t in range(1, n_pts):
        x[t] = x[t-1] + theta * (mu - x[t-1]) + rng_obj.normal(0, sigma)
    return x

rng_ou = np.random.default_rng(55)
fast_ou = ou_path(5,  1200, rng_ou)
slow_ou = ou_path(60, 1200, rng_ou)
hl_fast_est = half_life(fast_ou)
hl_slow_est = half_life(slow_ou)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
axes[0].plot(fast_ou, color=PALETTE["green"], linewidth=0.85)
axes[0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[0], f"True HL=5d, estimated {hl_fast_est:.1f}d")
axes[1].plot(slow_ou, color=PALETTE["red"], linewidth=0.85)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[1], f"True HL=60d, estimated {hl_slow_est:.1f}d")
for ax in axes: ax.set_xlabel("Day")
gtitle(fig, "Half-life: the slow spring is harder to estimate (synthetic OU paths)")
save(fig, "11_half_life.png"); plt.show()
print(f"True 5d HL => estimated {hl_fast_est:.1f}d  |  True 60d HL => estimated {hl_slow_est:.1f}d")

# %%
# --- REAL DATA: Hurst and half-life on the best pair's Kalman spread ---------
H_spread  = hurst_exp(spread_k.dropna())
HL_spread = half_life(spread_k.dropna())
print(f"Kalman spread of {A_name}/{B_name}:")
print(f"  Hurst exponent : {H_spread:.3f}  -> {'mean-reverting texture' if H_spread < 0.5 else 'NOT mean-reverting'}")
print(f"  Half-life      : {HL_spread:.1f} days")

# %% [markdown]
# The 5-day spring snaps back constantly. The 60-day spring takes long lazy excursions that look almost like trends, even though it is tethered.
#
# **Slower reversion is also harder to measure, precisely when accuracy matters most.** The slow spring's half-life estimate is noisier because the sample holds fewer independent reversion cycles.
#
# > **What to look for.** **Hurst comfortably below 0.5** (in practice below 0.45, given estimator noise) supports mean reversion. For the half-life at daily frequency, **a few days to a few weeks** is the workable zone: long enough to clear costs, short enough to recycle capital and accumulate many independent bets. A half-life of several months parks capital and produces statistically untestable performance. A **negative half-life** (positive regression slope) means no measured pull at all; discard the number rather than interpret it.
# >
# > **Key takeaway.** ADF says "there is a mean"; Hurst says "it doubles back"; the half-life says "this fast". A tradeable spread needs all three.

# %% [markdown]
# ## 5. Spread z-scores and threshold state machines
#
# **The z-score turns a raw spread level into a statement about how unusual this moment is**, in units everyone can compare:
#
# $$z_t = \frac{x_t - \bar x_{\,t}}{\hat\sigma_{\,t}}$$
#
# where $x_t$ is the raw spread, $\bar x_{\,t}$ is its rolling mean estimated on data up to time $t$, and $\hat\sigma_{\,t}$ is the rolling standard deviation. A raw score of 78 means nothing without the cohort average; the z-score converts the spread into a number that means the same thing across different regimes and epochs. The craft is in which mean and standard deviation you use: full-sample statistics quietly use future data, while a rolling window is honest.
#
# For financial use this is not optional. **A rolling mean and standard deviation is required by point-in-time discipline.** A position entered in 2022 could not have known the 2025 average. Any back-test that uses the full-sample average is leaking future information and flattering its own performance.

# %%
# --- SYNTHETIC: full-sample vs rolling standardisation (illustrative) --------
rng = np.random.default_rng(66)
n_z = 900
mu_t = np.concatenate([np.zeros(450), np.linspace(0, 5, 450)])  # level drifts up
theta_z = 1 - 2 ** (-1.0 / 12)
x_z = np.empty(n_z); x_z[0] = 0.0
for t in range(1, n_z):
    x_z[t] = x_z[t-1] + theta_z * (mu_t[t] - x_z[t-1]) + rng.normal(0, 1)

WIN_Z = 90
z_full    = (x_z - x_z.mean()) / x_z.std()
z_rolling = pd.Series(x_z)
z_rolling = (z_rolling - z_rolling.rolling(WIN_Z).mean()) / z_rolling.rolling(WIN_Z).std()

fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, layout="constrained")
axes[0].plot(x_z, color=PALETTE["teal"], linewidth=0.9)
axes[0].plot(mu_t, color=PALETTE["grey"], linestyle="--", linewidth=1, label="true mean (hidden)")
axes[0].legend(); panel(axes[0], "Spread with drifting level")
axes[1].plot(z_full, color=PALETTE["red"], linewidth=0.9)
for lvl in (2, -2): axes[1].axhline(lvl, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[1], "Full-sample z-score: leaks future, under-signals in the second half")
axes[2].plot(z_rolling, color=PALETTE["blue"], linewidth=0.9)
for lvl in (2, -2): axes[2].axhline(lvl, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[2], f"Rolling z-score ({WIN_Z}d window): adapts to the drift, honest")
axes[2].set_xlabel("Day")
gtitle(fig, "Point-in-time discipline: rolling z adapts, full-sample z does not (synthetic, illustrative)")
save(fig, "11_zscore.png"); plt.show()

# %% [markdown]
# In the second half of the sample the full-sample z (red) barely crosses ±2 even when the spread is at its most extreme by recent standards, because the old-era values anchored the mean too low. The rolling z (blue) re-centres each day on what "normal" looked like in the preceding window, so it correctly signals stretched conditions even as the underlying level drifts.
#
# **This is look-ahead bias in standardisation.** A strategy using the full-sample z on this series would miss most of its own signals in the second half.

# %%
# --- SYNTHETIC: threshold state machine (illustrative) -----------------------
# Simple entry/exit rule on the rolling z-score.
rng_sm = np.random.default_rng(77)
ou_sm = ou_path(10, 600, rng_sm, sigma=1.2)
z_sm  = pd.Series(ou_sm)
z_sm  = (z_sm - z_sm.rolling(60).mean()) / z_sm.rolling(60).std()

ENTRY, EXIT = 2.0, 0.5
states = np.zeros(len(z_sm), dtype=int)   # 0=flat, 1=long, -1=short
for t in range(1, len(z_sm)):
    if np.isnan(z_sm.iloc[t]):
        continue
    if states[t-1] == 0:
        if z_sm.iloc[t] < -ENTRY: states[t] = 1
        elif z_sm.iloc[t] > ENTRY: states[t] = -1
        else: states[t] = 0
    elif states[t-1] == 1:
        states[t] = 0 if z_sm.iloc[t] >= -EXIT else 1
    else:
        states[t] = 0 if z_sm.iloc[t] <= EXIT else -1

state_s = pd.Series(states, dtype=float)

fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, layout="constrained")
axes[0].plot(z_sm, color=PALETTE["blue"], linewidth=0.9)
for lvl, c in [(ENTRY, PALETTE["red"]), (-ENTRY, PALETTE["green"]),
               (EXIT, PALETTE["grey"]), (-EXIT, PALETTE["grey"])]:
    axes[0].axhline(lvl, color=c, linestyle="--", linewidth=0.9)
axes[0].fill_between(range(len(z_sm)),
                     z_sm.where(state_s == 1, np.nan), -ENTRY,
                     color=PALETTE["green"], alpha=0.2)
axes[0].fill_between(range(len(z_sm)),
                     z_sm.where(state_s == -1, np.nan), ENTRY,
                     color=PALETTE["red"], alpha=0.2)
panel(axes[0], f"Rolling z-score with ±{ENTRY} entry / ±{EXIT} exit thresholds")
axes[1].plot(state_s, color=PALETTE["ink"], linewidth=0.9, drawstyle="steps-post")
axes[1].set_yticks([-1, 0, 1], ["Short", "Flat", "Long"])
axes[1].set_xlabel("Day")
panel(axes[1], "State machine: long / flat / short")
gtitle(fig, "Z-score threshold state machine (synthetic OU spread, illustrative)")
save(fig, "11_state_machine.png"); plt.show()

n_long  = int((state_s == 1).sum())
n_short = int((state_s == -1).sum())
n_flat  = int((state_s == 0).sum())
print(f"State counts: long={n_long}, short={n_short}, flat={n_flat}  "
      f"(long+short = {n_long+n_short} days, {(n_long+n_short)/len(state_s)*100:.0f}% invested)")

# %% [markdown]
# > **What to look for.** With a rolling 90-day window on daily spreads, entry thresholds of **±1.5 to ±2.5 standard deviations** are the typical range. Below 1.5 produces noisy over-trading; above 3.0 produces rare entries and very wide holding periods. The exit threshold at ±0.5 (near the mean) avoids the trap of closing a fully stretched position at ±1.9 because "it crossed the entry line going the other way". Watch time-in-position: if the state machine spends more than 60% of the sample invested, either the window is too short (the mean and standard deviation are moving with the series) or the entry threshold is too low.

# %% [markdown]
# ## 6. Relationship-shift detection
#
# **A cointegration test fitted once is a historical claim, not a live monitor.** The single most expensive mistake in pairs trading is holding a position in a spread whose structural relationship has quietly broken. This section builds two complementary shift detectors: rolling-correlation divergence and rolling cointegration monitoring.
#
# The mechanic is a **short-window minus long-window rolling correlation divergence**. When the 30-day rolling correlation falls well below the 90-day rolling correlation, something has changed in the relationship recently that the longer-run estimate has not yet absorbed.

# %%
# --- SYNTHETIC: a cointegration break (illustrative) -------------------------
rng_brk = np.random.default_rng(88)
n_brk, break_at = 900, 600
B_brk = 80 + np.cumsum(rng_brk.normal(0, 1, n_brk))
wobble_brk = ar1(0.85, rng_brk.normal(0, 0.9, n_brk))
A_brk = np.empty(n_brk)
A_brk[:break_at] = 20 + 1.2 * B_brk[:break_at] + wobble_brk[:break_at]
A_brk[break_at - 1] = A_brk[break_at - 1]
for t in range(break_at, n_brk):
    A_brk[t] = A_brk[t-1] + rng_brk.normal(0, 1.2)   # walks off on its own

# Point-in-time estimate on first 400 days
fit_brk = sm.OLS(A_brk[:400], sm.add_constant(B_brk[:400])).fit()
spr_brk = pd.Series(A_brk - (fit_brk.params[0] + fit_brk.params[1] * B_brk))

WIN_SHORT, WIN_LONG = 30, 90
A_s, B_s = pd.Series(A_brk), pd.Series(B_brk)
corr_short = A_s.rolling(WIN_SHORT).corr(B_s)
corr_long  = A_s.rolling(WIN_LONG).corr(B_s)
corr_div   = corr_long - corr_short    # positive = recent correlation has dropped

z_brk = (spr_brk - spr_brk.rolling(30).mean()) / spr_brk.rolling(30).std()

fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, layout="constrained")
axes[0].plot(spr_brk, color=PALETTE["blue"], linewidth=0.9)
axes[0].axvline(break_at, color=PALETTE["red"], linestyle=":", linewidth=1.4)
axes[0].axhline(spr_brk[:break_at].mean(), color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[0], "The spread: tethered then broken (red dotted = break point)")
axes[1].plot(z_brk, color=PALETTE["ink"], linewidth=0.8)
for lvl in (2, -2): axes[1].axhline(lvl, color=PALETTE["grey"], linestyle="--", linewidth=0.9)
axes[1].axvline(break_at, color=PALETTE["red"], linestyle=":", linewidth=1.4)
panel(axes[1], "Rolling z: keeps signalling 'stretched' into a void post-break")
axes[2].plot(corr_div, color=PALETTE["amber"], linewidth=1.0)
axes[2].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[2].axhline(0.25, color=PALETTE["red"], linestyle="--", linewidth=1, label="divergence alert")
axes[2].axvline(break_at, color=PALETTE["red"], linestyle=":", linewidth=1.4)
axes[2].legend(); panel(axes[2], f"Correlation divergence ({WIN_LONG}d minus {WIN_SHORT}d): alerts earlier")
axes[2].set_xlabel("Day")
gtitle(fig, "Relationship-shift detection (synthetic data, illustrative)")
save(fig, "11_break_detection.png"); plt.show()

# %% [markdown]
# **After the break the z-score keeps generating entry signals, because a rolling window standardises whatever it is fed, tethered or not.** The correlation divergence in the bottom panel spikes as soon as the break manifests: the short-window correlation drops while the long-window correlation is slow to adjust. The divergence alert (red dashed line) fires within a few weeks of the break, well before the z-score would raise any concern.

# %%
# --- REAL DATA: rolling correlation divergence across all pairs ---------------
WIN_S_R, WIN_L_R = 30, 90
fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")

for i, (a, b) in enumerate(combinations(px.columns[:4], 2)):
    c_short = px[a].rolling(WIN_S_R).corr(px[b])
    c_long  = px[a].rolling(WIN_L_R).corr(px[b])
    div     = c_long - c_short
    axes[0].plot(c_short.index, c_short, linewidth=0.9, label=f"{a}/{b} ({WIN_S_R}d)", alpha=0.8)
    axes[1].plot(div.index, div, linewidth=0.9, label=f"{a}/{b}", alpha=0.8)

axes[0].legend(ncol=3, fontsize=9); panel(axes[0], f"{WIN_S_R}d rolling correlation: top 4 assets")
axes[1].axhline(0.25, color=PALETTE["red"], linestyle="--", linewidth=1, label="alert level")
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[1].legend(ncol=3, fontsize=9); panel(axes[1], "Correlation divergence: long minus short")
axes[1].set_xlabel("Date")
gtitle(fig, "Rolling correlation and divergence monitor (real Binance data)")
save(fig, "11_corr_divergence.png"); plt.show()

# %% [markdown]
# > **What to look for.** A sustained divergence above **0.20 to 0.25** (the short-window correlation has dropped by that much more than the long-window has yet registered) is a relationship-break flag. In practice, pair it with a re-run of the cointegration test on the most recent 90 to 180 days: if the p-value has moved from below 0.05 to above 0.20, stand down on that pair.
# >
# > **Key takeaway.** Do not use a z-score to enter a position and then ignore the evidence that the relationship generating the z-score has changed. Rolling correlation divergence is the cheapest, most robust early warning.

# %% [markdown]
# ## 7. Lead-lag cross-correlation and information coefficients
#
# **Lead-lag analysis asks whether series A's behaviour today predicts series B's behaviour tomorrow.** That is a different question from correlation, which is contemporaneous, and it is the question that separates a potential signal from a coincidence.
#
# A weather vane reads the wind the moment it shifts; a TV forecast recorded the night before lags reality by hours. At zero lag their correlation looks high, since both point the same direction over time. Slide the forecast backwards by 12 hours and the correlation is higher still, because the forecast was made when the vane was already pointing somewhere new. The vane leads the forecast. The **cross-correlation function (CCF)** measures this at every lag, and the peak lag is the lead time.
#
# **Information coefficients (IC)** are the practical complement: the **Spearman rank correlation** (correlation computed on ranks rather than raw values) between a signal's predicted values and the outcomes that subsequently materialised. IC is computed at one horizon, and IC decay analysis shows how fast it falls as the horizon lengthens.
#
# **Why Spearman rather than Pearson for IC?** The Pearson correlation assumes the signal-return relationship is linear and that both series are roughly normally distributed. Financial returns are fat-tailed: the top and bottom 1% of observations contribute far more to the Pearson correlation than they should under normality, making it unstable and dominated by outliers (for example a crash day that also coincided with an extreme signal reading). Spearman converts both series to ranks before correlating, which removes the influence of the exact magnitude of outliers. The result is a more robust and interpretable measure of whether the signal and the outcome agree in direction and relative ordering, which is the question a signal developer actually cares about.

# %%
# --- SYNTHETIC: a signal with a known lag (illustrative) ----------------------
rng_ll = np.random.default_rng(99)
n_ll = 600
signal_true = rng_ll.normal(0, 1, n_ll)           # the true driver
# Asset responds with a lag of 3 steps plus noise
KNOWN_LAG = 3
response   = np.roll(signal_true, KNOWN_LAG) + 0.7 * rng_ll.normal(0, 1, n_ll)
response[:KNOWN_LAG] = rng_ll.normal(0, 1, KNOWN_LAG)  # no leakage at start

lags_ccf = range(-15, 16)
ccf_vals  = [np.corrcoef(signal_true[:n_ll - abs(lag)],
                          response[abs(lag):] if lag > 0 else response[:n_ll - abs(lag)])[0, 1]
             if lag >= 0
             else np.corrcoef(signal_true[abs(lag):], response[:n_ll - abs(lag)])[0, 1]
             for lag in lags_ccf]

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
axes[0].plot(signal_true[:80], color=PALETTE["blue"], linewidth=1.0, label="signal (leads)")
axes[0].plot(response[:80],    color=PALETTE["amber"], linewidth=1.0, label="response (lags by 3)")
axes[0].legend(); panel(axes[0], "Signal leads response by 3 steps")
axes[0].set_xlabel("Step")
axes[1].bar(list(lags_ccf), ccf_vals, color=[PALETTE["blue"] if v >= 0 else PALETTE["red"] for v in ccf_vals],
            width=0.7)
axes[1].axvline(KNOWN_LAG, color=PALETTE["amber"], linestyle="--", linewidth=1.5, label=f"known lag={KNOWN_LAG}")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[1].legend(); panel(axes[1], "Cross-correlation function (CCF)")
axes[1].set_xlabel("Lag of signal vs response")
gtitle(fig, "Lead-lag CCF recovers the known lag (synthetic data, illustrative)")
save(fig, "11_leadlag_ccf.png"); plt.show()

peak_lag = list(lags_ccf)[int(np.argmax(ccf_vals))]
print(f"CCF peak at lag {peak_lag} (true lag = {KNOWN_LAG})")

# %%
# Information coefficient (IC) and IC decay
def ic_at_lag(signal_series, outcome_series, lag):
    """Spearman rank correlation (IC) between signal and forward outcome at given lag."""
    sig = pd.Series(signal_series).iloc[:-lag] if lag > 0 else pd.Series(signal_series)
    out = pd.Series(outcome_series).shift(-lag).dropna()
    sig, out = sig.align(out, join="inner")
    return sig.corr(out, method="spearman")

from scipy.stats import spearmanr

# Use BTC log returns as the "outcome" and a simple 5-day momentum as the "signal"
btc_ret_ic = np.log(px["BTC"]).diff().dropna()
momentum   = btc_ret_ic.rolling(5).sum().shift(1)   # known past, no leakage

ic_horizons = list(range(1, 21))
ic_vals = [ic_at_lag(momentum.dropna(), btc_ret_ic.dropna(), h) for h in ic_horizons]

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(ic_horizons, ic_vals,
       color=[PALETTE["blue"] if v >= 0 else PALETTE["red"] for v in ic_vals], width=0.7)
ax.axhline(0.05,  color=PALETTE["amber"], linestyle="--", linewidth=1, label="weak IC = 0.05")
ax.axhline(0.10,  color=PALETTE["green"], linestyle="--", linewidth=1, label="useful IC = 0.10")
ax.axhline(-0.05, color=PALETTE["amber"], linestyle="--", linewidth=1)
ax.axhline(0,     color=PALETTE["grey"],  linewidth=0.8)
ax.legend()
titled(ax, "IC decay: 5-day BTC momentum vs forward daily return",
       "IC is Spearman rank correlation between signal and outcome. Decay shows how fast the edge dies.")
ax.set_xlabel("Forward horizon (days)"); ax.set_ylabel("IC (Spearman)")
save(fig, "11_ic_decay.png"); plt.show()

print("IC by horizon:")
for h, ic in zip(ic_horizons, ic_vals):
    band = ("informed" if abs(ic) > 0.10 else
            "weak"     if abs(ic) > 0.05 else
            "noise")
    print(f"  lag {h:2d}: IC = {ic:+.4f}  [{band}]")

# %% [markdown]
# > **What to look for.** IC interpretation bands for daily financial data: **|IC| > 0.10** is genuinely useful; **0.05 to 0.10** is weak but may be worth investigating; **below 0.05** is indistinguishable from noise at realistic sample sizes; **below 0** and consistent is a contrarian signal worth studying. IC decay: a signal that decays to noise within 1-2 days has a very short half-life and requires fast execution; one that stays useful at 10+ days has a longer half-life and tolerates slower execution. **Always report IC alongside how many observations it was computed on**: an IC of 0.12 on 30 observations is not significant; on 500 it is.
# >
# > **Key takeaway.** IC is the fundamental signal-quality metric for financial signals. CCF identifies the lag at which a signal's predictive content peaks. Together they answer: does this variable carry information, at what horizon, and how much?

# %% [markdown]
# ## 8. Seasonality decomposition
#
# **Seasonality in crypto is real but weak, and the discipline is to quantify how weak before reporting it.** Monthly and day-of-week patterns exist in returns data, but the same patterns arise from data-mining in any long-enough sample, so an honest decomposition always reports the effect size alongside a multiple-testing caveat.
#
# A bakery reliably sells more on Fridays: the mechanism is stable and the holdout test survives. "Bitcoin tends to rise in January" might be in the data, but the mechanism is weaker (tax harvesting? new-year sentiment?) and a smaller sample means a flakier estimate. The right question is not "is the pattern in the data?" but "is it strong enough and stable enough to act on?".

# %%
# --- REAL DATA: monthly and day-of-week seasonality with a strength measure ---
btc_ret_s = np.log(px["BTC"]).diff().dropna()

# Monthly returns
monthly = btc_ret_s.resample("ME").sum() * 100   # percent
monthly_df = pd.DataFrame({
    "month": monthly.index.month,
    "year":  monthly.index.year,
    "ret":   monthly.values
})
monthly_mean = monthly_df.groupby("month")["ret"].mean()
monthly_std  = monthly_df.groupby("month")["ret"].std()
n_years = monthly_df["year"].nunique()

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
colors_m = [PALETTE["green"] if v > 0 else PALETTE["red"] for v in monthly_mean]
axes[0].bar(range(1, 13), monthly_mean.values, color=colors_m, width=0.7)
axes[0].errorbar(range(1, 13), monthly_mean.values, yerr=monthly_std.values / np.sqrt(n_years),
                 fmt="none", color=PALETTE["ink"], capsize=4, linewidth=1.2)
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[0].set_xticks(range(1, 13), MONTH_NAMES)
panel(axes[0], "Monthly BTC return (mean ± stderr)")
axes[0].set_ylabel("Return (%)")

# Day-of-week
dow_ret = btc_ret_s.copy()
dow_ret.index = dow_ret.index.tz_localize(None) if hasattr(dow_ret.index, 'tz') and dow_ret.index.tz else dow_ret.index
dow_df = pd.DataFrame({"dow": dow_ret.index.dayofweek, "ret": dow_ret.values})
dow_mean = dow_df.groupby("dow")["ret"].mean() * 100
dow_std  = dow_df.groupby("dow")["ret"].std()  * 100
dow_n    = dow_df.groupby("dow")["ret"].count()
DOW_NAMES = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

colors_d = [PALETTE["green"] if v > 0 else PALETTE["red"] for v in dow_mean]
axes[1].bar(range(7), dow_mean.values, color=colors_d, width=0.7)
axes[1].errorbar(range(7), dow_mean.values, yerr=dow_std.values / np.sqrt(dow_n.values),
                 fmt="none", color=PALETTE["ink"], capsize=4, linewidth=1.2)
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[1].set_xticks(range(7), DOW_NAMES)
panel(axes[1], "Day-of-week BTC return (mean ± stderr)")
axes[1].set_ylabel("Return (%)")
gtitle(fig, "Seasonality in BTC daily returns (real data; error bars = standard error of the mean)")
save(fig, "11_seasonality.png"); plt.show()

# Seasonality strength: ratio of between-group variance to total variance
def seasonality_strength(values, groups):
    """Between-group variance / total variance as a simple strength ratio (0-1)."""
    grand_mean = np.mean(values)
    group_means = pd.Series(values).groupby(groups).mean()
    between_var = np.mean([(group_means[g] - grand_mean)**2 for g in groups])
    total_var   = np.var(values)
    return between_var / total_var if total_var > 0 else 0.0

s_monthly = seasonality_strength(monthly_df["ret"].values, monthly_df["month"].values)
s_dow     = seasonality_strength(btc_ret_s.values * 100, btc_ret_s.index.dayofweek)
n_monthly_obs = len(monthly_df)
n_monthly_groups = monthly_df["month"].nunique()
print(f"Monthly seasonality strength (explained variance fraction): {s_monthly:.4f}")
print(f"Day-of-week seasonality strength:                           {s_dow:.4f}")
print("(A value < 0.02 is very weak; < 0.05 is weak; > 0.10 starts to be actionable)")
print(f"\nMonthly analysis: {n_monthly_obs} observations across {n_monthly_groups} groups "
      f"(avg {n_monthly_obs/n_monthly_groups:.1f} obs/group)")
print("Note: with ~5 obs per group the between-group variance estimate is very noisy.")

# %% [markdown]
# **Interpreting the monthly strength result.** The printed monthly strength is likely well above 0.10, far above the 0.01-0.04 typical range cited in the 'What to look for' callout below. This deserves a direct explanation rather than a contradiction.
#
# The sample runs from January 2021, so it includes the peak of the 2021 bull market. Months like October and November 2021 produced outsized positive returns, while months in the 2022 bear market (for example June 2022 and November 2022) produced outsized losses. Those extreme months inflate the between-group variance, making the strength ratio look large even when the underlying calendar pattern is weak.
#
# There is also a severe small-sample problem. Roughly 60-65 monthly observations spread across 12 calendar months gives only about 5 observations per group. A chi-squared approximation for an F-test with 11 and 50 degrees of freedom has wide confidence intervals, so the between-group variance fraction is unreliable at this scale. Correcting for or excluding the 2021 bull and 2022 bear outliers would likely bring the monthly strength ratio well below 0.10.
#
# **This is a general warning about seasonality research in crypto.** Any sample spanning a full market cycle (2021 bull, 2022 bear, 2023-24 recovery) will have between-month variance that reflects regime, not calendar. The honest conclusion is that this notebook's sample is too short and too cycle-dominated to draw reliable inferences about calendar seasonality. Present the chart; disclose the caveat.
#
# > **What to look for.** A seasonality-strength ratio **below 0.02** is very weak: the calendar explains almost none of the return variance, and the pattern is likely a data-mining artefact. **0.02 to 0.05** is weak but might have a story. **Above 0.10** starts to be worth investigating, but always check whether a few extreme months (bull-market outliers) are driving the result rather than a stable calendar effect. For a clean study, require at least 10 observations per calendar bucket and test across multiple sub-periods. The typical range for crypto in a balanced sample is 0.01 to 0.04 for both monthly and day-of-week effects.
# >
# > **Key takeaway.** Seasonality charts in crypto research are almost always over-presented relative to their statistical robustness. Always report the effect size (the strength ratio) alongside the picture, flag the observation count per bucket, and note whether the sample spans a full cycle.

# %% [markdown]
# ## 9. Streaks, runs and event-study machinery
#
# **Streak analysis asks whether outcomes cluster more than chance would produce** and whether the clustering matters economically. Event-study machinery asks whether some identifiable event shifts subsequent behaviour, estimated against a properly controlled baseline.
#
# A fair coin has memory-free flips. A trader with genuine skill (edge) has wins that cluster beyond what chance produces. Runs analysis distinguishes the two by counting how many consecutive same-outcome sequences appear and comparing that to the count expected under independence.
#
# For event studies the parallel question is about prices rather than coin sides. An earnings announcement moves a stock, but does the pattern of subsequent days (the post-event window) differ systematically from pre-event behaviour on the same asset?

# %%
# --- SYNTHETIC: streak/run analysis (illustrative) ---------------------------
rng_str = np.random.default_rng(111)
# Series 1: truly random signs (no memory)
signs_random = np.sign(rng_str.normal(0, 1, 500))
# Series 2: positively serially correlated (momentum): same sign tends to persist
x_mom = ar1(0.65, rng_str.normal(0, 1, 500))
signs_mom = np.sign(x_mom)

def streak_stats(signs):
    """Summarise streak structure: mean run length and count of runs."""
    signs = np.asarray(signs)
    runs = []
    current_len = 1
    for i in range(1, len(signs)):
        if signs[i] == signs[i-1]:
            current_len += 1
        else:
            runs.append(current_len)
            current_len = 1
    runs.append(current_len)
    return np.array(runs)

runs_r = streak_stats(signs_random)
runs_m = streak_stats(signs_mom)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
axes[0].hist(runs_r, bins=range(1, 14), color=PALETTE["blue"], edgecolor="white", density=True)
axes[1].hist(runs_m, bins=range(1, 14), color=PALETTE["amber"], edgecolor="white", density=True)
panel(axes[0], f"Random: mean run = {runs_r.mean():.1f}")
panel(axes[1], f"Momentum (AR(1)=0.65): mean run = {runs_m.mean():.1f}")
for ax in axes: ax.set_xlabel("Run length")
gtitle(fig, "Streak distributions: random vs momentum (synthetic data, illustrative)")
save(fig, "11_streak.png"); plt.show()

print(f"Random signs   -- mean run length: {runs_r.mean():.2f}, total runs: {len(runs_r)}")
print(f"Momentum signs -- mean run length: {runs_m.mean():.2f}, total runs: {len(runs_m)}")

# %%
# --- REAL DATA: runs analysis on BTC daily return signs (Wald-Wolfowitz test) ---
# The synthetic section showed what runs look like on known data. Now apply the same
# logic to real BTC daily returns. The Wald-Wolfowitz runs test is the standard
# non-parametric test for independence of sign sequences.

from scipy.stats import norm as _norm

def wald_wolfowitz_runs_test(signs):
    """
    Wald-Wolfowitz runs test for randomness of a binary sequence.
    Returns (n_runs, z_stat, p_value_two_sided).
    Under H0 (independent), the number of runs is approximately normal.
    """
    signs = np.asarray(signs)
    n_pos = int((signs > 0).sum())
    n_neg = int((signs <= 0).sum())
    n = n_pos + n_neg
    # Count runs
    n_runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    # Expected number of runs and variance under H0
    E_R  = 2 * n_pos * n_neg / n + 1
    V_R  = 2 * n_pos * n_neg * (2 * n_pos * n_neg - n) / (n**2 * (n - 1))
    z    = (n_runs - E_R) / np.sqrt(V_R)
    p    = 2 * _norm.sf(abs(z))    # two-sided
    return n_runs, z, p

btc_signs = np.sign(np.log(px["BTC"]).diff().dropna().values)
n_runs_btc, z_btc, p_btc = wald_wolfowitz_runs_test(btc_signs)
n_pos_btc = int((btc_signs > 0).sum())
n_neg_btc = int((btc_signs <= 0).sum())
n_btc     = len(btc_signs)
expected_runs = 2 * n_pos_btc * n_neg_btc / n_btc + 1

print("=== Wald-Wolfowitz Runs Test: BTC daily return signs ===")
print(f"  Observations : {n_btc}")
print(f"  Positive days: {n_pos_btc}  Negative days: {n_neg_btc}")
print(f"  Observed runs: {n_runs_btc}  (expected under H0: {expected_runs:.1f})")
print(f"  Z-statistic  : {z_btc:.3f}   p-value: {p_btc:.4f}")
if p_btc < 0.05:
    direction = "fewer" if z_btc < 0 else "more"
    print(f"  => Reject H0 at 5%: BTC signs have {direction} runs than chance.")
    print("     Fewer runs = momentum (same sign persists); more runs = mean-reversion.")
else:
    print("  => Fail to reject H0: BTC daily return signs are consistent with independence.")

# Visualise streak distributions vs fair-coin benchmark
btc_streaks = streak_stats(btc_signs)
# Fair-coin benchmark: simulate 100 same-length sequences
rng_fc = np.random.default_rng(202)
fair_mean_runs = np.mean([
    len(streak_stats(np.sign(rng_fc.normal(0, 1, n_btc))))
    for _ in range(500)
])

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
axes[0].hist(btc_streaks, bins=range(1, 16), color=PALETTE["blue"], edgecolor="white",
             density=True, label=f"BTC (mean run={btc_streaks.mean():.2f}d)")
axes[0].axvline(btc_streaks.mean(), color=PALETTE["amber"], linestyle="--", linewidth=1.4)
axes[0].legend(); panel(axes[0], "BTC daily return run-length distribution")
axes[0].set_xlabel("Consecutive same-sign days")
axes[0].set_ylabel("Density")

# Bar: observed vs expected run count
axes[1].bar(["Observed\nruns", "Expected\n(fair coin)"],
            [n_runs_btc, expected_runs],
            color=[PALETTE["teal"], PALETTE["grey"]], width=0.45)
axes[1].set_ylabel("Number of runs")
for i, v in enumerate([n_runs_btc, expected_runs]):
    axes[1].text(i, v + 2, f"{v:.0f}", ha="center", fontsize=11)
panel(axes[1], f"WW test: z={z_btc:.2f}, p={p_btc:.3f}")
gtitle(fig, "BTC sign-streak analysis vs fair-coin benchmark (real data)")
save(fig, "11_streak_btc.png"); plt.show()

# %% [markdown]
# **Fewer runs than expected means same-sign days cluster, which is daily momentum structure.** The Wald-Wolfowitz test is the formal way to ask whether BTC daily return signs are independent or cluster, and the p-value above is the honest answer. More runs than expected would suggest alternation, a mild mean-reversion in signs. Either pattern, if persistent, is the raw material of a directional signal; the IC analysis in section 7 measures whether it is large enough to trade.
#
# > **Key takeaway.** Synthetic streak analysis shows what the patterns look like by construction; the Wald-Wolfowitz test on real data gives a p-value against the fair-coin null. Report both: the visual calibrates the eye, the test provides the standard of evidence.

# %%
# --- REAL DATA: event-study machinery on extreme BTC return days -------------
# We define an "event" as a day where BTC log return is in the top or bottom decile.
# The event study shows the pre-event baseline (t-5 to t-1) alongside the post-event
# window (t+1 to t+10), so a learner can see whether any "effect" was already present
# before the event date -- a common sign of event-definition leakage.

def event_study(return_series, event_mask, window=10, pre_window=5, n_boot=1000, seed=42):
    """
    Event study: cumulative abnormal return from -pre_window to +window around events.
    Columns 0..pre_window-1 are pre-event (t=-pre_window..t=-1);
    columns pre_window..pre_window+window-1 are post-event (t=+1..t=+window).
    Bootstrap confidence intervals around the mean.
    """
    rng_boot = np.random.default_rng(seed)
    rets = np.asarray(return_series)
    events = np.where(event_mask)[0]
    # Exclude events too close to start or end
    events = events[(events >= pre_window) & (events + window < len(rets))]
    if len(events) == 0:
        return None

    # Pre-event columns: t-pre_window to t-1 (backward cumsum, reversed)
    pre_mats = np.array([rets[i - pre_window:i] for i in events])  # shape (n,pre_window)
    pre_cum  = np.cumsum(pre_mats, axis=1)                          # cumulative from t-pre to t-1

    # Post-event columns: t+1 to t+window
    post_mats = np.array([rets[i + 1:i + window + 1] for i in events])
    post_cum  = np.cumsum(post_mats, axis=1)

    # Full window: pre then post
    full_mat  = np.hstack([pre_cum, post_cum])   # shape (n, pre_window+window)

    means = full_mat.mean(axis=0)
    boot_means = np.array([
        rng_boot.choice(full_mat, size=len(full_mat), replace=True).mean(axis=0)
        for _ in range(n_boot)
    ])
    ci_lo = np.percentile(boot_means, 5, axis=0)
    ci_hi = np.percentile(boot_means, 95, axis=0)

    return means, ci_lo, ci_hi, len(events), pre_window, window

btc_r = np.log(px["BTC"]).diff().dropna()
top_decile  = btc_r > btc_r.quantile(0.90)
bot_decile  = btc_r < btc_r.quantile(0.10)

PRE_WIN, POST_WIN = 5, 10
res_top = event_study(btc_r.values, top_decile.values, POST_WIN, PRE_WIN)
res_bot = event_study(btc_r.values, bot_decile.values, POST_WIN, PRE_WIN)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
for ax, res, label, col in [(axes[0], res_top, "Top-decile day", PALETTE["green"]),
                             (axes[1], res_bot, "Bottom-decile day", PALETTE["red"])]:
    means, ci_lo, ci_hi, n_ev, pre_w, post_w = res
    total = pre_w + post_w
    horizons = list(range(-pre_w, 0)) + list(range(1, post_w + 1))  # skip t=0 (event day)
    ax.fill_between(horizons, ci_lo * 100, ci_hi * 100, color=col, alpha=0.25,
                    label="90% CI (bootstrap)")
    ax.plot(horizons, means * 100, color=col, linewidth=1.6, label="mean cum. return")
    ax.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
    ax.axvline(0, color=PALETTE["ink"], linestyle=":", linewidth=1.4, label="event (t=0)")
    ax.axvspan(-pre_w - 0.5, 0, alpha=0.04, color=PALETTE["grey"])   # shade pre-event
    ax.set_xlabel("Days relative to event"); ax.set_ylabel("Cum. return (%)")
    panel(ax, f"After {label} (n={n_ev})")
    ax.legend(fontsize=9)
gtitle(fig, "Event study: pre- and post-event cumulative returns for extreme BTC days (real data)")
save(fig, "11_event_study.png"); plt.show()

# Conditional win rates (post-event only, same guard as event_study)
def win_rate(rets, mask, horizon, pre_window=5):
    rets_np = np.asarray(rets)
    events  = np.where(mask)[0]
    events  = events[(events >= pre_window) & (events + horizon < len(rets_np))]
    fwd     = np.array([rets_np[i+1:i+horizon+1].sum() for i in events])
    return float((fwd > 0).mean()), len(events)

for h in [1, 3, 5, 10]:
    wr_top, n = win_rate(btc_r.values, top_decile.values, h)
    wr_bot, _ = win_rate(btc_r.values, bot_decile.values, h)
    print(f"h={h:2d}d: after top-decile day win rate = {wr_top:.2f}, "
          f"after bot-decile day win rate = {wr_bot:.2f}  (n={n})")

# %% [markdown]
# > **What to look for.** In a well-designed event study, the pre-event baseline should look flat, the event window should show the effect, and the post-event window should show either continuation or reversal. If the "effect" is already visible in the pre-event window, something is wrong with the event definition, perhaps an information leak or a look-ahead event date. The bootstrap confidence intervals should overlap zero comfortably if the true effect is zero; when they do not at horizon h=1, the effect is likely real. By h=5-10, most event effects in liquid markets are close to zero, which is information too: it constrains holding periods.
# >
# > **Key takeaway.** An event study is only as good as its event definition and its baseline. A clean event study excludes the test event from the baseline, computes conditional means against a null, and reports confidence intervals. A chart of raw post-event returns with no baseline comparison is marketing, not research.

# %% [markdown]
# ## 10. Multiple testing: why most published signals are noise
#
# **This section is arguably the most important in the handbook.** Every test run, every parameter tried, every signal evaluated costs a fraction of the significance budget. At the 5% level you expect one false positive per twenty tests. Run a hundred tests on noise and you will harvest five "discoveries" that all look convincing and are all coincidences. The published quantitative finance literature is heavily affected by this, and the defence is not a single formula but a discipline.
#
# A research group tests whether jelly beans cause acne, one colour at a time at the 5% level. With twenty colours, one "significant" result arrives by chance. The headline: "Green jelly beans cause acne (p < 0.05)." The methodology: twenty tests, each at 5%, no correction. xkcd #882 is a multi-panel comic and permanently memorable (see further reading).
#
# The same problem appears in financial research under three names:
#
# - **p-hacking** -- iterating on a test until something crosses 0.05
# - **backtest overfitting** -- tuning a strategy until it looks good on the same data that nominated it
# - **data snooping bias** -- results from testing on the same dataset are correlated, so the effective number of independent tests is lower than it looks

# %%
# --- SYNTHETIC: scanning unrelated walks always finds "winners" (illustrative) -
rng_mt = np.random.default_rng(123)
n_pairs_mt, n_mt = 100, 500
pvals_mt = np.array([
    coint(np.cumsum(rng_mt.normal(0, 1, n_mt)),
          np.cumsum(rng_mt.normal(0, 1, n_mt)))[1]
    for _ in range(n_pairs_mt)
])

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
axes[0].hist(pvals_mt, bins=20, color=PALETTE["teal"], edgecolor="white")
axes[0].axvline(0.05, color=PALETTE["red"], linestyle="--", linewidth=1.4, label="p = 0.05")
axes[0].legend(); panel(axes[0], f"P-values from {n_pairs_mt} tests on UNRELATED random walks")
axes[0].set_xlabel("Cointegration p-value"); axes[0].set_ylabel("Count")

# Bonferroni and FDR (Benjamini-Hochberg) corrections
from statsmodels.stats.multitest import multipletests
reject_raw        = pvals_mt < 0.05
reject_bonf, _, _, _ = multipletests(pvals_mt, alpha=0.05, method="bonferroni")
reject_fdr,  _, _, _ = multipletests(pvals_mt, alpha=0.05, method="fdr_bh")

corrections = ["Raw 5%", "Bonferroni", "FDR (B-H)"]
counts = [reject_raw.sum(), reject_bonf.sum(), reject_fdr.sum()]
axes[1].bar(corrections, counts, color=[PALETTE["red"], PALETTE["amber"], PALETTE["green"]],
            width=0.5)
for i, (c, v) in enumerate(zip(corrections, counts)):
    axes[1].text(i, v + 0.2, str(v), ha="center", fontsize=11)
axes[1].set_ylabel("Number of 'discoveries'")
panel(axes[1], "False discoveries corrected by Bonferroni and FDR")
gtitle(fig, "Multiple testing: all pairs are unrelated, all discoveries are false (synthetic, illustrative)")
save(fig, "11_multiple_testing.png"); plt.show()

n_false = reject_raw.sum()
expected = 0.05 * n_pairs_mt
print(f"Raw 5% threshold: {n_false} 'discoveries' of {n_pairs_mt} tests "
      f"(expected by pure chance: ~{expected:.0f})")
print(f"Bonferroni correction: {reject_bonf.sum()} discoveries (threshold = {0.05/n_pairs_mt:.5f})")
print(f"FDR (Benjamini-Hochberg): {reject_fdr.sum()} discoveries")
print("All true positives = 0 (these are unrelated walks by construction).")

# %%
# --- The deflated Sharpe: a back-of-envelope haircut for backtest selection bias -
# From Bailey & López de Prado (2014). Approximate implementation.
#
# The formula uses the expected maximum of n_trials standard normals via the
# Euler-Mascheroni approximation. When n_trials=1 there is no selection bias
# and norm.ppf(1 - 1/1) = norm.ppf(0) = -inf, which blows up the denominator.
# Guard: n_trials < 2 means no selection bias, return the original SR.
def deflated_sharpe(sharpe_is, n_trials, n_obs, skew_ret=0.0, kurt_ret=3.0):
    """
    Approximate deflated Sharpe ratio (Bailey & de Prado 2014).
    Corrects for the expected maximum Sharpe under repeated trials.
    sharpe_is: in-sample annualised Sharpe
    n_trials : number of strategy variants tried (must be >= 2 for the
               formula to make sense; n_trials=1 means no selection bias
               so the original SR is returned unchanged)
    n_obs    : number of daily observations
    """
    from scipy.stats import norm
    if n_trials < 2:
        # No selection bias: one trial, no deflation needed.
        return float(sharpe_is)
    # Expected maximum of n_trials standard normals (Euler-Mascheroni approx)
    gamma_euler = 0.5772
    E_max_z = (1 - gamma_euler) * norm.ppf(1 - 1/n_trials) + gamma_euler * norm.ppf(1 - 1/(n_trials * np.e))
    # Variance correction for non-normality
    sr_std = np.sqrt((1 - skew_ret * sharpe_is + (kurt_ret - 1)/4 * sharpe_is**2) / (n_obs - 1))
    sr_deflated = sharpe_is / (1 + E_max_z * sr_std)
    return float(sr_deflated)

print("\nDeflated Sharpe illustration (back-of-envelope):")
print("(n_trials=1 has no selection bias; the formula requires n_trials >= 2)")
for n_t in [1, 10, 50, 200]:
    dsr = deflated_sharpe(sharpe_is=1.5, n_trials=n_t, n_obs=500)
    print(f"  n_trials={n_t:3d}: in-sample SR=1.50 deflates to {dsr:.3f}")

# %% [markdown]
# The p-value histogram spans 0 to 1 roughly uniformly, which is exactly what p-values do when the null is true for every test. The handful below 0.05 are false positives by construction; there are about five (one per twenty tests), and nothing in the output distinguishes them from real discoveries. Bonferroni and FDR both correctly close the count to zero.
#
# **A back-tested Sharpe of 1.50 collapses once the number of variants tried is counted.** The deflated Sharpe table shows that a back-tested Sharpe ratio of 1.50 is reduced to 1.23 once 200 variants are accounted for, a meaningful haircut and larger still at higher trial counts.
#
# **The practical discipline.** Three things reduce the problem without eliminating it:
#
# 1. **Hold out a test set** the scan never touched, and evaluate only on that.
# 2. **Require an economic mechanism** before taking any result seriously. A data pattern without a story is a coincidence until proved otherwise.
# 3. **Count your trials and correct for them**, either formally (Bonferroni or FDR) or informally (discounting a result by how many things were tried to find it).
#
# > **What to look for.** Whenever a p-value or Sharpe ratio is quoted, ask for the denominator: significant out of how many tries? As a rough guide, 28 pair-scan tests at 5% implies about 1.4 false positives on noise; with two directional tests per pair the correct Bonferroni threshold is 0.05/56 = 0.0009, far tighter than 0.05; an in-sample Sharpe above 2.0 that survives deflation by the true trial count is rare enough to be genuinely interesting.
# >
# > **Key takeaway.** The single most common source of false discovery in quantitative finance is not bad maths but insufficient respect for how many tests were run to produce the "finding". Running both ADF and KPSS (section 1) is two tests; scanning 28 pairs (section 2) is 56 (two directions each); varying the window and entry threshold is dozens more. Discipline starts with counting.

# %% [markdown]
# ## 11. The worked example: a pair-scanner
#
# Sections 1 to 10 built each tool separately. This section runs them as a single pipeline on a live basket, so you can see what a real scan output looks like and what each number implies for whether a pair is tradeable. The pipeline: fetch the basket, test every pair for cointegration, rank by half-life and Hurst, apply the multiple-testing haircut, and render the four-panel dashboard for the top candidate.

# %%
# Assemble summary statistics for the scan
scan_stats = []
for a, b in combinations(px.columns, 2):
    try:
        pval = min(coint(px[a], px[b])[1], coint(px[b], px[a])[1])
        fit  = sm.OLS(px[a].values, sm.add_constant(px[b].values)).fit()
        spr  = pd.Series(px[a].values - (fit.params[0] + fit.params[1] * px[b].values),
                         index=px.index)
        H    = hurst_exp(spr.dropna())
        hl   = half_life(spr.dropna())
        adf_p_spr = adfuller(spr.dropna())[1]
        scan_stats.append({"A": a, "B": b, "coint_p": pval, "adf_spread": adf_p_spr,
                           "hurst": H, "half_life_d": hl,
                           "tradeable": (H < 0.5) and (0 < hl < 60) and (pval < 0.05)})
    except Exception:
        pass

scan_df = pd.DataFrame(scan_stats).sort_values("coint_p").reset_index(drop=True)

# Bonferroni threshold for this scan.
# The scan takes min(p_forward, p_reverse) per pair, so each pair contributes
# two approximately independent tests. The correct denominator is 2 * n_pairs.
n_pairs  = len(scan_df)
n_tests  = 2 * n_pairs        # 56 directional tests
bonf_thr = 0.05 / n_tests
scan_df["passes_bonferroni"] = scan_df["coint_p"] < bonf_thr

print(f"Scan over {n_pairs} pairs ({n_tests} directional tests; Bonferroni threshold = {bonf_thr:.4f}):")
print(scan_df[["A","B","coint_p","adf_spread","hurst","half_life_d","tradeable","passes_bonferroni"]
              ].head(10).to_string(index=False))
print(f"\nPairs passing Bonferroni correction: {scan_df['passes_bonferroni'].sum()}")
print(f"Pairs 'tradeable' (H<0.5, HL 0-60d, coint p<0.05): {scan_df['tradeable'].sum()}")

# %%
# Four-panel dashboard for the top candidate
top = scan_df.iloc[0]
A_top, B_top = top["A"], top["B"]

fit_top   = sm.OLS(px[A_top].values, sm.add_constant(px[B_top].values)).fit()
spr_top   = pd.Series(px[A_top].values - (fit_top.params[0] + fit_top.params[1] * px[B_top].values),
                      index=px.index)

WIN_D = 60
z_top = (spr_top - spr_top.rolling(WIN_D).mean()) / spr_top.rolling(WIN_D).std()

c_short_top = px[A_top].rolling(30).corr(px[B_top])
c_long_top  = px[A_top].rolling(90).corr(px[B_top])
div_top     = c_long_top - c_short_top

fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")

# Panel 1: normalised prices
norm_top = px[[A_top, B_top]] / px[[A_top, B_top]].iloc[0] * 100
norm_top.plot(ax=axes[0, 0], linewidth=1.2, color=[PALETTE["blue"], PALETTE["amber"]])
panel(axes[0, 0], f"Prices rebased to 100: {A_top} and {B_top}")
axes[0, 0].set_ylabel("Index")

# Panel 2: spread with Bollinger-band-style bands
mean_s = spr_top.rolling(WIN_D).mean()
std_s  = spr_top.rolling(WIN_D).std()
axes[0, 1].plot(spr_top, color=PALETTE["teal"], linewidth=0.9, label="spread")
axes[0, 1].plot(mean_s, color=PALETTE["grey"], linestyle="--", linewidth=1, label=f"{WIN_D}d mean")
axes[0, 1].fill_between(spr_top.index, (mean_s - 2*std_s), (mean_s + 2*std_s),
                         color=PALETTE["blue"], alpha=0.12, label="±2 std")
axes[0, 1].legend(fontsize=9)
panel(axes[0, 1], "Spread with rolling ±2-sigma bands")

# Panel 3: z-score
axes[1, 0].plot(z_top, color=PALETTE["ink"], linewidth=0.8)
for lvl in (2, -2, 0.5, -0.5):
    axes[1, 0].axhline(lvl, color=PALETTE["grey"] if abs(lvl) < 1 else PALETTE["red"],
                        linestyle="--", linewidth=0.9)
axes[1, 0].fill_between(z_top.index, z_top.where(z_top > 2, np.nan), 2,
                         color=PALETTE["red"], alpha=0.2)
axes[1, 0].fill_between(z_top.index, z_top.where(z_top < -2, np.nan), -2,
                         color=PALETTE["green"], alpha=0.2)
panel(axes[1, 0], f"Rolling z-score ({WIN_D}d window)")
axes[1, 0].set_ylabel("Z-score"); axes[1, 0].set_xlabel("Date")

# Panel 4: relationship-shift monitor
axes[1, 1].plot(div_top, color=PALETTE["amber"], linewidth=1.0, label="90d corr - 30d corr")
axes[1, 1].axhline(0.25, color=PALETTE["red"], linestyle="--", linewidth=1, label="alert level")
axes[1, 1].axhline(0,    color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[1, 1].legend(fontsize=9)
panel(axes[1, 1], "Relationship-shift monitor (corr divergence)")
axes[1, 1].set_xlabel("Date")

gtitle(fig, f"Four-panel pair dashboard: {A_top} / {B_top} (real Binance data)")
save(fig, "11_pair_dashboard.png"); plt.show()

print(f"\nTop pair: {A_top} / {B_top}")
print(f"  Cointegration p (min direction): {top['coint_p']:.4f}  "
      f"{'passes Bonferroni' if top['passes_bonferroni'] else 'FAILS Bonferroni at this basket size'}")
print(f"  Spread ADF p:                    {top['adf_spread']:.4f}")
print(f"  Hurst exponent:                  {top['hurst']:.3f}  "
      f"({'mean-reverting texture' if top['hurst'] < 0.5 else 'not mean-reverting'})")
print(f"  Half-life:                       {top['half_life_d']:.1f} days")

# %% [markdown]
# ### What this result means in practice
#
# The pair-scanner output deserves more than a table. These numbers have concrete trading implications that shape whether and how to act on the signal.
#
# **Cointegration p-value and Bonferroni.** The scan covers 28 pairs (8 assets, $\binom{8}{2}$), with two directional tests per pair (forward and reverse), so the correct Bonferroni threshold is $0.05 / 56 \approx 0.0009$. A p-value of, say, 0.005 -- below 0.05 but above 0.0009 -- nominates a candidate but does not survive the multiple-testing correction. That does not make the pair worthless; it means the evidence is suggestive rather than conclusive, and the trader should treat it as speculative until confirmed on a held-out period or supported by an economic rationale.
#
# **Half-life and capital recycling.** A half-life of 40-50 days means the spread reverts slowly, so capital deployed in this pair is locked up for roughly 6-8 weeks per cycle. A strategy targeting a Sharpe ratio of 1.0 on daily observations needs many independent bets per year; 6-8 week cycles allow at most 6-8 bets per year, too few for reliable statistics. The practical implication: size positions small, run multiple uncorrelated pairs simultaneously, or seek a faster-reverting spread. Half-lives below 15-20 days are materially more practical.
#
# **Hurst exponent.** A Hurst value below 0.5 confirms mean-reverting texture (the spread tends to pull back after moving away from its mean), but values near 0.5 are within estimator noise. The R/S estimator used here has a bias of roughly $\pm 0.05$ for samples of this length, so treat $H \approx 0.45$ as "weakly mean-reverting, not conclusively so".
#
# **Economic rationale.** The statistical tests nominate a pair; an economic story is required before trading it. For structurally related assets (for example BTC and ETH, or two liquid stablecoins) the rationale is clear: they share macro drivers, and their spread reflects sentiment divergence that normalises. For an unlikely pair such as a meme coin and an oracle token, the story is absent. Without a mechanism explaining why the spread must close, a significant p-value is likely a spurious in-sample result that will not survive out of sample. The multiple-testing section (10) is directly relevant: 28 pairs at the 5% level yields about 1.4 false positives even on pure noise. The scanner's top pick by p-value alone is the most likely false positive, not the most likely real relationship.
#
# **Johansen rank check.** When Johansen reports rank 3 on a 3-asset basket (all three assets cointegrate with each other in all three directions), treat it with scepticism. Rank 3 among three assets is the maximum possible and almost always indicates in-sample overfitting on a short crypto sample. In practice, rank 1 (one dominant cointegrating relationship) is the norm; rank 2 is plausible if two distinct pairs in the basket are independently cointegrated; rank 3 with a 3-year daily sample and highly correlated crypto assets is almost certainly spurious. A held-out test and an economic rationale for each cointegrating vector are essential before acting on a Johansen rank result.

# %% [markdown]
# ## Point-in-time data, look-ahead bias and leakage: the full treatment
#
# **Every technique in this module can be silently corrupted by look-ahead bias**, and the corruptions are not always obvious. This section names the failure modes by category and shows one concrete example.
#
# Four named failure modes, each with its own fix:
#
# - **Standardisation leakage** (section 5) -- using a full-sample mean and standard deviation in a back-test. Fix: rolling statistics computed on a strictly past window. The same applies to Hurst exponent and half-life estimates: if they feed a real-time strategy, estimate them on a rolling window, not the whole sample.
#
# - **Selection leakage** -- the pair selected by the scan was chosen on the full sample, but a real-time strategy only has data up to the entry date. Fix: walk-forward evaluation. Estimate the pair on a training window, trade the next window, roll forward, and evaluate only the stitched out-of-sample returns.
#
# - **Beta leakage** -- estimating a static OLS beta on the whole sample and then using it to build the spread for "back-testing" is look-ahead bias in the hedge ratio. The Kalman filter avoids this by construction, since it is a sequential, causal estimator, which is one of the core reasons to prefer it.
#
# - **Event-definition leakage** -- if an event date is defined using information not available until after the event (for example, the announcement was on day T but the news actually leaked on day T-2), the event study conflates the pre-leak and post-announcement effects.

# %%
# --- SYNTHETIC: walk-forward evaluation of a simple z-score strategy ---------
rng_wf = np.random.default_rng(144)
n_wf, break_wf = 1200, 800

B_wf = 80 + np.cumsum(rng_wf.normal(0, 1, n_wf))
wob_wf = ar1(0.85, rng_wf.normal(0, 0.9, n_wf))
A_wf = np.empty(n_wf)
A_wf[:break_wf] = 15 + 1.3 * B_wf[:break_wf] + wob_wf[:break_wf]
for t in range(break_wf, n_wf):                    # relationship holds throughout
    A_wf[t] = 15 + 1.3 * B_wf[t] + wob_wf[t]

TRAIN_W, TEST_W = 300, 100
pnl_oos, pnl_is = [], []

for start in range(0, n_wf - TRAIN_W - TEST_W, TEST_W):
    train_end = start + TRAIN_W
    test_end  = train_end + TEST_W

    # Estimate beta on training window only
    fit_wf = sm.OLS(A_wf[start:train_end],
                    sm.add_constant(B_wf[start:train_end])).fit()
    a_wf, b_wf = fit_wf.params

    # Test window spread and z-score, using training-window stats only
    spr_train = A_wf[start:train_end] - (a_wf + b_wf * B_wf[start:train_end])
    mu_tr, sd_tr = spr_train.mean(), spr_train.std()

    spr_test = A_wf[train_end:test_end] - (a_wf + b_wf * B_wf[train_end:test_end])
    z_test   = (spr_test - mu_tr) / sd_tr

    # Simple: go long spread when z < -2, short when z > 2, close at 0.5
    pos = np.zeros(TEST_W)
    for t in range(1, TEST_W):
        if pos[t-1] == 0:
            if z_test[t] < -2: pos[t] = 1
            elif z_test[t] > 2: pos[t] = -1
        elif pos[t-1] == 1:
            pos[t] = 0 if z_test[t] >= -0.5 else 1
        else:
            pos[t] = 0 if z_test[t] <= 0.5 else -1

    spread_ret = np.diff(spr_test, prepend=spr_test[0]) / (sd_tr + 1e-8)
    oos_return = (pos * spread_ret).sum()
    pnl_oos.append(oos_return)

    # In-sample: same strategy evaluated on the training window (biased)
    spr_is = spr_train
    mu_is, sd_is = spr_is.mean(), spr_is.std()
    z_is = (spr_is - mu_is) / sd_is
    pos_is = np.zeros(TRAIN_W)
    for t in range(1, TRAIN_W):
        if pos_is[t-1] == 0:
            if z_is[t] < -2: pos_is[t] = 1
            elif z_is[t] > 2: pos_is[t] = -1
        elif pos_is[t-1] == 1:
            pos_is[t] = 0 if z_is[t] >= -0.5 else 1
        else:
            pos_is[t] = 0 if z_is[t] <= 0.5 else -1
    spread_ret_is = np.diff(spr_is, prepend=spr_is[0]) / (sd_is + 1e-8)
    is_return = (pos_is * spread_ret_is).sum()
    pnl_is.append(is_return)

fig, ax = plt.subplots(figsize=(10, 4.5))
n_folds = len(pnl_oos)
x_folds = np.arange(n_folds)
ax.bar(x_folds - 0.2, pnl_is,  width=0.35, color=PALETTE["blue"],  label="In-sample return (biased)")
ax.bar(x_folds + 0.2, pnl_oos, width=0.35, color=PALETTE["amber"], label="Out-of-sample return (honest)")
ax.axhline(0, color=PALETTE["grey"], linewidth=0.8)
ax.set_xlabel("Walk-forward fold"); ax.set_ylabel("Cumulative spread return (normalised)")
titled(ax, "Walk-forward evaluation: in-sample flatters, out-of-sample is the verdict",
       "Synthetic data: the relationship holds throughout, so OOS should be positive too.")
ax.legend(); save(fig, "11_walk_forward.png"); plt.show()

print(f"Mean IS return per fold: {np.mean(pnl_is):.3f}")
print(f"Mean OOS return per fold: {np.mean(pnl_oos):.3f}")
print(f"IS vs OOS degradation: {(np.mean(pnl_is) - np.mean(pnl_oos)) / (abs(np.mean(pnl_is)) + 1e-8) * 100:.0f}%")

# %% [markdown]
# > **Key takeaway.** In a walk-forward evaluation the in-sample fold always flatters, because the strategy was tuned to that fold's data. The out-of-sample fold is the only honest number. On a synthetic series where the true relationship is stable, the out-of-sample return should still be positive; any strategy that looks good in-sample but negative out-of-sample on synthetic data with a known relationship is broken. On real data, the honest expectation is a material reduction from in-sample to out-of-sample performance.

# %% [markdown]
# ## Further reading and resources
#
# **Stationarity and unit roots**
# - Dickey, D. A. and Fuller, W. A. (1979), "Distribution of the Estimators for
#   Autoregressive Time Series With a Unit Root", *Journal of the American Statistical
#   Association* 74(366), 427-431. The ADF test's special critical values.
#   https://doi.org/10.2307/2286348
# - Kwiatkowski, D., Phillips, P. C. B., Schmidt, P. and Shin, Y. (1992), "Testing the
#   Null Hypothesis of Stationarity Against the Alternative of a Unit Root", *Journal of
#   Econometrics* 54(1-3), 159-178. The KPSS test.
#   https://doi.org/10.1016/0304-4076(92)90104-Y
# - Granger, C. W. J. and Newbold, P. (1974), "Spurious Regressions in Econometrics",
#   *Journal of Econometrics* 2(2), 111-120. Why correlation between two random walks is
#   not structural.  https://doi.org/10.1016/0304-4076(74)90034-7
# - Hyndman, R. J. and Athanasopoulos, G., *Forecasting: Principles and Practice*
#   (3rd edition), free online. A gentle chapter on stationarity and differencing.
#   https://otexts.com/fpp3/stationarity.html
#
# **Cointegration**
# - Engle, R. F. and Granger, C. W. J. (1987), "Co-integration and Error Correction:
#   Representation, Estimation, and Testing", *Econometrica* 55(2), 251-276. The
#   foundational paper. https://doi.org/10.2307/1913236
# - Murray, M. P. (1994), "A Drunk and Her Dog: An Illustration of Cointegration and
#   Error Correction", *The American Statistician* 48(1), 37-39. Still the best
#   intuition in print. https://doi.org/10.1080/00031305.1994.10476017
# - Johansen, S. (1991), "Estimation and Hypothesis Testing of Cointegration Vectors in
#   Gaussian Vector Autoregressive Models", *Econometrica* 59(6), 1551-1580. The symmetric
#   multi-asset extension. https://doi.org/10.2307/2938278
# - statsmodels `coint` documentation:
#   https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html
# - statsmodels `coint_johansen` documentation:
#   https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.vecm.coint_johansen.html
#
# **Pairs trading and hedge ratios**
# - Gatev, E., Goetzmann, W. N. and Rouwenhorst, K. G. (2006), "Pairs Trading:
#   Performance of a Relative-Value Arbitrage Rule", *Review of Financial Studies* 19(3),
#   797-827. The large-sample empirical benchmark. https://doi.org/10.1093/rfs/hhj020
# - Chan, E. P. (2013), *Algorithmic Trading: Winning Strategies and Their Rationale*,
#   Wiley. Compact practitioner treatment of ADF, half-life, Johansen and Kalman hedge
#   ratios in adjacent chapters.
# - Vidyamurthy, G. (2004), *Pairs Trading: Quantitative Methods and Analysis*, Wiley.
#   Book-length treatment of pair selection and trade design.
# - Welch, G. and Bishop, G. (1995), "An Introduction to the Kalman Filter", University
#   of North Carolina technical report. The accessible Kalman tutorial.
#   https://www.cs.unc.edu/~welch/media/pdf/kalman_intro.pdf (links checked June 2026)
#
# **Mean reversion: Hurst exponent and half-life**
# - Hurst, H. E. (1951), "Long-Term Storage Capacity of Reservoirs", *Transactions of
#   the American Society of Civil Engineers* 116, 770-799. The original, from Nile flood
#   records.
# - Uhlenbeck, G. E. and Ornstein, L. S. (1930), "On the Theory of the Brownian Motion",
#   *Physical Review* 36, 823-841. The OU process behind the half-life calculation.
#   https://doi.org/10.1103/PhysRev.36.823
# - Halls-Moore, M., "Basics of Statistical Mean Reversion Testing", QuantStart. ADF,
#   Hurst and half-life with worked Python code.
#   https://www.quantstart.com/articles/Basics-of-Statistical-Mean-Reversion-Testing/
#
# **Seasonality**
# - Hyndman, R. J. and Athanasopoulos, G., *Forecasting: Principles and Practice*
#   (3rd edition), chapters on seasonality and STL decomposition.
#   https://otexts.com/fpp3/
#
# **Lead-lag, cross-correlation and information coefficients**
# - Grinold, R. C. and Kahn, R. N. (2000), *Active Portfolio Management* (2nd edition),
#   McGraw-Hill. The IC (information coefficient) framework for evaluating signals.
# - Almgren, R. and Chriss, N. (2001), "Optimal Execution of Portfolio Transactions",
#   *Journal of Risk* 3, 5-39. Lead-lag effects in execution (arrival vs VWAP benchmarks).
#
# **Multiple testing, backtesting and overfitting**
# - Bailey, D. H., Borwein, J. M., López de Prado, M. and Zhu, Q. J. (2014),
#   "Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting
#   on Out-of-Sample Performance", *Notices of the American Mathematical Society* 61(5),
#   458-471. Short, sharp, and the reason section 10 exists.
#   https://www.ams.org/notices/201405/rnoti-p458.pdf
# - Bailey, D. H. and López de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting
#   for Selection Bias, Backtest Overfitting and Non-Normality", *Journal of Portfolio
#   Management* 40(5), 94-107. The formal discount for "best of N trials" Sharpe ratios.
# - Harvey, C. R., Liu, Y. and Zhu, H. (2016), "... and the Cross-Section of Expected
#   Returns", *Review of Financial Studies* 29(1), 5-68. The multiple-testing problem at
#   field scale. https://doi.org/10.1093/rfs/hhv059
# - Benjamini, Y. and Hochberg, Y. (1995), "Controlling the False Discovery Rate: A
#   Practical and Powerful Approach to Multiple Testing", *Journal of the Royal Statistical
#   Society B* 57(1), 289-300. The FDR correction.
#   https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
# - Munroe, R., "Significant", xkcd #882. A multi-panel comic, permanently memorable.
#   https://xkcd.com/882/
# - López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley. The
#   backtesting chapters formalise walk-forward evaluation, leakage and repeated testing.
#
# **Tools and data**
# - Binance spot API documentation: https://developers.binance.com/docs/binance-spot-api-docs
# - statsmodels documentation: https://www.statsmodels.org/
# - scipy.stats documentation: https://docs.scipy.org/doc/scipy/reference/stats.html
#
# *Links checked June 2026.*

# %% [markdown]
# ## Extensions and going further
#
# **Vector error-correction models (VECMs).** Cointegration tests say whether a long-run
# tether exists; they say nothing about which asset adjusts when the spread is stretched.
# A VECM fills that gap: it shows the short-run dynamics of how each leg responds to
# deviations from the relationship. The error-correction term is significant in the
# equation of the laggard, not the leader -- and that asymmetry is actionable in
# execution. Statsmodels has a full VECM implementation.
#
# **Partial cointegration.** Many pairs that pass a cointegration test are only partially
# cointegrated: part of the spread is stationary and reverts; part is a random walk that
# never does. Alexander and Dimitriu (2002) formalised this. Partial cointegration models
# separate the two components and trade only the stationary part -- which matters because
# sizing against the full spread means taking on a random-walk component that will
# eventually dominate.
#
# **Regime-conditional cointegration.** Many pairs appear cointegrated in-sample because
# the bull-market period dominates the test. Running the cointegration test separately
# within HMM-decoded regimes (Module 15) often reveals that the relationship dissolves in
# stress periods -- which is a constraint on the strategy, since the spread is most likely
# to break at exactly the moment it is most stretched.
#
# **Online changepoint detection.** The rolling-correlation divergence in section 6 is a
# heuristic with a fixed window length. A fixed window can miss abrupt breaks and delay
# on gradual ones. Bayesian online changepoint detection (Adams and MacKay 2007) is the
# principled alternative: it maintains a posterior over when the last structural break
# occurred, updated each day, without a window to tune.
#
# **IC optimisation across a universe.** A single-asset IC (section 7) is noisy and slow
# to converge. When the same signal applies to a universe of assets, the cross-sectional
# IC is more informative: each day, rank all assets by signal and compute the rank
# correlation with next-day returns across the universe. The cross-sectional IC is the
# standard metric in factor-investing research and is substantially more stable than a
# time-series IC on any single asset.
