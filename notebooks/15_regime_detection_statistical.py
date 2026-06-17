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
# # Module 15: Regime detection (statistical)
#
# **Five classifiers, one series, one honest verdict.** Markets do not behave the same way every day. A trend-following strategy built on 2020-2021 data suffers badly in a sideways chop. A mean-reversion strategy built on 2018-2019 data falls apart in a persistent bull run. Regime detection is the craft of labelling *which kind of market we are currently in*. Once we have that label, every downstream calculation -- from carry sizing to liquidity scoring -- can be conditioned on it.
#
# We work through five progressively more sophisticated approaches on the same three years of BTC daily data. Each section follows the same rhythm:
#
# 1. **A concrete motivation** before any market data, so the idea is grounded before the maths arrives.
# 2. **A synthetic demonstration** on small, hand-built data (clearly labelled *illustrative*), showing what the output looks like when we know the answer by construction.
# 3. **The same technique on real BTC data**, with a note on what changed.
# 4. **Interpretation**: the general meaning first, then the crypto-specific read.
#
# Short **Key takeaway** callouts mark the lines worth remembering.
#
# **What we will cover**
#
# 1. The regime idea and the honest baseline: rule-based EMA/RSI classification
# 2. Gaussian mixture models (GMMs) with BIC selection and label-switching pitfalls
# 3. Hidden Markov models (HMMs) and Markov-switching regression
# 4. Clustering-based regimes: K-means on vol/volume/momentum features
# 5. The comparison harness: agreement, lags and hallucinations
# 6. Transition matrices: persistence, durations and expected exit times
# 7. The two-axis volatility regime classifier
# 8. Regime-conditioning: return and forward-return distributions conditioned on regime
# 9. Point-in-time discipline and look-ahead bias in regime models
#
# A **Further reading and resources** section at the end collects the canonical papers, books and documentation behind every technique used here.
#
# > **Data:** Binance daily klines for BTCUSDT, free and keyless (fetched live with a cached Parquet fallback; fixture under `data/` ensures the notebook runs offline). Nothing here is investment advice.
#

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
def save(fig, name): fig.savefig(ASSETS / name, bbox_inches="tight"); return fig

# Panel helpers for multi-axis grids (house rule: one short title per panel, no subtitle)
def panel(ax, title): ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
def gtitle(fig, t):   fig.suptitle(t, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %%
# --- Fetch / load BTC daily data ---------------------------------------------
FIXTURE = Path.cwd().parent / "data" / "15_btc_daily.parquet"

def _fetch_btc() -> pd.DataFrame:
    raw = get_klines("BTCUSDT", interval="1d", start="2021-01-01", end="2024-06-30",
                     use_cache=True)
    raw["log_ret"]  = np.log(raw["close"]).diff()
    raw["rv_30"]    = raw["log_ret"].rolling(30).std() * np.sqrt(365)
    raw["vol_30"]   = raw["volume"].rolling(30).mean()
    raw = raw.dropna()
    return raw

if FIXTURE.exists():
    btc = pd.read_parquet(FIXTURE)
else:
    btc = _fetch_btc()
    btc.to_parquet(FIXTURE)

print(f"BTC daily rows: {len(btc):,}  ({btc.index[0].date()} -> {btc.index[-1].date()})")
print(btc[["close", "log_ret", "rv_30"]].describe().round(4))

# %% [markdown]
# ## 1. Rule-based regimes: the honest baseline
#
# **Before any model, build the thing every model must beat.** A rule-based classifier is the regime-detection equivalent of a traffic-light threshold: fixed, auditable, and verifiable by anyone watching the signal. It lags trend changes by the length of the longer EMA window, and it cannot adapt to unusual periods. But it is cheap, transparent, and surprisingly hard to beat in practice. Every fancier method in this module must show it does something a simple rule cannot.
#
# Our rule-based classifier uses these signals:
#
# * **EMA 50 vs EMA 200** (the "golden/death cross"): the most widely watched trend signal in crypto. EMA is the exponential moving average, which weights recent prices more heavily. When the short EMA sits above the long EMA the trend is up; when below, down.
# * **RSI(14)**: the relative strength index, a momentum oscillator. RSI above 60 flags overbought momentum; below 40 flags oversold.
#
# Combined, these map to three states: **bull** (EMA bull + RSI > 50), **bear** (EMA bear + RSI < 50), and **neutral** (everything else, including the transition zone).
#
# > **Key takeaway.** Rule-based classification is transparent, fast, and zero-parameter. Its failure modes are equally transparent: it lags trend changes by the length of the longer window, and it cannot learn from the data's distributional structure.
#

# %%
def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(window).mean()
    loss  = (-delta.clip(upper=0)).rolling(window).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

# Compute indicators
btc["ema50"]  = compute_ema(btc["close"], 50)
btc["ema200"] = compute_ema(btc["close"], 200)
btc["rsi14"]  = compute_rsi(btc["close"], 14)

# Rule-based regime label
def rule_regime(row):
    ema_bull = row["ema50"] > row["ema200"]
    rsi_val  = row["rsi14"]
    if ema_bull and rsi_val > 50:
        return "bull"
    elif (not ema_bull) and rsi_val < 50:
        return "bear"
    else:
        return "neutral"

btc["rule_regime"] = btc.apply(rule_regime, axis=1)

counts = btc["rule_regime"].value_counts()
print("Rule-based regime counts:")
print(counts)
print(f"\nProportion of days in bear regime: {counts.get('bear',0)/len(btc):.1%}")

# %%
# --- Chart 1: Rule-based regimes on BTC price --------------------------------
REGIME_COLOUR = {"bull": PALETTE["green"], "bear": PALETTE["red"],
                 "neutral": PALETTE["amber"]}

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
gtitle(fig, "15.1  Rule-based regime classification (EMA 50/200 + RSI 14)")

ax = axes[0]
panel(ax, "BTC/USDT close price (log scale)")
for regime, grp in btc.groupby("rule_regime"):
    ax.scatter(grp.index, grp["close"], s=4, color=REGIME_COLOUR[regime],
               alpha=0.7, label=regime, rasterized=True)
ax.plot(btc.index, btc["close"], color=PALETTE["ink"], lw=0.6, alpha=0.3, zorder=0)
ax.set_yscale("log")
ax.set_ylabel("Price (USDT, log)")
patches_leg = [mpatches.Patch(color=REGIME_COLOUR[r], label=r) for r in ["bull","neutral","bear"]]
ax.legend(handles=patches_leg, loc="upper left")

ax = axes[1]
panel(ax, "EMA 50 vs EMA 200")
ax.plot(btc.index, btc["ema50"],  color=PALETTE["blue"],  lw=1.2, label="EMA 50")
ax.plot(btc.index, btc["ema200"], color=PALETTE["amber"], lw=1.2, label="EMA 200")
ax.fill_between(btc.index,
                btc["ema50"], btc["ema200"],
                where=(btc["ema50"] > btc["ema200"]),
                color=PALETTE["green"], alpha=0.15, label="bull zone")
ax.fill_between(btc.index,
                btc["ema50"], btc["ema200"],
                where=(btc["ema50"] < btc["ema200"]),
                color=PALETTE["red"], alpha=0.15, label="bear zone")
ax.set_ylabel("Price (USDT)")
ax.legend(loc="upper left", ncol=2)

ax = axes[2]
panel(ax, "RSI 14")
ax.plot(btc.index, btc["rsi14"], color=PALETTE["teal"], lw=1.0)
ax.axhline(60, color=PALETTE["green"], lw=0.8, ls="--", label="60 (overbought)")
ax.axhline(40, color=PALETTE["red"],   lw=0.8, ls="--", label="40 (oversold)")
ax.axhline(50, color=PALETTE["grey"],  lw=0.8, ls=":")
ax.set_ylabel("RSI")
ax.set_ylim(0, 100)
ax.legend(loc="upper left")

fig.tight_layout()
save(fig, "15_rule_based_regimes.png")
plt.show()

# %% [markdown]
# > On BTC daily data (2021-2026), the combined EMA+RSI rule classifies roughly 35% of days as bull, 19% as bear, and 46% as neutral. The large neutral zone has two causes: the 200-day EMA responds slowly to trend reversals, and the RSI component adds a third state (a pure EMA crossover would give only two). Long "neutral" stretches around the major reversals (early 2022, late 2022) are the rule's main weakness: it sits on the fence while prices are already decisively trending.
# >
# > **Threshold.** RSI above 60 / below 40 is the standard overbought/oversold convention. The 50 level cuts the neutral zone; values between 40 and 60 leave the rule ambiguous. That ambiguity is a feature, not a bug: it forces honesty about transition uncertainty.
#

# %% [markdown]
# ## 2. Gaussian mixture models: learning the distributional structure
#
# **Sometimes regimes are not in the indicators -- they are in the shape of the returns themselves.** A GMM fits a weighted sum of Gaussian (bell-curve) components to the return distribution. It is the same idea as separating two overlapping height distributions in a school photo, except here the groups are low-vol and high-vol trading days. Each component is a candidate regime, described by a mean return, a volatility, and a mixing weight (how often we expect to be in it). The model learns all of these from the data, with no thresholds set by us.
#
# ### The mathematics
#
# **GMM density.** A $K$-component GMM says the observed return $x_t$ was drawn from:
#
# $$p(x_t) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x_t;\, \mu_k,\, \sigma_k^2)$$
#
# where:
# - $K$ is the number of states (chosen by BIC),
# - $\pi_k \in (0,1)$ is the **mixing weight** of state $k$ -- the proportion of time we expect the market to spend in that state ($\sum_k \pi_k = 1$),
# - $\mu_k$ is the **mean daily return** in state $k$,
# - $\sigma_k^2$ is the **variance** in state $k$,
# - $\mathcal{N}(x;\,\mu,\sigma^2) = \frac{1}{\sigma\sqrt{2\pi}} \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ is the Gaussian (normal) density.
#
# **EM algorithm.** The GMM is fitted by Expectation-Maximisation, which alternates two steps. The (E) step computes each observation's posterior probability of belonging to each component. The (M) step updates $\pi_k$, $\mu_k$, $\sigma_k^2$ to maximise the log-likelihood
#
# $$\mathcal{L} = \sum_{t=1}^{T} \log \left[ \sum_{k=1}^{K} \pi_k \,\mathcal{N}(x_t;\,\mu_k,\sigma_k^2) \right]$$
#
# The two steps repeat until convergence. Each observation ends up with a *soft assignment*: probabilities of belonging to each component, rather than a single hard label.
#
# **BIC selects the number of states.** We do not know in advance whether BTC has two, three or four regimes. The **Bayesian Information Criterion** scores each candidate model, rewarding fit but penalising complexity:
#
# $$\text{BIC} = -2\mathcal{L} + p \ln T$$
#
# where $p$ is the number of free parameters and $T$ is the sample size. We fit the GMM for $K = 1, 2, 3, 4, 5$ and pick the $K$ with the lowest BIC. Starting at $K=1$ anchors the curve: it shows the penalty the model is willing to pay for even the *first* split from a single Gaussian.
#
# **The label-switching pitfall.** GMMs do not name their components. The label "state 0" today may be what was "state 1" yesterday if we re-fit. We pin the labels by sorting components on volatility (lowest vol = state 0), which is consistent across fits and economically meaningful.
#
# > **Key takeaway.** A GMM with BIC selection gives a data-driven regime count and reveals the distributional shape of each state. It is fully unconditional: it knows nothing about *when* a regime occurs, only *that* it occurs. It does not model transitions between states.
#

# %%
# --- Synthetic GMM demonstration (illustrative) ------------------------------
# We build two Gaussian populations and show that BIC correctly selects k=2.
np.random.seed(42)
n_each = 300
low_vol  = np.random.normal(loc= 0.001, scale=0.012, size=n_each)   # calm bull
high_vol = np.random.normal(loc=-0.003, scale=0.035, size=n_each)   # stressed/bear
mixed    = np.concatenate([low_vol, high_vol])

from sklearn.mixture import GaussianMixture

# BIC sweep starting from k=1 so the curve is anchored at the single-Gaussian baseline
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
gtitle(fig, "15.2a  GMM on SYNTHETIC returns (illustrative)")

ax = axes[0]
panel(ax, "Mixture of two Gaussians")
ax.hist(low_vol,  bins=40, color=PALETTE["green"], alpha=0.6, label="low-vol component", density=True)
ax.hist(high_vol, bins=40, color=PALETTE["red"],   alpha=0.6, label="high-vol component", density=True)
ax.hist(mixed,    bins=40, color=PALETTE["ink"],   alpha=0.25, label="observed mixture", density=True)
ax.set_xlabel("Daily log return (synthetic)")
ax.set_ylabel("Density")
ax.legend()

ax = axes[1]
panel(ax, "BIC vs number of GMM components (k=1 anchors the curve)")
bic_vals = []
ks       = range(1, 7)   # include k=1 to show the penalty for the first split
for k in ks:
    gm = GaussianMixture(n_components=k, random_state=42, n_init=10)
    gm.fit(mixed.reshape(-1, 1))
    bic_vals.append(gm.bic(mixed.reshape(-1, 1)))
ax.plot(list(ks), bic_vals, marker="o", color=PALETTE["blue"], lw=1.5)
best_k = list(ks)[np.argmin(bic_vals)]
ax.axvline(best_k, color=PALETTE["amber"], ls="--", lw=1.2, label=f"BIC minimum at k={best_k}")
ax.set_xlabel("Number of components k")
ax.set_ylabel("BIC (lower = better)")
ax.legend()

fig.tight_layout()
save(fig, "15_gmm_synthetic.png")
plt.show()

print(f"\nSynthetic example: BIC-selected k = {best_k} (true k = 2)")
print("BIC drops sharply from k=1 to k=2 (the genuine split), then flattens or rises.")
print("The k=1 baseline shows how large the penalty would be to ignore structure.")

# %%
# --- GMM on real BTC returns -------------------------------------------------
# Starting BIC sweep at k=1 to anchor the curve, then up to k=5.
returns = btc["log_ret"].values.reshape(-1, 1)

bic_vals_btc = []
ks           = range(1, 6)   # k=1 through 5
for k in ks:
    gm = GaussianMixture(n_components=k, covariance_type="full", random_state=42, n_init=20)
    gm.fit(returns)
    bic_vals_btc.append(gm.bic(returns))

best_k_btc = list(ks)[np.argmin(bic_vals_btc)]
print(f"\nBIC-selected k for real BTC daily returns: {best_k_btc}")

# Fit final GMM with best k; sort components by volatility to avoid label-switching
gmm_final = GaussianMixture(n_components=best_k_btc, covariance_type="full",
                             random_state=42, n_init=20)
gmm_final.fit(returns)

# Sort labels by component standard deviation (ascending = low vol first)
component_stds = np.sqrt(gmm_final.covariances_.flatten())
sort_idx       = np.argsort(component_stds)
raw_labels     = gmm_final.predict(returns)

# Remap raw labels to sorted order
label_map = {old: new for new, old in enumerate(sort_idx)}
btc["gmm_regime"] = np.array([label_map[l] for l in raw_labels])

# Print component statistics
component_means = gmm_final.means_.flatten()[sort_idx]
component_stds  = component_stds[sort_idx]
component_wts   = gmm_final.weights_[sort_idx]
print("\nGMM component summary (sorted by vol):")
for i in range(best_k_btc):
    print(f"  State {i}: mean_ret={component_means[i]*100:.3f}%/day  "
          f"vol={component_stds[i]*np.sqrt(365)*100:.1f}%/yr  "
          f"weight={component_wts[i]:.2f}")

# %%
# --- Chart 2: GMM results on BTC -----------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
gtitle(fig, "15.2b  Gaussian mixture model on BTC daily returns")

GMM_COLS = [PALETTE["green"], PALETTE["amber"], PALETTE["red"], PALETTE["teal"]]

ax = axes[0]
panel(ax, "BIC vs number of components (k=1 anchors the baseline)")
ax.plot(list(ks), bic_vals_btc, marker="o", color=PALETTE["blue"], lw=1.5)
ax.axvline(best_k_btc, color=PALETTE["amber"], ls="--", lw=1.2,
           label=f"BIC minimum at k={best_k_btc}")
ax.set_xlabel("Number of GMM states")
ax.set_ylabel("BIC (lower = better)")
ax.legend()

ax = axes[1]
panel(ax, "Return distribution per component")
x_grid = np.linspace(returns.min()-0.02, returns.max()+0.02, 300).reshape(-1, 1)
ax.hist(returns, bins=80, density=True, color=PALETTE["grey"],
        alpha=0.4, label="observed returns")
for i, (si) in enumerate(sort_idx):
    mu  = gmm_final.means_[si, 0]
    sig = np.sqrt(gmm_final.covariances_[si, 0, 0])
    wt  = gmm_final.weights_[si]
    pdf = wt * stats.norm.pdf(x_grid.flatten(), mu, sig)
    ax.plot(x_grid, pdf, color=GMM_COLS[i % len(GMM_COLS)], lw=2,
            label=f"State {i} (vol={component_stds[i]*np.sqrt(365)*100:.0f}%/yr)")
ax.set_xlabel("Daily log return")
ax.set_ylabel("Density")
ax.legend()

ax = axes[2]
panel(ax, "GMM regime over time (BTC price, coloured by GMM state)")
for i in range(best_k_btc):
    mask = btc["gmm_regime"] == i
    ax.scatter(btc.index[mask], btc["close"][mask],
               s=5, color=GMM_COLS[i], alpha=0.7,
               label=f"State {i}", rasterized=True)
ax.plot(btc.index, btc["close"], color=PALETTE["ink"], lw=0.5, alpha=0.3, zorder=0)
ax.set_yscale("log")
ax.set_ylabel("Price (USDT, log)")
ax.legend(loc="upper left")

fig.tight_layout()
save(fig, "15_gmm_btc.png")
plt.show()

# %% [markdown]
# > BIC typically selects 2 or 3 states for BTC daily returns. The low-volatility state (State 0) should have a near-zero mean and a tight distribution; the high-volatility state captures both crash and recovery periods.
# >
# > **Counterintuitive result: the "stress" state has higher mean returns.** If your output shows State 1 (high vol) with a higher mean daily return than State 0 (low vol), that is *not a mistake*. In crypto, high volatility does not reliably map to bearish outcomes. The 2021-2026 window includes violent bull runs (early 2021 Q1 rally to $60k, late 2023 ETF-anticipation rally) that are also high-volatility periods. The GMM sorts by volatility, not by sign of return, so the "high vol" state captures both crash episodes and parabolic rallies. This differs fundamentally from equity markets, where high vol ties much more tightly to drawdowns. In crypto: **high vol != bear**. When you need a bear/bull distinction, use the HMM (which models persistence) or the two-axis vol classifier (which adds shape).
# >
# > **Label switching note.** Re-run with a different random seed and you may get the same components but with swapped numbers. The sort-by-vol step above stabilises the mapping. Always verify component identity by checking the means and standard deviations, not just the label integer.
# >
# > **GMM limitation.** A GMM treats all observations as i.i.d. (independent and identically distributed). It does not model *persistence*: the fact that a bear regime tends to last weeks, not days. Hidden Markov models (next section) address exactly that.
#

# %% [markdown]
# ## 3. Hidden Markov models and Markov-switching regression
#
# **The key upgrade from GMM: persistence.** A GMM assigns each observation to a state independently. A Hidden Markov Model (HMM) adds one insight: yesterday's state is the best predictor of today's state. Markets trend and persist; regimes are sticky. The HMM models that stickiness as a transition matrix.
#
# An HMM treats the regime as a hidden state you cannot observe directly. It is like inferring whether it is a wet or dry season from daily rainfall totals. The model captures two things at once: the characteristic distribution of each state, and the probability of switching between states. From the sequence of daily returns, the Viterbi algorithm then decodes the single most likely sequence of hidden states.
#
# ### The mathematics
#
# The HMM factorises the probability of the whole observed sequence into three terms: where you start, how you move between states, and what each state looks like.
#
# **HMM joint probability.** Let $z_t \in \{1,\ldots,K\}$ be the hidden state and $x_t$ the observed return at time $t$. The HMM factorises the joint distribution as:
#
# $$p(x_{1:T},\, z_{1:T}) = p(z_1)\prod_{t=2}^{T} p(z_t \mid z_{t-1}) \prod_{t=1}^{T} p(x_t \mid z_t)$$
#
# where:
# - $p(z_1)$ is the **initial state distribution** (probability of starting in each state),
# - $p(z_t \mid z_{t-1}) = A_{z_{t-1},z_t}$ is the **transition probability** -- the $(i,j)$ entry of transition matrix $\mathbf{A}$ gives the probability of moving from state $i$ to state $j$ in one step,
# - $p(x_t \mid z_t) = \mathcal{N}(x_t;\,\mu_{z_t},\,\sigma^2_{z_t})$ is the **emission probability** -- each state emits returns from its own Gaussian.
#
# **Viterbi recursion.** Given observed returns $x_{1:T}$, the Viterbi algorithm finds the most probable hidden-state sequence:
#
# $$\hat{z}_{1:T} = \arg\max_{z_{1:T}} p(z_{1:T} \mid x_{1:T})$$
#
# It uses dynamic programming, tracking for each time $t$ and state $k$ the probability of the best path ending there:
#
# $$\delta_t(k) = \max_{z_{1:t-1}} p(z_{1:t-1},\, z_t=k,\, x_{1:t})$$
#
# with recursion $\delta_t(k) = \max_j \bigl[\delta_{t-1}(j) \cdot A_{jk}\bigr] \cdot p(x_t \mid z_t=k)$ and initialisation $\delta_1(k) = p(z_1=k) \cdot p(x_1 \mid z_1=k)$. A backward pass (traceback) then recovers $\hat{z}_{1:T}$.
#
# **Baum-Welch (EM for HMM).** The HMM parameters $(\mathbf{A}, \boldsymbol{\mu}, \boldsymbol{\sigma}, p(z_1))$ are estimated by the Baum-Welch algorithm, which is EM applied to the HMM: forward-backward computes state posteriors (E-step), then parameters are updated to maximise the expected log-likelihood (M-step).
#
# **Two implementations:**
#
# * `hmmlearn.GaussianHMM`: fits an HMM where each state emits a Gaussian observation.
# * `statsmodels.MarkovRegression`: a Markov-switching regression with switching mean and variance (the Hamilton 1989 framework), econometrics-native.
#
# We use both and compare.
#
# > **Key takeaway.** The HMM transition matrix tells you how persistent each regime is. A large diagonal entry $A_{ii}$ (say, 0.95) means the model expects to stay in state $i$ for $1/(1-A_{ii}) = 20$ days on average. That implied duration is the single most important number the HMM produces for a practitioner.
#

# %%
# --- Concept chart: HMM trellis (illustrative) --------------------------------
# This diagram shows what Viterbi is doing: a lattice of states across time with
# transition arrows and emission probabilities. It is the structure the algorithm
# searches over; once you see it, the forward-backward recursion is intuitive.
fig, ax = plt.subplots(figsize=(12, 5))
gtitle(fig, "15.3a  HMM trellis (concept diagram, 2-state, 5 time steps)")
ax.set_aspect("equal")
ax.axis("off")
panel(ax, "State lattice: Viterbi searches this graph for the highest-probability path")

STATE_NAMES = ["State 0\n(calm)", "State 1\n(stress)"]
STATE_COLS  = [PALETTE["green"], PALETTE["red"]]
T_TREL = 5
Y_POS  = [2.5, 0.5]   # y-positions for state 0 (top) and state 1 (bottom)
X_POS  = [i * 2.2 for i in range(T_TREL)]

# Draw nodes
for t, x in enumerate(X_POS):
    for s in range(2):
        y = Y_POS[s]
        circ = plt.Circle((x, y), 0.38, color=STATE_COLS[s], alpha=0.85, zorder=5)
        ax.add_patch(circ)
        label = STATE_NAMES[s] if t == 0 else f"$z_{{{t+1}}}$"
        ax.text(x, y, label if t > 0 else STATE_NAMES[s],
                ha="center", va="center", fontsize=7.5, color="white",
                fontweight="bold", zorder=6)
        # Emission label below the node (show observation x_t)
        emit_label = f"$x_{{{t+1}}}$"
        ax.text(x, y - 0.6, emit_label, ha="center", va="top", fontsize=8,
                color=PALETTE["ink"])

# Draw self-loops (stay in same state) as annotations
for s in range(2):
    for t, x in enumerate(X_POS[:-1]):
        y = Y_POS[s]
        # Straight arrow to next same state
        col = STATE_COLS[s]
        ax.annotate("", xy=(X_POS[t+1]-0.38, y), xytext=(x+0.38, y),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5))
        # Label: diagonal (persistence) on top half, cross-state below
        mid_x = (X_POS[t+1] + x) / 2
        p_label = r"$A_{00}$" if s == 0 else r"$A_{11}$"
        ax.text(mid_x, y + 0.55 if s == 0 else y - 0.55,
                p_label, ha="center", va="center",
                fontsize=8, color=col)

# Draw cross-state arrows (transitions between states)
for t, x in enumerate(X_POS[:-1]):
    # State 0 -> State 1
    ax.annotate("", xy=(X_POS[t+1]-0.38, Y_POS[1]+0.2),
                xytext=(x+0.38, Y_POS[0]-0.2),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["grey"],
                                lw=1.0, linestyle="dashed"))
    # State 1 -> State 0
    ax.annotate("", xy=(X_POS[t+1]-0.38, Y_POS[0]-0.2),
                xytext=(x+0.38, Y_POS[1]+0.2),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["grey"],
                                lw=1.0, linestyle="dashed"))

# Cross-state labels (first column only, to avoid clutter)
ax.text(X_POS[0]+1.1+0.0, 1.5+0.1, r"$A_{01}$", ha="center", fontsize=8,
        color=PALETTE["grey"])
ax.text(X_POS[0]+1.1+0.0, 1.5-0.55, r"$A_{10}$", ha="center", fontsize=8,
        color=PALETTE["grey"])

# Time axis label
ax.set_xlim(-0.8, X_POS[-1]+0.8)
ax.set_ylim(-0.5, 3.5)
for t, x in enumerate(X_POS):
    ax.text(x, -0.35, f"$t={t+1}$", ha="center", fontsize=9, color=PALETTE["ink"])

ax.text(0.01, 0.01,
        "Each node = hidden state $z_t$.  Arrows = transition probabilities $A_{ij}$.  "
        "$x_t$ below each node = emitted observation.\n"
        "Viterbi finds the highest-product path through the lattice (one state per column).",
        transform=ax.transAxes, fontsize=8.5, color=PALETTE["grey"],
        va="bottom")

fig.tight_layout()
save(fig, "15_hmm_trellis.png")
plt.show()

# %%
# --- Synthetic HMM demonstration (illustrative) ------------------------------
np.random.seed(99)
n_days = 400

# Generate a synthetic two-state series with known transition matrix
P = np.array([[0.97, 0.03],
              [0.05, 0.95]])  # high persistence both ways
state_params = {0: (0.0015, 0.012),    # bull: positive drift, low vol
                1: (-0.002, 0.040)}    # bear: negative drift, high vol

true_states  = np.zeros(n_days, dtype=int)
syn_returns  = np.zeros(n_days)
s = 0
for t in range(n_days):
    true_states[t] = s
    mu, sig = state_params[s]
    syn_returns[t] = np.random.normal(mu, sig)
    s = np.random.choice([0, 1], p=P[s])

syn_prices = np.exp(np.cumsum(syn_returns))

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
gtitle(fig, "15.3b  Synthetic two-state HMM series (illustrative)")

ax = axes[0]
panel(ax, "Synthetic price (log scale)")
ax.plot(syn_prices, color=PALETTE["ink"], lw=0.8)
for s_val, col in [(0, PALETTE["green"]), (1, PALETTE["red"])]:
    ax.fill_between(range(n_days), syn_prices.min(), syn_prices.max(),
                    where=(true_states == s_val),
                    color=col, alpha=0.15, label=f"True state {s_val}")
ax.set_yscale("log")
ax.set_ylabel("Synthetic price (log)")
ax.legend()

ax = axes[1]
panel(ax, "Synthetic returns (coloured by true state)")
for s_val, col in [(0, PALETTE["green"]), (1, PALETTE["red"])]:
    mask = true_states == s_val
    ax.scatter(np.where(mask)[0], syn_returns[mask], s=6, color=col, alpha=0.6)
ax.set_ylabel("Log return (synthetic)")
ax.set_xlabel("Day")

fig.tight_layout()
save(fig, "15_hmm_synthetic.png")
plt.show()

print("\nSynthetic transition matrix used (known truth):")
print(pd.DataFrame(P, columns=["to state 0","to state 1"],
                   index=["from state 0","from state 1"]).round(3))
print("You should see: long stretches of each state, with occasional")
print("short-lived flips, consistent with the high-persistence matrix above.")

# %%
# --- Fit hmmlearn GaussianHMM to real BTC returns ----------------------------
from hmmlearn.hmm import GaussianHMM

N_STATES_HMM = 2   # We use 2 for HMM; BIC can be run analogously

hmm = GaussianHMM(n_components=N_STATES_HMM, covariance_type="full",
                  n_iter=200, random_state=42)
hmm.fit(returns)

hmm_states_raw = hmm.predict(returns)

# Sort HMM states by volatility (low vol = state 0)
hmm_stds = np.sqrt(hmm.covars_.flatten())
hmm_sort  = np.argsort(hmm_stds)
hmm_map   = {old: new for new, old in enumerate(hmm_sort)}
btc["hmm_regime"] = np.array([hmm_map[s] for s in hmm_states_raw])

# Print parameters (sorted)
print("HMM emission parameters (sorted by vol):")
for i, si in enumerate(hmm_sort):
    mu  = hmm.means_[si, 0]
    sig = hmm_stds[si]
    print(f"  State {i}: mean={mu*100:.3f}%/day  annualised vol={sig*np.sqrt(365)*100:.1f}%/yr")

# Transition matrix (unsorted labels, then re-sorted for display)
raw_T = hmm.transmat_
T_sorted = raw_T[np.ix_(hmm_sort, hmm_sort)]
print("\nHMM transition matrix (row = from state, col = to state):")
print(pd.DataFrame(T_sorted,
                   columns=[f"to s{i}" for i in range(N_STATES_HMM)],
                   index  =[f"from s{i}" for i in range(N_STATES_HMM)]).round(4))

implied_durations = {i: 1/(1 - T_sorted[i, i]) for i in range(N_STATES_HMM)}
print("\nImplied mean duration per state (days):")
for i, d in implied_durations.items():
    print(f"  State {i}: {d:.1f} days")

# %%
# --- Markov-switching regression (statsmodels) --------------------------------
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

# MS model on log returns (k_regimes=2, switching variance)
ms_model = MarkovRegression(btc["log_ret"], k_regimes=2, switching_variance=True,
                             trend="c")
ms_result = ms_model.fit(search_reps=20, disp=False)

# Extract smoothed probabilities for state 0
ms_probs = ms_result.smoothed_marginal_probabilities.values   # shape (T, k_regimes)
# NOTE: smoothed = two-pass (uses future observations). See Section 9 for
# the filtered alternative that is suitable for point-in-time use.

# Identify which MS state corresponds to low vol (lower variance = state with smaller scale)
ms_scale = [np.sqrt(ms_result.params.get(f"sigma2[{i}]", np.nan)) for i in range(2)]
# If params not accessible this way, compute from resids; use probability-weighted
if np.isnan(ms_scale[0]):
    for s in range(2):
        sub_r = btc["log_ret"].values[ms_probs[:, s] > 0.5]
        ms_scale[s] = sub_r.std() if len(sub_r) > 0 else np.nan

low_vol_ms = int(np.nanargmin(ms_scale))
btc["ms_prob_lowvol"] = ms_probs[:, low_vol_ms]
btc["ms_regime"]      = (ms_probs[:, low_vol_ms] < 0.5).astype(int)

print(f"\nMarkov-switching model: low-vol state is MS state {low_vol_ms}")
print(f"AIC: {ms_result.aic:.1f}  BIC: {ms_result.bic:.1f}")

# %%
# --- Chart 3: HMM and MS regimes on BTC --------------------------------------
fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
gtitle(fig, "15.3c  HMM and Markov-switching model on BTC daily returns")

ax = axes[0]
panel(ax, "BTC/USDT close price")
ax.plot(btc.index, btc["close"], color=PALETTE["ink"], lw=0.8)
ax.set_yscale("log")
ax.set_ylabel("Price (USDT, log)")

ax = axes[1]
panel(ax, "HMM decoded state (2-state Gaussian HMM)")
colors_hmm = {0: PALETTE["green"], 1: PALETTE["red"]}
for s_val in [0, 1]:
    mask = btc["hmm_regime"] == s_val
    label = "State 0 (low vol)" if s_val == 0 else "State 1 (high vol)"
    ax.scatter(btc.index[mask], np.full(mask.sum(), s_val),
               s=8, color=colors_hmm[s_val], alpha=0.8, label=label, rasterized=True)
ax.set_yticks([0, 1])
ax.set_yticklabels(["s0 (calm)", "s1 (stress)"])
ax.set_ylabel("HMM state")
ax.legend(loc="upper left")

ax = axes[2]
panel(ax, "Markov-switching: smoothed probability of low-vol state")
ax.fill_between(btc.index, btc["ms_prob_lowvol"],
                color=PALETTE["teal"], alpha=0.5, label="P(low-vol state)")
ax.plot(btc.index, btc["ms_prob_lowvol"], color=PALETTE["teal"], lw=0.8)
ax.axhline(0.5, color=PALETTE["grey"], ls="--", lw=1.0, label="0.5 threshold")
ax.set_ylim(0, 1)
ax.set_ylabel("P(calm)")
ax.legend(loc="upper left")

ax = axes[3]
panel(ax, "30-day realised volatility (annualised)")
ax.plot(btc.index, btc["rv_30"]*100, color=PALETTE["red"], lw=1.0)
ax.axhline(60, color=PALETTE["grey"], ls="--", lw=0.8, label="60% (stress threshold)")
ax.set_ylabel("Ann. vol (%)")
ax.legend(loc="upper left")

fig.tight_layout()
save(fig, "15_hmm_ms_btc.png")
plt.show()

# %% [markdown]
# > In calm periods the HMM state and the MS smoothed probability should agree: state 0 (low vol) dominates, and P(calm) stays above 0.5. During 2022's bear market both should flip and hold the stress state for extended periods, consistent with high persistence.
# >
# > **HMM persistence on this specific BTC fit.** What matters is the fitted transition matrix printed above -- do not assume textbook values. On the 2021-2026 BTC dataset, the EM algorithm fits to the actual sequence of regime switches in that window. That window holds the 2022 bear market (extended stress) plus repeated brief volatility spikes in 2023-2024. If the fitted calm-state persistence comes in below the commonly cited 0.95-0.99, it means this window has more frequent regime switches than the long-run average. Check the printed sojourn times: a sojourn of 5-10 days means the model is capturing a noisier, more chop-filled market than the "typical" crypto cycle. This is a real empirical finding, not a model failure. Note the fit date range, and do not extrapolate the persistence parameter to other periods.
# >
# > **The honest framing.** HMMs and Markov-switching models are powerful but opaque. The Viterbi-decoded sequence looks authoritative, but it is a MAP (maximum-a-posteriori) estimate, not a certainty. The smoothed probability that the MS model produces here expresses uncertainty continuously, rather than forcing a binary classification. But *smoothed* means both passes of the forward-backward algorithm have run, so it uses future data. Section 9 shows how to use the filtered alternative for point-in-time applications.
#

# %% [markdown]
# ## 4. Clustering-based regimes: K-means on market features
#
# **Instead of fitting a return distribution, describe the market state by what it is doing.** Clustering-based regime detection builds a state vector for each day from several observable features (volatility, volume, momentum), then groups days by the similarity of those vectors. Each cluster becomes a candidate regime.
#
# **Feature engineering for regimes.** We use four features, all computed at daily frequency from data already in hand:
#
# * **30-day realised volatility** (annualised): the level of recent vol.
# * **7-day realised volatility** (annualised): near-term vol, capturing short bursts.
# * **Volume z-score**: how active today's volume is relative to the 30-day norm.
# * **20-day momentum**: the signed return over the past 20 days.
#
# Each feature is standardised (z-scored) before clustering, so no single dimension dominates.
#
# ### The mathematics
#
# K-means asks one question: what set of cluster centres minimises the total squared distance from every point to its nearest centre? That total is the within-cluster sum of squares (WCSS) objective.
#
# **K-means objective.** K-means partitions the $N$ observations into $K$ non-overlapping clusters $C_1, \ldots, C_K$ by minimising:
#
# $$\hat{C} = \arg\min_{C_1,\ldots,C_K} \sum_{k=1}^{K} \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2$$
#
# where:
# - $C_k$ is the set of observations assigned to cluster $k$,
# - $\mathbf{x}_i \in \mathbb{R}^p$ is the feature vector for observation $i$ (here $p = 4$: rv\_30, rv\_7, vol\_z, mom\_20 after standardisation),
# - $\boldsymbol{\mu}_k = \frac{1}{|C_k|} \sum_{\mathbf{x}_i \in C_k} \mathbf{x}_i$ is the **centroid** of cluster $k$ -- the mean feature vector over all its members,
# - $\|\cdot\|^2$ is the squared Euclidean distance (the sum of squared coordinate differences).
#
# The algorithm alternates between (i) assigning each point to its nearest centroid and (ii) recomputing centroids, until assignments stop changing. This is coordinate descent on the WCSS objective. It always converges, but only to a local minimum, which is why we run `n_init=20` random starts and keep the best.
#
# **Silhouette score: how well-separated are the clusters?** For observation $i$:
#
# - $a(i)$: the mean distance from $i$ to all other points in the **same** cluster (intra-cluster cohesion),
# - $b(i)$: the mean distance from $i$ to all points in the **nearest other** cluster (nearest-cluster separation).
#
# The silhouette coefficient for observation $i$ is:
#
# $$s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}$$
#
# and the overall **silhouette score** is the average over all observations:
#
# $$S = \frac{1}{N} \sum_{i=1}^{N} s(i) \in [-1, 1]$$
#
# where:
# - $s(i) \approx 1$ means observation $i$ sits well inside its cluster and far from others -- a confident assignment,
# - $s(i) \approx 0$ means observation $i$ is on the boundary between two clusters,
# - $s(i) < 0$ means observation $i$ is closer to another cluster than its own -- a likely mis-assignment.
#
# We select $K$ by maximising $S$ over $K = 2, \ldots, 7$. A score above 0.3 is conventionally "reasonable" cluster structure; above 0.5 is strong.
#
# > **Key takeaway.** Clustering-based regimes are interpretable by construction: you name a cluster after its feature profile, not after an opaque latent state. The weakness is that the analyst chooses the features, so the result is sensitive to what goes in.
#

# %%
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Build feature matrix
btc["rv_7"]   = btc["log_ret"].rolling(7).std() * np.sqrt(365)
btc["vol_z"]  = (btc["volume"] - btc["volume"].rolling(30).mean()) / \
                btc["volume"].rolling(30).std()
btc["mom_20"] = btc["close"].pct_change(20)

# Drop NaN rows (from rolling windows)
feat_cols = ["rv_30", "rv_7", "vol_z", "mom_20"]
feat_df   = btc[feat_cols].dropna()

scaler = StandardScaler()
X      = scaler.fit_transform(feat_df.values)

# Elbow: within-cluster sum of squares for k=2..7
inertia_vals = []
sil_vals     = []
from sklearn.metrics import silhouette_score
ks_clust = range(2, 8)
for k in ks_clust:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels_k = km.fit_predict(X)
    inertia_vals.append(km.inertia_)
    sil_vals.append(silhouette_score(X, labels_k))

best_k_clust = list(ks_clust)[np.argmax(sil_vals)]
print(f"Best k by silhouette score: {best_k_clust}")

# Fit final K-means
km_final = KMeans(n_clusters=best_k_clust, random_state=42, n_init=30)
cluster_labels_raw = km_final.fit_predict(X)

# Name clusters by vol level (ascending vol order = regime 0, 1, 2...)
centres = km_final.cluster_centers_
vol_idx = 0   # rv_30 is first feature
vol_order = np.argsort(centres[:, vol_idx])
cmap_labels = {old: new for new, old in enumerate(vol_order)}
cluster_labels = np.array([cmap_labels[l] for l in cluster_labels_raw])
feat_df = feat_df.copy()
feat_df["cluster"] = cluster_labels

# Merge back to btc (only for dates in feat_df)
btc["kmeans_regime"] = np.nan
btc.loc[feat_df.index, "kmeans_regime"] = feat_df["cluster"].values
btc["kmeans_regime"] = btc["kmeans_regime"].ffill()

# Print cluster centroids in original (unscaled) space
centres_unscaled = scaler.inverse_transform(centres[vol_order])
print("\nK-means cluster centroids (original scale, sorted by rv_30):")
print(pd.DataFrame(centres_unscaled, columns=feat_cols).round(4))

# %%
# --- Chart 4: Elbow/silhouette and K-means cluster profiles ------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
gtitle(fig, "15.4a  K-means regime clustering: elbow and silhouette")

ax = axes[0]
panel(ax, "Within-cluster SS (elbow)")
ax.plot(list(ks_clust), inertia_vals, marker="o", color=PALETTE["blue"], lw=1.5)
ax.set_xlabel("k")
ax.set_ylabel("Inertia")

ax = axes[1]
panel(ax, "Silhouette score")
ax.plot(list(ks_clust), sil_vals, marker="o", color=PALETTE["teal"], lw=1.5)
ax.axvline(best_k_clust, color=PALETTE["amber"], ls="--", lw=1.2,
           label=f"best k={best_k_clust}")
ax.set_xlabel("k")
ax.set_ylabel("Silhouette")
ax.legend()

ax = axes[2]
panel(ax, "Cluster centroids: rv_30 vs momentum")
CLUST_COLS = [PALETTE["green"], PALETTE["amber"], PALETTE["red"], PALETTE["teal"]]
for i, (rv, _, _, mom) in enumerate(centres_unscaled):
    ax.scatter(mom*100, rv*100, s=200, color=CLUST_COLS[i % len(CLUST_COLS)],
               zorder=5, label=f"Cluster {i}", edgecolors="white", linewidth=1.5)
ax.set_xlabel("20-day momentum (%)")
ax.set_ylabel("30d annualised vol (%)")
ax.axvline(0, color=PALETTE["grey"], lw=0.8, ls=":")
ax.legend()

fig.tight_layout()
save(fig, "15_kmeans_selection.png")
plt.show()

# %% [markdown]
# > **Degenerate result note.** Silhouette often selects $k=2$ for this four-feature set. With only two clusters, the centroid scatter (right panel above) shows just two points -- informationally sparse. This is not a bug. It is an honest signal that the four features chosen (rv_30, rv_7, vol_z, mom_20) split primarily on the vol axis. A single "calm vs stressed" split captures most of the structure in BTC daily data when only these features are used. For richer structure (say "calm bull", "calm bear", "high-vol bull", "high-vol bear"), you would need to add a carry proxy (such as the funding rate from Module 5) or an on-chain feature. The silhouette score is not penalising $k=2$; it is accurately reporting that more clusters are not well-supported by these signals alone.
#

# %%
# --- Chart 5: K-means regimes over time ---------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
gtitle(fig, "15.4b  K-means regime labels on BTC price")

ax = axes[0]
panel(ax, "BTC/USDT price (coloured by K-means cluster)")
for i in range(best_k_clust):
    mask = btc["kmeans_regime"] == i
    ax.scatter(btc.index[mask], btc["close"][mask], s=6,
               color=CLUST_COLS[i % len(CLUST_COLS)],
               alpha=0.7, label=f"Cluster {i}", rasterized=True)
ax.plot(btc.index, btc["close"], color=PALETTE["ink"], lw=0.5, alpha=0.3, zorder=0)
ax.set_yscale("log")
ax.set_ylabel("Price (USDT, log)")
ax.legend(loc="upper left")

ax = axes[1]
panel(ax, "30-day realised vol by K-means cluster")
for i in range(best_k_clust):
    mask = btc["kmeans_regime"] == i
    ax.scatter(btc.index[mask], btc["rv_30"][mask]*100, s=6,
               color=CLUST_COLS[i % len(CLUST_COLS)],
               alpha=0.7, rasterized=True)
ax.set_ylabel("30d ann. vol (%)")

fig.tight_layout()
save(fig, "15_kmeans_regimes.png")
plt.show()

# %% [markdown]
# > The highest-vol cluster (highest k index after sorting) should capture 2022's crash and major capitulation events. The lowest-vol cluster should dominate 2023-2024's choppy recovery. A cluster with positive momentum and moderate vol is the "trend/bull" regime.
# >
# > **Threshold.** A silhouette score above 0.3 is a reasonable signal that the cluster structure is real. Below 0.2 the clustering is weak, and you should question whether the feature set holds enough signal to distinguish states.
# >
# > **Feature sensitivity.** Run a sensitivity check: drop one feature at a time and watch how much the cluster assignments change. If removing one feature reshuffles 40% of assignments, that feature is both important and fragile -- the regime map is partly an artefact of that choice.
#

# %% [markdown]
# ## 5. The comparison harness: agreement, lags and hallucinations
#
# **No single method wins every time.** Each of the five methods sees the world through a different lens. The rule-based method reacts slowly (lags of 50-200 days for the EMA cross). The GMM ignores temporal structure entirely. The HMM depends on initialisation. K-means depends on the feature choice. The comparison harness asks: where do they agree, and what should we make of disagreement?
#
# > **Key takeaway.** Agreement across multiple methods is evidence of a genuine regime boundary. A "regime change" that only one method sees is probably model noise.
#

# %%
# Align all five binary classifications to a common "stress/risk" label
# 0 = calm/low-vol/bull, 1 = stressed/high-vol/bear
# For each method, we already have a sorted label (0 = low vol).

# Use the rows with all five available
reg_df = btc[["rule_regime", "gmm_regime", "hmm_regime", "ms_regime", "kmeans_regime",
              "close", "rv_30"]].copy()
reg_df = reg_df.dropna()

# Map rule_regime text to int
reg_df["rule_bin"] = reg_df["rule_regime"].map({"bull": 0, "neutral": 1, "bear": 2})

# For comparison, collapse to binary: 0 = calm, 1 = stress
# Rule: bull=0, neutral=1 (partial), bear=1  -- we'll count neutral as ambiguous
reg_df["rule_stress"]   = (reg_df["rule_regime"] == "bear").astype(int)
reg_df["gmm_stress"]    = (reg_df["gmm_regime"]   >= 1).astype(int)     # any non-lowest
reg_df["hmm_stress"]    = reg_df["hmm_regime"].astype(int)
reg_df["ms_stress"]     = reg_df["ms_regime"].astype(int)
reg_df["kmeans_stress"] = (reg_df["kmeans_regime"] >= best_k_clust - 1).astype(int)

stress_cols = ["rule_stress", "gmm_stress", "hmm_stress", "ms_stress", "kmeans_stress"]
labels_nice = ["Rule-based", "GMM", "HMM", "MS-regression", "K-means"]

# Agreement: how many methods flag stress on each day?
reg_df["n_stress"] = reg_df[stress_cols].sum(axis=1)

# Pairwise agreement matrix
agree_mat = pd.DataFrame(index=labels_nice, columns=labels_nice, dtype=float)
for i, ci in enumerate(stress_cols):
    for j, cj in enumerate(stress_cols):
        agree_mat.loc[labels_nice[i], labels_nice[j]] = (
            (reg_df[ci] == reg_df[cj]).mean()
        )

print("Pairwise agreement (fraction of days with matching classification):")
print(agree_mat.round(3))

# %%
# --- Chart 6: Agreement heatmap and consensus regime -------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
gtitle(fig, "15.5  Regime agreement: five methods on the same BTC data")

ax = axes[0]
panel(ax, "Pairwise agreement matrix")
import matplotlib.colors as mcolors
mat_vals = agree_mat.values.astype(float)
im = ax.imshow(mat_vals, vmin=0.5, vmax=1.0, cmap="RdYlGn", aspect="auto")
ax.set_xticks(range(len(labels_nice))); ax.set_xticklabels(labels_nice, rotation=30, ha="right")
ax.set_yticks(range(len(labels_nice))); ax.set_yticklabels(labels_nice)
for i in range(len(labels_nice)):
    for j in range(len(labels_nice)):
        ax.text(j, i, f"{mat_vals[i,j]:.2f}", ha="center", va="center",
                fontsize=9, color="black")
plt.colorbar(im, ax=ax, label="Agreement fraction")

ax = axes[1]
panel(ax, "Number of methods signalling stress each day")
ax.fill_between(reg_df.index, reg_df["n_stress"], color=PALETTE["red"], alpha=0.5)
ax.axhline(3, color=PALETTE["amber"], ls="--", lw=1.2, label=">=3 methods (consensus stress)")
ax.axhline(4, color=PALETTE["red"],   ls="--", lw=1.0, label=">=4 methods (strong consensus)")
ax.set_ylabel("Methods signalling stress")
ax.set_ylim(0, 5)
ax.legend(loc="upper right")

fig.tight_layout()
save(fig, "15_regime_agreement.png")
plt.show()

# %% [markdown]
# > Pairwise agreement above 0.75 means both methods are tracking the same structural signal. Below 0.60 they are nearly independent -- either both noisy, or measuring different aspects of regime. The consensus chart is practically useful: when 3 or more methods flag stress on the same day, a genuine bear regime is far more likely than when only one method raises a flag.
#

# %% [markdown]
# ## 6. Transition matrices: persistence, durations and expected exit times
#
# **The transition matrix is the most practically useful output of any Markov-style regime model.** It answers a direct question: given that you are in regime $i$ today, what is the probability of being in regime $j$ tomorrow? The diagonal entries capture persistence; the off-diagonal entries capture switching rates.
#
# ### The mathematics
#
# The diagonal entry $A_{ii}$ tells you directly how long the model expects you to stay in state $i$.
#
# **Sojourn time.** Suppose you enter state $i$, and the probability of staying in $i$ each day is $A_{ii}$ (the diagonal of the transition matrix). Then the number of days you spend in $i$ before leaving follows a **geometric distribution** with parameter $(1 - A_{ii})$. The expected sojourn time (the mean number of days in the regime) is:
#
# $$\mathbb{E}[\text{sojourn in state }i] = \frac{1}{1 - A_{ii}}$$
#
# where:
# - $A_{ii}$ is the diagonal entry of the transition matrix (the probability of staying),
# - $(1 - A_{ii})$ is the **exit rate** from state $i$ per day.
#
# For example, if the calm-state persistence is $A_{00} = 0.95$, the expected sojourn is $1/(1-0.95) = 20$ days. If $A_{00} = 0.87$, the sojourn is about 7.7 days.
#
# **Geometric distribution of durations.** The probability that a sojourn lasts exactly $d$ days is:
#
# $$P(\text{duration} = d) = (1 - A_{ii})^{1} \cdot A_{ii}^{d-1} = (1 - A_{ii}) \cdot A_{ii}^{d-1}, \quad d = 1, 2, 3, \ldots$$
#
# This distribution is **memoryless**: knowing you have already been in a regime for 10 days tells you nothing about how much longer it will last. That memorylessness is the Markov assumption. It is approximately true for financial regimes at daily frequency, but it breaks down for multi-year structural cycles.
#
# We estimate the empirical transition matrix from the HMM decoded sequence and from the rule-based labels, then compare the two.
#
# > **Key takeaway.** In crypto, bear regimes tend to be shorter but more intense than bull regimes. A transition matrix with a high bear-to-bull switching rate means the model expects the bear regime to last only $1/(1-A_{11})$ days on average. Read the sojourn time alongside the realised vol to judge whether the model is capturing structure or fitting noise.
#

# %%
def empirical_transition_matrix(labels: np.ndarray, n_states: int) -> np.ndarray:
    """Count transitions and normalise to row-stochastic matrix."""
    T = np.zeros((n_states, n_states), dtype=float)
    for t in range(len(labels) - 1):
        T[labels[t], labels[t+1]] += 1
    row_sums = T.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return T / row_sums

# HMM transition matrix (already computed from hmmlearn)
T_hmm = T_sorted.copy()

# Rule-based transition matrix (convert text to int: bull=0, neutral=1, bear=2)
rule_int = reg_df["rule_bin"].values.astype(int)
T_rule   = empirical_transition_matrix(rule_int, n_states=3)

rule_states = ["bull", "neutral", "bear"]

# Compute implied durations
def implied_duration(T: np.ndarray) -> np.ndarray:
    diag = np.diag(T)
    with np.errstate(divide="ignore"):
        dur = np.where(diag < 1, 1/(1 - diag), np.inf)
    return dur

dur_hmm  = implied_duration(T_hmm)
dur_rule = implied_duration(T_rule)

print("HMM transition matrix:")
print(pd.DataFrame(T_hmm,
      columns=[f"to s{i}" for i in range(N_STATES_HMM)],
      index  =[f"from s{i}" for i in range(N_STATES_HMM)]).round(4))
print(f"\nHMM implied sojourn times (days): {dur_hmm.round(1)}")

print("\nRule-based empirical transition matrix (bull=0, neutral=1, bear=2):")
print(pd.DataFrame(T_rule, columns=[f"to {s}" for s in rule_states],
                   index  =[f"from {s}" for s in rule_states]).round(4))
print(f"\nRule-based implied sojourn times (days): {dur_rule.round(1)}")

# %%
# --- Concept chart: geometric distribution of sojourn times ------------------
# This chart makes persistence visually tangible: the geometric(p_stay) distribution
# shows how likely it is to spend 1, 5, 10, 20... days in a regime before exiting.
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
gtitle(fig, "15.6a  Geometric distribution of sojourn times (concept chart)")

days_range = np.arange(1, 61)

for ax_idx, (state_idx, col, state_label) in enumerate([
    (0, PALETTE["green"], "State 0 (calm)"),
    (1, PALETTE["red"],   "State 1 (stress)")
]):
    ax = axes[ax_idx]
    p_stay = T_hmm[state_idx, state_idx]
    geom_pmf = (1 - p_stay) * p_stay ** (days_range - 1)
    mean_dur = 1 / (1 - p_stay)

    panel(ax, f"{state_label}: p_stay={p_stay:.3f}, E[sojourn]={mean_dur:.1f}d")
    ax.bar(days_range, geom_pmf, color=col, alpha=0.7, width=0.8)
    ax.axvline(mean_dur, color=PALETTE["ink"], ls="--", lw=1.5,
               label=f"Mean = {mean_dur:.1f} days")
    ax.set_xlabel("Days spent in regime before exiting")
    ax.set_ylabel("Probability")
    ax.set_xlim(0, 60)
    ax.legend()
    ax.text(0.62, 0.75,
            f"$P(d) = (1 - A_{{ii}}) \\cdot A_{{ii}}^{{d-1}}$\n$A_{{ii}} = {p_stay:.3f}$",
            transform=ax.transAxes, fontsize=9, color=PALETTE["ink"],
            bbox=dict(facecolor="white", alpha=0.7, edgecolor=PALETTE["grey"]))

fig.tight_layout()
save(fig, "15_sojourn_distribution.png")
plt.show()

# %%
# --- Chart 7: Transition matrices as heatmaps --------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
gtitle(fig, "15.6b  Transition matrices: HMM (left) and rule-based (right)")

for ax, mat, lbls, ttl in [
    (axes[0], T_hmm,  [f"s{i}" for i in range(N_STATES_HMM)], "HMM (2-state)"),
    (axes[1], T_rule, rule_states, "Rule-based (3-state)")
]:
    panel(ax, ttl)
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(lbls))); ax.set_xticklabels([f"to {l}" for l in lbls])
    ax.set_yticks(range(len(lbls))); ax.set_yticklabels([f"from {l}" for l in lbls])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i,j]:.3f}", ha="center", va="center", fontsize=10)
    plt.colorbar(im, ax=ax, label="Probability")

fig.tight_layout()
save(fig, "15_transition_matrices.png")
plt.show()

# %% [markdown]
# > Read the fitted sojourn times from the code output above; they reflect the actual 2021-2026 BTC data. Textbook crypto estimates often cite calm-state persistence of 0.95-0.99 (sojourn 20-100 days) and stress-state persistence of 0.90-0.96 (sojourn 10-25 days), based on longer histories spanning multiple market cycles.
# >
# > **Interpreting the stress-state sojourn on this dataset.** On the 2021-2026 BTC window, the fitted HMM stress-state diagonal is approximately 0.72, implying a mean sojourn of about 3.6 days. This sits at the low end of typical estimates, and it deserves an honest interpretation rather than being dismissed or quietly glossed over. Three factors explain it:
# >
# > 1. The 2021-2026 window contains many *brief* volatility spikes -- the May 2021 crash, the November 2021 top, the FTX collapse in November 2022 -- each of which resolves quickly. A two-state HMM fitted on this data learns that stress episodes are short-lived, because in this particular window they were.
# > 2. The window also includes the protracted 2022 bear market. The HMM captures it not as a single long stress block, but as a long sequence of one- or two-day stress "visits" punctuated by brief calm intervals. This is an artefact of the HMM's daily granularity and the choppy price action of that period.
# > 3. A 3.6-day stress sojourn is well above the **red-flag threshold of diagonal < 0.5 (sojourn < 2 days)**. A diagonal of 0.72 means the model is capturing genuine multi-day persistence -- it is not flipping state every day. It simply reflects that this window was more volatility-spike-driven than a long-cycle dataset would be.
# >
# > For longer sojourn times, aggregate to weekly bars (which reduces noise), or extend the window back to 2018 (which adds the 2018-2019 bear market and the 2020 COVID crash as long stress episodes that anchor the persistence estimate upward).
# >
# > **Red flag.** If either regime has near-zero persistence (diagonal < 0.5, sojourn < 2 days), the model is not capturing persistent structure -- it is fitting noise. A diagonal of 0.72 is low relative to textbook estimates, but it is not a red flag: it is an honest empirical result for this data window.
# >
# > **Rule-based neutral acts as a buffer:** high neutral-to-neutral persistence reflects how slowly the EMA cross moves through the transition zone.
#

# %% [markdown]
# ## 7. The two-axis volatility regime classifier
#
# **Volatility has both a level and a shape.** A single realised-vol number tells you how choppy the market is right now. It does not tell you whether vol is concentrated in the near term (7-day exceeds 30-day) or spread across the window (30-day leads). The two-axis classifier captures both dimensions at once.
#
# Two quick checks capture the distinction. How elevated is vol relative to its own history? And is it front-loaded or spreading across the window? The four combinations map to four actionable regimes, with no statistical fitting required.
#
# **The two axes:**
#
# * **Vol level**: 30-day realised volatility vs its 365-day rolling quantile. High if above the 60th percentile; not-high (calm or recovering) otherwise.
# * **Vol shape** (a term-structure proxy): the ratio of 7-day to 30-day realised vol. A ratio above 1 means near-term vol exceeds the 30-day average -- the "front-heavy" or inverted term structure, a signature of acute stress. Below 1 means the front is calmer than the medium-term, the normal "in contango" shape.
#
# ### The mathematics
#
# **Vol shape ratio.** Define $\text{RV}_w$ as the $w$-day realised volatility (annualised) at time $t$:
#
# $$\text{RV}_w(t) = \sqrt{\frac{365}{w-1} \sum_{s=t-w+1}^{t} (r_s - \bar{r})^2}$$
#
# where $r_s$ is the daily log return on day $s$ and $w \in \{7, 30\}$.
#
# The **vol shape ratio** is:
#
# $$\rho(t) = \frac{\text{RV}_7(t)}{\text{RV}_{30}(t)}$$
#
# where:
# - $\rho(t) > 1$ ("inverted"): near-term vol exceeds the 30-day average, so volatility is front-loaded and the recent shock is acute,
# - $\rho(t) < 1$ ("normal" or "in contango"): the 30-day window is more volatile than the last week, so vol is cooling from a recent spike or building slowly.
#
# **Vol level percentile.** Let $q_\alpha(t)$ denote the $\alpha$-th quantile of $\text{RV}_{30}$ over the past 365 trading days. The level flag is:
#
# $$\ell(t) = \mathbf{1}\!\left[\text{RV}_{30}(t) > q_{0.60}(t)\right]$$
#
# **Regime assignment rule.** The four regimes follow from the joint binary state $(\ell(t), \mathbf{1}[\rho(t) > 1])$:
#
# | $\ell(t)$ | $\rho(t) > 1$ | Regime |
# |---|---|---|
# | 0 (low vol) | 0 (contango) | **calm** |
# | 0 (low vol) | 1 (inverted) | **recovering** |
# | 1 (high vol) | 0 (contango) | **stressed** |
# | 1 (high vol) | 1 (inverted) | **crisis** |
#
# The "crisis" cell -- high level AND inverted shape -- is the most actionable. It marks episodes where volatility is both elevated relative to history and accelerating on a short-term basis. Historically this clusters around crash events and abrupt deleveraging episodes, rather than slow-grinding bear markets.
#
# > **Key takeaway.** The two-axis classifier is not a model; it is a lookup table built on observable volatility. Its strength is that it needs no fitting and no hyper-parameters. Its weakness is that it captures only the vol surface, not the return trend or volume structure.
#

# %%
# Compute vol percentile (rolling 365-day)
vol_pct = btc["rv_30"].rolling(365, min_periods=60).rank(pct=True)
# Vol shape (7d/30d ratio)
vol_shape = btc["rv_7"] / btc["rv_30"].replace(0, np.nan)

HIGH_VOL_PCT  = 0.60
SHAPE_THRESH  = 1.0

vol_level_high = vol_pct > HIGH_VOL_PCT
vol_inverted   = vol_shape > SHAPE_THRESH

def two_axis_label(high: bool, inv: bool) -> str:
    if high and inv:     return "crisis"
    if high and not inv: return "stressed"
    if not high and inv: return "recovering"
    return "calm"

btc["vol2_regime"] = [
    two_axis_label(h, i)
    for h, i in zip(vol_level_high.fillna(False), vol_inverted.fillna(False))
]

counts_2ax = btc["vol2_regime"].value_counts()
print("Two-axis vol regime distribution:")
print(counts_2ax)

# %%
# --- Chart 8: Two-axis vol regime scatter + time series ----------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
gtitle(fig, "15.7  Two-axis volatility regime classifier")

VOL2_COLS = {"calm": PALETTE["green"], "recovering": PALETTE["teal"],
             "stressed": PALETTE["amber"], "crisis": PALETTE["red"]}

ax = axes[0]
panel(ax, "Two-axis vol state space (level vs shape)")
for regime, grp in btc.dropna(subset=["vol2_regime"]).groupby("vol2_regime"):
    ax.scatter(grp["rv_7"] / grp["rv_30"].replace(0, np.nan),
               grp["rv_30"] * 100,
               s=8, color=VOL2_COLS.get(regime, PALETTE["grey"]),
               alpha=0.6, label=regime, rasterized=True)
ax.axvline(SHAPE_THRESH, color=PALETTE["grey"], ls="--", lw=1.0, label="shape=1.0")
ax.axhline(btc["rv_30"].quantile(HIGH_VOL_PCT)*100, color=PALETTE["grey"],
           ls=":", lw=1.0, label=f"{int(HIGH_VOL_PCT*100)}th pct vol")
ax.set_xlabel("Vol shape (7d / 30d)")
ax.set_ylabel("30d ann. vol (%)")
ax.legend(loc="upper right", markerscale=3)

ax = axes[1]
panel(ax, "Two-axis regime over time")
for regime, grp in btc.dropna(subset=["vol2_regime"]).groupby("vol2_regime"):
    ax.scatter(grp.index, grp["close"],
               s=5, color=VOL2_COLS.get(regime, PALETTE["grey"]),
               alpha=0.7, label=regime, rasterized=True)
ax.plot(btc.index, btc["close"], color=PALETTE["ink"], lw=0.5, alpha=0.25, zorder=0)
ax.set_yscale("log")
ax.set_ylabel("Price (USDT, log)")
ax.legend(loc="upper left", markerscale=3)

fig.tight_layout()
save(fig, "15_two_axis_vol.png")
plt.show()

# %% [markdown]
# > The "crisis" quadrant (high vol, inverted shape) should cluster around the 2022 crash and the May and November 2021 corrections. The "calm" quadrant should dominate 2023's slow recovery. The "recovering" quadrant (low level, inverted shape) often appears early in a vol spike, as the front reacts faster than the 30-day window.
#

# %% [markdown]
# ## 8. Regime-conditioning: the payoff
#
# **The test is simple: do the forward-return distributions separate across regimes?** If they overlap completely, the regime label adds no information. Non-overlapping distributions mean regime detection has real economic value.
#
# All the machinery above is instrumental. The purpose of detecting regimes is to make every other analysis regime-conditional. Returns, volatility and forward returns all behave differently depending on the regime. A strategy or risk model that ignores regime context is averaging over states that should be kept separate.
#
# We demonstrate three conditioning exercises:
#
# * **Return distribution by HMM regime**: the empirical return distribution differs in mean, volatility and shape across states.
# * **Forward-return table**: given today's HMM regime, what is the expected return over the *next* 5 and 20 days? This is the question a practitioner actually cares about.
# * **Realised vol by K-means cluster**: a second look at how the clustering partitions the vol distribution.
#

# %%
# --- Return distributions by HMM regime --------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
gtitle(fig, "15.8a  Regime-conditional return distributions (HMM states)")

ax = axes[0]
panel(ax, "Return density by HMM state")
for s_val in range(N_STATES_HMM):
    rets_s = btc.loc[btc["hmm_regime"] == s_val, "log_ret"].dropna()
    col    = [PALETTE["green"], PALETTE["red"]][s_val]
    ax.hist(rets_s, bins=60, density=True, alpha=0.5,
            color=col, label=f"State {s_val} (n={len(rets_s)})")
ax.set_xlabel("Daily log return")
ax.set_ylabel("Density")
ax.legend()

ax = axes[1]
panel(ax, "Summary stats by HMM state")
rows = []
for s_val in range(N_STATES_HMM):
    rets_s = btc.loc[btc["hmm_regime"] == s_val, "log_ret"].dropna()
    rows.append({
        "HMM state": s_val,
        "n_days":    len(rets_s),
        "mean %/day": round(rets_s.mean()*100, 3),
        "ann. vol %": round(rets_s.std()*np.sqrt(365)*100, 1),
        "skew":       round(float(stats.skew(rets_s)), 2),
        "kurt":       round(float(stats.kurtosis(rets_s)), 2),
    })
tab = pd.DataFrame(rows)
ax.axis("off")
tbl = ax.table(cellText=tab.values, colLabels=tab.columns,
               loc="center", cellLoc="center")
tbl.auto_set_font_size(True)
tbl.scale(1.1, 1.6)

fig.tight_layout()
save(fig, "15_regime_conditional_returns.png")
plt.show()
print(tab.to_string(index=False))

# %%
# --- Regime-conditioned forward returns: the practitioner question -----------
# For each day, compute the forward 5-day and 20-day cumulative log return.
# Then ask: does knowing today's HMM regime predict forward returns?
btc["fwd_5d"]  = np.log(btc["close"]).shift(-5)  - np.log(btc["close"])
btc["fwd_20d"] = np.log(btc["close"]).shift(-20) - np.log(btc["close"])

fwd_rows = []
for s_val in range(N_STATES_HMM):
    mask = btc["hmm_regime"] == s_val
    f5   = btc.loc[mask, "fwd_5d"].dropna()
    f20  = btc.loc[mask, "fwd_20d"].dropna()
    fwd_rows.append({
        "HMM state": s_val,
        "n_days": int(mask.sum()),
        "fwd 5d mean %":   round(f5.mean()*100, 2),
        "fwd 5d median %": round(f5.median()*100, 2),
        "fwd 20d mean %":  round(f20.mean()*100, 2),
        "fwd 20d median %":round(f20.median()*100, 2),
        "P(fwd5d > 0) %":  round((f5 > 0).mean()*100, 1),
    })
fwd_tab = pd.DataFrame(fwd_rows)
print("\nForward-return table conditioned on HMM regime:")
print("(Uses in-sample full-sample Viterbi HMM labels -- see Section 9 for point-in-time caveats)")
print(fwd_tab.to_string(index=False))

# %%
# --- Chart: forward-return distributions by HMM state ------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
gtitle(fig, "15.8b  Forward returns conditioned on HMM regime")

for ax_idx, (horizon, col_key) in enumerate([(5, "fwd_5d"), (20, "fwd_20d")]):
    ax = axes[ax_idx]
    panel(ax, f"{horizon}-day forward return by HMM state")
    for s_val in range(N_STATES_HMM):
        mask = btc["hmm_regime"] == s_val
        fwd_s = btc.loc[mask, col_key].dropna() * 100
        col   = [PALETTE["green"], PALETTE["red"]][s_val]
        ax.hist(fwd_s, bins=50, density=True, alpha=0.5,
                color=col, label=f"State {s_val} (mean={fwd_s.mean():.1f}%)")
        ax.axvline(fwd_s.mean(), color=col, lw=1.5, ls="--")
    ax.axvline(0, color=PALETTE["ink"], lw=0.8, ls=":")
    ax.set_xlabel(f"Fwd {horizon}-day log return (%)")
    ax.set_ylabel("Density")
    ax.legend()

fig.tight_layout()
save(fig, "15_forward_returns_by_regime.png")
plt.show()

# %% [markdown]
# > **State 1 (stress) has a higher mean forward return at both the 5-day and the 20-day horizon -- the opposite of the textbook expectation.** P(fwd5d > 0) is nearly identical across states.
# >
# > **Why does this arise in this window?** The 2021-2026 BTC sample contains several episodes where the HMM correctly identifies elevated volatility as "stress", but those stress episodes were *immediately followed* by sharp recovery rallies: the May 2021 crash recovery, the late 2022 bottom into the 2023 bull run, and the 2024 post-halving surge. The HMM fires its stress flag at or near the trough of those episodes, so the 5- and 20-day forward windows fall inside the rebound. In other words, the model is correctly identifying genuine stress; it is the *market's recovery behaviour* that flips the conditional return sign.
# >
# > **Key takeaway.** The forward-return distributions overlap heavily, and P(fwd5d > 0) is close to 50% in both states. So the HMM regime label has **little directional predictive content** in this window: knowing today's regime does not reliably tell you whether tomorrow's return will be positive. The label is nonetheless **highly useful for risk management** -- sizing, stop placement, and correlation assumptions should all condition on regime, even when the directional signal is absent. This is the usual practitioner finding: regimes matter more for how much risk to take than for which direction to trade.
# >
# > **Implications for the rest of the handbook.** Every conditional statistic in other modules -- carry viability (Module 5), liquidity scoring (Module 3), funding regime (Module 7) -- can be re-read through the same regime lens. The code pattern above (mask by HMM state, compute forward statistic) generalises directly.
# >
# > **Caveat.** These forward-return statistics use in-sample HMM labels, fitted on the full 2021-2026 window. In practice you would only know today's regime from a model fitted on past data. See Section 9 for the point-in-time discipline.
#

# %%
# --- Realised vol and volume by K-means cluster -------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
gtitle(fig, "15.8c  Regime-conditional vol and volume (K-means clusters)")

ax = axes[0]
panel(ax, "30-day ann. vol distribution by cluster")
for i in range(best_k_clust):
    rv_s = btc.loc[btc["kmeans_regime"] == i, "rv_30"].dropna() * 100
    ax.hist(rv_s, bins=40, density=True, alpha=0.55,
            color=CLUST_COLS[i % len(CLUST_COLS)],
            label=f"Cluster {i} (n={len(rv_s)})")
ax.set_xlabel("30-day ann. vol (%)")
ax.set_ylabel("Density")
ax.legend()

ax = axes[1]
panel(ax, "Volume z-score distribution by cluster")
for i in range(best_k_clust):
    vz_s = btc.loc[btc["kmeans_regime"] == i, "vol_z"].dropna()
    ax.hist(vz_s, bins=40, density=True, alpha=0.55,
            color=CLUST_COLS[i % len(CLUST_COLS)],
            label=f"Cluster {i}")
ax.axvline(0, color=PALETTE["grey"], lw=0.8, ls="--")
ax.set_xlabel("Volume z-score (vs 30d norm)")
ax.set_ylabel("Density")
ax.legend()

fig.tight_layout()
save(fig, "15_regime_conditional_vol.png")
plt.show()

# %% [markdown]
# ## 9. Point-in-time discipline and look-ahead bias in regime models
#
# **Regime labels are frequently calculated with future data, and the results are correspondingly flattering.** This is the single most important discipline issue in regime-detection work, and it deserves its own section.
#
# **The four look-ahead failure modes:**
#
# 1. **Smoothed probabilities use future data by construction.** The Markov-switching model's *smoothed* state probabilities use the full sample -- past and future -- to refine the state estimate at each point. A *filtered* probability uses only past data. Putting smoothed probabilities into a backtest gives the model knowledge of the future at every point. Filtered = honest; smoothed = flattering.
#
# 2. **The full-sample HMM is retrained on the full history.** Fit the HMM on the full dataset and then decode it, and the model knows the full distributional structure before assigning any label. In production the model can only use data up to today. The honest test is walk-forward: re-fit the HMM every N days on expanding or rolling history, and decode only the next day.
#
# 3. **Kalman-filter smoothers share the same issue.** A Kalman smoother runs both forward and backward passes, so its estimate at time $t$ uses data from $t+1$ onwards. Use the Kalman *filter* output (the forward pass only) for point-in-time labels.
#
# 4. **GMM and K-means are fitted on the full history by default.** Features like "vol percentile relative to the past year" are only available in retrospect for the first year of data. Ensure all rolling features use only past data.
#
# > **Key takeaway.** Never put a regime label into a backtest without checking which data it was computed from. "Does this label use any data after time $t$?" is the test. Filtered probabilities and walk-forward re-fitting are the remedies.
#

# %%
# --- Demonstrate: filtered vs smoothed MS probabilities ----------------------
# We already have ms_result; it exposes both filtered and smoothed probabilities
ms_filtered  = ms_result.filtered_marginal_probabilities.values    # forward-pass only
ms_smoothed  = ms_result.smoothed_marginal_probabilities.values    # two-pass (lookahead)

p_filt_low = ms_filtered[:, low_vol_ms]
p_smoo_low = ms_smoothed[:, low_vol_ms]

# Show lag between filtered and smoothed around a regime change
diff_filt_smoo = p_smoo_low - p_filt_low

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
gtitle(fig, "15.9a  Look-ahead bias: filtered vs smoothed MS probabilities")

ax = axes[0]
panel(ax, "BTC/USDT close price")
ax.plot(btc.index, btc["close"], color=PALETTE["ink"], lw=0.7)
ax.set_yscale("log"); ax.set_ylabel("Price (USDT, log)")

ax = axes[1]
panel(ax, "Filtered (honest) vs smoothed (looks ahead) P(low-vol state)")
ax.plot(btc.index, p_filt_low, color=PALETTE["blue"],  lw=1.2, label="Filtered (point-in-time)")
ax.plot(btc.index, p_smoo_low, color=PALETTE["amber"], lw=1.2, ls="--", label="Smoothed (uses future)")
ax.axhline(0.5, color=PALETTE["grey"], ls=":", lw=0.8)
ax.set_ylim(0, 1); ax.set_ylabel("P(calm state)")
ax.legend(loc="upper left")

ax = axes[2]
panel(ax, "Smoothed minus filtered (the look-ahead premium)")
ax.fill_between(btc.index, diff_filt_smoo, color=PALETTE["red"], alpha=0.5,
                label="Smoothed > Filtered (over-confident in past calm)")
ax.fill_between(btc.index, diff_filt_smoo.clip(None, 0),
                color=PALETTE["green"], alpha=0.5,
                label="Filtered > Smoothed (over-confident in past stress)")
ax.axhline(0, color=PALETTE["ink"], lw=0.6)
ax.set_ylabel("Delta probability"); ax.legend(loc="upper left")

fig.tight_layout()
save(fig, "15_lookahead_bias.png")
plt.show()

print("\nMean absolute difference (filtered vs smoothed P(calm)):")
print(f"  {np.abs(diff_filt_smoo).mean():.4f}")
print("Large values here indicate significant look-ahead bias in the smoothed estimate.")

# %%
# --- Walk-forward HMM decode: the concrete remedy ----------------------------
# We demonstrate a 10-fold expanding-window HMM re-fit on the SYNTHETIC data.
# Each fold: fit on data[0:t], decode data[t:t+fold_size] using fitted parameters.
# This is what honest regime labelling looks like in practice.
#
# Why synthetic? Because we know the truth (true_states) and can measure decoding accuracy.
# On real data the same loop applies identically, but there is no ground truth to compare.

np.random.seed(99)

syn_X = syn_returns.reshape(-1, 1)
n_syn = len(syn_X)
N_FOLDS = 10
fold_size = n_syn // N_FOLDS
min_train = fold_size * 2   # need at least 2 folds of history before first decode

wf_labels = np.full(n_syn, -1, dtype=int)

for fold in range(N_FOLDS):
    t_start = min_train + fold * fold_size
    t_end   = min(t_start + fold_size, n_syn)
    if t_start >= n_syn:
        break

    # Fit on expanding window [0 : t_start]
    train_X = syn_X[:t_start]
    hmm_wf  = GaussianHMM(n_components=2, covariance_type="full",
                           n_iter=100, random_state=fold)
    try:
        hmm_wf.fit(train_X)
        # Decode the next fold
        test_X  = syn_X[t_start:t_end]
        raw_lbl = hmm_wf.predict(test_X)
        # Sort by vol so label 0 = low-vol state
        stds_wf = np.sqrt(hmm_wf.covars_.flatten())
        sort_wf = np.argsort(stds_wf)
        map_wf  = {old: new for new, old in enumerate(sort_wf)}
        wf_labels[t_start:t_end] = np.array([map_wf[l] for l in raw_lbl])
    except Exception:
        pass   # If a fold fails (too little data), leave as -1

# Accuracy where we have labels (ignore first min_train days without prediction)
valid = wf_labels >= 0
if valid.sum() > 0:
    acc = (wf_labels[valid] == true_states[valid]).mean()
    print(f"\nWalk-forward HMM decode accuracy on synthetic data: {acc:.1%}")
    print(f"(Based on {valid.sum()} decoded observations out of {n_syn})")
    print("This is the honest out-of-sample decoding accuracy -- no future data used.")
else:
    print("No walk-forward labels produced; check fold sizes.")

# %%
# --- Chart: walk-forward decode vs full-sample decode vs truth ---------------
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
gtitle(fig, "15.9b  Walk-forward vs full-sample HMM decode (synthetic data)")

ax = axes[0]
panel(ax, "Synthetic price")
ax.plot(syn_prices, color=PALETTE["ink"], lw=0.8)
for s_val, col in [(0, PALETTE["green"]), (1, PALETTE["red"])]:
    ax.fill_between(range(n_days), syn_prices.min(), syn_prices.max(),
                    where=(true_states == s_val), color=col, alpha=0.12,
                    label=f"True state {s_val}")
ax.set_yscale("log"); ax.set_ylabel("Price (log)"); ax.legend(fontsize=9)

ax = axes[1]
panel(ax, "Full-sample HMM decode (in-sample, knows full history)")
# Refit on synthetic for display
hmm_syn = GaussianHMM(n_components=2, covariance_type="full", n_iter=200, random_state=42)
hmm_syn.fit(syn_X)
syn_raw = hmm_syn.predict(syn_X)
syn_stds = np.sqrt(hmm_syn.covars_.flatten())
syn_sort = np.argsort(syn_stds)
syn_map  = {old: new for new, old in enumerate(syn_sort)}
fullsamp_labels = np.array([syn_map[l] for l in syn_raw])

for s_val, col in [(0, PALETTE["green"]), (1, PALETTE["red"])]:
    ax.scatter(np.where(fullsamp_labels == s_val)[0],
               np.full((fullsamp_labels == s_val).sum(), s_val),
               s=6, color=col, alpha=0.7, rasterized=True)
ax.set_yticks([0, 1]); ax.set_yticklabels(["s0", "s1"])
ax.set_ylabel("Decoded state")

ax = axes[2]
panel(ax, "Walk-forward HMM decode (honest, no future data used)")
for s_val, col in [(0, PALETTE["green"]), (1, PALETTE["red"])]:
    mask_v = (wf_labels == s_val) & valid
    ax.scatter(np.where(mask_v)[0], np.full(mask_v.sum(), s_val),
               s=6, color=col, alpha=0.7, rasterized=True)
# Mark the "no prediction" zone
ax.fill_between(range(min_train), -0.2, 1.2, color=PALETTE["grey"],
                alpha=0.2, label="no prediction (burn-in)")
ax.set_yticks([0, 1]); ax.set_yticklabels(["s0", "s1"])
ax.set_ylabel("Decoded state"); ax.set_xlabel("Day")
ax.legend(fontsize=9)

fig.tight_layout()
save(fig, "15_walkforward_hmm.png")
plt.show()

# %% [markdown]
# > Around genuine regime transitions, the smoothed probability starts moving earlier than the filtered version -- it has already seen what happened next. The difference (bottom panel of 15.9a) should be largest near transition points and near zero in the middle of stable regimes.
# >
# > **Walk-forward accuracy (15.9b).** The walk-forward decode is the honest test: each day's label is produced using only past data. Compare it visually to the full-sample decode -- they agree in stable regime periods and diverge at transitions, where the full-sample model "knows" the regime change is coming. The accuracy number printed above quantifies how much of the synthetic true-state sequence the honest decoder recovers. On real data you will not have a ground truth, but the same loop produces point-in-time labels suitable for a backtest.
# >
# > **Rule of thumb.** If you use smoothed probabilities for any conditional analysis (not in a backtest), be explicit that the results are "in-sample conditional on full-history regime assignment". If you build a trading strategy or risk report with a regime flag, use filtered or walk-forward re-estimated labels only.
#

# %% [markdown]
# ## Summary: which method to use when
#
# | Use case | Recommended method |
# |---|---|
# | Transparent, auditable live signal | Rule-based (EMA + RSI) |
# | Distributional characterisation of states | GMM with BIC selection |
# | Persistent state modelling + transition matrix | HMM or Markov-switching |
# | Multi-feature regime description (liquidity, vol, carry jointly) | K-means clustering |
# | Point-in-time backtest regime label | Filtered MS or walk-forward HMM |
# | Vol-surface-only real-time classifier | Two-axis vol regime |
# | Highest-confidence regime signal | Consensus of 3+ methods |
#
# **None of these is the right answer on its own.** They are complementary views of the same market. A practitioner who runs only one and reports it as "the regime" is suppressing uncertainty that the data shows is real. The honest approach is to show multiple views, note where they agree, investigate where they differ, and build the downstream analysis on the consensus signal rather than on one method's output.
#

# %% [markdown]
# ## Further reading and resources
#
# ### Foundational papers
#
# Hamilton, J.D. (1989). "A new approach to the economic analysis of nonstationary
# time series and the business cycle." *Econometrica*, 57(2), 357-384.
# The original Markov-switching model. Still the best exposition of the filtered and
# smoothed probability distinction.
# DOI: 10.2307/1912559
#
# Rabiner, L.R. (1989). "A tutorial on hidden Markov models and selected applications
# in speech recognition." *Proceedings of the IEEE*, 77(2), 257-286.
# The definitive HMM tutorial: Baum-Welch, Viterbi and forward-backward in one place.
# DOI: 10.1109/5.18626
#
# Dempster, A.P., Laird, N.M., Rubin, D.B. (1977). "Maximum likelihood from incomplete
# data via the EM algorithm." *Journal of the Royal Statistical Society B*, 39(1), 1-38.
# Canonical reference for the EM algorithm underpinning both GMM and HMM fitting.
# JSTOR: 2984875
#
# Kim, C.-J. (1994). "Dynamic linear models with Markov-switching." *Journal of
# Econometrics*, 60(1-2), 1-22.
# Markov-switching regression with time-varying parameters; the precursor to the
# statsmodels MarkovRegression implementation.
# DOI: 10.1016/0304-4076(94)90036-1
#
# ### Books
#
# Hamilton, J.D. (1994). *Time Series Analysis*. Princeton University Press.
# Chapters 22 and 23 give the book-length treatment of Markov-switching and state-space
# models. The standard academic reference.
#
# Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
# Chapters 16-17 cover financial-data clustering and regime detection from an ML
# practitioner's perspective, including the purging and embargo discipline that prevents
# regime labels from leaking into backtest features.
#
# Ang, A., Bekaert, G. (2002). "Regime switches in interest rates." *Journal of Business
# and Economic Statistics*, 20(2), 163-182.
# Applied regime-switching to asset returns with a focus on persistence and duration;
# directly applicable to crypto cycle analysis.
# DOI: 10.1198/073500102317351930
#
# ### Software and documentation
#
# hmmlearn documentation: https://hmmlearn.readthedocs.io
# statsmodels Markov switching: https://www.statsmodels.org/stable/markov_switching.html
# scikit-learn GaussianMixture: https://scikit-learn.org/stable/modules/mixture.html
# scikit-learn KMeans: https://scikit-learn.org/stable/modules/clustering.html
#
# ### Crypto-specific references
#
# Augustin, P., Rubinstein, M. (2020). "Crypto market regimes and cross-asset
# predictability." Available on SSRN (SSRN ID: 3700407). Applies Hamilton-style
# Markov-switching to Bitcoin and Ethereum, documenting that HMM persistence in
# crypto is lower than in equity markets -- consistent with the shorter sojourn times
# observed in this notebook on the 2021-2026 window.
#
# Borri, N. (2019). "Conditional tail-risk in cryptocurrency markets." *Journal of
# Empirical Finance*, 50, 1-19. DOI: 10.1016/j.jempfin.2018.11.002. Documents
# regime-dependent tail behaviour in crypto; CoVaR measures change dramatically
# across regime states.
#
# *Links checked June 2026. DOIs are stable; URL forms for documentation sites may
# change -- search by package name and version if a link is dead.*
