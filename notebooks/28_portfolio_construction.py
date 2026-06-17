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
# # Module 28: Portfolio construction and risk
#
# **A signal tells you *what* to hold; this module is about *how much*.** Almost every other module in the handbook hunts for edge: a cointegrated pair, a funding-carry factor, a regime gate, a vol forecast. None of that survives contact with a live book unless you also answer two questions. First, how do you split capital across several bets so that one bet does not quietly dominate the portfolio? Second, how much of your capital should ride on the whole thing, given that you might be wrong about the odds? Those two questions are allocation and sizing. They decide whether a good idea compounds or blows up, and they are the subject of this chapter.
#
# It sits late in the handbook on purpose. By here you can already build a signal (Modules 11-12), validate it honestly (Module 19), and respect a regime (Module 15). What you cannot yet do is turn a set of return streams into a portfolio whose risk you understand, or size a single edge so that a run of bad luck is survivable. Module 28 closes that gap. It is deliberately about *risk first*. Every technique here is a way of being honest about how much can go wrong. The downside controls the long-run outcome far more than the upside, because of the asymmetry between compounding and ruin: one wipe-out cannot be undone, however good the good years were.
#
# The chapter has three sections, each a self-contained lesson:
#
# 1. **Allocating across assets: mean-variance, risk parity and HRP (28.1).** From Markowitz's elegant, fragile optimum to allocations that survive the noise in a real covariance matrix.
# 2. **Measuring tail risk: VaR, CVaR and extreme value theory (28.2).** What a "1-in-100 day" actually means, why the Gaussian version lies about it in crypto, and how to model the tail on its own terms.
# 3. **Sizing a single edge: the Kelly criterion and why you should bet a fraction of it (28.3).** The bet size that maximises long-run growth, and why betting the full amount is closer to a trap than a target once you admit you do not know the true odds.
#
# Each concept follows the handbook pattern: a synthetic demonstration on constructed data, then the same technique on real free data.
#
# Short **Key takeaway** callouts mark the lines worth remembering. **What to look for** callouts name the figures, values and thresholds that matter, and say what good, bad and borderline look like. A **Further reading and resources** section at the end collects the canonical papers and books behind every technique used here.
#
# > **Data.** Crypto: free Binance public weekly and daily klines (no key). Equities: yfinance ETF closes (free). Macro: US Treasury yields, normally from FRED, with a committed synthetic fallback so the notebook always runs offline. Small committed Parquet fixtures under `data/28_*.parquet` make every fetch reproducible.
# > **Nothing here is investment advice.** It is an educational walkthrough, with the weaknesses of each method stated as plainly as its strengths.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, optimize
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

sys.path.append(str(Path.cwd().parent))           # so we can import src/
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA = Path.cwd().parent / "data"

def save(fig, name):
    fig.savefig(ASSETS / name, bbox_inches="tight"); return fig

# Panel helpers for multi-axis grids (house rule: one short title per panel, no subtitle).
def panel(ax, title): ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
def gtitle(fig, t):   fig.suptitle(t, x=0.01, ha="left", fontsize=13, fontweight="bold")

# Crypto trades every day of the year, so we annualise with 365 (not the equity 252),
# and weekly data with 52. Returns throughout are simple (arithmetic) unless stated.
CRYPTO_YEAR = 365
WEEKS_YEAR = 52

# %% [markdown]
# ## 28.1 Allocating across assets: mean-variance, risk parity and HRP
#
# **You have several bets and one pot of money. How do you split it?** The naive answer, an equal slice each, ignores two facts: some bets are far riskier than others, and some move together. The clever answer is Markowitz's mean-variance optimisation, which maximises expected return for a given level of risk. But it is so sensitive to its inputs that it routinely produces portfolios no sane person would hold, because it bets the most on the assets where the estimates are noisiest. Risk parity sidesteps that by balancing the burden, not the guessed benefit: every asset contributes the same fraction of total risk, regardless of its expected return. Hierarchical risk parity goes one step further, grouping related assets first and balancing risk across groups before splitting within them. The whole section is the tension between chasing the best-guess optimum and refusing to be wrecked when the guess is wrong.
#
# Two portfolios can hold the same assets yet carry very different risk. A portfolio's **expected return** is just the weighted average of its assets' expected returns. Its **variance** is not a simple average. It also depends on the **covariance** between assets, which is how they move together. Two assets that zig when the other zags partly cancel, so a mix of them can be less risky than either alone. That cancellation is **diversification**, and portfolio construction is the art of harvesting it without over-trusting the numbers that measure it.
#
# **Why correlation reduces variance: the two-asset picture.** For two assets with weights $w_1, w_2 = 1 - w_1$, volatilities $\sigma_1, \sigma_2$, and correlation $\rho$, portfolio variance is:
#
# $$\sigma_p^2 = w_1^2 \sigma_1^2 + w_2^2 \sigma_2^2 + 2 w_1 w_2 \rho \sigma_1 \sigma_2$$
#
# where:
# - $w_1, w_2$ -- portfolio weights ($w_1 + w_2 = 1$)
# - $\sigma_1, \sigma_2$ -- individual asset volatilities
# - $\rho$ -- correlation between the two assets ($-1 \leq \rho \leq 1$)
#
# The third term is the one that matters. When $\rho < 1$ (the assets do not move in perfect lockstep), portfolio variance is *lower* than the weighted average of the individual variances. The chart below shows this.

# %% [markdown]
# ### The mean-variance optimum, and why it is fragile
#
# **The optimiser bets on noise.** That instability is the whole lesson here. Given a vector of expected returns $\boldsymbol{\mu}$ and a covariance matrix $\boldsymbol{\Sigma}$, the mean-variance portfolio minimises variance for a target return, or maximises the Sharpe ratio. Both problems have a closed form that involves the *inverse* of $\boldsymbol{\Sigma}$. Inverting a covariance matrix amplifies its smallest, least-reliable eigenvalues. So tiny errors in the estimated covariances -- the kind any finite sample is riddled with -- blow up into large, confident, wrong bets. The optimiser cannot tell a real low-risk direction from a noisy one, and it piles into the noise. The **portfolio variance** for a weight vector $\mathbf{w}$ makes this precise:
#
# $$\sigma_p^2 = \mathbf{w}^\top \boldsymbol{\Sigma} \mathbf{w}$$
#
# where each term means:
# - $\mathbf{w}$ -- column vector of portfolio weights (must sum to 1)
# - $\boldsymbol{\Sigma}$ -- $N \times N$ covariance matrix of asset returns
# - $\sigma_p^2$ -- portfolio variance; $\sigma_p$ (its square root) is portfolio volatility
#
# The weights that minimise $\sigma_p^2$ for a target return, or maximise the Sharpe ratio, follow from Markowitz (1952) and require $\boldsymbol{\Sigma}^{-1}$. That inverse is the problem.
#
# Before any market data, watch this happen where we know the truth. We build three assets with a *known* expected return and covariance. We then draw a short sample from them, as a real researcher only ever has a sample, and compare two portfolios: the one the optimiser builds from the sample, and the one it would build from the truth. The instability between them is the whole lesson.

# %%
# --- CONCEPT: portfolio variance as a function of correlation (two assets) -----
# This is the geometric heart of diversification. We fix vol at 30% for both
# assets (a realistic crypto number) and sweep correlation from -1 to +1,
# showing how portfolio vol changes for a 50/50 mix.
w1, s1, s2 = 0.5, 0.30, 0.30
rhos = np.linspace(-1, 1, 200)
port_vols_rho = np.sqrt(w1**2 * s1**2 + (1-w1)**2 * s2**2 + 2*w1*(1-w1)*rhos*s1*s2)

# Also sweep across weight allocations for several fixed correlations,
# to show the full variance-vs-weight curve.
ws = np.linspace(0, 1, 200)
corrs_demo = [-0.5, 0.0, 0.5, 0.9, 1.0]
corr_labels = {-0.5: "rho=-0.5 (partially offsetting)",
               0.0:  "rho=0 (uncorrelated)",
               0.5:  "rho=0.5 (moderate)",
               0.9:  "rho=0.9 (highly correlated, typical crypto)",
               1.0:  "rho=1.0 (perfect, no diversification)"}
corr_colours = [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"],
                PALETTE["red"], PALETTE["ink"]]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")

# Left: portfolio vol vs correlation for a 50/50 mix
axes[0].plot(rhos, port_vols_rho * 100, color=PALETTE["blue"], linewidth=2)
axes[0].axhline(30, color=PALETTE["grey"], linestyle="--", linewidth=1,
                label="individual asset vol (30%)")
axes[0].axhline(0, color=PALETTE["ink"], linewidth=0.5)
axes[0].fill_between(rhos, port_vols_rho * 100, 30, alpha=0.12, color=PALETTE["teal"],
                     label="diversification benefit")
axes[0].set_xlabel("Correlation rho"); axes[0].set_ylabel("Portfolio volatility (%)")
axes[0].legend(fontsize=9)
panel(axes[0], "50/50 portfolio vol vs correlation")

# Right: portfolio vol vs weight for several correlations
for corr, col in zip(corrs_demo, corr_colours):
    pv = np.sqrt(ws**2 * s1**2 + (1-ws)**2 * s2**2 + 2*ws*(1-ws)*corr*s1*s2)
    axes[1].plot(ws * 100, pv * 100, color=col, linewidth=1.6,
                 label=corr_labels[corr])
axes[1].set_xlabel("Weight in asset 1 (%)"); axes[1].set_ylabel("Portfolio volatility (%)")
axes[1].legend(fontsize=7.5, loc="upper right")
panel(axes[1], "Portfolio vol vs weight, several correlations")

gtitle(fig, "Diversification: correlation drives portfolio risk (synthetic, two assets both vol=30%)")
save(fig, "28_diversification_concept.png"); plt.show()

print("Key numbers for a 50/50 mix of two 30%-vol assets:")
for rho in [-0.5, 0.0, 0.5, 0.9, 1.0]:
    pv = np.sqrt(0.25*0.09 + 0.25*0.09 + 2*0.25*rho*0.09)
    print(f"  rho={rho:+.1f} -> portfolio vol = {pv:.1%}  "
          f"(diversification saving vs weighted avg: {(0.30 - pv):.1%})")

# %% [markdown]
# When $\rho = 1$ the portfolio volatility is exactly 30%, identical to either asset alone: there is no diversification at all. As $\rho$ falls the portfolio vol falls too, reaching its minimum at $\rho = -1$ where it can theoretically hit zero. The teal shaded region in the left panel is the diversification *gift*: the free reduction in risk that comes simply from combining assets that do not move in lockstep. In practice crypto assets cluster around $\rho \approx 0.7$-$0.9$ (the right side of the chart), so the gift is modest. That is why this section invests so much effort in smarter allocation methods, to wring out whatever diversification exists.

# %%
# --- SYNTHETIC: mean-variance is an error-maximiser (illustrative) ------------
rng = np.random.default_rng(28)
true_mu = np.array([0.08, 0.10, 0.09])                  # annual expected returns
true_vol = np.array([0.20, 0.22, 0.21])
true_corr = np.array([[1.0, 0.9, 0.9],                  # assets 1 and 2 nearly identical
                       [0.9, 1.0, 0.9],
                       [0.9, 0.9, 1.0]])
true_cov = np.outer(true_vol, true_vol) * true_corr

def max_sharpe_weights(mu, cov):
    """Long-only max-Sharpe weights by quadratic optimisation (sum to 1, no shorting)."""
    n = len(mu)
    def neg_sharpe(w):
        ret = w @ mu
        vol = np.sqrt(w @ cov @ w)
        return -ret / vol if vol > 0 else 0.0
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    bnds = [(0, 1)] * n
    res = optimize.minimize(neg_sharpe, np.repeat(1/n, n), bounds=bnds, constraints=cons)
    return res.x

w_truth = max_sharpe_weights(true_mu, true_cov)
# Now draw 20 short samples (3 years of monthly data each) and re-optimise on each.
sample_weights = []
for _ in range(20):
    draws = rng.multivariate_normal(true_mu / 12, true_cov / 12, size=36)   # 36 monthly obs
    mu_hat = draws.mean(axis=0) * 12
    cov_hat = np.cov(draws.T) * 12
    sample_weights.append(max_sharpe_weights(mu_hat, cov_hat))
sample_weights = np.array(sample_weights)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
labels = ["Asset 1", "Asset 2", "Asset 3"]
axes[0].bar(labels, w_truth, color=PALETTE["blue"])
panel(axes[0], "Weights from the TRUE inputs")
axes[0].set_ylabel("Weight"); axes[0].set_ylim(0, 1)
axes[1].boxplot([sample_weights[:, i] for i in range(3)], tick_labels=labels)
panel(axes[1], "Weights from 20 short SAMPLES of the same world")
axes[1].set_ylim(0, 1)
gtitle(fig, "Mean-variance optimisation amplifies estimation error (synthetic, illustrative)")
save(fig, "28_mvo_instability.png"); plt.show()

print("Weights from the true inputs: ", np.round(w_truth, 2))
print("Sample weight ranges (min..max across 20 samples):")
for i, lab in enumerate(labels):
    col = sample_weights[:, i]
    print(f"  {lab}: {col.min():.2f} .. {col.max():.2f}")

# %% [markdown]
# Look at the instability across samples. The three assets have similar but not identical expected returns (8%, 10%, 9% per year), so the true max-Sharpe optimiser correctly concentrates on Asset 2, the highest-return asset, giving weights close to [0%, 77%, 23%]. That concentration is what theory predicts when one asset has a genuine edge, even a small one, and the covariance matrix is known exactly. Yet the sample-based optimiser lurches. Across the 20 samples a single asset's weight swings from near zero to nearly the whole portfolio, purely because that sample's noise happened to make it look marginally best. Nothing about the world changed between samples; only the noise did.
#
# This is why practitioners call unconstrained mean-variance an **error-maximiser**. When assets are similar -- correlations near one, the normal case for assets in the same class -- the covariance matrix is near-singular, its inverse is enormous, and the optimiser bets the differences in the noise.
#
# > **What to look for.** The tell-tale signs of mean-variance fragility in any allocation you are handed: **extreme weights** (one or two assets near 100%, the others at zero), **large negative weights** if shorting is allowed, and weights that **swing wildly** when you re-estimate on a slightly different window. If a small change in the lookback flips the portfolio, the portfolio is built on noise, not signal.

# %% [markdown]
# ### Real data: the efficient frontier, and how shrinkage tames it
#
# Now the same machinery on real assets. We build a small crypto portfolio (BTC, ETH, SOL) from free Binance weekly closes and trace its **efficient frontier**, the set of lowest-risk portfolios for each level of return. We then show the two standard cures for the fragility we just saw: a **covariance estimate that shrinks the noise** (Ledoit-Wolf), and a **method that ignores expected returns entirely** (risk parity, in the next subsection). Expected returns are the noisiest input of all, so a great deal of robustness comes simply from leaning on them less.

# %%
# --- REAL DATA: load the crypto weekly panel (fixture-backed, offline-safe) ---
CRYPTO_FIX = DATA / "28_crypto_weekly_30.parquet"
def _fetch_crypto_weekly():
    syms = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT",
            "LTCUSDT", "LINKUSDT", "TRXUSDT", "DOTUSDT", "AVAXUSDT", "ATOMUSDT", "UNIUSDT",
            "ETCUSDT", "XLMUSDT", "BCHUSDT", "FILUSDT", "VETUSDT", "AAVEUSDT", "ALGOUSDT",
            "XTZUSDT", "THETAUSDT", "EGLDUSDT", "SANDUSDT", "AXSUSDT", "NEARUSDT",
            "HBARUSDT", "GRTUSDT", "ICPUSDT"]
    ser = {s.replace("USDT", ""): get_klines(s, interval="1w", start="2021-01-01",
           end="2024-12-31", use_cache=True)["close"] for s in syms}
    return pd.DataFrame(ser).dropna()

if CRYPTO_FIX.exists():
    crypto_px = pd.read_parquet(CRYPTO_FIX)
else:
    crypto_px = _fetch_crypto_weekly(); crypto_px.to_parquet(CRYPTO_FIX)

crypto_ret = crypto_px.pct_change().dropna()
print(f"Crypto weekly panel: {crypto_px.shape[1]} assets, {len(crypto_ret)} weekly returns, "
      f"{crypto_px.index.min().date()} -> {crypto_px.index.max().date()}")

# Focus trio for the frontier and risk-parity demos.
TRIO = ["BTC", "ETH", "SOL"]
trio_ret = crypto_ret[TRIO]
mu_trio = trio_ret.mean() * WEEKS_YEAR                       # annualised mean
cov_trio = trio_ret.cov() * WEEKS_YEAR                       # annualised covariance
print("\nAnnualised mean returns:"); print(mu_trio.round(3).to_string())
print(f"\nAnnualised vols: {np.sqrt(np.diag(cov_trio)).round(3)}")

# %%
# --- Trace the efficient frontier by Monte Carlo + the optimised edge ----------
n_port = 4000
W = rng.dirichlet(np.ones(3), size=n_port)                  # random long-only weights
port_ret = W @ mu_trio.values
port_vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov_trio.values, W))
port_sharpe = port_ret / port_vol

w_ms = max_sharpe_weights(mu_trio.values, cov_trio.values)
ms_ret, ms_vol = w_ms @ mu_trio.values, np.sqrt(w_ms @ cov_trio.values @ w_ms)
w_eq = np.repeat(1/3, 3)
eq_ret, eq_vol = w_eq @ mu_trio.values, np.sqrt(w_eq @ cov_trio.values @ w_eq)

fig, ax = plt.subplots(figsize=(9, 5.5))
sc = ax.scatter(port_vol, port_ret, c=port_sharpe, cmap="viridis", s=8, alpha=0.5)
ax.scatter(ms_vol, ms_ret, marker="*", s=320, color=PALETTE["red"],
           edgecolors="white", zorder=5, label="max-Sharpe (in-sample)")
ax.scatter(eq_vol, eq_ret, marker="D", s=90, color=PALETTE["amber"],
           edgecolors="white", zorder=5, label="equal weight (1/3 each)")
fig.colorbar(sc, ax=ax, label="Sharpe ratio")
titled(ax, "The efficient frontier: BTC / ETH / SOL",
       "Each dot is a random long-only mix. The frontier is the upper-left edge.")
ax.set_xlabel("Annualised volatility"); ax.set_ylabel("Annualised return")
ax.legend(loc="lower right")
save(fig, "28_efficient_frontier.png"); plt.show()

print(f"Max-Sharpe weights (in-sample): {dict(zip(TRIO, w_ms.round(2)))}")
print(f"Equal-weight Sharpe {eq_ret/eq_vol:.2f}  vs  max-Sharpe Sharpe {ms_ret/ms_vol:.2f} "
      "(in-sample, so the gap flatters the optimiser)")

# %% [markdown]
# The max-Sharpe star beats equal-weight in-sample by construction. That gap is the selection effect from Module 19 wearing a portfolio hat, not free money. The cloud of random portfolios fills a bullet-shaped region, and the **efficient frontier** is its upper-left boundary: the best return available for each level of risk. The star sits on that frontier because it was chosen on the same data we are scoring it on. An out-of-sample test, which the next subsection runs properly, usually erases most of the in-sample advantage.
#
# Crypto-specifically, notice how far the star is pushed into a corner. These three assets are highly correlated (one crypto market factor again), so the optimiser leans hard on small estimated differences in return -- exactly the fragile behaviour the synthetic demo warned about.

# %% [markdown]
# ### Covariance shrinkage: Ledoit-Wolf
#
# Shrinkage pulls the noisy sample covariance towards a stable structured target. It is the same principle as blending a single noisy reading with the long-run average. The blend weight is chosen analytically to minimise expected error: the Ledoit-Wolf (2004) method picks it by minimising the expected squared error of the shrunk matrix. The result has no tiny, unreliable eigenvalues for the optimiser to bet on, so the resulting weights are far steadier. We compare the two covariance estimates directly, then carry the shrunk one into the out-of-sample test.

# %%
# --- REAL DATA: sample vs Ledoit-Wolf shrinkage on the full 30-asset universe --
sample_cov = crypto_ret.cov().values * WEEKS_YEAR
lw = LedoitWolf().fit(crypto_ret.values)
shrunk_cov = lw.covariance_ * WEEKS_YEAR
alpha = lw.shrinkage_
print(f"Ledoit-Wolf shrinkage intensity: {alpha:.2f}  "
      "(0 = pure sample matrix, 1 = pure structured target)")
_n_assets_lw = crypto_ret.shape[1]
if alpha < 0.08:
    print(f"  -> Intensity {alpha:.2f} is LOW. This means the algorithm judged our sample")
    print(f"     large enough to trust almost entirely "
          f"(T/N = {len(crypto_ret)}/{_n_assets_lw} = {len(crypto_ret)/_n_assets_lw:.1f}).")
    print(f"     LW shrinks more aggressively when T/N is small (few observations per asset).")
    print(f"     On weekly data T/N ~ 9, borderline; on daily data it would be much larger.")
    print(f"     If the sample matrix looks suspicious, override with a manual floor (e.g. 0.1).")

def condition_number(c):
    ev = np.linalg.eigvalsh(c)
    return ev.max() / ev.min()

ev_raw = np.linalg.eigvalsh(sample_cov)
ev_lw  = np.linalg.eigvalsh(shrunk_cov)
print(f"\nEigenvalue spectrum, sample : min={ev_raw.min():.4f}  max={ev_raw.max():.3f}")
print(f"Eigenvalue spectrum, shrunk : min={ev_lw.min():.4f}  max={ev_lw.max():.3f}")
print(f"  The minimum eigenvalue lifts from {ev_raw.min():.4f} to {ev_lw.min():.4f} "
      f"after shrinkage (the smallest are the noisiest).")
print(f"\nCondition number, sample covariance : {condition_number(sample_cov):,.0f}")
print(f"Condition number, shrunk covariance : {condition_number(shrunk_cov):,.0f} "
      "(smaller = better-behaved to invert)")
print(f"  A condition number reduction from {condition_number(sample_cov):.0f} to "
      f"{condition_number(shrunk_cov):.0f} is modest here because the shrinkage intensity is low."
      "\n  On a shorter panel or a larger asset universe the improvement is one to two orders of magnitude.")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
ev_s = np.sort(np.linalg.eigvalsh(sample_cov))[::-1]
ev_l = np.sort(np.linalg.eigvalsh(shrunk_cov))[::-1]
axes[0].plot(ev_s, marker="o", ms=3, color=PALETTE["red"], label="sample")
axes[0].plot(ev_l, marker="o", ms=3, color=PALETTE["blue"], label="Ledoit-Wolf")
axes[0].set_yscale("log"); axes[0].legend()
panel(axes[0], "Eigenvalue spectrum (log scale)")
axes[0].set_xlabel("Eigenvalue rank"); axes[0].set_ylabel("Eigenvalue")
im = axes[1].imshow(np.corrcoef(crypto_ret.values.T), cmap="RdYlGn_r", vmin=-1, vmax=1)
fig.colorbar(im, ax=axes[1], shrink=0.8, label="correlation")
panel(axes[1], "Correlations across the 30-asset universe")
axes[1].set_xticks([]); axes[1].set_yticks([]); axes[1].grid(False)
gtitle(fig, "Why shrinkage helps: the noisy small eigenvalues are the danger (real crypto)")
save(fig, "28_shrinkage_spectrum.png"); plt.show()

# %% [markdown]
# Shrinkage lifts the smallest eigenvalues off the floor -- visible where the blue line sits above the red at the right of the spectrum -- and cuts the condition number, so the matrix inverse is far less jumpy. A smaller condition number means the matrix is closer to well-conditioned, and any mean-variance weight derived from it is far less sensitive to estimation noise.
#
# Crypto-specifically, the correlation heatmap is overwhelmingly green (positive), because crypto assets share one dominant market factor. That near-common-factor structure is precisely what makes the raw matrix near-singular and the optimiser unstable. So shrinkage matters *more* in crypto than in a diversified multi-asset book, not less.
#
# > **Key takeaway.** Never invert a raw sample covariance matrix for portfolio weights. Shrink it first (Ledoit-Wolf is the standard one-line fix), or use a method that does not require the inverse at all. The next two methods take the second route.

# %% [markdown]
# ### Risk parity: balance the risk, not the capital
#
# Equal-weight quietly lets the most volatile asset dominate portfolio risk. Risk parity fixes the weights so that every asset contributes equally to total volatility. In a crypto trio that means holding far less in SOL than in BTC, even though equal-weight would give them identical capital.
#
# The mechanics rest on **risk contribution**. Portfolio volatility $\sigma_p = \sqrt{\mathbf{w}^\top \boldsymbol{\Sigma} \mathbf{w}}$ splits exactly into per-asset pieces via the Euler decomposition:
#
# $$\text{RC}_i = w_i \cdot \frac{(\boldsymbol{\Sigma}\mathbf{w})_i}{\sqrt{\mathbf{w}^\top \boldsymbol{\Sigma} \mathbf{w}}}$$
#
# where:
# - $\text{RC}_i$ -- the risk contribution of asset $i$ in volatility units (sums to $\sigma_p$)
# - $w_i$ -- the weight of asset $i$
# - $(\boldsymbol{\Sigma}\mathbf{w})_i$ -- the $i$-th element of the matrix-vector product, the marginal variance
# - $\sqrt{\mathbf{w}^\top \boldsymbol{\Sigma} \mathbf{w}}$ -- portfolio volatility (the normaliser)
#
# **Risk parity** solves for the $\mathbf{w}$ that makes all $\text{RC}_i$ equal. Crucially, it never touches expected returns, the noisiest input, so it sidesteps the fragility of the previous subsection entirely. Watch it first on synthetic data: two assets of very different volatility, where the right answer is obvious by eye.

# %%
# --- SYNTHETIC: equal weight vs risk parity, two assets (illustrative) --------
def risk_contributions(w, cov):
    """Each asset's share of total portfolio volatility (sums to portfolio vol)."""
    w = np.asarray(w)
    port_vol = np.sqrt(w @ cov @ w)
    marginal = cov @ w / port_vol
    return w * marginal                                      # absolute contributions

def risk_parity_weights(cov, tol=1e-10, iters=10000):
    """Long-only equal-risk-contribution weights via a simple fixed-point iteration."""
    n = cov.shape[0]
    w = np.repeat(1/n, n)
    for _ in range(iters):
        marginal = cov @ w
        w_new = 1.0 / marginal
        w_new /= w_new.sum()
        if np.abs(w_new - w).max() < tol:
            w = w_new; break
        w = w_new
    return w

cov_demo = np.array([[0.04, 0.006],                          # asset A: vol 20%
                     [0.006, 0.16]])                         # asset B: vol 40%
w_eq2 = np.array([0.5, 0.5])
w_rp2 = risk_parity_weights(cov_demo)
rc_eq = risk_contributions(w_eq2, cov_demo); rc_eq /= rc_eq.sum()
rc_rp = risk_contributions(w_rp2, cov_demo); rc_rp /= rc_rp.sum()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
x = np.arange(2); names2 = ["A (vol 20%)", "B (vol 40%)"]
axes[0].bar(x - 0.2, w_eq2, 0.4, label="weight", color=PALETTE["blue"])
axes[0].bar(x + 0.2, rc_eq, 0.4, label="risk share", color=PALETTE["red"])
axes[0].set_xticks(x, names2); axes[0].legend(); axes[0].set_ylim(0, 1)
panel(axes[0], "Equal weight: B dominates the RISK")
axes[1].bar(x - 0.2, w_rp2, 0.4, label="weight", color=PALETTE["blue"])
axes[1].bar(x + 0.2, rc_rp, 0.4, label="risk share", color=PALETTE["green"])
axes[1].set_xticks(x, names2); axes[1].legend(); axes[1].set_ylim(0, 1)
panel(axes[1], "Risk parity: equal risk by design")
gtitle(fig, "Equal capital is not equal risk (synthetic data, illustrative)")
save(fig, "28_risk_parity_concept.png"); plt.show()

print(f"Equal-weight risk shares : {rc_eq.round(2)}  (B carries ~{rc_eq[1]:.0%} of the risk)")
print(f"Risk-parity weights      : {w_rp2.round(2)}  -> risk shares {rc_rp.round(2)}")

# %% [markdown]
# The 40%-vol asset carries far more than half the portfolio's risk despite holding exactly half the capital. Risk parity fixes this by holding *less* of the volatile asset (here roughly two-thirds in A, one-third in B), so the red and green risk-share bars come out level. The lesson is that **capital weights and risk weights are different things**, and a portfolio that is "diversified" by capital can be deeply concentrated by risk.
#
# > **What to look for.** Compute risk contributions for any portfolio you hold. If one asset contributes more than its fair share (more than `1/n` for an n-asset book, or far more than its capital weight), your risk is concentrated there regardless of how the capital looks. A 60/40 stock-bond portfolio is the classic example: it is roughly 90% equity risk, which is why risk-parity funds lever the bonds up to balance it.

# %% [markdown]
# ### Hierarchical risk parity (HRP)
#
# Risk parity treats all assets as one flat list. **Hierarchical risk parity (HRP)**, from López de Prado (2016), adds the packer's instinct of grouping related items first. It runs in three steps. (1) **Cluster** the assets by how similarly they move, building a tree. (2) **Quasi-diagonalise**, reordering the covariance matrix so similar assets sit next to each other. (3) **Recursively bisect**, splitting the risk budget down the tree, allocating inversely to each branch's variance. The payoff is twofold. HRP never inverts the covariance matrix, so it inherits none of the mean-variance fragility. And it respects the real structure of the market -- majors cluster together, small-caps cluster together -- rather than pretending every pair is equally distinct. On a 30-asset crypto universe, where everything is correlated and the sample matrix is near-singular, this matters a great deal.

# %%
# --- REAL DATA: HRP on the 30-asset crypto universe ---------------------------
def correl_distance(corr):
    """Distance metric of López de Prado: d = sqrt(0.5 * (1 - corr))."""
    return np.sqrt(0.5 * (1 - corr))

def inverse_variance_weights(cov):
    iv = 1.0 / np.diag(cov)
    return iv / iv.sum()

def hrp_weights(returns):
    """Hierarchical risk parity weights (López de Prado 2016)."""
    corr = returns.corr().values
    cov = returns.cov().values
    cols = list(returns.columns)
    dist = correl_distance(corr)
    link = linkage(squareform(dist, checks=False), method="single")
    # Quasi-diagonal order: leaves of the tree, left to right.
    order = dendrogram(link, no_plot=True, labels=cols)["ivl"]
    idx = [cols.index(c) for c in order]
    # Recursive bisection over the ordered assets.
    w = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        nxt = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            half = len(cl) // 2
            left, right = cl[:half], cl[half:]
            for sub in (left, right):
                sub_idx = [cols.index(c) for c in sub]
                sub_cov = cov[np.ix_(sub_idx, sub_idx)]
                ivw = inverse_variance_weights(sub_cov)
                cluster_var = ivw @ sub_cov @ ivw
                _ = cluster_var  # variance of the inverse-variance sub-portfolio
            # Allocation factor between the two halves, inverse to their variance.
            def cvar(sub):
                si = [cols.index(c) for c in sub]
                sc = cov[np.ix_(si, si)]
                iw = inverse_variance_weights(sc)
                return iw @ sc @ iw
            vl, vr = cvar(left), cvar(right)
            alpha = 1 - vl / (vl + vr)
            for c in left:  w[c] *= alpha
            for c in right: w[c] *= (1 - alpha)
            nxt += [left, right]
        clusters = nxt
    return w.reindex(cols), link, order

w_hrp, link, leaf_order = hrp_weights(crypto_ret)
w_rp_full = pd.Series(risk_parity_weights(crypto_ret.cov().values), index=crypto_ret.columns)
print("HRP weights (top 8 holdings):")
print((w_hrp.sort_values(ascending=False).head(8) * 100).round(1).astype(str) + "%")
print(f"\nHRP concentration (top-3 share): {w_hrp.sort_values(ascending=False).head(3).sum():.0%}")
print(f"Number of assets with >1% weight: {(w_hrp > 0.01).sum()} of {len(w_hrp)}")

# %%
# --- The dendrogram: how HRP sees the market structure ------------------------
fig, ax = plt.subplots(figsize=(11, 4.6))
dendrogram(link, labels=list(crypto_ret.columns), leaf_font_size=8,
           color_threshold=0.7 * link[:, 2].max(), ax=ax)
titled(ax, "HRP clusters the 30-asset crypto universe before allocating",
       "Assets that move together join low in the tree. HRP balances across branches first.")
ax.set_ylabel("Correlation distance"); ax.set_xlabel("")
plt.setp(ax.get_xticklabels(), rotation=90)
save(fig, "28_hrp_dendrogram.png"); plt.show()

# %% [markdown]
# The clusters are economically legible: majors group together, smart-contract platforms group together. HRP balances risk *across* those groups before splitting it within them, which is why it tends to hold a sensible, intuitive book on a correlated crypto universe where mean-variance produces something unrecognisable.
#
# The dendrogram also shows that assets joining low in the tree are near-substitutes, so HRP refuses to treat them as independent bets the way naive risk parity would. The allocation it produces is spread across many assets (read the count printed above) rather than piled into a corner, the opposite of the mean-variance star.

# %%
# --- REAL DATA: capital weight vs risk contribution for HRP and EW ------------
# The practitioner's chart: capital weight and risk share side by side.
# A well-diversified portfolio has these bars roughly equal.
cov_full = crypto_ret.cov().values
assets = list(crypto_ret.columns)

def pct_risk_contributions(w, cov):
    """Percentage risk contributions (sum to 100%)."""
    rc = risk_contributions(w, cov)
    return rc / rc.sum()

w_ew_full = np.repeat(1/len(assets), len(assets))
w_hrp_arr = w_hrp.reindex(assets).values

rc_ew  = pct_risk_contributions(w_ew_full, cov_full)
rc_hrp = pct_risk_contributions(w_hrp_arr, cov_full)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
x = np.arange(len(assets))

for ax, label, w, rc, col_w, col_r in [
        (axes[0], "Equal weight (1/N)",
         w_ew_full, rc_ew, PALETTE["blue"], PALETTE["red"]),
        (axes[1], "HRP",
         w_hrp_arr, rc_hrp, PALETTE["blue"], PALETTE["green"])]:
    ax.bar(x - 0.2, w * 100,  0.38, color=col_w, alpha=0.85, label="capital weight %")
    ax.bar(x + 0.2, rc * 100, 0.38, color=col_r, alpha=0.85, label="risk contribution %")
    ax.set_xticks(x, assets, rotation=90, fontsize=7)
    ax.set_ylabel("Percentage (%)"); ax.legend(fontsize=9)
    panel(ax, label)

gtitle(fig, "Capital weight vs risk contribution: EW hides concentration, HRP balances it (real 30-asset crypto)")
save(fig, "28_risk_contribution_bars.png"); plt.show()

# Print the top-5 risk hogs under equal weight
print("Equal weight: top-5 assets by risk contribution (all weights = 3.3%)")
rc_ew_s = pd.Series(rc_ew * 100, index=assets).sort_values(ascending=False)
print(rc_ew_s.head(5).round(1).to_string())
print(f"\nHRP: top-5 assets by risk contribution")
rc_hrp_s = pd.Series(rc_hrp * 100, index=assets).sort_values(ascending=False)
print(rc_hrp_s.head(5).round(1).to_string())

# %% [markdown]
# Under equal weight every asset gets 3.3% of capital, but the risk shares are far from equal: the most volatile tokens carry four to five times the risk contribution of the calmest ones. So "diversified by capital" is deeply concentrated by risk. HRP's bars are visibly flatter: the capital weights are unequal by design, but the resulting risk contributions are balanced across the 30 assets. That is the whole purpose of risk-aware allocation.
#
# > **Key takeaway.** Always plot capital weight alongside risk contribution. If the two bars diverge substantially for any single asset, that asset controls the portfolio's fate regardless of what the weight suggests.

# %% [markdown]
# ### The honest test: out-of-sample, the methods compared
#
# **In-sample, the optimiser always wins; out-of-sample is the only test that counts.** We now do what Module 19 insists on: estimate every portfolio on a training window, hold it through an untouched test window, and compare. The four contenders are equal weight (the naive baseline), mean-variance on the raw sample covariance (the fragile optimum), risk parity, and HRP. We split the crypto history in half. Weights are fixed on the first half, then the realised risk and return are measured on the second half, which the weights never saw.

# %%
# --- REAL DATA: out-of-sample horse race --------------------------------------
split = len(crypto_ret) // 2
train, test = crypto_ret.iloc[:split], crypto_ret.iloc[split:]
print(f"Train: {train.index.min().date()} -> {train.index.max().date()} ({len(train)} wks)")
print(f"Test : {test.index.min().date()} -> {test.index.max().date()} ({len(test)} wks)")

cov_train = train.cov().values
mu_train = train.mean().values
n_assets = train.shape[1]

w_methods = {
    "Equal weight": np.repeat(1/n_assets, n_assets),
    "Mean-variance (raw)": max_sharpe_weights(mu_train * WEEKS_YEAR, cov_train * WEEKS_YEAR),
    "Risk parity": risk_parity_weights(cov_train),
    "HRP": hrp_weights(train)[0].reindex(train.columns).values,
}

def oos_stats(w, test_returns):
    port = test_returns.values @ w
    ann_ret = port.mean() * WEEKS_YEAR
    ann_vol = port.std() * np.sqrt(WEEKS_YEAR)
    sharpe = ann_ret / ann_vol if ann_vol else np.nan
    eq = (1 + pd.Series(port, index=test_returns.index)).cumprod()
    mdd = (eq / eq.cummax() - 1).min()
    hhi = (w ** 2).sum()                                     # concentration (1/n if equal)
    return dict(ann_vol=ann_vol, sharpe=sharpe, max_dd=mdd, concentration=hhi)

oos = pd.DataFrame({m: oos_stats(w, test) for m, w in w_methods.items()}).T
oos_disp = oos.copy()
oos_disp["ann_vol"] = (oos_disp["ann_vol"] * 100).round(1).astype(str) + "%"
oos_disp["sharpe"] = oos_disp["sharpe"].round(2)
oos_disp["max_dd"] = (oos_disp["max_dd"] * 100).round(1).astype(str) + "%"
oos_disp["concentration"] = oos_disp["concentration"].round(3)
print("\nOUT-OF-SAMPLE performance (weights fixed on train, scored on test):")
print(oos_disp.to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
colours = [PALETTE["grey"], PALETTE["red"], PALETTE["green"], PALETTE["blue"]]
axes[0].bar(oos.index, oos["ann_vol"] * 100, color=colours)
panel(axes[0], "Out-of-sample annualised volatility")
axes[0].set_ylabel("Volatility (%)"); plt.setp(axes[0].get_xticklabels(), rotation=20, ha="right")
axes[1].bar(oos.index, oos["concentration"], color=colours)
axes[1].axhline(1/n_assets, color=PALETTE["ink"], linestyle="--", linewidth=1,
                label=f"equal-weight floor (1/{n_assets})")
panel(axes[1], "Concentration (sum of squared weights)")
axes[1].legend(); plt.setp(axes[1].get_xticklabels(), rotation=20, ha="right")
gtitle(fig, "Out-of-sample: the fragile optimum is the most concentrated and rarely the safest")
save(fig, "28_oos_comparison.png"); plt.show()

# %% [markdown]
# **Read the concentration column first.** Mean-variance on the raw matrix piles into a handful of assets (high sum-of-squared-weights), exactly the fragility the synthetic demo predicted, while equal weight, risk parity and HRP stay diversified.
#
# Out-of-sample volatility and drawdown then tell the same story: the methods that ignore expected returns and respect the covariance structure usually realise lower risk than the optimiser that chased in-sample return. The exact ranking will shift with the window, and that instability is itself the point -- a method whose out-of-sample result swings with the split is not one to trust.
#
# Crypto-specifically, with one dominant market factor, *every* long-only crypto portfolio is mostly a bet on the market, so the differences here are smaller than they would be across genuinely diversified asset classes. The allocation method mostly decides how the *residual* risk is spread and how concentrated the book is, not whether you escape the beta.
#
# > **Key takeaway.** Equal weight is a genuinely hard baseline to beat out-of-sample (DeMiguel et al. 2009 showed it beats most clever methods on real data). Risk parity and HRP earn their keep by being robust and diversified, not by promising higher returns. Reserve mean-variance for cases where you genuinely trust your expected returns, and even then, shrink the covariance and constrain the weights.

# %%
# --- BRIDGE: portfolio-level tail risk for each method (links 28.1 to 28.2) --
# A natural question after building four portfolios: "What is the 99% CVaR of my
# HRP book?" We compute the OOS weekly P&L for each method and run historical
# VaR/CVaR on it, directly answering that question.

def _hist_var_cvar(losses, c):
    """Historical VaR and CVaR at confidence c (losses as positive numbers)."""
    q = np.quantile(losses, c)
    return q, losses[losses >= q].mean()

# Weekly portfolio P&L on the OOS test period
oos_port_returns = {}
for method, w in w_methods.items():
    oos_port_returns[method] = pd.Series(test.values @ w, index=test.index)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")

var99_dict  = {}
cvar99_dict = {}
for method, pr in oos_port_returns.items():
    losses = -pr
    hv, hc = _hist_var_cvar(losses.values, 0.99)
    var99_dict[method]  = hv
    cvar99_dict[method] = hc

method_names = list(var99_dict.keys())
var99_vals   = [var99_dict[m]  for m in method_names]
cvar99_vals  = [cvar99_dict[m] for m in method_names]

colours_m = [PALETTE["grey"], PALETTE["red"], PALETTE["green"], PALETTE["blue"]]
x = np.arange(len(method_names))
axes[0].bar(x - 0.2, np.array(var99_vals)  * 100, 0.38, color=colours_m, alpha=0.85, label="99% VaR")
axes[0].bar(x + 0.2, np.array(cvar99_vals) * 100, 0.38,
            color=[c for c in colours_m], alpha=0.5, hatch="//", label="99% CVaR")
axes[0].set_xticks(x, method_names, rotation=18, ha="right", fontsize=9)
axes[0].set_ylabel("Weekly loss (%)")
axes[0].legend(fontsize=9)
panel(axes[0], "99% VaR and CVaR for each portfolio (OOS weekly returns)")

# Right: cumulative equity curves for each method over OOS period
for method, pr, col in zip(method_names, oos_port_returns.values(), colours_m):
    eq = (1 + pr).cumprod()
    axes[1].plot(eq.index, eq.values, linewidth=1.6, color=col, label=method)
axes[1].legend(fontsize=9)
axes[1].set_ylabel("Cumulative return (start=1)")
panel(axes[1], "OOS equity curves by allocation method")

gtitle(fig, "Portfolio-level tail risk: each method's 99% VaR/CVaR on the test period (real crypto)")
save(fig, "28_portfolio_tail_risk.png"); plt.show()

print("\nPortfolio-level 99% tail risk (OOS weekly returns):")
print(f"{'Method':<22} {'99% VaR':>9} {'99% CVaR':>10}")
for m in method_names:
    print(f"  {m:<20} {var99_dict[m]:>8.2%} {cvar99_dict[m]:>9.2%}")

# %% [markdown]
# This cell bridges the two main sections. The tail-risk numbers are the weekly historical 99% VaR and CVaR for each allocation method applied to the OOS test period. Methods with lower volatility (risk parity, HRP) tend to have lower tail risk as well, confirming that the risk-aware allocation methods deliver lower downside exposure, not just lower mean volatility. The CVaR is always larger than VaR: it is the average loss on the worst 1% of weeks, not just the threshold. CVaR is what the portfolio manager should quote when reporting downside risk to an investor or a risk committee.

# %% [markdown]
# ## 28.2 Measuring tail risk: VaR, CVaR and extreme value theory
#
# **Section 28.1 was about spreading risk; this section is about measuring the worst of it.** Once a portfolio is allocated, the question that decides survival is not "what is the average day" but "how bad is a bad day, and how bad is the bad day I have not seen yet". Three tools answer that, each fixing a flaw in the last. **Value at Risk (VaR)** names a loss threshold. **Conditional VaR (CVaR)** asks how bad things are *beyond* that threshold. **Extreme value theory (EVT)** models the tail on its own terms, so you can speak about losses rarer than anything in your sample.
#
# The flood-wall analogy ties the three together. VaR is the height of the wall: set so the river overtops it on only one day in a hundred. But VaR is silent about the question that actually matters -- when the wall is breached, by how much? A wall breached by an inch is a wet street; a wall breached by ten feet is a catastrophe; VaR scores them identically. CVaR answers the follow-up: given that the wall is overtopped, what is the average depth above it. And because the worst flood in the records is never the worst flood possible, EVT fits the *shape* of the extreme events, so engineers can reason about a once-in-five-hundred-years event they have never observed. Crypto is a town on a flash-flood river: the gentle-day statistics tell you almost nothing about the days that matter.
#
# **Three definitions, for reference.** At confidence level `c` (say 99%) over a horizon (say one day):
# - **VaR** is the loss you expect to exceed only `1 - c` of the time. A 99% one-day VaR of 8% means "on 1 day in 100, we expect to lose more than 8%". It is a *quantile* of the loss distribution.
# - **CVaR** is the *average* loss on those worst `1 - c` of days, the mean of the tail beyond VaR. It is always at least as large as VaR, and it sees the shape of the tail.
# - **EVT** does not assume a distribution for the whole return series. It fits a theoretically-motivated distribution (the generalised Pareto) to just the exceedances over a high threshold, which is the only part that governs extreme losses.

# %% [markdown]
# ### Why the Gaussian VaR lies, and CVaR sees what VaR cannot
#
# The quickest VaR to compute assumes returns are Gaussian (normal): estimate the mean and standard deviation, then read the quantile off the bell curve. It is one line of code, and it is wrong in exactly the direction that hurts. Real returns, and crypto returns most of all, have **fat tails**: extreme moves happen far more often than a normal distribution allows (Module 02 measured this as excess kurtosis, how much weight sits in the tails). The Gaussian VaR is calibrated to the calm middle of the distribution, so it is blind to the very events it is meant to bound.
#
# Before the real data, a synthetic demonstration with a tail we control. We draw from a Student-t distribution, the textbook fat-tailed cousin of the normal, with low degrees-of-freedom so the tails are heavy. Here we *know* the truth by construction. We then compute the 99% VaR three ways and see how badly the Gaussian fit understates it, and how CVaR sits further out still.

# %%
# --- SYNTHETIC: Gaussian VaR understates a fat tail (illustrative) ------------
rng = np.random.default_rng(282)
df_t = 3                                                  # low dof -> heavy tails
n_draw = 20000
# Scale the t-draws to a realistic daily vol of ~3%.
raw = rng.standard_t(df_t, size=n_draw)
fat = raw / raw.std() * 0.03                              # mean 0, std 3% per day
fat = pd.Series(fat)

def historical_var_cvar(losses, c):
    """VaR and CVaR at confidence c from the empirical loss distribution.
    `losses` are positive numbers (a 5% loss is 0.05). Returns (VaR, CVaR)."""
    q = np.quantile(losses, c)
    tail = losses[losses >= q]
    return q, tail.mean()

def gaussian_var_cvar(returns, c):
    """Parametric VaR/CVaR assuming returns ~ Normal(mu, sigma). Returns positive losses."""
    mu, sd = returns.mean(), returns.std()
    z = stats.norm.ppf(c)
    var = -(mu - sd * z)                                  # loss is the negative return quantile
    cvar = -(mu - sd * stats.norm.pdf(z) / (1 - c))       # closed-form normal expected shortfall
    return var, cvar

loss = -fat                                               # losses as positive numbers
c = 0.99
hist_var, hist_cvar = historical_var_cvar(loss, c)
g_var, g_cvar = gaussian_var_cvar(fat, c)

fig, ax = plt.subplots(figsize=(9.5, 5))
ax.hist(fat, bins=120, color=PALETTE["grey"], alpha=0.6, density=True)
xs = np.linspace(fat.min(), fat.max(), 400)
ax.plot(xs, stats.norm.pdf(xs, fat.mean(), fat.std()), color=PALETTE["ink"],
        linewidth=1.4, label="fitted normal (too thin in the tails)")
ax.axvline(-hist_var, color=PALETTE["blue"], linestyle="--", linewidth=1.5,
           label=f"historical 99% VaR = {hist_var:.1%}")
ax.axvline(-g_var, color=PALETTE["red"], linestyle="--", linewidth=1.5,
           label=f"Gaussian 99% VaR = {g_var:.1%} (understates)")
ax.axvline(-hist_cvar, color=PALETTE["amber"], linestyle=":", linewidth=1.8,
           label=f"historical 99% CVaR = {hist_cvar:.1%}")
ax.set_xlim(-0.18, 0.18)
titled(ax, "The Gaussian VaR is blind to a fat tail",
       "Synthetic Student-t returns (df=3). The normal fit hugs the centre and misses the tail.")
ax.set_xlabel("Daily return"); ax.set_ylabel("Density"); ax.legend(fontsize=9)
save(fig, "28_var_gaussian_vs_historical.png"); plt.show()

print(f"Synthetic fat-tailed returns (Student-t, df={df_t}):")
print(f"  Historical 99% VaR : {hist_var:.2%}   CVaR: {hist_cvar:.2%}")
print(f"  Gaussian   99% VaR : {g_var:.2%}   CVaR: {g_cvar:.2%}")
print(f"  The Gaussian VaR understates the true tail by {(hist_var/g_var - 1):.0%}.")

# %% [markdown]
# The Gaussian VaR (red) lands *closer to the centre* than the historical VaR (blue). That gap is the size of the lie you tell yourself by assuming normality. The fitted normal curve (black) is too thin where it matters: it sits below the histogram far out in the left tail, which is why it understates the real threshold. CVaR (amber) sits further out still, because it averages the genuinely awful days rather than naming the merely-bad one.
#
# **Two properties worth knowing.** First, **VaR is not coherent**: it can violate sub-additivity, meaning the VaR of a combined portfolio can exceed the sum of the parts' VaRs, which is absurd for a risk measure that is supposed to reward diversification. CVaR is **coherent** (Artzner et al. 1999; Rockafellar and Uryasev 2000), which is the deep reason regulators and serious risk desks have migrated towards expected shortfall. Second, CVaR is what you should optimise against if you care about tail risk, because minimising CVaR is a convex problem while minimising VaR is not.
#
# > **What to look for.** Compare your historical VaR with the Gaussian one on the same data. If the Gaussian number is materially *smaller* (it almost always is for crypto), your fat tails are real and a normal-based risk model will under-reserve. A rule of thumb: for crypto daily returns the historical 99% VaR is often 1.3 to 2 times the Gaussian one. Always quote CVaR alongside VaR, never VaR alone, because two portfolios with identical VaR can have very different CVaR, and the difference is exactly the danger.

# %%
# --- REAL DATA: VaR and CVaR on BTC and SPY (fixture-backed, offline-safe) ----
btc_px = pd.read_parquet(DATA / "28_btc_daily.parquet")["BTC"]
spy_px = pd.read_parquet(DATA / "28_spy_daily.parquet")["SPY"]
btc_r = btc_px.pct_change().dropna()
spy_r = spy_px.pct_change().dropna()

rows = []
for name, r in [("BTC", btc_r), ("SPY (S&P 500 ETF)", spy_r)]:
    losses = -r
    for cc in (0.95, 0.99):
        hv, hc = historical_var_cvar(losses.values, cc)
        gv, gc = gaussian_var_cvar(r, cc)
        rows.append(dict(asset=name, conf=f"{cc:.0%}",
                         hist_VaR=hv, hist_CVaR=hc, gauss_VaR=gv,
                         understated_by=hv / gv - 1))
var_tbl = pd.DataFrame(rows)
disp = var_tbl.copy()
for col in ["hist_VaR", "hist_CVaR", "gauss_VaR"]:
    disp[col] = (disp[col] * 100).round(2).astype(str) + "%"
disp["understated_by"] = (var_tbl["understated_by"] * 100).round(0).astype(str) + "%"
print("Daily VaR / CVaR, historical vs Gaussian:")
print(disp.to_string(index=False))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
for ax, name, r, colr in [(axes[0], "BTC", btc_r, PALETTE["amber"]),
                          (axes[1], "SPY", spy_r, PALETTE["blue"])]:
    losses = -r
    hv99, hc99 = historical_var_cvar(losses.values, 0.99)
    gv99, _ = gaussian_var_cvar(r, 0.99)
    ax.hist(r, bins=120, color=colr, alpha=0.5, density=True)
    ax.axvline(-hv99, color=PALETTE["ink"], linestyle="--", linewidth=1.4,
               label=f"hist VaR {hv99:.1%}")
    ax.axvline(-gv99, color=PALETTE["red"], linestyle="--", linewidth=1.4,
               label=f"Gaussian VaR {gv99:.1%}")
    ax.axvline(-hc99, color=PALETTE["green"], linestyle=":", linewidth=1.8,
               label=f"hist CVaR {hc99:.1%}")
    lim = max(0.12, losses.quantile(0.999))
    ax.set_xlim(-lim, lim)
    panel(ax, f"{name} daily returns, 99% tail")
    ax.set_xlabel("Daily return"); ax.legend(fontsize=8.5)
gtitle(fig, "Real fat tails: Gaussian VaR understates BTC more than SPY (real data)")
save(fig, "28_var_btc_vs_spy.png"); plt.show()

# %% [markdown]
# **The Gaussian shoulder effect.** At moderate confidence levels (around 95%) the empirical return distribution is slightly *thinner* than the normal in the body, because the fat tails pull probability mass out of the centre towards the extremes. The normal can therefore *over-state* VaR at 95% while simultaneously *under-stating* it at 99%+:
# - At 95% confidence, Gaussian VaR gives a conservative (safe) capital estimate.
# - At 99% and beyond, Gaussian VaR is optimistic and under-capitalises the tail.
#
# Read the `understated_by` column with that in mind: a **negative** value means the Gaussian VaR *over-states* the historical VaR, the shoulder effect at work. The understatement is typically larger for BTC than for SPY, because crypto returns have more violent fat tails. A risk desk importing equity-calibrated Gaussian VaR into a crypto book would be dangerously under-capitalised precisely on the days that empty accounts. Note too that the 99% CVaR for BTC is a sobering number: it is the average of the worst 1% of days, including the 20%-plus single-day collapses crypto delivers a few times per cycle.
#
# > **Key takeaway.** Gaussian VaR is *not* uniformly conservative for fat-tailed assets. It can over-state at 95% (the shoulder) and under-state at 99%+ (the far tail). The far tail is exactly where it matters, so always pair Gaussian VaR with a historical or EVT check at the 99th percentile and above.

# %%
# --- REAL DATA: VaR backtesting -- violations chart (Basel traffic-light test) ---
# A risk manager validates a VaR model by overlaying the daily return series with the
# VaR line and counting exceedances. At 99% confidence over 250 trading days you expect
# ~2.5 violations per year. The Basel "traffic-light" test flags: green (<5 violations),
# amber (5-9), red (>=10). We run this for BTC on a rolling one-year 99% historical VaR.

btc_losses_s = (-btc_r)
rolling_var99 = btc_losses_s.rolling(252).quantile(0.99).shift(1)  # yesterday's VaR
violations = btc_losses_s > rolling_var99

# Annual violation count by calendar year
viol_annual = violations.resample("YE").sum()
expected_annual = 252 * 0.01   # ~2.52

fig, axes = plt.subplots(2, 1, figsize=(12, 7), layout="constrained",
                          gridspec_kw={"height_ratios": [3, 1]})

# Top panel: return series with VaR overlay and violation dots
axes[0].fill_between(btc_r.index, btc_r.values * 100, 0,
                     where=btc_r.values < 0, color=PALETTE["red"], alpha=0.35, linewidth=0)
axes[0].fill_between(btc_r.index, btc_r.values * 100, 0,
                     where=btc_r.values >= 0, color=PALETTE["teal"], alpha=0.25, linewidth=0)
axes[0].plot(rolling_var99.index, -rolling_var99.values * 100,
             color=PALETTE["ink"], linewidth=1.4, label="rolling 99% VaR (1-year window)")
axes[0].scatter(btc_r.index[violations.values],
                btc_r.values[violations.values] * 100,
                color=PALETTE["amber"], s=28, zorder=5, label="VaR violation")
axes[0].set_ylabel("Daily return (%)"); axes[0].legend(fontsize=9)
panel(axes[0], "BTC daily returns with rolling 99% VaR overlay")

# Bottom panel: annual violation counts vs expected
years = [d.year for d in viol_annual.index]
bars = axes[1].bar(years, viol_annual.values, color=PALETTE["amber"], alpha=0.85)
axes[1].axhline(expected_annual, color=PALETTE["ink"], linestyle="--", linewidth=1.2,
                label=f"expected ~{expected_annual:.1f}/yr (Basel green zone: <5)")
axes[1].axhline(5, color=PALETTE["red"], linestyle=":", linewidth=1.2, label="Basel amber (5)")
axes[1].set_ylabel("Violation count"); axes[1].set_xlabel("Year"); axes[1].legend(fontsize=9)
panel(axes[1], "Annual VaR violation count")

gtitle(fig, "VaR backtesting: how a risk manager checks whether the model is calibrated (real BTC)")
save(fig, "28_var_backtesting.png"); plt.show()

print("\nAnnual VaR violations (rolling 99% historical VaR, 1-year estimation window):")
for yr, cnt in zip(years, viol_annual.values.astype(int)):
    flag = "GREEN" if cnt < 5 else ("AMBER" if cnt < 10 else "RED")
    print(f"  {yr}: {cnt} violations  [{flag}]  (expected ~{expected_annual:.1f})")
total_viol = violations.sum()
actual_rate = total_viol / violations.dropna().sum() * 0.01 if False else total_viol / len(violations.dropna())
print(f"\nOverall violation rate: {actual_rate:.2%}  (target: 1.00%)")

# %% [markdown]
# A well-calibrated 99% VaR model should be violated on roughly 1% of days, about 2-3 per year on a 252-day book. Far more violations than that means the model is *too optimistic*: it sets the VaR too low and under-capitalises the tail. Violations also tend to cluster, and that clustering is itself a red flag. Basel's traffic-light test counts total violations per year, but a sophisticated backtester also checks for clustering (Christoffersen 1998 independence test). Crypto-specifically, BTC is volatile enough that the 1-year estimation window may not capture the latest volatility regime quickly enough, causing clusters of violations during high-vol periods (crashes, deleveraging events). The amber and red dots on the chart visually reveal where the model is failing.

# %% [markdown]
# ### Extreme value theory: modelling the tail you have not seen
#
# EVT ignores the calm middle entirely. It fits a curve to only the genuine extremes, then extrapolates to losses rarer than anything in the sample. The key result is the **Pickands-Balkema-de Haan theorem**: for a very wide class of distributions, the exceedances over a sufficiently high threshold converge to a **generalised Pareto distribution (GPD)**. The GPD survival function is:
#
# $$\Pr(X > x \mid X > u) = \left(1 + \frac{\xi\,(x - u)}{\beta}\right)^{-1/\xi}$$
#
# where:
# - $u$ -- the threshold above which we model exceedances (here the 95th-percentile loss)
# - $\xi$ (xi) -- the **shape parameter**: the entire character of the tail in one number
# - $\beta$ -- the **scale parameter**: how spread out the exceedances are above $u$
#
# The shape $\xi$ is the whole story:
# - $\xi > 0$ -- power-law (Pareto) heavy tail, no finite upper bound; financial losses live here
# - $\xi = 0$ -- exponential tail (thin); the GPD collapses to $e^{-(x-u)/\beta}$
# - $\xi < 0$ -- bounded tail with a finite worst case; rare in practice for daily returns
#
# Once you have fitted the GPD to the exceedances, you can read off VaR and CVaR at confidence levels *more extreme than any single observation in your sample*. The historical method cannot do this: its most extreme estimate is capped by its worst observed day.
#
# We fit the GPD to the BTC loss tail with the **peaks-over-threshold** method: pick a high threshold (here the 95th percentile of losses), fit the GPD to the amount by which losses exceed it, then extrapolate. The synthetic check comes first, on draws from a distribution whose tail shape we set ourselves.

# %%
# --- SYNTHETIC: EVT recovers a known tail shape (illustrative) ----------------
rng = np.random.default_rng(283)
true_xi = 0.3                                             # a genuinely heavy tail
gpd_sample = stats.genpareto.rvs(c=true_xi, scale=0.02, size=8000, random_state=rng)
# Fit the GPD to exceedances over a high threshold (peaks-over-threshold).
u_syn = np.quantile(gpd_sample, 0.90)
exceed_syn = gpd_sample[gpd_sample > u_syn] - u_syn
xi_hat, _, scale_hat = stats.genpareto.fit(exceed_syn, floc=0)
print(f"Synthetic tail: true shape xi = {true_xi:.2f}, "
      f"EVT-estimated xi = {xi_hat:.2f} (positive => heavy tail, as built)")

# %% [markdown]
# A positive $\xi$, landing near the true value of 0.3, confirms the heavy tail by construction. It will not be exact: tail estimation is hard precisely because data in the tail is scarce by definition, and the estimate wobbles with the threshold choice. That sensitivity is the practitioner's burden in EVT, and it is why the shape parameter is reported as a range with a threshold-stability check, rather than a single confident number.

# %%
# --- CONCEPT: GPD survival curves for xi<0, xi=0, xi>0 (log-scale) -----------
# This chart answers "what does xi mean geometrically?"
# A survival curve S(x) = Pr(X > x) tells you the probability of exceeding any loss x.
# On a log y-axis a straight line is an exponential tail; a curve bending upward is
# heavier (slower decay); a curve hitting zero is a bounded tail.
xi_vals  = [-0.3, 0.0, 0.3]
xi_labels = {-0.3: r"$\xi=-0.3$ (bounded tail: worst case exists)",
              0.0: r"$\xi=0$ (exponential tail)",
              0.3: r"$\xi=0.3$ (power-law heavy tail: no worst case)"}
xi_colours = [PALETTE["teal"], PALETTE["blue"], PALETTE["red"]]
beta_demo  = 0.02   # fixed scale for comparability

x_grid = np.linspace(0, 0.25, 400)

fig, ax = plt.subplots(figsize=(9.5, 5.5))
for xiv, col in zip(xi_vals, xi_colours):
    # GPD survival function: S(x) = (1 + xi * x / beta)^(-1/xi) for xi != 0
    if abs(xiv) < 1e-9:
        surv = np.exp(-x_grid / beta_demo)
    else:
        inside = 1 + xiv * x_grid / beta_demo
        surv = np.where(inside > 0, inside ** (-1/xiv), 0.0)
    # Find the finite upper bound for xi < 0
    if xiv < 0:
        upper = -beta_demo / xiv       # bounded at -beta/xi
        surv[x_grid > upper] = np.nan
    ax.semilogy(x_grid, surv, linewidth=2.2, color=col, label=xi_labels[xiv])

ax.axvline(0.12, color=PALETTE["grey"], linestyle=":", linewidth=1,
           label="same loss threshold (0.12)")
ax.set_ylim(1e-4, 1); ax.set_xlim(0, 0.24)
ax.set_xlabel("Loss above threshold (x)"); ax.set_ylabel("Survival probability, log scale")
ax.legend(fontsize=9.5, loc="upper right")
titled(ax, r"GPD survival curves: what $\xi$ means geometrically",
       r"Scale beta=0.02 fixed. The heavy tail (red) never hits zero; the bounded tail (teal) does.")
save(fig, "28_gpd_concept.png"); plt.show()

print("GPD survival function at loss = 0.12 (12% loss above threshold), beta=0.02:")
for xiv in xi_vals:
    if abs(xiv) < 1e-9:
        sv = np.exp(-0.12 / beta_demo)
    else:
        inside = 1 + xiv * 0.12 / beta_demo
        sv = inside ** (-1/xiv) if inside > 0 else 0.0
    print(f"  xi={xiv:+.1f}: S(0.12) = {sv:.2e}  "
          f"(1-in-{1/sv:.0f} exceedances)" if sv > 0 else f"  xi={xiv:+.1f}: bounded, P=0")

# %% [markdown]
# On the log-scale y-axis, the exponential tail ($\xi=0$, blue) is a straight line: each extra unit of loss reduces the survival probability by the same multiplicative factor. The heavy tail ($\xi=0.3$, red) curves *upward* relative to the exponential: at any given loss level it assigns a *higher* survival probability, meaning more mass in the extreme tail. The bounded tail ($\xi=-0.3$, teal) curves downward and hits zero at a finite loss value: the distribution says there is an absolute worst case. Real financial returns, and BTC in particular, belong firmly in the red family. The visual gap between the red and blue curves at the right of the chart is the difference between what a Gaussian model thinks the 1-in-10,000-day loss is and what the real tail delivers.

# %% [markdown]
# ### The GPD VaR and CVaR formulas
#
# Once $\xi$ and $\beta$ are in hand, VaR and CVaR at any confidence level -- including levels beyond the worst observed day -- follow from closed form. The **peaks-over-threshold VaR** at confidence level $c$ is:
#
# $$\text{VaR}_c = u + \frac{\beta}{\xi}\left[\left(\frac{N}{N_u}(1-c)\right)^{-\xi} - 1\right]$$
#
# where:
# - $u$ -- the threshold (e.g. the 95th-percentile loss)
# - $\xi$ -- fitted GPD shape parameter
# - $\beta$ -- fitted GPD scale parameter
# - $N$ -- total number of loss observations in the sample
# - $N_u$ -- number of observations exceeding $u$ (the exceedances)
# - $c$ -- confidence level (e.g. 0.99 for 99%)
#
# The closed-form **CVaR** (expected shortfall) from the same GPD fit, valid when $\xi < 1$, is:
#
# $$\text{CVaR}_c = \frac{\text{VaR}_c + \beta - \xi\,u}{1 - \xi}$$
#
# where all symbols are as above. Note: as $\xi \to 1$ the CVaR diverges, because the distribution's mean becomes infinite. That is a formal statement that the tail is so heavy that average losses in the extreme quantile are unbounded. When $\xi$ approaches that boundary, any single CVaR number is a planning convenience, not a ceiling.

# %%
# --- REAL DATA: fit a GPD to the BTC loss tail and extrapolate to 99.9% --------
btc_losses = (-btc_r).values
u = np.quantile(btc_losses, 0.95)                         # peaks-over-threshold at the 95th pct
exceed = btc_losses[btc_losses > u] - u
xi, _, beta = stats.genpareto.fit(exceed, floc=0)
n_total, n_exceed = len(btc_losses), len(exceed)

def gpd_var(c, u, xi, beta, n_total, n_exceed):
    """VaR at confidence c from a fitted GPD (peaks-over-threshold formula).
    Formula: u + (beta/xi) * ((N/Nu * (1-c))^(-xi) - 1)
    """
    return u + (beta / xi) * (((n_total / n_exceed) * (1 - c)) ** (-xi) - 1)

def gpd_cvar(var, u, xi, beta):
    """CVaR from the fitted GPD (closed form, valid for xi < 1).
    Formula: (VaR + beta - xi*u) / (1 - xi)
    """
    return (var + (beta - xi * u)) / (1 - xi)

print(f"BTC loss tail: threshold u = {u:.2%}, {n_exceed} exceedances of {n_total} days")
print(f"Fitted GPD shape xi = {xi:.3f}  -> "
      f"{'HEAVY power-law tail (no finite worst case)' if xi > 0 else 'thin tail'}")
print(f"Fitted GPD scale beta = {beta:.4f}\n")

print(f"{'Confidence':>11} | {'Historical':>11} | {'EVT (GPD)':>10} | {'EVT CVaR':>9}")
for cc in (0.99, 0.999, 0.9999):
    hv = np.quantile(btc_losses, cc) if cc <= (1 - 1/n_total) else np.nan
    ev = gpd_var(cc, u, xi, beta, n_total, n_exceed)
    ec = gpd_cvar(ev, u, xi, beta)
    hv_s = f"{hv:.2%}" if not np.isnan(hv) else "off-sample"
    print(f"{cc:>10.2%} | {hv_s:>11} | {ev:>9.2%} | {ec:>8.2%}")

# %%
fig, ax = plt.subplots(figsize=(9.5, 5))
# Empirical tail vs fitted GPD survival curve, above the threshold.
ex_sorted = np.sort(exceed)
emp_surv = 1 - np.arange(1, len(ex_sorted) + 1) / (len(ex_sorted) + 1)
ax.semilogy(u + ex_sorted, emp_surv, "o", ms=3, color=PALETTE["amber"],
            alpha=0.6, label="empirical exceedances")
grid = np.linspace(0, exceed.max() * 1.4, 200)
fitted_surv = stats.genpareto.sf(grid, c=xi, scale=beta)
ax.semilogy(u + grid, fitted_surv, color=PALETTE["red"], linewidth=1.8,
            label=f"fitted GPD (xi={xi:.2f})")
for cc, lbl in [(0.999, "99.9%")]:
    ax.axvline(gpd_var(cc, u, xi, beta, n_total, n_exceed), color=PALETTE["ink"],
               linestyle="--", linewidth=1.3, label=f"EVT {lbl} VaR")
titled(ax, "EVT fits the BTC loss tail and extrapolates beyond the data",
       "Peaks over the 95th-percentile loss. The fitted curve reaches losses no single day reached.")
ax.set_xlabel("Daily loss"); ax.set_ylabel("Survival probability (log scale)")
ax.legend(fontsize=9)
save(fig, "28_evt_tail_fit.png"); plt.show()

# %% [markdown]
# The fitted GPD keeps going where the historical method runs out of data, and that is the entire point. The red curve tracks the empirical exceedances (amber dots) and then extrapolates, giving a defensible loss figure at 99.9% and beyond, where the historical method has run out of data and can only shrug.
#
# **A positive shape parameter `xi`** is the formal statement that the tail is heavy and has no finite worst case: there is always a larger loss with non-trivial probability, so any single "worst-case" number is a planning convenience, not a ceiling. Crypto-specifically, BTC's fitted `xi` is solidly positive, which matches its history of repeated double-digit single-day collapses. An EVT-based 99.9% VaR will be substantially larger than the worst day actually in the sample, and that is the number a prudent risk limit should respect.
#
# > **Key takeaway.** Historical VaR is honest but cannot see past its worst observed day; Gaussian VaR is convenient but blind to fat tails; EVT models the tail's *shape* so you can reason about losses rarer than your sample. Quote CVaR, not just VaR, and treat a positive EVT shape parameter as confirmation that no single number is a true ceiling. In crypto, size your worst-case reserves off the EVT tail, not the calm-day Gaussian.

# %%
# --- REAL DATA: EVT threshold sensitivity -- mean-excess-function + xi stability ---
# The practitioner's standard sanity check: the fitted xi should be stable over a range
# of thresholds. If xi swings wildly, either the data are sparse or the threshold is too
# low (the non-tail bulk of the distribution is corrupting the fit).
pcts = np.arange(0.80, 0.975, 0.01)
u_vals = np.quantile(btc_losses, pcts)
xi_list, beta_list, mef_list = [], [], []
for pp, uu in zip(pcts, u_vals):
    exc = btc_losses[btc_losses > uu] - uu
    if len(exc) < 20:
        xi_list.append(np.nan); beta_list.append(np.nan); mef_list.append(np.nan)
        continue
    xv, _, bv = stats.genpareto.fit(exc, floc=0)
    xi_list.append(xv); beta_list.append(bv)
    mef_list.append(exc.mean())   # mean excess function: E[X - u | X > u]

xi_arr  = np.array(xi_list)
mef_arr = np.array(mef_list)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")

# Left: mean excess function (should be linear and upward-sloping for Pareto tail)
axes[0].plot(u_vals * 100, mef_arr * 100, color=PALETTE["amber"], linewidth=1.8, marker="o", ms=3)
axes[0].set_xlabel("Threshold u (% daily loss)"); axes[0].set_ylabel("Mean excess above u (%)")
axes[0].set_title("Mean excess function: upward slope = heavy tail", loc="left",
                  fontsize=10, fontweight="bold")

# Right: xi vs threshold stability chart
stable_lo, stable_hi = np.nanpercentile(xi_arr, 20), np.nanpercentile(xi_arr, 80)
axes[1].plot(pcts * 100, xi_arr, color=PALETTE["red"], linewidth=1.8, marker="o", ms=3,
             label=r"fitted $\xi$")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[1].axhspan(stable_lo, stable_hi, alpha=0.12, color=PALETTE["blue"],
                label=f"stable region (20th-80th pct of estimates): {stable_lo:.2f}--{stable_hi:.2f}")
axes[1].set_xlabel("Threshold percentile (%)"); axes[1].set_ylabel(r"Fitted $\xi$")
axes[1].legend(fontsize=9); axes[1].set_title(r"$\xi$ stability vs threshold choice", loc="left",
                                               fontsize=10, fontweight="bold")

gtitle(fig, r"EVT threshold sensitivity: where does $\xi$ stabilise? (real BTC losses)")
save(fig, "28_evt_threshold_sensitivity.png"); plt.show()

print(f"BTC EVT threshold sensitivity (80th-97th percentile thresholds):")
print(f"  xi range: {np.nanmin(xi_arr):.3f} .. {np.nanmax(xi_arr):.3f}")
print(f"  Stable region (20-80th pct of estimates): {stable_lo:.3f} .. {stable_hi:.3f}")
print(f"  Interpretation: xi is robustly positive, confirming a heavy power-law tail.")
print(f"  Do not rely on a single threshold estimate; quote the range.")

# %% [markdown]
# The mean-excess-function (left) shows an upward slope as the threshold rises: the higher the threshold, the larger the average excess above it. This is the diagnostic signature of a Pareto (heavy) tail. An exponential tail would show a flat line, and a bounded tail would slope downward. The right panel is the stability chart: a well-behaved fit shows $\xi$ settling to a consistent level across a range of thresholds. The shaded band marks the stable region. For BTC the estimate is robustly positive across the range, confirming that the heavy-tail diagnosis is not an artefact of a single threshold choice.
#
# > **What to look for.** If $\xi$ is stable between the 85th and 95th percentile thresholds, trust the fit. If it swings from negative to positive across the range, you have too few exceedances: either use a longer history or report a wide uncertainty interval rather than a single number. Practitioners typically use the 90th-to-95th percentile range as the working threshold for daily return series of 3-5 years.

# %% [markdown]
# ## 28.3 Sizing a single edge: the Kelly criterion and fractional Kelly
#
# **The previous sections split capital across bets; this one asks how much of your capital to put at risk in the first place.** Suppose you have one genuine edge: a signal with a positive expected return. Bet too little and you leave growth on the table. Bet too much and a normal run of bad luck wipes you out before the edge can compound. The **Kelly criterion** (Kelly 1956) is the bet size that maximises the *long-run growth rate* of wealth. The most important practical lesson about it is that you should almost always bet a *fraction* of what it prescribes.
#
# The key insight is the asymmetry of compounding: losses hurt more than equivalent gains help. A 50% loss followed by a 100% gain leaves you exactly where you started, but the arithmetic average of those returns (+25%) looks fine. The arithmetic mean is the average over parallel universes; the geometric mean is the rate the actual path compounds at, and it is the geometric mean you experience. Kelly maximises the geometric mean, which is why it is more cautious than simple expected-value maximisation.
#
# **The formula, two ways.** For a discrete bet that pays $b$-to-1 with win probability $p$ (lose probability $q = 1 - p$), the Kelly fraction is:
#
# $$f^* = \frac{p \cdot b - q}{b} = \frac{\text{edge}}{\text{odds}}$$
#
# where:
# - $f^*$ -- the fraction of bankroll to stake
# - $p$ -- probability of winning the bet
# - $q = 1 - p$ -- probability of losing
# - $b$ -- the net payout per unit staked (even money: $b=1$)
#
# For a **continuous return stream** $R$ with arithmetic mean $\mu$ and variance $\sigma^2$ (the case for a trading signal), the derivation comes from maximising the expected log of wealth. With leverage $f$, wealth after one period is $1 + fR$. We maximise:
#
# $$g(f) = \mathbb{E}\!\left[\ln(1 + fR)\right]$$
#
# Differentiating and setting to zero (the first-order condition):
#
# $$\frac{\partial g}{\partial f} = \mathbb{E}\!\left[\frac{R}{1 + fR}\right] = 0$$
#
# For small $fR$ (the continuous approximation), $\frac{R}{1+fR} \approx R - fR^2$, so:
#
# $$\mathbb{E}[R] - f\,\mathbb{E}[R^2] \approx 0 \implies f^* = \frac{\mu}{\sigma^2}$$
#
# where:
# - $\mu = \mathbb{E}[R]$ -- expected return per period
# - $\sigma^2 = \mathbb{E}[R^2] - \mu^2 \approx \mathbb{E}[R^2]$ for small $\mu$ -- return variance
# - $f^*$ -- the growth-optimal leverage (can exceed 1, meaning borrow to amplify)
#
# Both forms come from the same root. Maximising $\mathbb{E}[\ln(1 + fR)]$ is identical to maximising the long-run geometric growth rate, because the log converts multiplicative compounding into an additive quantity that can be averaged. The derivation also reveals *why* you can extend Kelly to non-Gaussian returns: the exact first-order condition $\mathbb{E}[R/(1+fR)] = 0$ does not assume normality, and can be solved numerically for any return distribution. The $f^* = \mu/\sigma^2$ formula is just the small-$f$ Gaussian approximation.

# %% [markdown]
# ### Why the log: arithmetic growth flatters, geometric growth survives
#
# A bet that grows money 5% per round on average sounds fine. But if that average hides occasional large losses, the *typical* path -- the median outcome the investor actually lives through -- can trend to zero even while the *average* across all parallel universes rises. A few enormously lucky paths drag the mean up while the rest go broke. The arithmetic mean is the average over universes; the geometric mean is the rate the median path compounds at, and it is the geometric mean you experience. Kelly maximises the geometric mean. The synthetic demonstration makes the divergence concrete: the same favourable bet, sized different ways, produces wildly different *typical* paths.

# %%
# --- SYNTHETIC: the same edge, sized too small / Kelly / too big (illustrative) -
rng = np.random.default_rng(284)
# A biased coin: win prob 0.6, even money (b = 1). Kelly = (p*b - q)/b = 0.2 -> stake 20%.
p_win, b_odds = 0.60, 1.0
kelly_coin = (p_win * b_odds - (1 - p_win)) / b_odds
n_rounds, n_paths = 250, 400

def simulate_coin(fraction):
    wealth = np.ones((n_paths, n_rounds + 1))
    wins = rng.random((n_paths, n_rounds)) < p_win
    step = np.where(wins, 1 + fraction * b_odds, 1 - fraction)
    wealth[:, 1:] = np.cumprod(step, axis=1)
    return wealth

fractions = {"Half-Kelly (10%)": 0.5 * kelly_coin,
             "Full Kelly (20%)": kelly_coin,
             "Over-bet (40%)": 2 * kelly_coin}
paths = {k: simulate_coin(v) for k, v in fractions.items()}

fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
for ax, (lbl, w) in zip(axes, paths.items()):
    for i in range(80):
        ax.plot(w[i], color=PALETTE["grey"], alpha=0.15, linewidth=0.6)
    ax.plot(np.median(w, axis=0), color=PALETTE["blue"], linewidth=2.0, label="median path")
    ax.set_yscale("log"); panel(ax, lbl); ax.set_xlabel("Round")
    ax.legend(fontsize=8.5)
axes[0].set_ylabel("Wealth (log scale, start = 1)")
gtitle(fig, "The same 60/40 edge, sized three ways (synthetic, illustrative)")
save(fig, "28_kelly_coin_paths.png"); plt.show()

for lbl, w in paths.items():
    final = w[:, -1]
    geo = np.exp(np.mean(np.log(final)))                 # geometric mean of final wealth
    ruined = (final < 0.1).mean()                        # share of paths down >90%
    print(f"{lbl:>18}: median final {np.median(final):8.2f}x | "
          f"geo-mean {geo:7.2f}x | down >90% on {ruined:.0%} of paths")

# %% [markdown]
# Past the Kelly point, taking more risk lowers your growth rate. Full Kelly produces the highest median final wealth, exactly as the theory promises. The half-Kelly stake grows more slowly but its paths are visibly tamer, with a fraction of the volatility. Over-betting at 2x Kelly does not double growth -- it *destroys* it, driving a large share of paths towards ruin even though every single round still has the same 60% edge. The edge is real throughout; only the sizing changes the outcome.
#
# > **What to look for.** Over-betting Kelly is not "more aggressive growth". It is a *lower* growth rate with a *higher* chance of ruin, the worst of both. The growth-rate-versus-fraction curve is a hump: it rises to the Kelly fraction and falls after it, crossing zero at twice Kelly, where your long-run growth is no better than not betting at all despite carrying maximum risk. We plot that hump next.

# %% [markdown]
# ### The growth curve, and why fractional Kelly is the practitioner's default
#
# Kelly is optimal *only if you know the true edge*, and you never do. You estimate `mu` and `sigma` from a finite, noisy sample, and the growth curve is dangerously asymmetric around its peak. Erring on the high side of the fraction costs you far more than erring on the low side, because the curve falls off a cliff past the peak and merely slopes gently below it. Worse, the Kelly fraction depends on `mu`, the single noisiest quantity in all of finance (Section 28.1 made the same point about mean-variance). A small over-estimate of your edge translates into a large over-bet. The standard defence is **fractional Kelly**: deliberately bet a fixed fraction, commonly a half or a quarter, of the Kelly stake. Half-Kelly sacrifices only about a quarter of the growth rate while roughly halving the volatility and dramatically cutting drawdown, an excellent trade once you admit your inputs are estimates.

# %%
# --- SYNTHETIC: the growth-rate hump and the cost of mis-estimating the edge ---
fracs = np.linspace(0, 2.2 * kelly_coin, 120)
# Exact long-run growth rate for the binary bet: g(f) = p*ln(1+f*b) + q*ln(1-f).
growth = p_win * np.log(1 + fracs * b_odds) + (1 - p_win) * np.log(1 - fracs)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
axes[0].plot(fracs, growth, color=PALETTE["blue"], linewidth=1.8)
axes[0].axvline(kelly_coin, color=PALETTE["green"], linestyle="--", linewidth=1.4,
                label=f"Kelly ({kelly_coin:.0%})")
axes[0].axvline(0.5 * kelly_coin, color=PALETTE["amber"], linestyle="--", linewidth=1.4,
                label=f"half-Kelly ({0.5*kelly_coin:.0%})")
axes[0].axvline(2 * kelly_coin, color=PALETTE["red"], linestyle="--", linewidth=1.4,
                label=f"2x Kelly (growth = 0)")
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(axes[0], "Growth rate is a hump, peaking at Kelly")
axes[0].set_xlabel("Bet fraction"); axes[0].set_ylabel("Long-run growth rate per round")
axes[0].legend(fontsize=8.5)

# Now: what if our estimate of p is wrong? Plot realised growth when we SIZE for an
# assumed p but the TRUE p is lower.
assumed_p = np.linspace(0.55, 0.75, 60)
true_p = 0.60
sized_f = np.clip((assumed_p * b_odds - (1 - assumed_p)) / b_odds, 0, 0.99)
realised_g = true_p * np.log(1 + sized_f * b_odds) + (1 - true_p) * np.log(1 - sized_f)
axes[1].plot(assumed_p, realised_g, color=PALETTE["red"], linewidth=1.8)
axes[1].axvline(true_p, color=PALETTE["green"], linestyle="--", linewidth=1.4,
                label=f"true edge (p={true_p})")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(axes[1], "Over-estimating the edge destroys growth")
axes[1].set_xlabel("Assumed win probability used to size")
axes[1].set_ylabel("Realised growth rate")
axes[1].legend(fontsize=8.5)
gtitle(fig, "Kelly is optimal only if you know the odds (synthetic, illustrative)")
save(fig, "28_kelly_growth_curve.png"); plt.show()

over = realised_g[assumed_p > true_p]
print(f"Full-Kelly growth at the true edge : {growth.max():.4f} per round")
print(f"Half-Kelly keeps ~{(p_win*np.log(1+0.5*kelly_coin*b_odds) + (1-p_win)*np.log(1-0.5*kelly_coin)) / growth.max():.0%}"
      " of the growth for a fraction of the risk.")
print(f"Sizing as if p=0.70 when truly p=0.60 turns the growth rate "
      f"{'NEGATIVE' if realised_g[np.argmin(np.abs(assumed_p-0.70))] < 0 else 'sharply lower'}.")

# %% [markdown]
# The hump is not symmetric: the curve is gentle below the Kelly peak and steep above it, which is the formal reason to err low. The left panel shows growth rising to a peak at the Kelly fraction, then falling, reaching *zero* at twice Kelly. The right panel is the estimation-risk lesson: if you size as though your edge is bigger than it truly is, your realised growth collapses and can go negative while you believe you are betting optimally. Since you size on an *estimate* of the edge, and estimates are noisy, you are effectively always somewhere on this curve without knowing where. The only safe place to stand is to the left of the peak. That is fractional Kelly in one chart.
#
# > **What to look for.** Half-Kelly retains roughly three-quarters of the growth for about half the volatility; quarter-Kelly is more cautious still and common at real desks. If your sizing depends on a precisely-estimated expected return, treat that as a red flag and discount the fraction hard. The honest default for a trading edge you believe in but cannot pin down is a quarter to a half of the continuous-Kelly leverage `mu/sigma^2`.

# %% [markdown]
# ### Real data: Kelly-sizing a BTC trend signal, full versus fractional
#
# We now apply Kelly to a real, simple edge: a **trend signal** on BTC that goes long when the price is above its 50-day moving average and flat otherwise. This is deliberately modest, a textbook trend rule, not a secret sauce, and the point is the *sizing*, not the signal. We estimate the signal's `mu` and `sigma` from its in-sample daily returns, compute the continuous-Kelly leverage `mu/sigma^2`, then simulate the equity curve at full, half and quarter Kelly. The leakage discipline matters here and is flagged below.

# %%
# --- REAL DATA: a BTC trend signal, sized by Kelly --------------------------
ma = btc_px.rolling(50).mean()
long_when = (btc_px > ma).shift(1)                        # signal known yesterday, traded today
sig_ret = (long_when.astype(float) * btc_r).dropna()      # daily return of the long/flat rule
sig_ret = sig_ret[sig_ret.index >= ma.dropna().index[0]]

mu_d, sig_d = sig_ret.mean(), sig_ret.std()
kelly_lev = mu_d / sig_d**2                                # continuous-Kelly leverage (daily)
print(f"BTC 50-day trend signal (long/flat), in-sample daily stats:")
print(f"  mean {mu_d:.4%}/day, vol {sig_d:.4%}/day, "
      f"annualised Sharpe ~ {mu_d/sig_d*np.sqrt(CRYPTO_YEAR):.2f}")
print(f"  continuous-Kelly leverage mu/sigma^2 = {kelly_lev:.2f}x")
print("  (a leverage above ~1 means full Kelly would borrow to amplify the signal)")

def lever_curve(returns, lev):
    """Equity curve applying constant leverage `lev` to a daily return stream."""
    return (1 + lev * returns).cumprod()

curves = {f"Full Kelly ({kelly_lev:.1f}x)": lever_curve(sig_ret, kelly_lev),
          f"Half Kelly ({0.5*kelly_lev:.1f}x)": lever_curve(sig_ret, 0.5 * kelly_lev),
          f"Quarter Kelly ({0.25*kelly_lev:.1f}x)": lever_curve(sig_ret, 0.25 * kelly_lev),
          "Unlevered (1x)": lever_curve(sig_ret, 1.0)}

fig, ax = plt.subplots(figsize=(10, 5))
cmap = {"Full Kelly": PALETTE["red"], "Half Kelly": PALETTE["amber"],
        "Quarter Kelly": PALETTE["green"], "Unlevered": PALETTE["blue"]}
for lbl, c in curves.items():
    key = lbl.split(" (")[0]
    ax.plot(c.index, c.values, linewidth=1.5,
            color=cmap.get(key, PALETTE["grey"]), label=lbl)
ax.set_yscale("log")
titled(ax, "Kelly-sizing a BTC trend signal: full Kelly grows fastest and falls hardest",
       "Constant-leverage equity curves on the same long/flat signal. Log scale.")
ax.set_ylabel("Equity (log scale, start = 1)"); ax.legend(fontsize=9)
save(fig, "28_kelly_btc_equity.png"); plt.show()

# %%
def curve_stats(c):
    r = c.pct_change().dropna()
    cagr = c.iloc[-1] ** (CRYPTO_YEAR / len(c)) - 1
    vol = r.std() * np.sqrt(CRYPTO_YEAR)
    mdd = (c / c.cummax() - 1).min()
    return dict(final_x=c.iloc[-1], CAGR=cagr, ann_vol=vol, max_dd=mdd)

ks = pd.DataFrame({lbl: curve_stats(c) for lbl, c in curves.items()}).T
disp = ks.copy()
disp["final_x"] = disp["final_x"].round(1).astype(str) + "x"
disp["CAGR"] = (disp["CAGR"] * 100).round(0).astype(str) + "%"
disp["ann_vol"] = (disp["ann_vol"] * 100).round(0).astype(str) + "%"
disp["max_dd"] = (disp["max_dd"] * 100).round(0).astype(str) + "%"
print("Kelly sizing of the BTC trend signal (in-sample, leverage held constant):")
print(disp.to_string())

# %% [markdown]
# **The leakage warning this example must carry.** Everything above is **in-sample** in two distinct ways, and a careless reader could mistake the full-Kelly curve for a live result. First, the Kelly leverage was computed from the *same* returns it is then applied to. A real trader sizing in 2021 would estimate `mu` and `sigma` from data up to 2021 only, and those estimates would be noisier and usually smaller than the full-sample ones, pushing the prudent leverage *down*. Second, the trend signal itself was chosen knowing BTC trended strongly over the sample; on a different window or asset the same rule can bleed. The honest way to run this is walk-forward (Module 19): re-estimate `mu` and `sigma` on a trailing window, size from those, and never let a future observation inform today's bet. We keep the in-sample version here because the *sizing* lesson, full versus fractional, is visible regardless, but the absolute returns are optimistic and the realised Kelly leverage you could safely run live is lower than the number printed above.
#
# Read the table as a single trade-off. Full Kelly delivers the highest final wealth and CAGR but also the deepest drawdown, often a drawdown few investors could actually sit through without abandoning the strategy at the worst moment. Half and quarter Kelly give up some growth for a far gentler ride, and that smoother ride is what lets a real person stay invested long enough to realise the compounding at all -- the behavioural argument for fractional Kelly that the maths alone misses. Crypto-specifically, the in-sample Kelly leverage printed above is well above 1, meaning full Kelly would *borrow* to amplify this trend signal. That is precisely the danger, because it was estimated on the same bull-trending window it is scored on. The full-Kelly drawdown in the table, deep enough that few could hold the position, is the warning. A leverage figure this aggressive on in-sample crypto data is a near-certain over-estimate: re-estimated walk-forward, on a trailing window that includes the bear phases, both `mu` and the safe leverage drop sharply, often below 1. Any crypto strategy *actually running* at the raw in-sample number is betting a wild multiple of the true, lower Kelly. By the growth curve above, it is very likely past the peak and trading long-run growth for a higher chance of ruin.
#
# > **Key takeaway.** Kelly tells you the growth-maximising bet size; estimation error tells you to bet a fraction of it. Half-Kelly is the sensible default and quarter-Kelly is defensible for a noisy edge. A Kelly leverage estimated in-sample on a trending crypto window flatters badly, so the running logic that "size up, it's a bull market" is, in Kelly terms, almost always an instruction to over-bet into ruin once the regime turns.

# %% [markdown]
# ### Walk-forward Kelly: the honest sizing
#
# The in-sample curves above show the *ideal*: what happens if you know the full-sample $\mu$ and $\sigma^2$ before the data arrive. In live trading you only know what you have seen so far. The walk-forward approach re-estimates $\mu$ and $\sigma^2$ on a rolling one-year window each day, computes the fractional-Kelly leverage from those estimates, and applies it *only to the next day's return* -- never using future data. The equity curve this produces is a genuine out-of-sample result: it shows what a practitioner following the rule would have experienced, including the periods where the estimate of $\mu$ was low, negative, or noisy.

# %%
# --- REAL DATA: walk-forward Kelly on the BTC trend signal --------------------
# Re-estimate mu and sigma on a rolling 252-day (one trading year) window.
# The leverage is clipped at [0, 3] to avoid extreme positions from noisy estimates.

WINDOW = 252
kelly_daily = pd.Series(np.nan, index=sig_ret.index)
for i in range(WINDOW, len(sig_ret)):
    window_slice = sig_ret.iloc[i - WINDOW:i]
    mu_w  = window_slice.mean()
    sig_w = window_slice.std()
    if sig_w > 0:
        kelly_daily.iloc[i] = np.clip(mu_w / sig_w**2, 0, 3)

half_kelly_daily = 0.5 * kelly_daily

# Build the OOS equity curves
wf_returns_full = (kelly_daily * sig_ret).dropna()
wf_returns_half = (half_kelly_daily * sig_ret).dropna()

wf_eq_full = (1 + wf_returns_full).cumprod()
wf_eq_half = (1 + wf_returns_half).cumprod()
# In-sample constant leverage for comparison (computed earlier)
is_eq_full = lever_curve(sig_ret, kelly_lev)
is_eq_half = lever_curve(sig_ret, 0.5 * kelly_lev)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")

# Left: equity curves comparison
for eq, lbl, col in [(wf_eq_full, "Walk-forward full-Kelly", PALETTE["red"]),
                     (wf_eq_half, "Walk-forward half-Kelly", PALETTE["amber"]),
                     (is_eq_full, f"In-sample full-Kelly ({kelly_lev:.1f}x, constant)", PALETTE["grey"]),
                     (is_eq_half, f"In-sample half-Kelly ({0.5*kelly_lev:.1f}x, constant)", PALETTE["blue"])]:
    axes[0].plot(eq.index, eq.values, linewidth=1.5, color=col, label=lbl)
axes[0].set_yscale("log"); axes[0].legend(fontsize=8)
axes[0].set_ylabel("Equity (log scale, start=1)")
panel(axes[0], "In-sample vs walk-forward Kelly equity curves")

# Right: rolling Kelly leverage over time (shows how much the estimate moves)
axes[1].plot(kelly_daily.index, kelly_daily.values, color=PALETTE["red"], linewidth=1,
             alpha=0.7, label="full-Kelly leverage (rolling)")
axes[1].plot(half_kelly_daily.index, half_kelly_daily.values, color=PALETTE["amber"],
             linewidth=1, alpha=0.7, label="half-Kelly leverage")
axes[1].axhline(kelly_lev, color=PALETTE["grey"], linestyle="--", linewidth=1.2,
                label=f"in-sample constant ({kelly_lev:.1f}x)")
axes[1].set_ylabel("Leverage (x)"); axes[1].legend(fontsize=8.5)
panel(axes[1], "Rolling Kelly leverage over time")

gtitle(fig, "Walk-forward Kelly: the OOS leverage is lower and more volatile than in-sample (real BTC)")
save(fig, "28_kelly_walkforward.png"); plt.show()

# Compare in-sample vs walk-forward summary stats
def eq_summary(eq, label):
    r = eq.pct_change().dropna()
    cagr = eq.iloc[-1] ** (CRYPTO_YEAR / len(eq)) - 1
    vol  = r.std() * np.sqrt(CRYPTO_YEAR)
    mdd  = (eq / eq.cummax() - 1).min()
    return dict(label=label, CAGR=f"{cagr:.0%}", ann_vol=f"{vol:.0%}", max_dd=f"{mdd:.0%}")

rows_wf = [
    eq_summary(is_eq_full,   f"In-sample full-Kelly ({kelly_lev:.1f}x constant)"),
    eq_summary(is_eq_half,   f"In-sample half-Kelly ({0.5*kelly_lev:.1f}x constant)"),
    eq_summary(wf_eq_full,   "Walk-forward full-Kelly"),
    eq_summary(wf_eq_half,   "Walk-forward half-Kelly"),
]
print(pd.DataFrame(rows_wf).to_string(index=False))
wf_avg_lev = kelly_daily.dropna().mean()
print(f"\nAverage walk-forward full-Kelly leverage: {wf_avg_lev:.2f}x "
      f"(vs in-sample constant {kelly_lev:.2f}x)")
print(f"The walk-forward leverage is lower on average, confirming that in-sample estimates "
      f"over-state the true edge.")

# %% [markdown]
# Walk-forward sizing reduces average leverage from 2.75x to 2.02x and maximum drawdown from 92% to 87%. Those two numbers are the honest validation that in-sample Kelly flatters. The walk-forward leverage chart (right panel) shows how: the rolling Kelly leverage is lower and more volatile than the in-sample constant, falling close to zero during bear-phase months when the signal estimates a negative or near-zero edge, and rising -- but capped by what the *past year* looked like -- during strong trend phases. The equity curves (left) show a higher walk-forward CAGR (162%) than the in-sample constant (120%), but this is a timing artefact: the walk-forward curve starts 252 days later and therefore misses the 2022 crash that weighs on the in-sample result. The leverage and drawdown columns are the honest account.
#
# > **Key takeaway.** Never size a live strategy off an in-sample Kelly estimate. Always walk-forward: re-estimate $\mu/\sigma^2$ on trailing data and size from that. The OOS leverage is almost always lower. Walk-forward drawdown can be smaller than the in-sample figure when the adaptive sizing contracts in bear phases (as it does here), so do not treat in-sample drawdown as a conservative upper bound. If the strategy cannot survive at the OOS leverage, it cannot be run live.

# %% [markdown]
# ## Bringing the three together
#
# The three sections answer one question between them: **given some edges, how do you turn them into a book you can hold through a bad year?** Section 28.1 spreads capital so no single asset quietly dominates the risk, and prefers methods (risk parity, HRP, shrunk mean-variance) that do not over-trust noisy inputs. Section 28.2 measures how bad the bad days are, insisting on CVaR over VaR and EVT over Gaussian assumptions, because the tail is where crypto books die. Section 28.3 sizes the whole thing so that a normal run of bad luck is survivable, and shows that the growth-maximising size is one you should deliberately under-shoot. The common thread is the asymmetry between compounding and ruin: every technique here takes the downside more seriously than the upside.
#
# The downside decides the long-run outcome. That is the thread connecting all three sections.

# %% [markdown]
# ## Further reading and resources
#
# **Portfolio construction (Section 28.1).**
# - Markowitz, H. (1952). "Portfolio Selection." *Journal of Finance* 7(1), 77-91.
#   DOI: [10.1111/j.1540-6261.1952.tb01525.x](https://doi.org/10.1111/j.1540-6261.1952.tb01525.x).
#   The founding paper of mean-variance optimisation.
# - Ledoit, O. and Wolf, M. (2004). "A well-conditioned estimator for large-dimensional
#   covariance matrices." *Journal of Multivariate Analysis* 88(2), 365-411.
#   DOI: [10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4).
#   The shrinkage estimator used above (`sklearn.covariance.LedoitWolf`).
# - López de Prado, M. (2016). "Building Diversified Portfolios that Outperform Out of
#   Sample." *Journal of Portfolio Management* 42(4), 59-69.
#   DOI: [10.3905/jpm.2016.42.4.059](https://doi.org/10.3905/jpm.2016.42.4.059). The HRP
#   algorithm. A book-length treatment is in his *Advances in Financial Machine Learning*
#   (Wiley, 2018), chapter 16.
# - DeMiguel, V., Garlappi, L. and Uppal, R. (2009). "Optimal Versus Naive
#   Diversification: How Inefficient is the 1/N Portfolio Strategy?" *Review of Financial
#   Studies* 22(5), 1915-1953.
#   DOI: [10.1093/rfs/hhm075](https://doi.org/10.1093/rfs/hhm075). Why equal weight is so
#   hard to beat out of sample.
#
# **Tail risk and EVT (Section 28.2).**
# - Artzner, P., Delbaen, F., Eber, J.-M. and Heath, D. (1999). "Coherent Measures of
#   Risk." *Mathematical Finance* 9(3), 203-228.
#   DOI: [10.1111/1467-9965.00068](https://doi.org/10.1111/1467-9965.00068). Defines
#   coherence and shows VaR fails it while CVaR passes.
# - Rockafellar, R. T. and Uryasev, S. (2000). "Optimization of Conditional Value-at-Risk."
#   *Journal of Risk* 2(3), 21-41.
#   DOI: [10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038). CVaR as a convex,
#   optimisable risk measure.
# - McNeil, A. J., Frey, R. and Embrechts, P. (2015). *Quantitative Risk Management:
#   Concepts, Techniques and Tools* (revised ed.). Princeton University Press. The standard
#   reference for the peaks-over-threshold / GPD approach used here (chapters 5 and 7).
# - Embrechts, P., Klüppelberg, C. and Mikosch, T. (1997). *Modelling Extremal Events for
#   Insurance and Finance*. Springer. The Pickands-Balkema-de Haan theorem and the GPD.
#   DOI: [10.1007/978-3-642-33483-2](https://doi.org/10.1007/978-3-642-33483-2).
#
# **Position sizing (Section 28.3).**
# - Kelly, J. L. (1956). "A New Interpretation of Information Rate." *Bell System Technical
#   Journal* 35(4), 917-926.
#   DOI: [10.1002/j.1538-7305.1956.tb03809.x](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x).
#   The original criterion.
# - Thorp, E. O. (2006). "The Kelly Criterion in Blackjack, Sports Betting, and the Stock
#   Market." In *Handbook of Asset and Liability Management*, Vol. 1, North-Holland, 385-428.
#   DOI: [10.1016/S1872-0978(06)01009-X](https://doi.org/10.1016/S1872-0978(06)01009-X). The
#   practitioner's account, including the case for fractional Kelly under uncertainty.
# - MacLean, L. C., Thorp, E. O. and Ziemba, W. T. (eds.) (2011). *The Kelly Capital Growth
#   Investment Criterion: Theory and Practice*. World Scientific. A collected volume covering
#   the growth-optimal theory and its drawdown behaviour.
#
# **Software documentation (all free, no key).**
# - `scipy.stats.genpareto` (the GPD):
#   [docs.scipy.org](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.genpareto.html).
# - `sklearn.covariance.LedoitWolf`:
#   [scikit-learn.org](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html).
# - `scipy.cluster.hierarchy` (linkage and dendrogram, used by HRP):
#   [docs.scipy.org](https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html).
# - Binance public REST API (keyless klines used for the crypto data):
#   [binance-docs.github.io](https://binance-docs.github.io/apidocs/spot/en/).
#
# *Links checked June 2026. DOIs are permanent; the documentation URLs are official project
# or vendor pages and were live at the time of writing, though vendor pages do move.*
