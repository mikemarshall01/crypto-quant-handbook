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
# # Module 27: Feature and factor research
#
# **A signal is cheap to invent and expensive to trust.** Anyone can write down a feature, regress it on returns, and find a positive number. The craft of feature and factor research is the discipline that stands between "I found a positive number" and "I will risk capital on this". That discipline has four parts: estimate relationships without letting noise pose as structure; score a factor honestly across the whole cross-section; know when a signal works and when it is dormant; and count how many ideas you tried before you kept one. This module tours that discipline on free data, run end-to-end offline.
#
# Every section follows the same rhythm as the rest of the handbook:
#
# 1. **A concrete, non-financial illustration first**, so the idea is clear before any markets enter.
# 2. **A synthetic demonstration** on small hand-built data, labelled *illustrative*, where we know the answer by construction and can say what you should see.
# 3. **The same technique on real free data**, across more than one asset class, with a note on what changed.
# 4. **Interpretation**: the general meaning first, then the asset-specific read.
#
# Short **Key takeaway** callouts mark the lines worth remembering. **What to look for** callouts name the figures, values and thresholds that matter, with a sense of what good, bad and borderline look like.
#
# **What we will cover**
#
# 1. Covariance denoising and Marchenko-Pastur (27.1)
# 2. The cross-sectional factor tearsheet: IC, ICIR, quantiles, monotonicity, decay (27.2)
# 3. Meta-labelling: a second model that decides whether to act on the first (27.3)
# 4. Regime-conditional deployment: an HMM gate on a signal (27.4)
# 5. Bias-variance-noise decomposition: why a noise floor caps every model (27.5)
# 6. BH-FDR feature screening: counting the false discoveries from a wide scan (27.6)
# 7. Automated feature generation with honest deflation (27.7)
#
# A **Further reading and resources** section at the end collects the canonical papers, books and documentation behind every technique used here.
#
# > **Data:** Free, keyless sources cached under `data/`. Crypto: a 29-token Binance daily universe (closes, perp funding, dollar volume) and BTC hourly klines. Equities: 30 US large caps and 11 sector ETFs (yfinance/Stooq). Small committed fixture Parquet files make the notebook run offline; if a fixture is missing the loader rebuilds it, and a synthetic fallback guarantees the notebook always executes.
# > Nothing here is investment advice. Signals that survive this notebook are candidates for further research, not production positions.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

sys.path.append(str(Path.cwd().parent))           # so we can import src/
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA = Path.cwd().parent / "data"; DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name, bbox_inches="tight"); return fig

# Panel helpers for multi-panel grids. House rule: the title+subtitle stack (titled)
# is for full-width single charts; small subplots get ONE short title each, with any
# shared context in the figure suptitle.
def panel(ax, title): ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
def gtitle(fig, t):   fig.suptitle(t, x=0.01, ha="left", fontsize=13, fontweight="bold")

# Try to import src.data for fixture rebuilds; the notebook still runs without network
# because the committed fixtures already exist and a synthetic fallback is provided.
try:
    from src.data import get_klines, get_closes
    HAVE_FETCH = True
except Exception:
    HAVE_FETCH = False

RNG_GLOBAL = np.random.default_rng(0)

# %% [markdown]
# **A shared vocabulary, defined once.** A few terms recur in every section, each naming a distinct failure mode or measurement. Pinning them down here lets the later sections move fast.
#
# - **Cross-section**: all the assets, looked at on the *same* date. A cross-sectional factor ranks assets against each other today; it does not forecast one asset through time. "Which coin is cheapest right now" is cross-sectional; "is Bitcoin going up next week" is time-series.
# - **Information coefficient (IC)**: the correlation between a factor's value today and the return that follows. It is the most-used scorecard for a cross-sectional factor, and section 27.2 is devoted to reading it honestly.
# - **Point-in-time / look-ahead bias / leakage**: a statistic a model uses at date *t* must be computable from data available at *t*, and no sooner. Three concrete failure modes leak the future into the past and inflate every score: normalising a feature with the full-sample mean; using a centred (non-causal) rolling window; and using a forward-return label whose horizon overlaps the feature window. This module flags each one where it appears.
# - **Deflation**: shrinking a performance number to account for how many ideas were tried before this one was kept. The more you search, the larger the haircut. Sections 27.6 and 27.7 make this quantitative.

# %% [markdown]
# ## 27.1 Covariance denoising and Marchenko-Pastur
#
# **A correlation matrix estimated from real data is mostly noise, and that noise has a precise, predictable shape.** Before any factor scoring, this section confronts the most basic estimated object in quantitative finance: the covariance matrix. The naive sample estimate is dangerously unreliable when you have many assets and not many more observations. This matters because almost everything downstream -- portfolio risk, factor neutralisation, whitening features -- leans on a covariance or correlation matrix.
#
# The governing intuition is observations per variable. Suppose thirty students sit a single ten-question quiz and you want to know which pairs "think alike". With only ten questions, two students who happened to make the same three guesses look correlated, purely by luck. Give the same class a thousand-question exam and the accidental agreements wash out; only the real study-buddy relationships remain. Many observations per variable is trustworthy; few observations per variable is mostly mirage. In our notation the variable count is `N` (assets) and the observation count is `T` (time periods), and the governing ratio is `q = N / T`.
#
# **Why even independent assets look correlated in a short sample.** Take two series that share no true relationship. Their pairwise sample correlation has mean zero but standard deviation $1/\sqrt{T}$. So with only 50 observations the typical spurious correlation is $\pm 0.14$; with 200 it is $\pm 0.07$; and only at 1,000 does it shrink below $\pm 0.03$. With 29 assets and 749 daily returns, any pair of truly unrelated tokens can easily show a sample correlation of $\pm 0.04$ to $\pm 0.07$ purely by chance, and the optimiser will treat those phantom hedges as real. The next chart makes this visible: it plots the apparent correlation between two unrelated series as a function of sample size.

# %%
# --- CONCEPT CHART: spurious correlations shrink with sample size (illustrative) ---
# This chart shows WHY we need covariance cleaning, before any formula.
# Two independent series can look highly correlated when T is small.
rng_cov = np.random.default_rng(999)
T_sizes = [50, 200, 1000]
n_pairs = 2000
fig_sc, axes_sc = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained", sharey=True)
for ax, T in zip(axes_sc, T_sizes):
    corrs = [np.corrcoef(rng_cov.standard_normal(T), rng_cov.standard_normal(T))[0, 1]
             for _ in range(n_pairs)]
    ax.hist(corrs, bins=50, density=True, color=PALETTE["blue"], alpha=0.65,
            edgecolor="white")
    ax.axvline(0, color=PALETTE["ink"], linewidth=1.0)
    theoretical_sd = 1.0 / np.sqrt(T)
    ax.axvline(+theoretical_sd, color=PALETTE["red"], linestyle="--", linewidth=1.0,
               label=f"$\\pm 1/\\sqrt{{T}}$ = {theoretical_sd:.2f}")
    ax.axvline(-theoretical_sd, color=PALETTE["red"], linestyle="--", linewidth=1.0)
    ax.set_xlabel("Sample correlation"); ax.legend(fontsize=8)
    panel(ax, f"T = {T} obs")
axes_sc[0].set_ylabel("Density")
gtitle(fig_sc, "Two independent series: spurious correlation fades only with large T (illustrative)")
save(fig_sc, "27_spurious_corr_vs_T.png"); plt.show()
print("Spurious correlation (independent pairs): std shrinks as 1/sqrt(T).")
print("  T=50 -> std ~{:.3f}   T=200 -> std ~{:.3f}   T=1000 -> std ~{:.3f}".format(
    1/np.sqrt(50), 1/np.sqrt(200), 1/np.sqrt(1000)))

# %% [markdown]
# Each panel shows the distribution of sample correlation between two series that share zero true relationship. At $T = 50$ the distribution is wide, routinely producing correlations of $\pm 0.2$ or more. At $T = 1{,}000$ it has collapsed to a narrow spike around zero. The red dashed lines mark $\pm 1/\sqrt{T}$, the theoretical standard deviation of a spurious sample correlation, and they bracket the bulk of the distribution precisely.
#
# This is the disease the Marchenko-Pastur law diagnoses formally.
#
# **The mathematics names the mirage exactly.** Suppose the $N$ variables were *truly* independent, with no relationships at all. You might hope the eigenvalues of the $N \times N$ sample correlation matrix would all equal one. They do not. They spread into a band whose edges the **Marchenko-Pastur (MP) law** gives exactly.
#
# With ratio $q = N / T$ and unit variance $\sigma^2 = 1$, the pure-noise eigenvalues lie between:
#
# $$
# \lambda_{\pm} = \sigma^2 \left(1 \pm \sqrt{q}\right)^2
# $$
#
# where each symbol means:
# - $\lambda_+$ -- the upper edge; any eigenvalue above this carries genuine signal.
# - $\lambda_-$ -- the lower edge; below this there are no eigenvalues at all.
# - $\sigma^2$ -- the variance of a single variable (1.0 when working with a correlation matrix).
# - $q = N/T$ -- the concentration ratio: assets divided by observations. It sets how wide the noise band is. As $T \to \infty$ with $N$ fixed, $q \to 0$ and the band collapses to the single point $\lambda = 1$, as expected from a perfect estimate.
#
# The MP probability density of a noise eigenvalue $\lambda \in [\lambda_-, \lambda_+]$ is:
#
# $$
# p(\lambda) = \frac{\sqrt{(\lambda_+ - \lambda)(\lambda - \lambda_-)}}{2\pi\, q\, \sigma^2\, \lambda}
# $$
#
# Any eigenvalue *inside* $[\lambda_-, \lambda_+]$ is statistically indistinguishable from noise; only eigenvalues poking out *above* $\lambda_+$ carry genuine signal. Denoising therefore means: keep the signal eigenvalues, and replace the bulk of noise eigenvalues with their average so they stop distorting the matrix.
#
# We see this first on a matrix built from pure noise (so we know every eigenvalue is a mirage), then on a matrix with planted structure (so we can watch the real eigenvalues poke through the MP band), and finally on a real 29-asset crypto universe.

# %%
# --- SYNTHETIC: pure-noise eigenvalues fill the MP band (illustrative) --------
def mp_density(lam, q, sigma2=1.0):
    """Marchenko-Pastur probability density at eigenvalue lam, ratio q, variance sigma2."""
    lam_minus = sigma2 * (1 - np.sqrt(q)) ** 2
    lam_plus  = sigma2 * (1 + np.sqrt(q)) ** 2
    out = np.zeros_like(lam, dtype=float)
    inside = (lam > lam_minus) & (lam < lam_plus)
    out[inside] = np.sqrt((lam_plus - lam[inside]) * (lam[inside] - lam_minus)) / (
        2 * np.pi * q * sigma2 * lam[inside])
    return out, lam_minus, lam_plus

rng = np.random.default_rng(1)
N_syn, T_syn = 100, 400                 # 100 variables, 400 observations -> q = 0.25
q_syn = N_syn / T_syn
X_noise = rng.standard_normal((T_syn, N_syn))     # pure independent noise
C_noise = np.corrcoef(X_noise, rowvar=False)
eig_noise = np.linalg.eigvalsh(C_noise)

grid = np.linspace(eig_noise.min() * 0.9, eig_noise.max() * 1.1, 400)
dens, lam_minus, lam_plus = mp_density(grid, q_syn)

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(eig_noise, bins=40, density=True, color=PALETTE["grey"], alpha=0.6,
        edgecolor="white", label="empirical eigenvalues (pure noise)")
ax.plot(grid, dens, color=PALETTE["red"], linewidth=2.0, label="Marchenko-Pastur law")
ax.axvline(lam_plus, color=PALETTE["blue"], linestyle="--", linewidth=1.2,
           label=f"noise edge $\\lambda_+$ = {lam_plus:.2f}")
titled(ax, "Pure-noise eigenvalues land exactly where the MP law predicts",
       f"{N_syn} independent variables, {T_syn} observations, q = N/T = {q_syn:.2f}. "
       "Nothing real here, yet the eigenvalues spread.")
ax.set_xlabel("Eigenvalue"); ax.set_ylabel("Density"); ax.legend()
save(fig, "27_mp_noise.png"); plt.show()

print(f"q = N/T = {q_syn:.2f};  MP band = [{lam_minus:.3f}, {lam_plus:.3f}]")
print(f"Largest pure-noise eigenvalue: {eig_noise.max():.3f}  "
      f"(would be 1.000 if T were infinite)")
print(f"Share of eigenvalues inside the noise band: "
      f"{np.mean((eig_noise > lam_minus) & (eig_noise < lam_plus)) * 100:.0f}%")

# %% [markdown]
# The variables share nothing at all, yet their sample eigenvalues fan out across the whole MP band, and the theoretical red curve traces the histogram closely. The largest pure-noise eigenvalue sits well above one. Had you naively treated any eigenvalue above one as "a real common factor", you would have invented a dozen factors out of thin air. The lesson: the band `[lambda_minus, lambda_plus]` is the noise floor for eigenvalues, and only what pokes above `lambda_plus` deserves to be called signal.
#
# **Now plant one real factor and one real cluster**, so we can watch genuine structure separate from the noise bulk. We add a market factor that loads on every variable, plus a block of ten variables that move together (a sector). Both should produce eigenvalues that escape the band; everything else should stay inside it.

# %%
# --- SYNTHETIC: planted structure pokes above the noise band (illustrative) ---
rng = np.random.default_rng(2)
N2, T2 = 80, 320
q2 = N2 / T2
market = rng.standard_normal((T2, 1))                       # one common driver
loadings = rng.uniform(0.3, 0.7, N2)                        # everything loads on it
block = rng.standard_normal((T2, 1))                        # a sector driver
block_load = np.zeros(N2); block_load[:10] = rng.uniform(0.5, 0.9, 10)
idio = rng.standard_normal((T2, N2))
X_struct = market * loadings + block * block_load + idio
C_struct = np.corrcoef(X_struct, rowvar=False)
eig_struct = np.sort(np.linalg.eigvalsh(C_struct))[::-1]
_, lm2, lp2 = mp_density(np.array([1.0]), q2)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
axes[0].plot(range(1, N2 + 1), eig_struct, marker="o", markersize=3,
             color=PALETTE["blue"], linewidth=1.0)
axes[0].axhline(lp2, color=PALETTE["red"], linestyle="--", linewidth=1.2,
                label=f"noise edge $\\lambda_+$ = {lp2:.2f}")
axes[0].set_yscale("log"); axes[0].legend()
axes[0].set_xlabel("Eigenvalue rank"); axes[0].set_ylabel("Eigenvalue (log)")
panel(axes[0], "Scree plot: two eigenvalues escape the band")
axes[1].hist(eig_struct, bins=40, density=True, color=PALETTE["grey"], alpha=0.6,
             edgecolor="white")
g2 = np.linspace(0.01, lp2 * 1.2, 300); d2, _, _ = mp_density(g2, q2)
axes[1].plot(g2, d2, color=PALETTE["red"], linewidth=2.0, label="MP noise law")
axes[1].axvline(lp2, color=PALETTE["blue"], linestyle="--", linewidth=1.2)
axes[1].set_xlim(0, lp2 * 1.6); axes[1].legend()
axes[1].set_xlabel("Eigenvalue"); axes[1].set_ylabel("Density")
panel(axes[1], "The noise bulk fits MP; signal sits to the right")
gtitle(fig, "One market factor + one sector, against the noise floor (synthetic, illustrative)")
save(fig, "27_mp_structure.png"); plt.show()

n_signal = int((eig_struct > lp2).sum())
print(f"Eigenvalues above the noise edge (real factors): {n_signal} "
      f"(we planted 2: a market factor and a sector)")
print(f"Top eigenvalues: {np.round(eig_struct[:4], 2)}")

# %% [markdown]
# The scree plot shows two values above the red noise edge, with everything else sinking into the MP bulk. The histogram shows the bulk hugging the theoretical noise curve while the two signal eigenvalues sit far to the right. The count of above-band eigenvalues recovers the number of structures we planted. This is exactly the diagnostic we apply to real data: count how many eigenvalues escape the band, treat those as the genuine factors, and treat the rest as estimation noise to be cleaned.
#
# **The cleaning step itself.** Once we know which eigenvalues are noise, RMT (random-matrix-theory) denoising replaces them all with their common average -- keeping the trace (total variance) fixed -- then rebuilds the correlation matrix from the same eigenvectors. The signal eigenvalues are left untouched. The competing classical fix is **Ledoit-Wolf shrinkage**, which pulls the whole sample matrix a calibrated fraction of the way towards a simple target (a scaled identity), trading a little bias for a large cut in variance. Both aim at the same disease: a sample covariance that is wildly overconfident about relationships it cannot actually measure.

# %%
# --- REAL DATA: a 29-asset crypto universe (fixture-backed, offline-safe) -----
UNIV_FIX = DATA / "27_universe_closes.parquet"
def _fetch_universe():
    syms = ["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","XRPUSDT","ADAUSDT","DOGEUSDT",
            "AVAXUSDT","LINKUSDT","DOTUSDT","LTCUSDT","TRXUSDT","ATOMUSDT","UNIUSDT",
            "ETCUSDT","XLMUSDT","BCHUSDT","FILUSDT","VETUSDT","AAVEUSDT","ALGOUSDT",
            "EGLDUSDT","SANDUSDT","AXSUSDT","NEARUSDT","HBARUSDT","GRTUSDT","ICPUSDT",
            "MANAUSDT"]
    return get_closes(syms, interval="1d", start="2022-01-01")

if UNIV_FIX.exists():
    px = pd.read_parquet(UNIV_FIX)
elif HAVE_FETCH:
    px = _fetch_universe(); px.to_parquet(UNIV_FIX)
else:                                              # synthetic fallback: 29 fake tokens
    rng = np.random.default_rng(99)
    n_days = 900; n_assets = 29
    mkt = rng.standard_normal((n_days, 1)) * 0.04
    fake = mkt * rng.uniform(0.5, 1.3, n_assets) + rng.standard_normal((n_days, n_assets)) * 0.05
    px = pd.DataFrame(100 * np.exp(np.cumsum(fake, axis=0)),
                      index=pd.date_range("2022-01-01", periods=n_days, freq="D"),
                      columns=[f"T{i:02d}" for i in range(n_assets)])

rets = np.log(px).diff().dropna()
print(f"Crypto universe: {px.shape[1]} assets, {len(rets)} daily returns, "
      f"{px.index.min().date()} -> {px.index.max().date()}")

# %% [markdown]
# **The honest test of a covariance estimate is out-of-sample portfolio risk.** A covariance matrix is good if a portfolio it calls low-risk *is actually* low-risk on data the matrix never saw. The cleanest probe is the **global minimum-variance portfolio (GMV)**: the weights the matrix says minimise variance, `w proportional to Sigma_inverse * 1`. We estimate `Sigma` three ways on a training window (raw sample, Ledoit-Wolf, RMT-denoised), build the GMV portfolio from each, then measure the volatility each actually realises on the following out-of-sample window. The matrix that most overstated its own precision will show the worst gap between promised and realised risk.

# %%
# --- Three covariance estimators and an out-of-sample GMV race ----------------
from sklearn.covariance import LedoitWolf

def denoise_rmt(corr, q):
    """RMT-denoise a correlation matrix: average the sub-MP-edge (noise) eigenvalues."""
    vals, vecs = np.linalg.eigh(corr)
    lam_plus = (1 + np.sqrt(q)) ** 2
    is_noise = vals < lam_plus
    if is_noise.sum() > 0:
        vals = vals.copy()
        vals[is_noise] = vals[is_noise].mean()      # flatten the noise bulk
    clean = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(clean))                      # renormalise to unit diagonal
    clean = clean / np.outer(d, d)
    return clean

def gmv_weights(cov):
    """Global minimum-variance weights (long-short, sum to 1)."""
    inv = np.linalg.pinv(cov)
    w = inv @ np.ones(cov.shape[0])
    return w / w.sum()

def cov_from_corr(corr, stds):
    return corr * np.outer(stds, stds)

# Walk-forward: estimate on a window, realise vol on the next block. Point-in-time
# throughout: every estimate uses only data strictly before its test block.
TRAIN, TEST = 250, 60
records = []
idx = rets.index
start = 0
while start + TRAIN + TEST <= len(rets):
    tr = rets.iloc[start:start + TRAIN]
    te = rets.iloc[start + TRAIN:start + TRAIN + TEST]
    stds = tr.std().values
    corr_sample = np.corrcoef(tr.values, rowvar=False)
    q = tr.shape[1] / tr.shape[0]

    cov_raw = cov_from_corr(corr_sample, stds)
    cov_lw  = LedoitWolf().fit(tr.values).covariance_
    cov_dn  = cov_from_corr(denoise_rmt(corr_sample, q), stds)

    for name, cov in [("raw sample", cov_raw), ("Ledoit-Wolf", cov_lw),
                      ("RMT-denoised", cov_dn)]:
        w = gmv_weights(cov)
        promised = np.sqrt(w @ cov @ w) * np.sqrt(365)          # annualised, in-sample
        realised = (te.values @ w).std() * np.sqrt(365)         # annualised, OOS
        records.append({"estimator": name, "promised_vol": promised,
                        "realised_vol": realised})
    start += TEST

cov_race = pd.DataFrame(records)
summary = cov_race.groupby("estimator").agg(
    promised_vol=("promised_vol", "mean"),
    realised_vol=("realised_vol", "mean")).reindex(["raw sample", "Ledoit-Wolf", "RMT-denoised"])
summary["overconfidence_x"] = summary["realised_vol"] / summary["promised_vol"]
print("Out-of-sample GMV volatility race (annualised, averaged over folds):")
print(summary.round(3).to_string())

# %%
# --- CHART: promised vs realised OOS volatility by estimator ------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
est_names = list(summary.index)
xpos = np.arange(len(est_names)); w_bar = 0.38
axes[0].bar(xpos - w_bar/2, summary["promised_vol"], width=w_bar,
            color=PALETTE["grey"], label="promised (in-sample)")
axes[0].bar(xpos + w_bar/2, summary["realised_vol"], width=w_bar,
            color=PALETTE["blue"], label="realised (out-of-sample)")
axes[0].set_xticks(xpos); axes[0].set_xticklabels(est_names, fontsize=9)
axes[0].set_ylabel("Annualised volatility"); axes[0].legend(fontsize=9)
panel(axes[0], "Min-variance portfolio: promised vs realised risk")

axes[1].bar(xpos, summary["overconfidence_x"], color=PALETTE["amber"])
axes[1].axhline(1.0, color=PALETTE["red"], linestyle="--", linewidth=1.2,
                label="honest (realised = promised)")
axes[1].set_xticks(xpos); axes[1].set_xticklabels(est_names, fontsize=9)
axes[1].set_ylabel("Realised / promised"); axes[1].legend(fontsize=9)
panel(axes[1], "Overconfidence ratio (higher = matrix lied more)")
gtitle(fig, "A noisy covariance matrix promises a calm it cannot deliver (real crypto universe)")
save(fig, "27_cov_oos_vol.png"); plt.show()

# %% [markdown]
# **The raw sample covariance promises the lowest in-sample risk and delivers the highest out-of-sample risk.** Read the printed table alongside the bars. The minimum-variance optimiser pours weight into whichever asset pairs the noise happened to make look most hedged, and that hedge does not survive contact with new data (in this run RMT-denoised edges it slightly, for reasons explained below). Ledoit-Wolf (LW) shrinkage generally produces the best overconfidence ratio -- realised / promised closest to 1.0 -- because it corrects the *full* eigenvalue spectrum, not only the noise eigenvalues.
#
# **Why RMT denoising may not improve much over raw in this sample.** Our 29-asset crypto universe with roughly 749 daily returns gives $q = 29 / 749 \approx 0.04$, a very low concentration ratio. Plug it into the MP formula: $\lambda_+ = (1 + \sqrt{0.04})^2 = (1 + 0.2)^2 = 1.44$. When the true factor structure is only one or two shared components, almost all eigenvalues of a 29-asset matrix already sit below 1.44, so the noise bulk is thin. The RMT denoiser replaces only a small fraction of eigenvalues and so has limited room to help. Its overconfidence ratio may therefore be similar to or slightly worse than raw in any given walk-forward sample. This is not a failure of the technique; it is the expected outcome when $q \ll 1$ and the noise bulk is already narrow. On a wider universe (say 100 assets over 2 years, giving $q \approx 0.2$) the room for improvement is much larger, and RMT denoising is the more powerful tool. Note: the claim that $q \approx 0.1$--$0.15$ for this universe is *incorrect*; that range would require 75--112 assets at the same sample size.
#
# > **What to look for.** Plot the eigenvalue scree against $\lambda_+ = (1 + \sqrt{q})^2$ and count how many escape: that count is your defensible number of factors. An out-of-sample overconfidence ratio for the raw matrix above about 1.3 means the sample covariance is materially lying; a denoised or shrunk matrix should pull it back towards 1.0. If your $q = N/T$ exceeds about 0.5, treat the raw sample covariance as unusable for optimisation, not merely noisy. At very low $q$ (below about 0.05) the raw matrix is already nearly full-rank and Ledoit-Wolf shrinkage typically dominates RMT denoising.
#
# > **Key takeaway.** The sample covariance is the most trusted and least trustworthy object in the toolbox. The Marchenko-Pastur law tells you exactly how much of it is mirage, and the right antidote depends on $q$: for high $q$ (many assets, short history) use RMT denoising or shrinkage; for low $q$ (few assets, long history) Ledoit-Wolf shrinkage is usually enough. Denoising or shrinkage is not an optional polish. It is the difference between a portfolio whose risk you can state and one whose risk you only discover after the fact.

# %% [markdown]
# ## 27.2 The cross-sectional factor tearsheet
#
# **A factor is a recipe for ranking assets; its scorecard is whether the ranking predicts the return ordering that follows.** Section 27.1 cleaned the relationships *between* assets; this section scores a feature that ranks assets *against each other*. The output is a **tearsheet**: a standard battery of diagnostics that together say whether a cross-sectional factor is real, how strong it is, how quickly it decays, and whether its payoff is monotone in the ranking or driven by one freak bucket.
#
# A football scout ranks every player by a single trait -- say sprint speed -- then waits a season and ranks them again by goals scored. The question is not whether the fastest player scored the most (one freak season would dominate), but whether faster players *tend* to outscore slower ones, consistently, season after season. That rank-agreement, measured every season and judged for consistency, is the **information coefficient** and its stability. A scout who checks one season has measured luck; a scout who checks the agreement every season and finds it positive most of the time has found a signal.
#
# **What are we measuring, and why ranking?** On any single date, a factor assigns a value to each asset. We want to know whether the assets it ranked highest also earned the highest returns. The raw values are not the point: a single extreme return or outlier factor value would dominate any linear measure. What we want is rank agreement. The IC is the **Spearman rank correlation** between the factor ranking and the return ranking on that date. It lives in $[-1, +1]$: positive means high-factor assets tended to outperform, zero means no relationship, negative means the factor is backwards (still useful -- just flip the sign).
#
# **Why Spearman rank correlation, not Pearson?** Pearson measures the *linear* association between two variables and is heavily swayed by outliers: a single asset with an extreme factor value or a single large return can dominate it and make a useless factor look strong. Spearman works on the *ranks* rather than the raw values, so it is robust to outliers and assumes nothing about the factor-return relationship being linear. In cross-sectional factor research, factor values vary wildly (momentum can range from -50% to +200%) and return distributions are fat-tailed, so rank correlation is the standard precisely because of this robustness. Use Pearson only when you have carefully Winsorised or normalised every factor value and verified the relationship is linear; for a first evaluation, Spearman is always safer.
#
# **IC as a formula.** Let $f_i$ be the factor value of asset $i$ on date $t$, and $r_i$ the forward return that follows. The Spearman IC on date $t$ is:
#
# $$
# \mathrm{IC}_t = \mathrm{Corr}_\text{Spearman}\!\left(\mathrm{rank}(f_i),\,
# \mathrm{rank}(r_i)\right)
# $$
#
# where $\mathrm{rank}(\cdot)$ replaces each value with its ordinal position from 1 to $N$ across the cross-section, and the correlation is the standard Pearson correlation of those rank vectors:
#
# $$
# \mathrm{IC}_t = 1 - \frac{6 \sum_{i=1}^{N} d_i^2}{N(N^2 - 1)}, \quad d_i = \mathrm{rank}(f_i) - \mathrm{rank}(r_i)
# $$
#
# where each symbol means:
# - $N$ -- number of assets in the cross-section on date $t$.
# - $d_i$ -- the difference in ranks between the factor and the return for asset $i$.
# - A large $|d_i|$ for an asset means its factor rank disagreed with its return rank on that date -- a bad trade under this factor.
# - $\mathrm{IC}_t = +1$ means perfect rank agreement (top factor = top return for every asset); $\mathrm{IC}_t = -1$ means perfect reversal.
#
# Computed every day, the IC is a *time series*, and its headline statistics are:
#
# $$
# \mathrm{ICIR} = \frac{\bar{\mathrm{IC}}}{\sigma_{\mathrm{IC}}}
# $$
#
# where:
# - $\bar{\mathrm{IC}}$ -- the sample mean of the daily IC time series: average signal strength across all dates.
# - $\sigma_{\mathrm{IC}}$ -- the standard deviation of the daily IC time series: day-to-day variability of the signal.
# - $\mathrm{ICIR}$ -- the Information Coefficient Information Ratio, the cross-sectional cousin of a Sharpe ratio. It rewards a factor that is consistently positive over one that is occasionally very strong but often wrong. An annualised ICIR above 0.5 is generally considered usable.
#
# **The fundamental law of active management (Grinold).** The achievable portfolio Sharpe ratio scales as:
#
# $$
# \mathrm{SR} \approx \mathrm{IC} \times \sqrt{\mathrm{Breadth}}
# $$
#
# where:
# - $\mathrm{IC}$ -- the mean information coefficient of the factor.
# - $\mathrm{Breadth}$ -- the number of *independent* bets per year. For a cross-sectional strategy on $N = 29$ daily-rebalanced assets, $\mathrm{Breadth} \approx N = 29$ (if the assets move independently) or less if they are correlated.
# - This is an approximation; the exact derivation requires that the bets be independent and identically distributed.
#
# **A worked example for our 29-asset universe.** With $N = 29$ independent bets per day and daily rebalancing, the annualised Breadth is $29 \times 365 \approx 10{,}585$. A more honest estimate uses only the cross-section (one set of bets per day, not $N \times 365$) and gives $\mathrm{Breadth} \approx 29$. At $\mathrm{IC} = 0.02$ (a weak but real signal):
#
# $$
# \mathrm{SR} \approx 0.02 \times \sqrt{29} \approx 0.11
# $$
#
# At $\mathrm{IC} = 0.05$ (a strong signal):
#
# $$
# \mathrm{SR} \approx 0.05 \times \sqrt{29} \approx 0.27
# $$
#
# To reach $\mathrm{SR} = 0.5$ with only 29 assets, you need $\mathrm{IC} = 0.5 / \sqrt{29} \approx 0.093$ -- a demanding bar. Expanding to 100 assets relaxes it to $\mathrm{IC} \approx 0.05$. The law says: **a high-IC signal on few assets and a low-IC signal on many assets can produce the same Sharpe; adding assets is cheaper than improving the signal.**
#
# We build the tearsheet first on a synthetic factor with a *known* IC, so you can calibrate your eye, then on a real crypto funding-carry factor, then replicate cross-sectional momentum on US equities for the cross-asset comparison.

# %%
# --- CONCEPT CHART: what IC looks like geometrically on a single date ---------
# This chart builds the intuition for IC before we compute the time-series.
# Each panel is a cross-sectional scatter of factor rank vs forward-return rank
# on one hypothetical date. The Spearman IC is the correlation of these two rank
# vectors, annotated on the chart.
rng_ic = np.random.default_rng(77)
N_ic = 30
factor_rank = np.arange(1, N_ic + 1)   # asset ranks by factor (1=lowest, 30=highest)

def make_ret_rank(factor_rank, ic_target, rng):
    """Produce a return-rank vector whose Spearman corr with factor_rank ≈ ic_target."""
    n = len(factor_rank)
    noise = rng.standard_normal(n)
    signal = factor_rank + noise * np.sqrt((1 - ic_target**2) / ic_target**2) if abs(ic_target) > 0.01 else noise
    return stats.rankdata(signal)

fig_ic, axes_ic = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
scenarios = [
    ("IC ≈ +0.6: strong positive", 0.6, PALETTE["blue"]),
    ("IC ≈ 0.0: no signal", 0.0, PALETTE["grey"]),
    ("IC ≈ -0.5: negative / contrarian", -0.5, PALETTE["red"]),
]
for ax, (title, ic_t, colour) in zip(axes_ic, scenarios):
    ret_rank = make_ret_rank(factor_rank, ic_t, rng_ic)
    ic_actual = stats.spearmanr(factor_rank, ret_rank).correlation
    ax.scatter(factor_rank, ret_rank, color=colour, alpha=0.75, s=45, edgecolors="white",
               linewidths=0.4)
    # Add regression line through ranks to show the slope.
    m_fit = np.polyfit(factor_rank, ret_rank, 1)
    xline = np.array([1, N_ic])
    ax.plot(xline, np.polyval(m_fit, xline), color=colour, linewidth=1.6,
            linestyle="--", alpha=0.8)
    ax.set_xlabel("Factor rank (1=low, 30=high)")
    ax.set_ylabel("Return rank (1=worst, 30=best)")
    panel(ax, f"{title}\nSpearman IC = {ic_actual:.2f}")
gtitle(fig_ic, "IC geometry: one cross-section, one date (illustrative)")
save(fig_ic, "27_ic_concept_scatter.png"); plt.show()

# %% [markdown]
# Each dot is one asset on a single date; its x-position is its factor rank and its y-position is its return rank. When the IC is high and positive (left panel), the scatter climbs from bottom-left to top-right: the lowest-ranked assets (by factor) also earned the lowest returns, and the highest-ranked earned the highest. When the IC is zero (middle), the scatter is a shapeless cloud -- the factor rank tells you nothing about the return rank. When the IC is negative (right), the scatter tilts the other way: high-factor assets tended to *underperform*.
#
# In practice, even a good cross-sectional factor on real data produces a left-panel scatter but far noisier: many exceptions, and an IC of 0.02 or 0.05, not 0.6. The time-series of IC over hundreds of dates then averages out the noise to reveal whether the underlying tilt is real. This single-date scatter is the object the IC summarises.
#
# Next we show the Grinold fundamental-law tradeoff visually: how the achievable SR scales with IC for different universe sizes.

# %%
# --- CONCEPT CHART: Grinold fundamental law -- SR vs IC for different breadths ---
ic_grid = np.linspace(0.01, 0.15, 200)
fig_gl, ax_gl = plt.subplots(figsize=(9, 5))
for N_b, colour in [(10, PALETTE["grey"]), (29, PALETTE["blue"]),
                    (100, PALETTE["teal"]), (500, PALETTE["amber"])]:
    ax_gl.plot(ic_grid, ic_grid * np.sqrt(N_b), color=colour, linewidth=1.8,
               label=f"N = {N_b} assets  (sqrt(N) = {np.sqrt(N_b):.1f})")
ax_gl.axhline(0.5, color=PALETTE["red"], linestyle="--", linewidth=1.0,
              label="SR = 0.5 (usable strategy)")
ax_gl.axhline(1.0, color=PALETTE["red"], linestyle=":", linewidth=1.0,
              label="SR = 1.0 (strong strategy)")
ax_gl.set_xlabel("Mean IC"); ax_gl.set_ylabel("Approx. portfolio Sharpe ratio")
ax_gl.legend(fontsize=9)
titled(ax_gl, "Grinold fundamental law: $\\mathrm{SR} \\approx \\mathrm{IC} \\times \\sqrt{\\mathrm{Breadth}}$",
       "With 29 assets you need IC ≈ 0.09 to reach SR = 0.5; with 100 assets, IC ≈ 0.05 suffices.")
save(fig_gl, "27_grinold_law.png"); plt.show()
print("Grinold law key figures (SR = IC * sqrt(N)):")
for ic_val in [0.02, 0.05, 0.09, 0.12]:
    print(f"  IC = {ic_val:.2f}: SR with N=29 = {ic_val*np.sqrt(29):.2f},  "
          f"N=100 = {ic_val*np.sqrt(100):.2f},  N=500 = {ic_val*np.sqrt(500):.2f}")

# %% [markdown]
# **Key takeaway from the Grinold chart.** With 29 assets (our crypto universe), you need $\mathrm{IC} \approx 0.093$ to reach $\mathrm{SR} = 0.5$ -- a demanding bar for a daily-rebalanced factor. A humble $\mathrm{IC} = 0.02$ yields only $\mathrm{SR} \approx 0.11$ with 29 assets, but with 500 assets the same IC produces $\mathrm{SR} \approx 0.45$. The implication is stark: **adding assets is often cheaper than improving the IC**. This also explains why small cross-sections (10--30 tokens) demand very strong factors, while large-scale equity quant shops can profitably trade ICs below 0.01 by operating across thousands of stocks.

# %%
# --- Tearsheet toolkit (reused for synthetic, crypto and equities) ------------
def daily_ic(factor: pd.DataFrame, fwd_ret: pd.DataFrame) -> pd.Series:
    """Spearman rank IC per date between a factor panel and the forward-return panel."""
    common = factor.index.intersection(fwd_ret.index)
    out = {}
    for dt in common:
        f = factor.loc[dt]; r = fwd_ret.loc[dt]
        ok = f.notna() & r.notna()
        if ok.sum() >= 5:
            out[dt] = stats.spearmanr(f[ok], r[ok]).correlation
    return pd.Series(out).dropna()

def quantile_returns(factor: pd.DataFrame, fwd_ret: pd.DataFrame, n_q: int = 5) -> pd.Series:
    """Mean forward return in each factor quantile, pooled over all dates."""
    rows = []
    common = factor.index.intersection(fwd_ret.index)
    for dt in common:
        f = factor.loc[dt].dropna(); r = fwd_ret.loc[dt]
        if f.notna().sum() < n_q * 2:
            continue
        q = pd.qcut(f.rank(method="first"), n_q, labels=False, duplicates="drop")
        for asset, bucket in q.items():
            if asset in r and pd.notna(r[asset]):
                rows.append((int(bucket), r[asset]))
    df = pd.DataFrame(rows, columns=["bucket", "ret"])
    return df.groupby("bucket")["ret"].mean()

def ic_decay(factor: pd.DataFrame, ret_1d: pd.DataFrame, horizons) -> pd.Series:
    """Mean IC as a function of how many days ahead the return is measured."""
    out = {}
    for h in horizons:
        fwd = ret_1d.rolling(h).sum().shift(-h)        # cumulative h-day forward return
        out[h] = daily_ic(factor, fwd).mean()
    return pd.Series(out)

# %%
# --- SYNTHETIC: a factor with a planted IC (illustrative) ---------------------
rng = np.random.default_rng(11)
n_dates, n_assets = 600, 30
dates = pd.date_range("2022-01-01", periods=n_dates, freq="D")
cols = [f"A{i:02d}" for i in range(n_assets)]
true_factor = pd.DataFrame(rng.standard_normal((n_dates, n_assets)), index=dates, columns=cols)
# Forward return = a weak signal proportional to the factor, plus heavy noise.
SIGNAL = 0.15
noise = rng.standard_normal((n_dates, n_assets))
syn_fwd = pd.DataFrame(SIGNAL * true_factor.values + noise, index=dates, columns=cols)

ic_syn = daily_ic(true_factor, syn_fwd)
qret_syn = quantile_returns(true_factor, syn_fwd, n_q=5)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
axes[0].plot(ic_syn.index, ic_syn.values, color=PALETTE["blue"], linewidth=0.7, alpha=0.6)
axes[0].plot(ic_syn.index, ic_syn.rolling(30).mean(), color=PALETTE["red"], linewidth=1.6,
             label="30-day mean")
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[0].axhline(ic_syn.mean(), color=PALETTE["amber"], linestyle="--", linewidth=1.2,
                label=f"mean IC = {ic_syn.mean():.3f}")
axes[0].legend(fontsize=9); panel(axes[0], "Daily IC time series (planted positive signal)")
axes[1].bar(range(len(qret_syn)), qret_syn.values, color=PALETTE["teal"])
axes[1].set_xticks(range(len(qret_syn)))
axes[1].set_xticklabels([f"Q{i+1}" for i in range(len(qret_syn))])
axes[1].set_ylabel("Mean forward return")
panel(axes[1], "Quantile returns: should climb left to right")
gtitle(fig, "A factor we built to work (synthetic data, illustrative)")
save(fig, "27_tearsheet_synthetic.png"); plt.show()

print(f"Synthetic factor: mean IC = {ic_syn.mean():.3f}, "
      f"ICIR = {ic_syn.mean() / ic_syn.std():.3f}, "
      f"hit rate (IC>0) = {(ic_syn > 0).mean() * 100:.0f}%")

# %% [markdown]
# The daily IC bounces either side of zero, but its mean sits clearly positive, its 30-day average rarely dips negative for long, and the IC is positive on a comfortable majority of days. The quantile-return bars climb left to right: the bottom factor quintile (Q1) earns the least, the top quintile (Q5) the most, with the middle buckets ordered in between. That left-to-right climb is **monotonicity**, and it is what separates a real factor from one whose apparent edge comes from a single extreme bucket. We planted the signal, so all of this holds by construction; the point is to fix the shape of "what good looks like" before we score real data, where it will be far messier.
#
# **Now a real crypto factor: funding carry.** On a perpetual-futures exchange the **funding rate** is a periodic payment between longs and shorts that tethers the perp price to spot. When funding is strongly positive, longs pay shorts -- a crowded, expensive long, and historically a headwind for the spot price. The **carry factor** ranks tokens by recent funding and bets that high-funding tokens underperform. It is a genuine, well-documented cross-sectional signal, and we have funding for the same 29-token universe.

# %%
# --- REAL DATA: crypto funding-carry factor (fixture-backed) ------------------
FUND_FIX = DATA / "27_universe_funding.parquet"
if FUND_FIX.exists():
    funding = pd.read_parquet(FUND_FIX)
else:                                          # synthetic fallback aligned to px
    rng = np.random.default_rng(98)
    funding = pd.DataFrame(rng.standard_normal(px.shape) * 0.0005,
                           index=px.index, columns=px.columns)

# Align funding to the price universe and build forward returns.
common_cols = [c for c in px.columns if c in funding.columns]
fund = funding[common_cols].reindex(px.index)
ret_1d = np.log(px[common_cols]).diff()
fwd_ret_1d = ret_1d.shift(-1)                              # next-day return (point-in-time)

# Carry factor: 7-day average funding, sign flipped so HIGH factor = expected outperformer.
# (High funding historically precedes underperformance, so we negate.)
carry = -fund.rolling(7, min_periods=4).mean()

ic_carry = daily_ic(carry, fwd_ret_1d)
qret_carry = quantile_returns(carry, fwd_ret_1d, n_q=5)
decay_carry = ic_decay(carry, ret_1d, horizons=[1, 2, 3, 5, 8, 13, 21])

print(f"Crypto funding-carry factor over {len(ic_carry)} days:")
print(f"  mean IC   = {ic_carry.mean():.4f}")
print(f"  ICIR      = {ic_carry.mean() / ic_carry.std():.3f}  (annualised "
      f"{ic_carry.mean() / ic_carry.std() * np.sqrt(365):.2f})")
print(f"  hit rate  = {(ic_carry > 0).mean() * 100:.0f}% of days IC > 0")

# %%
# --- CHART: the full crypto carry tearsheet -----------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
# IC time series
axes[0, 0].plot(ic_carry.index, ic_carry.rolling(30).mean(), color=PALETTE["blue"],
                linewidth=1.4)
axes[0, 0].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[0, 0].axhline(ic_carry.mean(), color=PALETTE["amber"], linestyle="--", linewidth=1.1)
panel(axes[0, 0], f"30-day rolling IC (mean = {ic_carry.mean():.3f})")
# Cumulative IC: a steady climb is the consistency signal
axes[0, 1].plot(ic_carry.index, ic_carry.cumsum(), color=PALETTE["teal"], linewidth=1.4)
axes[0, 1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(axes[0, 1], "Cumulative IC (steady climb = consistent)")
# Quantile returns
axes[1, 0].bar(range(len(qret_carry)), qret_carry.values * 1e4, color=PALETTE["teal"])
axes[1, 0].set_xticks(range(len(qret_carry)))
axes[1, 0].set_xticklabels([f"Q{i+1}" for i in range(len(qret_carry))])
axes[1, 0].set_ylabel("Mean next-day return (bps)")
panel(axes[1, 0], "Quantile returns (Q1 low carry -> Q5 high)")
# IC decay
axes[1, 1].plot(decay_carry.index, decay_carry.values, marker="o", color=PALETTE["red"],
                linewidth=1.4)
axes[1, 1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[1, 1].set_xlabel("Forward horizon (days)"); axes[1, 1].set_ylabel("Mean IC")
panel(axes[1, 1], "IC decay (how fast the edge fades)")
gtitle(fig, "Crypto funding-carry factor tearsheet (real Binance universe)")
save(fig, "27_tearsheet_crypto.png"); plt.show()

# %% [markdown]
# **Read all four panels together -- none is sufficient alone.** A positive mean IC with a cumulative-IC line that climbs steadily (rather than jumping in one episode and going flat) is the consistency you want. Quantile bars that rise roughly monotonically confirm the IC is not an artefact of one bucket. The decay curve tells you the natural holding period: the horizon at which the IC has faded to noise is the horizon past which holding the position earns nothing.
#
# Crypto-specifically: funding carry is a real but modest factor, and its IC is small in absolute terms, which is normal. Single-name daily ICs above about 0.05 are strong, and anything above 0.1 on real data should prompt a leakage check rather than celebration. The carry edge also concentrates in the high-funding tail (the Q5 underperformance), so the monotonicity is usually imperfect. The decay tends to be fast because funding resets every few hours; this argues for a short holding period, consistent with the decay panel.

# %% [markdown]
# **The cross-asset comparison: cross-sectional momentum on US equities.** The classic cross-sectional factor in equities is **Jegadeesh-Titman (1993) momentum**: rank stocks by their trailing return (skipping the most recent few days to avoid short-term reversal) and buy the winners against the losers. We run the identical tearsheet machinery on 30 US large caps, so the same diagnostics speak across asset classes.

# %%
# --- REAL DATA: cross-sectional momentum on US large caps (fixture-backed) ----
EQ_FIX = DATA / "27_equity_largecaps.parquet"
if EQ_FIX.exists():
    eq_px = pd.read_parquet(EQ_FIX)
else:                                          # synthetic fallback: 30 fake stocks
    rng = np.random.default_rng(97)
    n_d = 1500
    eq_px = pd.DataFrame(100 * np.exp(np.cumsum(rng.standard_normal((n_d, 30)) * 0.012, axis=0)),
                         index=pd.date_range("2018-01-01", periods=n_d, freq="B"),
                         columns=[f"S{i:02d}" for i in range(30)])

eq_ret_1d = np.log(eq_px).diff()
# 12-1 momentum: trailing ~252-day return skipping the last ~21 days.
mom = np.log(eq_px).diff(231).shift(21)
eq_fwd_5d = eq_ret_1d.rolling(5).sum().shift(-5)           # 5-day forward (weekly horizon)

ic_mom = daily_ic(mom, eq_fwd_5d)
qret_mom = quantile_returns(mom, eq_fwd_5d, n_q=5)
print(f"Equity 12-1 momentum (weekly horizon) over {len(ic_mom)} dates:")
print(f"  mean IC = {ic_mom.mean():.4f}, ICIR = {ic_mom.mean()/ic_mom.std():.3f}, "
      f"hit rate = {(ic_mom > 0).mean()*100:.0f}%")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
axes[0].plot(ic_mom.index, ic_mom.cumsum(), color=PALETTE["blue"], linewidth=1.4)
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(axes[0], f"Cumulative IC (mean IC = {ic_mom.mean():.3f})")
axes[1].bar(range(len(qret_mom)), qret_mom.values * 100, color=PALETTE["teal"])
axes[1].set_xticks(range(len(qret_mom)))
axes[1].set_xticklabels([f"Q{i+1}" for i in range(len(qret_mom))])
axes[1].set_ylabel("Mean 5-day forward return (%)")
panel(axes[1], "Quantile returns (Q1 losers -> Q5 winners)")
gtitle(fig, "Cross-sectional momentum on 30 US large caps (real data)")
save(fig, "27_tearsheet_equity.png"); plt.show()

# %% [markdown]
# **The same tearsheet reads cleanly across asset classes; only the magnitude and speed differ.** Equity momentum on a small, liquid large-cap universe tends to produce a small mean IC with a relatively steady cumulative line over long horizons, while the crypto carry factor is faster and noisier. The *shape* of a healthy factor is the same in both worlds -- a positive mean IC, a steadily climbing cumulative IC, monotone quantiles, and a decay curve that defines the holding period -- but the *magnitude and speed* are asset-class specific. A factor that looks strong on one universe and absent on another is not necessarily wrong; it is telling you the economic mechanism (crowded-funding pressure in crypto, slow underreaction in equities) is asset-specific, which is itself a research finding.
#
# > **What to look for.** A real cross-sectional factor shows: a mean IC of the right sign and stable (single-name daily ICs of 0.02-0.05 are genuinely useful; above 0.1 on real data, suspect leakage); an **annualised ICIR above about 0.5** (usable) or above 1.0 (strong); a cumulative-IC line that climbs steadily rather than in one jump; roughly monotone quantile returns; and a decay curve that defines your holding period. Red flags: a high IC driven by one date, non-monotone quantiles where the edge is one freak bucket, and an IC that is large at horizon zero but collapses at horizon one (often same-bar leakage).
#
# > **Key takeaway.** The IC is the scorecard, but a single IC number is meaningless without the ICIR (consistency), the quantile monotonicity (is it the whole ranking or one bucket), and the decay (what horizon to trade). The tearsheet is the minimum honest evaluation of a cross-sectional factor.

# %% [markdown]
# ## 27.3 Meta-labelling: a second model that decides whether to act
#
# **Splitting a strategy into "which way" and "how sure" lets a second model veto the bad trades without touching the good ones.** Meta-labelling, introduced by Lopez de Prado, is a two-model design. The **primary model** decides side: long or short. A **secondary (meta) model** then predicts whether that specific primary signal is likely to be right, and is used only to size or to filter, never to flip the side. The division of labour is the whole idea: the primary model handles direction, where it may have a real but noisy edge; the meta-model handles conviction, learning the conditions under which the primary signal tends to fail.
#
# Think of a smoke alarm as a high-recall primary signal: it fires on every real fire, but also on toast, steam and a hot oven. You do not rewire the alarm to be less sensitive, because then it might miss a real fire. Instead a person walks into the kitchen and, in two seconds, decides whether *this* alarm is worth acting on -- evacuate, or just open a window. The person is the meta-model: they never start a fire the alarm did not detect (they cannot flip the side), they only decide whether to act on the alarm that already fired. The alarm keeps its recall; the person adds precision. A strategy works the same way: keep a sensitive primary signal, add a model that filters its false alarms.
#
# **Why this is easier than building a better primary signal.** Predicting direction is hard. But *given* that a simple rule has fired, predicting whether this particular firing will work is a narrower, often more learnable question, because the meta-model sees only the trades the primary rule actually took, and can condition on the market state at the moment of firing (volatility, trend, time of day). It raises precision (fewer false trades) at some cost to recall (it will veto a few good ones too), and the trade is usually worth it because the vetoed losers cost more than the vetoed winners earn.
#
# We demonstrate first on synthetic data where we *know* which firings are genuine, then on a real RSI-crossover rule applied to crypto and to equities.

# %%
# --- SYNTHETIC: a primary signal with learnable false positives (illustrative)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score

rng = np.random.default_rng(21)
n = 4000
# A "regime" feature: when calm (low vol), primary firings tend to be right; when
# stormy, they tend to be wrong. The meta-model should learn to trust calm firings.
vol_state = rng.uniform(0, 1, n)                          # 0 = calm, 1 = stormy
primary_fires = rng.random(n) < 0.5                       # the primary rule fires half the time
# True outcome of a firing: more likely correct when calm.
p_correct = 0.75 - 0.5 * vol_state
correct = (rng.random(n) < p_correct) & primary_fires
# Meta-features available at firing time: the vol state plus pure noise distractors.
meta_X = np.column_stack([vol_state, rng.standard_normal(n), rng.standard_normal(n)])

fire_idx = np.where(primary_fires)[0]
y = correct[fire_idx].astype(int)                          # label: did the firing pay off?
Xf = meta_X[fire_idx]
split = int(len(fire_idx) * 0.6)
clf = LogisticRegression().fit(Xf[:split], y[:split])
proba = clf.predict_proba(Xf[split:])[:, 1]
y_test = y[split:]

# Primary alone acts on every firing; meta-labelled acts only when proba > 0.5.
take = proba > 0.5
prec_primary = y_test.mean()                               # precision of acting on all
prec_meta = y_test[take].mean() if take.sum() else float("nan")
rec_meta = recall_score(y_test, take)
print("Synthetic meta-labelling:")
print(f"  Primary alone  : precision = {prec_primary:.3f} (acts on every firing)")
print(f"  Meta-filtered  : precision = {prec_meta:.3f}, recall = {rec_meta:.3f} "
      f"(acts on {take.mean()*100:.0f}% of firings)")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
axes[0].scatter(meta_X[fire_idx[split:], 0], y_test + rng.normal(0, 0.03, len(y_test)),
                s=8, alpha=0.25, color=PALETTE["grey"])
order = np.argsort(meta_X[fire_idx[split:], 0])
axes[0].plot(meta_X[fire_idx[split:], 0][order], proba[order], color=PALETTE["blue"],
             linewidth=2.0, label="meta-model P(correct)")
axes[0].axhline(0.5, color=PALETTE["red"], linestyle="--", linewidth=1.0, label="act threshold")
axes[0].set_xlabel("Vol state (0 calm -> 1 stormy)"); axes[0].set_ylabel("Outcome / P(correct)")
axes[0].legend(fontsize=9); panel(axes[0], "Meta-model learns to distrust stormy firings")
axes[1].bar([0, 1], [prec_primary, prec_meta], color=[PALETTE["grey"], PALETTE["blue"]])
axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["primary\nalone", "meta-\nfiltered"])
axes[1].set_ylabel("Precision (share of taken trades that win)")
panel(axes[1], "Meta-labelling lifts precision")
gtitle(fig, "Meta-labelling on a learnable primary signal (synthetic, illustrative)")
save(fig, "27_metalabel_synthetic.png"); plt.show()

# %% [markdown]
# The meta-model's predicted probability of a correct firing slopes down as the vol state rises: from the firings alone, it has learned that calm-state firings tend to pay and stormy ones tend not to, ignoring the two noise features we slipped in. Filtering to firings above the 0.5 threshold lifts precision above the primary's blanket precision, at the cost of acting on fewer firings (lower recall). We engineered a learnable regime, so the lift is clean here; on real data it is smaller and must be proven out-of-sample.
#
# **The real worked example: an RSI-crossover primary rule.** The **Relative Strength Index (RSI)** is a bounded momentum oscillator. A classic contrarian rule goes long when RSI crosses up through 30 (oversold) and short when it crosses down through 70 (overbought). It fires often and is right only sometimes -- an ideal primary signal. The meta-model is a logistic classifier trained, on a strict time-ordered split, to predict whether each firing closes profitably, using only features available at the moment the rule fires: the RSI level, recent volatility, recent trend and recent volume change.

# %%
# --- RSI helper and meta-labelling pipeline -----------------------------------
def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def rsi_crossover_events(close: pd.Series, low=30, high=70, period=14):
    """Return (event_index, side) for RSI crossovers. side: +1 long, -1 short."""
    r = rsi(close, period)
    cross_up = (r.shift(1) < low) & (r >= low)             # oversold -> long
    cross_dn = (r.shift(1) > high) & (r <= high)           # overbought -> short
    side = pd.Series(0, index=close.index)
    side[cross_up] = 1; side[cross_dn] = -1
    return side[side != 0], r

def meta_label_pipeline(close: pd.Series, hold=12, low=30, high=70, label="asset"):
    """Run the RSI primary rule, build a meta-model, return a results dict."""
    r = rsi(close, 14)
    ret = np.log(close).diff()
    vol = ret.rolling(24).std()
    trend = np.log(close).diff(24)
    vchg = close.pct_change(24)                            # proxy for activity change
    side, _ = rsi_crossover_events(close, low, high)

    rows = []
    for dt, s in side.items():
        loc = close.index.get_loc(dt)
        if loc + hold >= len(close):
            continue
        fwd = (np.log(close.iloc[loc + hold]) - np.log(close.iloc[loc])) * s   # signed P&L
        win = int(fwd > 0)
        rows.append({
            "dt": dt, "side": s, "win": win, "fwd": fwd,
            "rsi": r.iloc[loc], "vol": vol.iloc[loc],
            "trend": trend.iloc[loc], "vchg": vchg.iloc[loc],
        })
    ev = pd.DataFrame(rows).dropna().reset_index(drop=True)
    if len(ev) < 60:
        return None

    feats = ["rsi", "vol", "trend", "vchg"]
    split = int(len(ev) * 0.6)                             # strict time-ordered split
    Xtr, ytr = ev.loc[:split-1, feats], ev.loc[:split-1, "win"]
    Xte, yte = ev.loc[split:, feats], ev.loc[split:, "win"]
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)                         # fit on TRAIN only (no leakage)
    clf = LogisticRegression(max_iter=1000).fit(sc.transform(Xtr), ytr)
    proba = clf.predict_proba(sc.transform(Xte))[:, 1]
    take = proba > 0.5

    fwd_te = ev.loc[split:, "fwd"].values
    return {
        "label": label, "n_events": len(ev), "n_test": len(yte),
        "prec_primary": yte.mean(),
        "prec_meta": yte.values[take].mean() if take.sum() else float("nan"),
        "recall_meta": recall_score(yte, take),
        "take_rate": take.mean(),
        "pnl_primary": fwd_te.mean(),
        "pnl_meta": fwd_te[take].mean() if take.sum() else float("nan"),
        "sharpe_primary": fwd_te.mean() / (fwd_te.std() + 1e-12),
        "sharpe_meta": (fwd_te[take].mean() / (fwd_te[take].std() + 1e-12)) if take.sum() else float("nan"),
    }

# %%
# --- REAL DATA: meta-labelling on crypto (BTC hourly) and equities ------------
BTC_1H_FIX = DATA / "27_btc_1h.parquet"
if BTC_1H_FIX.exists():
    btc_1h = pd.read_parquet(BTC_1H_FIX)
    btc_close = btc_1h["close"]
elif HAVE_FETCH:
    btc_1h = get_klines("BTCUSDT", interval="1h", start="2024-06-01")
    btc_close = btc_1h["close"]
else:                                          # synthetic hourly fallback
    rng = np.random.default_rng(96)
    n_h = 12000
    btc_close = pd.Series(30000 * np.exp(np.cumsum(rng.standard_normal(n_h) * 0.006)),
                          index=pd.date_range("2024-06-01", periods=n_h, freq="h"))

res_btc = meta_label_pipeline(btc_close, hold=12, label="BTC hourly")
# Equities: SPY daily from the sector-ETF fixture, longer hold (daily bars).
SEC_FIX = DATA / "27_equity_sectors.parquet"
if SEC_FIX.exists():
    spy_close = pd.read_parquet(SEC_FIX)["SPY"]
else:
    spy_close = eq_px.iloc[:, 0].rename("SPY")
res_spy = meta_label_pipeline(spy_close, hold=5, label="SPY daily")

meta_tbl = pd.DataFrame([r for r in [res_btc, res_spy] if r is not None])
show_cols = ["label", "n_test", "prec_primary", "prec_meta", "recall_meta",
             "take_rate", "sharpe_primary", "sharpe_meta"]
print("Meta-labelling results (out-of-sample test segment):")
print(meta_tbl[show_cols].round(3).to_string(index=False))

# %%
# --- CHART: precision and Sharpe, primary vs meta-filtered --------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
labels = meta_tbl["label"].tolist()
xp = np.arange(len(labels)); wb = 0.38
axes[0].bar(xp - wb/2, meta_tbl["prec_primary"], width=wb, color=PALETTE["grey"],
            label="primary alone")
axes[0].bar(xp + wb/2, meta_tbl["prec_meta"], width=wb, color=PALETTE["blue"],
            label="meta-filtered")
axes[0].axhline(0.5, color=PALETTE["grey"], linestyle=":", linewidth=0.9)
axes[0].set_xticks(xp); axes[0].set_xticklabels(labels, fontsize=9)
axes[0].set_ylabel("Precision (win rate of taken trades)"); axes[0].legend(fontsize=9)
panel(axes[0], "Precision: meta-model filters false positives")
axes[1].bar(xp - wb/2, meta_tbl["sharpe_primary"], width=wb, color=PALETTE["grey"],
            label="primary alone")
axes[1].bar(xp + wb/2, meta_tbl["sharpe_meta"], width=wb, color=PALETTE["teal"],
            label="meta-filtered")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[1].set_xticks(xp); axes[1].set_xticklabels(labels, fontsize=9)
axes[1].set_ylabel("Per-trade Sharpe (OOS)"); axes[1].legend(fontsize=9)
panel(axes[1], "Risk-adjusted edge per trade")
gtitle(fig, "Meta-labelling: keep the side, filter the conviction (real data)")
save(fig, "27_metalabel_real.png"); plt.show()

# %% [markdown]
# **Meta-labelling raises precision or reveals a dead primary signal -- both are useful outcomes.** In the working case it improves per-trade risk-adjusted return at the cost of taking fewer trades (lower recall and a take-rate below 100%).
#
# It cannot manufacture an edge from a primary signal that has none. If the primary win rate is already near chance and uninformative, the meta-model has nothing learnable to filter and the lift will be marginal or absent. That is a feature, not a failure: it stops you deploying a dead primary signal.
#
# **On the BTC hourly result specifically:** check the printed table. If precision fell (meta < primary) and Sharpe worsened (meta < primary), the BTC meta-model actively made things *worse* in this sample. This is the honest outcome when the primary RSI rule has essentially zero edge on BTC hourly returns in this period: the primary precision is near 0.50 (random), so the meta-model is trying to separate "correct firings" from "incorrect firings" in a sample where there is no real pattern to separate. Whatever structure it finds is noise, and acting on that noise amplifies losses rather than filtering them. **A meta-model trained on a dead primary signal is a noise amplifier, not a precision filter.** The correct response is to conclude the primary signal has no edge in this market and period, and to discard the strategy -- not to tune the meta-model further.
#
# The result is genuinely out-of-sample: the meta-model is trained on the first 60% of firings in time order and evaluated on the rest, and the scaler is fitted on the training firings only. Crypto-specifically: an RSI contrarian rule on BTC hourly is a well-known marginal signal. It works in certain low-volatility ranging periods but tends to fail in trending regimes where momentum dominates, so a usable meta-model would need the regime state itself as a feature rather than just local RSI and volatility.
#
# > **What to look for.** A working meta-model lifts out-of-sample precision by a few percentage points and lifts per-trade Sharpe, while the take-rate drops (it is supposed to skip trades). Red flags: precision falls or per-trade Sharpe worsens (the primary has no edge and the meta-model is amplifying noise); the lift exists in-sample but vanishes out-of-sample (overfitting the meta-features); or a take-rate near 100% (the meta-model has learned nothing and is passing everything through). Never let the meta-model flip the side -- it only ever filters or sizes the side the primary chose.
#
# > **Key takeaway.** Meta-labelling decouples *direction* from *conviction*. Keep a high-recall primary signal, add a precision-raising filter, and judge the pair on out-of-sample precision and per-trade Sharpe, never on in-sample accuracy. When the meta-model makes things worse, the message is clear: the primary signal has no edge to filter.

# %% [markdown]
# ## 27.4 Regime-conditional deployment: an HMM gate
#
# **A signal can be genuinely predictive in one market state and pure noise in another, and the average over both hides it.** Section 27.2 measured a factor's IC unconditionally, pooled across all dates. This section asks a sharper question: is the edge concentrated in an identifiable regime? If a funding signal pays only when volatility is low, then the right strategy is not to trade it always at half strength, but to trade it fully when the regime is favourable and stand aside otherwise.
#
# A signal that pays in one state and is noise in another averages to mediocrity if you deploy it unconditionally. That average describes neither situation, and it tempts you to discard a factor that is excellent *in the right conditions*. The fix is a **regime gate**: identify the state, measure the signal's edge *within* each state, and deploy only where the edge is real.
#
# **Identifying the state without peeking: the Hidden Markov Model (HMM).** We do not observe "calm" or "stormy" directly; we infer it. A **Hidden Markov Model** posits a small number of hidden states, each with its own statistical signature (here, its own return volatility), and a transition matrix governing how the market moves between them. Fitted to a return series, it labels each day with the most probable state. We use a two-state Gaussian HMM on BTC returns, which reliably separates a low-volatility state from a high-volatility one. The discipline point: the state label on day *t* must use only information up to *t*, so we compute the gated IC point-in-time.
#
# As always, synthetic first, so we can confirm the conditional structure is recoverable when we know it exists.

# %%
# --- SYNTHETIC: a signal that works in one state only (illustrative) ----------
from hmmlearn.hmm import GaussianHMM

rng = np.random.default_rng(31)
n = 1800
# Build a hidden two-state sequence: state 0 calm, state 1 stormy.
trans = np.array([[0.97, 0.03], [0.05, 0.95]])
state = np.zeros(n, dtype=int)
for t in range(1, n):
    state[t] = rng.choice(2, p=trans[state[t-1]])
vols = np.where(state == 0, 0.01, 0.035)
mkt_ret = rng.normal(0, vols)
# A cross-sectional-style signal: predictive of next return ONLY in the calm state.
sig = rng.standard_normal(n)
edge = np.where(state == 0, 0.20, 0.0)
fwd = edge * sig + rng.standard_normal(n) * 1.0

# Fit a 2-state HMM to the (observed) returns alone; it must rediscover the states.
hmm = GaussianHMM(n_components=2, covariance_type="diag", n_iter=200, random_state=0)
hmm.fit(mkt_ret.reshape(-1, 1))
hidden = hmm.predict(mkt_ret.reshape(-1, 1))
# Order states by fitted volatility so "0" is always the calm one.
calm_state = int(np.argmin(hmm.covars_.ravel()))
is_calm = hidden == calm_state

ic_calm = stats.spearmanr(sig[is_calm], fwd[is_calm]).correlation
ic_storm = stats.spearmanr(sig[~is_calm], fwd[~is_calm]).correlation
ic_all = stats.spearmanr(sig, fwd).correlation
print("Synthetic regime-conditional signal:")
print(f"  IC unconditional      : {ic_all:.3f}")
print(f"  IC in calm state      : {ic_calm:.3f}  (we planted the edge here)")
print(f"  IC in stormy state    : {ic_storm:.3f}  (we planted no edge here)")

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
axes[0].plot(np.cumsum(mkt_ret), color=PALETTE["ink"], linewidth=0.9)
axes[0].fill_between(range(n), np.cumsum(mkt_ret).min(), np.cumsum(mkt_ret).max(),
                     where=~is_calm, color=PALETTE["red"], alpha=0.10, label="stormy (HMM)")
axes[0].legend(fontsize=9); panel(axes[0], "Cumulative return with HMM-inferred stormy shading")
axes[1].bar([0, 1, 2], [ic_all, ic_calm, ic_storm],
            color=[PALETTE["grey"], PALETTE["green"], PALETTE["red"]])
axes[1].set_xticks([0, 1, 2]); axes[1].set_xticklabels(["unconditional", "calm state", "stormy state"])
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8); axes[1].set_ylabel("Signal IC")
panel(axes[1], "The edge lives in one state; the average hides it")
gtitle(fig, "A signal that only works in the calm regime (synthetic, illustrative)")
save(fig, "27_hmm_synthetic.png"); plt.show()

# %% [markdown]
# The HMM, given only the return series, recovers the stormy stretches we built (the red shading lines up with the high-volatility episodes), and the conditional ICs separate cleanly: a clear positive IC in the calm state, an IC near zero in the stormy state, and an unconditional IC that is a muddy average of the two -- smaller than the calm-state edge and easy to ignore if you only looked at the storm. This is the exact pattern a regime gate is designed to exploit.
#
# **The HMM transition matrix.** The core object the code above fitted is the **transition matrix** $A$, a $K \times K$ matrix where $A_{ij}$ is the probability of moving from state $i$ to state $j$ in one step.
#
# For a 2-state HMM with states "calm" (0) and "stormy" (1):
#
# $$
# A = \begin{pmatrix} A_{00} & A_{01} \\ A_{10} & A_{11} \end{pmatrix}
# $$
#
# where:
# - $A_{00}$ -- probability of *staying* calm given the market is currently calm. A value close to 1.0 means calm states are **sticky**: once you enter a calm period, you tend to stay there for many consecutive days.
# - $A_{01} = 1 - A_{00}$ -- probability of transitioning from calm to stormy.
# - $A_{11}$ -- probability of *staying* stormy given the market is currently stormy.
# - $A_{10} = 1 - A_{11}$ -- probability of recovering from stormy to calm.
#
# A diagonal-heavy matrix means the regimes are persistent, which is what you observe in real markets: calm and volatile periods both tend to last weeks to months. This stickiness is what makes the HMM useful as a trading gate -- once identified, the regime tends to persist long enough to trade on.

# %%
# --- HMM transition matrix heatmap (synthetic model fitted above) ------------
# Re-order so that row/col 0 = calm, 1 = stormy.
tm = hmm.transmat_
tm_ordered = tm[np.ix_([calm_state, 1 - calm_state], [calm_state, 1 - calm_state])]
fig_tm, ax_tm = plt.subplots(figsize=(5, 4))
im = ax_tm.imshow(tm_ordered, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(2):
    for j in range(2):
        ax_tm.text(j, i, f"{tm_ordered[i,j]:.3f}", ha="center", va="center",
                   fontsize=14, color="white" if tm_ordered[i,j] > 0.5 else PALETTE["ink"])
ax_tm.set_xticks([0, 1]); ax_tm.set_yticks([0, 1])
ax_tm.set_xticklabels(["-> calm", "-> stormy"], fontsize=10)
ax_tm.set_yticklabels(["from calm", "from stormy"], fontsize=10)
plt.colorbar(im, ax=ax_tm, label="Transition probability")
titled(ax_tm, "HMM transition matrix (synthetic fitted model)",
       "High diagonal = sticky regimes: once calm, stays calm; once stormy, stays stormy.")
save(fig_tm, "27_hmm_transition_matrix.png"); plt.show()
print("Synthetic HMM transition matrix (rows: from-state, cols: to-state):")
print(f"  calm  -> calm  : {tm_ordered[0,0]:.3f}   (stays calm {tm_ordered[0,0]*100:.0f}% of steps)")
print(f"  calm  -> stormy: {tm_ordered[0,1]:.3f}   (breaks out {tm_ordered[0,1]*100:.0f}% of steps)")
print(f"  stormy-> calm  : {tm_ordered[1,0]:.3f}   (recovers   {tm_ordered[1,0]*100:.0f}% of steps)")
print(f"  stormy-> stormy: {tm_ordered[1,1]:.3f}   (stays stormy {tm_ordered[1,1]*100:.0f}% of steps)")
mean_calm_dur = 1.0 / max(tm_ordered[0, 1], 1e-6)
mean_storm_dur = 1.0 / max(tm_ordered[1, 0], 1e-6)
print(f"  => expected calm streak  : {mean_calm_dur:.0f} steps")
print(f"  => expected stormy streak: {mean_storm_dur:.0f} steps")

# %% [markdown]
# The diagonal entries are near 1.0 -- regimes are sticky. The calm state persists for many consecutive periods before transitioning to stormy, and vice versa. Read the expected streak lengths from the printed output: a regime gate is only useful if the state label persists long enough to enter, hold and exit a position. A transition matrix with near-zero diagonals (rapid switching) would mean the state flips every day and is effectively noise.
#
# **Now the real data: a crypto funding signal gated by a BTC-volatility HMM.**
#
# > **IMPORTANT LEAKAGE WARNING (read before the code below).** In the next code block we fit the HMM on the *full* BTC daily return series and use the resulting state labels to condition the IC. **This leaks future regime information**: the HMM has seen the entire history to estimate its parameters, so the state label on date $t$ is partly informed by data after $t$. For a research illustration this is acceptable -- we are asking "where does the edge live across regimes?", not "can I predict the regime in real time?" -- but in *production* you must use an **online Viterbi or filtering pass** that uses only data up to date $t$ to infer the state at $t$. The leakage overstates how cleanly the regimes separate. The note at the end of this section revisits this.

# %%
# --- REAL DATA: funding signal IC conditioned on BTC volatility regime --------
btc_ret_daily = np.log(px["BTC"]).diff().dropna()
hmm_btc = GaussianHMM(n_components=2, covariance_type="diag", n_iter=300, random_state=0)
hmm_btc.fit(btc_ret_daily.values.reshape(-1, 1))
state_btc = pd.Series(hmm_btc.predict(btc_ret_daily.values.reshape(-1, 1)),
                      index=btc_ret_daily.index)
calm = int(np.argmin(hmm_btc.covars_.ravel()))
regime = state_btc.map(lambda s: "calm" if s == calm else "stormy")

# Align regime to the carry IC dates.
ic_dates = ic_carry.index
reg_on_ic = regime.reindex(ic_dates).dropna()
ic_calm_real = ic_carry.reindex(reg_on_ic[reg_on_ic == "calm"].index).mean()
ic_storm_real = ic_carry.reindex(reg_on_ic[reg_on_ic == "stormy"].index).mean()
days_calm = (reg_on_ic == "calm").sum()
days_storm = (reg_on_ic == "stormy").sum()

calm_vol = np.sqrt(hmm_btc.covars_.ravel()[calm]) * np.sqrt(365)
storm_vol = np.sqrt(hmm_btc.covars_.ravel()[1 - calm]) * np.sqrt(365)
print("BTC volatility regimes (annualised state vols):")
print(f"  calm   ~ {calm_vol*100:.0f}% vol, {days_calm} days")
print(f"  stormy ~ {storm_vol*100:.0f}% vol, {days_storm} days")
print("Funding-carry IC by regime:")
print(f"  unconditional : {ic_carry.mean():.4f}")
print(f"  calm regime   : {ic_calm_real:.4f}")
print(f"  stormy regime : {ic_storm_real:.4f}")

# %%
# --- CHART: the volatility regimes and the gated IC ---------------------------
fig, axes = plt.subplots(2, 1, figsize=(13, 7), layout="constrained")
cum_btc = btc_ret_daily.cumsum()
axes[0].plot(cum_btc.index, cum_btc.values, color=PALETTE["ink"], linewidth=1.0,
             label="BTC cumulative log return")
stormy_mask = (regime.reindex(cum_btc.index) == "stormy").values
axes[0].fill_between(cum_btc.index, cum_btc.min(), cum_btc.max(),
                     where=stormy_mask, color=PALETTE["red"], alpha=0.12,
                     label="stormy regime (HMM)")
axes[0].legend(fontsize=9, loc="upper left")
panel(axes[0], "BTC return with HMM volatility-regime shading")
axes[1].bar([0, 1, 2], [ic_carry.mean(), ic_calm_real, ic_storm_real],
            color=[PALETTE["grey"], PALETTE["green"], PALETTE["red"]])
axes[1].set_xticks([0, 1, 2])
axes[1].set_xticklabels([f"unconditional\n(n={len(ic_carry)})",
                         f"calm\n(n={days_calm})", f"stormy\n(n={days_storm})"])
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
axes[1].set_ylabel("Mean funding-carry IC")
panel(axes[1], "Funding-carry IC by volatility regime")
gtitle(fig, "Regime-conditional deployment: where does the funding edge live? (real data)")
save(fig, "27_hmm_regime_ic.png"); plt.show()

# %% [markdown]
# **The funding edge concentrates in the stormy regime here, not the calm one -- read the data, not the prior.** Comparing the in-state ICs against the unconditional IC tells you whether the factor is a candidate for regime-gated deployment. If one state's IC is materially larger than the other, deploying only in the favourable state raises the realised edge and cuts exposure during the periods the signal does not work.
#
# In this sample the IC is higher in the *stormy* regime than in the calm regime -- the opposite of the motivating intuition. This inversion is not a bug; it is an honest empirical finding that needs an economic explanation. A plausible mechanism: in violent BTC drawdowns, perpetual-futures funding spikes sharply negative (shorts profit from longs paying a high rate), then mean-reverts as the move exhausts itself. A funding-carry factor that shorts high-funding tokens would be capturing this mean-reversion, which is *stronger* and *faster* during storms than during calm periods. In calm markets funding is low and moves slowly, so the carry signal is weaker. That is the economic reason the edge may concentrate in the stormy state here. **A learner reading only the setup would assume the edge lives in the calm state; the data say the opposite in this period. Always read the printed IC pair, not the prior.**
#
# The caution is sample size. Splitting the data into states halves your effective sample at best, and a single stormy stretch can dominate the stormy-state estimate, so an in-state IC built on a few dozen days is fragile. Report the day counts alongside the ICs, as the chart does.
#
# > **What to look for.** A factor worth regime-gating shows a clear gap between in-state ICs, ideally with one state near zero and the other carrying nearly all the edge, and enough days in the favourable state (a few hundred at daily frequency) for the estimate to be trustworthy. Red flags: the gap exists but the favourable state has very few days; the regime label needs future data to compute (a leakage trap -- the HMM here is fitted once on the full sample for illustration, but in production the state must be inferred online from data up to today); or the "regime" is really just a proxy for a calendar period that will not recur. Also flag when the empirical result contradicts the economic prior, as here -- that is a research finding, not an error.
#
# > **Key takeaway.** Unconditional IC can average a real edge down to invisibility. Always check whether a factor's edge is regime-dependent before discarding it, and before deploying it, gate it on a state you can identify in real time, not after the fact. The regime that *actually* holds the edge may surprise you; always read the data.

# %% [markdown]
# ## 27.5 Bias-variance-noise: why a noise floor caps every model
#
# **Some of the error in any forecast can never be removed by a better model, because the target is partly unpredictable.** Before reaching for a more powerful model to squeeze out more signal, it pays to know how much signal is even there. The expected prediction error of a model decomposes into three additive pieces. Only two are about the model; the third is a property of the world.
#
# Picture three archers shooting at a target on a gusty day. The first archer aims slightly off-centre every time but groups tightly: that consistent miss is **bias**, an error you could fix by re-aiming (a more flexible model). The second archer aims dead centre on average but sprays widely shot to shot: that scatter is **variance**, the model reacting to noise in its particular training sample, fixable with more data or more regularisation. The third source is the **wind itself**: even a perfect archer cannot place every arrow in the bullseye, because the gust moves the arrow after release. That irreducible scatter is **noise**, and no archer, no model, however good, can remove it. Total expected error is bias-squared plus variance plus noise, and the noise term is a floor beneath every model you will ever build.
#
# **The mathematical identity.** Let $y = f(x) + \varepsilon$ be the true data-generating process, where $f(x)$ is the true (unknown) conditional mean and $\varepsilon \sim (0, \sigma^2)$ is irreducible noise. Let $\hat{f}(x)$ be the model's prediction, which depends on which training sample it happened to see. Then the expected squared prediction error at a fixed point $x$ decomposes as:
#
# $$
# \mathbb{E}\!\left[(y - \hat{f}(x))^2\right]
# = \underbrace{\left[f(x) - \mathbb{E}\hat{f}(x)\right]^2}_{\text{Bias}^2}
# + \underbrace{\mathrm{Var}\!\left[\hat{f}(x)\right]}_{\text{Variance}}
# + \underbrace{\sigma^2}_{\text{Irreducible noise}}
# $$
#
# where each term means:
# - $\mathbb{E}[\cdot]$ -- expectation over all possible training samples.
# - $f(x)$ -- the true conditional mean: the best possible prediction at $x$.
# - $\mathbb{E}\hat{f}(x)$ -- the average prediction across many training samples: where the model aims on average.
# - $\text{Bias}^2 = [f(x) - \mathbb{E}\hat{f}(x)]^2$ -- how far the model's average prediction is from the truth. A rigid (underfitting) model has high bias: it consistently misses in the same direction.
# - $\text{Variance} = \mathrm{Var}[\hat{f}(x)]$ -- how much the model's prediction varies across different training samples. A flexible (overfitting) model has high variance: it chases the noise in each particular sample.
# - $\sigma^2$ -- the irreducible noise: the variance of $\varepsilon$. Even a perfect model with zero bias and zero variance cannot reduce this term. **It is a property of the world, not the model.** No amount of hyperparameter tuning or more powerful architecture will reduce $\sigma^2$; the only cure is better data or a different target.
#
# The key insight: Bias$^2$ and Variance trade off against each other as you adjust model flexibility, but the noise term $\sigma^2$ is a floor both models share. On daily financial returns, empirically $\sigma^2$ accounts for roughly 95--99% of total $\mathbb{E}[(y - \hat{f}(x))^2]$, leaving almost no room for either bias or variance improvements to matter.
#
# **Why this governs model choice.** A simple model (a linear regression) has high bias but low variance: it cannot bend to complex structure, but it is stable across training samples. A flexible model (a deep network, a deep tree) has low bias but high variance: it can fit anything, including the noise in the particular sample it saw. On data with a high noise floor, the flexible model's extra variance is pure cost -- it fits noise that will not recur -- while its lower bias buys almost nothing because there is little signal to capture. Financial returns are close to the worst case: the noise floor is enormous, so the bias-variance trade-off tilts hard towards simple models. We make this measurable with **bootstrap resampling**: retrain each model on many resampled training sets, and watch how much its prediction at a fixed point jiggles (variance) versus how far its average prediction sits from the truth (bias).

# %%
# --- SYNTHETIC: decompose error into bias, variance, noise (illustrative) -----
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(41)
def true_f(x): return np.sin(2.5 * x) + 0.5 * x          # the (unknown) truth
NOISE_SD = 0.8                                            # the irreducible wind
x_test = np.linspace(-2, 2, 60)
y_true = true_f(x_test)

def bias_var_noise(model_factory, n_boot=200, n_train=80):
    preds = np.zeros((n_boot, len(x_test)))
    for b in range(n_boot):
        xt = rng.uniform(-2, 2, n_train)
        yt = true_f(xt) + rng.normal(0, NOISE_SD, n_train)
        m = model_factory().fit(xt.reshape(-1, 1), yt)
        preds[b] = m.predict(x_test.reshape(-1, 1))
    mean_pred = preds.mean(axis=0)
    bias2 = np.mean((mean_pred - y_true) ** 2)
    var = np.mean(preds.var(axis=0))
    noise = NOISE_SD ** 2
    return {"bias2": bias2, "variance": var, "noise": noise,
            "total": bias2 + var + noise, "mean_pred": mean_pred, "preds": preds}

lin = bias_var_noise(lambda: LinearRegression())
tree = bias_var_noise(lambda: DecisionTreeRegressor(max_depth=None))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
for b in range(40):
    axes[0].plot(x_test, lin["preds"][b], color=PALETTE["blue"], alpha=0.08, linewidth=0.7)
    axes[0].plot(x_test, tree["preds"][b], color=PALETTE["red"], alpha=0.06, linewidth=0.7)
axes[0].plot(x_test, y_true, color=PALETTE["ink"], linewidth=2.0, label="truth")
axes[0].plot(x_test, lin["mean_pred"], color=PALETTE["blue"], linewidth=1.6, label="linear (avg)")
axes[0].plot(x_test, tree["mean_pred"], color=PALETTE["red"], linewidth=1.6, label="deep tree (avg)")
axes[0].legend(fontsize=8); panel(axes[0], "Linear = biased but stable; tree = unbiased but wild")
lin_budget = [lin["bias2"], lin["variance"], lin["noise"]]
tree_budget = [tree["bias2"], tree["variance"], tree["noise"]]
comp = pd.DataFrame({"linear": lin_budget, "deep tree": tree_budget},
                    index=["bias^2", "variance", "noise"])
comp.T.plot(kind="bar", stacked=True, ax=axes[1],
            color=[PALETTE["amber"], PALETTE["red"], PALETTE["grey"]])
axes[1].set_ylabel("Expected squared error"); axes[1].legend(fontsize=8)
axes[1].tick_params(axis="x", rotation=0)
panel(axes[1], "Error budget: noise dominates either way")
gtitle(fig, "Bias-variance-noise decomposition (synthetic, illustrative)")
save(fig, "27_bias_variance_synthetic.png"); plt.show()

print(comp.round(3).to_string())
print(f"\nNoise share of total error -- linear: {lin['noise']/lin['total']*100:.0f}%, "
      f"deep tree: {tree['noise']/tree['total']*100:.0f}%")

# %% [markdown]
# The linear model's bootstrap predictions form a tight pencil of nearly straight lines, close together (low variance) but systematically missing the curve's bends (high bias). The deep tree's predictions fan out wildly, each one chasing the noise in its own resample (high variance), while their average tracks the truth well (low bias). The stacked error budget shows the punchline: even on this only moderately noisy synthetic target, the irreducible noise is a large slab of total error, and the tree spends its low bias to buy a large variance penalty, ending up no better -- or worse -- than the humble linear fit. On data where the noise floor is even higher, this gap widens against the flexible model.
#
# **Now real data, where the noise floor is brutal.** We forecast BTC daily returns from a small set of standard features (lagged returns, a momentum term, a volatility term) and bootstrap two models, a linear regression and a deep tree, to estimate the variance each carries. We cannot know the true noise term on real data (we never observe the true conditional mean), so we estimate it as the residual variance of the more stable model, which is a conservative floor.

# %%
# --- REAL DATA: bias-variance on a BTC return forecast ------------------------
btc_daily = np.log(px["BTC"])
feat = pd.DataFrame(index=btc_daily.index)
feat["ret1"] = btc_daily.diff()
feat["ret5"] = btc_daily.diff(5)
feat["mom20"] = btc_daily.diff(20)
feat["vol10"] = btc_daily.diff().rolling(10).std()
feat["target"] = btc_daily.diff().shift(-1)               # next-day return (point-in-time)
feat = feat.dropna()
Xcols = ["ret1", "ret5", "mom20", "vol10"]
Xall, yall = feat[Xcols].values, feat["target"].values

# Fixed evaluation set (last 20%); bootstrap training on the first 80%.
cut = int(len(feat) * 0.8)
Xtr_pool, ytr_pool = Xall[:cut], yall[:cut]
Xev, yev = Xall[cut:], yall[cut:]

def boot_predictions(model_factory, n_boot=150):
    preds = np.zeros((n_boot, len(Xev)))
    for b in range(n_boot):
        idx = rng.integers(0, len(Xtr_pool), len(Xtr_pool))
        m = model_factory().fit(Xtr_pool[idx], ytr_pool[idx])
        preds[b] = m.predict(Xev)
    return preds

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
preds_lin = boot_predictions(lambda: make_pipeline(StandardScaler(), LinearRegression()))
preds_tree = boot_predictions(lambda: DecisionTreeRegressor(max_depth=8))

var_lin = preds_lin.var(axis=0).mean()
var_tree = preds_tree.var(axis=0).mean()
# Noise floor proxy: residual variance of the (stable) linear model around the target.
resid_var = np.var(yev - preds_lin.mean(axis=0))
print("BTC next-day return forecast, bootstrap error budget:")
print(f"  Model prediction variance -- linear: {var_lin:.2e}, deep tree: {var_tree:.2e}")
print(f"  Tree carries {var_tree/var_lin:.1f}x the variance of the linear model")
print(f"  Target variance (the wall any model hits): {np.var(yev):.2e}")
print(f"  Linear residual variance (noise-floor proxy): {resid_var:.2e}  "
      f"({resid_var/np.var(yev)*100:.0f}% of target variance is unexplained)")

# %%
# --- CHART: prediction-variance comparison and the noise wall -----------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
axes[0].bar([0, 1], [var_lin, var_tree], color=[PALETTE["blue"], PALETTE["red"]])
axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["linear", "deep tree (depth 8)"])
axes[0].set_ylabel("Mean prediction variance across bootstraps")
panel(axes[0], "Flexible model buys variance it cannot afford")
# Show how little of the target variance is explainable.
explained = max(np.var(yev) - resid_var, 0.0)
axes[1].bar([0], [explained], color=PALETTE["green"], label="explained (signal)")
axes[1].bar([0], [resid_var], bottom=[explained], color=PALETTE["grey"],
            label="unexplained (noise floor)")
axes[1].set_xticks([0]); axes[1].set_xticklabels(["BTC next-day return"])
axes[1].set_ylabel("Variance"); axes[1].legend(fontsize=9)
panel(axes[1], "Almost all of the target is noise")
gtitle(fig, "On real BTC returns the noise floor dominates (real data)")
save(fig, "27_bias_variance_real.png"); plt.show()

# %% [markdown]
# **On BTC daily returns the noise floor is the dominant term -- the flexible model buys variance it cannot afford.** The deep tree carries several times the prediction variance of the linear model for, on this data, no bias advantage worth the cost, because the target is overwhelmingly noise. The explained-variance bar is a sliver next to the noise floor, which is the honest picture of daily return prediction in any liquid market.
#
# The practical rule that falls out: on high-noise targets, prefer the model with lower variance (simpler, more regularised) unless you have strong evidence of structure the simple model is missing, because the flexible model's only contribution will be to fit noise that does not recur. Crypto-specifically: daily crypto returns are slightly more forecastable than mature-equity index returns (a little more autocorrelation and regime structure to exploit), but the noise floor is still the dominant term. The common failure of pouring a gradient-boosted forest or an LSTM at a daily-return target is a textbook variance error: the model memorises a noise pattern that evaporates out of sample. The decomposition is also why feature research (raising the signal you feed a simple model) usually beats model research (switching to a fancier model on the same features).
#
# > **What to look for.** Estimate prediction variance by bootstrap and compare models: if a flexible model carries much more variance for little or no bias reduction, it is the wrong tool for that target. On a return target, an unexplained-variance share above about 95% (a tiny explained sliver) is normal and is your signal to favour simple, heavily regularised models. A flexible model only earns its variance when the explained share is materially larger.
#
# > **Key takeaway.** Error is bias plus variance plus an irreducible noise floor. On financial returns the noise floor is enormous, which is the deep reason simple models so often beat complex ones here: complexity buys variance, and there is too little signal to pay for it.

# %% [markdown]
# ## 27.6 BH-FDR feature screening: counting the false discoveries
#
# **Test fifty features and a few will look significant even if none of them are; the cure is to budget for false discoveries explicitly.** Feature research is a search, and search inflates significance. Each test you run at the 5% level has a 5% chance of a false positive on a useless feature, so screening fifty useless features yields, on average, two or three "significant" ones -- every one of them a mirage. A screen that ignores this will hand you a portfolio of noise dressed as alpha. The fix is a **multiple-testing correction**, and the choice of correction is itself a research decision.
#
# Sweep a metal detector across a long beach and it will beep many times: some beeps are coins, most are bottle tops and foil. If you dig at every beep you waste the day. Two disciplines help. The strict one -- **only dig where the detector screams loudest** (control the chance of *any* false dig) -- is the **family-wise error rate (FWER)**, enforced by the **Bonferroni** correction: to keep the chance of even one false positive across fifty tests at 5%, demand each individual test clear 0.05/50 = 0.001. It is safe but throws away faint real signals. The practical one -- **accept that some digs will be duds, but keep the dud rate among my digs low** -- is the **false discovery rate (FDR)**, enforced by the **Benjamini-Hochberg (BH)** procedure: control the expected *proportion* of false positives among the features you keep, rather than the chance of any single false positive. For a discovery screen, where the goal is to surface candidates for deeper testing rather than to make one irreversible decision, FDR is the right tool: far more powerful than Bonferroni while still bounding the contamination of your shortlist.
#
# We demonstrate first on a synthetic screen where we *plant* a known number of real features among many nulls, so we can count exactly how each correction performs, then run a 50-feature screen on the real crypto universe.

# %%
# --- SYNTHETIC: a screen with a known number of real features (illustrative) --
def benjamini_hochberg(pvals, alpha=0.05):
    """Return a boolean mask of rejections under the BH-FDR procedure."""
    p = np.asarray(pvals); m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    thresh = alpha * (np.arange(1, m + 1) / m)
    passed = ranked <= thresh
    k = np.where(passed)[0].max() + 1 if passed.any() else 0
    reject = np.zeros(m, dtype=bool)
    if k > 0:
        reject[order[:k]] = True
    return reject

rng = np.random.default_rng(51)
n_features, n_real, n_obs = 50, 8, 800
# 8 real features carry a WEAK-to-MODERATE signal into the target; 42 are pure noise.
# Signal strength matters: betas 0.05-0.10 produce the three-way contrast we want --
# naive selects some false positives (too permissive), Bonferroni is too conservative
# and recovers very few real features, and BH-FDR sits optimally in between: recovering
# most real features with zero false discoveries.  Stronger signals (betas > 0.15)
# would be detected by ALL methods and naive would show no false positives, eliminating
# the pedagogic contrast.  Weaker signals (betas < 0.04) cause BH to fail alongside
# Bonferroni, also collapsing the contrast.  The 0.05-0.10 range is the instructive zone.
F = rng.standard_normal((n_obs, n_features))
betas = np.zeros(n_features); betas[:n_real] = rng.uniform(0.05, 0.10, n_real)
target = F @ betas + rng.standard_normal(n_obs) * 1.0
# One-feature-at-a-time correlation test -> p-value per feature.
pvals = np.array([stats.pearsonr(F[:, j], target)[1] for j in range(n_features)])
truth = np.zeros(n_features, dtype=bool); truth[:n_real] = True

naive = pvals < 0.05
bonf = pvals < (0.05 / n_features)
bh = benjamini_hochberg(pvals, 0.05)

def score(mask):
    tp = int((mask & truth).sum()); fp = int((mask & ~truth).sum())
    return tp, fp
for name, mask in [("naive p<0.05", naive), ("Bonferroni", bonf), ("BH-FDR", bh)]:
    tp, fp = score(mask)
    print(f"{name:14s}: {mask.sum():2d} selected -> {tp} true, {fp} false "
          f"(of {n_real} real features planted)")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
order = np.argsort(pvals)
axes[0].plot(np.arange(1, n_features + 1), pvals[order], marker="o", markersize=3,
             color=PALETTE["ink"], linewidth=0.8, label="sorted p-values")
axes[0].plot(np.arange(1, n_features + 1), 0.05 * np.arange(1, n_features + 1) / n_features,
             color=PALETTE["blue"], linewidth=1.4, label="BH line")
axes[0].axhline(0.05, color=PALETTE["grey"], linestyle=":", linewidth=1.0, label="naive 0.05")
axes[0].axhline(0.05 / n_features, color=PALETTE["red"], linestyle="--", linewidth=1.0,
                label="Bonferroni")
axes[0].set_yscale("log"); axes[0].set_xlabel("Rank"); axes[0].set_ylabel("p-value (log)")
axes[0].legend(fontsize=8); panel(axes[0], "Sorted p-values vs three thresholds")
labels3 = ["naive", "Bonferroni", "BH-FDR"]
tps = [score(m)[0] for m in [naive, bonf, bh]]
fps = [score(m)[1] for m in [naive, bonf, bh]]
xp = np.arange(3)
axes[1].bar(xp, tps, color=PALETTE["green"], label="true discoveries")
axes[1].bar(xp, fps, bottom=tps, color=PALETTE["red"], label="false discoveries")
axes[1].axhline(n_real, color=PALETTE["grey"], linestyle="--", linewidth=1.0,
                label=f"{n_real} real features exist")
axes[1].set_xticks(xp); axes[1].set_xticklabels(labels3); axes[1].legend(fontsize=8)
axes[1].set_ylabel("Features selected")
panel(axes[1], "BH: best tradeoff; Bonferroni: too strict; naive: admits false positives")
gtitle(fig, "Three corrections on a 50-feature screen (synthetic, illustrative)")
save(fig, "27_fdr_synthetic.png"); plt.show()

# %% [markdown]
# The planted signals are in the weak-to-moderate range (betas 0.05 to 0.10, versus noise of standard deviation 1.0), chosen to make the three-way contrast visible. The naive 0.05 threshold selects the most features -- including at least one false discovery (a noise feature that got lucky), visible as a red bar. Bonferroni is so strict that it catches only one or two real features and misses the rest: its threshold (the red dashed line, very low on the log axis) is simply too demanding at this signal strength. BH-FDR sits optimally between the two: it recovers more of the real features than Bonferroni while bounding the expected false-discovery proportion at the 5% level, and on this run it does so with zero false discoveries. The BH line on the left panel is the moving threshold; features whose p-value falls below that diagonal line are retained.
#
# **The key lesson: signal strength, number of tests, and sample size all interact.** With very strong signals (betas above 0.15 and n=800 observations) even naive produces zero false positives, making the contrast disappear. With very weak signals (betas below 0.04) both BH and Bonferroni find nothing and only naive finds anything. The range used here (0.05--0.10) is the most instructive: BH clearly outperforms both alternatives, and real feature screens almost always fall in this regime of modest, uncertain signal.
#
# **Now the real screen.** We build 50 candidate features on each token in the crypto universe -- technical and statistical transforms of price, volume-proxy and funding -- then test each feature's pooled cross-sectional correlation with the next-day return and apply all three corrections. On real data we do not know the ground truth, so the value of the exercise is the *count*: how many survive each correction, and what that implies about how much of the apparent significance is search artefact.

# %%
# --- REAL DATA: a 50-feature screen on the crypto universe --------------------
def build_feature_panel(close_panel: pd.DataFrame, funding_panel: pd.DataFrame):
    """Return a dict {feature_name: DataFrame(date x asset)} of 50 candidate features."""
    logp = np.log(close_panel)
    ret = logp.diff()
    feats = {}
    for k in [1, 2, 3, 5, 8, 13, 21, 34]:                     # momentum at many horizons
        feats[f"mom_{k}"] = logp.diff(k)
    for k in [5, 10, 20, 40]:                                 # reversal (negated short mom)
        feats[f"rev_{k}"] = -ret.rolling(k).sum()
    for k in [5, 10, 20, 40, 60]:                             # realised vol
        feats[f"vol_{k}"] = ret.rolling(k).std()
    for k in [10, 20, 40]:                                    # vol-of-vol
        feats[f"volvol_{k}"] = ret.rolling(k).std().rolling(k).std()
    for k in [5, 10, 20]:                                     # skew and kurt of returns
        feats[f"skew_{k}"] = ret.rolling(k).skew()
        feats[f"kurt_{k}"] = ret.rolling(k).kurt()
    for k in [3, 7, 14]:                                      # funding levels and changes
        feats[f"fund_{k}"] = funding_panel.rolling(k, min_periods=2).mean()
        feats[f"fundchg_{k}"] = funding_panel.diff(k)
    for k in [10, 20, 40]:                                    # distance from rolling mean (z)
        m = logp.rolling(k).mean(); s = logp.rolling(k).std()
        feats[f"z_{k}"] = (logp - m) / s
    for k in [14, 28]:                                        # RSI levels
        feats[f"rsi_{k}"] = close_panel.apply(lambda c: rsi(c, k))
    for k in [5, 20]:                                         # acceleration
        feats[f"accel_{k}"] = ret.diff(k)
    for k in [10, 20, 40]:                                    # downside (semi) volatility
        feats[f"dvol_{k}"] = ret.clip(upper=0).rolling(k).std()
    for k in [10, 20, 40]:                                    # share of up-days (sign persistence)
        feats[f"upshare_{k}"] = (ret > 0).rolling(k).mean()
    for k in [20, 40, 60]:                                    # drawdown from rolling high
        feats[f"dd_{k}"] = logp - logp.rolling(k).max()
    for k in [60, 120]:                                       # long-horizon momentum
        feats[f"mom_{k}"] = logp.diff(k)
    # Trim to exactly 50 features for a clean trial count.
    names = list(feats.keys())[:50]
    return {n: feats[n] for n in names}

fund_aligned = funding[common_cols].reindex(px.index)
feat_panel = build_feature_panel(px[common_cols], fund_aligned)
fwd1 = np.log(px[common_cols]).diff().shift(-1)

# Pooled cross-sectional test per feature: stack all (date, asset) pairs, correlate.
screen_rows = []
for name, df in feat_panel.items():
    a = df.reindex(fwd1.index)
    pairs = pd.concat([a.stack(), fwd1.stack()], axis=1).dropna()
    if len(pairs) < 200:
        continue
    r, p = stats.spearmanr(pairs.iloc[:, 0], pairs.iloc[:, 1])
    screen_rows.append({"feature": name, "ic": r, "pvalue": p, "n": len(pairs)})

screen = pd.DataFrame(screen_rows)
pv = screen["pvalue"].values
m = len(pv)
screen["naive"] = pv < 0.05
screen["bonferroni"] = pv < (0.05 / m)
screen["bh_fdr"] = benjamini_hochberg(pv, 0.05)
print(f"Screened {m} features on the crypto universe.")
print(f"  Survive naive p<0.05 : {screen['naive'].sum()}")
print(f"  Survive Bonferroni    : {screen['bonferroni'].sum()}")
print(f"  Survive BH-FDR (5%)   : {screen['bh_fdr'].sum()}")
print(f"  Expected false positives from naive at 5% on {m} tests: ~{0.05*m:.1f}")
print("\nTop features by |IC| that survive BH-FDR:")
surv = screen[screen["bh_fdr"]].reindex(screen["ic"].abs().sort_values(ascending=False).index)
print(surv[["feature", "ic", "pvalue"]].head(10).round(4).to_string(index=False))

# %%
# --- CHART: the real screen and the expected-false-discoveries relationship ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
pv_sorted = np.sort(pv)
ranks = np.arange(1, m + 1)
axes[0].plot(ranks, pv_sorted, marker="o", markersize=3, color=PALETTE["ink"],
             linewidth=0.7, label="sorted p-values")
axes[0].plot(ranks, 0.05 * ranks / m, color=PALETTE["blue"], linewidth=1.4, label="BH line")
axes[0].axhline(0.05, color=PALETTE["grey"], linestyle=":", linewidth=1.0, label="naive 0.05")
axes[0].axhline(0.05 / m, color=PALETTE["red"], linestyle="--", linewidth=1.0, label="Bonferroni")
axes[0].set_yscale("log"); axes[0].set_xlabel("Feature rank"); axes[0].set_ylabel("p-value (log)")
axes[0].legend(fontsize=8); panel(axes[0], "Real 50-feature screen vs three thresholds")
# Expected false discoveries vs number of tests at the naive 5% level.
n_tests = np.arange(1, 201)
axes[1].plot(n_tests, 0.05 * n_tests, color=PALETTE["red"], linewidth=1.8,
             label="expected false positives (naive 5%)")
axes[1].axvline(m, color=PALETTE["amber"], linestyle="--", linewidth=1.2,
                label=f"our screen ({m} tests)")
axes[1].set_xlabel("Number of features tested"); axes[1].set_ylabel("Expected false discoveries")
axes[1].legend(fontsize=9); panel(axes[1], "More tests, more guaranteed mirages")
gtitle(fig, "Budgeting for false discoveries in a feature screen (real crypto universe)")
save(fig, "27_fdr_real.png"); plt.show()

# %% [markdown]
# **The gap between the naive count and the BH-FDR count is the search tax made visible.** The features that clear the naive bar but fail BH are the ones most likely to be noise that got lucky. Bonferroni typically keeps the very fewest, and on a discovery screen that over-strictness costs you real candidates, which is why BH-FDR is the standard for screening. The right-hand panel is the law to internalise: expected false discoveries rise linearly with the number of tests, so a thousand-feature automated search (the subject of the next section) carries a correspondingly larger false-discovery burden and demands a correspondingly larger haircut.
#
# Crypto-specifically: because every token in the universe leans on the same market factor, the per-feature cross-sectional tests are not independent -- neighbouring features (momentum at 13 vs 21 days) are highly correlated. The *effective* number of independent tests is smaller than 50. The correlation also makes survivors cluster into families rather than standing alone, so treat a surviving family (several related horizons all passing) as one discovery, not several.
#
# A second crypto-specific subtlety surfaces in this run. Because we pool every (date, asset) pair, the sample runs into tens of thousands of observations, so even a tiny IC of two or three percent clears every threshold including Bonferroni, with a p-value that rounds to zero. That is the **large-sample significance trap**: with enough data, statistical significance stops being scarce and tells you almost nothing about economic significance. When p-values collapse to zero across the board, switch attention from *significance* (is the IC distinguishable from zero) to *magnitude and stability* (is the IC large enough, and steady enough, to trade after costs) -- the tearsheet questions of 27.2. FDR control is still the right discipline for the *number* of features you keep, but on a huge pooled sample it is the effect size, not the p-value, that separates a real factor from a true-but-trivial one.
#
# > **What to look for.** Always report how many features you tested alongside how many survived, and apply BH-FDR (not the naive 0.05) to a screen. If your survivors barely exceed the expected-false-positive count (`0.05 * number of tests`), you have probably found nothing. A healthy screen has survivors well above that floor and clustered into economically sensible families. Bonferroni is appropriate only when a single false positive is genuinely costly (one irreversible go/no-go decision), not for exploratory screening.
#
# > **Key takeaway.** Significance is cheap when you test a lot. Budget for false discoveries explicitly: BH-FDR controls the contamination of your shortlist and is the right correction for a discovery screen, while the number of features tested is itself a number you must report.

# %% [markdown]
# ## 27.7 Automated feature generation with honest deflation
#
# **A machine can invent thousands of features in minutes, and that is exactly why its results need the heaviest deflation of all.** The previous section corrected for fifty hand-chosen tests. Automated feature engineering -- libraries that mechanically generate hundreds of transforms -- and symbolic regression, which evolves arbitrary formulae, push the trial count into the thousands without you ever consciously choosing a hypothesis. The tools are useful, but the honest accounting is unforgiving: a Sharpe ratio that looks excellent after searching ten thousand candidates may be entirely consistent with there being no signal at all.
#
# The best formula from a large automated search is the lucky draw from a distribution, not evidence of genuine structure. Reporting it without the trial count is fraudulent: you are hiding every candidate that produced noise and presenting only the one that got lucky. The fix is not to ban the search -- it is to report the *whole experiment*: how many candidates were tried, so the reader can deflate the winner's apparent skill accordingly.
#
# **The Deflated Sharpe Ratio (DSR): formula and symbol glossary.** Bailey and Lopez de Prado give the quantitative haircut as a Probabilistic Sharpe Ratio (PSR) -- the probability that the observed Sharpe ratio, adjusted for non-normality and for the multiple-testing penalty, is genuinely above a benchmark.
#
# The benchmark Sharpe under pure noise (the expected maximum of $N$ iid standard-normal Sharpe estimates) is approximated by:
#
# $$
# \widehat{SR}^* \approx \left(1 - \gamma\right)\, z\!\left(1 - \tfrac{1}{N}\right)
#   + \gamma\, z\!\left(1 - \tfrac{1}{N e}\right)
# $$
#
# where:
# - $N$ -- number of independent trials (strategies tried, or features evaluated).
# - $\gamma \approx 0.5772$ -- the Euler-Mascheroni constant.
# - $z(\cdot)$ -- the standard normal quantile function (the inverse CDF of the normal distribution).
# - $e \approx 2.718$ -- Euler's number.
#
# The Deflated Sharpe (probability of genuine skill against the inflated benchmark) is:
#
# $$
# \mathrm{DSR} = \Phi\!\left(
#   \frac{\left(\widehat{SR} - \widehat{SR}^*\right)\sqrt{T - 1}}
#        {\sqrt{1 - \hat{\gamma}_3\, \widehat{SR}
#               + \tfrac{\hat{\gamma}_4 - 1}{4}\, \widehat{SR}^2}}
# \right)
# $$
#
# where each symbol means:
# - $\Phi(\cdot)$ -- the standard normal CDF, so $\mathrm{DSR} \in (0, 1)$.
# - $\widehat{SR}$ -- the observed (raw) annualised Sharpe ratio of the best candidate, on the backtest period.
# - $\widehat{SR}^*$ -- the no-skill benchmark: the expected best Sharpe from $N$ pure-noise strategies. This rises with $N$ -- the more you search, the more you need.
# - $T$ -- the number of return observations in the backtest. Longer track records provide more statistical power and lower the denominator. The $\sqrt{T-1}$ factor converts the per-observation standard error of the Sharpe into a test statistic.
# - $\hat{\gamma}_3$ -- the sample skewness of the strategy returns. Negative skew (frequent small gains, occasional large losses) *inflates* the apparent Sharpe and makes the denominator larger, correctly deflating the test statistic.
# - $\hat{\gamma}_4$ -- the sample kurtosis (not excess kurtosis) of the returns. Heavy tails ($\hat{\gamma}_4 > 3$) also inflate the Sharpe's sampling variance and further deflate the test statistic.
# - The denominator term $1 - \hat{\gamma}_3\,\widehat{SR} + \tfrac{\hat{\gamma}_4 - 1}{4}\,\widehat{SR}^2$ is the variance of the sample Sharpe for non-normal returns (from Mertens 2002). It is always $\geq 1$ for typical return distributions, meaning non-normality can only hurt, never help, the credibility of the observed Sharpe.
# - $\mathrm{DSR} < 0.5$ means the strategy is *less credible than a coin flip*; the evidence is consistent with the best-of-$N$ lucky-noise outcome.
#
# We demonstrate the deflation logic on synthetic noise-only strategies first (so we can confirm the "winner" is fake), then run a real automated search -- tsfresh-style feature extraction plus a symbolic-regression search -- on BTC hourly data and deflate the result.

# %%
# --- SYNTHETIC: the best of N noise strategies looks great until deflated ------
def expected_max_sharpe(n_trials, var_sr=1.0):
    """Expected maximum of n_trials iid standard-normal Sharpe estimates (per Bailey-LdP)."""
    if n_trials < 2:
        return 0.0
    e = 0.5772156649                                       # Euler-Mascheroni constant
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
    return np.sqrt(var_sr) * ((1 - e) * z1 + e * z2)

def deflated_sharpe(sr_obs, n_trials, T, skew=0.0, kurt=3.0, sr_bench=None):
    """Probabilistic Sharpe vs a benchmark Sharpe inflated for n_trials (Bailey-LdP).

    Robust to degenerate inputs: a non-finite skew/kurtosis (e.g. a zero-variance
    strategy) falls back to the Gaussian values, and the variance term is floored so
    the denominator stays real and positive.
    """
    if sr_bench is None:
        sr_bench = expected_max_sharpe(n_trials)           # benchmark = expected best-of-N noise
    if not np.isfinite(skew):
        skew = 0.0
    if not np.isfinite(kurt):
        kurt = 3.0
    if T <= 1 or not np.isfinite(sr_obs):
        return 0.0, sr_bench
    num = (sr_obs - sr_bench) * np.sqrt(T - 1)
    den = np.sqrt(max(1 - skew * sr_obs + (kurt - 1) / 4.0 * sr_obs ** 2, 1e-6))
    return float(stats.norm.cdf(num / den)), sr_bench

rng = np.random.default_rng(61)
T_syn = 750
N_trials = 2000
# 2000 pure-noise daily return streams; pick the one with the best in-sample Sharpe.
streams = rng.standard_normal((N_trials, T_syn)) * 0.01
sharpes = streams.mean(axis=1) / streams.std(axis=1) * np.sqrt(252)
best = int(np.argmax(sharpes))
sr_best = sharpes[best]
sr_bench_noise = expected_max_sharpe(N_trials, var_sr=252 / T_syn)  # annualised SR var = 252/T
dsr, sr_bench = deflated_sharpe(sr_best, N_trials, T_syn, sr_bench=sr_bench_noise)
print("Synthetic: 2000 pure-noise strategies, keep the best.")
print(f"  Best in-sample annualised Sharpe : {sr_best:.2f}  (looks tradeable!)")
print(f"  Expected best-of-N under pure noise: {sr_bench:.2f}")
print(f"  Deflated Sharpe (P it beats the noise benchmark): {dsr:.3f}")
print("  -> near 0.5 or below means the winner is indistinguishable from luck.")

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(sharpes, bins=50, color=PALETTE["grey"], alpha=0.7, edgecolor="white")
ax.axvline(sr_best, color=PALETTE["red"], linewidth=2.0, label=f"best of {N_trials}: SR={sr_best:.2f}")
ax.axvline(sr_bench, color=PALETTE["blue"], linestyle="--", linewidth=1.6,
           label=f"expected best-of-N (noise): {sr_bench:.2f}")
ax.axvline(0, color=PALETTE["grey"], linewidth=0.8)
titled(ax, "The best of 2000 noise strategies has a 'good' Sharpe by construction",
       "Every stream here is pure noise. The winner's Sharpe is the price of searching, not skill.")
ax.set_xlabel("In-sample annualised Sharpe"); ax.set_ylabel("Count of strategies"); ax.legend()
save(fig, "27_deflation_synthetic.png"); plt.show()

# %% [markdown]
# Two thousand strategies built from pure noise produce a whole distribution of Sharpe ratios, and its right tail reaches a Sharpe that, reported in isolation, would pass most sniff tests. The blue line marks where the expected best-of-N sits under pure noise, and the winning Sharpe lands right around it, exactly as theory predicts. The deflated Sharpe, which compares the winner to that inflated benchmark, comes out near or below 0.5, correctly declaring the winner indistinguishable from luck. This is the entire danger of automated search in one chart: more trials push the no-skill benchmark higher, so a bigger search needs a bigger raw Sharpe just to break even on credibility.
#
# **Now a real automated search on BTC hourly data.** We use `tsfresh` to mechanically extract a large bank of time-series features from rolling windows of BTC hourly returns, then run `gplearn` symbolic regression to evolve formulae predicting the next-hour return. We track the honest trial count -- the number of features extracted plus the population evaluated by the genetic search -- and deflate the best in-sample Sharpe accordingly.

# %%
# --- REAL DATA: automated feature extraction + symbolic search on BTC hourly ---
from tsfresh.feature_extraction import extract_features, MinimalFCParameters
from gplearn.genetic import SymbolicRegressor

# Build rolling windows of BTC hourly returns for tsfresh.
btc_hr_ret = np.log(btc_close).diff().dropna()
btc_hr_ret = btc_hr_ret.iloc[-3000:]                       # cap size so the search is quick
WIN = 24
windows = []
ids = []
target_next = []
times = btc_hr_ret.index
for i in range(WIN, len(btc_hr_ret) - 1):
    seg = btc_hr_ret.iloc[i - WIN:i]
    windows.append(pd.DataFrame({"id": i, "time": np.arange(WIN), "ret": seg.values}))
    ids.append(i)
    target_next.append(btc_hr_ret.iloc[i])                 # next-hour return (point-in-time)
long_df = pd.concat(windows, ignore_index=True)

# tsfresh minimal feature set (fast, deterministic) over each 24-hour window.
ts_feats = extract_features(long_df, column_id="id", column_sort="time",
                            default_fc_parameters=MinimalFCParameters(),
                            disable_progressbar=True, n_jobs=0)
ts_feats = ts_feats.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="any")
# A few engineered window features alongside tsfresh, so the symbolic search has
# signal-bearing inputs rather than only summary statistics of one column.
win_mat = np.array([w["ret"].values for w in windows])
extra = pd.DataFrame({
    "sum": win_mat.sum(axis=1),                            # window momentum
    "last": win_mat[:, -1],                                # most recent return
    "mean_half": win_mat[:, WIN//2:].mean(axis=1),         # recent-half mean
    "rng": win_mat.max(axis=1) - win_mat.min(axis=1),      # window range
}, index=ts_feats.index)
X_df = pd.concat([ts_feats, extra], axis=1).replace([np.inf, -np.inf], np.nan).dropna(axis=1)
y = pd.Series(target_next, index=ids)
n_tsfresh_features = X_df.shape[1]
print(f"Extracted {n_tsfresh_features} features over {len(ids)} windows "
      f"(tsfresh minimal + engineered window features).")

# Strict time-ordered split.
cut = int(len(ids) * 0.7)
Xtr, Xte = X_df.iloc[:cut].values, X_df.iloc[cut:].values
ytr, yte = y.iloc[:cut].values, y.iloc[cut:].values
from sklearn.preprocessing import StandardScaler
sc = StandardScaler().fit(Xtr)
# Scale the (tiny) return target so the genetic search optimises against a unit-scale
# objective rather than collapsing to a constant; we trade the sign, so the scale of the
# prediction is irrelevant to the strategy and only helps the search converge.
y_scale = ytr.std() + 1e-12
ytr_s = ytr / y_scale

# Symbolic regression evolves formulae; population x generations = the search budget.
POP, GEN = 300, 12
sr_model = SymbolicRegressor(population_size=POP, generations=GEN, random_state=0,
                             function_set=("add", "sub", "mul", "div", "sin", "cos"),
                             const_range=(-2.0, 2.0), parsimony_coefficient=0.0005,
                             p_crossover=0.7, p_subtree_mutation=0.1,
                             p_hoist_mutation=0.05, p_point_mutation=0.1,
                             verbose=0, n_jobs=1)
sr_model.fit(sc.transform(Xtr), ytr_s)
pred_te = sr_model.predict(sc.transform(Xte))

# Trade the sign of the predicted next-hour return; out-of-sample on the held-out block.
# Guard against a degenerate (constant) evolved program by falling back to a flat P&L.
sign = np.sign(pred_te)
if np.all(sign == sign[0]):                                # evolved a constant -> no trades
    strat_ret = np.zeros_like(yte)
else:
    strat_ret = sign * yte
denom = strat_ret.std()
sr_obs = (strat_ret.mean() / denom * np.sqrt(24 * 365)) if denom > 1e-12 else 0.0
n_trials_total = n_tsfresh_features + POP * GEN            # honest trial count
sk = float(stats.skew(strat_ret)) if denom > 1e-12 else 0.0
ku = float(stats.kurtosis(strat_ret, fisher=False)) if denom > 1e-12 else 3.0
dsr_real, bench_real = deflated_sharpe(sr_obs, max(n_trials_total, 2), len(strat_ret),
                                       skew=sk, kurt=ku)
print(f"\nBest evolved formula (sign strategy) OOS annualised Sharpe: {sr_obs:.2f}")
print(f"Honest trial count: {n_tsfresh_features} tsfresh features + {POP*GEN} "
      f"genetic evaluations = {n_trials_total}")
print(f"Expected best-of-N under pure noise: {bench_real:.2f}")
print(f"Deflated Sharpe (P of genuine skill after deflation): {dsr_real:.3f}")
print(f"Evolved formula: {sr_model._program}")

# %%
# --- CHART: how the no-skill benchmark grows with the search budget -----------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
trial_grid = np.array([1, 5, 10, 50, 100, 500, 1000, 5000, 10000])
bench_grid = np.array([expected_max_sharpe(t) for t in trial_grid])
axes[0].plot(trial_grid, bench_grid, marker="o", color=PALETTE["red"], linewidth=1.6)
axes[0].axvline(n_trials_total, color=PALETTE["amber"], linestyle="--", linewidth=1.2,
                label=f"our search ({n_trials_total} trials)")
axes[0].axhline(sr_obs, color=PALETTE["blue"], linestyle=":", linewidth=1.2,
                label=f"our observed SR ({sr_obs:.2f})")
axes[0].set_xscale("log"); axes[0].set_xlabel("Number of trials (log)")
axes[0].set_ylabel("Sharpe you need just to match noise")
axes[0].legend(fontsize=8); panel(axes[0], "The bar rises with every extra trial")
# Deflation of a fixed observed Sharpe as trials grow.
sr_fixed = max(sr_obs, 1.0)
dsr_grid = [deflated_sharpe(sr_fixed, t, len(strat_ret), skew=sk, kurt=ku)[0]
            for t in trial_grid]
axes[1].plot(trial_grid, dsr_grid, marker="o", color=PALETTE["teal"], linewidth=1.6)
axes[1].axhline(0.5, color=PALETTE["grey"], linestyle="--", linewidth=1.0, label="coin-flip credibility")
axes[1].set_xscale("log"); axes[1].set_xlabel("Number of trials (log)")
axes[1].set_ylabel(f"Deflated Sharpe for a fixed SR={sr_fixed:.1f}")
axes[1].legend(fontsize=9); panel(axes[1], "Same Sharpe, more trials, less credible")
gtitle(fig, "Deflation: a Sharpe is only as good as the search that found it (real BTC hourly)")
save(fig, "27_deflation_real.png"); plt.show()

# %% [markdown]
# **A genuine signal tends to have a simple, economically interpretable form; an evolved tangle that no one can explain is almost always the lucky draw from the search distribution.** Automated search is a force multiplier for both signal and self-deception, and the only defence is to carry the trial count through to the evaluation.
#
# The left panel shows the no-skill benchmark climbing with the number of trials: a search over thousands of candidates needs a substantially higher raw Sharpe than a search over ten just to be as credible. The right panel fixes the observed Sharpe and shows its deflated value sinking as the assumed trial count grows: the same backtest is strong evidence after ten trials and worthless after ten thousand.
#
# Crypto-specifically: BTC hourly returns are close to a random walk at that frequency, so a symbolic-regression search here ends in one of two honest places, and both are negatives. Either it evolves a baroque combination of features with a flattering in-sample Sharpe, in which case the complexity is itself the classic red flag and the deflated Sharpe duly collapses it; or, as often, the search finds no usable structure at all and collapses to a near-trivial program with a Sharpe indistinguishable from zero, which is the data honestly telling you there was nothing to find. A Sharpe of zero is the unlucky draw; a baroque unexplainable tangle is the lucky one. The exact numbers and the evolved formula printed above depend on the run, but the discipline does not: report the trial count, deflate, and distrust both complexity and a result that needed a large search to surface.
#
# > **What to look for.** Demand the trial count alongside any automated-search result, and deflate the Sharpe by it. A deflated Sharpe below about 0.5 (probability of skill below a coin flip) means the result is indistinguishable from the best-of-N noise outcome and should be discarded. Treat a baroque, uninterpretable evolved formula as a red flag in its own right, regardless of its in-sample Sharpe. The honest trial count includes every feature extracted and every candidate evaluated, not just the handful you looked at by eye.
#
# > **Key takeaway.** The more candidates a machine generates, the higher the Sharpe it needs to be believed. Carry the full trial count into a deflated Sharpe, prefer simple interpretable forms, and remember that the easiest way to manufacture a great backtest is to forget how many you ran.

# %% [markdown]
# ## A note on leakage, threaded through every section
#
# Because every technique in this module touches a model, a forward return, or a backtest, look-ahead bias is the silent failure mode that would invalidate all of it. The defences used above, gathered in one place so they are easy to audit:
#
# - **Covariance (27.1):** estimated on a training window and scored on a strictly later out-of-sample block. The matrix never sees the data it is judged on.
# - **Tearsheet (27.2):** every IC uses a *forward* return (`shift(-h)`), the factor is built only from past data (`rolling`, `diff`), and the decay panel makes the feature-to-return time gap explicit rather than hidden.
# - **Meta-labelling (27.3):** a strict time-ordered 60/40 split, with the feature scaler fitted on the training firings only. The meta-model never sees the test firings.
# - **Regime gate (27.4):** the gated IC is computed per state; the honest caveat is that a production regime label must be inferred *online* (from data up to today), whereas the HMM here is fitted once on the full sample for illustration -- a leakage the text flags explicitly rather than hiding.
# - **Bias-variance (27.5):** a fixed evaluation block, with bootstrap resampling confined to the earlier training pool; the target is a clean one-step-ahead return (`shift(-1)`).
# - **Screening and deflation (27.6, 27.7):** the subtle leak here is *selection* across trials, not time, and the cure is the multiple-testing correction and the deflated Sharpe -- the count of everything tried is itself the leak being patched.
#
# > **Key takeaway.** Leakage hides in two places: across *time* (a statistic that peeks at the future) and across *trials* (a winner cherry-picked from a search). Time leakage is patched by point-in-time discipline and out-of-sample evaluation; trial leakage is patched by FDR control and deflation. A feature-research result is only as trustworthy as its weakest defence against both.

# %% [markdown]
# ## Further reading and resources
#
# **Covariance denoising and random matrix theory**
# - Marchenko, V. A. and Pastur, L. A. (1967), "Distribution of eigenvalues for some sets
#   of random matrices", *Mathematics of the USSR-Sbornik* 1(4): 457-483.
#   DOI: 10.1070/SM1967v001n04ABEH001994.
# - Laloux, L., Cizeau, P., Bouchaud, J.-P. and Potters, M. (1999), "Noise dressing of
#   financial correlation matrices", *Physical Review Letters* 83(7): 1467-1470.
#   DOI: 10.1103/PhysRevLett.83.1467.
# - Ledoit, O. and Wolf, M. (2004), "A well-conditioned estimator for large-dimensional
#   covariance matrices", *Journal of Multivariate Analysis* 88(2): 365-411.
#   DOI: 10.1016/S0047-259X(03)00096-4.
# - Bun, J., Bouchaud, J.-P. and Potters, M. (2017), "Cleaning large correlation matrices:
#   tools from random matrix theory", *Physics Reports* 666: 1-109. arXiv:1610.08104.
#
# **Factor evaluation: IC, the fundamental law and momentum**
# - Grinold, R. C. and Kahn, R. N. (2000), *Active Portfolio Management*, 2nd edn,
#   McGraw-Hill. ISBN 978-0070248823. (The fundamental law of active management.)
# - Jegadeesh, N. and Titman, S. (1993), "Returns to buying winners and selling losers:
#   implications for stock market efficiency", *Journal of Finance* 48(1): 65-91.
#   DOI: 10.1111/j.1540-6261.1993.tb04702.x.
# - Quantopian `alphalens` documentation (tearsheet conventions): https://github.com/quantopian/alphalens
#
# **Meta-labelling and financial machine learning**
# - Lopez de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley.
#   ISBN 978-1119482086. (Meta-labelling, ch. 3; the deflated Sharpe, ch. 8.)
#
# **Regime detection**
# - Rabiner, L. R. (1989), "A tutorial on hidden Markov models and selected applications in
#   speech recognition", *Proceedings of the IEEE* 77(2): 257-286. DOI: 10.1109/5.18626.
# - Hamilton, J. D. (1989), "A new approach to the economic analysis of nonstationary time
#   series and the business cycle", *Econometrica* 57(2): 357-384. DOI: 10.2307/1912559.
# - `hmmlearn` documentation: https://hmmlearn.readthedocs.io
#
# **Bias-variance-noise**
# - Geman, S., Bienenstock, E. and Doursat, R. (1992), "Neural networks and the
#   bias/variance dilemma", *Neural Computation* 4(1): 1-58. DOI: 10.1162/neco.1992.4.1.1.
# - Hastie, T., Tibshirani, R. and Friedman, J. (2009), *The Elements of Statistical
#   Learning*, 2nd edn, Springer. ISBN 978-0387848570. (Ch. 7, model assessment.)
#
# **Multiple testing, FDR and deflation**
# - Benjamini, Y. and Hochberg, Y. (1995), "Controlling the false discovery rate: a
#   practical and powerful approach to multiple testing", *Journal of the Royal Statistical
#   Society B* 57(1): 289-300. DOI: 10.1111/j.2517-6161.1995.tb02031.x.
# - Harvey, C. R., Liu, Y. and Zhu, H. (2016), "...and the cross-section of expected
#   returns", *Review of Financial Studies* 29(1): 5-68. DOI: 10.1093/rfs/hhv059.
# - Bailey, D. H. and Lopez de Prado, M. (2014), "The deflated Sharpe ratio: correcting for
#   selection bias, backtest overfitting and non-normality", *Journal of Portfolio
#   Management* 40(5): 94-107. DOI: 10.3905/jpm.2014.40.5.094.
#
# **Automated feature generation**
# - Christ, M., Braun, N., Neuffer, J. and Kempa-Liehr, A. W. (2018), "Time series feature
#   extraction on basis of scalable hypothesis tests (tsfresh)", *Neurocomputing* 307:
#   72-77. DOI: 10.1016/j.neucom.2018.03.067. Docs: https://tsfresh.readthedocs.io
# - `gplearn` symbolic regression documentation: https://gplearn.readthedocs.io
#
# **Data sources used here (all free, keyless)**
# - Binance public REST `klines` and perpetual funding endpoints (crypto). Docs:
#   https://developers.binance.com/docs/binance-spot-api-docs
# - yfinance / Stooq for US equities and sector ETFs (equities). https://github.com/ranaroussi/yfinance
#
# *Links checked June 2026. DOIs are stable by design; the GitHub and docs links were live
# at the time of writing but may move, search the project name if a link breaks.*
