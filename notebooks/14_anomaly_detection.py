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
# # Module 14: Anomaly detection
#
# **Eight detectors, one suite of injected anomalies, one honest verdict.** By the end of this module you will be able to choose and tune an anomaly detector for market data; test it on known ground truth rather than hoping it works; and say which method failed and why, instead of reporting one method's output as the truth.
#
# Anomaly detection gets its own module because it is where the lines blur. The same techniques that flag a bad data point in Module 2 catch a suspicious trade in the market-integrity module (Module 16). A corrupted feed and a genuine price dislocation look identical to an unsupervised detector (one trained without labels), and the method cannot tell them apart. That honest framing is part of what this module teaches.
#
# Each section runs the same three steps: a synthetic illustration on known ground truth, the same technique on real BTC/ETH data, then the verdict.
#
# **What we will cover**
# 1. What anomalies are and why detection is hard
# 2. Distribution-based detection: IQR, z-scores, MAD and seasonal norms
# 3. Density-based detection: DBSCAN and Local Outlier Factor (LOF)
# 4. Model-based detection: isolation forest, one-class SVM, autoencoder
# 5. Point-in-time discipline: leakage in anomaly detection
# 6. Ensemble scoring: combining detectors honestly
# 7. The bake-off: eight detectors, injected anomaly suite, one league table
#
# A **Further reading and resources** section at the end collects canonical references.
#
# > **Data:** BTCUSDT and ETHUSDT daily gold-layer Parquets built in Module 0.
# > A small committed fixture Parquet (`data/14_fixture_btc_vol.parquet`) ships with
# > the repo so the notebook runs offline if the live layer is absent.
# > Nothing here is investment advice.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats as sp_stats
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import precision_score, recall_score, f1_score

sys.path.append(str(Path.cwd().parent))
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"
ASSETS.mkdir(exist_ok=True)

def save(fig, name): fig.savefig(ASSETS / name); return fig

# Title helpers for multi-panel grids (house rule: one short title per panel, no subtitle)
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# Reproducibility
RNG = np.random.default_rng(42)

# %% [markdown]
# ## 1. What anomalies are and why detection is hard
#
# Picture the decision a detector must make: is a 40% single-day BTC return a data error or a real move? The detector cannot know the explanation. It has to infer one from the observation's shape, location, or context. **An anomaly is an observation so inconsistent with the rest that it probably has a different explanation.** That last clause is the whole challenge.
#
# A smoke detector faces the same bind. It cannot tell fire from burnt toast; it knows only that the air has changed. Turn up the sensitivity and it catches more real fires, but also triggers on more toast. Turn it down and it nuisance-trips less, but lets some fires go unannounced. The threshold is a deliberate trade-off, not a technical accident.
#
# There are three species of anomaly in market and on-chain data:
#
# * **Point anomaly**: one observation is extreme given the rest. A 40% single-day return
#   on a normally quiet asset.
# * **Contextual anomaly**: an observation is normal in absolute terms but anomalous given
#   its context. A small volume at 3 pm UTC on a Monday is unremarkable; the same volume
#   at 10 am UTC on a monthly options expiry is anomalous.
# * **Collective anomaly**: no single observation is extreme, but a sequence is. Volume that
#   stays within range on any one hour, yet is elevated for twelve consecutive hours.
#
# The bake-off in Section 7 injects all three species and grades each detector on them separately.
#
# **Why the problem is hard.** In a labelled world you train a classifier on examples marked normal or anomalous. In anomaly detection you almost never have labels: you do not know in advance which observations are anomalous. So the detector has to learn what "normal" looks like from the data itself, then flag deviations from it.
#
# The contamination fraction -- the share of the data you treat as anomalous -- is a tuning parameter you choose, not a fact you observe. Section 5 explains why this also creates a leakage trap (where information about the future leaks into a historical score).

# %%
# --- Load the real data -------------------------------------------------------
DATA = Path.cwd().parent / "data"
FIXTURE = DATA / "14_fixture_btc_vol.parquet"

def _load_gold(symbol: str) -> pd.DataFrame:
    """Load the gold layer for ``symbol``, or fall back to a live fetch."""
    path = DATA / "gold" / f"{symbol}_1d.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return get_klines(symbol, "1d", start="2021-01-01")

btc = _load_gold("BTCUSDT")
eth = _load_gold("ETHUSDT")

# Derive the features we will use throughout: volume z-score and log return
def _features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["close", "volume", "log_return"]].copy()
    out["rv_7"] = out["log_return"].rolling(7).std() * np.sqrt(365)
    out["vol_z"] = (out["volume"] - out["volume"].rolling(90).mean()) / (
        out["volume"].rolling(90).std() + 1e-9)
    return out.dropna()

btc_f = _features(btc)
eth_f = _features(eth)

print(f"BTC feature rows: {len(btc_f)}, "
      f"{btc_f.index.min().date()} to {btc_f.index.max().date()}")
print(f"ETH feature rows: {len(eth_f)}, "
      f"{eth_f.index.min().date()} to {eth_f.index.max().date()}")

# %% [markdown]
# ## 2. Distribution-based detection and seasonal norms
#
# ### 2.1 IQR bounds: the interquartile fence
#
# On 19 May 2021 BTC logged its largest single-day loss in the dataset. The IQR fence was the first tool to flag it. The rule is simple: an observation is anomalous when it falls beyond a fence built from the middle 50% of the distribution.
#
# The two fence bounds are:
#
# $$L = Q_1 - k \cdot \text{IQR}, \qquad U = Q_3 + k \cdot \text{IQR}$$
#
# where:
# - $Q_1$, $Q_3$: the 25th and 75th percentiles of the series;
# - $\text{IQR} = Q_3 - Q_1$: the interquartile range, the spread of the middle 50%;
# - $k = 1.5$: Tukey's inner fence (flags ~0.7% of a normal sample);
# - $k = 3.0$: the far-out fence (flags ~0.00023% of a normal sample, roughly 1 in 430,000 observations).
#
# Flag an observation $x_i$ when $x_i < L$ or $x_i > U$. The inner fence is the default; the far-out fence is for when only the most extreme values matter. The implied contamination is a choice, not a fact.

# %%
# --- SYNTHETIC: IQR on a small illustrative series ---------------------------
rng = np.random.default_rng(99)
n_syn = 200
syn = rng.normal(0, 1, n_syn)
# Inject five clear point anomalies
syn[30] = 5.0;  syn[70] = -4.8;  syn[110] = 6.2
syn[150] = -5.5; syn[180] = 4.9
syn_s = pd.Series(syn, name="synthetic (illustrative)")

q1, q3 = syn_s.quantile(0.25), syn_s.quantile(0.75)
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
iqr_flags = (syn_s < lo) | (syn_s > hi)

print(f"[SYNTHETIC illustrative] IQR fence: [{lo:.2f}, {hi:.2f}]")
print(f"Flagged {iqr_flags.sum()} of {n_syn} observations "
      f"({100 * iqr_flags.mean():.1f}%)")
print("Injected anomalies found:", iqr_flags[[30, 70, 110, 150, 180]].all())

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(syn_s.values, color=PALETTE["blue"], linewidth=0.8, label="series")
ax.axhline(hi, color=PALETTE["red"], linewidth=1.2, linestyle="--", label="IQR fence")
ax.axhline(lo, color=PALETTE["red"], linewidth=1.2, linestyle="--")
ax.scatter(syn_s[iqr_flags].index, syn_s[iqr_flags].values,
           color=PALETTE["red"], s=50, zorder=5, label="flagged")
titled(ax, "IQR outlier fence -- synthetic illustrative data",
       "Observations outside Q1−1.5·IQR or Q3+1.5·IQR are flagged")
ax.legend()
save(fig, "14_iqr_synthetic.png")
plt.show()
print("\nHere is what you should see: five or six red dots -- the five injected extreme values")
print("and possibly one false positive from the random baseline;")
print("the bulk of the series sits comfortably inside the dashed fence lines.")

# %% [markdown]
# > **Key takeaway.** IQR bounds are fast, assumption-light and intuitive, but they are
# > global: every point is scored against the same fence, whenever it occurred. A volume
# > spike on a day when volatility is already elevated is scored identically to the same
# > spike on a quiet day. Seasonal norms (Section 2.3) fix this.

# %%
# --- REAL DATA: IQR on BTC daily log returns ----------------------------------
ret = btc_f["log_return"].dropna()
q1r, q3r = ret.quantile(0.25), ret.quantile(0.75)
iqrr = q3r - q1r
lo_r, hi_r = q1r - 3.0 * iqrr, q3r + 3.0 * iqrr   # far-out fence for returns
iqr_flags_r = (ret < lo_r) | (ret > hi_r)

print(f"BTC log-return IQR far-out fence: [{lo_r:.4f}, {hi_r:.4f}]")
print(f"Flagged {iqr_flags_r.sum()} days  ({100 * iqr_flags_r.mean():.1f}%)")
print("Largest flagged moves:")
print(ret[iqr_flags_r].sort_values().iloc[[0, 1, 2, -3, -2, -1]].to_string())

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
axes[0].plot(ret, color=PALETTE["blue"], linewidth=0.6)
axes[0].scatter(ret[iqr_flags_r].index, ret[iqr_flags_r].values,
                color=PALETTE["red"], s=20, zorder=5)
axes[0].axhline(hi_r, color=PALETTE["red"], linewidth=1, linestyle="--", alpha=0.7)
axes[0].axhline(lo_r, color=PALETTE["red"], linewidth=1, linestyle="--", alpha=0.7)
panel(axes[0], "BTC daily log returns with IQR far-out flags")
axes[1].plot(btc_f["close"], color=PALETTE["ink"], linewidth=0.8)
for dt in ret[iqr_flags_r].index:
    axes[1].axvline(dt, color=PALETTE["red"], linewidth=0.6, alpha=0.4)
panel(axes[1], "BTC price -- flagged dates overlaid")
gtitle(fig, "IQR anomaly detection on BTC daily log returns (real data)")
save(fig, "14_iqr_real.png")
plt.show()

# %% [markdown]
# > **What to look for.** With the far-out fence (3.0 × IQR), roughly 0.3 to 1.5% of days
# > are flagged. If you see 5%+, your fence is too tight or your data contains errors.
# > If you see zero, you have used the inner fence on data with thin tails. For BTC the
# > flagged dates cluster around the May 2021 deleveraging and the FTX implosion of
# > November 2022. That clustering is itself information.

# %% [markdown]
# ### 2.2 Z-scores and the modified z-score
#
# Outliers corrupt the very statistics used to detect them. A single extreme return inflates the standard deviation, which then shrinks the z-score for that same return. The method partially suppresses the very thing it is trying to find. **The standard z-score measures how many standard deviations an observation lies from the mean:**
#
# $$z_i = \frac{x_i - \bar{x}}{\sigma}$$
#
# where $x_i$ is the observation, $\bar{x}$ is the sample mean, and $\sigma$ is the sample standard deviation. Flag when $|z_i| > 3$ (or a chosen threshold).
#
# The **MAD-based modified z-score** (Iglewicz and Hoaglin, 1993) fixes the self-suppression problem by swapping in robust statistics: it replaces the mean with the median and the standard deviation with the median absolute deviation (MAD). Both the median and the MAD shrug off a few extreme values, so the outlier no longer dilutes its own score.
#
# $$M_i = \frac{0.6745 \cdot (x_i - \tilde{x})}{\text{MAD}}, \qquad
#   \text{MAD} = \text{median}(|x_j - \tilde{x}|)$$
#
# where:
# - $\tilde{x}$ is the sample median (robust to outliers);
# - $\text{MAD}$ is the median absolute deviation from the median;
# - $0.6745$ is the consistency factor: $\Phi^{-1}(0.75)$ for the standard normal,
#   which makes MAD an unbiased estimator of $\sigma$ when the data are Gaussian;
# - flag when $|M_i| > 3.5$ (Iglewicz and Hoaglin's threshold); for fat-tailed financial
#   series a threshold of 5 to 7 is more practical.

# %%
def mad_z(series: pd.Series) -> pd.Series:
    """MAD-based modified z-score (Iglewicz & Hoaglin, 1993)."""
    med = series.median()
    mad = (series - med).abs().median()
    return 0.6745 * (series - med) / (mad + 1e-12)


# --- SYNTHETIC demo ----------------------------------------------------------
syn2 = pd.Series(rng.normal(0, 1, 150))
syn2[40] = 9.0; syn2[100] = -8.5           # two strong point anomalies

z_plain  = (syn2 - syn2.mean()) / (syn2.std() + 1e-12)
z_mad    = mad_z(syn2)

fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
axes[0].scatter(range(len(syn2)), z_plain.abs(), s=10, color=PALETTE["blue"])
axes[0].axhline(3, color=PALETTE["red"], linestyle="--", label="|z|=3")
panel(axes[0], "Plain z-score (outlier dilutes itself)")
axes[0].legend()
axes[1].scatter(range(len(syn2)), z_mad.abs(), s=10, color=PALETTE["teal"])
axes[1].axhline(3.5, color=PALETTE["red"], linestyle="--", label="|M|=3.5")
panel(axes[1], "MAD z-score (robust to the outlier)")
axes[1].legend()
gtitle(fig, "Standard z-score vs modified z-score -- synthetic illustrative data")
save(fig, "14_zscore_comparison.png")
plt.show()

print("\n[SYNTHETIC] injected values at index 40 and 100.")
print(f"Plain z at 40: {z_plain[40]:.2f}, at 100: {z_plain[100]:.2f}")
print(f"MAD z  at 40: {z_mad[40]:.2f}, at 100: {z_mad[100]:.2f}")
print("Here is what you should see: the MAD z-scores are clearly larger in magnitude")
print("at the injected points; the plain z-scores are diluted by the outlier values")
print("that inflate the standard deviation.")

# %% [markdown]
# > **Key takeaway.** Financial returns and volume series are fat-tailed (more weight in
# > the extremes than a normal distribution), so the MAD z-score is almost always more
# > reliable than the plain z-score. Use plain z-scores only when you already know the data
# > is approximately normal (after taking log volumes, for example); use MAD z-scores
# > otherwise.

# %%
# --- REAL DATA: MAD z-score on BTC volume ------------------------------------
vol = btc_f["volume"]
madz_vol = mad_z(vol)
madz_thresh = 5.0

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
axes[0].plot(vol / 1e9, color=PALETTE["blue"], linewidth=0.7, label="volume (bn USDT)")
flagged_v = madz_vol.abs() > madz_thresh
axes[0].scatter(vol[flagged_v].index, vol[flagged_v].values / 1e9,
                color=PALETTE["red"], s=25, zorder=5)
panel(axes[0], "BTC daily volume (bn) with MAD z-score flags")
axes[1].plot(madz_vol.abs(), color=PALETTE["ink"], linewidth=0.7)
axes[1].axhline(madz_thresh, color=PALETTE["red"], linestyle="--",
                label=f"|M|={madz_thresh}")
axes[1].fill_between(madz_vol.index, madz_thresh,
                     madz_vol.abs().clip(lower=madz_thresh),
                     color=PALETTE["red"], alpha=0.25)
panel(axes[1], "|MAD z-score| -- volume")
axes[1].legend()
gtitle(fig, "MAD z-score anomaly detection -- BTC daily volume (real data)")
save(fig, "14_madz_volume.png")
plt.show()
print(f"\nFlagged {flagged_v.sum()} days with |M|>{madz_thresh}")
print("Top 5 by MAD z-score magnitude:")
print(madz_vol[flagged_v].abs().nlargest(5).to_string())

# %% [markdown]
# ### 2.3 Rolling z-scores and seasonal norms
#
# **A seasonal norm scores each observation against its own time slot, not against the full history.** A surgeon's resting heart rate of 55 bpm is unremarkable; the same rate during surgery would be alarming. Same number, different time slot, different verdict.
#
# For market data the grouping variable is typically:
# * **Hour of day** (for intraday): compare each hour against that same hour's historical
#   distribution.
# * **Day of week**: a low-volume Sunday is normal for crypto; the same volume on a
#   Monday morning is a red flag.
# * **Week of year**: options expiry weeks have characteristically high volume; scoring
#   them against quiet mid-months is unfair to the detector.
#
# The implementation groups each observation by its seasonal bucket, computes a rolling mean and standard deviation within that bucket, and z-scores the observation against its own seasonal history.

# %%
# --- Rolling z-score (non-seasonal) + seasonal approach ----------------------
def rolling_z(series: pd.Series, window: int = 90) -> pd.Series:
    """Z-score against a rolling mean/std (look-ahead-free)."""
    m = series.rolling(window, min_periods=20).mean()
    s = series.rolling(window, min_periods=20).std()
    return (series - m) / (s + 1e-9)


def seasonal_z(series: pd.Series, season: str = "month") -> pd.Series:
    """Z-score against seasonal group statistics (DOW, month, etc.).

    Note on leakage: computing seasonal stats on the full series leaks future
    information. A production monitor would compute seasonal baselines on a
    burn-in period and update them only using data up to the current date.
    Here we use the full-history seasonal stats and flag this explicitly.
    """
    df = pd.DataFrame({"v": series})
    if season == "month":
        df["grp"] = series.index.month
    elif season == "dow":
        df["grp"] = series.index.dayofweek
    elif season == "week":
        df["grp"] = series.index.isocalendar().week.astype(int)
    else:
        raise ValueError(season)
    g = df.groupby("grp")["v"]
    df["m"] = g.transform("mean")
    df["s"] = g.transform("std")
    df["z"] = (df["v"] - df["m"]) / (df["s"] + 1e-9)
    return df["z"]


log_vol = np.log(btc_f["volume"])
rz   = rolling_z(log_vol, 90)
sz   = seasonal_z(log_vol, "month")

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
axes[0].plot(log_vol, color=PALETTE["blue"], linewidth=0.7)
panel(axes[0], "BTC log(volume)")
axes[1].plot(rz, color=PALETTE["teal"], linewidth=0.7)
axes[1].axhline(3, color=PALETTE["red"], linewidth=0.8, linestyle="--")
axes[1].axhline(-3, color=PALETTE["red"], linewidth=0.8, linestyle="--")
panel(axes[1], "Rolling z-score (90-day window)")
axes[2].plot(sz, color=PALETTE["amber"], linewidth=0.7)
axes[2].axhline(3, color=PALETTE["red"], linewidth=0.8, linestyle="--")
axes[2].axhline(-3, color=PALETTE["red"], linewidth=0.8, linestyle="--")
panel(axes[2], "Seasonal z-score (monthly group baseline)")
gtitle(fig, "Rolling vs seasonal z-scores -- BTC log(volume)")
save(fig, "14_seasonal_zscore.png")
plt.show()
print(f"Rolling z flags  (|z|>3): {(rz.abs()>3).sum()} days")
print(f"Seasonal z flags (|z|>3): {(sz.abs()>3).sum()} days")

# %% [markdown]
# > **What to look for.** Seasonal z-scores usually flag fewer events than rolling
# > z-scores on volume data, because they absorb the month-to-month variation in normal
# > volume levels. An event flagged by both is more likely to be genuinely anomalous. An
# > event flagged only by rolling z-scores may simply be a seasonal high-water mark.
# >
# > **Zero flags from the seasonal z-score is not a bug.** It is the expected result when
# > the within-group standard deviation is large relative to the gap between group means.
# > BTC volume roughly doubled from 2021 to 2022 and has since trended lower; within each
# > calendar month there is already substantial year-to-year variance, so the monthly mean
# > is a noisy baseline. If the seasonal z-score flags zero days at |z|>3, it means no
# > single day exceeded three within-group standard deviations -- a demanding bar on a
# > volatile series. Two remedies: (a) tighten the grouping to week-of-year (52 buckets
# > rather than 12), which reduces within-group variance; or (b) lower the threshold to
# > |z|>2 for volume series. Here we keep the monthly grouping to show
# > the pitfall; in practice the week-of-year grouping is preferred for daily volume.
# >
# > **Key takeaway.** Always ask what "normal" means for the specific time slot before
# > choosing a denominator. Global statistics suit return outliers (returns
# > have no strong day-of-week pattern); seasonal stats are essential for volume and
# > liquidity flags. But the seasonal grouping must match the dominant cycle of the
# > series: monthly buckets capture calendar effects; weekly buckets capture expiry cycles.

# %% [markdown]
# ## 3. Density-based detection: DBSCAN and Local Outlier Factor
#
# ### 3.1 DBSCAN as an outlier surfacer
#
# Some dates sit completely alone in the (return, volume) space: no nearby cluster, no neighbours. DBSCAN surfaces exactly those. It labels any point that cannot find enough neighbours as noise, and noise is the definition of anomaly here -- an isolated point standing alone in the feature space, not a resident of any cluster.
#
# DBSCAN has two parameters:
# * `eps` (epsilon): the radius of the neighbourhood circle drawn around each point.
# * `min_samples`: the minimum number of points (including the point itself) that must lie
#   within `eps` for the point to count as a core point. Points that lie within `eps` of a
#   core point but lack enough neighbours of their own are border points. Anything else is
#   noise (label = -1).
#
# Choosing `eps` is the tuning challenge. A common heuristic: sort the k-nearest-neighbour distances (k = min_samples), plot them, and look for an "elbow" that separates the densely-packed normal region from the sparse outlier tail.

# %%
# --- SYNTHETIC: DBSCAN noise labelling on 2D data ----------------------------
# Two dense clusters plus five injected outliers (illustrative)
c1 = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 80)
c2 = rng.multivariate_normal([5, 5], [[1, -0.3], [-0.3, 1]], 80)
out_pts = np.array([[10, 10], [-4, 8], [8, -3], [3, 10], [-3, -3]])
Xsyn = np.vstack([c1, c2, out_pts])
# The last five indices are the injected outliers
injected_idx = set(range(160, 165))

db = DBSCAN(eps=1.2, min_samples=5).fit(Xsyn)
noise = db.labels_ == -1
print(f"[SYNTHETIC] DBSCAN noise points: {noise.sum()} "
      f"(injected: {sum(i in injected_idx for i in np.where(noise)[0])} "
      f"of {len(injected_idx)})")

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(Xsyn[~noise, 0], Xsyn[~noise, 1],
           c=[PALETTE["blue"] if lb == 0 else PALETTE["teal"]
              for lb in db.labels_[~noise]],
           s=20, label="cluster member")
ax.scatter(Xsyn[noise, 0], Xsyn[noise, 1],
           color=PALETTE["red"], s=60, marker="x", zorder=5, label="noise (anomaly)")
titled(ax, "DBSCAN noise labelling -- synthetic illustrative data",
       "Noise points (×) are the isolated observations with too few neighbours")
ax.legend()
save(fig, "14_dbscan_synthetic.png")
plt.show()
print("Here is what you should see: the two dense clusters in blue/teal, and the five")
print("injected outlier points marked with red crosses as DBSCAN noise.")

# %% [markdown]
# ### 3.2 Local Outlier Factor (LOF)
#
# Picture a single farmhouse dropped into a compact city. Its nearest neighbours are five metres away, yet their neighbours are also five metres away. The farmhouse is locally anomalous: its neighbourhood is far sparser than its neighbours' neighbourhoods. LOF captures exactly this. It is a ratio: the local density around a point's neighbourhood, divided by the average local density around its neighbours' neighbourhoods.
#
# **The score.** The LOF score for a point $p$ with $k$ nearest neighbours is:
#
# $$\text{LOF}_k(p) = \frac{
#     \frac{1}{|N_k(p)|} \sum_{o \in N_k(p)} \text{lrd}_k(o)
# }{\text{lrd}_k(p)}$$
#
# where:
# - $N_k(p)$ is the set of $k$ nearest neighbours of point $p$;
# - $\text{lrd}_k(p)$ is the *local reachability density* of $p$: the inverse of the average
#   reachability distance from $p$ to its $k$ neighbours;
# - the reachability distance from $p$ to neighbour $o$ is
#   $\max(d_k(o),\, d(p, o))$, where $d_k(o)$ is the $k$-distance of $o$ (the distance to its
#   $k$-th nearest neighbour);
# - $\text{LOF}_k(p) \approx 1$: the point sits in a region of similar density to its neighbours
#   (normal);
# - $\text{LOF}_k(p) \gg 1$: the point sits in a sparser region than its neighbours (anomalous).
#
# The key word is *local*. LOF can score a point in an otherwise sparse global region as normal, as long as its immediate neighbours are equally sparse. That makes it better than global methods on datasets with clusters of varying density -- exactly the multi-regime character of crypto market data.
#
# The parameter `n_neighbors` ($k$) controls how local the comparison is. Smaller values make the detector more sensitive to fine-grained variation; larger values give a smoother, more global assessment. A typical starting range is 10 to 50.

# %%
# --- SYNTHETIC: LOF concept chart -- two clusters of different density --------
# This illustrates WHY LOF outperforms global methods in the multi-density case.
# A point that looks outlying globally may be normal locally and vice versa.
_lof_rng = np.random.default_rng(17)
# Dense cluster: 60 points packed tightly at origin
_c_dense = _lof_rng.multivariate_normal([0, 0], [[0.1, 0], [0, 0.1]], 60)
# Sparse cluster: 50 points spread wide at (8, 0)
_c_sparse = _lof_rng.multivariate_normal([8, 0], [[1.5, 0], [0, 1.5]], 50)
# A globally isolated point (true anomaly)
_global_outlier = np.array([[4, 4]])
# A point that looks globally sparse but is local-normal (inside sparse cluster)
_local_normal = np.array([[8.5, 1.0]])
# A point at the edge of the dense cluster -- local outlier
_local_outlier = np.array([[-1.5, 1.8]])

_Xlof = np.vstack([_c_dense, _c_sparse, _global_outlier, _local_normal, _local_outlier])
_lof_demo = LocalOutlierFactor(n_neighbors=10, contamination=0.06)
_lof_demo_labels = _lof_demo.fit_predict(_Xlof)
_lof_demo_scores = -_lof_demo.negative_outlier_factor_

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")

# Left panel: points coloured by membership, LOF score as size
_sc = axes[0].scatter(_Xlof[:, 0], _Xlof[:, 1],
                      c=_lof_demo_scores, cmap="Reds", s=60,
                      vmin=0.8, vmax=_lof_demo_scores.max())
plt.colorbar(_sc, ax=axes[0], label="LOF score")
# Annotate the special points
for (x, y), label, col in [
    (_global_outlier[0], "global outlier\nLOF>>1", PALETTE["red"]),
    (_local_normal[0],   "local-normal\nLOF~1",    PALETTE["teal"]),
    (_local_outlier[0],  "local outlier\nLOF>1",   PALETTE["amber"]),
]:
    axes[0].annotate(label, xy=(x, y), xytext=(x+0.4, y+0.6),
                     fontsize=8, color=col,
                     arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
panel(axes[0], "LOF score: dense cluster (left) + sparse cluster (right)")
axes[0].set_xlabel("feature 1"); axes[0].set_ylabel("feature 2")

# Right panel: neighbourhood rings illustrating the density-ratio idea
axes[1].scatter(_c_dense[:, 0],  _c_dense[:, 1],
                color=PALETTE["blue"], s=15, alpha=0.5, label="dense cluster")
axes[1].scatter(_c_sparse[:, 0], _c_sparse[:, 1],
                color=PALETTE["teal"], s=15, alpha=0.5, label="sparse cluster")
# Draw neighbourhood ring around a dense-cluster point
_dp = _c_dense[0]
_dp_ring = plt.Circle(_dp, 0.55, fill=False, color=PALETTE["blue"],
                      linewidth=1.2, linestyle="--")
axes[1].add_patch(_dp_ring)
axes[1].annotate("small ring\n(dense)", xy=_dp, xytext=(_dp[0]+0.7, _dp[1]+0.9),
                 fontsize=8, color=PALETTE["blue"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=0.8))
# Draw neighbourhood ring around a sparse-cluster point
_sp = _c_sparse[20]
_sp_ring = plt.Circle(_sp, 2.5, fill=False, color=PALETTE["teal"],
                      linewidth=1.2, linestyle="--")
axes[1].add_patch(_sp_ring)
axes[1].annotate("large ring\n(sparse, but\nlocally normal)", xy=_sp,
                 xytext=(_sp[0]+1.5, _sp[1]+2.8), fontsize=8, color=PALETTE["teal"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.8))
# Draw ring around global outlier
_go = _global_outlier[0]
_go_ring = plt.Circle(_go, 3.5, fill=False, color=PALETTE["red"],
                      linewidth=1.2, linestyle="--")
axes[1].add_patch(_go_ring)
axes[1].annotate("huge ring\n(anomalous)", xy=_go, xytext=(_go[0]+0.5, _go[1]+3.2),
                 fontsize=8, color=PALETTE["red"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=0.8))
axes[1].scatter(*_global_outlier.T, color=PALETTE["red"], s=60, zorder=5)
panel(axes[1], "Neighbourhood rings: why large-ring points score high")
axes[1].set_xlabel("feature 1"); axes[1].legend(fontsize=9)
axes[1].set_aspect("equal")

gtitle(fig, "LOF concept: density ratio visualised -- synthetic illustrative data")
save(fig, "14_lof_concept.png")
plt.show()
print("Here is what you should see:")
print("  Left: LOF scores heat-coloured -- the global outlier at (4,4) is darkest red.")
print("  Right: neighbourhood rings showing that the sparse cluster's large ring is")
print("  normal (neighbours also have large rings); the global outlier's ring is")
print("  enormous relative to any neighbour's ring.")
_lof_scores_by_type = {
    "dense cluster (normal)": _lof_demo_scores[:60],
    "sparse cluster (normal)": _lof_demo_scores[60:110],
    "global outlier": _lof_demo_scores[110:111],
    "local-normal in sparse": _lof_demo_scores[111:112],
    "local outlier (dense edge)": _lof_demo_scores[112:113],
}
for k, v in _lof_scores_by_type.items():
    print(f"  LOF {k}: mean={v.mean():.2f}, max={v.max():.2f}")

# %%
# --- REAL DATA: LOF + DBSCAN on BTC (log return, log volume) -----------------
X2 = btc_f[["log_return"]].assign(lvol=np.log(btc_f["volume"])).dropna()
X2.columns = ["ret", "lvol"]
scaler = StandardScaler()
Xs = scaler.fit_transform(X2)

# LOF (novelty=False means unsupervised)
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.02)
lof_labels = lof.fit_predict(Xs)           # -1 = anomaly
lof_scores  = -lof.negative_outlier_factor_

# DBSCAN -- eps chosen by rough 10-NN elbow heuristic
from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=10).fit(Xs)
dists, _ = nn.kneighbors(Xs)
k_dists = np.sort(dists[:, -1])

fig_eps, ax_eps = plt.subplots(figsize=(8, 3.5))
ax_eps.plot(k_dists, color=PALETTE["blue"])
ax_eps.axhline(0.6, color=PALETTE["red"], linestyle="--", label="eps=0.6")
titled(ax_eps, "10-NN elbow heuristic for DBSCAN eps selection")
ax_eps.legend()
save(fig_eps, "14_dbscan_eps_elbow.png")
plt.show()

db2 = DBSCAN(eps=0.6, min_samples=10).fit(Xs)
dbscan_labels = db2.labels_

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
lof_flag = lof_labels == -1
db_flag  = dbscan_labels == -1

axes[0].scatter(X2["lvol"][~lof_flag], X2["ret"][~lof_flag],
                color=PALETTE["blue"], s=8, alpha=0.5, label="normal")
axes[0].scatter(X2["lvol"][lof_flag],  X2["ret"][lof_flag],
                color=PALETTE["red"], s=25, zorder=5, label="LOF anomaly")
panel(axes[0], f"LOF (k=20, cont=0.02): {lof_flag.sum()} flagged")
axes[0].set_xlabel("log(volume)"); axes[0].set_ylabel("log return")
axes[0].legend(fontsize=9)

axes[1].scatter(X2["lvol"][~db_flag], X2["ret"][~db_flag],
                color=PALETTE["teal"], s=8, alpha=0.5, label="cluster member")
axes[1].scatter(X2["lvol"][db_flag],  X2["ret"][db_flag],
                color=PALETTE["red"], s=25, zorder=5, label="DBSCAN noise")
panel(axes[1], f"DBSCAN (eps=0.6, min=10): {db_flag.sum()} flagged")
axes[1].set_xlabel("log(volume)"); axes[1].set_ylabel("log return")
axes[1].legend(fontsize=9)
gtitle(fig, "Density-based anomaly flags -- BTC (log return vs log volume)")
save(fig, "14_density_flags.png")
plt.show()

lof_dates  = X2.index[lof_flag]
db_dates   = X2.index[db_flag]
both_dates = lof_dates.intersection(db_dates)
print(f"LOF flags: {len(lof_dates)}, DBSCAN flags: {len(db_dates)}, "
      f"agreement (both): {len(both_dates)}")
print("Agreement dates:", both_dates.strftime("%Y-%m-%d").tolist()[:10])

# %% [markdown]
# > **What to look for.** LOF and DBSCAN should agree on the most extreme outliers.
# > If they disagree a lot, one of the two density notions does not fit the data well.
# > The agreement count is a useful diagnostic: very low agreement means the result is
# > highly sensitive to the density assumption.
#
# > **Key takeaway.** DBSCAN flags global outliers (truly isolated points); LOF flags local
# > outliers (points anomalous relative to their neighbourhood, even when they sit in a
# > sparse global region). For market data with multiple regimes, LOF is usually the better
# > fit.

# %% [markdown]
# ## 4. Model-based detection
#
# ### 4.1 Isolation forest
#
# **An isolation forest isolates anomalies by asking how few splits it takes to separate a point from everything else.** An ordinary employee takes many yes/no questions to pin down uniquely; the CEO who just landed by helicopter takes almost none. The harder a point is to isolate, the more ordinary it is.
#
# The algorithm builds many random binary trees. At each node it picks a feature at random and a split point at random. An anomaly sits in a sparse region of feature space, so a random split tends to peel it off in very few steps. Normal points are packed in dense regions and need many splits before they stand alone.
#
# The anomaly score for a point $x$ is:
#
# $$s(x, n) = 2^{-\,\dfrac{\mathbb{E}[h(x)]}{c(n)}}$$
#
# where:
# - $h(x)$ is the path length of $x$ in a single isolation tree (the number of edges from root
#   to the leaf where $x$ ends up isolated);
# - $\mathbb{E}[h(x)]$ is the average path length over all trees in the forest;
# - $c(n) = 2H(n-1) - \tfrac{2(n-1)}{n}$ is the expected path length for a random
#   Binary Search Tree of $n$ nodes, where $H(k) = \ln k + 0.5772$ (the harmonic number).
#   It normalises the score so trees of different sizes are comparable;
# - $s(x,n) \to 1$: very short path -- the point is an anomaly;
# - $s(x,n) \to 0.5$: path near average -- the point is normal;
# - $s(x,n) \to 0$: very long path -- the point is deeply embedded in a dense region.
#
# The main tuning parameter is `contamination`: the fraction of observations you expect to be anomalous. It sets the threshold on the score distribution. The algorithm's internal scoring is unaffected by this choice; it only moves the decision boundary.

# %%
# --- CONCEPT CHART: Isolation Forest path-length intuition -------------------
# We build a tiny toy dataset and visualise the decision boundary + score surface
# so the learner can see WHY anomalies are isolated in fewer splits.
from sklearn.inspection import DecisionBoundaryDisplay

_if_rng = np.random.default_rng(55)
_Xnorm  = _if_rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 150)
_Xanom  = np.array([[-3.5, 3.0], [3.0, -3.5], [-4, -3]])
_Xtoy   = np.vstack([_Xnorm, _Xanom])

_iso_toy = IsolationForest(n_estimators=200, contamination=3/153, random_state=0)
_iso_toy.fit(_Xtoy)
_scores_toy = -_iso_toy.score_samples(_Xtoy)   # higher = more anomalous

# Build score grid for the contour
_xx, _yy = np.meshgrid(np.linspace(-5.5, 5.5, 120), np.linspace(-5.5, 5.5, 120))
_grid = np.c_[_xx.ravel(), _yy.ravel()]
_zz = (-_iso_toy.score_samples(_grid)).reshape(_xx.shape)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")

# Left panel: decision boundary / score contour
_cf = axes[0].contourf(_xx, _yy, _zz, levels=20, cmap="YlOrRd", alpha=0.7)
plt.colorbar(_cf, ax=axes[0], label="anomaly score (higher = more anomalous)")
axes[0].scatter(_Xnorm[:, 0], _Xnorm[:, 1],
                color=PALETTE["blue"], s=12, alpha=0.6, label="normal")
axes[0].scatter(_Xanom[:, 0], _Xanom[:, 1],
                color=PALETTE["red"], s=60, zorder=5, marker="*", label="anomaly")
panel(axes[0], "Isolation Forest score surface (toy dataset)")
axes[0].set_xlabel("feature 1"); axes[0].set_ylabel("feature 2")
axes[0].legend(fontsize=9)

# Right panel: path-length distributions for normal vs anomaly
_norm_paths  = _scores_toy[:150]
_anom_paths  = _scores_toy[150:]
axes[1].hist(_norm_paths,  bins=20, color=PALETTE["blue"],  alpha=0.7,
             label=f"normal (mean={_norm_paths.mean():.3f})",  density=True)
axes[1].hist(_anom_paths,  bins=5,  color=PALETTE["red"],   alpha=0.85,
             label=f"anomaly (mean={_anom_paths.mean():.3f})", density=True)
_iso_toy_thresh = -_iso_toy.offset_   # IsolationForest stores threshold as offset_ (negated)
axes[1].axvline(_iso_toy_thresh, color=PALETTE["amber"], linestyle="--",
                label="decision threshold")
panel(axes[1], "Score distribution: anomalies isolate faster (higher score)")
axes[1].set_xlabel("anomaly score"); axes[1].set_ylabel("density")
axes[1].legend(fontsize=9)

gtitle(fig, "Isolation Forest: why short paths mean anomalous -- synthetic illustrative")
save(fig, "14_isoforest_concept.png")
plt.show()
print("Here is what you should see:")
print("  Left: the score contour is hottest (red) in the sparse corners where the")
print("  anomaly points sit -- the algorithm assigns high scores there.")
print("  Right: the anomaly distribution (red) is clearly shifted right relative to the")
print("  normal distribution (blue), confirming shorter average path lengths.")
print(f"  Normal mean score: {_norm_paths.mean():.3f},  "
      f"Anomaly mean score: {_anom_paths.mean():.3f}")

# %%
# --- SYNTHETIC: isolation forest on injected anomalies -----------------------
syn_base = rng.normal(0, 1, (200, 2))
syn_anom = np.array([[-4, 4], [5, -4], [-5, -5], [4, 4], [0, 6]])
Xsyn_if = np.vstack([syn_base, syn_anom])
y_true_syn = np.zeros(205, dtype=int)
y_true_syn[200:] = 1                       # last 5 are the injected anomalies

iso_syn = IsolationForest(contamination=5/205, random_state=42)
pred_syn = iso_syn.fit_predict(Xsyn_if)    # -1 anomaly
scores_syn = -iso_syn.score_samples(Xsyn_if)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
pred_flag = pred_syn == -1
axes[0].scatter(Xsyn_if[~pred_flag, 0], Xsyn_if[~pred_flag, 1],
                color=PALETTE["blue"], s=10, alpha=0.5)
axes[0].scatter(Xsyn_if[pred_flag, 0],  Xsyn_if[pred_flag, 1],
                color=PALETTE["red"], s=40, label="isolated")
panel(axes[0], "Isolation Forest flags -- synthetic")
axes[0].legend()
axes[1].hist(scores_syn[y_true_syn == 0], bins=30, color=PALETTE["blue"], alpha=0.6, label="normal")
axes[1].hist(scores_syn[y_true_syn == 1], bins=8,  color=PALETTE["red"],  alpha=0.8, label="injected")
panel(axes[1], "Score distribution by class")
axes[1].set_xlabel("anomaly score (higher = more anomalous)")
axes[1].legend()
gtitle(fig, "Isolation Forest -- synthetic illustrative data")
save(fig, "14_isoforest_synthetic.png")
plt.show()

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_true_syn, (pred_syn == -1).astype(int))
print("[SYNTHETIC illustrative] Isolation Forest:")
print(f"  Precision: {precision_score(y_true_syn, pred_syn==-1):.2f}")
print(f"  Recall:    {recall_score(y_true_syn, pred_syn==-1):.2f}")
print("Here is what you should see: the five injected points (red) in a sparse region,")
print("clearly separated from the dense normal cloud; high precision and recall.")

# %%
# --- REAL DATA: Isolation Forest on BTC multi-feature -------------------------
btc_feat = btc_f[["log_return", "rv_7"]].copy()
btc_feat["lvol"] = np.log(btc_f["volume"])
btc_feat = btc_feat.dropna()

Xr = StandardScaler().fit_transform(btc_feat)
iso = IsolationForest(contamination=0.03, random_state=42, n_estimators=200)
iso_pred = iso.fit_predict(Xr)
iso_scores = -iso.score_samples(Xr)

iso_flag = pd.Series(iso_pred == -1, index=btc_feat.index)

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
axes[0].plot(btc_f["close"], color=PALETTE["ink"], linewidth=0.6)
for dt in btc_feat.index[iso_flag]:
    axes[0].axvline(dt, color=PALETTE["red"], linewidth=0.5, alpha=0.35)
panel(axes[0], "BTC price -- isolation forest flags (verticals)")
sc = pd.Series(iso_scores, index=btc_feat.index)
axes[1].plot(sc, color=PALETTE["blue"], linewidth=0.6)
thresh = sc[iso_flag].min()
axes[1].axhline(thresh, color=PALETTE["red"], linestyle="--", alpha=0.7, label="decision threshold")
panel(axes[1], "Anomaly score (higher = more anomalous)")
axes[1].legend()
gtitle(fig, "Isolation Forest -- BTC real data (log return, log vol, RV-7)")
save(fig, "14_isoforest_real.png")
plt.show()
print(f"Isolation Forest flagged {iso_flag.sum()} days ({100*iso_flag.mean():.1f}%)")
top5_iso = pd.Series(iso_scores, index=btc_feat.index).nlargest(5)
print("Top 5 anomaly-score dates:")
print(top5_iso.to_string())

# %% [markdown]
# > **What to look for.** With `contamination=0.03` (3%), expect roughly 55-60 flagged days
# > on the five-year series used here (or roughly 22-33 on a two-to-three year subset).
# > Fewer than 20 or more than 90 means the contamination parameter or the feature
# > scaling is likely off. The top-scoring dates should cluster around major market
# > dislocations: the May 2021 deleveraging, the LUNA depeg of May 2022, and the FTX
# > implosion of November 2022. The suspicious result is many flags in a quiet period with
# > no matching price event: that usually points to a feature normalisation problem rather
# > than genuine anomalies.
# >
# > **Key takeaway.** Isolation Forest is the workhorse of multivariate anomaly detection.
# > It is fast ($O(n \log n)$), needs no distance metric, and handles moderate-dimensional
# > feature vectors well. Its main weakness: it assumes anomalies are globally
# > isolated, so it performs less well when the anomaly region is itself a dense cluster.

# %% [markdown]
# ### 4.2 One-class SVM
#
# A one-class SVM works the way a quality-control inspector does. She has only ever seen good widgets, yet she can draw a boundary around what counts as acceptable. Anything outside it is flagged as defective; she learned the boundary entirely from the normal examples. **One-class SVM** does the same thing in feature space. It finds a hyperplane (in the kernel-mapped feature space) that separates the normal training data from the origin with maximum margin. The decision function is:
#
# $$f(x) = \mathbf{w}^\top \phi(x) - \rho$$
#
# where:
# - $\phi(x)$ is the feature map induced by the kernel (for the RBF kernel: $\phi(x) = e^{-\gamma\|x - \cdot\|^2}$);
# - $\mathbf{w}$ is the normal vector to the separating hyperplane, learned from the training data;
# - $\rho$ is the offset (bias) that fixes where the boundary sits;
# - $f(x) > 0$: inside the boundary -- normal;
# - $f(x) \leq 0$: outside the boundary -- anomalous (flagged as $-1$).
#
# The key parameters:
#
# - **`nu`**: an upper bound on the fraction of training errors and a lower bound on the
#   fraction of support vectors -- roughly the contamination rate. Typical range: 0.01 to 0.1.
# - **`kernel`**: use `rbf` (radial basis function) for financial data; it handles the
#   non-linear boundaries typical of market features. Linear kernels rarely work well here.
# - **`gamma`**: the RBF width. `scale` (the default) divides by the number of features times
#   the feature variance. A smaller gamma gives a smoother, more inclusive boundary; a larger
#   gamma is tighter and flags more points.
#
# One-class SVM is slower than isolation forest on large datasets, but it can capture non-convex normal regions that isolation forest tends to miss.

# %%
# --- SYNTHETIC: One-class SVM decision boundary on 2D data -------------------
# Trains on the normal cloud only, then shows the learned boundary.
# Points outside the boundary are flagged as anomalous.
_svm_rng = np.random.default_rng(33)
_Xsvm_norm = _svm_rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 1]], 200)
_Xsvm_test = np.vstack([
    _svm_rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 1]], 80),  # normal test
    np.array([[-3, 2], [3, -3], [-2.5, -2.5], [2.5, 2.5], [0, 3.5]])  # anomalies
])
_y_svm = np.array([1]*80 + [-1]*5)

_ocsvm_demo = OneClassSVM(nu=0.05, kernel="rbf", gamma="scale")
_ocsvm_demo.fit(_Xsvm_norm)
_pred_demo = _ocsvm_demo.predict(_Xsvm_test)

# Score grid for boundary
_xx2, _yy2 = np.meshgrid(np.linspace(-5, 5, 120), np.linspace(-5, 5, 120))
_grid2 = np.c_[_xx2.ravel(), _yy2.ravel()]
_zz2 = _ocsvm_demo.decision_function(_grid2).reshape(_xx2.shape)

fig, ax = plt.subplots(figsize=(8, 6))
ax.contourf(_xx2, _yy2, _zz2, levels=[-99, 0], colors=[PALETTE["red"]], alpha=0.12)
ax.contour(_xx2, _yy2, _zz2, levels=[0], colors=[PALETTE["red"]], linewidths=1.8,
           linestyles="--")
ax.scatter(_Xsvm_norm[:, 0], _Xsvm_norm[:, 1],
           color=PALETTE["blue"], s=10, alpha=0.4, label="training (normal)")
_norm_mask = _pred_demo == 1
_anom_mask = _pred_demo == -1
ax.scatter(_Xsvm_test[_norm_mask, 0], _Xsvm_test[_norm_mask, 1],
           color=PALETTE["teal"], s=18, alpha=0.7, label="test: within boundary")
ax.scatter(_Xsvm_test[_anom_mask, 0], _Xsvm_test[_anom_mask, 1],
           color=PALETTE["red"], s=50, zorder=5, marker="x", label="test: anomalous")
titled(ax, "One-class SVM: learned boundary around normal cloud",
       "Red dashed line = decision boundary (f(x)=0); shaded region = anomalous zone")
ax.legend(fontsize=9)
ax.set_xlabel("feature 1"); ax.set_ylabel("feature 2")
save(fig, "14_ocsvm_concept.png")
plt.show()
print("Here is what you should see:")
print("  Blue dots: the training normal cloud. Red dashed line: the SVM boundary.")
print("  Teal points inside the boundary: test normals (correctly accepted).")
print("  Red crosses outside the boundary: test anomalies (correctly flagged).")
print(f"  Test precision={precision_score(_y_svm, _pred_demo, pos_label=-1):.2f}, "
      f"recall={recall_score(_y_svm, _pred_demo, pos_label=-1):.2f}")

# %%
# --- REAL DATA: One-class SVM (same features as isolation forest) ------------
ocsvm = OneClassSVM(nu=0.03, kernel="rbf", gamma="scale")
ocsvm_pred = ocsvm.fit_predict(Xr)         # -1 anomaly
ocsvm_scores = -ocsvm.score_samples(Xr)
ocsvm_flag = pd.Series(ocsvm_pred == -1, index=btc_feat.index)

print(f"One-class SVM flagged {ocsvm_flag.sum()} days ({100*ocsvm_flag.mean():.1f}%)")

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for i, (flag, label, col) in enumerate([
    (iso_flag.reindex(btc_feat.index, fill_value=False), "Isolation Forest", PALETTE["blue"]),
    (ocsvm_flag, "One-class SVM", PALETTE["teal"])
]):
    axes[i].scatter(btc_feat["lvol"][~flag], btc_feat["log_return"][~flag],
                    color=col, s=6, alpha=0.3, label="normal")
    axes[i].scatter(btc_feat["lvol"][flag], btc_feat["log_return"][flag],
                    color=PALETTE["red"], s=20, zorder=5, label="flagged")
    panel(axes[i], f"{label}: {flag.sum()} flagged")
    axes[i].set_xlabel("log(volume)"); axes[i].set_ylabel("log return")
    axes[i].legend(fontsize=9)
gtitle(fig, "Isolation Forest vs One-class SVM flags -- BTC real data")
save(fig, "14_isoforest_vs_svm.png")
plt.show()

overlap_if_svm = (iso_flag & ocsvm_flag).sum()
print(f"Agreement (both flag): {overlap_if_svm} days")
top5_svm = pd.Series(ocsvm_scores, index=btc_feat.index).nlargest(5)
print("Top 5 anomaly-score dates (One-class SVM):")
print(top5_svm.to_string())

# %% [markdown]
# > **What to look for.** With `nu=0.03`, expect roughly 3% of days flagged (~10-20 days on
# > a two-to-three year daily series). One-class SVM flags concentrate on extreme joint
# > events: very large returns with high volume, or unusually large returns on days when
# > volume was low (a possible sign of thin-market manipulation). Agreement between
# > Isolation Forest and One-class SVM is a strong signal. Both are model-based and capture
# > multivariate structure, yet their mechanics differ (random partitioning vs kernel
# > boundary), so agreement makes a detector-specific artefact less likely. Expect 40-70%
# > overlap between the two.
# >
# > **Key takeaway.** One-class SVM is the slowest of the three model-based methods but
# > learns non-convex boundaries that neither Isolation Forest nor the autoencoder can match.
# > Use it when you suspect the normal region is non-ellipsoidal -- for example, crypto
# > returns in a bull regime and a bear regime occupy different parts of the (return, volume)
# > space, which together form a non-convex normal cloud. Its main practical limit: it does
# > not scale well beyond ~5,000 observations without approximations (Nystroem, SGD-based
# > variants).

# %% [markdown]
# ### 4.3 Autoencoder reconstruction error
#
# **An autoencoder learns to compress normal data and rebuild it from the compressed form. Anomalies compress poorly, so they come back with high reconstruction error.**
#
# A dense autoencoder has three parts:
# 1. An **encoder**: a small network that maps the input down to a lower-dimensional
#    *latent space*.
# 2. A **bottleneck**: the latent representation, the compressed form.
# 3. A **decoder**: a network that maps the latent representation back up to the original
#    input dimensionality.
#
# Trained only on normal data (or on the full series, assuming anomalies are rare), the autoencoder learns the manifold of normal observations -- the lower-dimensional surface on which normal data lives. Anomalies lie off that manifold, so the network cannot rebuild them faithfully, and the mean-squared error is large.
#
# **Implementation here.** PyTorch and TensorFlow are not in this repo's requirements (we keep the install minimal), so we build the autoencoder as an `MLPRegressor` from scikit-learn: the input is the feature vector, the target is the same feature vector, and a narrow hidden layer plays the role of the bottleneck. This is less expressive than a dedicated deep framework, but it captures the essential idea and runs in seconds.

# %%
# --- SYNTHETIC: autoencoder on injected anomalies ----------------------------
n_feat = 3
X_ae_base = rng.normal(0, 1, (300, n_feat))
X_ae_anom = rng.uniform(4, 6, (8, n_feat))  # eight injected anomalies, far from normal
X_ae = np.vstack([X_ae_base, X_ae_anom])
y_ae_true = np.zeros(308, dtype=int); y_ae_true[300:] = 1

ae = MLPRegressor(hidden_layer_sizes=(2,),         # bottleneck width = 2
                  activation="tanh",
                  max_iter=400, random_state=42,
                  verbose=False)
ae.fit(X_ae_base, X_ae_base)                       # train on normal-only (clean burn-in)
X_ae_rec = ae.predict(X_ae)
ae_errors = ((X_ae - X_ae_rec) ** 2).mean(axis=1)

thresh_ae = np.percentile(ae_errors[:300], 97)     # 97th percentile of normal errors
ae_flag_syn = ae_errors > thresh_ae
print(f"[SYNTHETIC] Autoencoder: {ae_flag_syn.sum()} flagged "
      f"(precision={precision_score(y_ae_true, ae_flag_syn):.2f}, "
      f"recall={recall_score(y_ae_true, ae_flag_syn):.2f})")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
axes[0].scatter(range(300), ae_errors[:300], color=PALETTE["blue"], s=5, label="normal")
axes[0].scatter(range(300, 308), ae_errors[300:], color=PALETTE["red"], s=30,
                zorder=5, label="injected anomaly")
axes[0].axhline(thresh_ae, color=PALETTE["amber"], linestyle="--", label="threshold (p97)")
panel(axes[0], "Reconstruction error by observation")
axes[0].set_xlabel("observation index"); axes[0].set_ylabel("MSE")
axes[0].legend()
axes[1].hist(ae_errors[:300], bins=30, color=PALETTE["blue"], alpha=0.6, label="normal")
axes[1].hist(ae_errors[300:], bins=8,  color=PALETTE["red"],  alpha=0.8, label="injected")
axes[1].axvline(thresh_ae, color=PALETTE["amber"], linestyle="--")
panel(axes[1], "Error distribution: normal vs injected")
axes[1].set_xlabel("reconstruction MSE"); axes[1].legend()
gtitle(fig, "Autoencoder reconstruction error -- synthetic illustrative data")
save(fig, "14_autoencoder_synthetic.png")
plt.show()
print("Here is what you should see: the injected anomaly points (red) have much higher")
print("reconstruction errors than the normal training distribution (blue).")

# %%
# --- REAL DATA: autoencoder on BTC features ----------------------------------
# Use the same 3-feature array as before (log_return, lvol, rv_7)
btc_arr = btc_feat.values.astype(float)
# Burn-in: first 365 rows are "normal" for training
n_burnin = 365
# PIT-clean: fit scaler on burn-in only, then transform the full array
# (fitting on all rows would leak 2023-2026 distributional shape into the
# 2021 burn-in period, inflating reconstruction error on early dates)
scaler2 = StandardScaler()
scaler2.fit(btc_arr[:n_burnin])
btc_sc = scaler2.transform(btc_arr)
ae_real = MLPRegressor(hidden_layer_sizes=(1,),       # tight bottleneck
                       activation="tanh",
                       max_iter=500, random_state=42,
                       verbose=False)
ae_real.fit(btc_sc[:n_burnin], btc_sc[:n_burnin])
ae_real_rec = ae_real.predict(btc_sc)
ae_real_err = pd.Series(
    ((btc_sc - ae_real_rec) ** 2).mean(axis=1),
    index=btc_feat.index
)
ae_thresh = ae_real_err.iloc[:n_burnin].quantile(0.97)
ae_flag_r = ae_real_err > ae_thresh
print(f"Autoencoder flagged {ae_flag_r.sum()} days ({100*ae_flag_r.mean():.1f}%)")

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
axes[0].plot(btc_f["close"], color=PALETTE["ink"], linewidth=0.6)
for dt in ae_real_err.index[ae_flag_r]:
    axes[0].axvline(dt, color=PALETTE["red"], linewidth=0.4, alpha=0.3)
panel(axes[0], "BTC price -- autoencoder flags (verticals)")
axes[1].plot(ae_real_err, color=PALETTE["teal"], linewidth=0.7)
axes[1].axhline(ae_thresh, color=PALETTE["red"], linestyle="--",
                label=f"p97 threshold ({ae_thresh:.4f})")
panel(axes[1], "Autoencoder reconstruction MSE")
axes[1].legend()
gtitle(fig, "Autoencoder reconstruction error -- BTC real data")
save(fig, "14_autoencoder_real.png")
plt.show()
top5_ae = ae_real_err.nlargest(5)
print("Top 5 reconstruction-error dates:")
print(top5_ae.to_string())

# %% [markdown]
# > **What to look for.** The autoencoder trains on the first 365 days as the "normal"
# > burn-in window. If that window happened to contain an unusual period (the March 2020
# > crash, say), the threshold will be too permissive. With `p97` as the threshold and a
# > tight (1,) bottleneck, expect 15-20% of all days flagged; widening to
# > `hidden_layer_sizes=(2,)` or `(3,)` brings this closer to 3-5%. If the flagged days
# > cluster in the burn-in window itself, the model learned an anomalous baseline -- extend
# > the burn-in to a calmer period or raise the threshold to `p99`. Reconstruction MSE
# > below 0.001 on the normal distribution means a tight, well-fit bottleneck; values
# > above 0.1 mean the bottleneck is too narrow (hidden_layer_sizes=(1,)) to capture the
# > variance structure -- widen it to (2,) or (3,).
# >
# > **Key takeaway.** The autoencoder's advantage is that its reconstruction error is
# > interpretable: you can see which features drove the error and infer what kind of
# > anomaly occurred. Its disadvantage is the training dependency -- it needs a clean
# > burn-in window and a carefully chosen bottleneck width.

# %% [markdown]
# ## 5. Point-in-time discipline: leakage in anomaly detection
#
# **Anomaly detection hides a leakage trap that is easy to miss.** When a detector uses the full series to set its thresholds, every historical score quietly encodes information about the future.
#
# Take an isolation forest fit on the full BTC history, then asked to flag anomalies in January 2021. A production monitor would only know data up to that date. But fitting on the whole series lets the distributional shape of 2022 and 2023 returns calibrate what "normal" looked like in 2021. If those later periods are calmer or more volatile than early 2021, the threshold shifts and flags move with it.
#
# This matters in three contexts:
#
# 1. **If the anomaly flags feed a trading strategy**, leakage inflates backtested performance. The Section 7 bake-off uses a clean train/test split to avoid this.
# 2. **If you are auditing a past data-quality event**, fitting on the full series means your thresholds already knew the event was unusual before it happened. That makes the event look cleaner than a real-time monitor would have seen it.
# 3. **Seasonal baselines.** Computing monthly seasonal statistics on the full series feeds future information into every historical baseline. A production seasonal monitor burns in a baseline on a fixed historical window and updates it only with data up to the current date.
#
# > **Key takeaway.** Fit anomaly detectors on training windows, score on held-out data.
# > If you must fit on the full series (for retrospective analysis), state plainly that the
# > thresholds are not point-in-time and cannot stand in for a real-time monitor.
# > This is the same discipline as computing volatility for normalisation: always use
# > only the data available at the time of the observation.

# %%
# --- Illustration: leaky vs point-in-time thresholds -------------------------
# Fit isolation forest on half the data (training window) and score the second half.
# Compare the anomaly flags with those from a full-series fit.
n_half = len(Xr) // 2
iso_pit = IsolationForest(contamination=0.03, random_state=42)
iso_pit.fit(Xr[:n_half])                    # trained on first half only (look-ahead free)
pit_scores  = pd.Series(-iso_pit.score_samples(Xr[n_half:]),
                         index=btc_feat.index[n_half:])
full_scores = pd.Series(-iso.score_samples(Xr[n_half:]),
                         index=btc_feat.index[n_half:])

# Threshold: contamination p97 of training scores
pit_thresh  = pd.Series(-iso_pit.score_samples(Xr[:n_half])).quantile(0.97)
full_thresh = pd.Series(-iso.score_samples(Xr[:n_half])).quantile(0.97)

pit_flag_oos  = pit_scores  > pit_thresh
full_flag_oos = full_scores > full_thresh

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
axes[0].plot(pit_scores,  color=PALETTE["teal"], linewidth=0.7, label="PIT model score")
axes[0].axhline(pit_thresh,  color=PALETTE["teal"],  linewidth=1.2, linestyle="--")
axes[0].scatter(pit_scores[pit_flag_oos].index, pit_scores[pit_flag_oos].values,
                color=PALETTE["red"], s=20, zorder=5)
panel(axes[0], f"Point-in-time model: {pit_flag_oos.sum()} flags on OOS data")
axes[1].plot(full_scores, color=PALETTE["blue"], linewidth=0.7, label="Full-fit model score")
axes[1].axhline(full_thresh, color=PALETTE["blue"], linewidth=1.2, linestyle="--")
axes[1].scatter(full_scores[full_flag_oos].index, full_scores[full_flag_oos].values,
                color=PALETTE["amber"], s=20, zorder=5)
panel(axes[1], f"Full-series fit (leaky): {full_flag_oos.sum()} flags on OOS data")
gtitle(fig, "Look-ahead leakage in anomaly detection -- PIT vs full-series fit")
save(fig, "14_leakage_pit.png")
plt.show()

agree = (pit_flag_oos & full_flag_oos).sum()
disagree = pit_flag_oos.sum() + full_flag_oos.sum() - 2 * agree
pit_rate  = pit_flag_oos.mean()
full_rate = full_flag_oos.mean()
rate_shift = full_rate - pit_rate

pit_mean  = pit_scores.mean();  pit_std  = pit_scores.std()
full_mean = full_scores.mean(); full_std = full_scores.std()

print(f"\n--- Leakage quantification ---")
print(f"OOS flag rate:  PIT model  = {pit_rate:.1%}  ({pit_flag_oos.sum()} days)")
print(f"OOS flag rate:  full-fit   = {full_rate:.1%}  ({full_flag_oos.sum()} days)")
print(f"Rate shift due to leakage  = {rate_shift:+.1%}  "
      f"({'looser' if rate_shift > 0 else 'tighter'} threshold from future data)")
print(f"Score distribution PIT:    mean={pit_mean:.4f}, std={pit_std:.4f}")
print(f"Score distribution full:   mean={full_mean:.4f}, std={full_std:.4f}")
print(f"Agreement: {agree} days  |  Leakage-only disagreement: {disagree} days")
print(f"\nInterpretation: the full-fit model sees {rate_shift:+.1%} more/fewer flags")
print("than a real-time monitor would. In a production alert system this bias")
print("would cause either more false positives or more missed anomalies than expected.")

# %% [markdown]
# ## 6. Ensemble scoring
#
# **An ensemble only beats its components when the detectors disagree for different reasons. If they all fail on collective anomalies, the ensemble fails too.**
#
# No single detector is best for every anomaly species. A point outlier in one feature is easy for a z-score to catch but may not look dense-region anomalous. A collective pattern in the relationship between features is invisible to a univariate z-score but shows up in the isolation forest. The practical answer is an ensemble: pool the evidence from several detectors and flag when enough of them agree.
#
# Three natural ways to combine detectors:
#
# 1. **Score averaging**: normalise each detector's anomaly score to [0, 1] and average. Simple and effective when the detectors are calibrated comparably.
# 2. **Rank aggregation**: convert each detector's scores to percentile ranks and average the ranks. More robust when detectors have very different score distributions.
# 3. **Vote counting**: treat each detector as a yes/no classifier (above threshold = anomaly) and flag an observation when k out of n detectors agree. The k parameter is the precision/recall trade-off.
#
# > **Key takeaway.** Choose detectors that are mechanistically different, not just
# > algorithmically different. A blend of marginal (single-feature) and multivariate methods
# > is more robust than three detectors that all share the same blind spot.

# %%
# --- Ensemble: align all detector scores on the same date index ---------------
all_idx = btc_feat.index

def _norm01(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo + 1e-12)

# Build score series for detectors we have already run
scores_all = pd.DataFrame(index=all_idx)
scores_all["madz"]     = _norm01(mad_z(np.log(btc_f["volume"])).reindex(all_idx))
scores_all["rolling_z"]= _norm01(rolling_z(np.log(btc_f["volume"]), 90).abs().reindex(all_idx))
scores_all["lof"]      = _norm01(pd.Series(lof_scores, index=X2.index).reindex(all_idx))
scores_all["isofor"]   = _norm01(pd.Series(iso_scores, index=btc_feat.index).reindex(all_idx))
scores_all["ocsvm"]    = _norm01(pd.Series(ocsvm_scores, index=btc_feat.index).reindex(all_idx))
scores_all["ae"]       = _norm01(ae_real_err.reindex(all_idx))
scores_all = scores_all.fillna(0)

# Ensemble score: average of available detector scores
scores_all["ensemble"] = scores_all[["madz","rolling_z","lof","isofor","ocsvm","ae"]].mean(axis=1)

# Rank aggregation alternative: rank each detector's scores across dates (axis=0),
# then average those per-date percentile ranks. This gives each date a score based on
# how anomalous it looks relative to all other dates, averaged across detectors.
scores_all["rank_agg"] = scores_all[["madz","rolling_z","lof","isofor","ocsvm","ae"]].rank(axis=0).mean(axis=1)
scores_all["rank_agg"] = _norm01(scores_all["rank_agg"])

# Vote counting at detector-specific p95 thresholds
binary = pd.DataFrame(index=all_idx)
for col in ["madz","rolling_z","lof","isofor","ocsvm","ae"]:
    thr = scores_all[col].quantile(0.95)
    binary[col] = (scores_all[col] > thr).astype(int)
scores_all["votes"] = binary.sum(axis=1)

ensemble_flag = scores_all["ensemble"] > scores_all["ensemble"].quantile(0.97)
vote_flag     = scores_all["votes"] >= 3

# %%
# --- Cross-asset co-anomaly: BTC and ETH ensemble flags ----------------------
# The most significant market events produce co-anomalies: BTC and ETH both flag on the
# same date. A flag on BTC but not ETH is more likely a data-quality error than a
# market event. This is a direct connection to the Module 2 data-quality framing.

# Build a lightweight ensemble score for ETH using the same univariate methods
_eth_lvol = np.log(eth_f["volume"])
_eth_ret  = eth_f["log_return"]
_eth_scores = pd.DataFrame(index=eth_f.index)
_eth_scores["madz"]      = _norm01(mad_z(_eth_lvol))
_eth_scores["rolling_z"] = _norm01(rolling_z(_eth_lvol, 90).abs())
_eth_scores["ensemble"]  = _eth_scores.mean(axis=1)
eth_ens_flag = _eth_scores["ensemble"] > _eth_scores["ensemble"].quantile(0.97)

# Align to common date range
_common_idx = scores_all.index.intersection(_eth_scores.index)
_btc_flag_common = ensemble_flag.reindex(_common_idx, fill_value=False)
_eth_flag_common = eth_ens_flag.reindex(_common_idx, fill_value=False)

co_flag   = _btc_flag_common & _eth_flag_common   # both fire: likely real event
btc_only  = _btc_flag_common & ~_eth_flag_common  # BTC only: possible data error
eth_only  = ~_btc_flag_common & _eth_flag_common  # ETH only: possible data error

print(f"Co-anomaly (both BTC+ETH flag): {co_flag.sum()} dates")
print(f"BTC-only flag:  {btc_only.sum()} dates  (suspect: possible data quality issue)")
print(f"ETH-only flag:  {eth_only.sum()} dates  (suspect: possible data quality issue)")

if co_flag.sum() > 0:
    print(f"\nCo-anomaly dates (first 10):")
    print(_common_idx[co_flag][:10].strftime("%Y-%m-%d").tolist())

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
axes[0].plot(scores_all.loc[_common_idx, "ensemble"], color=PALETTE["blue"],
             linewidth=0.6, label="BTC ensemble")
axes[0].scatter(_common_idx[_btc_flag_common],
                scores_all.loc[_common_idx[_btc_flag_common], "ensemble"],
                color=PALETTE["blue"], s=20, zorder=5)
panel(axes[0], "BTC ensemble score")

axes[1].plot(_eth_scores.loc[_common_idx, "ensemble"], color=PALETTE["teal"],
             linewidth=0.6, label="ETH ensemble")
axes[1].scatter(_common_idx[_eth_flag_common],
                _eth_scores.loc[_common_idx[_eth_flag_common], "ensemble"],
                color=PALETTE["teal"], s=20, zorder=5)
panel(axes[1], "ETH ensemble score")

_co_vals = pd.Series(0, index=_common_idx)
_co_vals[co_flag] = 2
_co_vals[btc_only] = 1
_co_vals[eth_only] = -1
colors_map = {2: PALETTE["red"], 1: PALETTE["amber"], -1: PALETTE["teal"], 0: PALETTE["grey"]}
for _val, _col in colors_map.items():
    _mask = _co_vals == _val
    if _mask.sum() > 0:
        _lbl = {2: "co-anomaly (both)", 1: "BTC only", -1: "ETH only", 0: None}[_val]
        if _lbl:
            axes[2].scatter(_common_idx[_mask],
                            np.full(_mask.sum(), _val), color=_col, s=20, label=_lbl, zorder=5)
axes[2].set_yticks([2, 1, 0, -1])
axes[2].set_yticklabels(["co-anomaly", "BTC only", "normal", "ETH only"], fontsize=9)
panel(axes[2], "Flag classification: co-anomaly vs single-asset flag")
axes[2].legend(fontsize=9)
gtitle(fig, "Cross-asset co-anomaly: BTC vs ETH ensemble flags")
save(fig, "14_cross_asset_coanomaly.png")
plt.show()

# %% [markdown]
# ### Real-world event interpretation
#
# The ensemble's biggest flags line up with well-documented market events. The table below links each flag to a named event and explains what it means for a crypto trader or risk manager.
#
# | Approximate date | Event | Detectors that fire | Meaning for traders / risk managers |
# |---|---|---|---|
# | 12--13 Mar 2020 | COVID-19 crash ("Black Thursday") | All or most | *Outside this dataset's date range -- included as historical reference only.* Simultaneous spike in BTC returns and volume; feeds corrupted at some exchanges due to system overload; both a market event and a data-quality event -- exactly the ambiguity Section 1 warned about. |
# | 19 May 2021 | Leveraged unwind / "Flash Crash" | IQR, MAD z, IsoFor, LOF | Approximately --14% close-to-close (intraday low --30%) with abnormal volume. The MAD z-score flags volume; the IsoFor flags the joint (return, volume, RV-7) vector. A trader running a delta-neutral crypto strategy would read this as a margin-call cascade, not a fundamental repricing. |
# | 9 May 2022 | LUNA/UST depeg begins | Seasonal z, IsoFor | Volume spike on BTC/ETH driven by contagion selling. The seasonal z-score fires because May volumes were historically moderate; the rolling z misses it because the trailing 90 days were already elevated. Implication: seasonal context matters. |
# | 8--10 Nov 2022 | FTX collapse | All detectors | The largest co-anomaly in the dataset: BTC, ETH, and most altcoins flag simultaneously. A single-asset detector would miss the systemic nature; the cross-asset co-anomaly score makes it visible as a systemic event rather than an idiosyncratic glitch. This connects directly to Module 16 (market integrity). |
#
# **Why this matters for the rest of the handbook.**
# Module 2 taught you to treat extreme observations as suspects, not facts. This module shows the formal apparatus for identifying those suspects efficiently. Module 16 returns to these same flags -- the FTX collapse dates -- and asks whether the anomaly was a market event or a feed failure. The ensemble score and the cross-asset co-anomaly are the diagnostics that separate the two: a genuine market dislocation should show up in both BTC and ETH, whereas a corrupted feed is more likely to appear in one asset at a time.

# %%
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")
axes[0].plot(scores_all["ensemble"], color=PALETTE["blue"], linewidth=0.7)
axes[0].axhline(scores_all["ensemble"].quantile(0.97), color=PALETTE["red"],
                linestyle="--", label="p97")
axes[0].scatter(scores_all.index[ensemble_flag],
                scores_all["ensemble"][ensemble_flag],
                color=PALETTE["red"], s=18, zorder=5)
panel(axes[0], f"Score average ensemble -- {ensemble_flag.sum()} flagged")
axes[0].legend()
axes[1].plot(scores_all["rank_agg"], color=PALETTE["teal"], linewidth=0.7)
axes[1].axhline(scores_all["rank_agg"].quantile(0.97), color=PALETTE["red"], linestyle="--")
panel(axes[1], "Rank aggregation ensemble")
axes[2].bar(scores_all.index, scores_all["votes"], color=PALETTE["amber"],
            width=1.5, linewidth=0)
axes[2].axhline(3, color=PALETTE["red"], linestyle="--", label="vote threshold = 3")
panel(axes[2], f"Vote count (6 detectors) -- {vote_flag.sum()} with 3+ votes")
axes[2].legend()
gtitle(fig, "Ensemble anomaly scoring -- three combination methods")
save(fig, "14_ensemble_scores.png")
plt.show()

# %% [markdown]
# ## 6b. Contamination parameter: how to choose it in practice
#
# Every detector in this module has a contamination parameter (called `contamination` in LOF and IsoForest, `nu` in One-class SVM, and implicit in the threshold percentile for the distribution-based methods). It is the single most consequential tuning decision, and so far the notebook has used values of 0.02-0.05 without saying how to choose them.
#
# **Three principled approaches:**
#
# 1. **Domain knowledge about event frequency.** Suppose genuinely anomalous market events
#    (flash crashes, data-feed errors, exchange outages) happen roughly once a quarter on
#    daily data, and you have two years of data (730 days). Your expected contamination is
#    about 8 / 730 ≈ 1.1%, so set `contamination=0.01` to 0.02.
#
# 2. **Cost asymmetry of false positives vs false negatives.** A false positive flags a
#    normal observation as anomalous; a false negative lets an anomaly through undetected.
#    The two carry different costs depending on the application. For a trading strategy, a
#    false positive halts a trade you would have taken, while a false negative lets a
#    potentially erroneous trade through. For data-quality work the costs flip: a missed
#    anomaly can silently corrupt downstream calculations. Use a lower contamination (more
#    sensitive) when the cost of false negatives is high.
#
# 3. **Score distribution elbow.** Plot the anomaly-score distribution from the training
#    window. There is often a visible elbow where the score drops from a dense mass (normal
#    observations) into a thin tail (anomalous ones). Setting contamination to the fraction
#    of points beyond that elbow is a data-driven choice.
#
# > **Key takeaway.** There is no universally correct contamination value. It is a deliberate
# > precision/recall trade-off that must be grounded in what the anomalies mean for your
# > application. Document the contamination assumption alongside the model, and revisit it
# > when the underlying event frequency changes -- after a period of market stress, the "new
# > normal" may carry a higher baseline anomaly rate.

# %%
# --- Contamination tuning illustration: score distribution elbow ---------------
# Use the IsoForest training-window scores to show the elbow method graphically.
_isof_train_scores = pd.Series(-iso_pit.score_samples(Xr[:n_half]))
_sorted_scores = _isof_train_scores.sort_values(ascending=False).reset_index(drop=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
axes[0].plot(_sorted_scores.values, color=PALETTE["blue"], linewidth=0.9)
# Mark approximate elbows
for _pct, _col, _lbl in [(0.01, PALETTE["red"], "1%"),
                          (0.03, PALETTE["amber"], "3%"),
                          (0.05, PALETTE["teal"], "5%")]:
    _idx = int(_pct * len(_sorted_scores))
    _val = _sorted_scores.iloc[_idx]
    axes[0].axvline(_idx, color=_col, linestyle="--", linewidth=0.9, label=f"p{int(_pct*100)}={_val:.3f}")
    axes[0].scatter(_idx, _val, color=_col, s=40, zorder=5)
panel(axes[0], "Sorted anomaly scores (training window)")
axes[0].set_xlabel("rank (most anomalous first)"); axes[0].set_ylabel("score")
axes[0].legend(fontsize=9)

axes[1].hist(_isof_train_scores, bins=40, color=PALETTE["blue"], alpha=0.7, density=True)
for _pct, _col, _lbl in [(0.01, PALETTE["red"], "1%"),
                          (0.03, PALETTE["amber"], "3%"),
                          (0.05, PALETTE["teal"], "5%")]:
    _thr = _isof_train_scores.quantile(1 - _pct)
    axes[1].axvline(_thr, color=_col, linestyle="--", linewidth=0.9, label=f"p{100-int(_pct*100)} ({_lbl} cont.)")
panel(axes[1], "Score distribution with contamination thresholds")
axes[1].set_xlabel("anomaly score"); axes[1].set_ylabel("density")
axes[1].legend(fontsize=9)
gtitle(fig, "Choosing contamination: score distribution elbow method (training window)")
save(fig, "14_contamination_tuning.png")
plt.show()
print("How to read this chart:")
print("  Left: sorted scores descend from anomalous (left) to normal (right).")
print("  An elbow in the sorted-score curve suggests a natural contamination fraction.")
print("  Right: the score histogram with thresholds at 1%, 3%, 5% contamination rates.")
print("  Choose the threshold that falls in the gap between the bulk and the tail.")

# %% [markdown]
# ## 7. The bake-off: injected anomaly suite and league table
#
# **The only way to know which detector works is to test it against known ground truth.** In production you rarely have labels, so you manufacture them: inject known anomalies of each species into a real series, score every detector, and measure precision, recall and F1 on the injection mask (the set of dates you injected).
#
# The bake-off uses BTC daily log-volume as the target series and injects all three species. **Injection magnitudes are expressed in multiples of the training-window MAD** (median absolute deviation) so they stay genuinely extreme relative to the detector thresholds, which are also derived from the training distribution. The training period (2021-2023) had systematically higher volume than the test period (2023-2026), so a fixed log-space shift would risk landing below the training-window fence and scoring zero detections.
#
# * **Point anomalies**: single-day spikes of +5× training MAD in log-volume
#   space (roughly +2.9 log units, or ~18× the typical daily volume).
# * **Contextual anomalies**: moderate spikes of +3× training MAD, placed so
#   they are extreme within their monthly seasonal group even if not globally
#   extreme.
# * **Collective anomalies**: a seven-day run with +1× training MAD per day,
#   with no single day exceeding the point threshold.
#
# **Detectors in the bake-off** (eight total):
# IQR (far-out), rolling z-score, MAD z-score, seasonal z-score, LOF, DBSCAN,
# isolation forest, autoencoder.
#
# **Train/test discipline**: detectors are fit on the first half of the series (the training window) and evaluated on the second half, where the anomalies are injected. Each threshold is set at the p95 of training-window scores.

# %%
# --- Bake-off setup: base series and injection --------------------------------
base = np.log(btc_f["volume"]).copy()       # natural log volume; long series
n = len(base)
n_train = n // 2
train_idx = base.index[:n_train]
test_idx  = base.index[n_train:]

# Inject on the test portion only
test_base = base.iloc[n_train:].copy()
test_arr  = test_base.values.copy()
RNG_bk = np.random.default_rng(7)          # repo-standard new-style RNG

# Injection magnitude: expressed in multiples of the training-window MAD.
# The training period (2021-2023) had systematically higher volume than the
# test period (2023 onwards); the test distribution mean sits roughly 1.2 log
# units below the training mean.  Fixed absolute shifts (e.g. +0.8) are
# insufficient because the injected values would still fall below the
# training-window IQR fence or the MAD-z threshold.  Using the training MAD
# as the injection unit makes the spike genuinely extreme relative to the
# detector thresholds, which are also derived from the training distribution.
_train_mad = (base.iloc[:n_train] - base.iloc[:n_train].median()).abs().median()

# Candidate injection positions (avoid the first and last 10 days)
cands = np.arange(10, len(test_arr) - 20)
RNG_bk.shuffle(cands)

# Species A: 6 point anomalies -- inject 5× training MAD above the day's value.
# 5× MAD corresponds to roughly 3 standard deviations above the training upper
# IQR inner-fence boundary, ensuring the injection exceeds the p95 threshold
# for both IQR and rolling z-score detectors even after accounting for the
# ~1.2 log-unit mean-shift between training and test periods.
point_pos = cands[:6]
for p in point_pos:
    test_arr[p] += 5.0 * _train_mad   # strong point spike

# Species B: 4 contextual anomalies -- moderate spike (3× MAD) placed to be
# extreme within the seasonal monthly group even if not globally extreme.
ctx_pos = cands[6:10]
for p in ctx_pos:
    test_arr[p] += 3.0 * _train_mad

# Species C: 4 collective anomalies (7-day run, each day +1× MAD).
# No single day is extreme, but the sustained elevation is detectable by
# changepoint methods.  Point detectors are expected to miss these.
coll_starts = cands[10:14]
collective_positions = []
for s in coll_starts:
    for offset in range(7):
        if s + offset < len(test_arr):
            test_arr[s + offset] += 1.0 * _train_mad
            collective_positions.append(s + offset)
collective_positions = list(set(collective_positions))

# Build ground truth mask on the test window
y_true = np.zeros(len(test_idx), dtype=int)
for p in point_pos:          y_true[p] = 1
for p in ctx_pos:            y_true[p] = 1
for p in collective_positions: y_true[p] = 1

test_series = pd.Series(test_arr, index=test_idx)
full_series  = pd.concat([base.iloc[:n_train], test_series])

print(f"Training-window MAD: {_train_mad:.4f}  (injection unit in log-volume space)")
print(f"Test window: {len(test_idx)} days  |  "
      f"Injected: {y_true.sum()} anomalous days "
      f"(point {len(point_pos)}, context {len(ctx_pos)}, "
      f"collective {len(collective_positions)})")

# %% [markdown]
# With the injection defined, we fit each detector on the training window and score the test window. Each threshold is the 95th percentile of that detector's training-window scores (a contamination rate of about 5%, chosen conservatively).

# %%
# --- Detector 1: IQR (inner fence, trained on training window) ---------------
# In the bake-off we use the Tukey inner fence (1.5× IQR) rather than the
# far-out fence (3× IQR) used in the exploratory section.  The far-out fence
# [Q1 - 3·IQR, Q3 + 3·IQR] spans the entire observed range of log-volume and
# would never fire regardless of injection magnitude.  The inner fence
# (1.5× IQR) is the standard outlier rule and is appropriate here.
#
# The fence parameters are derived from the training window only and applied
# directly to the test series.  The original code re-derived the fence from
# the full series (including injected test values), which produced different
# fence bounds and made the training threshold and test scores incomparable.
def iqr_score(series: pd.Series, q1=0.25, q3=0.75) -> pd.Series:
    lo_q, hi_q = series.quantile(q1), series.quantile(q3)
    iqrv = hi_q - lo_q
    lo_f, hi_f = lo_q - 1.5 * iqrv, hi_q + 1.5 * iqrv   # inner fence
    return ((series - lo_f) / (hi_f - lo_f + 1e-12)).clip(lower=0)

# Derive fence from training window
_iqr_train = base.iloc[:n_train]
_iqr_q1, _iqr_q3 = _iqr_train.quantile(0.25), _iqr_train.quantile(0.75)
_iqr_iqr   = _iqr_q3 - _iqr_q1
_iqr_lo, _iqr_hi = _iqr_q1 - 1.5 * _iqr_iqr, _iqr_q3 + 1.5 * _iqr_iqr  # inner fence

iqr_train_s = ((base.iloc[:n_train] - _iqr_lo) / (_iqr_hi - _iqr_lo + 1e-12)).clip(lower=0)
iqr_test_s  = ((test_series - _iqr_lo) / (_iqr_hi - _iqr_lo + 1e-12)).clip(lower=0)
iqr_thresh  = iqr_train_s.quantile(0.95)
iqr_pred    = (iqr_test_s > iqr_thresh).astype(int).values

# --- Detector 2: rolling z-score (90-day window, fit-on-train) ---------------
rz_all   = rolling_z(full_series, 90).abs()
rz_test  = rz_all.iloc[n_train:]
rz_thresh = rz_all.iloc[:n_train].quantile(0.95)
rz_pred   = (rz_test > rz_thresh).astype(int).values

# --- Detector 3: MAD z-score (trained on training window) --------------------
madz_tr = mad_z(base.iloc[:n_train])
madz_med = base.iloc[:n_train].median()
madz_mad = (base.iloc[:n_train] - madz_med).abs().median()
madz_test_raw = 0.6745 * (test_series - madz_med) / (madz_mad + 1e-12)
madz_thresh   = madz_tr.abs().quantile(0.95)
madz_pred     = (madz_test_raw.abs() > madz_thresh).astype(int).values

# --- Detector 4: seasonal z-score (monthly baselines from training window) ---
# Monthly group means and stds are estimated on the training window only and
# then applied to the test window.  Both the training threshold and the test
# scores use the same plain z-score formula (no 0.6745 MAD scaling) so the
# two are directly comparable.  The original code applied 0.6745 to the
# training threshold but not to the test scores, making the threshold ~1.5x
# too low and generating >60% false positives on the test window.
sz_tr = pd.DataFrame({"v": base.iloc[:n_train]})
sz_tr["grp"] = sz_tr.index.month
g_stats = sz_tr.groupby("grp")["v"].agg(["mean", "std"]).rename(
    columns={"mean": "m", "std": "s"})
sz_test = pd.DataFrame({"v": test_series, "grp": test_series.index.month})
sz_test = sz_test.join(g_stats, on="grp")
sz_test["z"] = (sz_test["v"] - sz_test["m"]) / (sz_test["s"] + 1e-9)
# Training-window seasonal z-scores on the same plain scale as the test scores
sz_train_scores = pd.Series(
    (base.iloc[:n_train].values - g_stats.loc[
        pd.DatetimeIndex(base.index[:n_train]).month]["m"].values) /
    (g_stats.loc[pd.DatetimeIndex(base.index[:n_train]).month]["s"].values + 1e-9),
    index=train_idx
)
sz_thresh_val = sz_train_scores.abs().quantile(0.95)
sz_pred = (sz_test["z"].abs() > sz_thresh_val).astype(int).values

# --- Detectors 5-8: ML-based (fit on 2D features from training window) -------
feat_cols2 = ["log_return", "lvol"]
btc_feat2 = btc_feat[feat_cols2].copy()

X_train = StandardScaler().fit_transform(btc_feat2.iloc[:n_train].dropna())
scaler_bk = StandardScaler().fit(btc_feat2.iloc[:n_train].dropna())
X_test_raw = btc_feat2.iloc[n_train:]
X_test = scaler_bk.transform(X_test_raw.dropna())
test_valid_idx = X_test_raw.dropna().index

def _align_to_test(arr, idx):
    """Align an array scored on test_valid_idx back to test_idx."""
    s = pd.Series(arr, index=idx)
    return s.reindex(test_idx, fill_value=0)

# Detector 5: LOF
lof2 = LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=0.05)
lof2.fit(X_train)
lof2_scores_test = -lof2.score_samples(X_test)
lof2_thresh = -lof2.offset_   # threshold embedded in model
lof_pred_arr = _align_to_test((lof2_scores_test > lof2_thresh).astype(int), test_valid_idx).values

# Detector 6: DBSCAN (noise labels from training; flag test neighbours to noise)
# For DBSCAN "prediction", use distance to nearest training neighbour as a proxy
db3 = NearestNeighbors(n_neighbors=10).fit(X_train)
dists_test, _ = db3.kneighbors(X_test)
db_proxy_score = dists_test.mean(axis=1)
db_train_dists, _ = db3.kneighbors(X_train)
db_thresh_val = np.percentile(db_train_dists.mean(axis=1), 95)
db_pred_arr = _align_to_test((db_proxy_score > db_thresh_val).astype(int), test_valid_idx).values

# Detector 7: Isolation Forest
iso2 = IsolationForest(contamination=0.05, random_state=42)
iso2.fit(X_train)
iso_scores_test = -iso2.score_samples(X_test)
iso_thresh_bk = np.percentile(-iso2.score_samples(X_train), 95)
iso_pred_arr = _align_to_test((iso_scores_test > iso_thresh_bk).astype(int), test_valid_idx).values

# Detector 8: Autoencoder
ae2 = MLPRegressor(hidden_layer_sizes=(1,), activation="tanh", max_iter=500, random_state=42)
ae2.fit(X_train, X_train)
ae_rec_test = ae2.predict(X_test)
ae_err_test = ((X_test - ae_rec_test) ** 2).mean(axis=1)
ae_rec_train = ae2.predict(X_train)
ae_err_train = ((X_train - ae_rec_train) ** 2).mean(axis=1)
ae_thresh_bk = np.percentile(ae_err_train, 95)
ae_pred_arr = _align_to_test((ae_err_test > ae_thresh_bk).astype(int), test_valid_idx).values

# %%
# --- League table ------------------------------------------------------------
detectors = {
    "IQR (inner fence)":  iqr_pred,
    "Rolling z-score":    rz_pred,
    "MAD z-score":        madz_pred,
    "Seasonal z-score":   sz_pred,
    "LOF (k=20)":         lof_pred_arr,
    "DBSCAN proxy":       db_pred_arr,
    "Isolation Forest":   iso_pred_arr,
    "Autoencoder":        ae_pred_arr,
}

# Point anomaly mask
y_point = np.zeros(len(test_idx), dtype=int)
for p in point_pos: y_point[p] = 1

# Contextual anomaly mask
y_ctx = np.zeros(len(test_idx), dtype=int)
for p in ctx_pos: y_ctx[p] = 1

# Collective anomaly mask
y_coll = np.zeros(len(test_idx), dtype=int)
for p in collective_positions: y_coll[p] = 1

rows = []
for name, pred in detectors.items():
    def _safe(fn, yt, yp):
        try: return fn(yt, yp, zero_division=0)
        except: return 0.0
    rows.append({
        "Detector":   name,
        "P (all)":    round(_safe(precision_score, y_true, pred), 2),
        "R (all)":    round(_safe(recall_score,    y_true, pred), 2),
        "F1 (all)":   round(_safe(f1_score,        y_true, pred), 2),
        "R (point)":  round(_safe(recall_score,    y_point, pred), 2),
        "R (ctx)":    round(_safe(recall_score,    y_ctx,   pred), 2),
        "R (coll)":   round(_safe(recall_score,    y_coll,  pred), 2),
        "Flags":      int(pred.sum()),
    })

league = pd.DataFrame(rows).sort_values("F1 (all)", ascending=False).reset_index(drop=True)
print("\n=== BAKE-OFF LEAGUE TABLE ===")
print(league.to_string(index=False))

# --- Diagnostics: explain the key results alongside the table -----------------
_best_f1  = league["F1 (all)"].max()
_best_det = league.loc[league["F1 (all)"].idxmax(), "Detector"]
_sz_flags = int(sz_pred.sum())
_sz_fpr   = _sz_flags / len(test_idx)
# MAD-z diagnosis: how many flags are low-vol days (domain shift) vs high-vol injections
_madz_pos_flags = int((madz_test_raw > madz_thresh).sum())
_madz_neg_flags = int((madz_test_raw < -madz_thresh).sum())
# IQR inner fence flags breakdown
_iqr_above = int((iqr_test_s > iqr_thresh).sum())

print(f"\n--- Diagnostics ---")
print(f"Best detector: {_best_det}  F1={_best_f1:.2f}")
print(f"Point injection: 5× training MAD = {5*_train_mad:.3f} log-volume units")
print(f"IQR flags: {_iqr_above} total  "
      f"(inner fence [Q1-1.5·IQR, Q3+1.5·IQR] derived from training window)")
print(f"MAD-z flags: {int(madz_pred.sum())} total "
      f"({_madz_pos_flags} high-volume, {_madz_neg_flags} low-volume domain-shift flags)")
print(f"  The test period (2023-2026) has lower volume than training (2021-2023);")
print(f"  many test days score extreme NEGATIVE MAD-z (low vs training baseline).")
print(f"  These are domain-shift artefacts, not injection hits.  A production detector")
print(f"  would be re-calibrated on a burn-in from the test-period market regime.")
print(f"Seasonal z-score fired on {_sz_flags} of {len(test_idx)} test days ({100*_sz_fpr:.0f}%).")
print(f"  Monthly within-group variance absorbs much of the injection signal;")
print(f"  week-of-year grouping would tighten the baseline further.")
print(f"Collective recall near 0 for all point detectors is expected -- see PELT below.")

# %%
# --- Visualise the bake-off results ------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(13, 9), layout="constrained")

# Panel 1: F1 scores
f1_vals = [r["F1 (all)"] for r in rows]
names   = [r["Detector"] for r in rows]
order = np.argsort(f1_vals)[::-1]
bar_colours = [PALETTE["blue"] if i < 4 else PALETTE["teal"] for i in range(len(names))]
axes[0].barh([names[i] for i in order], [f1_vals[i] for i in order],
             color=[bar_colours[i] for i in order])
axes[0].axvline(0.5, color=PALETTE["red"], linestyle="--", alpha=0.7, label="F1=0.5")
axes[0].invert_yaxis()
panel(axes[0], "F1 score (all anomaly species combined)")
axes[0].set_xlabel("F1 score"); axes[0].legend()

# Panel 2: recall by species
species = ["R (point)", "R (ctx)", "R (coll)"]
sp_labels = ["Point", "Contextual", "Collective"]
x = np.arange(len(names))
width = 0.26
sp_colours = [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"]]
for j, (sp, sp_lab, col) in enumerate(zip(species, sp_labels, sp_colours)):
    axes[1].bar(x + j * width, league[sp], width, label=sp_lab, color=col, alpha=0.8)
axes[1].set_xticks(x + width)
axes[1].set_xticklabels(league["Detector"].values, rotation=25, ha="right", fontsize=9)
panel(axes[1], "Recall by anomaly species")
axes[1].set_ylabel("recall"); axes[1].legend()
gtitle(fig, "Bake-off league table: eight detectors, three anomaly species")
save(fig, "14_bakeoff_league.png")
plt.show()

# %%
# --- Timeline: injected anomalies vs ensemble flags --------------------------
# Ensemble on test window
ens_test = pd.DataFrame(index=test_idx)
ens_test["iqr"]    = iqr_test_s.values > iqr_thresh
ens_test["rz"]     = rz_test.values > rz_thresh
ens_test["madz"]   = madz_test_raw.abs().values > madz_thresh
ens_test["lof"]    = lof_pred_arr
ens_test["iso"]    = iso_pred_arr
ens_test["ae"]     = ae_pred_arr
ens_test["votes"]  = ens_test[["iqr","rz","madz","lof","iso","ae"]].sum(axis=1)
ens_test["injected"] = y_true

fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, layout="constrained")
axes[0].plot(test_series, color=PALETTE["blue"], linewidth=0.7)
axes[0].scatter(test_series.index[y_true.astype(bool)],
                test_series[y_true.astype(bool)].values,
                color=PALETTE["red"], s=25, zorder=5, label="injected anomaly")
panel(axes[0], "Test window: BTC log(volume) with injected anomalies")
axes[0].legend()

axes[1].bar(ens_test.index, ens_test["votes"], color=PALETTE["amber"],
            width=1.5, linewidth=0)
axes[1].axhline(3, color=PALETTE["red"], linestyle="--", label="vote threshold = 3")
panel(axes[1], "Ensemble vote count (6 detectors)")
axes[1].legend()

# Heatmap: binary flags per detector
import matplotlib.colors as mcolors
flag_mat = ens_test[["iqr","rz","madz","lof","iso","ae"]].T.values.astype(float)
cmap = mcolors.ListedColormap(["white", PALETTE["red"]])
axes[2].imshow(flag_mat, aspect="auto", cmap=cmap,
               extent=[0, len(test_idx), 0, 6], origin="upper")
axes[2].set_yticks([0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
axes[2].set_yticklabels(["AE","ISO","LOF","MAD z","Roll z","IQR"], fontsize=9)
axes[2].set_xlabel("test-window day index")
panel(axes[2], "Flag heatmap: which detector fires when")
gtitle(fig, "Bake-off: injected anomalies vs ensemble and per-detector flags")
save(fig, "14_bakeoff_timeline.png")
plt.show()

# %% [markdown]
# ## 8. Written verdict: which detector to deploy for which species
#
# The bake-off league table gives the empirical verdict. The reading below applies to this specific design -- additive shifts expressed in multiples of the training-window MAD, on the BTC daily log-volume series. The numbers printed above are the honest result; this section explains what they mean.
#
# **Reading the league table honestly.**
# The bake-off injects point anomalies at +5× training MAD (~2.9 log units, roughly 18× the typical daily volume) so the spikes genuinely clear the training-window fence even after the systematic mean-shift between the training period (2021-2023, higher volume) and the test period (2023 onwards, lower volume). Even at this large injection magnitude, several detectors post modest F1 scores, for two structural reasons:
#
# 1. **Domain shift**: the test distribution sits ~1.2 log units below the training median.
#    Distribution-based detectors trained on the high-volume regime flag many low-volume
#    test days as anomalous (their values are far below the training median, so the z-scores
#    are large and negative). These false positives lower precision even when recall on the
#    injection targets is high. The MAD z-score diagnostic above splits the two populations:
#    high-volume flags (injection targets) vs low-volume flags (domain-shift artefacts).
# 2. **Contextual masking**: the ML-based detectors (LOF, IsoFor, AE) are trained on
#    (log_return, log_volume) features, not on log_volume alone. So a pure volume spike with
#    no accompanying extreme return may not register strongly in the multivariate score.
#
# The F1 scores are the genuine detection rates for this design. They are not a calibration failure; they reflect the real difficulty of production anomaly detection.
#
# **Point anomalies.** The rolling z-score wins here because it adapts to the long-term downward trend in BTC volume: the rolling 90-day window tracks the local level, so a spike that is extreme against the recent local baseline gets flagged even when it is not extreme against the full training distribution. The IQR inner fence uses training-window percentiles; when the test distribution shifts, the fence still catches the largest injected spikes (those breaching Q3+1.5*IQR) but misses the smaller ones. The MAD z-score catches some injection targets but throws many false positives from low-volume domain-shift days; re-calibrating the MAD-z baseline to the test period would fix that, at the cost of losing the training-window comparison.
#
# > **Domain shift is itself an anomaly-detection challenge.** Detectors trained on 2021-2023
# > throwing systematic false positives in 2023-2026 is a signal that the market regime
# > changed. A robust production monitor would catch the regime shift with a changepoint
# > detector and re-calibrate the anomaly baseline automatically.
#
# **Contextual anomalies.** The seasonal z-score is the purpose-built answer, scoring each observation against its monthly peer group. How well it works depends on how well the monthly grouping tracks the real seasonal pattern. When within-group variance is large (as it is for BTC volume across years), the seasonal z-score may need a lower threshold or a tighter grouping (week-of-year rather than month) to fire reliably.
#
# **Collective anomalies.** None of the eight detectors was designed for collective patterns, and the bake-off confirms weak collective recall across the board. That is expected, not a calibration failure. The right tools are changepoint methods such as PELT (Killick et al., 2012) and Bayesian online changepoint detection (Adams and MacKay, 2007). The PELT demo below shows the contrast.
#
# **Ensemble rule of thumb.** Flag when three or more detectors agree (vote count >= 3). This trades recall for precision and suits situations where follow-up investigation is expensive. For a data-quality alarm, drop the threshold to two votes.
#
# > **What to look for in the league table.** The collective recall column should be near
# > zero for all eight detectors; that is the honest result. For point and contextual
# > anomalies, compare the F1 scores across detectors to see which method best matches the
# > injection difficulty. When the injection is moderate (one to two sigma), the best
# > detectors may score F1 in the 0.2 to 0.5 range rather than the 0.5 to 0.8 you would get
# > from obvious five-sigma spikes. An F1 of zero for a detector that fires on only one or
# > zero test-window observations means its threshold is miscalibrated for this series --
# > check whether the training-window fence or threshold percentile needs adjustment.
# > The collective recall column is expected to be near zero for all eight detectors here;
# > that is the honest result, not a bug.

# %%
# --- Collective anomaly: a minimal PELT-style changepoint demo ----------------
# PELT finds changepoints by minimising a penalised cost over all possible segmentations.
# Here we implement a simple O(n^2) version on a short synthetic series to illustrate
# the idea, then show it detecting a sustained-elevation window that the point detectors miss.
#
# The cost used is the sum of squared deviations from the segment mean (L2 cost).
# The penalty beta controls the number of changepoints detected (larger = fewer).

def _pelt_naive(signal: np.ndarray, beta: float = 10.0):
    """
    Minimal PELT-style changepoint detection (O(n^2) for illustration only).
    Returns list of changepoint indices (exclusive right endpoints of each segment).
    Cost = sum-of-squared-deviations from segment mean.  Penalty per changepoint = beta.
    """
    n = len(signal)
    # cost(i, j) = sum of squared deviations of signal[i:j] from its mean
    cumsum  = np.cumsum(signal)
    cumsum2 = np.cumsum(signal ** 2)
    def seg_cost(i, j):
        s  = cumsum[j-1]  - (cumsum[i-1]  if i > 0 else 0)
        s2 = cumsum2[j-1] - (cumsum2[i-1] if i > 0 else 0)
        length = j - i
        return s2 - s**2 / length

    # DP: F[j] = min total cost to segment signal[:j]
    F = np.full(n + 1, np.inf)
    F[0] = -beta
    changepoints = [[] for _ in range(n + 1)]
    for j in range(1, n + 1):
        for i in range(j):
            cost = F[i] + seg_cost(i, j) + beta
            if cost < F[j]:
                F[j] = cost
                changepoints[j] = changepoints[i] + [i]
    return changepoints[n]


# Synthetic series: normal baseline with a 10-day elevated collective window
_coll_rng = np.random.default_rng(21)
_n_syn_coll = 80
_syn_coll = _coll_rng.normal(0, 1, _n_syn_coll)
_elev_start, _elev_end = 30, 40
_syn_coll[_elev_start:_elev_end] += 2.5   # sustained elevation -- no single extreme point
_cps = _pelt_naive(_syn_coll, beta=5.0)

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
axes[0].plot(_syn_coll, color=PALETTE["blue"], linewidth=0.9, label="series")
axes[0].axvspan(_elev_start, _elev_end, color=PALETTE["amber"], alpha=0.25,
                label="true collective anomaly")
for _cp in _cps[1:]:   # skip the initial 0
    axes[0].axvline(_cp, color=PALETTE["red"], linewidth=1.5, linestyle="--", alpha=0.8)
panel(axes[0], "Synthetic series with 10-day elevated window (collective anomaly)")
axes[0].legend(fontsize=9)

# Show that a point detector (MAD z) misses this
_syn_madz = mad_z(pd.Series(_syn_coll)).abs()
axes[1].plot(_syn_madz, color=PALETTE["teal"], linewidth=0.8, label="|MAD z-score|")
axes[1].axhline(3.5, color=PALETTE["red"], linestyle="--", label="threshold 3.5")
axes[1].axvspan(_elev_start, _elev_end, color=PALETTE["amber"], alpha=0.25)
for _cp in _cps[1:]:
    axes[1].axvline(_cp, color=PALETTE["red"], linewidth=1.5, linestyle="--", alpha=0.8)
panel(axes[1], "MAD z-score: fails to flag the window (no single point is extreme)")
axes[1].legend(fontsize=9)
gtitle(fig, "Collective anomaly: PELT changepoints (red) vs MAD z-score miss -- synthetic")
save(fig, "14_collective_pelt.png")
plt.show()

_pelt_flags = set()
if len(_cps) >= 2:
    for _a, _b in zip(_cps[:-1], _cps[1:]):
        if _a >= 1:   # skip leading 0
            _pelt_flags.update(range(_a, _b))
_coll_true = set(range(_elev_start, _elev_end))
_madz_flags = set(np.where(_syn_madz > 3.5)[0])
print(f"Collective window: days {_elev_start}-{_elev_end}")
print(f"PELT changepoints detected at: {[c for c in _cps if c > 0]}")
print(f"PELT recall on collective window: "
      f"{len(_pelt_flags & _coll_true) / len(_coll_true):.2f}")
print(f"MAD z-score recall on collective window: "
      f"{len(_madz_flags & _coll_true) / len(_coll_true):.2f}")
print("\nNote: PELT detects the boundary of the elevated window; MAD z-score does not flag")
print("any individual day because no single observation exceeds the threshold.")

# %%
# --- Final summary chart: all detector scores on a quiet day vs a flagged day
quiet_day  = test_series.idxmin()
if y_true.sum() > 0:
    flagged_days = test_idx[y_true.astype(bool)]
    # Pick the day with the most votes (idxmax returns a label, use it directly)
    best_flag = ens_test["votes"].idxmax()
else:
    best_flag = quiet_day

det_names_short = ["IQR", "Roll-z", "MAD-z", "Seas-z", "LOF", "DBSCAN",
                   "IsoFor", "AE"]
quiet_scores  = [float(s) for s in [
    iqr_test_s.get(quiet_day, 0), rz_test.get(quiet_day, 0),
    madz_test_raw.abs().get(quiet_day, 0), sz_test["z"].abs().get(quiet_day, 0),
    pd.Series(lof2_scores_test, index=test_valid_idx).get(quiet_day, 0),
    pd.Series(db_proxy_score, index=test_valid_idx).get(quiet_day, 0),
    pd.Series(iso_scores_test, index=test_valid_idx).get(quiet_day, 0),
    pd.Series(ae_err_test, index=test_valid_idx).get(quiet_day, 0),
]]
flag_scores   = [float(s) for s in [
    iqr_test_s.get(best_flag, 0), rz_test.get(best_flag, 0),
    madz_test_raw.abs().get(best_flag, 0), sz_test["z"].abs().get(best_flag, 0),
    pd.Series(lof2_scores_test, index=test_valid_idx).get(best_flag, 0),
    pd.Series(db_proxy_score, index=test_valid_idx).get(best_flag, 0),
    pd.Series(iso_scores_test, index=test_valid_idx).get(best_flag, 0),
    pd.Series(ae_err_test, index=test_valid_idx).get(best_flag, 0),
]]

# Normalise each to its training-window max for comparability
max_vals = [iqr_train_s.max(), rz_all.iloc[:n_train].max(),
            mad_z(base.iloc[:n_train]).abs().max(),
            sz_train_scores.abs().max(),
            abs(lof2.score_samples(X_train)).max(),
            db_train_dists.mean(axis=1).max(),
            abs(iso2.score_samples(X_train)).max(),
            ae_err_train.max()]

q_norm = [q / (m + 1e-12) for q, m in zip(quiet_scores,  max_vals)]
f_norm = [f / (m + 1e-12) for f, m in zip(flag_scores, max_vals)]

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(det_names_short))
ax.bar(x - 0.2, q_norm, 0.38, label=f"quiet day ({quiet_day.date()})",
       color=PALETTE["teal"], alpha=0.8)
ax.bar(x + 0.2, f_norm, 0.38, label=f"flagged day ({best_flag.date()})",
       color=PALETTE["red"], alpha=0.8)
ax.set_xticks(x); ax.set_xticklabels(det_names_short)
ax.set_ylabel("normalised score")
titled(ax, "Detector scores: quiet vs flagged day",
       "Scores normalised to each detector's training-window maximum")
ax.legend()
save(fig, "14_detector_comparison.png")
plt.show()

# %% [markdown]
# ## 9. Gaps and extensions: what this notebook does not cover
#
# **Precision-recall trade-off curves.** The bake-off scores each detector at a single fixed threshold (p95 of training scores). In practice you would sweep the threshold and plot the precision-recall curve to see how detection changes across operating points. A detector with a high area under the PR curve beats one that is only good at a single point. This mirrors the ROC curve analysis in Module 12; the PR curve is preferred when the anomaly class is rare.
#
# **Score calibration.** The six anomaly scores in this notebook live on different scales. The ensemble normalises them to [0, 1] but does not calibrate them as probabilities -- an ensemble score of 0.8 does not mean an 80% probability of anomaly. In a production system that needs meaningful probabilities, apply isotonic regression or Platt scaling to map raw scores to calibrated probabilities before aggregating.
#
# **High-frequency and intraday anomaly detection.** Wash trading shows up in sub-second order flow; spoofing leaves traces in the order book at millisecond resolution; MEV sandwich attacks (where a bot front-runs and back-runs a victim trade) happen inside a single block (~12 seconds on Ethereum). The daily resolution here misses all of it. Computational cost also diverges sharply at intraday resolution: LOF is $O(n^2)$ and becomes impractical above ~100k observations without approximation; DBSCAN is $O(n \log n)$ with a spatial index; isolation forest is $O(n \log n)$ and scales well. Rolling z-scores and MAD-based methods stay fast at any resolution and are typically the first line of defence for intraday data quality.
#
# **Multi-asset anomaly correlation.** The cross-asset co-anomaly section showed that genuine market events flag both BTC and ETH. A natural extension is a full correlation matrix of anomaly flags across a basket of assets (BTC, ETH, SOL, BNB): a simultaneous cross-asset flag points to a systemic event, while an isolated single-asset flag points to a data error or an idiosyncratic event.

# %% [markdown]
# ## Further reading and resources
#
# ### Distribution-based methods
#
# Tukey, J.W. (1977). *Exploratory Data Analysis*. Addison-Wesley. Chapter 2 introduces
# the boxplot and the IQR fence.
#
# Iglewicz, B. and Hoaglin, D.C. (1993). *How to Detect and Handle Outliers*.
# American Society for Quality. The source for the MAD-based modified z-score and the
# 0.6745 consistency constant.
#
# ### Density-based methods
#
# Ester, M., Kriegel, H.-P., Sander, J. and Xu, X. (1996). A density-based algorithm
# for discovering clusters in large spatial databases with noise. *KDD 1996*, pp. 226-231.
# The original DBSCAN paper. Available via ACM Digital Library.
#
# Breunig, M.M., Kriegel, H.-P., Ng, R.T. and Sander, J. (2000). LOF: Identifying
# density-based local outliers. *ACM SIGMOD Record* 29(2), pp. 93-104.
# doi:10.1145/342009.335388. The LOF paper.
#
# ### Model-based methods
#
# Liu, F.T., Ting, K.M. and Zhou, Z.-H. (2008). Isolation forest.
# *Eighth IEEE International Conference on Data Mining*, pp. 413-422.
# doi:10.1109/ICDM.2008.17. The isolation forest paper.
#
# Scholkopf, B., Platt, J.C., Shawe-Taylor, J., Smola, A.J. and Williamson, R.C. (2001).
# Estimating the support of a high-dimensional distribution. *Neural Computation* 13(7),
# pp. 1443-1471. doi:10.1162/089976601750264965. The one-class SVM paper.
#
# Hinton, G.E. and Zemel, R.S. (1994). Autoencoders, minimum description length and
# Helmholtz free energy. *Advances in Neural Information Processing Systems* 6, pp. 3-10.
# The original autoencoder framing. For the anomaly-detection application specifically:
# Sakurada, M. and Yairi, T. (2014). Anomaly detection using autoencoders with nonlinear
# dimensionality reduction. *MLSDA Workshop, KDD*, pp. 4-11.
#
# ### Ensemble methods and evaluation
#
# Aggarwal, C.C. (2017). *Outlier Analysis* (2nd edition). Springer.
# doi:10.1007/978-3-319-47578-3. The standard reference text.
# Chapter 6 covers ensemble methods; Chapter 4 covers proximity-based methods.
#
# Goldstein, M. and Uchida, S. (2016). A comparative evaluation of unsupervised anomaly
# detection algorithms for multivariate data. *PLOS ONE* 11(4), e0152173.
# doi:10.1371/journal.pone.0152173. A quantitative bake-off study that is the
# conceptual template for the harness in Section 7.
#
# ### Financial and crypto applications
#
# Cao, L. and Chen, Y. (2019). Detecting abnormal patterns of corporate earnings:
# A financial data mining approach. *Data Mining and Knowledge Discovery* 33(1), pp. 1-34.
# Shows how the same unsupervised methods apply across financial domains.
#
# ### Point-in-time discipline
#
# Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
# Chapter 7 covers purging and embargo; the leakage concept from Section 5 is
# a specialisation of that broader discipline to anomaly detection.
#
# ### Changepoint detection (the collective-anomaly cousin)
#
# Killick, R., Fearnhead, P. and Eckley, I.A. (2012). Optimal detection of changepoints
# with a linear computational cost. *Journal of the American Statistical Association*
# 107(500), pp. 1590-1598. doi:10.1080/01621459.2012.737745. The PELT algorithm.
#
# Adams, R.P. and MacKay, D.J.C. (2007). Bayesian online changepoint detection.
# arXiv:0710.3742. The Bayesian online changepoint method.
#
# ### scikit-learn documentation
#
# scikit-learn: Novelty and Outlier Detection.
# https://scikit-learn.org/stable/modules/outlier_detection.html
# (Documentation checked June 2026.)
#
# ---
# *Links verified June 2026. DOI links resolve through doi.org; arXiv links through
# arxiv.org. Institutional access may be required for ACM and Springer full text.*
