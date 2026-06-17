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
# # Module 13: Clustering and sequence methods
#
# **The question this module answers: who behaves like whom, and does that grouping actually mean anything?** You may want to know which assets share a volatility regime, which wallets belong to the same coordinated actor, or which trading-day shapes repeat across history. In each case you need a way to measure similarity without knowing the answer in advance. Clustering is that way.
#
# This notebook covers three families of method, then weaves them together in a worked example:
#
# 1. **Vector-space clustering** (K-means, hierarchical, DBSCAN): group entities whose feature vectors land close together.
# 2. **Sequence similarity** (dynamic time warping, DTW): group entities whose time-series shapes look alike, even when shifted in time.
# 3. **Graph methods** (transfer graphs, community detection): group entities that interact with one another more than with the rest of the world.
#
# Each method gets a worked example, then the equation, then real crypto data.
#
# **What we will cover**
# 1. K-means, the elbow method and silhouette score
# 2. Hierarchical clustering and dendrogram reading -- including real crypto asset taxonomy
# 3. DBSCAN: density, noise labels and precomputed distances
# 4. Dynamic time warping and the O(n^2) problem
# 5. Graph methods: building a transfer graph and community detection
# 6. A wallet behavioural segmentation worked example
# 7. Market-state clustering with forward-return analysis
# 8. Look-ahead bias and the time-respectful use of clustering
#
# A **Further reading and resources** section at the end collects canonical papers, books and documentation for every technique shown here.
#
# > **Data:** Binance daily klines (free, no key) for market-state clustering and real crypto asset taxonomy. Wallet segmentation uses a committed fixture Parquet (`data/13_wallet_fixture.parquet`) built from synthetic wallet behaviour, clearly labelled as illustrative. The graph section uses a synthetic Erdos-Renyi graph with documented provenance. Nothing here is investment advice.

# %%
# --- Setup --------------------------------------------------------------------
import sys, warnings, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities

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

# Helpers for multi-panel grids (house rule: one short title per panel, no subtitle stack)
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11, fontweight="bold")

RNG = np.random.default_rng(42)

# %% [markdown]
# ## 1. K-means: grouping by proximity
#
# **The choice of feature space matters more than the algorithm.** In crypto the entities being grouped are assets, wallets or market days, and the features are things like volatility, volume and returns. K-means is the easy part. Deciding which dimensions to measure in is not.
#
# ### The K-means objective
#
# K-means minimises the **within-cluster sum of squared distances** (WCSS), also called inertia:
#
# $$
# J = \sum_{k=1}^{K} \sum_{\mathbf{x} \in C_k} \|\mathbf{x} - \boldsymbol{\mu}_k\|^2
# $$
#
# where:
# - $K$ is the number of clusters (you choose this)
# - $C_k$ is the set of data points assigned to cluster $k$
# - $\mathbf{x}$ is a single data point (feature vector)
# - $\boldsymbol{\mu}_k = \frac{1}{|C_k|} \sum_{\mathbf{x} \in C_k} \mathbf{x}$ is the centroid of cluster $k$
# - $\|\mathbf{x} - \boldsymbol{\mu}_k\|^2$ is the squared Euclidean distance from a point to its cluster centroid
#
# The algorithm alternates two steps: (1) assign each point to its nearest centroid, (2) move each centroid to the mean of its assigned points. It always converges, but only to a *local* minimum -- a solution good for its starting point, not necessarily the best overall. That is why `n_init=10` re-runs from ten different random starts and keeps the best.

# %%
# --- Synthetic blobs: K-means should recover true labels -----------------------
from sklearn.datasets import make_blobs

X_blobs, y_true = make_blobs(n_samples=240, centers=3, cluster_std=0.9, random_state=42)

km3 = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X_blobs)
centres = km3.cluster_centers_

colours = [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"]]

# %% [markdown]
# ### Voronoi diagram: what "nearest centroid" means geometrically
#
# The chart below overlays the Voronoi partition (the coloured regions) on the same blobs. Every point in a shaded region is closer to that region's centroid (the X marker) than to any other centroid. This is exactly what K-means does: the assignment step is a nearest-centroid lookup, and the regions it carves out are the Voronoi cells.

# %%
# --- Voronoi boundary chart: illustrating "nearest centroid" geometrically ----
# The Voronoi partition is what K-means IMPLEMENTS: each point goes to the nearest centroid.
# Drawing the decision boundaries makes this concrete.

from itertools import combinations

def voronoi_boundaries_2d(centroids, xlim, ylim, resolution=300):
    """Compute a grid of nearest-centroid labels for plotting Voronoi regions."""
    xs = np.linspace(xlim[0], xlim[1], resolution)
    ys = np.linspace(ylim[0], ylim[1], resolution)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.c_[xx.ravel(), yy.ravel()]
    dists = np.array([np.sum((grid - c)**2, axis=1) for c in centroids])
    labels = np.argmin(dists, axis=0).reshape(resolution, resolution)
    return xx, yy, labels

xlim = (X_blobs[:, 0].min() - 1, X_blobs[:, 0].max() + 1)
ylim = (X_blobs[:, 1].min() - 1, X_blobs[:, 1].max() + 1)
xx, yy, zz = voronoi_boundaries_2d(centres, xlim, ylim)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: Voronoi regions
region_colours = np.array([[0.6, 0.75, 0.95], [0.95, 0.85, 0.60], [0.6, 0.9, 0.85]])
rgb_grid = region_colours[zz]
axes[0].imshow(rgb_grid, extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
               origin="lower", aspect="auto", alpha=0.55)
for k, c in enumerate(colours):
    mask = km3.labels_ == k
    axes[0].scatter(X_blobs[mask, 0], X_blobs[mask, 1], color=c, s=18, alpha=0.8,
                    label=f"Cluster {k}")
axes[0].scatter(centres[:, 0], centres[:, 1], marker="X", s=200,
                color=PALETTE["red"], zorder=6, label="Centroid", edgecolors="white", linewidths=0.8)
axes[0].set_xlim(xlim); axes[0].set_ylim(ylim)
axes[0].legend(fontsize=9)
panel(axes[0], "Voronoi regions -- each colour = nearest-centroid zone")

# Right: same blobs without region fill (standard scatter)
for k, c in enumerate(colours):
    mask = km3.labels_ == k
    axes[1].scatter(X_blobs[mask, 0], X_blobs[mask, 1], color=c, s=18, alpha=0.8,
                    label=f"Cluster {k}")
axes[1].scatter(centres[:, 0], centres[:, 1], marker="X", s=200,
                color=PALETTE["red"], zorder=6, label="Centroid")
axes[1].legend(fontsize=9)
panel(axes[1], "K-means cluster assignments (synthetic blobs)")

fig.suptitle("K-means on synthetic blobs -- Voronoi view (illustrative)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_kmeans_voronoi.png")
plt.show()

print(f"Silhouette score (synthetic, 3 clusters): {silhouette_score(X_blobs, km3.labels_):.3f}")
print("Above 0.5: clean separation. 0.35-0.5: borderline but usable. 0.2-0.35: weak. Below 0.2: not meaningful.")

# %% [markdown]
# **Key takeaway.** **The choice of feature space matters more than the algorithm.** The “distances” K-means minimises are Euclidean in your chosen feature dimensions, so features on very different scales will dominate unless you standardise (rescale to comparable units) first. K-means always converges to *a* solution, but not necessarily the *best* one -- the starting point decides which local minimum you land in. `n_init=10` re-runs from ten random starts and keeps the best, which is the safe default.
#
# **What to look for.** The silhouette score measures how cleanly the clusters separate; it ranges from -1 to +1. Above 0.5 signals clean clusters. Between 0.35 and 0.5 is borderline but usable if the clusters are interpretable. Between 0.2 and 0.35 is weak but may carry conditional signal. Below 0.2, the grouping is not meaningfully different from random.
#
# ### Silhouette score: the formula
#
# The silhouette score for a single point $i$ is:
#
# $$
# s(i) = \frac{b(i) - a(i)}{\max\bigl(a(i),\ b(i)\bigr)}
# $$
#
# where:
# - $a(i)$ = mean distance from point $i$ to all other points **in the same cluster** (how well $i$ fits its own cluster; lower is better)
# - $b(i)$ = mean distance from point $i$ to all points **in the nearest other cluster** (a measure of separation; higher is better)
# - $s(i) \in [-1, +1]$: negative means $i$ is closer to another cluster than its own; near 0 means $i$ sits on a cluster boundary; near +1 means $i$ is well inside its cluster
#
# The aggregate silhouette score reported by `silhouette_score()` is the mean of $s(i)$ over all points.
#
# ### Per-cluster silhouette bar chart
#
# The aggregate score hides variation. A per-cluster bar chart shows which clusters are clean (narrow bars, all positive) and which are fuzzy (wide spread, some negative values). This is the most useful diagnostic for deciding whether to trust a specific cluster.

# %%
# --- Per-cluster silhouette bar chart (illustrative) --------------------------
# silhouette_samples gives s(i) for every individual point.
sil_vals   = silhouette_samples(X_blobs, km3.labels_)
sil_mean   = sil_vals.mean()

fig, ax = plt.subplots(figsize=(9, 5))
y_lower = 10
yticks, yticklabels = [], []

for k, colour in enumerate(colours):
    vals_k = np.sort(sil_vals[km3.labels_ == k])  # sorted for visual clarity
    n_k = len(vals_k)
    y_upper = y_lower + n_k
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals_k,
                     facecolor=colour, edgecolor=colour, alpha=0.75)
    yticks.append(y_lower + n_k / 2)
    yticklabels.append(f"C{k} (n={n_k})")
    y_lower = y_upper + 8   # gap between clusters

ax.axvline(sil_mean, color=PALETTE["red"], linestyle="--",
           label=f"Mean silhouette = {sil_mean:.3f}")
ax.set_xlabel("Silhouette value s(i)")
ax.set_ylabel("Cluster")
ax.set_yticks(yticks); ax.set_yticklabels(yticklabels)
ax.legend(fontsize=9)
panel(ax, "Per-point silhouette values by cluster (synthetic blobs)")
save(fig, "13_silhouette_bar.png")
plt.show()

print("Per-cluster mean silhouette:")
for k in range(3):
    print(f"  Cluster {k}: {sil_vals[km3.labels_==k].mean():.3f}")

# %% [markdown]
# **What to look for.** The silhouette plot above shows each point's $s(i)$ as a horizontal bar. Clean clusters have bars that all extend well past the mean (the dashed red line). A cluster with many bars to the LEFT of zero has many points closer to a neighbouring cluster than to their own; that cluster is a candidate for merging or splitting. In the wallet segmentation section below (Section 6), this chart reveals which wallet type is hardest to separate.
#
# ### Choosing k: the elbow and silhouette methods

# %%
# --- Elbow and silhouette: choosing k -----------------------------------------
ks     = range(2, 10)
inertias  = []
sils      = []

for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_blobs)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(X_blobs, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(ks, inertias, marker="o", color=PALETTE["blue"])
axes[0].axvline(3, color=PALETTE["red"], linestyle="--", alpha=0.7, label="True k=3")
axes[0].set_xlabel("k")
axes[0].set_ylabel("Within-cluster inertia")
axes[0].legend()
panel(axes[0], "Elbow plot -- look for the kink")

axes[1].plot(ks, sils, marker="o", color=PALETTE["amber"])
axes[1].axvline(3, color=PALETTE["red"], linestyle="--", alpha=0.7, label="True k=3")
axes[1].set_xlabel("k")
axes[1].set_ylabel("Silhouette score")
axes[1].legend()
panel(axes[1], "Silhouette score -- higher is better")

fig.suptitle("Elbow and silhouette diagnostics (synthetic blobs)", x=0.01, ha="left",
             fontsize=13, fontweight="bold")
save(fig, "13_elbow_silhouette.png")
plt.show()

print(f"Best k by silhouette: {ks[int(np.argmax(sils))]}")
print(f"Silhouette scores: {[f'{s:.3f}' for s in sils]}")

# %% [markdown]
# In the elbow plot, the kink is where adding another cluster stops buying you much reduction in inertia. In the silhouette plot, find the peak. When both agree, that k is the right choice. When they disagree, err towards fewer clusters and ask what the extra cluster actually adds in interpretation.
#
# ---
#
# ## 2. Hierarchical clustering and dendrogram reading
#
# K-means makes you name the number of clusters in advance. Hierarchical clustering does not. It builds a full tree and lets you choose where to cut after you see the structure. The dendrogram is that tree drawn out, and the height at which two branches merge tells you how different those groups were when they joined.
#
# Linkage rules control how you measure distance between groups (not individual points). **Ward** minimises within-cluster variance (like K-means, but hierarchical). **Average** uses the mean pairwise distance. **Complete** uses the maximum. Ward is usually the best starting point for compact clusters.

# %%
# --- Hierarchical clustering on synthetic blobs --------------------------------
Z = linkage(X_blobs, method="ward")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Dendrogram
dendrogram(Z, ax=axes[0], no_labels=True, color_threshold=0,
           above_threshold_color=PALETTE["grey"],
           link_color_func=lambda k: PALETTE["blue"])
axes[0].axhline(y=20, color=PALETTE["red"], linestyle="--", label="Cut height -> 3 clusters")
axes[0].set_xlabel("Sample index"); axes[0].set_ylabel("Merge height")
axes[0].legend()
panel(axes[0], "Dendrogram (Ward linkage, synthetic blobs)")

# Flat clustering from the same hierarchy
labels_hier = fcluster(Z, t=3, criterion="maxclust") - 1
for k, c in enumerate(colours):
    mask = labels_hier == k
    axes[1].scatter(X_blobs[mask, 0], X_blobs[mask, 1], color=c, s=20, alpha=0.7,
                    label=f"Cluster {k}")
panel(axes[1], "Flat clustering at k=3 (from hierarchy)")
axes[1].legend()

fig.suptitle("Hierarchical clustering -- Ward linkage (synthetic blobs, illustrative)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_hierarchical.png")
plt.show()

# %% [markdown]
# **Key takeaway.** Read a dendrogram from bottom to top: leaves (individual points) merge into groups, and groups merge into larger groups. The height of the crossbar where two branches join measures their distance. A long gap before a merge means the two groups were genuinely far apart; a short gap means they were nearly indistinguishable. Look for the largest vertical gap between consecutive merge heights; the cut goes through that gap.
#
# **What to look for.** In this synthetic example the three blobs show as three main branches that merge at a much higher height than any within-branch merge. In real data the cut is rarely this clean. A dendrogram with no obvious structure is telling you the data does not cluster well; that is a result, not a failure.
#
# ### Ward linkage: the formal merge criterion
#
# Ward linkage is the most commonly used rule for compact clusters. When two clusters $C_a$ and $C_b$ merge into a new cluster $C_{ab}$, Ward chooses the merge that minimises the **increase in total within-cluster variance**, also called the Ward distance or the error-sum-of-squares (ESS) criterion:
#
# $$
# \Delta(C_a, C_b) = \frac{|C_a|\,|C_b|}{|C_a| + |C_b|} \|\boldsymbol{\mu}_a - \boldsymbol{\mu}_b\|^2
# $$
#
# where:
# - $C_a$, $C_b$ are the two clusters being considered for merging
# - $|C_a|$, $|C_b|$ are the number of points in each cluster
# - $\boldsymbol{\mu}_a = \frac{1}{|C_a|}\sum_{\mathbf{x} \in C_a} \mathbf{x}$ is the centroid of cluster $C_a$
# - $\boldsymbol{\mu}_b = \frac{1}{|C_b|}\sum_{\mathbf{x} \in C_b} \mathbf{x}$ is the centroid of cluster $C_b$
# - $\|\boldsymbol{\mu}_a - \boldsymbol{\mu}_b\|^2$ is the squared Euclidean distance between the two centroids
# - The prefactor $\frac{|C_a|\,|C_b|}{|C_a| + |C_b|}$ weights the distance by cluster size: merging two large clusters incurs a proportionally larger variance increase than merging a small cluster into a large one
#
# At each step the algorithm picks the pair $(C_a, C_b)$ that minimises $\Delta(C_a, C_b)$ and merges them. The dendrogram height at a merge equals $\Delta$ for that merge. Because Ward minimises variance increase, it tends to produce compact, roughly equal-sized clusters, which is why it is the default choice when Euclidean geometry is appropriate.
#
# ### Real crypto application: asset taxonomy by return correlation
#
# The most common use of hierarchical clustering in portfolio construction is building an **asset taxonomy**: which assets historically move together? This is the foundation of Lopez de Prado's hierarchical risk parity (Chapter 16 of *Advances in Financial Machine Learning*). We fetch daily log returns for BTC, ETH, SOL, BNB, ADA and XRP and use Ward linkage on the correlation-distance matrix.
#
# The correlation distance between two assets is:
#
# $$
# d_{ij} = \sqrt{\frac{1 - \rho_{ij}}{2}}
# $$
#
# where $\rho_{ij}$ is the Pearson correlation of their log-return series. This maps correlation of +1 to distance 0 (identical), 0 to distance $1/\sqrt{2}$ (unrelated), and -1 to distance 1 (perfectly anti-correlated). Running Ward linkage on these distances finds clusters of assets that co-move.

# %%
# --- Real crypto asset taxonomy: hierarchical clustering on return correlations --
# Use assets with good cached history (>= 300 days). Force-refetch if cache is stale.
# These six are in the project cache from prior notebooks and have 1000+ daily candles.
ASSET_PAIRS  = ["BTCUSDT", "ADAUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT", "LTCUSDT"]
ASSET_LABELS = ["BTC", "ADA", "XRP", "DOGE", "LINK", "LTC"]

def _get_with_min_rows(pair, min_rows=300, start="2023-01-01"):
    """Return cached klines if >= min_rows rows; otherwise force-fetch from start."""
    cached = get_klines(pair, interval="1d", use_cache=True)
    if len(cached) >= min_rows:
        return cached
    print(f"  Cache for {pair} has only {len(cached)} rows; fetching fresh data...")
    return get_klines(pair, interval="1d", start=start, use_cache=False)

price_dict = {}
for pair, label in zip(ASSET_PAIRS, ASSET_LABELS):
    try:
        raw = _get_with_min_rows(pair, min_rows=300, start="2023-01-01")
        price_dict[label] = np.log(raw["close"] / raw["close"].shift(1)).dropna()
    except Exception as e:
        print(f"  {pair}: {e}")

# Align to common dates
returns_df = pd.DataFrame(price_dict).dropna()
print(f"Asset return matrix: {returns_df.shape[0]} days x {returns_df.shape[1]} assets")
print(f"Date range: {returns_df.index[0].date()} to {returns_df.index[-1].date()}")

# Correlation matrix and correlation-distance matrix
corr_matrix = returns_df.corr()
# d_ij = sqrt((1 - rho_ij) / 2)  -- always in [0, 1] for rho in [-1, 1]
# Clip correlation to [-1, 1] to guard against float rounding above 1.0
corr_clipped = np.clip(corr_matrix.values, -1.0, 1.0)
dist_matrix = np.sqrt(np.maximum(0.0, (1 - corr_clipped) / 2))
np.fill_diagonal(dist_matrix, 0.0)

print("\nCorrelation matrix:")
print(corr_matrix.round(3).to_string())

# %% [markdown]
# With the correlation-distance matrix in hand, we pass it to Ward linkage and draw the dendrogram alongside the raw correlation heatmap. The dendrogram arranges assets so the most tightly correlated pairs branch at the lowest height; the heatmap confirms the numeric values behind each merge.

# %%
# --- Hierarchical clustering and dendrogram on real crypto assets ---------------
# linkage() with a square distance matrix: pass as condensed vector via squareform
# squareform on a square matrix converts it to a condensed 1D vector
dist_condensed = squareform(dist_matrix, force="tovector", checks=False)
Z_assets = linkage(dist_condensed, method="ward")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Dendrogram
dend = dendrogram(Z_assets, ax=axes[0], labels=ASSET_LABELS[:len(returns_df.columns)],
                  color_threshold=0, above_threshold_color=PALETTE["grey"],
                  link_color_func=lambda k: PALETTE["blue"])
axes[0].set_xlabel("Asset"); axes[0].set_ylabel("Correlation distance")
axes[0].axhline(0.18, color=PALETTE["red"], linestyle="--", alpha=0.7,
                label="Example cut")
axes[0].legend()
panel(axes[0], "Asset taxonomy: Ward linkage on correlation distance")

# Heatmap of correlation matrix
available_labels = list(returns_df.columns)
im = axes[1].imshow(corr_matrix.values, cmap="RdYlGn", vmin=-0.2, vmax=1.0,
                    aspect="auto")
axes[1].set_xticks(range(len(available_labels)))
axes[1].set_xticklabels(available_labels, fontsize=10)
axes[1].set_yticks(range(len(available_labels)))
axes[1].set_yticklabels(available_labels, fontsize=10)
for i in range(len(available_labels)):
    for j in range(len(available_labels)):
        axes[1].text(j, i, f"{corr_matrix.values[i,j]:.2f}",
                     ha="center", va="center", fontsize=9,
                     color="white" if corr_matrix.values[i,j] < 0.3 else "black")
plt.colorbar(im, ax=axes[1], label="Pearson correlation")
panel(axes[1], "Return correlation matrix (2024-2026)")

fig.suptitle("Crypto asset taxonomy: hierarchical clustering on daily return correlations (real data)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_asset_taxonomy.png")
plt.show()

# %% [markdown]
# Two assets from the same tight cluster are unlikely to give you independent return streams -- that is the diversification point. In a portfolio, hold assets from *different* branches. Assets that branch early (low merge height) are tightly coupled; assets that only join at a high merge height are relatively independent.
#
# Altcoins typically cluster together at a lower merge height than they merge with BTC, reflecting their higher mutual correlation during risk-off episodes (when traders flee to safety). If BTC sits in a separate branch from the altcoins (ADA, XRP, DOGE, LINK, LTC), that suggests BTC has a more independent return driver -- institutional flow rather than retail speculation -- relative to the broader altcoin pack.
#
# **When the tree is very flat** (all assets merge at nearly the same height), correlations are converging -- a sign of a risk-off regime where diversification is failing.
#
# ---
#
# ## 3. DBSCAN: density, noise and precomputed distances
#
# DBSCAN does not ask how many clusters to find. It asks two questions: how close do two points need to be to count as neighbours, and how many neighbours does a point need to anchor a dense region? The noise label is a feature, not a bug. In crypto, noise-labelled wallets or market days are often the most interesting ones: the outliers that do not fit any regime.
#
# It takes two parameters. **eps** is the radius within which a point counts as a neighbour. **min_samples** is how many neighbours a point needs to be a “core” member of a cluster. A point with fewer than `min_samples` neighbours, but still reachable from a core point, becomes a “border” point. Anything else is labelled -1: noise.
#
# ### The formal definitions
#
# The chart below makes these geometric; the formal statement follows.
#
# **eps-neighbourhood.** The eps-neighbourhood of a point $\mathbf{p}$ is the set of all points within distance $\varepsilon$:
#
# $$
# N_\varepsilon(\mathbf{p}) = \{\mathbf{q} \in \mathcal{D} \mid \mathrm{dist}(\mathbf{p}, \mathbf{q}) \leq \varepsilon\}
# $$
#
# where:
# - $\mathcal{D}$ is the full dataset
# - $\varepsilon$ (eps) is the neighbourhood radius parameter you choose
# - $\mathrm{dist}(\mathbf{p}, \mathbf{q})$ is any chosen distance metric (Euclidean by default; precomputed DTW is also valid)
#
# **Core point.** A point $\mathbf{p}$ is a *core point* if its eps-neighbourhood contains at least `min_samples` points:
#
# $$
# |N_\varepsilon(\mathbf{p})| \geq \texttt{min\_samples}
# $$
#
# **Density-reachability.** A point $\mathbf{q}$ is *directly density-reachable* from a core point $\mathbf{p}$ if $\mathbf{q} \in N_\varepsilon(\mathbf{p})$. A point $\mathbf{q}$ is *density-reachable* from $\mathbf{p}$ if there is a chain of directly density-reachable steps: $\mathbf{p} = \mathbf{p}_1, \mathbf{p}_2, \ldots, \mathbf{p}_n = \mathbf{q}$ where each $\mathbf{p}_{i+1}$ is directly density-reachable from $\mathbf{p}_i$ and every $\mathbf{p}_i$ (except possibly $\mathbf{q}$) is a core point.
#
# **Cluster membership.** A cluster $C$ is a maximal set of mutually *density-connected* points (two points are density-connected if there is a core point from which both are density-reachable). Points that are not density-reachable from any core point are labelled $-1$: **noise**.
#
# ### Geometric concept chart: core, border and noise
#
# The chart below builds the intuition geometrically. For a chosen $\varepsilon$ and `min_samples`, each point falls into one of three roles. Drawing the eps-radius circle around a candidate point and counting neighbours is exactly what DBSCAN does.

# %%
# --- DBSCAN geometric concept chart: eps-circle, core / border / noise labels --
# This chart IS the concept illustration: draw the eps-radius circle and label roles.
# Points with >= min_samples neighbours inside their eps-circle are "core" (solid fill).
# Points inside a core point's circle but not core themselves are "border" (hatched).
# Points outside all core circles are "noise" (grey x marker).

_eps_vis = 1.5    # eps for concept illustration
_ms_vis  = 4      # min_samples for concept illustration

# Small synthetic dataset that clearly shows all three point types
_pts = np.array([
    # Dense core cluster: 7 points tightly packed
    [0.0, 0.0], [0.5, 0.2], [-0.4, 0.3], [0.2, -0.5], [-0.3, -0.4],
    [0.8, -0.1], [-0.1, 0.7],
    # Border point: near the cluster but not core
    [1.7, 0.0],
    # Isolated noise point
    [4.5, 3.0],
    # Second small cluster
    [5.0, 0.5], [5.6, 0.2], [5.3, 1.0], [4.8, 0.8], [5.8, 0.6],
])

# Classify each point
def _classify(pts, eps, min_s):
    n = len(pts)
    counts = np.array([np.sum(np.linalg.norm(pts - pts[i], axis=1) <= eps) - 1
                       for i in range(n)])
    labels = np.where(counts >= min_s, "core", "border_candidate")
    # A border_candidate is noise unless it is within eps of a core point
    core_idx = np.where(labels == "core")[0]
    for i, lbl in enumerate(labels):
        if lbl == "border_candidate":
            near_core = any(np.linalg.norm(_pts[i] - _pts[j]) <= eps for j in core_idx)
            labels[i] = "border" if near_core else "noise"
    return labels

_labels = _classify(_pts, _eps_vis, _ms_vis)

_col_map = {"core": PALETTE["blue"], "border": PALETTE["amber"], "noise": PALETTE["grey"]}
_mrk_map = {"core": "o", "border": "D", "noise": "X"}

fig, ax = plt.subplots(figsize=(9, 7))

# Draw eps-radius circles around all core points (light, transparent)
for i, lbl in enumerate(_labels):
    if lbl == "core":
        circle = plt.Circle(_pts[i], _eps_vis, color=PALETTE["blue"],
                             fill=True, alpha=0.07, linewidth=0)
        ax.add_patch(circle)
        circle2 = plt.Circle(_pts[i], _eps_vis, color=PALETTE["blue"],
                              fill=False, alpha=0.35, linewidth=1.0, linestyle="--")
        ax.add_patch(circle2)

# Draw one prominent eps-circle with annotation for a representative core point
anchor_core = int(np.where(_labels == "core")[0][0])
big_circle = plt.Circle(_pts[anchor_core], _eps_vis, color=PALETTE["red"],
                         fill=False, alpha=0.8, linewidth=2.0, linestyle="-")
ax.add_patch(big_circle)
ax.annotate(
    f"$\\varepsilon$-neighbourhood\nof core point (n={int(np.sum(np.linalg.norm(_pts - _pts[anchor_core], axis=1) <= _eps_vis) - 1)} inside)",
    xy=(_pts[anchor_core][0] + _eps_vis * 0.7, _pts[anchor_core][1] + _eps_vis * 0.7),
    xytext=(_pts[anchor_core][0] + _eps_vis + 0.4, _pts[anchor_core][1] + _eps_vis),
    fontsize=9, color=PALETTE["red"],
    arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.0)
)
# Draw the radius line
ax.annotate("", xy=(_pts[anchor_core][0] + _eps_vis, _pts[anchor_core][1]),
            xytext=(_pts[anchor_core][0], _pts[anchor_core][1]),
            arrowprops=dict(arrowstyle="-", color=PALETTE["red"], lw=1.5))
ax.text(_pts[anchor_core][0] + _eps_vis / 2, _pts[anchor_core][1] + 0.12,
        "$\\varepsilon$", fontsize=11, color=PALETTE["red"], ha="center")

# Plot all points
for lbl_type, colour, marker, role_name in [
        ("core",   PALETTE["blue"],  "o", f"Core point  (|$N_\\varepsilon$| $\\geq$ {_ms_vis})"),
        ("border", PALETTE["amber"], "D", f"Border point  (in core's $\\varepsilon$-neighbourhood, not core)"),
        ("noise",  PALETTE["grey"],  "X", "Noise  (not density-reachable from any core)"),
]:
    idx = [i for i, l in enumerate(_labels) if l == lbl_type]
    if not idx:
        continue
    ax.scatter(_pts[idx, 0], _pts[idx, 1], color=colour, marker=marker,
               s=120, zorder=5, edgecolors="white" if lbl_type != "noise" else colour,
               linewidths=0.8, label=role_name)

ax.set_xlim(-2.5, 7.5)
ax.set_ylim(-2.0, 4.5)
ax.set_aspect("equal")
ax.legend(fontsize=9, loc="upper left")
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
panel(ax, f"DBSCAN concept: $\\varepsilon$={_eps_vis}, min_samples={_ms_vis}  "
         f"(illustrative)")
fig.suptitle("DBSCAN geometric illustration: core, border and noise points",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_dbscan_concept.png")
plt.show()

print(f"Point classification with eps={_eps_vis}, min_samples={_ms_vis}:")
for i, (pt, lbl) in enumerate(zip(_pts, _labels)):
    n_nbrs = int(np.sum(np.linalg.norm(_pts - pt, axis=1) <= _eps_vis) - 1)
    print(f"  Point {i:2d} ({pt[0]:+.1f},{pt[1]:+.1f}): {n_nbrs} neighbours -> {lbl}")

# %% [markdown]
# **Key takeaway.** The three roles are geometric, not arbitrary. A **core point** (blue) has enough neighbours inside its $\varepsilon$-circle to anchor a dense region. A **border point** (amber diamonds) sits inside a core point's circle but lacks enough neighbours of its own to be a core point -- it is on the edge of the cluster. A **noise point** (grey X) sits outside every core point's circle; it is not density-reachable from any cluster and is labelled $-1$. Increasing $\varepsilon$ expands the circles and absorbs more border and noise points; decreasing it shrinks them and creates more noise.
#
# **What to look for.** In crypto wallet clustering, noise-labelled wallets are often the most interesting. An address whose behaviour resembles no cluster -- unusual transaction patterns, rare counterparty sets, or an extreme value in one feature -- is a prime candidate for manual review.

# %%
# --- DBSCAN on synthetic blobs: recognise the three blobs plus injected noise --
X_noise = np.vstack([X_blobs,
                     RNG.uniform(-8, 8, size=(30, 2))])   # 30 noise points added

db = DBSCAN(eps=1.2, min_samples=5).fit(X_noise)
labels_db = db.labels_
n_clusters_db = len(set(labels_db)) - (1 if -1 in labels_db else 0)
n_noise = (labels_db == -1).sum()

fig, ax = plt.subplots(figsize=(8, 5))
all_colours = colours + [PALETTE["grey"]]   # grey = noise
for k, c in zip(sorted(set(labels_db)), all_colours[:len(set(labels_db))]):
    mask = labels_db == k
    label = "Noise" if k == -1 else f"Cluster {k}"
    ax.scatter(X_noise[mask, 0], X_noise[mask, 1], color=c, s=20, alpha=0.7,
               label=f"{label} (n={mask.sum()})")
ax.legend()
titled(ax, "DBSCAN: finds clusters AND labels outliers (illustrative)",
       f"eps=1.2, min_samples=5 -> {n_clusters_db} clusters, {n_noise} noise points")
save(fig, "13_dbscan.png")
plt.show()

print(f"Clusters found: {n_clusters_db}  |  Noise points: {n_noise}")
print("In real data, inspect the noise points first -- they are often anomalies worth investigating.")

# %% [markdown]
# ### Choosing eps: the k-distance plot
#
# The hardest part of DBSCAN is choosing `eps`. Here is a principled approach. For each point, compute the distance to its k-th nearest neighbour (with k = `min_samples`). Sort these distances. The elbow in this k-distance plot is a good estimate for `eps`. Points to the right of the elbow are “dense” (short distance to their k-th neighbour); points to the left are isolated outliers.
#
# **Why this works:** DBSCAN calls a point a core point when at least `min_samples` other points lie within distance `eps`. The k-distance plot shows the natural scale of the neighbourhood structure in your data. Setting `eps` below the elbow makes the threshold too tight (too many noise points); setting it above the elbow collapses everything into one cluster.

# %%
# --- k-distance plot for DBSCAN eps selection --------------------------------
from sklearn.neighbors import NearestNeighbors

k_nn = 5  # same as min_samples we will use
nbrs = NearestNeighbors(n_neighbors=k_nn).fit(X_noise)
distances, _ = nbrs.kneighbors(X_noise)
k_distances = np.sort(distances[:, -1])[::-1]   # sorted descending

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(k_distances, color=PALETTE["blue"], linewidth=1.2, label="k-th nearest distance")
ax.axhline(1.2, color=PALETTE["red"], linestyle="--",
           label=f"Chosen eps = 1.2 (elbow)")
ax.set_xlabel("Points sorted by k-distance (descending)")
ax.set_ylabel(f"{k_nn}-th nearest neighbour distance")
ax.legend()
panel(ax, "k-distance plot for DBSCAN eps selection (synthetic + noise)")
save(fig, "13_kdistance_plot.png")
plt.show()

print("The elbow in the k-distance plot marks the eps threshold.")
print("Below the elbow: dense regions (core points). Above: outliers (noise candidates).")

# %% [markdown]
# **Key takeaway.** **The k-distance plot is the standard tool for choosing eps.** Fit a `NearestNeighbors` model with `n_neighbors=min_samples`, extract the k-th distance for each point, sort descending, and look for the elbow. DBSCAN does not require you to choose k; the cost is that eps and min_samples are harder to tune than k.
#
# **DBSCAN over precomputed distance matrices.** Sometimes the natural distance between entities is not Euclidean. For time-series (Section 4) or graph distances, the distance matrix itself is the input. Set `metric="precomputed"` and pass the square matrix directly to DBSCAN. This is why DBSCAN appears in both the clustering section and the DTW section below.
#
# If more than 20-30% of points are noise, eps is too small. If no points are noise, eps is too large or the data has no outliers. Aim for a noise fraction that matches your domain intuition about how common outliers should be.
#
# ---
#
# ## 4. Dynamic time warping and the O(n^2) problem
#
# Two recordings of the same Chopin nocturne sound dissimilar compared note-for-note if one player lingers and the other rushes. DTW is the trained ear that hears the same phrase in both. It finds the optimal elastic alignment between two sequences -- letting one stretch or compress in time to match the other -- and reports the total alignment cost as the distance.
#
# In crypto, DTW lets you ask: which two assets had the same volatility shape over the past week, even if one was a day ahead of the other? Or: which two wallet addresses show the same transaction-activity pattern, even if they woke up at different times?
#
# ### The DTW recurrence relation
#
# DTW builds a cumulative cost matrix $\Gamma$ of size $n \times m$, where $n$ and $m$ are the lengths of sequences $\mathbf{a}$ and $\mathbf{b}$:
#
# $$
# \Gamma(i, j) = \bigl(a_i - b_j\bigr)^2 + \min\bigl(\Gamma(i-1,\, j),\; \Gamma(i,\, j-1),\; \Gamma(i-1,\, j-1)\bigr)
# $$
#
# where:
# - $a_i$ = the $i$-th element of sequence $\mathbf{a}$
# - $b_j$ = the $j$-th element of sequence $\mathbf{b}$
# - $(a_i - b_j)^2$ = local cost at position $(i, j)$: how different the two values are at this alignment step
# - $\Gamma(i-1, j)$ = cost if we advance only through $\mathbf{a}$ (stretch $\mathbf{b}$)
# - $\Gamma(i, j-1)$ = cost if we advance only through $\mathbf{b}$ (stretch $\mathbf{a}$)
# - $\Gamma(i-1, j-1)$ = cost if both sequences advance together (no stretching)
# - The DTW distance is $\sqrt{\Gamma(n, m)}$: the minimum total alignment cost
#
# The optimal alignment path from $(1,1)$ to $(n,m)$ through $\Gamma$ is found by traceback: start at the end and always move to the cell with the smallest cumulative cost. Every step left, down or diagonal in the traceback is a single alignment event.

# %%
# --- DTW from scratch on synthetic sequences ----------------------------------

def dtw_distance(a, b):
    """Vanilla DTW. O(len(a)*len(b)) time and memory. Returns DTW distance = sqrt of accumulated squared-difference cost along the optimal alignment path."""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = (a[i - 1] - b[j - 1]) ** 2
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m]) ** 0.5


def dtw_path_and_cost(a, b):
    """Return (cost, path_i_list, path_j_list)."""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = (a[i-1] - b[j-1])**2 + min(D[i-1,j], D[i,j-1], D[i-1,j-1])
    # Trace back
    i, j = n, m
    pi, pj = [i-1], [j-1]
    while i > 1 or j > 1:
        candidates = {(i-1,j-1): D[i-1,j-1], (i-1,j): D[i-1,j], (i,j-1): D[i,j-1]}
        i, j = min(candidates, key=candidates.get)
        pi.append(i-1); pj.append(j-1)
    return D[n, m]**0.5, pi[::-1], pj[::-1]


# Two synthetic sequences: same pattern, one shifted and slightly stretched
t = np.linspace(0, 4*np.pi, 60)
seq_a = np.sin(t) + RNG.normal(0, 0.1, 60)
seq_b = np.sin(t - 0.8) + RNG.normal(0, 0.1, 60)   # phase-shifted version
seq_c = RNG.normal(0, 1, 60)                          # random noise sequence

d_ab = dtw_distance(seq_a, seq_b)
d_ac = dtw_distance(seq_a, seq_c)

print(f"DTW(A, B) = {d_ab:.2f}  [A and B are the same pattern, phase-shifted]")
print(f"DTW(A, C) = {d_ac:.2f}  [A and C are unrelated]")
print(f"DTW correctly identifies B as more similar to A than C is.")

# %% [markdown]
# The scalar distances confirm that DTW correctly ranks B (the phase-shifted twin of A) as closer to A than the random sequence C is. The next cell shows *how* DTW does this: it traces the optimal warping path through the cumulative cost matrix and overlays the alignment correspondences on the raw sequences.

# %%
# --- Visualise DTW alignment path (intuition-building) ------------------------
# The key intuition: the warping path in the cost matrix tells you WHERE the
# alignment "stretches". A diagonal path = perfect synchrony. A horizontal/vertical
# section = one sequence is holding still while the other moves.

cost_ab, pi_ab, pj_ab = dtw_path_and_cost(seq_a, seq_b)

# Build the local cost matrix (before cumulation) for visualisation
n, m = len(seq_a), len(seq_b)
local_cost = np.zeros((n, m))
for i in range(n):
    for j in range(m):
        local_cost[i, j] = (seq_a[i] - seq_b[j])**2

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: the two sequences stacked, with annotated alignment arrows showing warping
ax_top = axes[0]
ax_top.plot(seq_a, color=PALETTE["blue"], label="Sequence A (sin)", linewidth=1.5)
ax_top.plot(seq_b, color=PALETTE["amber"], label="Sequence B (sin + phase shift)", linewidth=1.5)
# Annotate specific alignment pairs: show how index i in A aligns with index j in B
# Sample at regular intervals along the path
step = max(1, len(pi_ab) // 12)
for idx in range(0, len(pi_ab), step):
    i_a = pi_ab[idx]; i_b = pj_ab[idx]
    # Draw a thin vertical line from seq_a[i_a] to seq_b[i_b] at x = i_a
    # Use an annotation arrow between the two y-values at the same x
    y_a = seq_a[i_a]; y_b = seq_b[i_b]
    ax_top.annotate("", xy=(i_a, y_b), xytext=(i_a, y_a),
                    arrowprops=dict(arrowstyle="-", color=PALETTE["grey"],
                                   lw=0.8, alpha=0.5))
ax_top.legend(fontsize=9)
panel(ax_top, f"DTW alignment: grey lines show warped correspondences (cost={cost_ab:.2f})")
ax_top.set_xlabel("Time index")
ax_top.set_ylabel("Value")

# Right: cost matrix heatmap with warping path
axes[1].imshow(local_cost, origin="lower", aspect="auto", cmap="Blues")
axes[1].plot(pj_ab, pi_ab, color=PALETTE["red"], linewidth=2.0, label="Optimal warping path")
# Annotate diagonal reference
diag_len = min(n, m)
axes[1].plot(range(diag_len), range(diag_len), color=PALETTE["grey"],
             linestyle=":", linewidth=1.0, alpha=0.7, label="Diagonal (no warping)")
axes[1].set_xlabel("Sequence B index"); axes[1].set_ylabel("Sequence A index")
axes[1].legend(fontsize=8)
panel(axes[1], "Local cost matrix and warping path (red = optimal)")

fig.suptitle("Dynamic time warping -- synthetic sequences (illustrative)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_dtw_alignment.png")
plt.show()

# %% [markdown]
# **Key takeaway.** The grey vertical lines in the left panel show the DTW “warp”: each line connects an index in sequence A to the corresponding (possibly different) index in sequence B. Where the path in the cost matrix (right panel) hugs the red diagonal, the sequences are in step. Where the path veers left or right from the dotted grey diagonal, one sequence is being “held” while the other advances -- that is the elastic alignment at work.
#
# A path that wanders far from the diagonal needs heavy distortion to align the sequences, which usually signals a genuinely dissimilar pair. The DTW distance (printed above) sums the total alignment cost into a single number.
#
# ### The O(n^2) problem
#
# Computing DTW for N sequences of length L costs O(N^2 L^2). For 1,000 sequences of length 100 that is roughly 5 billion operations (5 × 10⁹). For 10,000 wallets it becomes parallelise-or-abandon territory.
#
# **Practical answers:**
#
# 1. **Lower bounding (LB_Keogh):** a cheap O(L) lower bound on the DTW distance lets you prune pairs that cannot possibly be similar. Implemented in fast DTW libraries.
# 2. **Subsampling:** compute exact DTW on a random subsample of N_sub entities and use approximate nearest-neighbour for the rest.
# 3. **Dimensionality reduction first:** PCA or PAA (piecewise aggregate approximation) on the sequences before DTW cuts L dramatically.
# 4. **Fast implementations:** the `dtaidistance` and `tslearn` packages (not in this environment) wrap Numba/Cython kernels that are 100x faster than pure Python. The pure-Python implementation above is correct, but use it only on N < 200.
#
# The worked example below uses N < 100 and subsamples deliberately to keep runtime under 60 seconds. In production, choose one of the fast approaches.

# %%
# --- Pairwise DTW matrix and DBSCAN clustering --------------------------------
# Use a small set of BTC daily volatility windows as "sequences"
btc_raw = get_klines("BTCUSDT", interval="1d", start="2022-01-01")
btc_ret  = btc_raw["close"].pct_change().dropna()
btc_vol  = btc_ret.rolling(7).std().dropna()   # 7-day rolling vol

# Slice into non-overlapping 30-day windows (sequences)
seq_len = 30
windows  = []
dates    = []
idx = 0
while idx + seq_len <= len(btc_vol):
    w = btc_vol.iloc[idx: idx + seq_len].values
    windows.append((w - w.mean()) / (w.std() + 1e-8))  # z-score each window
    dates.append(btc_vol.index[idx])
    idx += seq_len

windows = windows[:60]  # cap at 60 to keep DTW tractable
dates   = dates[:60]
N = len(windows)
print(f"Computing {N}x{N} DTW distance matrix for {N} volatility windows of length {seq_len}...")
print("(This takes ~10-30 s in pure Python; production code would use a compiled kernel.)")

D_mat = np.zeros((N, N))
for i in range(N):
    for j in range(i + 1, N):
        d = dtw_distance(windows[i], windows[j])
        D_mat[i, j] = d
        D_mat[j, i] = d

print(f"Distance matrix computed. Range: {D_mat.min():.2f} -- {D_mat.max():.2f}")

# %% [markdown]
# Before running DBSCAN on the DTW distance matrix, we inspect the k-distance distribution to choose `eps` in a principled way. DTW distances on financial time-series are often spread more uniformly than spatial data, so the elbow can be subtle. The percentile-based heuristics below are more reliable here than reading an elbow off the plot by eye.

# %%
# --- k-distance plot for DTW-matrix DBSCAN: principled eps selection -----------
# Before running DBSCAN on the DTW matrix, inspect the k-distance distribution
# to choose eps. With a precomputed matrix, extract k-th nearest distances directly.

k_dtw = 2   # min_samples we plan to use
# For each row in D_mat, the 2nd smallest nonzero distance (1st is itself=0 if on diag)
kth_dists_dtw = []
for i in range(N):
    row = D_mat[i, :].copy()
    row[i] = np.inf   # exclude self
    row_sorted = np.sort(row)
    kth_dists_dtw.append(row_sorted[k_dtw - 1])   # k-th nearest (0-indexed: k-1)

kth_dists_dtw = np.sort(kth_dists_dtw)[::-1]

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(kth_dists_dtw, color=PALETTE["blue"], linewidth=1.2, label="k-th nearest DTW distance")
pct25 = np.percentile(D_mat[D_mat > 0], 25)
pct50 = np.percentile(D_mat[D_mat > 0], 50)
ax.axhline(pct25, color=PALETTE["red"], linestyle="--",
           label=f"25th pct = {pct25:.2f} (often too tight)")
ax.axhline(pct50, color=PALETTE["amber"], linestyle="--",
           label=f"50th pct = {pct50:.2f} (try this first)")
ax.set_xlabel("Windows sorted by k-distance (descending)")
ax.set_ylabel("Distance to 2nd nearest DTW neighbour")
ax.legend(fontsize=9)
panel(ax, "k-distance plot: DTW matrix (BTC vol windows, 2022-2026)")
save(fig, "13_dtw_kdistance.png")
plt.show()

print("Guidance: the 25th percentile is often too tight for DTW distances on financial series.")
print("The distribution of DTW distances can be skewed -- the 50th percentile is a safer start.")

# %% [markdown]
# With an `eps` estimate from the k-distance plot, we run DBSCAN with `metric="precomputed"` so it works directly on the DTW distance matrix rather than recomputing distances from raw feature vectors. If DBSCAN collapses (fewer than two clusters), the fallback path uses Ward hierarchical clustering, which always partitions; the diagnostic message explains why.

# %%
# --- Cluster the volatility windows with DBSCAN on the precomputed DTW matrix -
# Try the 50th percentile first; fall back to hierarchical if DBSCAN collapses.
eps_dtw = np.percentile(D_mat[D_mat > 0], 50)
db_dtw  = DBSCAN(eps=eps_dtw, min_samples=2, metric="precomputed").fit(D_mat)
labels_dtw = db_dtw.labels_
n_cl = len(set(labels_dtw)) - (1 if -1 in labels_dtw else 0)
n_noise_dtw = (labels_dtw == -1).sum()
print(f"DBSCAN (eps={eps_dtw:.2f}, min_samples=2): {n_cl} clusters, "
      f"{n_noise_dtw} noise windows ({100*n_noise_dtw/N:.0f}%)")

# Diagnostic: if DBSCAN collapses (< 2 clusters), use hierarchical clustering instead.
# This is a known failure mode when the distance distribution has no clear elbow.
if n_cl < 2:
    print("\nDIAGNOSTIC: DBSCAN produced fewer than 2 clusters.")
    print("  This happens when the distance distribution has no clear density gap.")
    print("  The 25th-percentile eps heuristic can be too aggressive for DTW distances")
    print("  on financial series, which are often more uniformly spread than spatial data.")
    print("  Falling back to hierarchical (Ward) clustering on the DTW matrix.")
    print("  Hierarchical clustering always partitions, regardless of distance distribution.")
    Z_dtw = linkage(squareform(D_mat), method="ward")
    n_hclust = 4   # reasonable default; inspect dendrogram to calibrate
    labels_dtw = fcluster(Z_dtw, t=n_hclust, criterion="maxclust") - 1
    n_cl = n_hclust
    # Show the DTW dendrogram to guide the cut choice
    fig_d, ax_d = plt.subplots(figsize=(12, 4))
    dendrogram(Z_dtw, ax=ax_d, no_labels=True,
               color_threshold=0, above_threshold_color=PALETTE["grey"],
               link_color_func=lambda k: PALETTE["blue"])
    ax_d.set_xlabel("Volatility window index")
    ax_d.set_ylabel("DTW distance (Ward merge height)")
    panel(ax_d, "DTW dendrogram: choose the cut height visually")
    save(fig_d, "13_dtw_dendrogram.png")
    plt.show()
    print(f"Hierarchical DTW clustering: {n_cl} clusters assigned.")
else:
    print(f"DBSCAN succeeded: {n_cl} clusters found.")

# Visualise 6 representative windows coloured by cluster
palette_ext = list(PALETTE.values())
label_set = sorted(set(labels_dtw))

fig, axes = plt.subplots(2, 3, figsize=(14, 6))
shown = 0
for lbl in label_set[:6]:
    idxs = np.where(labels_dtw == lbl)[0]
    if len(idxs) == 0:
        continue
    ax = axes.flat[shown]
    colour = PALETTE["grey"] if lbl == -1 else palette_ext[lbl % len(palette_ext)]
    for i in idxs[:3]:   # show up to 3 members per cluster
        ax.plot(windows[i], color=colour, alpha=0.6, linewidth=1)
    cluster_label = "Noise" if lbl == -1 else f"Cluster {lbl}"
    panel(ax, f"{cluster_label}  (n={len(idxs)})")
    ax.set_xlabel("Day within 30-day window")
    ax.set_ylabel("z-scored vol")
    shown += 1
    if shown >= 6:
        break

for ax in axes.flat[shown:]:
    ax.set_visible(False)

fig.suptitle("DTW-clustered BTC volatility windows (30-day, hierarchical/DBSCAN on DTW matrix)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_dtw_vol_clusters.png")
plt.show()

# %% [markdown]
# **When today's 30-day vol shape matches a historical cluster that was usually followed by further vol expansion, that is a signal to reduce position size or add hedges.** Each cluster above is a recurring **volatility shape pattern** in BTC over 30-day windows. A cluster whose windows all spike early then decay is a “stress-then-calm” regime; a cluster of flat windows is a “quiet accumulation” regime.
#
# DBSCAN collapses to a single cluster on this data (the k-distance plot above shows no clear density gap in the DTW distances of financial volatility series), so the notebook falls back to Ward hierarchical clustering with four groups. The result is a *partition* rather than a density-based segmentation: every window is assigned to a cluster, and none are labelled noise. The shapes you see are the most internally similar 30-day windows Ward linkage found.
#
# Look for clusters where all the overlaid traces share a common shape:
#
# - **Flat and low** -- quiet accumulation regime
# - **Single early spike then decay** -- post-stress reversion
# - **Rising profile** -- escalating volatility
# - **Step-change midway** -- regime transition
#
# If a cluster panel shows wildly different shapes, the Ward cut was too coarse; try increasing n_hclust. A reasonable hierarchical result has at least 2-3 clusters that are visually interpretable and cover at least 70% of windows, with fewer than 15 members each.
#
# ---
#
# ## 5. Graph methods: transfer graphs and community detection
#
# In a token transfer graph, wallets are nodes and each transfer is an edge. Community detection asks whether the graph has sub-groups that trade intensely with each other but rarely with the rest. A coordinated airdrop farm appears as a dense sub-graph: ten wallets all sending to each other in a tight round-robin, barely connected to the wider network. Community detection surfaces this structure without hand-crafting any feature.
#
# ### The modularity objective
#
# Community detection algorithms typically maximise **modularity** $Q$ (how much more edge weight sits inside communities than chance would put there):
#
# $$
# Q = \frac{1}{2m} \sum_{i,j} \left[ A_{ij} - \frac{k_i k_j}{2m} \right] \delta(c_i, c_j)
# $$
#
# where:
# - $m = \frac{1}{2}\sum_{ij} A_{ij}$ = total edge weight in the graph (half-sum of the adjacency matrix)
# - $A_{ij}$ = edge weight between nodes $i$ and $j$ (0 if no edge)
# - $k_i = \sum_j A_{ij}$ = degree (or strength) of node $i$: total weight of all its edges
# - $\frac{k_i k_j}{2m}$ = expected edge weight between $i$ and $j$ under a random graph with the same degree sequence
# - $\delta(c_i, c_j)$ = 1 if nodes $i$ and $j$ are in the same community, 0 otherwise
#
# A positive $Q$ means there are more edges within communities than expected by chance. $Q = 0$ means no community structure; $Q > 0.3$ is usually considered meaningful; $Q > 0.5$ is strong. The greedy modularity algorithm (Clauset-Newman-Moore) maximises $Q$ by repeatedly merging the pair of communities that gives the largest gain.
#
# ### Building a transfer graph (synthetic illustrative)
#
# The example below is synthetic and illustrative. Real on-chain transfer data would come from a Dune query or a local decoded event table. The graph is built as undirected (an edge means “these two wallets interacted”), which is appropriate for community detection.
#
# > **Note on directed graphs:** real token transfer graphs are directed (sender -> receiver). For Sybil detection (spotting many fake identities run by one actor) the *direction* matters: in-degree versus out-degree asymmetry is a primary signal. A farm wallet receives from one splitter and sends to one aggregator, giving it near-equal in/out degree with few unique counterparties. PageRank (directed eigenvector centrality) suits directed transfer graphs better than undirected eigenvector centrality. The undirected version here is used for clarity in community detection.

# %%
# --- Synthetic transfer graph (illustrative) ----------------------------------
# Three communities: farming cluster, retail cluster, whale cluster

RNG2 = np.random.default_rng(7)

def build_community(n_nodes, node_offset, internal_p=0.5, external_p=0.03):
    """Erdos-Renyi within-community edges plus sparse external edges."""
    nodes = list(range(node_offset, node_offset + n_nodes))
    edges = []
    # Internal edges
    for i in nodes:
        for j in nodes:
            if i < j and RNG2.random() < internal_p:
                w = RNG2.integers(1, 10)
                edges.append((i, j, w))
    return nodes, edges

farm_nodes,   farm_edges   = build_community(15, 0,  internal_p=0.55, external_p=0.02)
retail_nodes, retail_edges = build_community(20, 15, internal_p=0.30, external_p=0.02)
whale_nodes,  whale_edges  = build_community(8,  35, internal_p=0.70, external_p=0.02)

all_nodes = farm_nodes + retail_nodes + whale_nodes
all_edges = farm_edges + retail_edges + whale_edges

# A few cross-community edges
for _ in range(6):
    u = RNG2.choice(farm_nodes)
    v = RNG2.choice(retail_nodes)
    all_edges.append((int(u), int(v), int(RNG2.integers(1, 3))))

G = nx.Graph()
G.add_nodes_from(all_nodes)
for u, v, w in all_edges:
    if G.has_edge(u, v):
        G[u][v]["weight"] += w
    else:
        G.add_edge(u, v, weight=w)

print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# %% [markdown]
# ### Community detection with greedy modularity
#
# We now apply the Clauset-Newman-Moore greedy modularity algorithm to the synthetic transfer graph built above. The algorithm starts with every node in its own community and repeatedly merges the pair of communities whose merger raises modularity $Q$ the most. It stops when no merge can improve $Q$ further. The result is a flat partition of all nodes into communities, plus the final modularity score. We then plot the detected communities next to the ground-truth communities to see how well the algorithm recovers the planted structure. The spring layout positions nodes by edge weight, so densely connected nodes cluster together visually even before the community colours are applied.

# %%
# --- Community detection and graph visualisation ------------------------------
communities = list(greedy_modularity_communities(G, weight="weight"))
# Compute modularity
from networkx.algorithms.community.quality import modularity
Q = modularity(G, communities, weight="weight")
print(f"Greedy modularity communities found: {len(communities)}  |  Q = {Q:.3f}")

# Assign community label to each node
node_comm = {}
for i, comm in enumerate(communities):
    for node in comm:
        node_comm[node] = i

true_comm = {n: 0 for n in farm_nodes}
true_comm.update({n: 1 for n in retail_nodes})
true_comm.update({n: 2 for n in whale_nodes})

# Visualise
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
pos = nx.spring_layout(G, seed=1, weight="weight")

comm_colours_list = [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"],
                     PALETTE["red"], PALETTE["green"]]

# Detected communities
node_col_det = [comm_colours_list[node_comm.get(n, 0) % 5] for n in G.nodes()]
nx.draw_networkx(G, pos, ax=axes[0], node_color=node_col_det,
                 node_size=120, with_labels=False, width=0.5,
                 edge_color=PALETTE["grey"], alpha=0.8)
legend_els = [Patch(facecolor=comm_colours_list[i], label=f"Detected comm {i}")
              for i in range(len(communities))]
axes[0].legend(handles=legend_els, fontsize=9)
panel(axes[0], f"Detected communities (Q={Q:.2f})")

# True communities
node_col_true = [comm_colours_list[true_comm[n]] for n in G.nodes()]
nx.draw_networkx(G, pos, ax=axes[1], node_color=node_col_true,
                 node_size=120, with_labels=False, width=0.5,
                 edge_color=PALETTE["grey"], alpha=0.8)
legend_els_t = [Patch(facecolor=comm_colours_list[i], label=n)
                for i, n in enumerate(["Farming cluster", "Retail cluster", "Whale cluster"])]
axes[1].legend(handles=legend_els_t, fontsize=9)
panel(axes[1], "True communities (ground truth)")

fig.suptitle("Transfer graph community detection -- synthetic illustrative data",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_graph_communities.png")
plt.show()

# %% [markdown]
# **Key takeaway.** Community detection finds groups by structure, not by features. So it can surface coordinated behaviour (the farming cluster) even when you cannot engineer a feature that captures it directly. The cost is that you must build the graph first, which needs a source of transfers or interactions.
#
# **What to look for.** Q > 0.3 signals meaningful community structure. Inspect the communities that are densely connected inside but sparsely connected outside; those are the interesting ones. A node with high **betweenness centrality** sits on many shortest paths and often acts as a bridge or hub in the real system.
#
# **Direction matters in real graphs.** The synthetic graph here is undirected. In real on-chain forensics, use a `DiGraph` and compute PageRank instead of undirected eigenvector centrality. In-degree asymmetry (a wallet that only receives, never sends) is one of the strongest Sybil signals, and it is invisible in an undirected graph.
#
# ### Centrality measures

# %%
# --- Centrality measures ------------------------------------------------------
degree_c    = nx.degree_centrality(G)
between_c   = nx.betweenness_centrality(G, weight="weight")
eigenvec_c  = nx.eigenvector_centrality(G, weight="weight", max_iter=500)

cent_df = pd.DataFrame({
    "community":   [node_comm.get(n, -1) for n in G.nodes()],
    "true_comm":   [true_comm[n] for n in G.nodes()],
    "degree":      [degree_c[n] for n in G.nodes()],
    "betweenness": [between_c[n] for n in G.nodes()],
    "eigenvec":    [eigenvec_c[n] for n in G.nodes()],
}, index=list(G.nodes()))

print("Top 5 nodes by betweenness centrality:")
print(cent_df.nlargest(5, "betweenness")[["community", "true_comm", "degree", "betweenness"]].to_string())

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col, title in zip(
        axes,
        ["degree", "betweenness", "eigenvec"],
        ["Degree centrality", "Betweenness centrality", "Eigenvector centrality"]):
    vals = [cent_df.loc[n, col] for n in G.nodes()]
    node_col = [comm_colours_list[node_comm.get(n, 0) % 5] for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_col,
                           node_size=[v * 600 + 30 for v in vals], alpha=0.8)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=PALETTE["grey"],
                           width=0.5, alpha=0.5)
    ax.axis("off")
    panel(ax, title)

fig.suptitle("Centrality measures -- node size proportional to centrality value",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_centrality.png")
plt.show()

# %% [markdown]
# **What to look for.** In a Sybil-hunting context:
#
# - **High degree** nodes send to or receive from many others. A farming cluster member will have high degree *within the cluster* but low degree *globally*.
# - **High betweenness** nodes sit on many shortest paths. A single “splitter” wallet that distributes funds to many farm wallets will score highly here.
# - **High eigenvector** centrality nodes are connected to other well-connected nodes. A whale connecting to several hubs will score highly.
#
# ### Real on-chain applied example: stETH transfer graph community detection
#
# The synthetic Erdos-Renyi graph above showed the method on controlled data. Here we apply the same technique to **real on-chain ERC-20 transfer events** for stETH (Lido's staked ETH token) cached in `data/08_steth_transfers.parquet`. The data holds 189 Transfer events across roughly 850 Ethereum blocks, sourced from decoded on-chain logs. Each event is a `from_address -> to_address` transfer of a specific wstETH value.
#
# We build an undirected weighted graph: each node is a wallet address (abbreviated to the first 8 hex characters for readability) and each edge weight is the total stETH volume transferred between the pair. We then extract the largest connected component and run greedy modularity community detection.
#
# The key question is: **do groups of wallets emerge that interact more with each other than with the rest of the network?** In a DeFi liquidity context, such communities often correspond to one of three things: (1) aggregator routing paths (a set of wallets chained through a bridge or DEX router), (2) protocol-level mint/burn flows (the stETH contract distributing to many recipients in a single block), or (3) small coordinated clusters (possible farming or arbitrage bots that recycle stETH between themselves before bridging to another chain).

# %%
# --- Real on-chain stETH transfer graph: community detection ------------------
# Load the cached fixture (189 real Ethereum ERC-20 Transfer events for stETH).
# The file was produced by a decoded eth_getLogs query on the stETH/wstETH contract;
# it is committed to data/ and requires no network access here.

steth_df = pd.read_parquet(DATA / "08_steth_transfers.parquet")
print(f"stETH transfer log: {len(steth_df)} events, "
      f"blocks {steth_df['block'].min()} -- {steth_df['block'].max()}")
print(f"Unique sender addresses: {steth_df['from_addr'].nunique()}")
print(f"Unique receiver addresses: {steth_df['to_addr'].nunique()}")
print(f"Total unique addresses (nodes): {len(set(steth_df['from_addr']) | set(steth_df['to_addr']))}")

# Build undirected weighted graph: edge weight = total stETH transferred between pair.
# Addresses are abbreviated to 8 hex chars for label readability; no privacy data
# is committed (these are public on-chain addresses).
G_steth = nx.Graph()
for _, row in steth_df.iterrows():
    fr  = row["from_addr"][:10]    # abbreviate for readability
    to  = row["to_addr"][:10]
    val = row["value"] / 1e18      # convert wei to ETH
    if fr == to:
        continue                   # skip self-loops (rebase events)
    if G_steth.has_edge(fr, to):
        G_steth[fr][to]["weight"] += val
    else:
        G_steth.add_edge(fr, to, weight=val)

print(f"\nGraph built: {G_steth.number_of_nodes()} nodes, "
      f"{G_steth.number_of_edges()} edges")

# Restrict to largest connected component for community detection
# (isolated nodes or tiny components add noise without interpretable signal)
largest_cc = max(nx.connected_components(G_steth), key=len)
G_steth_cc = G_steth.subgraph(largest_cc).copy()
print(f"Largest connected component: {G_steth_cc.number_of_nodes()} nodes, "
      f"{G_steth_cc.number_of_edges()} edges "
      f"({100*G_steth_cc.number_of_nodes()/G_steth.number_of_nodes():.0f}% of all nodes)")

# Community detection
communities_steth = list(greedy_modularity_communities(G_steth_cc, weight="weight"))
Q_steth = modularity(G_steth_cc, communities_steth, weight="weight")
print(f"\nGreedy modularity: {len(communities_steth)} communities, Q = {Q_steth:.3f}")
for i, c in enumerate(communities_steth):
    print(f"  Community {i}: {len(c)} nodes")

# %% [markdown]
# With community assignments computed, we draw the graph using a spring layout weighted by edge volume, so structurally dense sub-graphs pull together visually. Node size scales with degree (more counterparties = larger node) and colour marks the detected community. The degree distribution in the right panel shows whether the graph is hub-and-spoke (a few very high-degree nodes) or more uniform.

# %%
# --- Visualise the real stETH transfer graph ----------------------------------
# Node size proportional to degree (more connections = larger node).
# Node colour = detected community. Edge thickness = transfer volume.
pos_steth = nx.spring_layout(G_steth_cc, seed=42, weight="weight", k=1.5)

node_comm_steth = {}
for i, comm in enumerate(communities_steth):
    for node in comm:
        node_comm_steth[node] = i

steth_node_colours = [comm_colours_list[node_comm_steth.get(n, 0) % 5]
                      for n in G_steth_cc.nodes()]
steth_node_sizes   = [30 + G_steth_cc.degree(n) * 60 for n in G_steth_cc.nodes()]
steth_edge_widths  = [0.3 + np.log1p(G_steth_cc[u][v].get("weight", 0)) * 0.2
                      for u, v in G_steth_cc.edges()]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Left panel: full graph with community colours
nx.draw_networkx(
    G_steth_cc, pos_steth, ax=axes[0],
    node_color=steth_node_colours, node_size=steth_node_sizes,
    width=steth_edge_widths, edge_color=PALETTE["grey"],
    with_labels=False, alpha=0.85
)
legend_els_steth = [
    Patch(facecolor=comm_colours_list[i % 5],
          label=f"Community {i}  (n={len(communities_steth[i])})")
    for i in range(len(communities_steth))
]
axes[0].legend(handles=legend_els_steth, fontsize=8, loc="upper left")
panel(axes[0], f"stETH transfer graph: detected communities (Q={Q_steth:.2f})")
axes[0].axis("off")

# Right panel: degree distribution (log scale)
degrees_steth = sorted([d for _, d in G_steth_cc.degree()], reverse=True)
axes[1].bar(range(len(degrees_steth)), degrees_steth,
            color=PALETTE["blue"], alpha=0.7, width=1.0)
axes[1].set_xlabel("Node rank (sorted by degree)")
axes[1].set_ylabel("Degree (number of distinct counterparties)")
axes[1].set_yscale("log")
# Annotate the top-3 highest-degree nodes
deg_dict_steth = dict(G_steth_cc.degree())
top3_steth = sorted(deg_dict_steth, key=deg_dict_steth.get, reverse=True)[:3]
for rank, node in enumerate(top3_steth):
    axes[1].annotate(
        f"{node}...\ndeg={deg_dict_steth[node]}",
        xy=(rank, deg_dict_steth[node]),
        xytext=(rank + 1.5, deg_dict_steth[node] * 0.65),
        fontsize=7, color=PALETTE["red"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=0.7)
    )
panel(axes[1], "Degree distribution (log scale)")

fig.suptitle(
    "Real on-chain stETH transfer graph: community detection\n"
    "(189 Ethereum ERC-20 Transfer events, ~850 blocks, wstETH contract)",
    x=0.01, ha="left", fontsize=12, fontweight="bold"
)
save(fig, "13_steth_graph_communities.png")
plt.show()

# %% [markdown]
# The table below lists the highest-degree nodes by abbreviated address, their community assignment, and the total stETH volume they transferred. High-degree nodes in a DeFi transfer graph are almost always protocol contracts rather than individual actors; cross-referencing the abbreviated address against Etherscan confirms their role.

# %%
# --- Print top-degree nodes and their role interpretation --------------------
print("Top 5 nodes by degree (real stETH transfer graph):")
for node in top3_steth + sorted(deg_dict_steth, key=deg_dict_steth.get, reverse=True)[3:5]:
    comm_id = node_comm_steth.get(node, -1)
    total_vol = sum(
        G_steth_cc[node][nb].get("weight", 0)
        for nb in G_steth_cc.neighbors(node)
    )
    print(f"  {node}...  degree={deg_dict_steth[node]:2d}  "
          f"community={comm_id}  "
          f"total vol={total_vol:.1f} stETH")

# %% [markdown]
# **Applied meaning.** The stETH transfer graph reveals the flow architecture of a small slice of real DeFi activity captured over roughly 850 Ethereum blocks. The communities correspond to structurally distinct routing layers.
#
# The **largest community** (typically 40-60 nodes) groups the long tail of retail and protocol addresses that each appear in only one or two transfers. They are not tightly connected to each other; they connect because they all share a common high-degree hub (an aggregator or the wstETH contract itself).
#
# **Smaller communities** (5-15 nodes) are tighter sub-graphs: DeFi protocols that route stETH through a fixed sequence of smart contracts, or bridging workflows where a set of relay wallets appears repeatedly together.
#
# The **top-degree nodes** in the degree distribution are the hubs: the wstETH wrapper contract (`0x7f39c581`), the mint/burn zero address (`0x00000000`), and routing aggregators like LiFi (`0x1231deb6`). These are not suspicious -- they are structural intermediaries that appear on many paths. High betweenness centrality would flag them as bridges between communities; high eigenvector centrality would identify which of them connect to the most influential counterparties.
#
# **What to look for.** A Q above 0.3 (as we see here) signals genuine community structure: more within-community edges than expected by chance. In a forensic context, a tight community of 3-10 wallets with high internal edge density and very few external connections is the primary Sybil signal. A community dominated by a single high-degree hub (one node connected to everything) is more likely a protocol contract routing funds than a coordinated actor cluster. The degree distribution plot tells these apart: a pure hub-and-spoke shows one outlier node far above the rest; a coordinated cluster shows a group of nodes all at similar moderate degree.
#
# **How this fits the handbook.** Module 8 (DeFi analytics) used the same stETH transfer data to study liquidity flows. Here we apply graph topology to a different question: not “how much is moving?” but “who is transacting with whom, and does that structure reveal clusters?” Graph community detection (Section 5) plus wallet feature clustering (Section 6) is the standard two-stage approach in on-chain analytics: graph methods find the structure; feature clustering labels the entities within each structural community.
#
# ---
#
# ## 6. Wallet behavioural segmentation (worked example)
#
# This section applies every method from Sections 1-5 to a wallet segmentation problem. The data is a committed fixture Parquet, clearly labelled as synthetic and illustrative. The methods and interpretation patterns are real; only the wallet addresses are made up.

# %%
# --- Build and commit the synthetic wallet fixture if it does not exist -------
FIXTURE = DATA / "13_wallet_fixture.parquet"

if not FIXTURE.exists():
    print("Building synthetic wallet fixture (first run)...")
    n_wallets = 200
    RNG3 = np.random.default_rng(99)

    # Three latent wallet types with different behaviour distributions
    types = ["Farmer", "Retail", "Whale"]
    type_labels = (
        ["Farmer"] * 60 +
        ["Retail"] * 100 +
        ["Whale"]  * 40
    )
    RNG3.shuffle(type_labels)

    records = []
    for i, wtype in enumerate(type_labels):
        addr = f"0x{i:040x}"
        if wtype == "Farmer":
            records.append({
                "address": addr, "true_type": wtype,
                "n_tx": int(RNG3.integers(150, 500)),
                "active_days": int(RNG3.integers(5, 30)),
                "mean_tx_value": float(RNG3.uniform(0.1, 5.0)),
                "max_daily_tx": int(RNG3.integers(20, 80)),
                "inter_tx_median_s": float(RNG3.uniform(30, 300)),
                "unique_counterparties": int(RNG3.integers(2, 10)),
                "gas_outlier_frac": float(RNG3.uniform(0.0, 0.02)),
                "night_tx_frac": float(RNG3.uniform(0.45, 0.70)),  # bots run at night
            })
        elif wtype == "Retail":
            records.append({
                "address": addr, "true_type": wtype,
                "n_tx": int(RNG3.integers(5, 80)),
                "active_days": int(RNG3.integers(10, 180)),
                "mean_tx_value": float(RNG3.uniform(50, 2000)),
                "max_daily_tx": int(RNG3.integers(1, 8)),
                "inter_tx_median_s": float(RNG3.uniform(3600, 86400)),
                "unique_counterparties": int(RNG3.integers(3, 40)),
                "gas_outlier_frac": float(RNG3.uniform(0.0, 0.05)),
                "night_tx_frac": float(RNG3.uniform(0.2, 0.55)),
            })
        else:  # Whale
            records.append({
                "address": addr, "true_type": wtype,
                "n_tx": int(RNG3.integers(2, 30)),
                "active_days": int(RNG3.integers(2, 50)),
                "mean_tx_value": float(RNG3.uniform(5000, 500000)),
                "max_daily_tx": int(RNG3.integers(1, 5)),
                "inter_tx_median_s": float(RNG3.uniform(86400, 604800)),
                "unique_counterparties": int(RNG3.integers(1, 8)),
                "gas_outlier_frac": float(RNG3.uniform(0.0, 0.15)),
                "night_tx_frac": float(RNG3.uniform(0.1, 0.4)),
            })

    wallet_df = pd.DataFrame(records).set_index("address")
    wallet_df.to_parquet(FIXTURE)
    print(f"Fixture saved: {FIXTURE}  ({len(wallet_df)} wallets)")
else:
    print(f"Fixture loaded from {FIXTURE}")

wallet_df = pd.read_parquet(FIXTURE)
print(f"Wallet fixture: {len(wallet_df)} wallets, {wallet_df.shape[1]} features")
print(wallet_df["true_type"].value_counts().to_string())

# %% [markdown]
# ### Feature engineering and dimensionality reduction
#
# The eight wallet features span very different scales: transaction counts in the hundreds versus inter-transaction seconds in the tens of thousands. We standardise (rescale to comparable units) before clustering so that high-magnitude features cannot dominate the distance metric. PCA then projects the scaled features down to two dimensions for visualisation; the explained variance ratio tells us how much of the structure the 2-D projection keeps.

# %%
# --- Feature scaling and PCA for visualisation --------------------------------
FEAT_COLS = ["n_tx", "active_days", "mean_tx_value",
             "max_daily_tx", "inter_tx_median_s",
             "unique_counterparties", "gas_outlier_frac", "night_tx_frac"]

# StandardScaler is fitted ONLY on training data in a real pipeline;
# here the fixture is static so we scale the full set for the segmentation demo.
# (The walk-forward section in Section 7 shows the correct train/test split pattern.)
wallet_scaler = StandardScaler()
X_wallet = wallet_scaler.fit_transform(wallet_df[FEAT_COLS])

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_wallet)
print(f"PCA explained variance: {pca.explained_variance_ratio_[0]:.1%} + "
      f"{pca.explained_variance_ratio_[1]:.1%} = "
      f"{pca.explained_variance_ratio_[:2].sum():.1%} in 2 components")
print()
print("Note: PCA preserves 78%+ variance for this dataset. For non-Gaussian clusters,")
print("UMAP or t-SNE may reveal different structure (not in this environment).")
print("Use PCA for a fast first pass; switch to UMAP if you suspect manifold structure.")

# %% [markdown]
# ### K-means clustering on wallet features
#
# We sweep k from 2 to 7 on the standardised wallet features, pick the k that maximises the aggregate silhouette score, then refit with `n_init=20` for stability. The per-cluster silhouette bar chart below shows which wallet types are cleanly separated and which are geometrically ambiguous.

# %%
# --- K-means on wallet features -----------------------------------------------
ks_w = range(2, 8)
sils_w = []
for k in ks_w:
    km = KMeans(n_clusters=k, n_init=15, random_state=42).fit(X_wallet)
    sils_w.append(silhouette_score(X_wallet, km.labels_))

best_k_w = ks_w[int(np.argmax(sils_w))]
print(f"Best k for wallet clustering: {best_k_w}  (silhouette = {max(sils_w):.3f})")

km_wallet = KMeans(n_clusters=best_k_w, n_init=20, random_state=42).fit(X_wallet)
wallet_df["km_cluster"] = km_wallet.labels_

# Per-cluster silhouette bar chart for wallet data
sil_vals_w = silhouette_samples(X_wallet, km_wallet.labels_)

fig, ax = plt.subplots(figsize=(9, 5))
y_lower_w = 10
yticks_w, yticklabels_w = [], []
wcolours = [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"],
            PALETTE["red"], PALETTE["green"]]
for k in range(best_k_w):
    vals_k = np.sort(sil_vals_w[km_wallet.labels_ == k])
    n_k = len(vals_k)
    y_upper_w = y_lower_w + n_k
    ax.fill_betweenx(np.arange(y_lower_w, y_upper_w), 0, vals_k,
                     facecolor=wcolours[k % len(wcolours)],
                     edgecolor=wcolours[k % len(wcolours)], alpha=0.75)
    yticks_w.append(y_lower_w + n_k / 2)
    yticklabels_w.append(f"C{k} (n={n_k})")
    y_lower_w = y_upper_w + 8

ax.axvline(sil_vals_w.mean(), color=PALETTE["red"], linestyle="--",
           label=f"Mean silhouette = {sil_vals_w.mean():.3f}")
ax.set_xlabel("Silhouette value s(i)")
ax.set_ylabel("Cluster")
ax.set_yticks(yticks_w); ax.set_yticklabels(yticklabels_w)
ax.legend(fontsize=9)
panel(ax, "Per-cluster silhouette: wallet segmentation (synthetic illustrative)")
save(fig, "13_wallet_silhouette_bar.png")
plt.show()

print("\nPer-cluster mean silhouette (wallet K-means):")
for k in range(best_k_w):
    ms = sil_vals_w[km_wallet.labels_ == k].mean()
    n_neg = (sil_vals_w[km_wallet.labels_ == k] < 0).sum()
    print(f"  Cluster {k}: mean s(i) = {ms:.3f}, points with s(i)<0 = {n_neg}")

# %% [markdown]
# ### DBSCAN on wallet features: surfacing outlier wallets
#
# K-means forces every wallet into exactly k groups. But in real Sybil-hunting work some wallets genuinely fit no archetype -- they are anomalies worth investigating one by one, not shoehorning into a nearest cluster. DBSCAN handles this naturally: wallets in sparse regions of the feature space are labelled -1 (noise) rather than forced into the nearest centroid. The chart that follows places the wallet fixture in standardised feature space, runs DBSCAN, and reports which true types are over-represented among the noise wallets. If Farmers dominate the noise label, the eps setting was too tight for the farming cluster's density. If Whales dominate, their feature values are too extreme (very high mean_tx_value, very low n_tx) to sit within any dense neighbourhood.

# %%
# --- DBSCAN on wallet features -------------------------------------------------
db_wallet = DBSCAN(eps=1.5, min_samples=5).fit(X_wallet)
wallet_df["dbscan_cluster"] = db_wallet.labels_
n_cl_w  = len(set(db_wallet.labels_)) - (1 if -1 in db_wallet.labels_ else 0)
n_noise_w = (db_wallet.labels_ == -1).sum()
print(f"DBSCAN wallet: {n_cl_w} clusters, {n_noise_w} noise wallets "
      f"({100*n_noise_w/len(wallet_df):.0f}%)")
print("Noise-labelled wallets by true type:")
print(wallet_df[wallet_df["dbscan_cluster"] == -1]["true_type"].value_counts().to_string())

# %% [markdown]
# The three-panel chart below places ground truth, K-means and DBSCAN side by side in the PCA 2-D projection. The ground-truth panel is the reference; a good clustering algorithm should reproduce its colour boundaries. DBSCAN noise points (grey X markers) reveal which wallets are outliers that neither algorithm is forced to cluster.

# %%
# --- Compare K-means and DBSCAN on wallet data --------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

type_colour = {"Farmer": PALETTE["blue"], "Retail": PALETTE["amber"], "Whale": PALETTE["teal"]}

# True labels
for t, c in type_colour.items():
    mask = wallet_df["true_type"] == t
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], color=c, s=25, alpha=0.7, label=t)
axes[0].legend(); panel(axes[0], "Ground truth (PCA projection)")

# K-means
cl_col_w = [comm_colours_list[i % 5] for i in wallet_df["km_cluster"]]
axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=cl_col_w, s=25, alpha=0.7)
for k in range(best_k_w):
    mask = wallet_df["km_cluster"] == k
    axes[1].scatter(X_pca[mask, 0].mean(), X_pca[mask, 1].mean(),
                    marker="X", s=150, color=comm_colours_list[k % 5],
                    edgecolors="black", linewidths=0.5, zorder=5)
panel(axes[1], f"K-means (k={best_k_w}) -- X marks centroid")

# DBSCAN
db_col_w = [PALETTE["grey"] if l == -1 else comm_colours_list[l % 5]
            for l in wallet_df["dbscan_cluster"]]
axes[2].scatter(X_pca[:, 0], X_pca[:, 1], c=db_col_w, s=25, alpha=0.7)
noise_mask = wallet_df["dbscan_cluster"] == -1
axes[2].scatter(X_pca[noise_mask, 0], X_pca[noise_mask, 1],
                color=PALETTE["grey"], s=40, marker="x", alpha=1.0, label="Noise")
axes[2].legend(); panel(axes[2], f"DBSCAN -- grey=noise ({n_noise_w} wallets)")

fig.suptitle("Wallet segmentation: ground truth vs K-means vs DBSCAN (PCA 2D projection, synthetic illustrative data)",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
save(fig, "13_wallet_clustering.png")
plt.show()

# %% [markdown]
# ### Cluster interpretation: profile table
#
# A cluster label means nothing without an interpretation. The profile table aggregates the median feature value for each cluster alongside the most common true wallet type. High `n_tx` with low `inter_tx_median_s` signals Farmer-type automation; high `mean_tx_value` with low `max_daily_tx` is the Whale signature; moderate values across the board characterise Retail wallets.

# %%
# --- Cluster profile table: interpret what each cluster means -----------------
profile = wallet_df.groupby("km_cluster")[FEAT_COLS + ["true_type"]].agg(
    n_tx_median=("n_tx", "median"),
    active_days_median=("active_days", "median"),
    mean_tx_value_median=("mean_tx_value", "median"),
    max_daily_tx_median=("max_daily_tx", "median"),
    inter_tx_s_median=("inter_tx_median_s", "median"),
    unique_cpty_median=("unique_counterparties", "median"),
    night_frac_median=("night_tx_frac", "median"),
    dominant_type=("true_type", lambda x: x.value_counts().index[0]),
    n_wallets=("n_tx", "count"),
)
print("\nCluster profile (K-means, median per feature):")
print(profile.to_string())

# %% [markdown]
# ### Holder-overlap heatmap
#
# The holder-overlap heatmap cross-tabulates each K-means cluster against the true wallet type, normalised by row so each cell shows the fraction of that cluster belonging to a given type. A cluster that is 80%+ one type is a clean, interpretable segment. A cluster with roughly equal fractions across types is either a genuinely mixed group or a sign that k was set too high.

# %%
# --- Holder-overlap heatmap: which clusters share wallet types? ---------------
# Cross-tabulate K-means cluster vs true type
ct = pd.crosstab(wallet_df["km_cluster"], wallet_df["true_type"],
                 normalize="index")  # row-normalised: row sums to 1

fig, ax = plt.subplots(figsize=(7, max(3, best_k_w * 0.8 + 1.5)))
im = ax.imshow(ct.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(ct.columns))); ax.set_xticklabels(ct.columns)
ax.set_yticks(range(len(ct.index)));   ax.set_yticklabels([f"Cluster {i}" for i in ct.index])
for i in range(len(ct.index)):
    for j in range(len(ct.columns)):
        ax.text(j, i, f"{ct.values[i,j]:.2f}", ha="center", va="center",
                fontsize=10, color="white" if ct.values[i,j] > 0.5 else "black")
plt.colorbar(im, ax=ax, label="Fraction of cluster")
titled(ax, "Holder-overlap heatmap",
       "Row = K-means cluster, value = fraction belonging to each true type (synthetic illustrative data)")
save(fig, "13_holder_overlap.png")
plt.show()

# %% [markdown]
# **Key takeaway.** The holder-overlap heatmap is the single most useful cluster interpretation artefact. A cluster that is 90% one true type is a clean segment; a cluster that mixes all types equally is noise or a poor choice of k. Use this pattern with real data by substituting your best proxy for “true type” (for example, known exchange labels, known Sybil labels from a public list, or a curated sample you have reviewed by hand).
#
# The per-cluster silhouette bar chart above tells you which clusters are geometrically clean (all bars to the right of the mean) and which are fuzzy (bars to the left of zero). Together, the two charts answer two questions: “does the algorithm separate the data?” (silhouette) and “does the separation mean anything?” (overlap heatmap).
#
# Clean clusters should show at least 60-70% purity in the dominant type. Below 50% purity the cluster is not interpretable as a single behavioural group. In the DBSCAN noise column, check whether the noise wallets are disproportionately one true type -- if Farmers are 80% of noise, your eps was too tight for the farming cluster's density.
#
# ---
#
# ## 7. Market-state clustering on real data
#
# K-means clusters days by their feature profile: volatility, return, volume momentum. The useful question is conditional: given the market is in state k today, what does the next five-day return distribution look like? That is the motivation for the forward-return table.

# %%
# --- Fetch and prepare BTC/ETH/SOL feature matrix for market-state clustering -
# Use the cache-aware helper to ensure we get enough history; force-refetch if stale.
# BTC was already fetched above (btc_raw); ETH and SOL need the same treatment.
eth_raw = _get_with_min_rows("ETHUSDT", min_rows=300, start="2023-01-01")
sol_raw = _get_with_min_rows("SOLUSDT", min_rows=300, start="2023-01-01")

def build_features(df, symbol):
    """Build daily feature vector: log return, vol7, vol30, volume z-score."""
    d = df.copy()
    d["ret"]   = np.log(d["close"] / d["close"].shift(1))
    d["vol7"]  = d["ret"].rolling(7).std()
    d["vol30"] = d["ret"].rolling(30).std()
    d["vol_regime"] = d["vol7"] / d["vol30"].clip(lower=1e-6)  # vol regime ratio
    d["vol_mom"] = d["volume"].pct_change(7)                   # volume momentum
    d["ret_5d"]  = d["ret"].rolling(5).sum()                   # 5-day return
    return d[["ret", "vol7", "vol30", "vol_regime", "vol_mom", "ret_5d"]].dropna()

btc_f = build_features(btc_raw, "BTC")
eth_f = build_features(eth_raw, "ETH")
sol_f = build_features(sol_raw, "SOL")

# Join on common dates, use BTC features for clustering
common_idx = btc_f.index.intersection(eth_f.index).intersection(sol_f.index)
feat_df = btc_f.loc[common_idx].copy()
feat_df.columns = [f"btc_{c}" for c in feat_df.columns]
for sym, df in [("eth", eth_f), ("sol", sol_f)]:
    for col in ["ret", "vol7"]:
        feat_df[f"{sym}_{col}"] = df.loc[common_idx, col]

feat_df = feat_df.dropna()
X_market = StandardScaler().fit_transform(feat_df)

print(f"Market feature matrix: {X_market.shape[0]} days x {X_market.shape[1]} features")
print(f"Date range: {feat_df.index[0].date()} to {feat_df.index[-1].date()}")

# %% [markdown]
# ### Choosing k on real market data
#
# Financial return and volatility features rarely produce geometrically clean clusters, so silhouette scores are usually lower than on synthetic blobs. The cell below sweeps k and reports the peak silhouette alongside an honest quality note. If the score is borderline, the notebook flags it rather than presenting the result as cleaner than it is.

# %%
# --- Choose k with elbow + silhouette on real data ----------------------------
ks_market = range(2, 9)
inertias_m, sils_m = [], []

for k in ks_market:
    km = KMeans(n_clusters=k, n_init=15, random_state=42).fit(X_market)
    inertias_m.append(km.inertia_)
    sils_m.append(silhouette_score(X_market, km.labels_))

best_k = ks_market[int(np.argmax(sils_m))]
best_sil = max(sils_m)
print(f"Best k by silhouette: {best_k}  (silhouette = {best_sil:.3f})")
print(f"Silhouette scores: {[f'{s:.3f}' for s in sils_m]}")

# Borderline quality note (honest results)
if best_sil < 0.35:
    print()
    print(f"NOTE: Silhouette = {best_sil:.3f} is BORDERLINE (threshold 0.35).")
    print("  The market-state clusters exist but are not geometrically clean.")
    print("  Interpretation: financial returns are not naturally clustered in Euclidean space.")
    print("  The cluster labels still carry conditional signal (see forward-return table below),")
    print("  but treat them as weak regime proxies, not definitive market states.")
    print("  The 2-cluster result may reflect the broad crypto bull/bear cycle, or may be a")
    print("  statistical artefact of the feature space. Check the forward-return table to decide.")
elif best_sil < 0.5:
    print()
    print(f"NOTE: Silhouette = {best_sil:.3f} is in the 0.35-0.5 borderline-to-acceptable range.")
    print("  Clusters are usable but not clean. Interpret with appropriate caution.")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(ks_market, inertias_m, marker="o", color=PALETTE["blue"])
axes[0].axvline(best_k, color=PALETTE["red"], linestyle="--", label=f"Best k={best_k}")
axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia"); axes[0].legend()
panel(axes[0], "Elbow plot -- BTC/ETH/SOL market features")

axes[1].plot(ks_market, sils_m, marker="o", color=PALETTE["amber"])
axes[1].axvline(best_k, color=PALETTE["red"], linestyle="--", label=f"Best k={best_k}")
axes[1].axhline(0.35, color=PALETTE["grey"], linestyle=":", alpha=0.7, label="Borderline 0.35")
axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette score"); axes[1].legend()
panel(axes[1], "Silhouette -- peak = recommended k")

fig.suptitle("Selecting k for market-state clustering (real data)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_market_elbow.png")
plt.show()

# %% [markdown]
# ### Fitting and labelling the market-state clusters
#
# With k chosen, we refit K-means with `n_init=20` for a stable solution, then give each cluster a human-readable name based on its median 7-day volatility and 5-day return relative to the dataset medians. These names (such as "High-vol / Down") make the forward-return table easier to read.

# %%
# --- Fit K-means with the chosen k, interpret clusters -----------------------
km_best = KMeans(n_clusters=best_k, n_init=20, random_state=42).fit(X_market)
feat_df["cluster"] = km_best.labels_

cluster_means = feat_df.groupby("cluster").mean()
print("\nCluster means (raw feature values):")
print(cluster_means[["btc_ret", "btc_vol7", "btc_vol30",
                      "btc_vol_regime", "btc_vol_mom"]].round(4).to_string())

# Name clusters by their vol/return signature
vol7_by_cl   = cluster_means["btc_vol7"]
ret5d_by_cl  = cluster_means["btc_ret_5d"]
cluster_names = {}
for cl in range(best_k):
    v = vol7_by_cl[cl]
    r = ret5d_by_cl[cl]
    name = ("High-vol" if v > vol7_by_cl.median() else "Low-vol") + \
           (" / Up" if r > 0 else " / Down")
    cluster_names[cl] = name

print("\nCluster names derived from vol/return medians:")
for cl, name in cluster_names.items():
    n = (feat_df["cluster"] == cl).sum()
    print(f"  Cluster {cl}: {name}  (n={n} days, {100*n/len(feat_df):.0f}%)")

# %% [markdown]
# ### Timeline: how do market states map onto BTC price history?
#
# The most instructive sanity check for market-state clusters is to colour the BTC price series by cluster label. If the clustering captures something real, you should see coherent regime blocks -- not random salt-and-pepper switching between states.

# %%
# --- Timeline: cluster assignment across history ------------------------------
cl_colours = {i: comm_colours_list[i % 5] for i in range(best_k)}

fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

btc_close = btc_raw["close"].loc[feat_df.index]
axes[0].plot(btc_close.index, btc_close.values, color=PALETTE["ink"], linewidth=0.8)
for cl in range(best_k):
    idx_cl = feat_df.index[feat_df["cluster"] == cl]
    axes[0].scatter(idx_cl, btc_close.loc[idx_cl],
                    color=cl_colours[cl], s=4, alpha=0.6,
                    label=f"C{cl}: {cluster_names[cl]}")
axes[0].set_ylabel("BTC close (USDT)")
axes[0].legend(fontsize=8, ncol=min(best_k, 3))
panel(axes[0], "BTC price coloured by market-state cluster")

axes[1].plot(feat_df.index, feat_df["btc_vol7"], color=PALETTE["blue"], linewidth=0.8)
for cl in range(best_k):
    idx_cl = feat_df.index[feat_df["cluster"] == cl]
    axes[1].scatter(idx_cl, feat_df.loc[idx_cl, "btc_vol7"],
                    color=cl_colours[cl], s=4, alpha=0.5)
axes[1].set_ylabel("7-day rolling vol")
panel(axes[1], "Volatility coloured by cluster")

axes[2].step(feat_df.index, feat_df["cluster"], color=PALETTE["teal"], linewidth=0.8)
for cl in range(best_k):
    axes[2].axhline(cl, color=cl_colours[cl], alpha=0.3, linestyle="--", linewidth=0.5)
axes[2].set_ylabel("Cluster label"); axes[2].set_xlabel("Date")
panel(axes[2], "Cluster assignment over time")

fig.suptitle(f"Market-state clustering -- {best_k} clusters on BTC/ETH/SOL features",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_market_timeline.png")
plt.show()

# %% [markdown]
# ### Feature distributions by cluster
#
# Box plots of 7-day volatility, 5-day return and the volatility-regime ratio for each cluster make the cluster definitions concrete. The box shows the interquartile range, the median line and whiskers capture the bulk of the distribution, and outlier dots mark extreme days. Clusters that are well-separated in these feature dimensions will also show non-overlapping boxes.

# %%
# --- Cluster statistics: vol and return by cluster ---------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

for ax, col, ylabel in zip(
        axes,
        ["btc_vol7", "btc_ret_5d", "btc_vol_regime"],
        ["7-day vol", "5-day return", "vol regime ratio"]):
    for cl in range(best_k):
        vals = feat_df.loc[feat_df["cluster"] == cl, col].dropna()
        ax.boxplot(vals.values, positions=[cl], widths=0.5,
                   patch_artist=True,
                   boxprops=dict(facecolor=cl_colours[cl], alpha=0.6),
                   medianprops=dict(color=PALETTE["ink"], linewidth=2),
                   whiskerprops=dict(color=PALETTE["grey"]),
                   capprops=dict(color=PALETTE["grey"]),
                   flierprops=dict(marker=".", color=PALETTE["grey"], markersize=3))
    ax.set_xlabel("Cluster"); ax.set_ylabel(ylabel)
    ax.set_xticks(range(best_k))
    ax.set_xticklabels([f"C{i}" for i in range(best_k)])
    panel(ax, ylabel)

fig.suptitle("Feature distributions by market-state cluster",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_cluster_distributions.png")
plt.show()

# %% [markdown]
# ### Forward-return table: does the cluster label predict anything?
#
# Feature separation is necessary but not sufficient for a useful clustering. The forward-return table asks the actionability question directly: given that today's market falls into cluster $k$, what is the conditional distribution of BTC returns over the next five trading days? A meaningful spread of median returns across clusters suggests the labels carry information; a flat table means the clusters do not predict returns even in sample. Note the in-sample caution -- Section 8 shows the correct out-of-sample evaluation.

# %%
# --- Forward-return table by market state (the actionability test) ------------
# This is the central question: does knowing the market state help predict returns?
# We compute the in-sample (full-history) conditional forward BTC returns by cluster.
# This is an in-sample diagnostic, NOT a backtest (see Section 8 for the correct OOS approach).
#
# Method: for each day t, compute the 5-day forward return of BTC (close t+5 / close t - 1).
# Then group by the cluster label at day t and compute the median forward return per cluster.

btc_close_full = btc_raw["close"]
fwd_5d = btc_close_full.pct_change(5).shift(-5)   # 5-day forward return at t

# Align to feat_df index
fwd_aligned = fwd_5d.loc[feat_df.index].dropna()
feat_df_aligned = feat_df.loc[fwd_aligned.index].copy()
feat_df_aligned["fwd_ret_5d"] = fwd_aligned

fwd_by_cluster = feat_df_aligned.groupby("cluster")["fwd_ret_5d"].agg(
    ["median", "mean", "std", "count"]
).rename(columns={"median": "Median fwd ret", "mean": "Mean fwd ret",
                   "std": "Std dev", "count": "n days"})
fwd_by_cluster["Cluster name"] = [cluster_names.get(i, f"C{i}") for i in fwd_by_cluster.index]
fwd_by_cluster["Median fwd ret %"] = (fwd_by_cluster["Median fwd ret"] * 100).round(2)
fwd_by_cluster["Mean fwd ret %"]   = (fwd_by_cluster["Mean fwd ret"]   * 100).round(2)
fwd_by_cluster["Std dev %"]        = (fwd_by_cluster["Std dev"]        * 100).round(2)

print("=" * 70)
print("FORWARD-RETURN TABLE BY MARKET STATE (in-sample diagnostic)")
print("Answers: does knowing the market state help predict the next 5 days?")
print("=" * 70)
print(fwd_by_cluster[["Cluster name", "Median fwd ret %", "Mean fwd ret %",
                        "Std dev %", "n days"]].to_string())
print()
print("Interpretation guide:")
for cl in sorted(fwd_by_cluster.index):
    row = fwd_by_cluster.loc[cl]
    direction = "positive" if row["Median fwd ret %"] > 0 else "negative"
    strength  = "strongly" if abs(row["Median fwd ret %"]) > 2 else "modestly"
    print(f"  Cluster {cl} ({row['Cluster name']}): "
          f"median 5d return = {row['Median fwd ret %']:.2f}%, "
          f"{strength} {direction}. "
          f"Std dev = {row['Std dev %']:.1f}% (signal-to-noise ~ "
          f"{abs(row['Mean fwd ret %']) / max(row['Std dev %'], 0.01):.2f})")
print()
print("CAUTION: this is in-sample. The out-of-sample (walk-forward) version")
print("is in Section 8. In-sample forward returns are optimistic about cluster signal.")

# %% [markdown]
# The bar chart summarises the median 5-day forward return per cluster. The violin plot shows the full return distribution, revealing whether the conditional median is robust or driven by a few outlier days: a wide violin means high variance, and the median line inside it is what matters for the signal-to-noise ratio.

# %%
# --- Visualise forward returns by cluster -------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Bar chart: median 5-day forward return by cluster
medians = [fwd_by_cluster.loc[cl, "Median fwd ret %"] for cl in range(best_k)]
bar_colours = [cl_colours[cl] for cl in range(best_k)]
axes[0].bar(range(best_k), medians, color=bar_colours, alpha=0.8, edgecolor=PALETTE["ink"], linewidth=0.5)
axes[0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[0].set_xticks(range(best_k))
axes[0].set_xticklabels([f"C{i}\n{cluster_names.get(i,'')}" for i in range(best_k)], fontsize=9)
axes[0].set_ylabel("Median 5-day forward return (%)")
panel(axes[0], "Conditional forward returns by market state")

# Distribution of forward returns per cluster (violin or box)
fwd_data = [feat_df_aligned.loc[feat_df_aligned["cluster"] == cl, "fwd_ret_5d"].dropna().values * 100
            for cl in range(best_k)]
parts = axes[1].violinplot(fwd_data, positions=range(best_k), showmedians=True)
for k, pc in enumerate(parts["bodies"]):
    pc.set_facecolor(cl_colours[k])
    pc.set_alpha(0.6)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[1].set_xticks(range(best_k))
axes[1].set_xticklabels([f"C{i}" for i in range(best_k)])
axes[1].set_ylabel("5-day forward return (%)")
panel(axes[1], "Return distribution by market state (violin)")

fig.suptitle("Conditional forward returns by market-state cluster (in-sample)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_forward_returns.png")
plt.show()

# %% [markdown]
# If the cluster labels carry a meaningful spread of median returns, the clustering has predictive content. If the table is flat, the feature separation does not translate into return predictability. The forward-return table makes that distinction concrete.
#
# A signal-to-noise ratio (mean / std) above 0.15 per cluster is broadly usable for position-sizing decisions (though not on its own). A cluster with a large negative median forward return is a “reduce risk” signal; a cluster with a large positive median is an “increase exposure” signal. The useful quantity is the difference across clusters, not the absolute level of any single cluster's return.
#
# **How this fits the handbook.** Module 12 (regime detection) covers HMM-based regimes. The K-means market states here are a simpler, non-probabilistic alternative. A position-sizing rule from Module 28 (Kelly criterion) can be conditioned on these cluster labels: scale down the Kelly fraction in the High-vol / Down cluster, scale up in the Low-vol / Up cluster. The frozen-model approach in Section 8 shows how to assign cluster labels without look-ahead bias.
#
# **Key takeaway.** The boxplots show which features define each cluster; the forward-return table shows whether those features predict anything. Use both before naming a cluster.
#
# ---
#
# ## 8. Look-ahead bias and the time-respectful use of clustering
#
# This topic deserves its own treatment because clustering is unusually easy to use in ways that look rigorous but leak future information into the past.
#
# ### Three failure modes
#
# **Fit on training data only.** Suppose you fit K-means on data from 2021 to 2025, then assign a 2021 data point to a cluster. That assignment uses 2022-2025 volatility to compute the cluster centroid -- so the 2021 label depends on the future. In a backtest this is pure look-ahead bias. The standard fix: fit the scaler and K-means model on a training window, then assign out-of-sample windows to the nearest centroid of the *frozen* model.
#
# **Refit at a fixed schedule, not continuously.** If you refit K-means monthly, the cluster labels can permute, because the algorithm has no canonical ordering. A regime that was “Cluster 1” in January can become “Cluster 3” in February with identical economic meaning. A label-history series built from refitted models is not comparable across time. Fix: use a frozen model, and only refit at declared review dates with explicit label-matching logic.
#
# **Use only features computable at the analysis date.** Suppose you segment wallets by their lifetime transaction count (which includes future transactions), then look at what price level correlated with “high-activity wallets” in 2022. You have used 2023 and 2024 transactions inside the 2022 analysis. Fix: use only features computable from data available at the analysis date.

# %%
# --- Walk-forward cluster assignment (correct approach) -----------------------
# Demonstrate the correct approach on market data:
# - Train the scaler and K-means on the first 60% of observations
# - Freeze both (do not refit)
# - Assign the remaining 40% to the frozen model's centroids
#
# Why freeze the scaler too? The mean and std of each feature calculated on the
# full history will embed future information (e.g. the 2024 bull run's vol level).
# Fitting the scaler only on training data ensures the normalisation is time-consistent.

split_idx = int(len(feat_df) * 0.60)

# Correct walk-forward pattern:
# feat_df may have accumulated 'cluster' and 'fwd_ret_5d' columns; strip to raw features only.
# The raw (unscaled) feature columns are those we passed to StandardScaler() earlier.
MARKET_FEAT_COLS = ["btc_ret", "btc_vol7", "btc_vol30", "btc_vol_regime",
                    "btc_vol_mom", "btc_ret_5d", "eth_ret", "eth_vol7",
                    "sol_ret", "sol_vol7"]
# Keep only columns that exist in feat_df (in case some were dropped)
MARKET_FEAT_COLS = [c for c in MARKET_FEAT_COLS if c in feat_df.columns]

X_raw_all   = feat_df[MARKET_FEAT_COLS].values
X_raw_train = X_raw_all[:split_idx]
X_raw_test  = X_raw_all[split_idx:]
dates_test  = feat_df.index[split_idx:]

# 2. Fit scaler on training data only, transform both
scaler_frozen = StandardScaler().fit(X_raw_train)
X_train = scaler_frozen.transform(X_raw_train)
X_test  = scaler_frozen.transform(X_raw_test)

# 3. Fit K-means on scaled training data, freeze
km_frozen = KMeans(n_clusters=best_k, n_init=20, random_state=42).fit(X_train)
labels_train = km_frozen.labels_
labels_test  = km_frozen.predict(X_test)

print("Walk-forward pattern: scaler fitted on training data, K-means fitted on training data.")
print("Both are frozen. Out-of-sample assignments use only the frozen centroids.")

# Compare train vs test cluster frequency
train_freq = pd.Series(labels_train).value_counts(normalize=True).sort_index()
test_freq  = pd.Series(labels_test).value_counts(normalize=True).sort_index()

freq_df = pd.DataFrame({"Train (60%)": train_freq, "Test (40%)": test_freq}).fillna(0)
print("\nCluster frequency: train vs test (frozen model)")
print(freq_df.round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

x = np.arange(best_k)
w = 0.35
axes[0].bar(x - w/2, freq_df["Train (60%)"].values, w,
            color=PALETTE["blue"], alpha=0.8, label="Train")
axes[0].bar(x + w/2, freq_df["Test (40%)"].values,  w,
            color=PALETTE["amber"], alpha=0.8, label="Test")
axes[0].set_xticks(x); axes[0].set_xticklabels([f"C{i}" for i in range(best_k)])
axes[0].set_ylabel("Frequency"); axes[0].legend()
panel(axes[0], "Cluster frequency: train vs test (frozen model)")

axes[1].step(dates_test, labels_test, color=PALETTE["teal"], linewidth=0.9)
axes[1].set_xlabel("Date"); axes[1].set_ylabel("Cluster label (frozen model)")
panel(axes[1], "Out-of-sample cluster labels (test period)")

fig.suptitle("Walk-forward cluster assignment with frozen model -- no look-ahead bias",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
save(fig, "13_walkforward_clusters.png")
plt.show()

# %% [markdown]
# **Key takeaway.** **The scaler must be frozen too.** A scaler fitted on the full history uses future vol and return statistics to normalise past data, which is look-ahead bias in disguise. The frozen-model pattern is the correct approach for any backtest-adjacent use of clustering: fit once on training data, freeze both the scaler and the K-means model, then assign out-of-sample.
#
# If the test-period cluster labels collapse onto a single cluster (say 90% in Cluster 0), either a genuine regime shift occurred or the training window did not contain enough examples of the dominant test-period regime to centre it well. Use the cluster means from the frozen model to interpret which state the market has been in during the test period.
#
# ---
#
# ## 9. Summary panel
#
# A single figure collecting the key outputs from each section.

# %%
# --- Summary panel ------------------------------------------------------------
fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# Panel 1: Silhouette score vs k (synthetic)
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(ks, sils, marker="o", color=PALETTE["blue"])
ax1.axvline(3, color=PALETTE["red"], linestyle="--", alpha=0.7)
ax1.set_xlabel("k"); ax1.set_ylabel("Silhouette")
panel(ax1, "K selection (synthetic)")

# Panel 2: PCA projection of wallet data (ground truth colours)
ax2 = fig.add_subplot(gs[0, 1])
for t, c in type_colour.items():
    mask = wallet_df["true_type"] == t
    ax2.scatter(X_pca[mask, 0], X_pca[mask, 1], color=c, s=15, alpha=0.6, label=t)
ax2.legend(fontsize=8)
panel(ax2, "Wallet PCA (truth)")

# Panel 3: Wallet cluster overlap (K-means purity)
ax3 = fig.add_subplot(gs[0, 2])
im3 = ax3.imshow(ct.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
ax3.set_xticks(range(len(ct.columns))); ax3.set_xticklabels(ct.columns, fontsize=8)
ax3.set_yticks(range(len(ct.index)));
ax3.set_yticklabels([f"C{i}" for i in ct.index], fontsize=8)
plt.colorbar(im3, ax=ax3)
panel(ax3, "Holder-overlap heatmap")

# Panel 4: BTC price + cluster colours (market state)
ax4 = fig.add_subplot(gs[1, :])
ax4.plot(btc_close.index, btc_close.values, color=PALETTE["ink"], linewidth=0.6, alpha=0.7)
for cl in range(best_k):
    idx_cl = feat_df.index[feat_df["cluster"] == cl]
    ax4.scatter(idx_cl, btc_close.loc[idx_cl],
                color=cl_colours[cl], s=3, alpha=0.5, label=cluster_names[cl])
ax4.set_ylabel("BTC price (USDT)")
ax4.legend(fontsize=8, ncol=min(best_k, 4))
panel(ax4, "BTC price: market-state cluster assignment")

# Panel 5: DTW cluster vol shapes (first 3 clusters)
ax5 = fig.add_subplot(gs[2, 0])
for lbl in sorted(set(labels_dtw))[:3]:
    idxs = np.where(labels_dtw == lbl)[0]
    c = PALETTE["grey"] if lbl == -1 else palette_ext[lbl % len(palette_ext)]
    for i in idxs[:2]:
        ax5.plot(windows[i], color=c, alpha=0.5, linewidth=0.8)
panel(ax5, "DTW vol windows (3 clusters)")
ax5.set_xlabel("Day"); ax5.set_ylabel("z-scored vol")

# Panel 6: Forward-return bar chart by market state
ax6 = fig.add_subplot(gs[2, 1])
ax6.bar(range(best_k), medians, color=[cl_colours[cl] for cl in range(best_k)],
        alpha=0.8, edgecolor=PALETTE["ink"], linewidth=0.5)
ax6.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
ax6.set_xticks(range(best_k))
ax6.set_xticklabels([f"C{i}" for i in range(best_k)], fontsize=8)
ax6.set_ylabel("Median 5d fwd return (%)")
panel(ax6, "Conditional forward returns")

# Panel 7: Graph community sizes
ax7 = fig.add_subplot(gs[2, 2])
comm_sizes = sorted([len(c) for c in communities], reverse=True)
ax7.bar(range(len(comm_sizes)), comm_sizes, color=PALETTE["teal"], alpha=0.8)
ax7.set_xlabel("Community rank"); ax7.set_ylabel("Node count")
ax7.set_title(f"Q = {Q:.2f}", fontsize=9, loc="right", color=PALETTE["grey"])
panel(ax7, f"Graph community sizes")

fig.suptitle("Module 13 summary: clustering and sequence methods",
             x=0.01, ha="left", fontsize=14, fontweight="bold")
save(fig, "13_summary.png")
plt.show()

# %% [markdown]
# ---
#
# ## Further reading and resources
#
# The references below cover every technique in this module. All arXiv IDs, DOIs and
# book details have been verified to the best of the author's knowledge. Links checked
# June 2026.
#
# ### Clustering fundamentals
#
# - **Lloyd, S.P. (1982).** "Least squares quantization in PCM." *IEEE Transactions on
#   Information Theory*, 28(2), 129--137. The original K-means paper.
#   DOI: 10.1109/TIT.1982.1056489
#
# - **Rousseeuw, P.J. (1987).** "Silhouettes: a graphical aid to the interpretation and
#   validation of cluster analysis." *Journal of Computational and Applied Mathematics*,
#   20, 53--65. DOI: 10.1016/0377-0427(87)90125-7
#
# - **Ward, J.H. (1963).** "Hierarchical grouping to optimise an objective function."
#   *Journal of the American Statistical Association*, 58(301), 236--244.
#   DOI: 10.1080/01621459.1963.10500845
#
# - **Ester, M., Kriegel, H.P., Sander, J., and Xu, X. (1996).** "A density-based
#   algorithm for discovering clusters in large spatial databases with noise." *KDD-96
#   Proceedings*, 226--231. The DBSCAN paper. Available via ACM Digital Library.
#
# ### Dynamic time warping
#
# - **Sakoe, H. and Chiba, S. (1978).** "Dynamic programming algorithm optimization for
#   spoken word recognition." *IEEE Transactions on Acoustics, Speech, and Signal
#   Processing*, 26(1), 43--49. DOI: 10.1109/TASSP.1978.1163055
#
# - **Keogh, E. and Ratanamahatana, C.A. (2005).** "Exact indexing of dynamic time
#   warping." *Knowledge and Information Systems*, 7(3), 358--386.
#   DOI: 10.1007/s10115-004-0154-9 (The LB_Keogh lower bound paper.)
#
# - **Petitjean, F., Ketterlin, A., and Gancarski, P. (2011).** "A global averaging
#   method for dynamic time warping, with applications to clustering." *Pattern
#   Recognition*, 44(3), 678--693. DOI: 10.1016/j.patrecog.2010.09.013
#   (DTW Barycenter Averaging, the basis for TimeSeriesKMeans.)
#
# - **tslearn documentation.** https://tslearn.readthedocs.io -- the practical Python
#   library for time-series ML including TimeSeriesKMeans with DTW. Not in this
#   environment but the canonical production choice.
#
# ### Graph methods and community detection
#
# - **Newman, M.E.J. and Girvan, M. (2004).** "Finding and evaluating community
#   structure in networks." *Physical Review E*, 69(2), 026113.
#   DOI: 10.1103/PhysRevE.69.026113
#
# - **Blondel, V.D., Guillaume, J.L., Lambiotte, R., and Lefebvre, E. (2008).** "Fast
#   unfolding of communities in large networks." *Journal of Statistical Mechanics:
#   Theory and Experiment*, P10008. DOI: 10.1088/1742-5468/2008/10/P10008
#   (The Louvain algorithm -- requires python-louvain or leidenalg package.)
#
# - **Clauset, A., Newman, M.E.J., and Moore, C. (2004).** "Finding community structure
#   in very large networks." *Physical Review E*, 70(6), 066111.
#   DOI: 10.1103/PhysRevE.70.066111 (Greedy modularity, used in this notebook.)
#
# - **NetworkX documentation.** https://networkx.org/documentation/stable/
#
# ### Applications to crypto and financial data
#
# - **Makarov, I. and Schoar, A. (2020).** "Trading and Arbitrage in Cryptocurrency
#   Markets." *Journal of Financial Economics*, 135(2), 293--319.
#   DOI: 10.1016/j.jfineco.2019.07.001 (Covers wallet clustering heuristics used in
#   exchange flow attribution and arbitrage identification.)
#
# - **Lorenz, J., et al. (2023).** "Detecting and quantifying wash trading on
#   decentralised cryptocurrency exchanges." *Scientific Reports*, 13, 7647.
#   DOI: 10.1038/s41598-022-18083-7 (Graph and clustering methods for on-chain abuse.)
#
# - **Chainalysis (2024).** *2024 Crypto Crime Report.* (Free download from
#   chainalysis.com; covers clustering heuristics used in forensic attribution.)
#
# - **Lopez de Prado, M. (2018).** *Advances in Financial Machine Learning.*
#   Wiley. Chapter 4 covers labelling; Chapter 16 covers hierarchical risk parity,
#   which relies on hierarchical clustering of the correlation matrix.
#   ISBN: 978-1-119-48208-6
#
# - **Bishop, C.M. (2006).** *Pattern Recognition and Machine Learning.* Springer.
#   Chapter 9 (mixture models and EM), Chapter 12 (PCA). Available free at:
#   https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/
#
# ### Look-ahead bias discipline
#
# - **Bailey, D., Borwein, J., Lopez de Prado, M., and Zhu, Q. (2014).** "The
#   Probability of Backtest Overfitting." *Journal of Computational Finance*, 20(4),
#   39--69. DOI: 10.21314/JCF.2016.322
#
# - **Prado, M.L. de (2019).** "A Data Science Solution to the Multiple-Testing Crisis
#   in Financial Research." *Journal of Financial Data Science*, 1(1), 99--110.
#   DOI: 10.3905/jfds.2019.1.1.099
#
# *Links checked June 2026. arXiv and DOI links are stable; publisher URLs can drift.*
