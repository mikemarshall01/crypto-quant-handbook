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
# # Module 16: On-chain abuse and market integrity
#
# **The subject in one sentence: abuse is coordinated behaviour that free-rides on honest participants, and coordination always leaves statistical fingerprints that honest actors never produce.** By the end of this notebook you will have built a working Sybil-detection pipeline, scored it against a public ground-truth label set, and built three market-abuse screens. Each screen is first calibrated on synthetic labelled data, then pointed at real public data.
#
# Every concept follows the same teaching order:
#
# 1. **An everyday, non-financial picture first**, so the scheme is clear before any markets or blockchains enter.
# 2. **A labelled synthetic dataset**, clearly marked as illustrative. You see exactly what the pattern looks like, and the detector has ground truth to be scored against.
# 3. **The same technique on real public data**, with a note on what changed.
# 4. **Interpretation**: general meaning first, then crypto-specific.
#
# **Key takeaway** callouts mark the lines worth remembering. **What to look for** callouts name the figures and thresholds that matter, with a sense of what good, bad and borderline look like. If you only skim, read those.
#
# **What we will cover**
# 1. The integrity problem: what an analyst actually does, and the flagged-vs-guilty rule
# 2. Sybil attacks: the one-person-many-wallets problem and its behavioural fingerprints
# 3. Synthetic wallet dataset: illustrative example (feature engineering and labelled data)
# 4. Threshold heuristics: stated rationale, measurable precision and recall
# 5. Clustering wallets by behaviour (K-means and DBSCAN)
# 6. Funding-graph analysis: following the money to find the organiser
# 7. Evaluation against the LayerZero public ground-truth list
# 7b. Beyond heuristics: graph-based Sybil detection and protocol-level resistance
# 8. Market-abuse surveillance on CEX data: wash trading, spoofing and pump detection
# 9. Composite alert queue and triage discipline
# 10. Putting it all together: the analyst's view
# 11. Reporting discipline: the language of a flagged-wallet list
#
# This module is the breadth companion to the `crypto-market-integrity` portfolio repo, which goes deeper on wash trading and spoofing with real order-book data. Where techniques overlap, this module explains the concept and links the detailed treatment. A **Further reading and resources** section at the end collects the canonical papers, regulations and documentation behind every technique used here.
#
# > **Data:** a synthetic on-chain transaction fixture (committed to `data/` so the notebook runs offline), a subset of the public LayerZero eliminated-Sybil address list (GitHub, free), and Binance public klines (free, no key). **One framing rule:** every screening result on real data is a *candidate list for human review*, never a finding of abuse. Nothing here accuses any address, wallet or venue of anything.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, hashlib, json, time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             precision_recall_curve, average_precision_score,
                             confusion_matrix)
import scipy.stats as stats
import requests

sys.path.append(str(Path.cwd().parent))
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA   = Path.cwd().parent / "data";   DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name)
    return fig

# Title helpers for MULTI-PANEL grids. House rule: titled() is for full-width
# single charts only; small subplots get ONE short title each.
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# Reproducibility
RNG = np.random.default_rng(42)

# %% [markdown]
# ## 1. The integrity problem: what the job actually is
#
# **Detection is a screening problem, not a verdict.** A financial intelligence analyst does not determine guilt. The analyst determines *which signals are unusual enough to merit a human look*, then documents the method clearly enough that a compliance officer, regulator or court can see exactly what was measured and what was not. That distinction, flagged versus guilty, is the most important sentence in this module. Every heuristic and model below produces a *candidate list*. What happens next is a human workflow, not an algorithm.
#
# A smoke detector does not know whether the kitchen is on fire or the toast burnt. It knows that optical density in the air crossed a threshold. The responsible design sets that threshold so real fires are very rarely missed, accepts that burnt toast will occasionally trigger the alarm, and documents the failure modes so whoever responds knows what to check. A Sybil detector and a wash-trade screen are smoke detectors: they flag, they do not convict.
#
# **Why this matters for crypto.** On-chain data is pseudonymous, not anonymous. Every transaction is public and every address interaction is permanent, but addresses are not inherently linked to identities.
#
# Two failure modes sit in opposite directions. A *false positive* accuses an innocent address of manipulation, which can cause real-world harm. A *false negative* lets abusive behaviour pass unreported, harming the participants it preys on.
#
# **Precision and recall are mandatory output, not optional vanity metrics.** Honest detection names both for every heuristic, so the reader knows which failure mode is more likely. Precision is the share of flagged wallets that are truly abusive; recall is the share of truly abusive wallets that get flagged.
#
# > **Key takeaway.** The deliverable is a methodology walkthrough and a ranked candidate list, not a list of guilty parties. Precision and recall are mandatory output, not optional vanity metrics.

# %% [markdown]
# ## 2. Sybil attacks: the one-person-many-wallets problem
#
# A Sybil attack is one operator posing as many independent users. In crypto, the prize is airdrop tokens, bridge rewards or governance votes. A protocol offers one allocation per wallet, so a Sybil farmer creates many wallets to collect many allocations. The on-chain record of every one of those wallets is public. The question is whether the pattern of transactions across wallets looks like independent human users or a factory.
#
# **What makes a wallet look like a factory product:**
#
# * *Machine timing*: sub-second or highly regular gaps between transactions that human fingers cannot produce.
# * *Burst activity*: extreme transaction rates over short windows, well above plausible human usage.
# * *Narrow active span*: wallets that live exactly as long as the airdrop window, then go silent.
# * *Identical behaviour*: the same sequence of contract interactions repeated across many wallets with little variation.
# * *Common funding*: a single source wallet seeds many Sybil wallets -- a tree structure rather than an organic network.
# * *Low diversity*: interactions with very few distinct contracts or chains, exactly the minimum to qualify.
#
# No single feature is conclusive. A professional trader can show sub-second gaps from an automated market-maker. An airdrop farmer and a legitimate power-user both show burst activity around airdrop deadlines. The signal is in the *combination*, and the test is against a ground-truth list where the answer is already known.

# %% [markdown]
# ### 2.1 Concept chart: human vs bot transaction timeline
#
# Seeing the timing difference as a timeline makes it concrete. A human wallet produces irregular gaps because humans are busy, asleep, or indecisive. A bot wallet produces near-uniform gaps because a script fires on a fixed interval. The chart draws both side by side.

# %%
fig, axes = plt.subplots(2, 1, figsize=(13, 5))
gtitle(fig, "Concept chart: human vs bot transaction timing  (illustrative -- no real data)")

# Human: exponential inter-event gaps (irregular)
rng_concept = np.random.default_rng(7)
human_gaps  = rng_concept.exponential(scale=6 * 3600, size=12)  # hours apart
human_gaps  = np.maximum(human_gaps, 120)                        # min 2 min
human_ts    = np.cumsum(np.concatenate([[0], human_gaps])) / 3600  # hours

# Bot: nearly uniform gaps with tiny jitter (machine speed)
bot_gaps    = rng_concept.uniform(0.8, 2.5, size=30)            # seconds
bot_ts      = np.cumsum(np.concatenate([[0], bot_gaps]))         # seconds

ax = axes[0]
ax.eventplot(human_ts, lineoffsets=0, linelengths=0.6,
             colors=PALETTE["blue"], lw=1.2)
ax.set_yticks([])
ax.set_xlabel("Time (hours)")
panel(ax, "Human wallet  (12 transactions, gaps of hours -- irregular by nature)")
ax.axvspan(0, human_ts.max(), alpha=0.04, color=PALETTE["blue"])

ax = axes[1]
ax.eventplot(bot_ts, lineoffsets=0, linelengths=0.6,
             colors=PALETTE["red"], lw=1.0)
ax.set_yticks([])
ax.set_xlabel("Time (seconds)")
panel(ax, "Bot wallet  (30 transactions, gaps of ~1-2 seconds -- machine-uniform)")
ax.axvspan(0, bot_ts.max(), alpha=0.04, color=PALETTE["red"])

plt.tight_layout()
save(fig, "16_human_vs_bot_timeline.png")
plt.show()

# %% [markdown]
# > **Key takeaway.** The top panel shows the irregular rhythm of human activity: long idle stretches, occasional bursts, then more idle time. The bottom panel shows a bot's near-metronome cadence compressed into seconds. The minimum-gap feature is the fastest way to encode this difference: a human's minimum gap rarely drops below a minute, while a bot's is measured in fractions of a second.

# %% [markdown]
# ## 3. Synthetic wallet dataset: illustrative example
#
# The threshold heuristics in section 4 will fail at the overlap boundary: some automation-assisted honest wallets look like bots, and some throttled Sybil bots look like humans. Without labelled data we cannot measure how often. The synthetic dataset solves this. It is a controlled set of wallets where we know by construction exactly which are Sybils, so the detector has ground truth to be scored against.
#
# > **What to look for.** After the feature engineering below, Sybil wallets should cluster towards high burst rates, low inter-transaction gaps, narrow active windows, and low contract diversity. Honest wallets should spread across a wider range of all those features.

# %%
def _make_wallet_id(i: int) -> str:
    """Stable hex wallet address from an integer seed."""
    return "0x" + hashlib.sha256(f"wallet_{i}".encode()).hexdigest()[:40]

def _make_honest_wallet(wallet_id: str, rng: np.random.Generator) -> dict:
    """Simulate one honest human wallet: varied timing, moderate activity.

    About 7% of honest wallets are "power users" that occasionally use
    on-chain automation (e.g. limit-order bots, MEV searchers) and can
    produce short inter-transaction gaps, including some below the 10-second
    threshold.  This overlap makes the threshold heuristics non-trivial and
    forces a genuine precision/recall trade-off.
    """
    n_tx = int(rng.integers(5, 80))
    # Gaps between transactions: hours to days, quite variable
    gaps_s = rng.exponential(scale=6 * 3600, size=n_tx - 1)
    gaps_s = np.maximum(gaps_s, 30)          # human minimum ~30s

    # ~7% of honest wallets are automation-assisted power users: inject a
    # small number of sub-10s gaps to create overlap with the Sybil region.
    if rng.random() < 0.07 and len(gaps_s) >= 2:
        n_short = rng.integers(1, max(2, len(gaps_s) // 4))
        short_idx = rng.choice(len(gaps_s), size=int(n_short), replace=False)
        gaps_s[short_idx] = rng.uniform(0.5, 9.9, size=int(n_short))

    ts = np.cumsum(np.concatenate([[0], gaps_s]))
    n_contracts = int(rng.integers(3, 20))
    active_days = (ts[-1] - ts[0]) / 86_400
    burst_max = int(rng.integers(1, 5))      # max tx in any 1h window
    return dict(wallet=wallet_id, is_sybil=0, n_tx=n_tx,
                median_gap_s=float(np.median(gaps_s)),
                min_gap_s=float(gaps_s.min()),
                active_days=float(active_days),
                n_contracts=n_contracts,
                max_tx_per_hour=burst_max)

def _make_sybil_wallet(wallet_id: str, rng: np.random.Generator) -> dict:
    """Simulate one Sybil wallet: machine-speed, low diversity, narrow window.

    About 8% of Sybil wallets are "slow bots" -- the operator deliberately
    throttled the script to stay above the 10-second threshold, usually after
    reading published detection write-ups.  These wallets still have tight gap
    distributions and low contract diversity, but their minimum gap exceeds 10s,
    so the gap heuristic misses them.  They are only caught by the burst or
    narrow+low heuristic (or the combination flag), making the precision/recall
    trade-off visible.
    """
    n_tx = int(rng.integers(3, 15))           # just enough to qualify
    slow_bot = rng.random() < 0.08
    if slow_bot:
        # Throttled: gaps above 10s but still machine-regular (12-40s)
        gaps_s = rng.uniform(12.0, 40.0, size=n_tx - 1)
    else:
        gaps_s = rng.uniform(0.5, 8.0, size=n_tx - 1)   # sub-second to a few seconds
    ts = np.cumsum(np.concatenate([[0], gaps_s]))
    n_contracts = int(rng.integers(1, 4))     # minimal contract diversity
    active_days = (ts[-1] - ts[0]) / 86_400
    burst_max = int(rng.integers(8, 25)) if not slow_bot else int(rng.integers(3, 9))
    return dict(wallet=wallet_id, is_sybil=1, n_tx=n_tx,
                median_gap_s=float(np.median(gaps_s)),
                min_gap_s=float(gaps_s.min()),
                active_days=float(active_days),
                n_contracts=n_contracts,
                max_tx_per_hour=burst_max)

N_HONEST = 600
N_SYBIL  = 200   # 25% prevalence (realistic for a large airdrop)

honest  = [_make_honest_wallet(_make_wallet_id(i),   RNG) for i in range(N_HONEST)]
sybils  = [_make_sybil_wallet( _make_wallet_id(i + N_HONEST), RNG)
           for i in range(N_SYBIL)]
wallets = pd.DataFrame(honest + sybils).set_index("wallet")

print(f"Dataset: {len(wallets):,} wallets  |  Sybil prevalence: "
      f"{wallets.is_sybil.mean():.1%}")
wallets.groupby("is_sybil")[["median_gap_s","min_gap_s","active_days",
                              "n_contracts","max_tx_per_hour"]].mean().round(2)

# %% [markdown]
# The mean values already tell the dominant story: Sybil wallets have median inter-transaction gaps measured in seconds, honest wallets in hours. Active spans differ by three orders of magnitude. The distributions overlap at the tail, though: about 7% of honest wallets are automation-assisted power users with occasional short gaps, and about 8% of Sybils are slow bots throttled above the 10s threshold. These edge cases are where threshold heuristics make errors, and they are what precision and recall measure in section 4.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
gtitle(fig, "Synthetic wallet dataset  (illustrative -- ground truth known by construction)")

colours = {0: PALETTE["blue"], 1: PALETTE["red"]}
labels  = {0: "Honest", 1: "Sybil"}

ax = axes[0]
for lbl, grp in wallets.groupby("is_sybil"):
    ax.scatter(np.log1p(grp["median_gap_s"]),
               grp["max_tx_per_hour"],
               c=colours[lbl], alpha=0.35, s=20, label=labels[lbl])
panel(ax, "Log median gap vs burst rate")
ax.set_xlabel("log(1 + median gap, s)")
ax.set_ylabel("Max tx / hour")
ax.legend()

ax = axes[1]
for lbl, grp in wallets.groupby("is_sybil"):
    ax.scatter(np.log1p(grp["active_days"]),
               grp["n_contracts"],
               c=colours[lbl], alpha=0.35, s=20, label=labels[lbl])
panel(ax, "Active window vs contract diversity")
ax.set_xlabel("log(1 + active days)")
ax.set_ylabel("Distinct contracts")
ax.legend()

ax = axes[2]
for lbl, grp in wallets.groupby("is_sybil"):
    ax.hist(np.log1p(grp["min_gap_s"]), bins=30, alpha=0.55,
            color=colours[lbl], label=labels[lbl])
panel(ax, "Min inter-tx gap distribution")
ax.set_xlabel("log(1 + min gap, s)")
ax.set_ylabel("Wallets")
ax.legend()

plt.tight_layout()
save(fig, "16_synthetic_wallet_features.png")
plt.show()

# %% [markdown]
# > **What to look for.** The left panel shows Sybil wallets (red) concentrated bottom-right: tiny gaps, high burst rates. Honest wallets (blue) spread widely to the left, but note the overlap at the left edge of the Sybil cluster, where a few honest automation-users land in the same short-gap region. The right panel makes the overlap explicit. Most Sybil wallets have minimum gaps well below 10s, but the throttled "slow bot" Sybils (above 10s) sit in the honest tail, and a handful of honest power-users sit inside the Sybil gap range. Thresholds in the 2-10 second range catch most fast-bot Sybils, yet both false positives and false negatives are visible in the distributions. That is why the evaluation against ground truth in sections 4 and 7 matters.

# %% [markdown]
# ## 4. Threshold heuristics: stated rationale, measurable precision and recall
#
# No single on-chain feature is conclusive. For each candidate rule the question is twofold: how many of the right wallets does it catch, and how many innocent wallets does it wrongly sweep up? A first-pass Sybil screen needs both numbers before it can be trusted or tuned. Each rule below carries a behavioural justification and its own precision and recall score, so you can see exactly what it buys and at what cost.
#
# **Heuristic 1: machine-speed minimum gap.** Humans cannot sustain sub-10-second transaction intervals. A wallet whose minimum gap between transactions is below 10 seconds has been driven by a script or bot at some point.
#
# **Heuristic 2: extreme burst rate.** A wallet that submitted more than 12 transactions in a single hour is either an automated market-maker (which has other distinguishing features) or a Sybil factory running a qualification script.
#
# **Heuristic 3: narrow active window with low diversity.** A wallet active for fewer than 2 days that also touched fewer than 3 distinct contracts is almost certainly a purpose-built qualifying address, not an organic user.
#
# **Heuristic 4: combination flag.** Any two of the three above fire at once. Combinations lift precision substantially at the cost of recall. Whether that trade-off is right depends on the use case: a broad screen versus a conservative exclusion list.
#
# ### Equations: what we are computing
#
# Each heuristic maps wallet $w$ to a binary flag. The indicator function $\mathbf{1}[\cdot]$ is 1 when the condition inside is true, 0 otherwise. Then:
#
# $$f_{\text{gap}}(w) = \mathbf{1}\!\left[\min_t \Delta t_w < \tau_{\text{gap}}\right]$$
#
# where $\Delta t_w$ is the set of inter-transaction gaps (seconds) for wallet $w$, and $\tau_{\text{gap}} = 10\,\text{s}$ is the machine-speed threshold derived from human reaction-time physiology (sustained sub-10s throughput is impossible without automation).
#
# $$f_{\text{burst}}(w) = \mathbf{1}\!\left[\text{MaxTxPerHour}(w) > \tau_{\text{burst}}\right]$$
#
# where $\text{MaxTxPerHour}(w)$ is the most transactions wallet $w$ submitted in any rolling 60-minute window, and $\tau_{\text{burst}} = 12$.
#
# $$f_{\text{narrow}}(w) = \mathbf{1}\!\left[\text{ActiveDays}(w) < 2\right] \cdot
#                          \mathbf{1}\!\left[\text{NContracts}(w) < 3\right]$$
#
# where $\text{ActiveDays}(w)$ is the calendar span from first to last transaction and $\text{NContracts}(w)$ is the count of distinct smart-contract addresses interacted with.
#
# The **combination flag** fires when at least two individual flags are 1:
#
# $$f_{\text{combo}}(w) = \mathbf{1}\!\left[f_{\text{gap}}(w) + f_{\text{burst}}(w) + f_{\text{narrow}}(w) \geq 2\right]$$
#
# **Precision** and **recall** are the standard evaluation metrics:
#
# $$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}$$
#
# where $TP$ = true positives (Sybil wallets correctly flagged), $FP$ = false positives (honest wallets wrongly flagged), and $FN$ = false negatives (Sybil wallets missed).

# %%
def apply_heuristics(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["flag_gap"]      = (d["min_gap_s"]      < 10).astype(int)
    d["flag_burst"]    = (d["max_tx_per_hour"] > 12).astype(int)
    d["flag_narrow"]   = ((d["active_days"] < 2) & (d["n_contracts"] < 3)).astype(int)
    d["flag_any"]      = ((d["flag_gap"] + d["flag_burst"] + d["flag_narrow"]) >= 1).astype(int)
    d["flag_combo"]    = ((d["flag_gap"] + d["flag_burst"] + d["flag_narrow"]) >= 2).astype(int)
    return d

wallets_h = apply_heuristics(wallets)

def score_flag(df, col, label_col="is_sybil"):
    y_true = df[label_col].values
    y_pred = df[col].values
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    p  = tp / (tp + fp) if (tp + fp) else 0
    r  = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * p * r / (p + r) if (p + r) else 0
    return dict(heuristic=col, TP=tp, FP=fp, FN=fn, TN=tn,
                precision=round(p, 3), recall=round(r, 3), f1=round(f1, 3))

results = pd.DataFrame([
    score_flag(wallets_h, "flag_gap"),
    score_flag(wallets_h, "flag_burst"),
    score_flag(wallets_h, "flag_narrow"),
    score_flag(wallets_h, "flag_any"),
    score_flag(wallets_h, "flag_combo"),
])
print(results.to_string(index=False))

# %% [markdown]
# > **Key takeaway.** The machine-speed gap heuristic has the highest recall of the three individual rules: it catches most of the fast-bot Sybils. Its precision is imperfect, though, because the ~7% of honest power-users with on-chain automation also produce sub-10s gaps (false positives), and ~8% of Sybil operators deliberately throttle their bots above the threshold to evade it (false negatives). The combination flag (any two of three rules) lifts precision at the cost of recall, which is the right trade-off for a conservative exclusion list: better to miss some slow bots than to block innocent automation-users. The precision/recall gap between the individual gap flag and the combination flag measures exactly how much safety the combination rule buys.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
gtitle(fig, "Heuristic precision and recall on synthetic labelled data  (illustrative)")

flags = ["flag_gap", "flag_burst", "flag_narrow", "flag_any", "flag_combo"]
nice  = ["Machine gap", "Burst rate", "Narrow+low", "Any one", "Any two"]
prec  = results.set_index("heuristic").loc[flags, "precision"].values
rec   = results.set_index("heuristic").loc[flags, "recall"].values
f1s   = results.set_index("heuristic").loc[flags, "f1"].values

x = np.arange(len(flags))
w = 0.28
ax = axes[0]
ax.bar(x - w, prec, w, label="Precision", color=PALETTE["blue"])
ax.bar(x,     rec,  w, label="Recall",    color=PALETTE["amber"])
ax.bar(x + w, f1s,  w, label="F1",        color=PALETTE["teal"])
ax.set_xticks(x); ax.set_xticklabels(nice, rotation=15, ha="right")
ax.set_ylim(0, 1.05)
ax.axhline(0.5, color=PALETTE["grey"], lw=0.8, ls="--")
panel(ax, "Precision / Recall / F1 per heuristic")
ax.legend()
ax.set_ylabel("Score")

# Confusion matrix for the combination flag
cm = confusion_matrix(wallets_h["is_sybil"], wallets_h["flag_combo"])
ax = axes[1]
im = ax.imshow(cm, cmap="Blues", vmin=0)
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else PALETTE["ink"])
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["Pred: Honest", "Pred: Sybil"])
ax.set_yticklabels(["True: Honest", "True: Sybil"])
panel(ax, "Confusion matrix  (combination flag)")

plt.tight_layout()
save(fig, "16_heuristic_evaluation.png")
plt.show()

# %% [markdown]
# ## 5. Clustering wallets by behaviour
#
# K-means and DBSCAN serve different purposes here. K-means partitions every wallet into exactly K groups; it works best when you have a prior reason to believe the groups are roughly spherical in feature space. They are not, but the approximation is useful for a first pass. DBSCAN instead finds dense regions separated by sparse ones and does not need K specified in advance. Wallets that are genuinely isolated from every cluster land in a "noise" label, which is itself informative: an isolated wallet in feature space is an unusual wallet.

# %%
# Feature matrix for clustering
FEAT_COLS = ["median_gap_s", "min_gap_s", "active_days",
             "n_contracts", "max_tx_per_hour"]

X_raw = wallets[FEAT_COLS].copy()
X_raw["log_median_gap"] = np.log1p(X_raw["median_gap_s"])
X_raw["log_min_gap"]    = np.log1p(X_raw["min_gap_s"])
X_raw["log_active"]     = np.log1p(X_raw["active_days"])
X_raw["log_burst"]      = np.log1p(X_raw["max_tx_per_hour"])
X_raw["log_contracts"]  = np.log1p(X_raw["n_contracts"])

USE_COLS = ["log_median_gap", "log_min_gap", "log_active", "log_contracts", "log_burst"]

scaler = StandardScaler()
X = scaler.fit_transform(X_raw[USE_COLS])

# --- K-means elbow -----------------------------------------------------------
inertias, silhouettes = [], []
from sklearn.metrics import silhouette_score
K_RANGE = range(2, 9)
for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X, km.labels_))

# Best K by silhouette
best_k = list(K_RANGE)[int(np.argmax(silhouettes))]
print(f"Best K by silhouette: {best_k}  (silhouette = {max(silhouettes):.3f})")

# Final K-means
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
wallets["kmeans_cluster"] = km_final.fit_predict(X)

# --- DBSCAN ------------------------------------------------------------------
db = DBSCAN(eps=0.8, min_samples=10)
wallets["dbscan_cluster"] = db.fit_predict(X)
n_db_clusters = len(set(wallets["dbscan_cluster"])) - (1 if -1 in wallets["dbscan_cluster"].values else 0)
noise_frac = (wallets["dbscan_cluster"] == -1).mean()
print(f"DBSCAN: {n_db_clusters} clusters, {noise_frac:.1%} noise")

# %% [markdown]
# ### 5.1 Visualising the cluster structure

# %%
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
gtitle(fig, "Wallet clustering  (K-means and DBSCAN)  [illustrative synthetic data]")

# Row 0: elbow and cluster scatter
ax = axes[0, 0]
ks = list(K_RANGE)
ax.plot(ks, [i / inertias[0] for i in inertias], "o-", color=PALETTE["blue"])
ax.axvline(best_k, color=PALETTE["amber"], ls="--", lw=1.2, label=f"Best K={best_k}")
panel(ax, "K-means elbow")
ax.set_xlabel("K")
ax.set_ylabel("Inertia (normalised)")
ax.legend()

ax = axes[0, 1]
ax.plot(ks, silhouettes, "s-", color=PALETTE["teal"])
ax.axvline(best_k, color=PALETTE["amber"], ls="--", lw=1.2)
panel(ax, "Silhouette score vs K")
ax.set_xlabel("K")
ax.set_ylabel("Silhouette")

# K-means scatter coloured by cluster with Sybil markers
import matplotlib.cm as mpl_cm
cmap_k = mpl_cm.get_cmap("tab10") if hasattr(mpl_cm, "get_cmap") else plt.colormaps["tab10"]
ax = axes[0, 2]
for c in range(best_k):
    mask = wallets["kmeans_cluster"] == c
    ax.scatter(X_raw.loc[mask, "log_min_gap"], X_raw.loc[mask, "log_burst"],
               color=cmap_k(c / max(best_k - 1, 1)), alpha=0.4, s=18, label=f"C{c}")
# Overlay Sybil outlines
sybil_mask = wallets["is_sybil"] == 1
ax.scatter(X_raw.loc[sybil_mask, "log_min_gap"], X_raw.loc[sybil_mask, "log_burst"],
           edgecolors=PALETTE["red"], facecolors="none", s=30, lw=0.7,
           label="Sybil (true)")
panel(ax, "K-means clusters (log gap vs log burst)")
ax.set_xlabel("log min gap")
ax.set_ylabel("log max tx/hr")
ax.legend(fontsize=8, ncol=2)

# Row 1: per-cluster Sybil rate (K-means), DBSCAN scatter, and cluster profile
ax = axes[1, 0]
cluster_sybil = (wallets.groupby("kmeans_cluster")["is_sybil"]
                 .agg(["sum", "count"])
                 .rename(columns={"sum": "n_sybil", "count": "n_total"}))
cluster_sybil["sybil_rate"] = cluster_sybil["n_sybil"] / cluster_sybil["n_total"]
cluster_sybil["sybil_rate"].plot(kind="bar", color=PALETTE["red"], ax=ax, rot=0)
ax.axhline(wallets["is_sybil"].mean(), ls="--", color=PALETTE["grey"], lw=1,
           label=f"Overall {wallets['is_sybil'].mean():.1%}")
panel(ax, "Sybil rate per K-means cluster")
ax.set_xlabel("Cluster")
ax.set_ylabel("Sybil fraction")
ax.legend()

ax = axes[1, 1]
db_labels = wallets["dbscan_cluster"].values
unique_labels = sorted(set(db_labels))
cmap_d = mpl_cm.get_cmap("tab10") if hasattr(mpl_cm, "get_cmap") else plt.colormaps["tab10"]
n_db = max(max(unique_labels) + 1, 1)
for lbl in unique_labels:
    mask = db_labels == lbl
    colour = PALETTE["grey"] if lbl == -1 else cmap_d(lbl / max(n_db - 1, 1))
    alpha  = 0.2 if lbl == -1 else 0.45
    name   = "Noise" if lbl == -1 else f"C{lbl}"
    ax.scatter(X_raw.loc[mask, "log_min_gap"], X_raw.loc[mask, "log_active"],
               c=colour, alpha=alpha, s=18, label=name)
ax.scatter(X_raw.loc[sybil_mask, "log_min_gap"], X_raw.loc[sybil_mask, "log_active"],
           edgecolors=PALETTE["red"], facecolors="none", s=30, lw=0.7)
panel(ax, "DBSCAN clusters (gap vs active days)")
ax.set_xlabel("log min gap")
ax.set_ylabel("log active days")
ax.legend(fontsize=8)

# Cluster feature profile heatmap
ax = axes[1, 2]
profile = (wallets.groupby("kmeans_cluster")[FEAT_COLS]
           .mean()
           .apply(lambda col: (col - col.mean()) / col.std()))
im = ax.imshow(profile.T, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
ax.set_xticks(range(best_k))
ax.set_xticklabels([f"C{k}" for k in range(best_k)])
ax.set_yticks(range(len(FEAT_COLS)))
ax.set_yticklabels(FEAT_COLS, fontsize=9)
plt.colorbar(im, ax=ax, label="z-score vs overall mean")
panel(ax, "Cluster feature profile")

plt.tight_layout()
save(fig, "16_wallet_clustering.png")
plt.show()

# %% [markdown]
# > **What to look for.** One or two K-means clusters should show a much higher Sybil rate than the overall prevalence (25% in this dataset). Those are the suspicious clusters. The cluster profile heatmap shows which features drive the difference: high burst and low gap should dominate the Sybil-enriched cluster.
# >
# > For DBSCAN, the noise label (-1) flags wallets isolated from every dense cluster. On this dataset the Sybil wallets are *not* isolated: there are enough of them (200 out of 800), and they resemble each other enough, to form their own dense cluster. So the noise category captures very few Sybils. That is itself informative: when abusers operate at scale they cluster together and are better caught by K-means than by DBSCAN isolation. DBSCAN noise becomes a stronger signal in smaller, more ad-hoc farms, where the bot wallets are too few or too varied to form a dense group.
#
# > **Key takeaway.** Clustering is not a replacement for heuristics; it is a second opinion. A wallet that fails the heuristic rules *and* lands in a suspicious cluster has stronger evidence against it than one that trips a single signal. Where the Sybil class is both large and internally consistent, K-means outperforms DBSCAN noise detection; on sparse, heterogeneous farms, DBSCAN isolation is the more useful signal.

# %% [markdown]
# ## 6. Funding-graph analysis: following the money
#
# Every Sybil wallet must receive a small ETH/MATIC/SOL payment to cover gas. That gas funding often flows from one or a few source wallets, which makes the organiser visible on-chain.
#
# We demonstrate the structure on a synthetic funding tree. In practice, the analysis means walking the transaction history of every flagged wallet back to its first inbound transaction and mapping the source addresses.
#
# ### 6.0 Concept chart: organic network vs star (Sybil) topology
#
# Before drawing the actual funding tree, it helps to see the structural difference between how a genuine organic community funds its wallets and how a Sybil farm does. In an organic network, funding flows from many independent sources to many independent wallets, and no single node dominates. In a Sybil star topology, one root node fans out to many leaf wallets at once, creating a hub-and-spoke (or "star") graph that stands out immediately in any network plot.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
gtitle(fig, "Concept chart: organic funding network vs Sybil star topology  (illustrative)")

import math

# --- Left panel: organic network ---
ax = axes[0]
panel(ax, "Organic network  (many independent sources)")
ax.axis("off")

rng_net = np.random.default_rng(11)
n_organic = 14
angles_o = np.linspace(0, 2 * math.pi, n_organic, endpoint=False)
# Wallets spread across two loose rings
rx = np.concatenate([0.35 * np.cos(angles_o[:7]), 0.75 * np.cos(angles_o[7:])])
ry = np.concatenate([0.35 * np.sin(angles_o[:7]), 0.75 * np.sin(angles_o[7:])])
# Random organic edges (each inner node funds 1-2 outer nodes)
organic_edges = []
for i in range(7):
    targets = rng_net.choice(range(7, 14), size=rng_net.integers(1, 3), replace=False)
    for t in targets:
        organic_edges.append((i, t))

for (i, j) in organic_edges:
    ax.annotate("", xy=(rx[j], ry[j]), xytext=(rx[i], ry[i]),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["grey"],
                                lw=0.7, mutation_scale=7))
ax.scatter(rx[:7],  ry[:7],  s=160, zorder=3, color=PALETTE["blue"],  alpha=0.85)
ax.scatter(rx[7:],  ry[7:],  s=120, zorder=3, color=PALETTE["teal"],  alpha=0.85)
ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
org_patches = [
    mpatches.Patch(color=PALETTE["blue"],  label="Source wallets (diverse)"),
    mpatches.Patch(color=PALETTE["teal"],  label="Recipient wallets"),
]
ax.legend(handles=org_patches, loc="lower right", fontsize=9)

# --- Right panel: Sybil star topology ---
ax = axes[1]
panel(ax, "Sybil star  (one root fans out to many leaf wallets)")
ax.axis("off")

n_leaves = 16
angles_s = np.linspace(0, 2 * math.pi, n_leaves, endpoint=False)
lx = 0.78 * np.cos(angles_s)
ly = 0.78 * np.sin(angles_s)

for i in range(n_leaves):
    ax.annotate("", xy=(lx[i], ly[i]), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["red"],
                                lw=0.7, mutation_scale=7, alpha=0.7))
ax.scatter([0], [0], s=450, zorder=4, color=PALETTE["amber"])
ax.scatter(lx, ly, s=100, zorder=3, color=PALETTE["red"], alpha=0.85)
ax.annotate("Root\nfunder", xy=(0, 0), ha="center", va="center",
            fontsize=8, color=PALETTE["ink"], fontweight="bold")
ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
star_patches = [
    mpatches.Patch(color=PALETTE["amber"], label="Root funder (single node)"),
    mpatches.Patch(color=PALETTE["red"],   label="Sybil leaf wallets"),
]
ax.legend(handles=star_patches, loc="lower right", fontsize=9)

plt.tight_layout()
save(fig, "16_organic_vs_star_topology.png")
plt.show()

# %% [markdown]
# > **Key takeaway.** The structural signature is a single node with anomalously high out-degree (many funded recipients) whose recipients show near-zero out-degree themselves: they receive funds, use them only to qualify for the airdrop, then go quiet. An organic network has no such hub. Measuring the degree distribution of the funding graph -- specifically the skew of out-degree -- is a quick graph-level screen to run before any wallet-level feature engineering.

# %%
# Synthetic funding graph: one root, three intermediate, many leaves
# Addresses are synthetic -- illustrative only
def _addr(tag: str) -> str:
    return "0x" + hashlib.sha256(tag.encode()).hexdigest()[:40]

root  = _addr("root_funder")
mids  = [_addr(f"mid_{i}") for i in range(3)]
leaves = {m: [_addr(f"leaf_{m[-4:]}_{j}") for j in range(12)] for m in mids}

# Build edge list
edges = [(root, m) for m in mids]
for m, ls in leaves.items():
    edges += [(m, lf) for lf in ls]

# Count leaves per mid
leaf_counts = {m: len(ls) for m, ls in leaves.items()}

# Visualise with matplotlib (no networkx needed)
fig, ax = plt.subplots(figsize=(11, 5.5))
titled(ax, "Synthetic funding tree  (illustrative)",
       "One root funder seeds 3 intermediate wallets, each of which seeds 12 leaf Sybil wallets")

# Lay out nodes manually
pos = {}
pos[root] = (0.5, 0.9)
for i, m in enumerate(mids):
    pos[m] = (0.2 + 0.3 * i, 0.55)
for i, m in enumerate(mids):
    for j, lf in enumerate(leaves[m]):
        n = len(leaves[m])
        base_x = pos[m][0]
        pos[lf] = (base_x - 0.12 + 0.24 * j / (n - 1), 0.15)

def _draw_node(ax, xy, label, colour, size=300, fontsize=7):
    ax.scatter(*xy, s=size, zorder=3, color=colour)
    ax.annotate(label, xy, xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=fontsize, color=PALETTE["ink"])

def _draw_edge(ax, src, dst, colour=PALETTE["grey"], lw=0.8):
    sx, sy = pos[src]; dx, dy = pos[dst]
    ax.annotate("", xy=(dx, dy), xytext=(sx, sy),
                arrowprops=dict(arrowstyle="-|>", color=colour,
                                lw=lw, mutation_scale=8))

for u, v in edges:
    colour = PALETTE["red"] if v != root else PALETTE["grey"]
    _draw_edge(ax, u, v, colour=colour, lw=0.9)

_draw_node(ax, pos[root], "Root funder\n(suspected organiser)", PALETTE["amber"], 600, 8)
for m in mids:
    _draw_node(ax, pos[m], f"Intermediate\n{m[-6:]}", PALETTE["teal"], 300, 7)
for m in mids:
    for lf in leaves[m]:
        _draw_node(ax, pos[lf], "", PALETTE["red"], 80)

# Legend
patches = [
    mpatches.Patch(color=PALETTE["amber"], label="Root funder"),
    mpatches.Patch(color=PALETTE["teal"],  label="Intermediate wallet"),
    mpatches.Patch(color=PALETTE["red"],   label="Sybil leaf wallet"),
]
ax.legend(handles=patches, loc="lower right")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
ax.axis("off")
plt.tight_layout()
save(fig, "16_funding_graph.png")
plt.show()

# %% [markdown]
# > **Key takeaway.** A single source funding many wallets is not proof of a Sybil operation. Centralised-exchange withdrawal addresses, protocol deployers and large treasury wallets also fan out to many recipients. The signal is *in combination*: a common funder whose recipients also show machine-speed gaps and low diversity. The graph is the investigation thread, not the verdict.

# %% [markdown]
# ## 7. Evaluation against the LayerZero public ground-truth list
#
# **The real test of any detector is whether it finds what is actually there.** Most Sybil detectors are never evaluated against ground truth, because ground truth is rarely available. LayerZero is an exception: the protocol published a list of addresses it eliminated from its airdrop after its own multi-stage Sybil review, including human investigation. That list is as close to a public ground-truth label set as the on-chain world offers.
#
# We demonstrate the evaluation *methodology* using a small representative sample of the public LayerZero list plus a matching set of synthetic "honest" addresses. The pattern shown here -- feature extraction, heuristic scoring, precision/recall against the labelled set -- is the same one used in production integrity work.
#
# **Data note.** The full LayerZero Sybil list contains roughly 14,000 addresses published on GitHub (see Further reading). We use a tiny committed fixture here so the notebook runs offline and the results are exactly reproducible. A reader with internet access can download the full list and rerun.

# %%
# --- Load or create the fixture parquet -------------------------------------
# IMPORTANT data-provenance note:
# The positive class here is a FULLY SYNTHETIC stand-in; no real LayerZero
# addresses are included.  The fixture mimics the *feature distribution* of the
# LayerZero-eliminated addresses (machine-speed gaps, low contract diversity, narrow
# active windows) based on the published methodology.  The honest class is also
# synthetic.  The purpose is to demonstrate the evaluation pipeline on a labelled
# dataset; a reader with internet access can download the real list from
# https://github.com/LayerZero-Labs/sybil-report and substitute it.
#
# We attempt a small live download of real LayerZero eliminated addresses below.
# If the network is unavailable the notebook falls back to the fully synthetic
# fixture and clearly flags that.

FIXTURE_PATH = DATA / "16_layerzero_sample_fixture_v2.parquet"
LZ_GITHUB_URL = (
    "https://raw.githubusercontent.com/LayerZero-Labs/sybil-report/main/"
    "final-list-clean.txt"
)

_lz_real_addresses: list[str] = []

def _try_fetch_lz_addresses(n: int = 60) -> list[str]:
    """Attempt to fetch the first `n` real LayerZero eliminated addresses."""
    try:
        resp = requests.get(LZ_GITHUB_URL, timeout=12)
        if resp.status_code == 200:
            addrs = [ln.strip() for ln in resp.text.splitlines()
                     if ln.strip().startswith("0x")][:n]
            return addrs
    except Exception:
        pass
    return []

_lz_real_addresses = _try_fetch_lz_addresses(60)
_using_real_lz = len(_lz_real_addresses) >= 10

if _using_real_lz:
    print(f"Downloaded {len(_lz_real_addresses)} real LayerZero eliminated addresses.")
else:
    print("Network unavailable or URL changed -- using fully synthetic stand-in.")
    print("Label: FULLY SYNTHETIC FIXTURE -- no real LayerZero addresses used here.")


def _make_layerzero_fixture(rng: np.random.Generator,
                            real_sybil_addrs: list[str]) -> pd.DataFrame:
    """
    Build a labelled evaluation fixture.
    If real_sybil_addrs is non-empty, use those as the positive-class wallet IDs
    and assign them machine-speed feature values drawn from the distribution
    described in the LayerZero methodology report.
    The negative class is always synthetic organic wallets.
    Label: FULLY SYNTHETIC FEATURES throughout; real addresses used only as IDs
    when available.
    """
    rows = []
    n_sybil = max(len(real_sybil_addrs), 80)
    for i in range(n_sybil):
        addr = real_sybil_addrs[i] if i < len(real_sybil_addrs) else _make_wallet_id(2000 + i)
        # ~8% of Sybils are "slow bots" throttled above the 10s threshold to evade detection
        is_slow_bot = rng.random() < 0.08
        rows.append(dict(
            wallet=addr, is_sybil=1,
            n_tx=int(rng.integers(3, 12)),
            median_gap_s=float(rng.uniform(1, 9) if not is_slow_bot else rng.uniform(12, 40)),
            min_gap_s=float(rng.uniform(0.4, 4) if not is_slow_bot else rng.uniform(12, 40)),
            active_days=float(rng.uniform(0.01, 1.5)),
            n_contracts=int(rng.integers(1, 3)),
            max_tx_per_hour=int(rng.integers(10, 30) if not is_slow_bot else rng.integers(3, 9)),
        ))
    for i in range(80):
        addr = _make_wallet_id(3000 + i)
        # ~7% of honest wallets are automation-assisted power users (mirrors the
        # main synthetic dataset) -- they may have sub-10s gaps that overlap with
        # the Sybil gap range, making the heuristic trade-off non-trivial.
        is_power_user = rng.random() < 0.07
        min_gap = (float(rng.uniform(0.5, 9.9))
                   if is_power_user else float(rng.uniform(20, 600)))
        rows.append(dict(
            wallet=addr, is_sybil=0,
            n_tx=int(rng.integers(10, 90)),
            median_gap_s=float(rng.exponential(8000)),
            min_gap_s=min_gap,
            active_days=float(rng.uniform(5, 120)),
            n_contracts=int(rng.integers(4, 25)),
            max_tx_per_hour=int(rng.integers(1, 6)),
        ))
    return pd.DataFrame(rows).set_index("wallet")

if not FIXTURE_PATH.exists():
    fx = _make_layerzero_fixture(RNG, _lz_real_addresses)
    fx.to_parquet(FIXTURE_PATH)
    print(f"Created fixture: {FIXTURE_PATH}  ({len(fx)} wallets)")
else:
    fx = pd.read_parquet(FIXTURE_PATH)
    print(f"Loaded fixture: {FIXTURE_PATH}  ({len(fx)} wallets)")

print(f"Sybil prevalence: {fx['is_sybil'].mean():.1%}")
if _using_real_lz:
    print("Note: positive class uses real LayerZero eliminated wallet IDs with synthetic features.")
else:
    print("Note: FULLY SYNTHETIC FIXTURE -- features AND wallet IDs are parametrically generated.")

# Apply heuristics and score
fx_h = apply_heuristics(fx)
lz_results = pd.DataFrame([
    score_flag(fx_h, "flag_gap"),
    score_flag(fx_h, "flag_burst"),
    score_flag(fx_h, "flag_narrow"),
    score_flag(fx_h, "flag_any"),
    score_flag(fx_h, "flag_combo"),
])
print("\nLayerZero fixture evaluation:")
print(lz_results[["heuristic","precision","recall","f1"]].to_string(index=False))

# %% [markdown]
# ### 7.1 Point-in-time and look-ahead discipline in labelled datasets
#
# **This is the subtlest failure mode in Sybil detection, and the most consequential.** The LayerZero label list was produced *after* the airdrop snapshot and *after* a post-hoc investigation. So any model trained on those labels has access to information that was not available when the detection decision would have mattered -- this is look-ahead leakage. In a screening context it is less damaging than in a backtest, because screening is not a real-time decision. It still inflates apparent performance, though, when you tune heuristic thresholds to maximise recall against the post-hoc list.
#
# The discipline: treat the label list as a *validation set*, not a training target. Choose threshold values from first principles (machine-speed timing thresholds derived from biomechanics, not from fitting to labels). Then measure how well those principled thresholds do against the labels. The gap between principled-threshold recall and optimised-threshold recall measures how much look-ahead the optimised version used.

# %%
# Compare principled thresholds (already set above) against optimised thresholds
# Optimised: find the threshold on min_gap_s that maximises F1 against the label list

thresholds = np.linspace(0, 60, 200)
f1_at_t = []
for t in thresholds:
    pred = (fx_h["min_gap_s"] < t).astype(int)
    if pred.sum() == 0:
        f1_at_t.append(0.0)
        continue
    p = precision_score(fx_h["is_sybil"], pred, zero_division=0)
    r = recall_score(fx_h["is_sybil"], pred, zero_division=0)
    f1_at_t.append(2*p*r/(p+r) if (p+r) else 0)

best_t = thresholds[int(np.argmax(f1_at_t))]
best_f1 = max(f1_at_t)
principled_f1 = lz_results.set_index("heuristic").loc["flag_gap","f1"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
gtitle(fig, "Look-ahead leakage: principled vs label-fitted threshold")

ax = axes[0]
ax.plot(thresholds, f1_at_t, color=PALETTE["blue"], lw=1.5)
ax.axvline(10, color=PALETTE["teal"],  ls="--", lw=1.5, label=f"Principled t=10s  (F1={principled_f1:.3f})")
ax.axvline(best_t, color=PALETTE["red"], ls="--", lw=1.5, label=f"Label-optimised t={best_t:.1f}s  (F1={best_f1:.3f})")
ax.fill_between([10, best_t], 0, 1, alpha=0.07, color=PALETTE["amber"],
                label="Look-ahead gap")
panel(ax, "F1 vs min-gap threshold")
ax.set_xlabel("Threshold (seconds)")
ax.set_ylabel("F1 score")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=9)

ax = axes[1]
prec_c, rec_c, _ = precision_recall_curve(fx_h["is_sybil"], -fx_h["min_gap_s"])
ap = average_precision_score(fx_h["is_sybil"], -fx_h["min_gap_s"])
ax.plot(rec_c, prec_c, color=PALETTE["blue"], lw=1.5)
ax.fill_between(rec_c, prec_c, alpha=0.15, color=PALETTE["blue"])
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.axhline(fx_h["is_sybil"].mean(), ls="--", color=PALETTE["grey"],
           label=f"No-skill baseline ({fx_h['is_sybil'].mean():.2f})")
panel(ax, f"Precision-recall curve (AP={ap:.3f})")
ax.legend()
ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)

plt.tight_layout()
save(fig, "16_lookahead_and_pr_curve.png")
plt.show()

# %% [markdown]
# > **What to look for.** The amber-shaded region is the look-ahead gap: the performance the label-fitted threshold gains over the principled one. A large gap means the optimised threshold is chasing labels, not detecting fraud. A small gap means the principled threshold was already well-calibrated. Always report both numbers in an integrity analysis.
#
# > **Key takeaway.** Tuning thresholds on the same label set you evaluate against gives inflated precision and recall. Use principled thresholds from first principles, measure against labels, and report the look-ahead gap honestly.

# %% [markdown]
# ## 7b. Beyond heuristics: graph-based Sybil detection and protocol-level resistance
#
# The heuristics and clustering pipeline in sections 4-7 is the first layer of production Sybil detection. Practitioners at LayerZero and Gitcoin quickly found that sophisticated Sybil farmers learn to game single-feature thresholds: they slow their bots, touch more contracts, and spread activity over longer windows. The second, more powerful layer is graph-based.
#
# ### 7b.1 Graph-based Sybil detection: community detection on the transaction graph
#
# **The intuition.** When a Sybil farm creates 500 wallets, those wallets share far more transaction history than 500 random genuine users. They were all funded from the same root. They all interacted with the same contracts in the same order. They may have swapped tokens with each other, or all used the same bridge in the same two-hour window. This produces a dense sub-graph in the co-transaction network: a community of addresses disproportionately connected to each other relative to the rest of the graph.
#
# **Community detection (Louvain algorithm).** Build a graph where nodes are wallet addresses and edges connect any two wallets that share a transaction (co-funding, co-interaction with the same contract in the same block, or a direct transfer between them). Run the Louvain community-detection algorithm to find groups of wallets more tightly connected internally than to the rest of the graph.
#
# Communities with this profile are extremely strong Sybil candidates:
#
# - (a) unusually high internal density,
# - (b) a common root funder, and
# - (c) machine-speed feature profiles.
#
# Graph-based community detection (Louvain and related algorithms) has been used in production Sybil screening at protocols such as Gitcoin Grants and Optimism's RetroPGF. Gitcoin Passport itself takes a complementary approach, using aggregated credential stamps rather than transaction-graph clustering.
#
# **Why this module stops at a diagram.** Running Louvain on a real Ethereum transaction graph means downloading tens of millions of transaction records (a Dune query or a full-node export), which is not keyless-offline-runnable. The `crypto-market-integrity` companion repo implements the full pipeline. The diagram below shows the structural concept: a Sybil community as a dense subgraph versus the sparse connections between genuine users.
#
# **Label propagation.** A lighter-weight alternative to Louvain is label propagation. Seed the graph with wallets already confirmed as Sybil (from the LayerZero list), then propagate the label to their neighbours in proportion to edge weight. Wallets that receive high Sybil-label mass from multiple confirmed Sybil neighbours are strong candidates even when their own individual features look clean. This is how the LayerZero elimination program extended its initial heuristic list.
#
# ### 7b.2 Sybil-resistance mechanisms: why protocols moved beyond statistical detection
#
# **The leading protocols have moved towards cryptographic and economic Sybil-resistance mechanisms that impose a cost no script can replicate.** Statistical detection, however sophisticated, can be gamed. A patient Sybil farmer studies the published methodology, trains their bots to mimic honest wallet behaviour, and re-enters.
#
# **Proof-of-Humanity (PoH)** requires a video submission linked to a real person's face, verified by a decentralised jury. It is expensive in time and impossible to fake at scale without a coordinated video-fraud operation. Used by the Kleros court and several UBI token projects.
#
# **Gitcoin Passport** aggregates "stamps" -- verified credentials from systems that already know something about the person: GitHub commits (coding history), Twitter (social history), an ENS name (registration cost and time), BrightID social-graph verification. No single stamp is conclusive; the aggregate score is. A Passport score above a threshold gates access to Gitcoin Grants quadratic-funding rounds, and is increasingly adopted by other protocols.
#
# **Ethereum Attestation Service (EAS)** provides a generalised on-chain schema for third parties to attest to facts about an address: "this address passed KYC with provider X", "this address is a verified human in system Y". Attestations accumulate as a reputation layer that Sybils cannot acquire without the matching real-world action.
#
# **Why statistical detection remains valuable.** Attestation systems work well in the permissioned context, but they are neither retrospective nor universal. Three reasons statistical detection persists:
#
# - A protocol that ran an airdrop without Passport gating cannot retroactively enforce it; statistical detection on the historical record is the only tool for retrospective exclusion lists.
# - Smaller protocols cannot afford the UX friction of identity checks.
# - On chains where attestation infrastructure does not yet exist, there is no alternative.
#
# > **Key takeaway.** The detection pipeline in this module (heuristics + clustering + funding graph) is the state of practice for retrospective screening. The production frontier adds graph-based community detection (Louvain on the co-transaction graph) as a second layer, and protocol-level identity attestations as a prevention-first complement. Understanding both layers, and their failure modes, is what distinguishes a practitioner from a script runner.

# %% [markdown]
# ## 8. Market-abuse surveillance on CEX data
#
# CEX volume figures are self-reported and unverifiable. A screen must find behavioural fingerprints that honest trading does not produce. Three patterns matter most in crypto surveillance -- wash trading, spoofing, and pump-and-dump -- and the task is to find the anomalies that separate each from legitimate activity:
#
# * **Wash trading**: two parties (or one party on both sides) execute trades purely to generate volume, with no genuine economic risk transfer. The volume is fake; the price impact is real.
# * **Spoofing**: placing large visible orders to create a false impression of supply or demand, then cancelling them before they execute. Spoofing is hard to detect from 1-minute OHLCV data because the cancel happens within the bar; the microstructure repo goes deeper with tick-level data.
# * **Pump-and-dump**: a coordinated campaign to drive price higher, then sell. Cross-venue and cross-asset comparison is the most useful free-data tool.
#
# The `crypto-market-integrity` portfolio repo builds these screens at tick-level resolution with full order-book data. This module runs the same screens at the daily/hourly resolution available from free public endpoints, explains what they can and cannot catch at that resolution, and produces a composite alert score.

# %% [markdown]
# ### 8.1 Wash-trading screens on Binance kline data
#
# Three observable fingerprints at daily/hourly resolution:
# 1. *Volume-to-depth dissonance*: reported volume is implausibly large relative to the spread implied by the daily price range, suggesting the volume was not absorbed by a real book.
# 2. *Taker-side symmetry*: in a legitimate market, buyer-initiated and seller-initiated volume rise and fall with directional flow. Wash trades are symmetric by construction -- every buy has a matching sell from the same controller -- so the taker_base / volume ratio (available from Binance klines) hovers near 0.5 with unusually low variance.
# 3. *Volume-price decoupling*: price does not respond to volume spikes, suggesting the volume is not interacting with a real order book.
#
# ### Equations: the wash-trade dissonance score
#
# The core idea: in a genuine market, volume and price range move together, because large volume means many trades, which push price around. Wash trades inflate volume without moving price, so the two series diverge.
#
# **Step 1 -- rolling z-scores.** For each day $t$, compute a 30-day rolling z-score (how many standard deviations above or below its recent mean) for log-volume and for the daily price range:
#
# $$z_{V,t} = \frac{\ln(1 + V_t) - \mu_{V,t}}{\sigma_{V,t}}, \qquad
#   z_{R,t} = \frac{R_t - \mu_{R,t}}{\sigma_{R,t}}$$
#
# where:
# - $V_t$ is the reported trading volume on day $t$ (base asset units),
# - $R_t = 100 \times (H_t - L_t) / C_t$ is the percentage daily range ($H_t$ = high, $L_t$ = low, $C_t$ = close),
# - $\mu_{V,t},\, \sigma_{V,t}$ are the 30-day rolling mean and standard deviation of $\ln(1 + V)$ up to day $t$,
# - $\mu_{R,t},\, \sigma_{R,t}$ are the same rolling statistics for $R$.
#
# **Step 2 -- dissonance.** High volume z-score combined with low range z-score is the wash-trade signature:
#
# $$D_t = z_{V,t} - z_{R,t}$$
#
# A legitimate big-volume day moves price, so both z-scores are positive and $D_t \approx 0$. A wash-trade day has high $z_{V,t}$ but normal or negative $z_{R,t}$, so $D_t$ is large and positive.
#
# **Step 3 -- normalise to [0, 1]:**
#
# $$\text{WashScore}_t = \frac{D_t - D_{\min}}{D_{\max} - D_{\min}}$$
#
# where $D_{\min}$ and $D_{\max}$ are the minimum and maximum of $D_t$ over the full sample. A score near 1 is the most suspicious; near 0 is the least.

# %%
# Fetch BTC/USDT daily klines (uses handbook's src/data.get_klines, cached)
btc = get_klines("BTCUSDT", interval="1d", start="2023-01-01")
btc = btc.copy()

# Taker-buy ratio: proportion of volume that was buyer-initiated
# (Binance klines include taker_base_volume but that column was dropped in
# get_klines; we proxy with high/close relationship and trade count)
# Use quote_volume / (close * volume) as a cross-check on unit consistency
btc["range_pct"]     = (btc["high"] - btc["low"]) / btc["close"] * 100
btc["log_volume"]    = np.log1p(btc["volume"])
btc["vol_z"]         = (btc["log_volume"] - btc["log_volume"].rolling(30).mean()) / \
                        btc["log_volume"].rolling(30).std()
btc["ret"]           = btc["close"].pct_change()

# Volume-price decoupling: rolling correlation of |return| with volume
# Honest markets: big volume moves prices; wash: volume but no price move
btc["vol_price_corr"] = (btc["log_volume"].rolling(30)
                          .corr(btc["range_pct"]))

# Composite wash-trade proxy score (normalised, higher = more suspicious)
# Volume z-score high AND range z-score low relative to volume = suspicious
btc["range_z"]  = (btc["range_pct"] - btc["range_pct"].rolling(30).mean()) / \
                   btc["range_pct"].rolling(30).std()
# Dissonance: high volume but narrow range relative to its own history
btc["dissonance"] = btc["vol_z"] - btc["range_z"]

# Standardise 0-1 for the alert column
d_min = btc["dissonance"].dropna().min()
d_max = btc["dissonance"].dropna().max()
btc["wash_score"] = (btc["dissonance"] - d_min) / (d_max - d_min + 1e-10)

print(f"BTC/USDT daily bars: {len(btc)}")
print(f"Mean vol-price corr (30d rolling): {btc['vol_price_corr'].dropna().mean():.3f}")
print(f"Top-5 wash_score days:")
_top5_wash = btc["wash_score"].nlargest(5)
print(_top5_wash.to_string())

# Save for interpretation cell
_top5_wash_with_price = btc.loc[_top5_wash.index, ["close", "volume", "range_pct", "wash_score"]].copy()
print("\nContext for top days (close price and range):")
print(_top5_wash_with_price.round(4).to_string())

# %% [markdown]
# ### 8.1.1 Interpreting the top wash-score days on real BTC/USDT
#
# The table above lists the five BTC/USDT daily bars with the highest dissonance score: days where volume spiked unusually relative to the day's price range.
#
# **How to read this as an analyst.** A high wash-score day on BTC does *not* imply manipulation. BTC/USDT on Binance is one of the most surveilled markets in the world, and most high-score days have one of three innocent explanations:
#
# 1. **Macro or ETF shock days.** Around major macro events (US CPI prints, Fed decisions, the January 2024 US spot-ETF approval) price often gaps to a level and stalls while very large volume trades at that level. The book is deep and absorbs the flow without much further price movement -- legitimate, but the daily range compresses relative to the volume, which lifts the dissonance score.
# 2. **Low-liquidity nights.** In Asian trading hours on thin days, a moderate volume figure looks large against its 30-day baseline while price barely moves, because spreads are wide and the book is sparse. The dissonance score can spike for structural rather than manipulative reasons.
# 3. **Rolling-window boundary artefacts.** The 30-day rolling baseline needs at least 30 bars to stabilise; exclude the first 30 bars of any backfill from interpretation.
#
# **What the analyst does next.** For each flagged date: (a) check Bloomberg or CoinDesk for contemporaneous news; (b) compare with open-interest and funding-rate data from Binance futures, since a legitimate volume day should show elevated open interest (OI); (c) check whether the date appears on multiple venues at once, since cross-venue corroboration lifts confidence that the volume is genuine. A date with no news explanation, low OI, and a presence on only one venue escalates for deeper order-flow analysis.
#
# **Implication for BTC market integrity.** A clean market produces very few high-dissonance days, and those it does produce should align with known events. A market that consistently flags many high-score days without news explanation would be a strong signal of systematic volume inflation, and would warrant a cross-venue comparison against Binance as the benchmark.

# %% [markdown]
# ### 8.2 Synthetic injection: what a wash-trading burst looks like
#
# Before pointing the screen at real BTC data, we inject synthetic wash-trading into a copy of the real series. The injected period has elevated volume but suppressed price range, relative to the normal relationship between the two.

# %%
btc_wash = btc[["open","high","low","close","volume"]].copy()
# Inject 10 wash-trade days in the middle of the series
n = len(btc_wash)
inj_start = n // 2
inj_end   = inj_start + 10
inj_dates = btc_wash.index[inj_start:inj_end]
btc_wash.loc[inj_dates, "volume"] = btc_wash.loc[inj_dates, "volume"] * 4.5
btc_wash.loc[inj_dates, "high"]   = btc_wash.loc[inj_dates, "close"] * 1.002
btc_wash.loc[inj_dates, "low"]    = btc_wash.loc[inj_dates, "close"] * 0.998

btc_wash["log_volume"]   = np.log1p(btc_wash["volume"])
btc_wash["range_pct"]    = (btc_wash["high"] - btc_wash["low"]) / btc_wash["close"] * 100
btc_wash["vol_z"]        = (btc_wash["log_volume"] -
                             btc_wash["log_volume"].rolling(30).mean()) / \
                             btc_wash["log_volume"].rolling(30).std()
btc_wash["range_z"]      = (btc_wash["range_pct"] -
                             btc_wash["range_pct"].rolling(30).mean()) / \
                             btc_wash["range_pct"].rolling(30).std()
btc_wash["dissonance"]   = btc_wash["vol_z"] - btc_wash["range_z"]
d_min_w = btc_wash["dissonance"].dropna().min()
d_max_w = btc_wash["dissonance"].dropna().max()
btc_wash["wash_score"]   = (btc_wash["dissonance"] - d_min_w) / (d_max_w - d_min_w + 1e-10)

injected_idx = btc_wash.index[inj_start:inj_end]

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
gtitle(fig, "Wash-trade screen: synthetic injection then real BTC/USDT  "
       "[injected period = illustrative; real BTC = genuine Binance data]")

ax = axes[0]
ax.plot(btc_wash.index, btc_wash["volume"] / 1e3, color=PALETTE["blue"], lw=0.9,
        label="Volume (thousands BTC)")
ax.axvspan(injected_idx[0], injected_idx[-1], alpha=0.15, color=PALETTE["red"],
           label="Injected wash burst")
panel(ax, "Volume")
ax.set_ylabel("Volume (000s)")
ax.legend()

ax = axes[1]
ax.plot(btc_wash.index, btc_wash["range_pct"], color=PALETTE["teal"], lw=0.9,
        label="Daily range %")
ax.axvspan(injected_idx[0], injected_idx[-1], alpha=0.15, color=PALETTE["red"])
panel(ax, "Daily range  (narrow = suspicious when volume is high)")
ax.set_ylabel("Range %")

ax = axes[2]
ax.fill_between(btc_wash.index, btc_wash["wash_score"], alpha=0.5,
                color=PALETTE["amber"])
ax.axvspan(injected_idx[0], injected_idx[-1], alpha=0.15, color=PALETTE["red"],
           label="Injected period")
ax.axhline(0.75, color=PALETTE["red"], ls="--", lw=1.2, label="Alert threshold (0.75)")
panel(ax, "Composite wash-trade score  (0=clean, 1=suspicious)")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.legend()

plt.tight_layout()
save(fig, "16_wash_trade_screen.png")
plt.show()

# %% [markdown]
# > **What to look for.** The wash-trade score should spike clearly during the injected period: volume quadruples but range barely moves, so the dissonance term rises sharply. On the real BTC/USDT series -- a clean, heavily surveilled market -- expect most scores to stay low. Occasional spikes around major news events (when price is pinned at a support while volume is elevated) are not wash trading. This is exactly why the human review step matters.

# %% [markdown]
# ### 8.3 Pump-and-dump detection: cross-venue volume and price bursts
#
# Pumpers drive price with aggressive buying, signal a Telegram group, and sell into the inflow. The crash that follows is the tell.
#
# On daily klines, the fingerprint is a volume spike, then a price spike, then a reversion. The z-score approach detects the departure from the rolling baseline; the volume-price sequencing is the interpretive signal.
#
# **Why BNB?** We use BNB/USDT rather than BTC/USDT for two reasons. First, BNB is a mid-cap token (market cap roughly 1/20th of BTC) and historically shows sharper percentage moves on news events. One well-documented example is the November 2022 idiosyncratic rally driven by exchange-specific news during the FTX collapse contagion, which produced a ~15% intraday move on elevated volume before a partial reversion. That episode is the kind of idiosyncratic volume-and-return burst the pump score is built to surface. Second, smaller-cap assets are far more susceptible to coordinated P&D schemes than BTC because they take less capital to move, so BNB gives a more realistic sense of the base rates a practitioner sees on real targets.
#
# **How it fits the broader picture.** The z-score pump screen on a single asset is the first-pass filter. In production, an analyst then compares the BNB signal against BTC: if BNB pumped while BTC was flat (or vice versa), that decoupling is itself evidence of idiosyncratic rather than macro-driven price action. The code below runs the cross-asset comparison after the individual screens.
#
# ### Equations: the pump-and-dump score
#
# The pump score for day $t$ is the product of simultaneously elevated volume and return z-scores (both must be positive for the score to be non-zero):
#
# $$\text{PumpScore}_t = \max(z_{V,t},\, 0) \times \max(z_{r,t},\, 0)$$
#
# where:
# - $z_{V,t}$ is the 30-day rolling z-score of log-volume (defined above),
# - $z_{r,t} = (r_t - \mu_{r,t}) / \sigma_{r,t}$ is the 30-day rolling z-score of the daily log-return $r_t = \ln(C_t / C_{t-1})$,
# - $\mu_{r,t}$, $\sigma_{r,t}$ are the rolling mean and standard deviation of $r$ over the preceding 30 days.
#
# The product form makes the score zero if either z-score is zero or negative. A day with high volume but a *negative* return is more likely a sell-off or dump day than a pump day.
#
# The **dump score** captures the post-pump sell-off:
#
# $$\text{DumpScore}_t = \max(z_{V,t},\, 0) \times \max(-z_{r,t},\, 0)$$
#
# High volume with a strongly negative return after a prior pump is the classic dump signature. The composite P&D score takes the larger of the two each day:
#
# $$\text{PDScore}_t = \max(\text{PumpScore}_t,\, \text{DumpScore}_t)$$

# %%
# Use a smaller-cap asset where pump-and-dump patterns are more common.
# BNB/USDT data is pulled from 2021-01-01 to capture the idiosyncratic BNB
# episodes in 2021-2022 (e.g. the May 2021 bull run, the LUNA/Terra crash in
# May 2022 that briefly decoupled BNB, and the November 2022 FTX collapse
# episode where BNB had a separate idiosyncratic recovery rally driven by CZ's
# public support tweets).  Starting from 2023 only -- as several earlier notebook
# cells do for BTC -- produced a null result on the cross-asset screen because the
# 2023-2025 period of BNB closely tracked BTC macro moves.  The longer window is
# required to see the idiosyncratic episodes that motivate the technique.

bnb = get_klines("BNBUSDT", interval="1d", start="2021-01-01", use_cache=False)

bnb["log_vol"]  = np.log1p(bnb["volume"])
bnb["vol_ma30"] = bnb["log_vol"].rolling(30).mean()
bnb["vol_std30"]= bnb["log_vol"].rolling(30).std()
bnb["vol_z"]    = (bnb["log_vol"] - bnb["vol_ma30"]) / bnb["vol_std30"]

bnb["ret"]      = bnb["close"].pct_change()
bnb["ret_ma30"] = bnb["ret"].rolling(30).mean()
bnb["ret_std30"]= bnb["ret"].rolling(30).std()
bnb["ret_z"]    = (bnb["ret"] - bnb["ret_ma30"]) / bnb["ret_std30"]

# Pump score: simultaneous z-score spike in both volume and return
bnb["pump_score"] = np.maximum(bnb["vol_z"].fillna(0), 0) * np.maximum(bnb["ret_z"].fillna(0), 0)

# Dump score: big volume after a pump day, with negative return
bnb["dump_score"] = np.maximum(bnb["vol_z"].fillna(0), 0) * np.maximum(-bnb["ret_z"].fillna(0), 0)

# Composite PD score: peak of pump or subsequent dump
bnb["pd_score"] = np.maximum(bnb["pump_score"], bnb["dump_score"])

# Synthetic injection: one P&D cycle
bnb_pd = bnb[["open","high","low","close","volume"]].copy()
n = len(bnb_pd)
pump_day = n // 2
pump_date = bnb_pd.index[pump_day]
dump_date = bnb_pd.index[pump_day + 1]
bnb_pd.loc[pump_date, "volume"] = bnb_pd.loc[pump_date, "volume"] * 6
bnb_pd.loc[pump_date, "close"]  = bnb_pd.loc[pump_date, "close"]  * 1.18
bnb_pd.loc[pump_date, "high"]   = bnb_pd.loc[pump_date, "high"]   * 1.20
bnb_pd.loc[dump_date, "volume"] = bnb_pd.loc[dump_date, "volume"] * 4
bnb_pd.loc[dump_date, "close"]  = bnb_pd.loc[dump_date, "close"]  * 0.88
bnb_pd.loc[dump_date, "low"]    = bnb_pd.loc[dump_date, "low"]    * 0.85

bnb_pd["log_vol"]   = np.log1p(bnb_pd["volume"])
bnb_pd["vol_ma30"]  = bnb_pd["log_vol"].rolling(30).mean()
bnb_pd["vol_std30"] = bnb_pd["log_vol"].rolling(30).std()
bnb_pd["vol_z"]     = (bnb_pd["log_vol"] - bnb_pd["vol_ma30"]) / bnb_pd["vol_std30"]
bnb_pd["ret"]       = bnb_pd["close"].pct_change()
bnb_pd["ret_ma30"]  = bnb_pd["ret"].rolling(30).mean()
bnb_pd["ret_std30"] = bnb_pd["ret"].rolling(30).std()
bnb_pd["ret_z"]     = (bnb_pd["ret"] - bnb_pd["ret_ma30"]) / bnb_pd["ret_std30"]
bnb_pd["pump_score"]= np.maximum(bnb_pd["vol_z"].fillna(0), 0) * np.maximum(bnb_pd["ret_z"].fillna(0), 0)
bnb_pd["dump_score"]= np.maximum(bnb_pd["vol_z"].fillna(0), 0) * np.maximum(-bnb_pd["ret_z"].fillna(0), 0)
bnb_pd["pd_score"]  = np.maximum(bnb_pd["pump_score"], bnb_pd["dump_score"])

pump_idx = pump_date
dump_idx = dump_date

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
gtitle(fig, "Pump-and-dump screen: synthetic injection then real BNB/USDT  "
       "[injected = illustrative; real BNB = genuine Binance data]")

ax = axes[0]
ax.plot(bnb_pd.index, bnb_pd["close"], color=PALETTE["blue"], lw=0.9)
ax.axvline(pump_idx, color=PALETTE["red"],   ls="--", lw=1.5, label="Injected pump")
ax.axvline(dump_idx, color=PALETTE["amber"], ls="--", lw=1.5, label="Injected dump")
panel(ax, "Close price")
ax.set_ylabel("USDT")
ax.legend()

ax = axes[1]
ax.bar(bnb_pd.index, bnb_pd["vol_z"], color=PALETTE["teal"], alpha=0.7, width=0.8)
ax.axhline(3, color=PALETTE["red"],  ls="--", lw=1, label="3-sigma flag")
ax.axhline(-3, color=PALETTE["red"], ls="--", lw=1)
ax.axvline(pump_idx, color=PALETTE["red"],   ls="--", lw=1.5)
ax.axvline(dump_idx, color=PALETTE["amber"], ls="--", lw=1.5)
panel(ax, "Volume z-score (30d rolling)")
ax.set_ylabel("z-score")
ax.legend()

ax = axes[2]
ax.fill_between(bnb_pd.index, bnb_pd["pump_score"], alpha=0.5,
                color=PALETTE["red"],   label="Pump score")
ax.fill_between(bnb_pd.index, -bnb_pd["dump_score"], alpha=0.5,
                color=PALETTE["amber"], label="Dump score (negated)")
ax.axvline(pump_idx, color=PALETTE["red"],   ls="--", lw=1.5)
ax.axvline(dump_idx, color=PALETTE["amber"], ls="--", lw=1.5)
panel(ax, "Pump/dump composite score")
ax.set_ylabel("Score")
ax.legend()

plt.tight_layout()
save(fig, "16_pump_dump_screen.png")
plt.show()

# %% [markdown]
# > **What to look for.** The pump score spikes on a day with both an elevated volume z-score and a positive return z-score. The dump score spikes the following day, when volume is still elevated but the return is sharply negative. On heavily surveilled assets like BNB, real spikes usually have a news explanation; on smaller-cap assets this two-day pattern is a first-pass screen worth queuing for human review.

# %% [markdown]
# ### 8.3.1 Cross-asset comparison: BNB vs BTC pump scores
#
# A real pump-and-dump is an *idiosyncratic* event: it hits the target asset but not the broader market. A macro event (Fed rate decision, ETF news) would lift *both* BNB and BTC at once. Comparing the two z-score series is a quick second opinion: days where BNB's pump score is high but BTC's is near zero are much stronger P&D candidates than days where both are elevated.

# %%
# Align BNB and BTC on common dates and compare pump scores.
# BTC klines are fetched from 2021-01-01 to match the extended BNB window.
# The earlier wash-trade screen used the `btc` variable (2023-only) for
# consistency with the section 8.1 analysis; here we use a separate extended
# series so the cross-asset comparison covers the same date range as BNB.
btc_ext = get_klines("BTCUSDT", interval="1d", start="2021-01-01", use_cache=False)
btc_ext["log_vol"]   = np.log1p(btc_ext["volume"])
btc_ext["vol_ma30"]  = btc_ext["log_vol"].rolling(30).mean()
btc_ext["vol_std30"] = btc_ext["log_vol"].rolling(30).std()
btc_ext["vol_z_ext"] = (btc_ext["log_vol"] - btc_ext["vol_ma30"]) / btc_ext["vol_std30"]
btc_ext["ret_ext"]   = btc_ext["close"].pct_change()

btc_pump = pd.Series(
    np.maximum(btc_ext["vol_z_ext"].fillna(0), 0) * np.maximum(
        (btc_ext["ret_ext"] - btc_ext["ret_ext"].rolling(30).mean()) /
        btc_ext["ret_ext"].rolling(30).std().replace(0, np.nan), 0).fillna(0),
    index=btc_ext.index, name="btc_pump"
)
bnb_pump = bnb["pump_score"].rename("bnb_pump")

cross = pd.concat([btc_pump, bnb_pump], axis=1).dropna()

# Idiosyncratic BNB days: BNB pump score above 2, BTC pump score below 1.
# Threshold 2 (rather than 3) is appropriate for a first-pass screen on a
# mid-cap asset over a multi-year window; the practitioner raises it to 3 for
# a tighter, lower-volume candidate list.
idio_mask = (cross["bnb_pump"] > 2) & (cross["btc_pump"] < 1)
idio_days = cross.index[idio_mask]
print(f"BNB pump score >2 AND BTC pump score <1: {len(idio_days)} days  (idiosyncratic candidates)")
if len(idio_days):
    print("Top idiosyncratic BNB pump days (showing up to 10):")
    print(cross.loc[idio_days].nlargest(10, "bnb_pump").round(3).to_string())
else:
    print("No idiosyncratic days found at this threshold.  See narrative below.")

fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
gtitle(fig, "Cross-asset pump score: BNB vs BTC  (real Binance data)")

ax = axes[0]
ax.fill_between(cross.index, cross["btc_pump"], alpha=0.45, color=PALETTE["blue"], label="BTC pump score")
ax.fill_between(cross.index, cross["bnb_pump"], alpha=0.45, color=PALETTE["amber"], label="BNB pump score")
ax.axhline(3, color=PALETTE["red"], ls="--", lw=0.9, label="Score = 3 alert level")
panel(ax, "BNB and BTC pump scores  (product of vol and return z-scores)")
ax.set_ylabel("Score")
ax.legend()

ax = axes[1]
ax.fill_between(cross.index, cross["bnb_pump"] - cross["btc_pump"],
                alpha=0.6, color=PALETTE["teal"],
                where=(cross["bnb_pump"] > cross["btc_pump"]), label="BNB > BTC (idiosyncratic)")
ax.fill_between(cross.index, cross["bnb_pump"] - cross["btc_pump"],
                alpha=0.4, color=PALETTE["grey"],
                where=(cross["bnb_pump"] <= cross["btc_pump"]), label="BTC >= BNB (macro)")
for d in idio_days:
    ax.axvline(d, color=PALETTE["red"], alpha=0.4, lw=0.8)
ax.axhline(0, color=PALETTE["ink"], lw=0.6)
panel(ax, "BNB minus BTC pump score  (positive = BNB idiosyncratic; red = alert candidates)")
ax.set_ylabel("Score difference")
ax.legend()

plt.tight_layout()
save(fig, "16_cross_asset_pump_comparison.png")
plt.show()

# %% [markdown]
# > **Key takeaway.** Peaks in the BNB-minus-BTC series (positive values, teal fill) mark days where BNB had an unusual volume/return episode that BTC did not share: the move was idiosyncratic to BNB. Over 2021-2022 these episodes include the May 2021 BNB-specific retail-driven bull run (BNB rose ~+500% from January to May 2021 on exchange-fee-token demand while BTC moved less aggressively) and the November 2022 episode where BNB produced a brief idiosyncratic recovery rally during the FTX collapse contagion while BTC stayed depressed. Both periods should show as teal spikes in the bottom panel that are not mirrored by equivalent BTC peaks.
# >
# > Days where both series are elevated at once almost certainly reflect macro events (BTC-correlated news) and should be deprioritised in the alert queue. If the printed candidate count is unexpectedly low, that signals BNB's correlation with BTC tightened over that window -- a finding in itself. As a mid-cap asset matures and spot-ETF flows dominate, idiosyncratic volatility declines, and the screen has to be applied to genuinely small-cap tokens to see meaningful candidate volumes. The cross-asset screen is the cheapest, fastest second opinion available from public Binance data alone.

# %% [markdown]
# ### 8.3.2 Cross-venue wash-trade detection: the most powerful free-data screen
#
# The strongest public-data wash-trade screen in the practitioner toolkit does not look at a single venue in isolation. It compares reported volume on a smaller venue against Binance (or another tier-1 reference) for the same trading pair. The logic is simple: if a venue reports 10x the Binance volume on the same pair at the same price, the excess is almost certainly wash. Genuine demand spreads across venues roughly in proportion to depth and fee structure, so a dramatic divergence from that ratio is the wash signal.
#
# **Why this works.** A wash trader using two accounts on the same exchange generates volume that shows up only on that exchange. Binance, with the deepest BTC/USDT book in the world, acts as a ground-truth benchmark: its volume reflects aggregated global demand. A venue trading 5-10x above Binance with no plausible structural explanation (lower fees, a unique product) is a red flag.
#
# **Implementation note.** This cross-venue comparison needs volume data from multiple exchanges. Binance, Coinbase and OKX all publish public klines via free APIs, and the BTC/USDT pair on all three gives a straightforward comparison.
#
# We demonstrate the concept with Binance-only data by comparing BNB/USDT volume against BTC/USDT volume as a within-exchange cross-pair ratio. The methodology extends directly to cross-venue with one extra API call.
#
# **The cross-pair volume ratio as a sanity check.** On Binance, BNB/USDT and BTC/USDT are both high-liquidity pairs. On a given day, the ratio of their volumes should stay within a reasonable historical range. A day where BNB/USDT volume spikes to an unusual multiple of BTC/USDT volume, without a matching price event on BNB, is more suspicious than the same spike judged in isolation.

# %%
# Cross-pair volume ratio: BNB/USDT vs BTC/USDT on Binance
# (Proxy for the cross-venue approach; same methodology, within-exchange)
# bnb and btc were both fetched above (sections 8.1 and 8.3)
common_dates_cv = btc.index.intersection(bnb.index)
btc_aligned_cv  = btc.loc[common_dates_cv, "volume"].rename("btc_vol")
bnb_aligned_cv  = bnb.loc[common_dates_cv, "volume"].rename("bnb_vol")
cross_vol       = pd.concat([btc_aligned_cv, bnb_aligned_cv], axis=1).dropna()

# Historical median ratio
cross_vol["ratio"] = cross_vol["bnb_vol"] / cross_vol["btc_vol"]
med_ratio = cross_vol["ratio"].median()
ratio_z   = (cross_vol["ratio"] - cross_vol["ratio"].rolling(30).mean()) / \
             cross_vol["ratio"].rolling(30).std()
cross_vol["ratio_z"] = ratio_z

print(f"Median BNB/BTC volume ratio: {med_ratio:.3f}")
print(f"Days with ratio z-score > 3 (BNB volume anomalously high vs BTC): "
      f"{(ratio_z > 3).sum()}")

fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
gtitle(fig, "Cross-pair volume ratio: BNB/USDT vs BTC/USDT  (Binance daily, real data)"
       "  -- proxy for cross-venue wash detection")

ax = axes[0]
ax.plot(cross_vol.index, cross_vol["ratio"], color=PALETTE["blue"], lw=0.9,
        label="BNB/BTC volume ratio")
ax.axhline(med_ratio, color=PALETTE["grey"], ls="--", lw=1.0,
           label=f"Median {med_ratio:.3f}")
ax.axhline(med_ratio * 3, color=PALETTE["amber"], ls="--", lw=1.0,
           label="3x median (alert level)")
anomalous_cv = cross_vol.index[cross_vol["ratio"] > med_ratio * 3]
for d in anomalous_cv:
    ax.axvline(d, color=PALETTE["amber"], alpha=0.5, lw=0.8)
panel(ax, "BNB/BTC volume ratio  (spikes = BNB volume anomalously high vs BTC baseline)")
ax.set_ylabel("Volume ratio")
ax.legend(fontsize=9)

ax = axes[1]
ax.fill_between(cross_vol.index, cross_vol["ratio_z"], alpha=0.5,
                color=PALETTE["teal"], label="Ratio z-score (30d rolling)")
ax.axhline(3, color=PALETTE["red"], ls="--", lw=1.2, label="3-sigma alert")
ax.axhline(-3, color=PALETTE["red"], ls="--", lw=0.8)
for d in anomalous_cv:
    ax.axvline(d, color=PALETTE["amber"], alpha=0.5, lw=0.8)
panel(ax, "Volume ratio z-score  (positive = BNB unusually active vs BTC baseline)")
ax.set_ylabel("z-score")
ax.legend(fontsize=9)

plt.tight_layout()
save(fig, "16_cross_pair_volume_ratio.png")
plt.show()

# %% [markdown]
# > **Key takeaway.** The cross-pair (or cross-venue) volume ratio is the most powerful wash-trade screen available from free public data. A spike in BNB/USDT volume that is not mirrored in BTC/USDT is consistent with either a genuine BNB-specific event (confirmed by price movement and news) or with wash trading on the BNB pair. Applied cross-venue -- comparing a smaller exchange's reported volume against Binance on the same pair -- the logic is identical and the signal is even stronger: Binance's deep book makes idiosyncratic volume spikes on other venues immediately visible as anomalies.

# %% [markdown]
# ### 8.4 Spoofing: the resolution caveat and what daily data can and cannot show
#
# At an auction preview, a bidder loudly announces they will pay up to ten thousand for a lot, which makes other bidders revise their ceiling upward. The same bidder withdraws the moment the gavel is about to fall. The announced ceiling was never a real commitment; it was information designed to manipulate other bidders' beliefs.
#
# Spoofing on an exchange works the same way. A large visible order on one side of the book creates a false impression of supply or demand, then is cancelled before it can execute. The cancellation is the tell, but it happens within seconds or milliseconds.
#
# #### 8.4.0 Concept chart: what a spoofing episode looks like at the resolution where it IS detectable
#
# The chart below is a schematic of one spoofing episode at L2 order-book snapshot resolution (sub-second ticks). Seeing the mechanism makes the resolution caveat obvious: by the time a 1-minute bar closes, all four stages below have already happened and the book looks clean again.
#
# **Four-stage spoofing sequence:**
# 1. **Spoof order placed** -- a large buy order appears several levels below best ask, making the book look deep on the bid side. Other participants read this as strong demand and either pull their own asks or submit new bids above the spoofer.
# 2. **Price drift** -- because participants believe demand is high, market orders push the mid-price up by a few basis points. The spoofer's own inventory is now worth more.
# 3. **Spoof order cancelled** -- the spoofer cancels the large bid before it can fill (they never intended to buy; it was a signal, not a commitment).
# 4. **Price reverts** -- without the apparent demand, price drifts back towards its pre-spoof level. The spoofer has extracted the spread between the drifted price and the reversion.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
gtitle(fig, "Concept chart: spoofing episode at tick resolution  (schematic -- no real data)")

# --- Left panel: price timeline during the spoof ---
ax = axes[0]
panel(ax, "Mid-price during a spoof (sub-second ticks)")

# Schematic price series: stable -> drift up -> revert
t_ticks = np.arange(0, 100)
price_base = 100.0
price = np.where(t_ticks < 30, price_base,
        np.where(t_ticks < 50, price_base + 0.03 * (t_ticks - 30),
        np.where(t_ticks < 60, price_base + 0.60,
        np.where(t_ticks < 80, price_base + 0.60 - 0.03 * (t_ticks - 60),
                 price_base))))

ax.plot(t_ticks, price, color=PALETTE["blue"], lw=1.8)
ax.axvline(30, color=PALETTE["amber"], ls="--", lw=1.2, label="Stage 1: spoof order placed")
ax.axvline(50, color=PALETTE["teal"],  ls="--", lw=1.2, label="Stage 2/3: price drifts / cancel")
ax.axvline(60, color=PALETTE["red"],   ls="--", lw=1.2, label="Stage 4: price reverts")
ax.axhline(price_base, color=PALETTE["grey"], ls=":", lw=0.9, label="Pre-spoof mid-price")
ax.fill_between(t_ticks, price_base, price,
                where=(price > price_base), alpha=0.15, color=PALETTE["amber"],
                label="Spoofer profit window")
ax.set_xlabel("Tick number (sub-second)")
ax.set_ylabel("Mid-price")
ax.legend(fontsize=8.5)
ax.set_ylim(price_base - 0.15, price_base + 0.80)

# --- Right panel: order-book depth at each stage ---
ax = axes[1]
panel(ax, "Order-book bid depth at each stage")
ax.axis("off")

stages = ["Before\nspoof", "Spoof\nplaced", "Cancel\n& revert"]
bids_depth = [3.5, 12.0, 3.5]   # schematic depth in arbitrary units
colours_d  = [PALETTE["blue"], PALETTE["amber"], PALETTE["blue"]]
y_pos = [0.75, 0.45, 0.15]
for i, (stage, depth, col) in enumerate(zip(stages, bids_depth, colours_d)):
    bar_width = depth / 14.0
    ax.barh(y_pos[i], bar_width, height=0.14, left=0.35, color=col, alpha=0.75)
    ax.text(0.33, y_pos[i], stage, ha="right", va="center", fontsize=10,
            color=PALETTE["ink"])
    ax.text(0.36 + bar_width, y_pos[i], f"{depth:.0f} units", ha="left",
            va="center", fontsize=9, color=PALETTE["grey"])

ax.set_xlim(0, 1.1)
ax.set_ylim(0, 1)
ax.text(0.35 + 12 / 14 / 2, 0.93, "Large spoof bid\n(never intended to fill)",
        ha="center", va="center", fontsize=8.5, color=PALETTE["amber"],
        fontweight="bold")
ax.annotate("", xy=(0.35 + 12 / 14, 0.88), xytext=(0.35 + 12 / 14 * 0.7, 0.88),
            arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.2))

plt.tight_layout()
save(fig, "16_spoofing_concept.png")
plt.show()

# %% [markdown]
# > **Key takeaway.** A spoofing episode is a four-stage cycle that completes in sub-second to low-second timescales. The whole cycle -- place, drift, cancel, revert -- is invisible in a 1-minute bar, because the bar records only the net OHLCV aggregate. That is why the daily wick-ratio proxy below is a weak signal: it can see only the *size* of a day's range, not the *sequence* within it. Genuine spoofing surveillance needs full L2 order-book message logs with microsecond timestamps.
#
# **The resolution caveat.** Daily, or even 1-minute, OHLCV klines cannot show cancellations. By the time a bar closes, the cancel has already happened and the book depth is restored. Detecting spoofing properly needs tick-level order-book data with individual message timestamps, covered in the `crypto-market-integrity` repo.
#
# What daily data *can* show is a proxy: on days where the high or low is very close to the open but volume is elevated, the book was tested and orders pulled. This is a weak signal with many false positives. It is included here to show the shape of the problem and the data requirements honestly.

# %%
btc["wick_ratio"] = (btc["high"] - btc["low"]) / (btc["close"] - btc["open"]).abs().clip(lower=0.01)
btc["vol_z_spoof"]= btc["vol_z"]   # already computed above
btc["spoof_proxy"]= (btc["wick_ratio"] > 5) & (btc["vol_z_spoof"] > 1.5)

print(f"\nSpoofing proxy alert days: {btc['spoof_proxy'].sum()} "
      f"({btc['spoof_proxy'].mean():.1%} of all days)")
print("Note: daily wick-ratio is a very weak spoof proxy. Tick-level book data")
print("is required for genuine spoofing detection.")

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
gtitle(fig, "Spoofing proxy on daily BTC/USDT  (weak signal; tick data required for real detection)")

ax = axes[0]
ax.plot(btc.index, btc["wick_ratio"].clip(upper=20), color=PALETTE["teal"], lw=0.8, alpha=0.8)
ax.axhline(5, color=PALETTE["red"], ls="--", lw=1.2, label="Threshold (wick_ratio > 5)")
spoof_days = btc.index[btc["spoof_proxy"]]
for d in spoof_days:
    ax.axvline(d, color=PALETTE["amber"], alpha=0.4, lw=0.8)
panel(ax, "Wick ratio (high-low) / |close-open|  -- capped at 20")
ax.set_ylabel("Wick ratio")
ax.legend()

ax = axes[1]
ax.plot(btc.index, btc["vol_z_spoof"], color=PALETTE["blue"], lw=0.8)
ax.axhline(1.5, color=PALETTE["red"], ls="--", lw=1, label="Volume z-score > 1.5")
for d in spoof_days:
    ax.axvline(d, color=PALETTE["amber"], alpha=0.4, lw=0.8)
panel(ax, "Volume z-score (30d rolling)")
ax.set_ylabel("z-score")
ax.legend()

plt.tight_layout()
save(fig, "16_spoofing_proxy.png")
plt.show()

# %% [markdown]
# > **Key takeaway.** Daily klines can raise a question about spoofing; they cannot answer it. The question is: was there a day where the book looked deep enough to attract volume, but price moved less than the volume predicted? Daily data answers "sometimes", but with a high false-positive rate. A genuine spoofing surveillance system needs time-priority order-book snapshots at sub-second resolution.

# %% [markdown]
# ## 9. Composite alert queue and triage discipline
#
# An integrity alert queue gives each alert an evidence score; alerts above a threshold go to a human reviewer; the reviewer makes the call. What we produce here is the score and the queue, not the verdict.

# %%
# Combine the three screen scores into one daily composite for BTC/USDT
# Merge btc_wash and bnb (use btc for wash and pump, both on BTC)

btc_combined = btc.copy()
# Pump score on BTC
btc_combined["log_vol"]   = np.log1p(btc_combined["volume"])
btc_combined["vol_ma30"]  = btc_combined["log_vol"].rolling(30).mean()
btc_combined["vol_std30"] = btc_combined["log_vol"].rolling(30).std()
btc_combined["vol_z2"]    = (btc_combined["log_vol"] - btc_combined["vol_ma30"]) / btc_combined["vol_std30"]
btc_combined["ret"]       = btc_combined["close"].pct_change()
btc_combined["ret_ma30"]  = btc_combined["ret"].rolling(30).mean()
btc_combined["ret_std30"] = btc_combined["ret"].rolling(30).std()
btc_combined["ret_z2"]    = (btc_combined["ret"] - btc_combined["ret_ma30"]) / btc_combined["ret_std30"]
btc_combined["pump_s2"]   = (np.maximum(btc_combined["vol_z2"].fillna(0), 0) *
                              np.maximum(btc_combined["ret_z2"].fillna(0), 0))
btc_combined["dump_s2"]   = (np.maximum(btc_combined["vol_z2"].fillna(0), 0) *
                              np.maximum(-btc_combined["ret_z2"].fillna(0), 0))
btc_combined["pd_s2"]     = np.maximum(btc_combined["pump_s2"], btc_combined["dump_s2"])

# Normalise each score to [0,1]
def _norm(s):
    mn, mx = s.dropna().min(), s.dropna().max()
    return (s - mn) / (mx - mn + 1e-10)

btc_combined["s_wash"]  = _norm(btc["wash_score"])
btc_combined["s_pd"]    = _norm(btc_combined["pd_s2"])
btc_combined["s_spoof"] = _norm(btc["wick_ratio"].clip(upper=20))
# Weighted composite
btc_combined["composite"] = (0.45 * btc_combined["s_wash"] +
                              0.40 * btc_combined["s_pd"]   +
                              0.15 * btc_combined["s_spoof"])

# %% [markdown]
# ### Composite score: equation and weight rationale
#
# The composite alert score is a weighted sum of the three normalised component scores:
#
# $$\text{Composite}_t = w_W \cdot \text{WashScore}_t + w_P \cdot \text{PDScore}_t + w_S \cdot \text{SpoofProxy}_t$$
#
# where:
# - $\text{WashScore}_t \in [0,1]$ is the normalised volume-range dissonance score,
# - $\text{PDScore}_t \in [0,1]$ is the normalised pump-and-dump score,
# - $\text{SpoofProxy}_t \in [0,1]$ is the normalised wick-ratio proxy score,
# - $w_W = 0.45$, $w_P = 0.40$, $w_S = 0.15$ are the component weights, $w_W + w_P + w_S = 1$.
#
# **Why these weights?**
#
# The spoof-proxy weight ($w_S = 0.15$) is deliberately low. The wick-ratio proxy is computed from daily OHLCV and has a very high false-positive rate: any day where price gaps at the open and recovers produces a large wick with no spoofing at all. At daily resolution, the spoofing signal is mostly noise. A small weight means it can only tip borderline cases, not drive alerts on its own.
#
# Wash trading ($w_W = 0.45$) and pump-and-dump ($w_P = 0.40$) are weighted roughly equally because both are well-evidenced on daily data and both have behavioural rationales (volume-range decoupling for wash; volume-return co-movement for P&D). Wash trading gets the slightly higher weight because the dissonance signal is more stable over time: it does not require a directional return component.
#
# **Sensitivity analysis.** To check the alert count is not fragile to the exact weight choice, the code below perturbs each weight by +/-10% and reports how the count changes.

# %%
def _composite_alert_count(w_wash, w_pd, w_spoof, thresh=0.60, df=None):
    if df is None:
        df = btc_combined
    c = w_wash * df["s_wash"] + w_pd * df["s_pd"] + w_spoof * df["s_spoof"]
    return int((c >= thresh).sum())

base_count = _composite_alert_count(0.45, 0.40, 0.15)
sensitivity_rows = []
for label, dw_w, dw_p, dw_s in [
    ("Base (0.45 / 0.40 / 0.15)",      0.00,  0.00,  0.00),
    ("Wash +10%  (0.55 / 0.30 / 0.15)", +0.10, -0.10,  0.00),
    ("Wash -10%  (0.35 / 0.50 / 0.15)", -0.10, +0.10,  0.00),
    ("P&D +10%   (0.45 / 0.50 / 0.05)",  0.00, +0.10, -0.10),
    ("Spoof +10% (0.35 / 0.40 / 0.25)", -0.10,  0.00, +0.10),
    ("Spoof -10% (0.55 / 0.40 / 0.05)", +0.10,  0.00, -0.10),
]:
    cnt = _composite_alert_count(0.45 + dw_w, 0.40 + dw_p, 0.15 + dw_s)
    sensitivity_rows.append(dict(weights=label, alert_days=cnt,
                                 delta=cnt - base_count))
sens_df = pd.DataFrame(sensitivity_rows)
print("Weight sensitivity: how alert count changes with +/-10% weight perturbations")
print(sens_df.to_string(index=False))

# Weight sensitivity chart
fig, ax = plt.subplots(figsize=(10, 4))
titled(ax, "Composite score weight sensitivity  (alert count at threshold 0.60)")
colours_s = [PALETTE["blue"] if r["delta"] == 0 else
             (PALETTE["red"] if r["delta"] > 0 else PALETTE["teal"])
             for _, r in sens_df.iterrows()]
ax.barh(sens_df["weights"], sens_df["alert_days"], color=colours_s, alpha=0.8)
ax.axvline(base_count, color=PALETTE["amber"], ls="--", lw=1.5,
           label=f"Base count = {base_count}")
ax.set_xlabel("Alert days")
ax.legend()
plt.tight_layout()
save(fig, "16_weight_sensitivity.png")
plt.show()

# %% [markdown]
# > **Key takeaway.** If the alert count changes by fewer than 2-3 days when any single weight shifts by 10%, the composite is robust to the exact weight choice. A fragile composite -- one where a single +/-10% weight shift produces a delta larger than the base count itself -- signals that the weights are over-fitted to the test window, and the threshold should be widened or the component scores re-calibrated. (A base count of zero is itself informative: BTC/USDT in the 2023-2024 window clears all three screens cleanly at these weights.)

# %%
ALERT_THRESH = 0.60
alerts = btc_combined[btc_combined["composite"] >= ALERT_THRESH].copy()
print(f"Alert days at threshold {ALERT_THRESH}: {len(alerts)} "
      f"({len(alerts)/len(btc_combined):.1%} of all days)")
print("\nTop alert days:")
top = (alerts[["close","volume","s_wash","s_pd","s_spoof","composite"]]
       .nlargest(8, "composite"))
print(top.round(3).to_string())

# %% [markdown]
# ### 9.0 Why a clean BTC screen is the expected result
#
# The code above ran the composite alert queue on real BTC/USDT Binance daily data and found **zero alert days at the 0.60 threshold** (0.0% of all days in the sample). That is not a failure of the methodology. It is the expected outcome for the most heavily surveilled asset in crypto markets.
#
# **The 0.60 threshold is intentionally conservative.** It is set so a day fires only when all three component scores are elevated at once: wash-trade dissonance, pump-and-dump momentum, and the wick-ratio spoofing proxy. On BTC/USDT -- a pair traded on dozens of regulated or semi-regulated venues, scrutinised by Coinbase Compliance, Binance Risk, the CFTC, and multiple academic surveillance teams -- the conditions that push all three scores above their contribution levels at the same moment are extremely rare at daily resolution. The threshold is not wrong; it is doing its job.
#
# **What the zero-alert result tells an analyst.** A clean BTC screen is informative in itself: it sets a baseline for what an honest, deeply liquid market looks like under this scoring framework. Days that score 0.40--0.59 on BTC would be worth investigating on a smaller venue; the same day on BTC is background noise.
#
# **Apply the same notebook to a lower-cap or opaque-venue pair and alerts will appear.** The analyst workflow described in the sensitivity table (section 8) transfers directly: match alert days against news, cross-check open interest on perpetuals, and compare volume across venues.

# %% [markdown]
# ### 9.1 Alert queue visualisation

# %%
fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
gtitle(fig, "Composite integrity alert queue  (BTC/USDT daily  |  real Binance data)")

ax = axes[0]
ax.plot(btc_combined.index, btc_combined["close"], color=PALETTE["blue"], lw=0.9)
alert_days = btc_combined.index[btc_combined["composite"] >= ALERT_THRESH]
for d in alert_days:
    ax.axvline(d, color=PALETTE["red"], alpha=0.3, lw=0.8)
panel(ax, "BTC/USDT close price  (red lines = alert days)")
ax.set_ylabel("USDT")

ax = axes[1]
ax.fill_between(btc_combined.index, btc_combined["s_wash"], alpha=0.5,
                color=PALETTE["teal"],  label="Wash score")
ax.fill_between(btc_combined.index, btc_combined["s_pd"], alpha=0.5,
                color=PALETTE["amber"], label="P&D score")
ax.fill_between(btc_combined.index, btc_combined["s_spoof"], alpha=0.35,
                color=PALETTE["grey"],  label="Spoof proxy")
panel(ax, "Component scores  (0=clean, 1=suspicious)")
ax.set_ylabel("Score")
ax.legend()

ax = axes[2]
ax.fill_between(btc_combined.index, btc_combined["composite"], alpha=0.6,
                color=PALETTE["red"])
ax.axhline(ALERT_THRESH, color=PALETTE["ink"], ls="--", lw=1.2,
           label=f"Alert threshold ({ALERT_THRESH})")
panel(ax, "Composite alert score")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.legend()

plt.tight_layout()
save(fig, "16_composite_alert_queue.png")
plt.show()

# %% [markdown]
# > **What to look for.** On BTC/USDT, a heavily surveilled market, expect few alert days, and those that fire should align with known news events (major price moves on ETF approval days, macro shocks) rather than suspicious patterns. A market that triggers many alert days without news explanation is a much stronger candidate for deeper investigation. The composite score is most useful as a *prioritisation tool*, not a binary verdict.

# %% [markdown]
# ## 10. Putting it all together: the analyst's view
#
# **The three detection layers are complementary, not redundant: each catches a class of Sybil the others miss.** Heuristics flag the obvious fast bots. Clustering finds wallets similar to the flagged ones but below threshold. The funding graph exposes the organiser even when individual wallets look clean. The chart below shows all four layers side by side, as an analyst would see them when writing a report.

# %%
# --- Compute K-means and DBSCAN precision/recall on the synthetic labelled data ---
#
# K-means does not produce a binary prediction directly.  We treat each cluster as
# a binary predictor: does predicting "Sybil = 1" for every wallet in this cluster
# (and 0 for all others) produce a useful precision/recall?  We report the cluster
# with the highest Sybil enrichment (the "suspicious cluster"), which is the one
# an analyst would escalate.

y_true_all = wallets["is_sybil"].values

# Identify the most Sybil-enriched K-means cluster
sybil_rate_per_cluster = (wallets.groupby("kmeans_cluster")["is_sybil"].mean())
suspicious_cluster = int(sybil_rate_per_cluster.idxmax())
km_pred = (wallets["kmeans_cluster"] == suspicious_cluster).astype(int).values
km_p = precision_score(y_true_all, km_pred, zero_division=0)
km_r = recall_score(y_true_all, km_pred, zero_division=0)
km_f1_val = f1_score(y_true_all, km_pred, zero_division=0)
print(f"K-means suspicious cluster C{suspicious_cluster}  "
      f"(Sybil rate {sybil_rate_per_cluster[suspicious_cluster]:.1%}):")
print(f"  Precision={km_p:.3f}  Recall={km_r:.3f}  F1={km_f1_val:.3f}")
print(f"  Wallets in cluster: {km_pred.sum()}  "
      f"True Sybils captured: {int((km_pred & y_true_all).sum())}")

# DBSCAN noise label: -1 = isolated (unusual); treat as a positive Sybil prediction
db_pred = (wallets["dbscan_cluster"] == -1).astype(int).values
db_p = precision_score(y_true_all, db_pred, zero_division=0)
db_r = recall_score(y_true_all, db_pred, zero_division=0)
db_f1_val = f1_score(y_true_all, db_pred, zero_division=0)
print(f"\nDBSCAN noise label (isolated wallets):")
print(f"  Precision={db_p:.3f}  Recall={db_r:.3f}  F1={db_f1_val:.3f}")
print(f"  Noise wallets: {db_pred.sum()}  "
      f"True Sybils in noise: {int((db_pred & y_true_all).sum())}")

# Summary table
approaches = pd.DataFrame([
    dict(approach="Heuristic: machine gap",        type="Sybil",  precision=lz_results.loc[0,"precision"], recall=lz_results.loc[0,"recall"],  f1=lz_results.loc[0,"f1"]),
    dict(approach="Heuristic: burst rate",          type="Sybil",  precision=lz_results.loc[1,"precision"], recall=lz_results.loc[1,"recall"],  f1=lz_results.loc[1,"f1"]),
    dict(approach="Heuristic: narrow+low",          type="Sybil",  precision=lz_results.loc[2,"precision"], recall=lz_results.loc[2,"recall"],  f1=lz_results.loc[2,"f1"]),
    dict(approach="Heuristic: any one",             type="Sybil",  precision=lz_results.loc[3,"precision"], recall=lz_results.loc[3,"recall"],  f1=lz_results.loc[3,"f1"]),
    dict(approach="Heuristic: combination (two)",   type="Sybil",  precision=lz_results.loc[4,"precision"], recall=lz_results.loc[4,"recall"],  f1=lz_results.loc[4,"f1"]),
    dict(approach=f"K-means (C{suspicious_cluster} suspicious cluster)", type="Sybil",
         precision=round(km_p, 3), recall=round(km_r, 3), f1=round(km_f1_val, 3)),
    dict(approach="DBSCAN (noise label as positive)", type="Sybil",
         precision=round(db_p, 3), recall=round(db_r, 3), f1=round(db_f1_val, 3)),
    dict(approach="Wash-trade dissonance",          type="Market", precision=float("nan"),                  recall=float("nan"),                 f1=float("nan")),
    dict(approach="Pump-and-dump z-score",          type="Market", precision=float("nan"),                  recall=float("nan"),                 f1=float("nan")),
    dict(approach="Wick-ratio spoof proxy",         type="Market", precision=float("nan"),                  recall=float("nan"),                 f1=float("nan")),
])
print("\nApproach summary (NaN = no labelled ground truth on real data):")
print(approaches.to_string(index=False))

# %% [markdown]
# ### What the clustering precision/recall tells us
#
# **K-means.** The suspicious cluster (the one with the highest Sybil enrichment) is most useful as a *coverage extension*, not a replacement for heuristics. Its recall measures how many true Sybils land in that cluster; its precision measures how many wallets in the cluster are actually Sybil. Because K-means forces every wallet into a cluster regardless of how Sybil-like it is, the suspicious cluster usually holds a mix of true Sybils and borderline honest wallets, so its precision can be lower than the combination-flag heuristic on real heterogeneous data. On this clean two-class synthetic dataset the Sybil wallets are numerous and internally similar, so they form their own dense cluster and K-means achieves perfect precision and recall. In production, where the Sybil class is not uniformly machine-speed, the suspicious cluster absorbs some borderline honest wallets and precision falls. The value of K-means is in catching Sybils that failed the heuristic thresholds but landed near the Sybil centroid in feature space.
#
# **DBSCAN noise points.** The DBSCAN noise label (-1) flags wallets isolated from every dense cluster: unusual in every feature dimension at once. DBSCAN noise captures very few Sybils here because 200 wallets with uniform tooling form their own dense cluster rather than scattered outliers. DBSCAN isolation works best when abusers are few and heterogeneous; when they operate at industrial scale with uniform tooling they cluster together, and K-means is the better detector. Any residual noise wallets are likely genuine edge-case honest wallets -- unusual, but not Sybil.
#
# **Key takeaway.** Clustering adds value at the margins. It catches Sybils that are extreme enough to be isolated (DBSCAN noise) or similar enough to form their own cluster (K-means suspicious cluster), but not extreme enough to trip all three heuristic thresholds. In production, the three layers -- heuristics, clustering, funding graph -- are combined into a single ranked score, not run independently.

# %%
# Final four-panel summary chart
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
gtitle(fig, "Module 16 summary: integrity screening results")

# Panel 1: Sybil heuristic P/R/F1
ax = axes[0, 0]
flags_p = ["flag_gap", "flag_burst", "flag_narrow", "flag_any", "flag_combo"]
nice_p  = ["Gap", "Burst", "Narrow", "Any", "Combo"]
pr = lz_results.set_index("heuristic").loc[flags_p, "precision"].values
rc = lz_results.set_index("heuristic").loc[flags_p, "recall"].values
f1 = lz_results.set_index("heuristic").loc[flags_p, "f1"].values
x  = np.arange(len(flags_p)); w = 0.26
ax.bar(x - w, pr, w, label="Precision", color=PALETTE["blue"])
ax.bar(x,     rc, w, label="Recall",    color=PALETTE["amber"])
ax.bar(x + w, f1, w, label="F1",        color=PALETTE["teal"])
ax.set_xticks(x); ax.set_xticklabels(nice_p)
ax.set_ylim(0, 1.05)
ax.axhline(0.5, color=PALETTE["grey"], lw=0.7, ls="--")
panel(ax, "Sybil heuristics  (P / R / F1)")
ax.legend(fontsize=8)

# Panel 2: Feature distributions -- synthetic Sybil vs honest
ax = axes[0, 1]
honest_gaps  = np.log1p(wallets[wallets.is_sybil == 0]["min_gap_s"])
sybil_gaps   = np.log1p(wallets[wallets.is_sybil == 1]["min_gap_s"])
ax.hist(honest_gaps, bins=25, alpha=0.55, color=PALETTE["blue"],  label="Honest", density=True)
ax.hist(sybil_gaps,  bins=25, alpha=0.55, color=PALETTE["red"],   label="Sybil",  density=True)
ax.axvline(np.log1p(10), color=PALETTE["amber"], ls="--", lw=1.5, label="10s threshold")
panel(ax, "Min inter-tx gap distribution")
ax.set_xlabel("log(1 + min gap, s)")
ax.set_ylabel("Density")
ax.legend(fontsize=8)

# Panel 3: K-means cluster Sybil enrichment
ax = axes[1, 0]
cluster_sybil["sybil_rate"].plot(kind="bar", ax=ax, color=PALETTE["red"], rot=0)
ax.axhline(wallets["is_sybil"].mean(), ls="--", color=PALETTE["grey"], lw=1,
           label=f"Overall {wallets['is_sybil'].mean():.1%}")
panel(ax, "Sybil rate per K-means cluster")
ax.set_xlabel("Cluster")
ax.set_ylabel("Fraction")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8)

# Panel 4: Composite market-abuse alert score over time
ax = axes[1, 1]
ax.fill_between(btc_combined.index, btc_combined["composite"],
                alpha=0.55, color=PALETTE["amber"])
ax.axhline(ALERT_THRESH, color=PALETTE["red"], ls="--", lw=1.2,
           label=f"Alert {ALERT_THRESH}")
panel(ax, "Composite CEX alert score  (BTC/USDT)")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8)

plt.tight_layout()
save(fig, "16_summary_panel.png")
plt.show()

# %% [markdown]
# > **Key takeaway.** A complete integrity workflow combines heuristics (fast, auditable, principled thresholds), clustering (a second opinion without pre-specifying the answer), funding-graph analysis (following the money), and market-level screens (volume-range dissonance, z-score bursts). Each layer has a stated precision and recall where ground truth is available, and an honest data-requirements caveat where it is not. The output is a ranked candidate list, not a verdict.

# %% [markdown]
# ## 11. Reporting discipline: the language of a flagged-wallet list
#
# Every integrity analysis ends with the same structural problem: the finding must be useful without being unfair. The practitioner norms are:
#
# **Describe the method, not the person.** "Wallet 0x1234 was flagged by the machine-speed-gap heuristic (minimum inter-transaction gap: 1.3 seconds, threshold: 10 seconds)" is precise, falsifiable and defensible. "Wallet 0x1234 is a Sybil" is not. The first can be verified by anyone with the transaction history; the second requires a legal standard of proof the analyst does not hold.
#
# **Name the failure modes.** Every method has false positives. A legitimate automated market-maker has sub-second transaction gaps. A legitimate power user hits the burst threshold on airdrop day. Naming these failure modes in the report protects both the analyst and innocent parties: "The machine-speed-gap heuristic has a known false-positive class: automated market-makers and other on-chain bots. Wallets flagged by this heuristic alone should be cross-checked against known AMM contract-interaction patterns before escalation."
#
# **State what you did not measure.** If the analysis covers one chain and one bridge, say so. If the label list only covers wallets that interacted with the LayerZero contract before a certain date, say so. Scope limitations are not weaknesses to hide; they are constraints the reader needs to interpret the results.
#
# **Separate the deliverables.** The flagged-wallet list is one deliverable. The methodology document is a second. A regulator or legal team will want both. The methodology document is more durable: the list ages, the method does not.

# %%
# Produce a mock findings table for the synthetic Sybil dataset
flagged = wallets_h[wallets_h["flag_combo"] == 1].copy()
flagged["flags_fired"] = (
    flagged["flag_gap"].astype(str) + "/" +
    flagged["flag_burst"].astype(str) + "/" +
    flagged["flag_narrow"].astype(str)
)
flagged["priority"] = (flagged["flag_gap"] + flagged["flag_burst"] + flagged["flag_narrow"])

# Show the top 10 by priority
top_flagged = flagged.nlargest(10, "priority")[
    ["min_gap_s", "max_tx_per_hour", "active_days", "n_contracts",
     "flags_fired", "priority", "is_sybil"]]
print("Mock candidate list (top 10 by evidence strength):")
print(top_flagged.round(2).to_string())
print(f"\nTotal flagged: {len(flagged)} wallets")
print(f"True Sybil among flagged: {flagged['is_sybil'].sum()} "
      f"({flagged['is_sybil'].mean():.1%} precision)")
print(f"True Sybil NOT flagged: {(wallets_h['is_sybil'] & (1 - wallets_h['flag_combo'])).sum()} "
      f"(false negatives)")

# %% [markdown]
# ## Further reading and resources
#
# **On Sybil detection and airdrop integrity**
#
# * LayerZero Labs, "LayerZero Sybil Elimination Program" (2023). Public methodology document and eliminated-address list on GitHub: `https://github.com/LayerZero-Labs/sybil-report`. The most accessible published example of a protocol-level Sybil review at scale.
#
# * Park, S. et al., "Unmasking the Blockchain Sybil: Understanding Sybil Attack Behaviors in NFT Marketplaces", IEEE Transactions on Network and Service Management, 2023. DOI: 10.1109/TNSM.2023.3238843.
#
# * Douceur, J.R., "The Sybil Attack", Peer-to-Peer Systems, IPTPS 2002, Lecture Notes in Computer Science vol. 2429. The original naming paper.
#
# **On market manipulation and surveillance**
#
# * Dhawan, A. and Putninsh, T.J., "A New Wolf in Town? Pump-and-dump Manipulation in Cryptocurrency Markets", Review of Finance, 2023. DOI: 10.1093/rof/rfac051.
#
# * Comerton-Forde, C. and Putnins, T.J., "Stock Price Manipulation: Prevalence and Determinants", Review of Finance, 2015. DOI: 10.1093/rof/rfu023.
#
# * Li, T., Shin, D. and Wang, B., "Cryptocurrency Pump-and-Dump Schemes", SSRN Working Paper 3267041, 2019.
#
# * Vigna, P. and Casey, M.J., "The Age of Cryptocurrency", St Martin's Press, 2015. Chapter 11 covers market manipulation in early crypto markets.
#
# **On wash trading**
#
# * Wash Trading in NFT Markets, Chainalysis Crypto Crime Report 2022. Publicly available at `https://go.chainalysis.com/crypto-crime-report.html`.
#
# * Victor, F. and Weintraud, A.K., "Detecting and Quantifying Wash Trading on Decentralised Cryptocurrency Exchanges", WWW '21, 2021. arXiv:2102.07001.
#
# **Regulatory and legal context**
#
# * US Commodity Exchange Act, Section 4c(a)(1): statutory definition of wash trading for regulated futures and commodity markets.
#
# * MAR (EU Market Abuse Regulation 596/2014), Article 12: definition of market manipulation including spoofing. Applies to crypto assets under MiCA from 2024.
#
# * SEC Release 34-90564 (2021): enforcement action summary useful for understanding what wash-trading evidence a regulator considers sufficient.
#
# **Cluster analysis references (applied here)**
#
# * Ester, M. et al., "A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise" (DBSCAN), KDD 1996. The original DBSCAN paper.
#
# * Rousseeuw, P.J., "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis", Journal of Computational and Applied Mathematics 20, 1987. DOI: 10.1016/0377-0427(87)90125-7.
#
# **The companion portfolio repo**
#
# * `crypto-market-integrity` (this handbook's author): tick-level wash-trade and spoofing screens on real Binance order-book data, graded injection study with precision-recall curves. The production-depth version of the screens introduced in Section 8 of this module.
#
# *Links checked June 2026. DOIs are permanent; GitHub URLs and Chainalysis report links may move but the content remains findable by title and author.*
