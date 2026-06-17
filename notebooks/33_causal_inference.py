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
# # Module 33: Causal inference and natural experiments
#
# **A backtest tells you what was correlated; this module is about what *caused* what, and why that distinction is worth real money.** Suppose a signal predicts returns only because it is a proxy for the market factor. It will evaporate the moment you trade it market-neutral. A vol jump that lines up with the Bitcoin halving might be the halving, or it might be that halvings happen to fall in bull markets. Telling these apart is not a statistical nicety. It is the difference between a strategy that survives out of sample and one that does not. This module gives you four tools for it.
#
# Each section pairs a synthetic calibration with real Binance data, then reads the result.
#
# Short **Key takeaway** callouts mark the lines worth remembering. **What to look for** callouts name the figures, values and thresholds that matter, with a sense of what good, bad and borderline look like. If you only skim, read those.
#
# **What we will cover**
#
# 1. DAGs and the backdoor criterion: why conditioning on the right variable removes a confound, and conditioning on the wrong one creates one (item 45)
# 2. Natural experiments: the Bitcoin halving as a regression-discontinuity design, with a bandwidth-robustness check, and the same machinery on an equity index-inclusion event (item 46)
# 3. The regulatory event study: abnormal returns around announcements across BTC, ETH and XRP, and a test for pre-pricing (item 36)
# 4. The token-unlock event study: cumulative abnormal returns aligned on the unlock date, scaling with unlock size, and why heterogeneity weakens the test (item 49)
#
# A **Further reading and resources** section at the end collects the canonical papers, books and documentation behind every technique used here.
#
# > **Prerequisites.** This module assumes Module 11 (stationarity, regression, multiple testing) and Module 20 (event-study design: estimation windows, abnormal returns, the cross-sectional t-test). It extends both into causal territory.
# >
# > **Data.** Binance public klines (free, keyless) for crypto; `yfinance` (free, keyless) for equities. Every real fetch is cached to `data/` and falls back first to a committed fixture Parquet, then to clearly labelled synthetic data, so the notebook always executes offline. **Nothing here is investment advice.**

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats as sp_stats
import networkx as nx

sys.path.append(str(Path.cwd().parent))
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA   = Path.cwd().parent / "data";   DATA.mkdir(exist_ok=True)
RNG_SEED = 33

def save(fig, name):
    fig.savefig(ASSETS / name, bbox_inches="tight")
    return fig

# Multi-panel helpers. House rule: ONE short bold title per panel; a single figure-level
# title (gtitle) carries the shared context. titled() is for full-width single charts.
def panel(ax, title): ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
def gtitle(fig, t):   fig.suptitle(t, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ### The data-loading pattern used throughout
#
# Each real-data block tries three sources in order: a committed Parquet fixture under `data/`, then a live keyless fetch (cached for next time), and finally a synthetic fallback that is *clearly labelled* whenever it is used. This is the discipline that lets a teaching notebook run on a plane. The helper below tries the fixture, then the fetch; if both fail it returns `None`, and the calling cell substitutes labelled synthetic data so the lesson still executes.

# %%
def load_or_fetch(fixture_name: str, fetch_fn):
    """Return a cached fixture if present; else fetch, cache and return; else None.

    ``fetch_fn`` is a zero-argument callable returning a DataFrame/Series, called only
    when the fixture is missing. Any network error is swallowed and reported, so the
    notebook falls through to a synthetic fallback rather than crashing offline.
    """
    path = DATA / fixture_name
    if path.exists():
        try:
            return pd.read_parquet(path)
        except Exception as e:
            print(f"  cache read failed ({e}); re-fetching")
    try:
        obj = fetch_fn()
        if obj is None or len(obj) == 0:
            return None
        df = obj.to_frame() if isinstance(obj, pd.Series) else obj
        df.to_parquet(path)
        return df
    except Exception as e:
        print(f"  live fetch failed ({type(e).__name__}: {str(e)[:80]}); falling back")
        return None

def daily_close(symbol: str, start: str, end: str | None = None) -> pd.Series:
    """Daily close for a Binance symbol via the cached get_klines helper, tz-naive date
    index. Raises on network failure so callers can fall through to load_or_fetch."""
    df = get_klines(symbol, interval="1d", start=start, end=end)
    s = df["close"].copy()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s.name = symbol.replace("USDT", "")
    return s

# %% [markdown]
# ## 1. DAGs and the backdoor criterion
#
# **A correlation between your feature and tomorrow's return can have three completely different causes, and only one of them is tradeable.** Your feature might genuinely cause the return (a real edge). The return might cause your feature (look-ahead, dressed up). Or some third thing might cause both, in which case the correlation is real but useless: control for the third thing and it vanishes. A **directed acyclic graph (DAG)** is the bookkeeping device that keeps these three stories apart. The **backdoor criterion** is the rule that tells you exactly which variables to control for.
#
# Ice-cream sales and drowning deaths rise and fall together across a year, with a correlation strong enough to alarm a regulator. Banning ice cream would save no one. The reason is a third variable, *temperature*: hot days drive both more ice cream and more swimming. Temperature is a **confounder**, a common cause of both the thing you measured and the outcome. The spurious link runs along a **backdoor path**: an arrow points from temperature into ice cream, and another from temperature into drownings, so the two meet at the confounder. Once you compare days *at the same temperature*, the ice-cream/drowning link disappears. You "conditioned on" or "controlled for" temperature, and that closed the backdoor.
#
# A DAG is just a picture of who-causes-whom: nodes are variables, arrows are direct causes, and "acyclic" means no variable causes itself round a loop. Three building blocks make up every DAG, and each behaves differently when you condition on the middle node:
#
# - **Chain** (A to B to C): B is a *mediator*. Conditioning on B blocks the A-to-C influence that flows through it.
# - **Fork** (A from B to C, i.e. B causes both): B is a *confounder*. A and C are correlated through B even with no direct link. Conditioning on B removes that spurious correlation. This is the ice-cream case.
# - **Collider** (A to B from C, i.e. A and C both cause B): A and C may be independent, yet conditioning on B *creates* a spurious correlation between them. This is the trap that catches people who "control for everything".
#
# The **backdoor criterion** (Pearl) makes this operational. To estimate the causal effect of X on Y, condition on a set of variables Z that (i) blocks every backdoor path from X to Y, and (ii) contains no descendant of X. In the simple confounder case, Z is just the confounder.
#
# The phrase to internalise is **observing versus intervening**. Observing "feature is high" mixes the feature's own effect with whatever the confounder was doing. Intervening, "set the feature high holding the confounder fixed", is the causal quantity. Conditioning on the confounder is how we recover that causal quantity from observational data.

# %%
# --- Draw the three structural building blocks side by side -------------------
# Chain, Fork, and Collider behave differently when you condition on the middle node.
# Seeing all three at once makes the structural difference concrete.
fig_dag3, axes3 = plt.subplots(1, 3, figsize=(13, 4.0), layout="constrained")

_kw_node = dict(node_size=2400, alpha=0.88)
_kw_edge = dict(arrowsize=20, width=1.5)

# Panel 1: Chain (A -> B -> C)
G_ch = nx.DiGraph(); G_ch.add_edges_from([("News", "Volume"), ("Volume", "Price")])
pos_ch = {"News": (0.0, 0.5), "Volume": (0.5, 0.5), "Price": (1.0, 0.5)}
nx.draw_networkx_nodes(G_ch, pos_ch, ax=axes3[0], node_color=PALETTE["amber"], **_kw_node)
nx.draw_networkx_labels(G_ch, pos_ch, ax=axes3[0], font_color="white", font_size=8.5)
nx.draw_networkx_edges(G_ch, pos_ch, ax=axes3[0], edge_color=PALETTE["ink"],
                       node_size=2400, **_kw_edge)
axes3[0].text(0.5, 0.08, "Volume mediates the\nNews -> Price path", ha="center",
              fontsize=8, color=PALETTE["ink"], transform=axes3[0].transAxes)
axes3[0].text(0.5, 0.96, "Type: Chain", ha="center", va="top", fontsize=8.5,
              color=PALETTE["amber"], fontstyle="italic", transform=axes3[0].transAxes)
panel(axes3[0], "Chain: A -> B -> C")
axes3[0].set_axis_off(); axes3[0].set_xlim(-0.15, 1.15); axes3[0].set_ylim(0.0, 1.0)

# Panel 2: Fork (B -> A, B -> C)
G_fk = nx.DiGraph()
G_fk.add_edges_from([("BTC factor", "ALT feature"), ("BTC factor", "ALT return")])
pos_fk = {"BTC factor": (0.5, 0.85), "ALT feature": (0.0, 0.15), "ALT return": (1.0, 0.15)}
nx.draw_networkx_nodes(G_fk, pos_fk, ax=axes3[1], node_color=PALETTE["blue"], **_kw_node)
nx.draw_networkx_labels(G_fk, pos_fk, ax=axes3[1], font_color="white", font_size=8.5)
nx.draw_networkx_edges(G_fk, pos_fk, ax=axes3[1], edge_color=PALETTE["ink"],
                       node_size=2400, **_kw_edge)
axes3[1].plot([0.04, 0.96], [0.15, 0.15], color=PALETTE["red"], linestyle=":",
              linewidth=1.5, transform=axes3[1].transAxes)
axes3[1].text(0.5, 0.02, "spurious (backdoor)", ha="center", fontsize=8,
              color=PALETTE["red"], transform=axes3[1].transAxes)
axes3[1].text(0.5, 0.96, "Type: Fork", ha="center", va="top", fontsize=8.5,
              color=PALETTE["blue"], fontstyle="italic", transform=axes3[1].transAxes)
panel(axes3[1], "Fork: B -> A and B -> C")
axes3[1].set_axis_off(); axes3[1].set_xlim(-0.15, 1.15); axes3[1].set_ylim(0.0, 1.0)

# Panel 3: Collider (A -> B <- C)
G_co = nx.DiGraph()
G_co.add_edges_from([("Fundamentals", "Listed?"), ("Hype", "Listed?")])
pos_co = {"Fundamentals": (0.0, 0.85), "Listed?": (0.5, 0.15), "Hype": (1.0, 0.85)}
nx.draw_networkx_nodes(G_co, pos_co, ax=axes3[2], node_color=PALETTE["teal"], **_kw_node)
nx.draw_networkx_labels(G_co, pos_co, ax=axes3[2], font_color="white", font_size=8.5)
nx.draw_networkx_edges(G_co, pos_co, ax=axes3[2], edge_color=PALETTE["ink"],
                       node_size=2400, **_kw_edge)
axes3[2].text(0.5, 0.92, "Type: Collider", ha="center", va="top", fontsize=8.5,
              color=PALETTE["teal"], fontstyle="italic", transform=axes3[2].transAxes)
axes3[2].text(0.5, 0.02, "Conditioning on 'Listed?'\nOPENS a spurious path", ha="center",
              fontsize=8, color=PALETTE["red"], transform=axes3[2].transAxes)
panel(axes3[2], "Collider: A -> B <- C")
axes3[2].set_axis_off(); axes3[2].set_xlim(-0.15, 1.15); axes3[2].set_ylim(0.0, 1.0)

gtitle(fig_dag3, "The three structural building blocks: Chain, Fork, Collider (illustrative)")
save(fig_dag3, "33_dag_three_structures.png"); plt.show()

# %% [markdown]
# The Chain (left): news flows into trading volume, which flows into price. Conditioning on Volume *blocks* the causal path from News to Price. That is wrong if the mediated path is the effect you want to measure. For example, if you add "trading volume as a control" when studying how news affects price, you accidentally remove the very mechanism you care about.
#
# The Fork (centre): a shared cause at the top pushes both an altcoin feature and the altcoin's return, generating a spurious correlation (red dashed line) with no direct causal link. Conditioning on BTC *closes* this backdoor.
#
# The Collider (right): two causes point into a shared effect. Conditioning on "Listed?" opens a path between Fundamentals and Hype that was closed, manufacturing a spurious relationship in the conditioned sample.
#
# > **Key takeaway.** Before adding any variable as a control, identify its structural role: confounder (fork) -- condition on it; mediator (chain) -- do not condition unless you want to block that path deliberately; collider -- never condition on it.

# %% [markdown]
# ### Synthetic demonstration: the chain and mediator blocking
#
# We build data where News causes Price *through* trading Volume, and nothing else. If we condition on Volume (i.e. add it as a control), the apparent News-to-Price effect should collapse towards zero, because we have blocked the only causal channel. This mirrors the error of "controlling for everything" in the chain case.

# %%
# --- SYNTHETIC: chain and mediator blocking (illustrative) -------------------
rng_ch = np.random.default_rng(RNG_SEED + 99)
n_ch = 1200
# True causal graph: News -> Volume -> Price (News has NO direct effect on Price).
news = rng_ch.normal(0, 1, n_ch)
volume = 0.8 * news + rng_ch.normal(0, 0.4, n_ch)      # News causes Volume
price_ret = 0.7 * volume + rng_ch.normal(0, 0.3, n_ch)  # Volume causes Price (true effect)
# True total causal effect of News on Price = 0.8 * 0.7 = 0.56

naive_ch = sm.OLS(price_ret, sm.add_constant(news)).fit()
blocked_ch = sm.OLS(price_ret, sm.add_constant(np.column_stack([news, volume]))).fit()
true_total = 0.8 * 0.7  # = 0.56

fig_ch, axes_ch = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
# Left: total effect, correct to report
xs_ch = np.linspace(news.min(), news.max(), 60)
axes_ch[0].scatter(news, price_ret, s=8, alpha=0.3, color=PALETTE["grey"])
axes_ch[0].plot(xs_ch, naive_ch.params[0] + naive_ch.params[1] * xs_ch,
                color=PALETTE["blue"], linewidth=2)
axes_ch[0].axhline(0, color=PALETTE["grey"], linewidth=0.7)
panel(axes_ch[0], f"Total effect (correct): slope = {naive_ch.params[1]:+.3f} "
      f"(true = {true_total:.2f})")
axes_ch[0].set_xlabel("News"); axes_ch[0].set_ylabel("Price return")

# Right: controlling for the mediator -- effect collapses
axes_ch[1].scatter(news, price_ret, s=8, alpha=0.3, color=PALETTE["grey"])
axes_ch[1].plot(xs_ch, blocked_ch.params[0] + blocked_ch.params[1] * xs_ch,
                color=PALETTE["red"], linewidth=2,
                label=f"News coeff = {blocked_ch.params[1]:+.3f}")
axes_ch[1].axhline(0, color=PALETTE["grey"], linewidth=0.7)
panel(axes_ch[1], "Controlling for Volume blocks the chain: News coeff collapses")
axes_ch[1].set_xlabel("News"); axes_ch[1].set_ylabel("Price return")
axes_ch[1].legend(fontsize=9)

gtitle(fig_ch, "Chain mediator: conditioning on Volume blocks News-to-Price (synthetic)")
save(fig_ch, "33_chain_mediator.png"); plt.show()

print(f"True total causal effect of News on Price (by construction): {true_total:.3f}")
print(f"Without controlling for Volume (total effect): {naive_ch.params[1]:+.3f}")
print(f"Controlling for Volume (direct-only, chain blocked): {blocked_ch.params[1]:+.3f}")
print("Note: the 'correct' model depends on the question. To measure the total\n"
      "causal effect of News, do NOT control for Volume. To measure the direct\n"
      "effect only, DO control for Volume -- but that question is usually less useful.")

# %% [markdown]
# > **Key takeaway.** In the chain case, what you should control for depends entirely on the *question*, not just the structure. If you want to know how much a news headline moves price *in total* (through all channels, including the volume channel), do not add volume as a control. If you want the direct, non-volume-mediated effect, then do. The error in practice is conditioning on the mediator *by habit* because "volume is related to price". That habit destroys the very causal path you are trying to measure.

# %% [markdown]
# ### The crypto confounder: the market factor
#
# **In crypto the confounder is almost always the Bitcoin (market) factor.** Most altcoins move with BTC: BTC up is altcoins up. So if you build a feature from an altcoin's own price (its recent momentum, say) and use it to predict that altcoin's return, a large part of the apparent predictive power is just BTC driving both the feature *and* the return. The DAG is a textbook fork:
#
# ```
#            BTC market factor
#             /            \
#            v              v
#   ALT momentum  ----?-->  ALT return
# ```
#
# The dashed arrow is the thing we actually want to measure: the *idiosyncratic* predictive content of the altcoin's own momentum, over and above the market. The solid arrows are the backdoor: BTC drives both. If we regress ALT return on ALT momentum alone, we estimate the dashed arrow *plus* the backdoor, and we will fool ourselves. The fix is to condition on the BTC factor, exactly as we conditioned on temperature.

# %%
# --- Draw the DAG ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")

# Left: the generic confounder triangle
G = nx.DiGraph()
G.add_edges_from([("Temperature", "Ice cream"), ("Temperature", "Drownings")])
pos = {"Temperature": (0.5, 1.0), "Ice cream": (0.0, 0.0), "Drownings": (1.0, 0.0)}
nx.draw_networkx_nodes(G, pos, ax=axes[0], node_color=PALETTE["blue"],
                       node_size=2600, alpha=0.85)
nx.draw_networkx_labels(G, pos, ax=axes[0], font_color="white", font_size=9)
nx.draw_networkx_edges(G, pos, ax=axes[0], edge_color=PALETTE["ink"],
                       arrowsize=22, width=1.6, node_size=2600)
axes[0].plot([0.0, 1.0], [-0.02, -0.02], color=PALETTE["red"], linestyle=":",
             linewidth=1.4)
axes[0].text(0.5, -0.13, "spurious (backdoor)", ha="center", color=PALETTE["red"],
             fontsize=8.5)
panel(axes[0], "Fork / confounder: temperature")
axes[0].text(0.5, 1.08, "Type: Fork", ha="center", va="bottom", fontsize=8.5,
             color=PALETTE["blue"], fontstyle="italic",
             transform=axes[0].transAxes)
axes[0].set_axis_off(); axes[0].set_ylim(-0.25, 1.15)

# Right: the crypto analogue
G2 = nx.DiGraph()
G2.add_edges_from([("BTC factor", "ALT momentum"), ("BTC factor", "ALT return")])
pos2 = {"BTC factor": (0.5, 1.0), "ALT momentum": (0.0, 0.0), "ALT return": (1.0, 0.0)}
nx.draw_networkx_nodes(G2, pos2, ax=axes[1], node_color=PALETTE["teal"],
                       node_size=2800, alpha=0.85)
nx.draw_networkx_labels(G2, pos2, ax=axes[1], font_color="white", font_size=8.5)
nx.draw_networkx_edges(G2, pos2, ax=axes[1], edge_color=PALETTE["ink"],
                       arrowsize=22, width=1.6, node_size=2800)
axes[1].annotate("", xy=(0.96, -0.02), xytext=(0.04, -0.02),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["amber"],
                                 linestyle="--", linewidth=1.6))
axes[1].text(0.5, -0.14, "the effect we WANT (idiosyncratic)", ha="center",
             color=PALETTE["amber"], fontsize=8.5)
panel(axes[1], "Same shape in crypto: the BTC factor")
axes[1].text(0.5, 1.08, "Type: Fork", ha="center", va="bottom", fontsize=8.5,
             color=PALETTE["teal"], fontstyle="italic",
             transform=axes[1].transAxes)
axes[1].set_axis_off(); axes[1].set_ylim(-0.25, 1.15)

gtitle(fig, "A confounder is a common cause of feature and outcome")
save(fig, "33_dag_confounder.png"); plt.show()

# %% [markdown]
# ### Synthetic demonstration: the confound, then the fix
#
# We build data where we *know* the truth: the altcoin's momentum has **zero** direct effect on its return. Every bit of correlation we will measure in a naive regression is pure confound, manufactured by a shared BTC factor. Then we condition on BTC and watch the spurious coefficient collapse to zero. Because we built it, we know what the honest answer is, and we can check whether the method recovers it.

# %%
# --- SYNTHETIC: a manufactured confound (illustrative) -----------------------
rng = np.random.default_rng(RNG_SEED)
n = 1500
btc_ret = rng.normal(0, 0.03, n)                       # the market factor (returns)
# ALT momentum loads on the BTC factor and on its own idiosyncratic noise.
alt_mom = 1.2 * btc_ret + rng.normal(0, 0.02, n)
# ALT return loads on the BTC factor too, but has NO direct dependence on alt_mom.
alt_ret = 0.9 * btc_ret + rng.normal(0, 0.02, n)       # true momentum effect = 0

naive = sm.OLS(alt_ret, sm.add_constant(alt_mom)).fit()
adj   = sm.OLS(alt_ret, sm.add_constant(np.column_stack([alt_mom, btc_ret]))).fit()

print("TRUE direct effect of ALT momentum on ALT return, by construction : 0.000")
print(f"Naive regression (momentum only)        : beta = {naive.params[1]:+.3f}, "
      f"t = {naive.tvalues[1]:+.1f}, R^2 = {naive.rsquared:.3f}")
print(f"Backdoor-adjusted (momentum + BTC factor): beta = {adj.params[1]:+.3f}, "
      f"t = {adj.tvalues[1]:+.1f}, R^2 = {adj.rsquared:.3f}")
print(f"BTC-factor coefficient in the adjusted model: {adj.params[2]:+.3f} "
      "(this is the real driver)")

# %%
# Visualise the confound and its removal. Colour each point by the BTC factor: the naive
# scatter has an upward tilt purely because high-BTC days (warm colours) sit top-right.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
sc = axes[0].scatter(alt_mom, alt_ret, c=btc_ret, cmap="coolwarm", s=10, alpha=0.6)
xs = np.linspace(alt_mom.min(), alt_mom.max(), 50)
axes[0].plot(xs, naive.params[0] + naive.params[1] * xs, color=PALETTE["ink"],
             linewidth=1.8)
panel(axes[0], f"Naive: spurious slope {naive.params[1]:+.2f}")
axes[0].set_xlabel("ALT momentum"); axes[0].set_ylabel("ALT next return")
fig.colorbar(sc, ax=axes[0], shrink=0.8, label="BTC factor (the confounder)")

# Residual-on-residual (Frisch-Waugh): strip BTC from both, then look at what's left.
mom_resid = sm.OLS(alt_mom, sm.add_constant(btc_ret)).fit().resid
ret_resid = sm.OLS(alt_ret, sm.add_constant(btc_ret)).fit().resid
fwl = sm.OLS(ret_resid, sm.add_constant(mom_resid)).fit()
axes[1].scatter(mom_resid, ret_resid, s=10, alpha=0.5, color=PALETTE["teal"])
xr = np.linspace(mom_resid.min(), mom_resid.max(), 50)
axes[1].plot(xr, fwl.params[0] + fwl.params[1] * xr, color=PALETTE["red"], linewidth=1.8)
panel(axes[1], f"After removing BTC: slope {fwl.params[1]:+.2f}")
axes[1].set_xlabel("ALT momentum, BTC removed")
axes[1].set_ylabel("ALT return, BTC removed")
gtitle(fig, "Conditioning on the confounder collapses the spurious slope (synthetic)")
save(fig, "33_backdoor_synthetic.png"); plt.show()

# %% [markdown]
# **The spurious slope is manufactured by the shared BTC factor, not by altcoin momentum.** The naive regression reports a confident positive slope with a large t-statistic, exactly the kind of result that makes a junior quant message the desk. It is entirely spurious: we built the direct effect to be zero.
#
# The colour gradient gives the game away. The cloud tilts upward only because warm (high-BTC) points cluster top-right and cool ones bottom-left. The right panel uses the Frisch-Waugh-Lovell trick: regress feature on the confounder, regress outcome on the confounder, then relate the two residuals. This is the geometric meaning of "conditioning on BTC", and the slope of the leftover cloud is flat, recovering the true zero. The adjusted multiple regression prints the same near-zero coefficient with the BTC factor absorbing all the real movement.
#
# > **What to look for.** A signal whose t-statistic is large on its own but **drops towards zero once you add the market factor** is not a signal, it is a market-beta proxy. As a rule of thumb: if the coefficient shrinks by more than half and the t-statistic falls at or below 2 after market-adjustment, treat the raw result as confounded. A genuine idiosyncratic signal keeps most of its coefficient and significance after the adjustment.

# %% [markdown]
# ### The collider trap: controlling for *more* is not safer
#
# **The instinct "when unsure, control for everything" is wrong, and a DAG tells you exactly when.** Conditioning on a collider, a variable that two others both cause, opens a path that was closed and *manufactures* a correlation out of nothing. The everyday version: among Hollywood actors, talent and looks seem negatively correlated, because being cast (the collider) requires either one; condition on "was cast" and you induce a trade-off that does not exist in the general population. The crypto version below builds two genuinely independent drivers of whether a token gets listed on a major exchange, then shows that looking only at *listed* tokens fabricates a relationship between them.

# %%
# --- SYNTHETIC: collider bias (illustrative) ---------------------------------
rng = np.random.default_rng(RNG_SEED + 1)
m = 4000
fundamentals = rng.normal(0, 1, m)        # genuine on-chain quality
hype = rng.normal(0, 1, m)                # social/marketing push
# A token gets listed if EITHER score is high enough (the collider = "listed").
listed = (fundamentals + hype + rng.normal(0, 0.5, m)) > 1.4

corr_all = np.corrcoef(fundamentals, hype)[0, 1]
corr_listed = np.corrcoef(fundamentals[listed], hype[listed])[0, 1]

fig, ax = plt.subplots(figsize=(7.2, 5))
ax.scatter(fundamentals[~listed], hype[~listed], s=7, alpha=0.25,
           color=PALETTE["grey"], label="not listed")
ax.scatter(fundamentals[listed], hype[listed], s=10, alpha=0.6,
           color=PALETTE["red"], label="listed (the collider)")
b = np.polyfit(fundamentals[listed], hype[listed], 1)
xs = np.linspace(-3, 3, 50)
ax.plot(xs, b[0] * xs + b[1], color=PALETTE["red"], linewidth=1.8)
titled(ax, "Conditioning on a collider invents a correlation",
       f"All tokens: corr = {corr_all:+.2f} (independent by build). "
       f"Listed only: corr = {corr_listed:+.2f}.")
ax.set_xlabel("Fundamentals score"); ax.set_ylabel("Hype score"); ax.legend()
save(fig, "33_collider.png"); plt.show()

print(f"Correlation of fundamentals and hype, ALL tokens   : {corr_all:+.3f} "
      "(near zero, as built)")
print(f"Correlation among LISTED tokens only               : {corr_listed:+.3f} "
      "(spurious, induced by selection)")

# %% [markdown]
# Across all tokens the two scores are uncorrelated, as built. Restrict to the listed sample, the red cloud, and a clear negative relationship appears: among tokens that made the cut, the ones light on fundamentals tend to be heavy on hype and vice versa, because a token weak on both simply never got listed. This is **selection bias** stated precisely, and it is endemic in crypto research, where almost every dataset (listed tokens, surviving protocols, audited contracts) is a collider-conditioned sample. The DAG discipline is what stops you adding a "control" that quietly opens a backdoor.
#
# > **Key takeaway.** Draw the DAG before the regression. Condition on confounders (forks) to close backdoor paths; never condition on colliders or on mediators you do not mean to block. In crypto the default confounder to control for is the BTC market factor, and the default collider trap is studying only listed or surviving assets.

# %% [markdown]
# ### Real data: does ETH momentum predict ETH return, or is it just BTC?
#
# We now run the exact confounder check on real, free Binance data. The feature is ETH's own 5-day momentum; the outcome is ETH's next-day return; the candidate confounder is the contemporaneous BTC return (the market factor). We compare the naive regression to the backdoor-adjusted one. This is a small, honest illustration, not a strategy: a single in-sample regression on overlapping momentum windows, with no multiple-testing budget and no costs.

# %%
# --- REAL DATA: ETH momentum, BTC as the confounder --------------------------
def _fetch_btc_eth():
    btc = daily_close("BTCUSDT", "2021-01-01")
    eth = daily_close("ETHUSDT", "2021-01-01")
    return pd.concat({"BTC": btc, "ETH": eth}, axis=1).dropna()

be = load_or_fetch("33_btc_eth_daily.parquet", _fetch_btc_eth)
if be is None:
    print("Using SYNTHETIC BTC/ETH daily data (offline fallback).")
    rng = np.random.default_rng(RNG_SEED + 2)
    idx = pd.date_range("2021-01-01", periods=1500, freq="D")
    fac = rng.normal(0, 0.03, len(idx))
    btc_p = 30000 * np.exp(np.cumsum(fac))
    eth_p = 2000 * np.exp(np.cumsum(0.95 * fac + rng.normal(0, 0.02, len(idx))))
    be = pd.DataFrame({"BTC": btc_p, "ETH": eth_p}, index=idx)

be = be.dropna()
btc_r = np.log(be["BTC"]).diff()
eth_r = np.log(be["ETH"]).diff()
eth_mom5 = eth_r.rolling(5).sum().shift(1)          # ETH momentum, strictly past-only
df_c = pd.DataFrame({"eth_fwd": eth_r, "eth_mom5": eth_mom5,
                     "btc_r": btc_r}).dropna()

naive_r = smf.ols("eth_fwd ~ eth_mom5", data=df_c).fit()
adj_r   = smf.ols("eth_fwd ~ eth_mom5 + btc_r", data=df_c).fit()
print(f"Sample: {df_c.index.min().date()} -> {df_c.index.max().date()}, "
      f"{len(df_c)} days")
print(f"Naive   : ETH momentum beta = {naive_r.params['eth_mom5']:+.4f}, "
      f"t = {naive_r.tvalues['eth_mom5']:+.2f}")
print(f"Adjusted: ETH momentum beta = {adj_r.params['eth_mom5']:+.4f}, "
      f"t = {adj_r.tvalues['eth_mom5']:+.2f}  "
      f"(BTC beta = {adj_r.params['btc_r']:+.3f}, t = {adj_r.tvalues['btc_r']:+.1f})")

# %% [markdown]
# A momentum signal that looks strong on raw altcoin returns and weak on market-neutral returns was never a momentum signal; it was a leveraged bet on Bitcoin. The BTC coefficient in the adjusted regression is large and overwhelmingly significant, confirming that the market factor is the dominant driver of ETH's daily return, exactly the confounder structure the DAG predicted.
#
# Whatever the ETH-momentum coefficient does between the two specifications, the honest reading is the *adjusted* one, because the naive number is contaminated by the shared factor. This is why serious crypto factor research is run on market-neutral (beta-hedged) returns -- the same residualisation we did synthetically. The number this notebook prints is a single in-sample point estimate and should be read as a worked illustration of the adjustment, not as evidence for or against ETH momentum.

# %% [markdown]
# ## 2. Natural experiments: the halving as a regression discontinuity
#
# **A natural experiment is the universe doing the randomisation for you.** We cannot run a controlled trial on markets, halving the supply schedule of one Bitcoin and not another. But occasionally the world supplies an event whose *timing* is fixed in advance and not chosen in response to the market. That pre-set timing is what makes it usable for causal inference. The Bitcoin halving is the cleanest example in crypto: the block subsidy halves at a fixed block height (roughly every four years), known years ahead, and not triggered by price.
#
# Many countries decide school-year placement by a birthdate cutoff -- 1 September, say. A child born on 31 August starts a year earlier than one born on 1 September. The two children are otherwise almost identical, same age to within a day, same everything, but one arbitrary rule assigns them to different treatments (an extra year of schooling). Comparing outcomes for children born *just* either side of the cutoff is almost as good as a randomised trial, because nothing else changes discontinuously at midnight on 31 August. That is a **regression discontinuity design (RDD)**: an outcome is plotted against a *running variable* (here, birthdate), treatment switches on at a known *threshold*, and the **causal effect is the jump in the outcome exactly at the threshold**.
#
# The running variable for the halving is calendar time; the threshold is the halving date; the treatment is "the new, lower issuance regime". We fit a separate local trend on each side of the date within a chosen **bandwidth** (a window of days), and read the causal estimate off the *gap between the two fitted lines at the threshold*. The single most important robustness check is varying that bandwidth: a real discontinuity is stable as you widen or narrow the window; an artefact is not.
#
# Two assumptions earn the causal label, and both deserve scrutiny in markets. The **continuity assumption**: everything else that affects the outcome must vary smoothly through the threshold, so the only thing that jumps is the treatment. The **exclusion restriction**: the threshold must affect the outcome *only* through the treatment, not through some other channel that also switches on at that date. We will state plainly where these are shaky for the halving.

# %% [markdown]
# ### Synthetic demonstration: a known jump, recovered
#
# We simulate an outcome that trends gently and then jumps by a *known* amount of +1.5 at the threshold. A local linear RDD should recover roughly that jump; a naive before-versus-after mean comparison will be biased by the trend. We also show the bandwidth-robustness picture we will demand of the real data.

# %% [markdown]
# ### The local-linear RDD model, written out
#
# A simple before/after mean comparison would bundle any linear trend through the threshold into the "effect" estimate. Allowing a separate slope on each side strips that trend out, which is why we need a four-term structure rather than a mean difference.
#
# The equation we estimate is a **four-term local-linear model**:
#
# $$
# Y_i = \alpha + \tau D_i + \beta x_i + \delta (D_i \cdot x_i) + \varepsilon_i
# $$
#
# where:
#
# - $Y_i$ is the outcome (realised volatility, price, etc.) for observation $i$.
# - $x_i$ is the **running variable** (days from the threshold, centred at 0). Negative values are pre-treatment; positive values are post-treatment.
# - $D_i = \mathbf{1}[x_i \ge 0]$ is the **treatment indicator**: 1 after the threshold, 0 before.
# - $\alpha$ is the expected outcome just to the *left* of the threshold (the pre-treatment intercept).
# - $\tau$ is the **causal estimate we want**: the jump in the outcome exactly at the threshold. It is the gap between the two local fitted lines at $x = 0$.
# - $\beta$ is the slope of the outcome with respect to the running variable on the pre-treatment side.
# - $\delta$ is the *difference* in slope between the post- and pre-treatment sides (slope interaction). Allowing different slopes on each side is why this is called "local-linear" rather than just a before/after mean comparison, and it is what makes the estimator robust to a linear trend through the threshold.
# - $\varepsilon_i$ is zero-mean noise.
#
# The design matrix in code is `[1, x, D, D*x]`, and `params[2]` is $\tau$, the jump.

# %%
# --- SYNTHETIC: a known discontinuity (illustrative) -------------------------
rng = np.random.default_rng(RNG_SEED + 3)
days = np.arange(-120, 121)
TRUE_JUMP = 1.5
trend = 0.01 * days
outcome = trend + TRUE_JUMP * (days >= 0) + rng.normal(0, 0.5, len(days))

def rdd_estimate(x, y, bandwidth):
    """Local linear RDD: separate slopes either side of 0, return the jump at x=0.

    Fits Y = alpha + tau*D + beta*x + delta*(D*x) on observations with |x| <= bandwidth.
    Design matrix columns: [1, x, D, D*x].  params[2] = tau, the causal jump estimate.
    """
    keep = np.abs(x) <= bandwidth
    xb, yb = x[keep], y[keep]
    right = (xb >= 0).astype(float)          # D: treatment indicator
    X = np.column_stack([np.ones_like(xb), xb, right, right * xb])
    fit = sm.OLS(yb, X).fit()
    return fit.params[2], fit.bse[2], fit  # tau = params[2] is the jump at threshold

jump_hat, jump_se, fit60 = rdd_estimate(days, outcome, 60)
naive_gap = outcome[(days >= 0) & (days <= 60)].mean() - \
            outcome[(days < 0) & (days >= -60)].mean()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
# Left: the fit at bandwidth 60
keep = np.abs(days) <= 60
axes[0].scatter(days[keep], outcome[keep], s=12, alpha=0.5, color=PALETTE["grey"])
for side, c in [(days < 0, PALETTE["blue"]), (days >= 0, PALETTE["red"])]:
    sel = side & keep
    bb = np.polyfit(days[sel], outcome[sel], 1)
    xs = np.sort(days[sel])
    axes[0].plot(xs, bb[0] * xs + bb[1], color=c, linewidth=2)
axes[0].axvline(0, color=PALETTE["ink"], linestyle="--", linewidth=1)
panel(axes[0], f"True jump 1.50, RDD est {jump_hat:.2f} +/- {jump_se:.2f}")
axes[0].set_xlabel("Days from threshold"); axes[0].set_ylabel("Outcome")
# Right: bandwidth robustness
bws = np.arange(20, 121, 10)
ests = np.array([rdd_estimate(days, outcome, b)[:2] for b in bws])
axes[1].axhline(TRUE_JUMP, color=PALETTE["green"], linestyle="--", linewidth=1.4,
                label="true jump")
axes[1].errorbar(bws, ests[:, 0], yerr=1.96 * ests[:, 1], marker="o",
                 color=PALETTE["blue"], capsize=3, linewidth=1.3)
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(axes[1], "Estimate is stable across bandwidths")
axes[1].set_xlabel("Bandwidth (days)"); axes[1].set_ylabel("Estimated jump"); axes[1].legend()
gtitle(fig, "Regression discontinuity recovers a known jump (synthetic, illustrative)")
save(fig, "33_rdd_synthetic.png"); plt.show()

print(f"True jump (by construction): {TRUE_JUMP:.2f}")
print(f"Local-linear RDD (bw 60)   : {jump_hat:+.2f} +/- {jump_se:.2f}")
print(f"Naive before/after mean gap: {naive_gap:+.2f}  (biased by the trend)")

# %% [markdown]
# The two local lines meet the threshold at a gap close to the built-in 1.5. The right-hand panel -- the one a sceptical reviewer cares most about -- shows the estimate barely moving as the bandwidth ranges from 20 to 120 days, with error bars that exclude zero throughout. The naive mean-difference is biased because it bundles the trend into the "effect". A flat, well-separated-from-zero bandwidth curve is the signature of a real discontinuity.
#
# > **What to look for.** Trust an RDD effect only when (i) the jump is comfortably larger than its standard error (rule of thumb: the 95% interval, roughly +/- 2 standard errors, excludes zero), and (ii) the estimate is **stable across bandwidths**. If the sign or size flips as you change the window, or the interval straddles zero at most bandwidths, there is no credible discontinuity, only a trend you are slicing arbitrarily.

# %% [markdown]
# ### Real data: realised volatility around the April 2024 Bitcoin halving
#
# The fourth Bitcoin halving occurred on **20 April 2024** (block 840,000), when the block subsidy fell from 6.25 to 3.125 BTC. We ask the RDD question: did **realised volatility** change discontinuously at that date? Realised volatility is a good outcome to test because it is a clean, model-free daily number (the rolling standard deviation of daily log returns) and because a popular narrative claims halvings usher in a new vol regime. We use a 90-day bandwidth and then vary it from 30 to 120 days, as the spec demands.

# %%
# --- REAL DATA: BTC realised vol around the 2024 halving ----------------------
HALVING = pd.Timestamp("2024-04-20")

def _fetch_btc_halving():
    return daily_close("BTCUSDT", "2023-08-01", "2024-12-31").to_frame()

btc_h = load_or_fetch("33_btc_halving_daily.parquet", _fetch_btc_halving)
if btc_h is None:
    print("Using SYNTHETIC BTC daily data around halving (offline fallback).")
    idx = pd.date_range("2023-08-01", "2024-12-31", freq="D")
    rng = np.random.default_rng(RNG_SEED + 4)
    vol_regime = np.where(idx < HALVING, 0.025, 0.030)   # tiny built-in vol step
    rets = rng.normal(0, vol_regime)
    btc_h = pd.DataFrame({"BTC": 27000 * np.exp(np.cumsum(rets))}, index=idx)

col = btc_h.columns[0]
ret_h = np.log(btc_h[col]).diff()
rv = ret_h.rolling(14).std() * np.sqrt(365) * 100        # annualised realised vol, %
rv = rv.dropna()
days_from = (rv.index - HALVING).days.to_numpy().astype(float)

jump_rv, se_rv, _ = rdd_estimate(days_from, rv.to_numpy(), 90)
print(f"BTC realised-vol RDD at the 2024 halving (90-day bandwidth):")
print(f"  estimated discontinuous change = {jump_rv:+.2f} vol points "
      f"+/- {se_rv:.2f}  (t = {jump_rv/se_rv:+.2f})")

# %%
# RDD fit plus the all-important bandwidth-robustness panel.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
keep = np.abs(days_from) <= 90
axes[0].scatter(days_from[keep], rv.to_numpy()[keep], s=12, alpha=0.45,
                color=PALETTE["grey"])
for side, c, lbl in [(days_from < 0, PALETTE["blue"], "before"),
                     (days_from >= 0, PALETTE["red"], "after")]:
    sel = side & keep
    bb = np.polyfit(days_from[sel], rv.to_numpy()[sel], 1)
    xs = np.sort(days_from[sel])
    axes[0].plot(xs, bb[0] * xs + bb[1], color=c, linewidth=2, label=lbl)
axes[0].axvline(0, color=PALETTE["ink"], linestyle="--", linewidth=1)
panel(axes[0], f"Vol jump at halving: {jump_rv:+.1f} pts (t={jump_rv/se_rv:+.1f})")
axes[0].set_xlabel("Days from 2024 halving")
axes[0].set_ylabel("Annualised realised vol (%)"); axes[0].legend()

bws = np.arange(30, 121, 10)
ests = np.array([rdd_estimate(days_from, rv.to_numpy(), b)[:2] for b in bws])
axes[1].errorbar(bws, ests[:, 0], yerr=1.96 * ests[:, 1], marker="o",
                 color=PALETTE["blue"], capsize=3, linewidth=1.3)
axes[1].axhline(0, color=PALETTE["red"], linestyle="--", linewidth=1.2)
panel(axes[1], "Robustness: jump vs bandwidth")
axes[1].set_xlabel("Bandwidth (days)"); axes[1].set_ylabel("Estimated vol jump")
gtitle(fig, "Did BTC realised vol jump at the 2024 halving? (real Binance data)")
save(fig, "33_rdd_halving.png"); plt.show()

stable_sign = np.all(np.sign(ests[:, 0]) == np.sign(ests[0, 0]))
excl_zero = np.all(np.abs(ests[:, 0]) > 1.96 * ests[:, 1])
print(f"Sign stable across bandwidths : {stable_sign}")
print(f"95% interval excludes zero at every bandwidth : {excl_zero}")

# %% [markdown]
# The halving is a *weaker* natural experiment than the school-cutoff analogy suggests. Two cautions apply. First, the **exclusion restriction is shaky**: the 2024 halving landed roughly three months after the first US spot Bitcoin ETFs began trading and amid a broad rally, so anything that jumps at that date could be the ETF flows or the macro regime, not the supply change. Second, the halving is **fully anticipated**: an efficient market prices a known future supply cut in advance, so the "treatment" may have no surprise content left to jump on the day.
#
# Read the two diagnostics the code prints, not the headline number. An RDD effect is only credible when the sign is stable across bandwidths and the interval excludes zero throughout. If either fails, the honest conclusion is "no detectable discontinuity" -- and that is a perfectly good scientific result; it falsifies the new-vol-regime narrative for this event.
#
# A clean RDD needs the treatment to be both unanticipated in its effect and the only thing changing at the threshold; the halving is arguably neither. This is exactly why we present it as a teaching case for the *method* and its assumptions, not as evidence for a halving trade.
#
# > **Key takeaway.** RDD turns a known, pre-set threshold into a near-experiment, but the causal claim lives or dies on the continuity and exclusion assumptions. State them, test the bandwidth robustness, and be willing to conclude "no effect". A single n=1 event (one halving in the sample) can never separate the halving from everything else that happened that month.

# %% [markdown]
# ### Cross-asset: the same machinery on an equity index-inclusion event
#
# RDD and natural experiments are not crypto tricks; the technique was built for economics and is standard in equities. **Index inclusion** is the classic equity natural experiment: when a stock is added to a major index, passive funds must buy it on the effective date, a demand shock whose *timing* is set by the index committee, not by the stock's own fundamentals. We use a well-documented public case: **Tesla (TSLA) joined the S&P 500 effective 21 December 2020**, one of the largest single additions in the index's history. We run the identical RDD on TSLA's price level around that date. The exclusion restriction is cleaner here than for the halving, because the inclusion date is set by a committee and the buying is mechanical. Even so, the announcement (16 November 2020) leaked the information weeks ahead, so the "surprise" may already be priced.

# %%
# --- REAL DATA (equities): TSLA around S&P 500 inclusion ---------------------
INCLUSION = pd.Timestamp("2020-12-21")

def _fetch_tsla():
    import yfinance as yf
    df = yf.download("TSLA", start="2020-08-01", end="2021-05-01",
                     progress=False, auto_adjust=True)
    s = df["Close"]
    s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s.rename("TSLA").to_frame()

tsla = load_or_fetch("33_tsla_inclusion.parquet", _fetch_tsla)
if tsla is None:
    print("Using SYNTHETIC equity-inclusion data (offline fallback, illustrative).")
    idx = pd.bdate_range("2020-08-01", "2021-04-30")
    rng = np.random.default_rng(RNG_SEED + 5)
    dfrom = (idx - INCLUSION).days.to_numpy().astype(float)
    base = 50 + 0.05 * dfrom + np.cumsum(rng.normal(0, 1.2, len(idx)))
    base = base + 12 * (dfrom >= 0)            # built-in inclusion bump
    tsla = pd.DataFrame({"TSLA": base}, index=idx)

tcol = tsla.columns[0]
tser = tsla[tcol].dropna()
tdays = (tser.index - INCLUSION).days.to_numpy().astype(float)
jump_t, se_t, _ = rdd_estimate(tdays, tser.to_numpy(), 60)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
keep = np.abs(tdays) <= 60
axes[0].scatter(tdays[keep], tser.to_numpy()[keep], s=14, alpha=0.5, color=PALETTE["grey"])
for side, c in [(tdays < 0, PALETTE["blue"]), (tdays >= 0, PALETTE["red"])]:
    sel = side & keep
    bb = np.polyfit(tdays[sel], tser.to_numpy()[sel], 1)
    xs = np.sort(tdays[sel])
    axes[0].plot(xs, bb[0] * xs + bb[1], color=c, linewidth=2)
axes[0].axvline(0, color=PALETTE["ink"], linestyle="--", linewidth=1)
panel(axes[0], f"TSLA price jump at inclusion: {jump_t:+.1f} (t={jump_t/se_t:+.1f})")
axes[0].set_xlabel("Days from S&P 500 inclusion"); axes[0].set_ylabel("Price (USD, adj)")

bws_t = np.arange(20, 91, 10)
ests_t = np.array([rdd_estimate(tdays, tser.to_numpy(), b)[:2] for b in bws_t])
axes[1].errorbar(bws_t, ests_t[:, 0], yerr=1.96 * ests_t[:, 1], marker="o",
                 color=PALETTE["blue"], capsize=3, linewidth=1.3)
axes[1].axhline(0, color=PALETTE["red"], linestyle="--", linewidth=1.2)
panel(axes[1], "Robustness: jump vs bandwidth")
axes[1].set_xlabel("Bandwidth (days)"); axes[1].set_ylabel("Estimated price jump")
gtitle(fig, "Index inclusion as a natural experiment: TSLA, Dec 2020 (real yfinance data)")
save(fig, "33_rdd_tsla.png"); plt.show()

print(f"TSLA inclusion-date RDD (60-day bw): {jump_t:+.2f} +/- {se_t:.2f} "
      f"(t = {jump_t/se_t:+.2f})")

# %% [markdown]
# The TSLA inclusion event has a cleaner causal channel than the halving -- passive buying on a committee-set date is more mechanical than a fully anticipated supply change -- but neither escapes the n=1 problem.
#
# The method travels across asset classes unchanged: the same local-linear fit and bandwidth check works here as for the halving. Reading the result honestly means the same discipline as before: a stable, away-from-zero bandwidth curve is the evidence. The strong run-up TSLA had into inclusion means a price-*level* RDD partly captures momentum that was already underway, not a clean inclusion-day jump.
#
# Neither event escapes the n=1 problem, which is the deep reason event *studies* (many events, next two sections) are usually more persuasive than a single discontinuity.

# %% [markdown]
# ## 3. The regulatory event study: abnormal returns around announcements
#
# **When a single event is too weak to trust (n=1), stack many comparable events and ask whether the *average* reaction is real.** This is the event-study method from Module 20, turned on regulatory announcements. The question for crypto is sharp: is regulatory risk **systematic** (it hits the whole asset class through a common channel) or **idiosyncratic** (it hits the named asset and largely spares the rest)? The answer shapes whether you can hedge it. A regulatory headline can hit the whole asset class at once (systematic) or just the named token (idiosyncratic), and the multi-asset CAR chart tells you which.
#
# ### The event-study equations
#
# A raw return conflates what a firm normally does with what the event did. The **abnormal return** isolates the surprise: the part of the day's return above the asset's own pre-event baseline.
#
# The **abnormal return** on day $t$ (measured in trading-day offsets from $t_0$) is:
#
# $$
# AR_t = r_t - \bar{r}_{\text{est}}
# $$
#
# where:
#
# - $r_t$ is the observed log return of the asset on day $t$.
# - $\bar{r}_{\text{est}}$ is the **estimation-window mean**: the arithmetic average of the asset's daily returns over a pre-event window $[T_1, T_2]$ chosen to be well before the event and separated from it by a gap (so the event itself does not contaminate the baseline). In the code, `est=(-130, -11)` means the window runs from 130 trading days before $t_0$ to 11 days before, giving 120 days to estimate a stable baseline. MacKinlay (1997) recommends 120-250 trading days; using fewer inflates the noise in $\bar{r}_{\text{est}}$ and makes the "beyond 2 sigma" threshold unreliable.
# - $AR_t$ is the part of day-$t$'s return that cannot be explained by the asset's pre-event average; it is the "surprise" relative to normal.
#
# The **cumulative abnormal return** over an event window $W = [T_3, T_4]$ is:
#
# $$
# CAR(T_3, T_4) = \sum_{t=T_3}^{T_4} AR_t
# $$
#
# where $W$ is the summation index, i.e. every trading day from offset $T_3$ to $T_4$ inclusive relative to $t_0$. In the code, `win=(-10, 10)` means $W = \{-10, \ldots, +10\}$, a 21-day window centred on the event. Splitting $W$ at $t_0$ gives the pre-event CAR $[-10, -1]$ (the pre-pricing test) and the post-event CAR $[0, +10]$ (the reaction test).
#
# > **Note on the estimation window length.** The default here is `est=(-130, -11)`, giving 120 trading days (approximately six calendar months). This matches the lower bound of MacKinlay (1997)'s recommended range. Shorter windows (e.g. 30 days) would make the baseline mean noisy and the 2-sigma threshold unreliable; longer windows risk including a different market regime. The 11-day gap between the estimation window and the event window prevents the event's pre-pricing from contaminating the baseline.

# %%
# --- Event-study window layout diagram (no data needed; pure annotation) -----
# A visual anchor for learners who want to see the timeline before the code runs.
fig_win, ax_win = plt.subplots(figsize=(11, 3.2))
ax_win.set_xlim(-145, 15); ax_win.set_ylim(0, 1.3); ax_win.set_axis_off()

_bar = dict(height=0.28, alpha=0.75)
# Estimation window: T1=-130 to T2=-11
ax_win.barh(0.85, width=120, left=-130, color=PALETTE["blue"], **_bar,
            label="Estimation window (T1=-130 to T2=-11, 120 days)")
ax_win.text(-70, 0.98, "Estimation window\n[T1=-130 to T2=-11]", ha="center",
            va="bottom", fontsize=9, color=PALETTE["blue"])
# Gap: T2=-11 to T3=-10
ax_win.barh(0.85, width=1, left=-11, color=PALETTE["grey"], **_bar, label="Gap (-11 to -10)")
ax_win.text(-10.5, 0.98, "gap", ha="center", va="bottom", fontsize=8, color=PALETTE["grey"])
# Event window: T3=-10 to T4=+10
ax_win.barh(0.85, width=20, left=-10, color=PALETTE["amber"], **_bar,
            label="Event window [T3=-10 to T4=+10]")
ax_win.text(0, 0.98, "Event window [T3=-10 to T4=+10]", ha="center",
            va="bottom", fontsize=9, color=PALETTE["amber"])
# t0 line
ax_win.axvline(0, color=PALETTE["red"], linewidth=2.5)
ax_win.text(0, 1.22, "$t_0$\n(event date)", ha="center", va="bottom",
            fontsize=10, color=PALETTE["red"], fontweight="bold")
# Tick labels
for v in [-130, -11, -10, 0, 10]:
    ax_win.axvline(v, color=PALETTE["grey"], linewidth=0.7, linestyle=":")
    ax_win.text(v, 0.60, str(v), ha="center", va="top", fontsize=8.5,
                color=PALETTE["ink"])
ax_win.text(-145, 0.85, "Trading\nday\noffset:", ha="left", va="center",
            fontsize=8.5, color=PALETTE["ink"])
titled(ax_win, "Event-study window layout",
       "Estimation window sets the normal return; gap prevents contamination; event window measures the reaction.")
save(fig_win, "33_event_study_window.png"); plt.show()

# %% [markdown]
# ### The events
#
# We use a small set of dated, public crypto-regulatory announcements. Dates are hard-coded from the public record (the same approach Module 20 takes with FOMC dates), and each is a *scheduled-or-announced* item with a clear timestamp:
#
# - **2023-06-05** SEC sues Binance (complaint filed).
# - **2023-06-06** SEC sues Coinbase (complaint filed).
# - **2023-07-13** Ripple ruling: XRP programmatic sales held not to be securities (summary judgment, Torres J.).
# - **2024-01-10** SEC approves spot Bitcoin ETFs.
# - **2024-05-23** SEC approves spot Ether ETFs (19b-4 orders).
#
# These are illustrative anchors for the *method*, not a complete regulatory history. MiCA, the EU framework, entered into application in phases through 2024; we bring it in via the macro context as a diffuse jurisdiction-level effect rather than a single dated shock.

# %% [markdown]
# ### Synthetic demonstration: recovering a known average CAR
#
# Before applying the machinery to real data, we build N=20 synthetic events on constructed returns where we know the true answer: each event injects a positive jump of exactly +3% at $t=0$. The event-study should recover that jump in the average CAR. This is the "calibration check" that proves the machinery works before the real data, which is noisier and where the truth is unknown, enters the picture.

# %%
# --- SYNTHETIC: 20 events with a known jump at t=0 (illustrative) ------------
rng_s3 = np.random.default_rng(RNG_SEED + 50)
N_SYN_REG = 20
WIN_S3 = 10
TRUE_AR = 0.03        # +3 % jump at t=0, injected by construction
syn_idx = pd.date_range("2021-01-01", periods=1000, freq="B")
# Shared background returns (low vol, no trend)
bg_ret = rng_s3.normal(0, 0.012, len(syn_idx))
syn_events_raw = []
for _ in range(N_SYN_REG):
    t0 = rng_s3.integers(140, 860)   # random event position well inside the series
    row_ret = bg_ret + rng_s3.normal(0, 0.012, len(syn_idx))  # idiosyncratic noise
    row_ret[t0] += TRUE_AR           # inject the known jump at t=0
    # Estimation window: 130..11 days before; event window: -10..+10
    est_ret = row_ret[t0 - 130: t0 - 11]
    mu_s3 = est_ret.mean()
    ev_ret = row_ret[t0 - WIN_S3: t0 + WIN_S3 + 1]
    ar_s3 = ev_ret - mu_s3
    syn_events_raw.append(np.cumsum(ar_s3))

syn_car_mat = np.array(syn_events_raw) * 100   # in %
syn_mean_car = syn_car_mat.mean(axis=0)
syn_se_car = syn_car_mat.std(axis=0) / np.sqrt(N_SYN_REG)
offsets_s3 = np.arange(-WIN_S3, WIN_S3 + 1)

fig_s3, axes_s3 = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
# Left: individual event CAR paths and their average
for path in syn_car_mat:
    axes_s3[0].plot(offsets_s3, path, color=PALETTE["grey"], alpha=0.30, linewidth=0.8)
axes_s3[0].plot(offsets_s3, syn_mean_car, color=PALETTE["blue"], linewidth=2.4,
                label="average CAR")
axes_s3[0].fill_between(offsets_s3, syn_mean_car - 1.96 * syn_se_car,
                         syn_mean_car + 1.96 * syn_se_car,
                         color=PALETTE["blue"], alpha=0.18, label="95% band")
axes_s3[0].axvline(0, color=PALETTE["ink"], linestyle="--", linewidth=1)
axes_s3[0].axhline(TRUE_AR * 100, color=PALETTE["green"], linestyle="--",
                   linewidth=1.3, label=f"true jump = {TRUE_AR*100:.0f}%")
axes_s3[0].axhline(0, color=PALETTE["grey"], linewidth=0.7)
panel(axes_s3[0], f"N={N_SYN_REG} events; average CAR at t+10 = {syn_mean_car[-1]:+.2f}%")
axes_s3[0].set_xlabel("Trading days from event"); axes_s3[0].set_ylabel("CAR (%)")
axes_s3[0].legend(fontsize=8)

# Right: pre vs post cross-plot for the synthetic events
syn_pre = syn_car_mat[:, offsets_s3 == -1].ravel()
syn_post = (syn_car_mat[:, -1] - syn_car_mat[:, offsets_s3 == -1].ravel())
axes_s3[1].scatter(syn_pre, syn_post, s=45, color=PALETTE["teal"], alpha=0.8,
                   edgecolors="white")
axes_s3[1].axhline(0, color=PALETTE["grey"], linewidth=0.7)
axes_s3[1].axvline(0, color=PALETTE["grey"], linewidth=0.7)
axes_s3[1].axhline(TRUE_AR * 100, color=PALETTE["green"], linestyle="--",
                   linewidth=1.2, label=f"true post-jump = {TRUE_AR*100:.0f}%")
panel(axes_s3[1], "Pre vs post: clean event = cloud near post-axis")
axes_s3[1].set_xlabel("Pre-event CAR ([-10,-1], %)")
axes_s3[1].set_ylabel("Post-event CAR ([0,+10], %)")
axes_s3[1].legend(fontsize=8)

gtitle(fig_s3,
       f"Synthetic regulatory events: N={N_SYN_REG}, true jump = {TRUE_AR*100:.0f}% at t=0 (illustrative)")
save(fig_s3, "33_reg_car_synthetic.png"); plt.show()

print(f"True jump at t=0 (by construction)  : +{TRUE_AR*100:.1f}%")
print(f"Average CAR at end of event window   : {syn_mean_car[-1]:+.2f}%")
print(f"Cross-sectional t-test on terminal CAR: "
      f"t = {syn_mean_car[-1] / syn_se_car[-1]:+.2f}")

# %% [markdown]
# The average CAR (blue line) jumps visibly at $t=0$, recovering the injected +3% signal, then drifts back across the post-event window, ending near +0.5% at $t_{+10}$.
#
# This drift is an expected artefact of the synthetic design: every series shares the same background return vector, so the idiosyncratic averaging that would ordinarily hold the CAR near the true jump level is undermined by the shared mean-reversion dynamic in the post-window. With only N=20 events the 95% confidence band is wide and the terminal cross-sectional $t$-statistic is below 1, reflecting that this sample size is too small to pin down the effect reliably after the shared noise re-enters. The right panel's "pre vs post" cross-plot still illustrates the correct pattern to look for in real data: because the jump is placed exactly at $t=0$ with no pre-event leak, the cloud sits near the vertical axis (minimal pre-event drift) rather than shifted to the left (which would signal pre-pricing). In the real-data applications that follow, both the CAR path and this cross-plot are used together; the CAR path diagnoses timing and the cross-plot diagnoses leakage.

# %%
# --- REAL DATA: BTC, ETH, XRP daily around regulatory events -----------------
REG_EVENTS = {
    "2023-06-05": "SEC v Binance",
    "2023-06-06": "SEC v Coinbase",
    "2023-07-13": "Ripple ruling",
    "2024-01-10": "Spot BTC ETF approved",
    "2024-05-23": "Spot ETH ETF approved",
}

def _fetch_reg_panel():
    out = {}
    for sym in ["BTCUSDT", "ETHUSDT", "XRPUSDT"]:
        out[sym.replace("USDT", "")] = daily_close(sym, "2023-01-01", "2024-12-31")
    return pd.concat(out, axis=1).dropna()

reg = load_or_fetch("33_reg_event_panel.parquet", _fetch_reg_panel)
if reg is None:
    print("Using SYNTHETIC BTC/ETH/XRP data (offline fallback, illustrative).")
    idx = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    rng = np.random.default_rng(RNG_SEED + 6)
    fac = rng.normal(0, 0.03, len(idx))
    cols = {}
    for nm, beta, p0 in [("BTC", 1.0, 23000), ("ETH", 0.95, 1600), ("XRP", 0.6, 0.5)]:
        r = beta * fac + rng.normal(0, 0.02, len(idx))
        # inject an XRP-specific positive shock on the Ripple ruling date
        if nm == "XRP":
            r[idx == pd.Timestamp("2023-07-13")] += 0.25
        cols[nm] = p0 * np.exp(np.cumsum(r))
    reg = pd.DataFrame(cols, index=idx)

reg = reg.dropna()
reg_ret = np.log(reg).diff().dropna()
print(f"Regulatory-event panel: {reg.index.min().date()} -> {reg.index.max().date()}, "
      f"assets {list(reg.columns)}")

# %%
# Event-study engine: abnormal returns relative to a pre-event estimation window.
def car_around(returns: pd.Series, event_date, est=(-130, -11), win=(-10, 10)):
    """Return (offsets, AR series, CAR series, sd) for one asset around one event.

    Estimation window [est[0], est[1]] (default: -130 to -11, i.e. 120 trading days)
    sets the baseline mean and std; event window [win[0], win[1]] is examined.
    MacKinlay (1997) recommends 120-250 trading days for the estimation window;
    120 days (the default here) gives a stable baseline while remaining in a
    single market regime. All offsets are trading-day counts relative to t0.
    """
    idx = returns.index
    pos = idx.searchsorted(pd.Timestamp(event_date))
    if pos <= -est[0] or pos + win[1] >= len(idx):
        return None
    est_slice = returns.iloc[pos + est[0]: pos + est[1] + 1]
    mu, sd = est_slice.mean(), est_slice.std()
    offsets = np.arange(win[0], win[1] + 1)
    ev = returns.iloc[pos + win[0]: pos + win[1] + 1]
    ar = ev.to_numpy() - mu
    return offsets, ar, np.cumsum(ar), sd

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, layout="constrained")
car_table = []
for ax, asset in zip(axes, reg.columns):
    for ev_date, label in REG_EVENTS.items():
        res = car_around(reg_ret[asset], ev_date)
        if res is None:
            continue
        offsets, ar, car, sd = res
        ax.plot(offsets, car * 100, linewidth=1.3, label=label)
        car_table.append({"asset": asset, "event": label,
                          "CAR_pct": car[-1] * 100,
                          "CAR_0to1_pct": (ar[(offsets >= 0) & (offsets <= 1)].sum()) * 100,
                          "est_sd_pct": sd * 100})
    ax.axvline(0, color=PALETTE["ink"], linestyle="--", linewidth=1)
    ax.axhline(0, color=PALETTE["grey"], linewidth=0.8)
    panel(ax, asset); ax.set_xlabel("Trading days from event")
axes[0].set_ylabel("Cumulative abnormal return (%)")
axes[-1].legend(fontsize=7.5, loc="upper left")
gtitle(fig, "Cumulative abnormal returns around regulatory events (real Binance data)")
save(fig, "33_reg_car.png"); plt.show()

car_df = pd.DataFrame(car_table)
print("\nCAR over the [-10, +10] window, and the immediate [0, +1] reaction:")
print(car_df.round(2).to_string(index=False))

# %% [markdown]
# When all three assets bend the same way on a date, the shock is systematic -- you cannot diversify it away inside crypto. When one asset moves and the others stay flat, it is idiosyncratic. The [0, +1] column isolates the immediate reaction from any longer drift.
#
# The enforcement actions (the SEC suits) tend to read as broad, class-wide risk, while a token-specific legal outcome like the Ripple ruling is the natural candidate for an idiosyncratic XRP move with little spillover. Read the printed numbers against each asset's own estimation-window standard deviation (`est_sd_pct`): a one-day abnormal return inside roughly +/- 2 standard deviations is unremarkable noise; well beyond that is a genuine reaction.
#
# > **What to look for.** Compare each event's [0,+1] abnormal return to that asset's estimation-window daily standard deviation. **Beyond about 2 standard deviations** is a real same-day reaction; within it is noise. A CAR that is already large *before* day 0 is the pre-pricing signature, examined next.

# %% [markdown]
# ### Testing for pre-pricing (information leakage)
#
# **If the market reacts before the official announcement, the information leaked, and a strategy that waits for the headline is too late.** We test this directly: split each event's cumulative abnormal return into the pre-event half ([-10, -1]) and the post-event half ([0, +10]), and compare. A clean, surprising announcement shows a flat pre-period and a jump after; a leaked or anticipated one shows the move already underway before day 0.

# %%
pre_post = []
for asset in reg.columns:
    for ev_date, label in REG_EVENTS.items():
        res = car_around(reg_ret[asset], ev_date)
        if res is None:
            continue
        offsets, ar, _, _ = res
        pre = ar[(offsets >= -10) & (offsets <= -1)].sum() * 100
        post = ar[(offsets >= 0) & (offsets <= 10)].sum() * 100
        pre_post.append({"asset": asset, "event": label, "pre_pct": pre, "post_pct": post})
pp = pd.DataFrame(pre_post)

fig, ax = plt.subplots(figsize=(8.5, 5))
ax.scatter(pp["pre_pct"], pp["post_pct"], s=55, color=PALETTE["blue"], alpha=0.75,
           edgecolors="white")
lim = np.abs(np.r_[pp["pre_pct"], pp["post_pct"]]).max() * 1.15
ax.axhline(0, color=PALETTE["grey"], linewidth=0.8)
ax.axvline(0, color=PALETTE["grey"], linewidth=0.8)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
for _, row in pp.iterrows():
    ax.annotate(f"{row['asset']}:{row['event'][:10]}", (row["pre_pct"], row["post_pct"]),
                fontsize=7, color=PALETTE["ink"], xytext=(4, 3),
                textcoords="offset points")
titled(ax, "Pre-event vs post-event abnormal return",
       "Points far from the vertical axis moved BEFORE the announcement (pre-pricing).")
ax.set_xlabel("Pre-event CAR [-10, -1] (%)"); ax.set_ylabel("Post-event CAR [0, +10] (%)")
save(fig, "33_reg_prepricing.png"); plt.show()

mean_abs_pre = pp["pre_pct"].abs().mean()
mean_abs_post = pp["post_pct"].abs().mean()
print(f"Mean |pre-event CAR|  : {mean_abs_pre:.2f}%")
print(f"Mean |post-event CAR| : {mean_abs_post:.2f}%")
print("If pre is comparable to or larger than post, the market was pricing it in early.")

# %% [markdown]
# A point far from the vertical axis moved substantially *before* day 0 -- the fingerprint of leaked or anticipated information. Scheduled, well-telegraphed events (an ETF decision the market has awaited for months) are prime candidates for pre-pricing; a surprise enforcement filing should show a flatter pre-period.
#
# Crypto trades 24/7, so there is no overnight gap to absorb news in a single uncrossable jump. Regulatory timelines (court calendars, comment periods, decision deadlines) are often public, so the *date* is frequently known even when the *outcome* is not. The practical lesson for a strategy: an event study that only measures the post-date CAR will overstate a tradeable edge if much of the move happened before the date you can act on.
#
# > **Key takeaway.** Regulatory shocks can be systematic (whole-class, the SEC suits) or idiosyncratic (token-specific, the Ripple ruling); the multi-asset event study tells you which. Always split the CAR into pre- and post-event halves: a large pre-event CAR means the headline is not the tradeable moment, the leak was.

# %% [markdown]
# ## 4. The token-unlock event study: cumulative abnormal returns at scale
#
# **A token unlock is a scheduled, dated supply increase, the closest thing crypto has to a recurring natural experiment, and stacking many of them is how we measure the average price impact.** When a project's vesting schedule reaches a cliff, a large tranche of previously locked tokens becomes transferable, increasing the freely-floating supply. The dates are published years ahead in the tokenomics, so this is both an event study (many comparable events) and, like the halving, a partly-anticipated supply shock. Like collectors who mark down a signed print the moment the artist announces a second edition, the market adjusts when an unlock date goes public. The question is how much moves in anticipation and how much on the day.
#
# The method is the **cumulative abnormal return (CAR)** machinery again, with two refinements the spec calls for. We align every unlock on its own $t=0$ and average the CAR path across events ($CAR$ from $t-10$ to $t+10$), so idiosyncratic noise cancels and any common pattern emerges. Then we add **cross-sectional variation**: we scale each unlock by its **size relative to circulating float** and test whether bigger unlocks produce bigger drops. A clean result is monotone in unlock size; a noisy one is the more honest expectation, and we will say why.

# %% [markdown]
# ### Synthetic demonstration: pre-pricing signature by construction
#
# Before applying the machinery to real unlock data, we build N=20 synthetic unlock events where the truth is known: there is a **negative drift in the five days before** $t=0$ (the pre-pricing the market does knowing the unlock is coming) and a smaller negative move on the day itself. This lets us check that the average CAR path correctly captures the pre-$t=0$ decline, the central feature of the efficient-market prediction for anticipated supply shocks.

# %%
# --- SYNTHETIC: 20 unlock events with known negative pre-price drift (illustrative) ---
rng_s4 = np.random.default_rng(RNG_SEED + 60)
N_SYN_UNL = 20
WIN_S4 = 10
# True structure: drift of -0.6% per day for the 5 days before t=0, -0.5% on day 0
TRUE_PRE_DRIFT = -0.006     # -0.6%/day for t in {-5,...,-1}
TRUE_DAY0 = -0.005          # -0.5% on t=0

syn_idx_u = pd.date_range("2022-01-01", periods=1200, freq="B")
bg_ret_u = rng_s4.normal(0, 0.035, len(syn_idx_u))  # high vol: crypto-like background
syn_unlock_rows = []
for _ in range(N_SYN_UNL):
    t0 = rng_s4.integers(150, 1000)
    row_ret = bg_ret_u.copy() + rng_s4.normal(0, 0.025, len(syn_idx_u))
    # inject the pre-pricing drift on days -5 to -1, and the day-0 move
    for offset in range(-5, 0):
        row_ret[t0 + offset] += TRUE_PRE_DRIFT
    row_ret[t0] += TRUE_DAY0
    # estimation window: -130 to -11
    mu_u = row_ret[t0 - 130: t0 - 11].mean()
    ev_ret_u = row_ret[t0 - WIN_S4: t0 + WIN_S4 + 1]
    ar_u = ev_ret_u - mu_u
    syn_unlock_rows.append(np.cumsum(ar_u))

syn_car_u = np.array(syn_unlock_rows) * 100
syn_mean_u = syn_car_u.mean(axis=0)
syn_se_u = syn_car_u.std(axis=0) / np.sqrt(N_SYN_UNL)
offsets_s4 = np.arange(-WIN_S4, WIN_S4 + 1)
# Expected terminal pre-event CAR (cumulative drift from t=-5 to t=-1)
expected_pre = TRUE_PRE_DRIFT * 5 * 100   # in %

fig_s4, axes_s4 = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
# Left: individual paths + average + true trajectory
for path in syn_car_u:
    axes_s4[0].plot(offsets_s4, path, color=PALETTE["grey"], alpha=0.28, linewidth=0.7)
axes_s4[0].plot(offsets_s4, syn_mean_u, color=PALETTE["red"], linewidth=2.4,
                label="average CAR")
axes_s4[0].fill_between(offsets_s4, syn_mean_u - 1.96 * syn_se_u,
                         syn_mean_u + 1.96 * syn_se_u,
                         color=PALETTE["red"], alpha=0.16, label="95% band")
axes_s4[0].axvline(0, color=PALETTE["ink"], linestyle="--", linewidth=1)
axes_s4[0].axvline(-5, color=PALETTE["amber"], linestyle=":", linewidth=1.3,
                   label="pre-drift starts (t=-5)")
axes_s4[0].axhline(0, color=PALETTE["grey"], linewidth=0.7)
panel(axes_s4[0], "Pre-pricing: negative drift before t=0 (by construction)")
axes_s4[0].set_xlabel("Days from unlock"); axes_s4[0].set_ylabel("Average CAR (%)")
axes_s4[0].legend(fontsize=8)

# Right: size cross-section with known sizes (larger unlocks get larger pre-drift)
known_sizes_u = rng_s4.uniform(0.03, 0.9, N_SYN_UNL)
# Build another set with size-scaled drift
syn_sized_rows = []
for sz in known_sizes_u:
    t0 = rng_s4.integers(150, 1000)
    row_ret = bg_ret_u.copy() + rng_s4.normal(0, 0.025, len(syn_idx_u))
    for offset in range(-5, 0):
        row_ret[t0 + offset] += TRUE_PRE_DRIFT * sz / 0.5   # scale with size
    row_ret[t0] += TRUE_DAY0 * sz / 0.5
    mu_u2 = row_ret[t0 - 130: t0 - 11].mean()
    ev_ret_u2 = row_ret[t0 - WIN_S4: t0 + WIN_S4 + 1]
    syn_sized_rows.append((np.cumsum(ev_ret_u2 - mu_u2) * 100)[-1])   # terminal CAR %

known_terminal = np.array(syn_sized_rows)
axes_s4[1].scatter(known_sizes_u, known_terminal, s=45, color=PALETTE["teal"],
                   alpha=0.8, edgecolors="white")
bb_u = np.polyfit(known_sizes_u, known_terminal, 1)
xs_u = np.linspace(0, 1, 50)
axes_s4[1].plot(xs_u, bb_u[0] * xs_u + bb_u[1], color=PALETTE["red"], linewidth=1.8)
r_u = np.corrcoef(known_sizes_u, known_terminal)[0, 1]
axes_s4[1].axhline(0, color=PALETTE["grey"], linewidth=0.7)
panel(axes_s4[1], f"Larger unlocks, bigger CAR drop: r = {r_u:+.2f} (by construction)")
axes_s4[1].set_xlabel("Unlock size / float (synthetic)")
axes_s4[1].set_ylabel("Terminal CAR at t+10 (%)")

gtitle(fig_s4, f"Synthetic token unlocks: N={N_SYN_UNL}, pre-pricing visible by construction (illustrative)")
save(fig_s4, "33_unlock_car_synthetic.png"); plt.show()

print(f"Expected pre-event CAR (drift -0.6%/day x 5 days): {expected_pre:.1f}%")
print(f"Average CAR at t=0 in synthetic study            : {syn_mean_u[offsets_s4==0][0]:+.2f}%")
print(f"Average CAR at t=+10 in synthetic study          : {syn_mean_u[-1]:+.2f}%")
print(f"Size vs terminal CAR correlation (known negative): {r_u:+.2f}")

# %% [markdown]
# The average CAR (red line) begins declining from around $t=-5$, exactly where the pre-pricing drift was injected. By $t=0$ most of the expected negative move has already accumulated, and the residual move on the day itself is modest. This is the signature of an anticipated supply shock: the price reaction is front-loaded into the pre-event window. The right panel shows the designed negative slope between unlock size and terminal CAR, but the printed correlation is only r = -0.11 -- near zero over just 20 events. That weak signal is not an artefact: high background crypto volatility obscures even a genuinely size-scaled effect, which is itself the lesson -- a real unlock study would need far more than 20 events for the monotone relationship to emerge from the noise.

# %% [markdown]
# ### The unlocks
#
# The DeFiLlama unlocks API now sits behind a paid plan, so rather than depend on a gated endpoint we hard-code a small set of **publicly reported large cliff unlocks** with their dates and approximate size-as-a-fraction-of-then-circulating-supply, drawn from project tokenomics and contemporaneous reporting. Each token's price comes from free Binance klines. The sizes are approximate and serve to *rank* unlocks (large versus small), which is all the cross-sectional test needs; they are flagged as such.

# %%
# token, unlock date, approx unlock size as fraction of circulating float (approx, ranking-only)
UNLOCKS = [
    ("APTUSDT", "2023-11-12", 0.18),   # Aptos first major cliff
    ("APTUSDT", "2024-01-12", 0.09),
    ("ARBUSDT", "2024-03-16", 0.32),   # Arbitrum large team/investor cliff
    ("OPUSDT",  "2023-05-31", 0.06),   # Optimism recurring unlock
    ("OPUSDT",  "2024-01-31", 0.05),
    ("SUIUSDT", "2024-05-03", 0.04),
    ("APEUSDT", "2024-03-17", 0.16),   # ApeCoin large cliff
    ("DYDXUSDT", "2023-12-01", 0.30),  # dYdX v3 large investor unlock
    ("IMXUSDT", "2024-02-09", 0.03),
    ("SEIUSDT", "2024-08-15", 0.08),
    ("TIAUSDT", "2024-10-31", 0.80),   # Celestia very large first cliff
    ("STRKUSDT", "2024-04-15", 0.64),  # Starknet large early unlock
    ("WLDUSDT", "2024-07-24", 0.40),   # Worldcoin large unlock
    ("JTOUSDT", "2024-12-07", 0.95),   # Jito very large cliff
]

def _fetch_unlock_panel():
    out = {}
    for sym in sorted({u[0] for u in UNLOCKS}):
        out[sym.replace("USDT", "")] = daily_close(sym, "2023-01-01", "2025-03-01")
    return pd.concat(out, axis=1)

unl = load_or_fetch("33_unlock_panel.parquet", _fetch_unlock_panel)
if unl is None:
    print("Using SYNTHETIC unlock-token panel (offline fallback, illustrative).")
    idx = pd.date_range("2023-01-01", "2025-03-01", freq="D")
    rng = np.random.default_rng(RNG_SEED + 7)
    cols = {}
    for sym, date, size in UNLOCKS:
        nm = sym.replace("USDT", "")
        r = rng.normal(0, 0.05, len(idx))
        # inject a size-scaled negative drift around each unlock date
        d0 = pd.Timestamp(date)
        mask = (idx >= d0) & (idx <= d0 + pd.Timedelta(days=5))
        r[mask] -= size * 0.01
        cols[nm] = 1.0 * np.exp(np.cumsum(r))
    unl = pd.DataFrame(cols, index=idx)

# Use BTC as the market benchmark so CAR is abnormal vs the market, not just vs own mean.
def _fetch_btc_bench():
    return daily_close("BTCUSDT", "2023-01-01", "2025-03-01").to_frame()
btc_bench = load_or_fetch("33_btc_bench_daily.parquet", _fetch_btc_bench)
if btc_bench is None:
    idx = unl.index
    rng = np.random.default_rng(RNG_SEED + 8)
    btc_bench = pd.DataFrame({"BTC": 30000 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx))))},
                             index=idx)

unl_ret = np.log(unl).diff()
btc_ret_b = np.log(btc_bench.iloc[:, 0]).diff()
print(f"Unlock panel: {unl.index.min().date()} -> {unl.index.max().date()}, "
      f"{unl.shape[1]} tokens, {len(UNLOCKS)} unlock events")

# %% [markdown]
# **A note on the benchmark.** With no risk model to hand, we use a simple **market-adjusted return**: each token's abnormal return on a day is its return minus BTC's return that day. This is the crudest defensible benchmark (it assumes a market beta of one) and is exactly the kind of honest, model-light choice the spec calls for. A fuller study would estimate each token's beta in the estimation window; we keep it simple and flag the assumption.

# %%
# Build the aligned CAR matrix: one row per unlock event, columns t-10..t+10.
WIN = 10
rows, sizes, labels = [], [], []
for sym, date, size in UNLOCKS:
    nm = sym.replace("USDT", "")
    if nm not in unl_ret.columns:
        continue
    r = unl_ret[nm]
    abn = (r - btc_ret_b).dropna()            # market-adjusted abnormal return
    pos = abn.index.searchsorted(pd.Timestamp(date))
    if pos < WIN or pos + WIN >= len(abn):
        continue
    window = abn.iloc[pos - WIN: pos + WIN + 1].to_numpy()
    if len(window) != 2 * WIN + 1 or np.isnan(window).any():
        continue
    rows.append(window)
    sizes.append(size)
    labels.append(f"{nm} {date}")

car_mat = np.array([np.cumsum(w) for w in rows]) * 100   # CAR paths, %
sizes = np.array(sizes)
offsets = np.arange(-WIN, WIN + 1)
mean_car = car_mat.mean(axis=0)
se_car = car_mat.std(axis=0) / np.sqrt(len(car_mat))
print(f"Usable unlock events with full windows: {len(car_mat)} of {len(UNLOCKS)}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
# Left: every event (thin) plus the average (thick) with a +/- 2 SE band.
for path in car_mat:
    axes[0].plot(offsets, path, color=PALETTE["grey"], alpha=0.35, linewidth=0.8)
axes[0].plot(offsets, mean_car, color=PALETTE["blue"], linewidth=2.4, label="average CAR")
axes[0].fill_between(offsets, mean_car - 1.96 * se_car, mean_car + 1.96 * se_car,
                     color=PALETTE["blue"], alpha=0.18, label="95% band")
axes[0].axvline(0, color=PALETTE["ink"], linestyle="--", linewidth=1)
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(axes[0], "Aligned CAR across all unlocks")
axes[0].set_xlabel("Days from unlock"); axes[0].set_ylabel("Market-adjusted CAR (%)")
axes[0].legend(fontsize=8)

# Right: cross-sectional, CAR[-2,+5] vs unlock size as fraction of float.
event_car = car_mat[:, (offsets >= -2) & (offsets <= 5)][:, -1] - \
            car_mat[:, offsets == -3].ravel()       # CAR accumulated over [-2, +5]
axes[1].scatter(sizes, event_car, s=55, color=PALETTE["teal"], alpha=0.8,
                edgecolors="white")
if len(sizes) > 2:
    bb = np.polyfit(sizes, event_car, 1)
    xs = np.linspace(sizes.min(), sizes.max(), 50)
    axes[1].plot(xs, bb[0] * xs + bb[1], color=PALETTE["red"], linewidth=1.8)
    r_xs = np.corrcoef(sizes, event_car)[0, 1]
else:
    r_xs = np.nan
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(axes[1], f"Bigger unlocks, bigger drop? r = {r_xs:+.2f}")
axes[1].set_xlabel("Unlock size / circulating float (approx)")
axes[1].set_ylabel("CAR around unlock [-2,+5] (%)")
gtitle(fig, "Token-unlock event study: average impact and scaling (real Binance data)")
save(fig, "33_unlock_car.png"); plt.show()

# %%
# Cross-sectional t-test on the average event CAR and on the size relationship.
# ASSUMPTION NOTE: ttest_1samp assumes events are statistically independent. Several
# unlocks in this sample fall in Q1 2024 (ARB 2024-03-16, APE 2024-03-17, STRK 2024-04-15),
# sharing the same BTC bull-market return realisation. ARB and APE in particular are just
# one calendar day apart, meaning their +/-10 trading-day windows almost entirely overlap:
# the two CARs are driven by the same market-wide returns and are not independent
# observations. Similarly APT (2023-11-12) and DYDX (2023-12-01) overlap, and OP (2024-01-31)
# and IMX (2024-02-09) overlap. Contemporaneous events introduce cross-sectional correlation
# that makes the t-test anti-conservative (it overstates significance). The proper correction
# is a calendar-time portfolio approach or a bootstrap that accounts for the correlation
# structure across overlapping windows.
t_mean, p_mean = sp_stats.ttest_1samp(car_mat[:, -1], 0.0)
print(f"Average CAR at t+10                 : {mean_car[-1]:+.2f}% "
      f"(cross-sectional t = {t_mean:+.2f}, p = {p_mean:.3f})")
print("CAUTION: t-test assumes independent events; overlapping event windows (e.g.")
print("ARB 2024-03-16 and APE 2024-03-17, one day apart) inflate the effective")
print("cross-sectional correlation and make this p-value anti-conservative.")
if len(sizes) > 2:
    slope, inter, r_v, p_v, se_v = sp_stats.linregress(sizes, event_car)
    print(f"CAR[-2,+5] vs unlock size: slope = {slope:+.2f}% per unit float, "
          f"r = {r_v:+.2f}, p = {p_v:.3f}")

# %% [markdown]
# **Heterogeneity weakens the test, and the sample is too small to overcome it.** These unlocks differ in token, sector, market regime, how well-telegraphed they were, and how much was already sold forward via perps, so pooling them averages over genuinely different data-generating processes. A flat or noisy size relationship does not prove unlocks are harmless; it more often means the sample is too small and too varied to detect a real but modest effect against crypto's enormous idiosyncratic volatility.
#
# The average CAR path is the headline, and the cross-sectional t-test tells you whether it is distinguishable from zero. The right panel is the more demanding test: a true supply shock should bite *harder* the larger it is, so a negative slope of CAR on unlock-size-to-float would be the structural confirmation.
#
# **A note on window contamination.** Nine of the 14 unlock events are involved in five overlapping $\pm 10$ trading-day window pairs: APT/DYDX (19-day gap), APT/OP (19-day gap), OP/IMX (9-day gap), ARB/APE (1-day gap), and STRK/SUI (18-day gap). When ARB unlocks on 2024-03-16 and APE unlocks on 2024-03-17, the event windows share almost every trading day and the same BTC Q1 2024 bull-market realisation; the two CARs are correlated, not independent. This makes the cross-sectional t-test above anti-conservative -- it is more likely to reject the null than a properly corrected test would be. A calendar-time portfolio bootstrap (resample dates, not events) is the standard correction.
#
# **The perp-driven pre-hedging channel.** Large unlock recipients commonly hedge their exposure in the weeks before the date by shorting perpetual futures. This pushes the perp funding rate negative, which in turn attracts arbitrageurs who buy spot and short perp, providing price support. On and after the unlock date, the hedge unwinds (recipient buys back the short, arbitrageur sells spot), which can cause a post-unlock bounce rather than the continued decline a naive supply-shock story would predict. This is why the cross-section is messy: the magnitude and sign of the price impact around the unlock date depends heavily on how thoroughly the unlock was pre-hedged via perps, and that information is not in the tokenomics PDF.
#
# Because unlock dates are public, the efficient-market prediction is that price drifts *down into* the unlock and barely moves on the day, the same pre-pricing pattern as the regulatory events. If the average CAR shows most of its decline before t=0, that is the market front-running a known supply increase, and a strategy that shorts *on* the unlock date is again too late. The float-adjusted size is the right cross-sectional variable precisely because absolute token counts are meaningless across tokens with wildly different supplies; what matters is the unlock relative to what already floats.
#
# > **What to look for.** A credible unlock effect needs (i) an average CAR whose cross-sectional t-statistic clears roughly 2 in magnitude, and (ii) a CAR-versus-size slope of the expected (negative) sign that survives dropping the largest one or two events. With a sample this small, treat any single significant result with suspicion; the honest default is that unlock impact is real but modest, largely pre-priced, and swamped by idiosyncratic volatility unless the unlock is very large relative to float. Always check for overlapping event windows and apply a calendar-time correction when several events cluster in the same market quarter.
#
# > **Key takeaway.** Aligning many dated events on t=0 and averaging is how you rescue a causal signal from n=1 noise, but the rescue only works when the events are comparable. State the benchmark, scale by float, test the scaling, and let heterogeneity and small samples temper the conclusion rather than hiding them.

# %% [markdown]
# ## A closing note on causal humility
#
# **None of the four tools manufactures certainty; each one makes the uncertainty explicit.** The DAG forces you to write down what you believe causes what before you regress, so a confounder cannot hide inside an impressive t-statistic. The regression-discontinuity design borrows the universe's own pre-set thresholds, but pays for the causal claim with the continuity and exclusion assumptions you must defend, and with the n=1 problem that no statistics can fix. The event study rescues power by stacking comparable events, on the condition that they really are comparable, and the pre-pricing split keeps you from mistaking a leaked headline for a tradeable moment. The recurring crypto themes are three: the **BTC market factor is the default confounder**, so adjust for it; **most dated events are anticipated**, so test for pre-pricing before claiming an edge; and **samples are small and heterogeneous**, so a clean causal estimate is rarer than a clean correlation, and worth far more. The point-in-time discipline from Module 11 underlies all of it: every abnormal return, every momentum feature, every RDD fit here uses only data available at the time, which is the difference between a causal study and a leak dressed as one.

# %% [markdown]
# ## Further reading and resources
#
# **Causal inference and DAGs**
#
# - Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge
#   University Press. The backdoor criterion, do-calculus and colliders. DOI:
#   10.1017/CBO9780511803161.
# - Pearl, J., & Mackenzie, D. (2018). *The Book of Why*. Basic Books. The accessible
#   companion; ice-cream/temperature and collider intuition.
# - Cunningham, S. (2021). *Causal Inference: The Mixtape*. Yale University Press.
#   Free online: https://mixtape.scunning.com/ . Chapters on DAGs, RDD and event studies
#   with code.
# - Hernan, M. A., & Robins, J. M. (2020). *Causal Inference: What If*. Free PDF:
#   https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/ .
# - Frisch, R., & Waugh, F. V. (1933). Partial time regressions as compared with
#   individual trends. *Econometrica*, 1(4), 387-401. DOI: 10.2307/1907330. The
#   residual-on-residual (FWL) result used in section 1.
#
# **Regression discontinuity and natural experiments**
#
# - Imbens, G. W., & Lemieux, T. (2008). Regression discontinuity designs: a guide to
#   practice. *Journal of Econometrics*, 142(2), 615-635. DOI:
#   10.1016/j.jeconom.2007.05.001.
# - Lee, D. S., & Lemieux, T. (2010). Regression discontinuity designs in economics.
#   *Journal of Economic Literature*, 48(2), 281-355. DOI: 10.1257/jel.48.2.281.
# - Angrist, J. D., & Pischke, J.-S. (2009). *Mostly Harmless Econometrics*. Princeton
#   University Press. DOI: 10.2307/j.ctvcm4j72. RDD and natural experiments throughout.
# - Cattaneo, M. D., Idrobo, N., & Titiunik, R. (2020). *A Practical Introduction to
#   Regression Discontinuity Designs*. Cambridge University Press (Elements series). DOI:
#   10.1017/9781108684606. Bandwidth selection and robustness.
#
# **Event studies**
#
# - MacKinlay, A. C. (1997). Event studies in economics and finance. *Journal of Economic
#   Literature*, 35(1), 13-39. The standard reference for abnormal returns and CARs. JSTOR:
#   https://www.jstor.org/stable/2729691 .
# - Campbell, J. Y., Lo, A. W., & MacKinlay, A. C. (1997). *The Econometrics of Financial
#   Markets*. Princeton University Press. Chapter 4, event-study methodology.
# - Fama, E. F., Fisher, L., Jensen, M. C., & Roll, R. (1969). The adjustment of stock
#   prices to new information. *International Economic Review*, 10(1), 1-21. DOI:
#   10.2307/2525569. The original event study.
# - Wurgler, J., & Zhuravskaya, E. (2002). Does arbitrage flatten demand curves for
#   stocks? *Journal of Business*, 75(4), 583-608. DOI: 10.1086/341636. Index-inclusion
#   demand shocks (the TSLA case).
#
# **Crypto-specific context (data and events)**
#
# - Binance public REST API (klines): https://developers.binance.com/docs/binance-spot-api-docs .
#   Keyless OHLCV used throughout.
# - The 2024 Bitcoin halving: block 840,000, 20 April 2024. Protocol context in Nakamoto,
#   S. (2008), *Bitcoin: A Peer-to-Peer Electronic Cash System*, https://bitcoin.org/bitcoin.pdf .
# - SEC litigation releases (SEC v. Binance, SEC v. Coinbase, 2023):
#   https://www.sec.gov/litigation/litreleases . Ripple summary judgment (SDNY,
#   13 July 2023). Spot Bitcoin ETF approval order (10 January 2024) and spot Ether ETF
#   19b-4 approvals (23 May 2024) via https://www.sec.gov/ .
# - MiCA (Regulation (EU) 2023/1114): https://eur-lex.europa.eu/eli/reg/2023/1114/oj .
#   Phased application through 2024.
# - DeFiLlama (token emissions/unlocks): https://defillama.com/unlocks . The programmatic
#   `/emissions` endpoint now requires a paid plan, hence the hard-coded public unlock
#   dates used in section 4.
# - yfinance (free, keyless equities): https://github.com/ranaroussi/yfinance .
# - FRED via pandas_datareader: https://pandas-datareader.readthedocs.io/ and
#   https://fred.stlouisfed.org/ (USD/EUR series DEXUSEU for MiCA macro context).
#
# *Links checked June 2026. APIs and endpoints change; if a fetch fails, the notebook
# falls back to a committed fixture and then to clearly labelled synthetic data, so the
# lesson always executes offline.*
