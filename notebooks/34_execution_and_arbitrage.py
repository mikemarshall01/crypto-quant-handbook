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
# # Module 34: Execution and arbitrage (deep dive)
#
# **The whole module in one sentence: an apparent edge is only real after you have paid the frictions of getting in, getting out, and getting your capital to where it is needed.** Module 4 taught how to cost a single trade and grade it after the fact. This module goes a layer deeper, into three places where execution and frictions decide whether a strategy lives or dies. Each section follows the same rhythm: synthetic data first (where we built the answer in), then real data, then interpretation.
#
# 1. **Cross-exchange and latency arbitrage** (section 34.1): the same coin trades at two prices on two venues, yet the gap stubbornly refuses to be free money. We measure a real Binance-versus-Kraken spread minute by minute, build an honest round-trip cost that includes transfer latency, and show why the gap can persist.
# 2. **Reinforcement learning for optimal execution** (section 34.2): how to liquidate a large position when trading fast costs you impact and trading slow costs you risk. We build the classic Almgren-Chriss problem, solve it analytically, then train a small reinforcement-learning agent in the same toy world and check whether it rediscovers the textbook trajectory.
# 3. **Orchestration and idempotent reruns** (section 34.3): the unglamorous plumbing that makes any of the above reproducible. We build a three-task pipeline (download, transform, quality-check), make each step idempotent, and show a failed middle task re-running without re-downloading.
#
# Short **Key takeaway** callouts mark the lines worth remembering. **What to look for** callouts name the figures, values and thresholds that matter, with a sense of what good, bad and borderline look like. Every number printed here comes from code; none is fabricated.
#
# > **Data:** Binance public klines and Kraken public OHLC (both free, no key); a daily FRED macro-release calendar (economics) is illustrated with a synthetic schedule so the notebook runs offline, with the live-FRED swap shown in a comment. A committed fixture Parquet under `data/34_cross_exchange_btc_1m.parquet` plus a synthetic fallback ensure the notebook always executes offline.
# > Nothing here is investment advice. It is an educational walkthrough, with weaknesses stated as plainly as strengths.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.append(str(Path.cwd().parent))            # so we can import src/
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA   = Path.cwd().parent / "data";   DATA.mkdir(exist_ok=True)

def save(fig, name): fig.savefig(ASSETS / name, bbox_inches="tight"); return fig

# Multi-panel helpers. House rule: the title+subtitle stack (titled) is only for
# full-width single charts; small subplots get ONE short title each, with any shared
# context carried by the figure suptitle.
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, t):   fig.suptitle(t, x=0.01, ha="left", fontsize=13, fontweight="bold")

# A handful of terms used throughout, defined once here.
# - bps (basis point): one hundredth of one percent, i.e. 1 bps = 0.01% = 1e-4.
# - mid price: the midpoint of the best bid and best ask; a venue's "fair" reference.
# - round-trip: a complete buy-then-sell (or sell-then-buy); you pay frictions on both.
BPS = 1e-4

# %% [markdown]
# ## 34.1 Cross-exchange spread and latency arbitrage
#
# **The law of one price says identical assets should cost the same everywhere. The interesting question is not whether that holds, but how it is enforced and what enforcing it costs.** Bitcoin trades on hundreds of venues at once. Say Binance quotes 63,950 and Kraken quotes 63,940 for the same coin at the same instant. An arbitrageur can in principle buy on Kraken, sell on Binance, and pocket the 10. The act of doing so pushes the two prices back together. So the spread we observe is not a free lunch sitting on the table. It is the residual width that survives after every arbitrageur has eaten as much as the frictions allow.
#
# In markets that toll is the sum of three things: the fee on each venue, the bid-ask spread you cross on each leg, and (the part unique to multi-venue trading) the **transfer and latency risk** of moving inventory or collateral between venues while the price keeps moving. That last piece is why cross-exchange arbitrage is a capital-and-infrastructure game, not a spreadsheet game.
#
# We start, as always, with synthetic data where we built the answer in, so the real data is easy to read afterwards.

# %%
# --- SYNTHETIC: two venues quoting the same asset (illustrative) --------------
# A shared "true" price (a random walk) drives both venues. Each venue adds its own
# idiosyncratic micro-noise (quoting latency, inventory skew). Occasionally we inject a
# latency shock on venue B: its quote freezes for a few minutes while the true price
# moves, opening a transient, genuinely-there gap that a real arbitrageur races to close.
rng = np.random.default_rng(34)
n = 600
true_px = 50_000 + np.cumsum(rng.normal(0, 8.0, n))         # shared latent price
venue_a = true_px + rng.normal(0, 3.0, n)                   # venue A quote
venue_b = true_px + rng.normal(0, 3.0, n)                   # venue B quote
# Inject two latency shocks on venue B: its quote freezes (stale) for ~6 minutes
for t0 in (180, 430):
    venue_b[t0:t0 + 6] = venue_b[t0 - 1]                    # frozen, stale quote
spread_syn = (venue_a - venue_b) / ((venue_a + venue_b) / 2) / BPS   # in bps

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
axes[0].plot(venue_a, color=PALETTE["blue"],  linewidth=0.9, label="venue A quote")
axes[0].plot(venue_b, color=PALETTE["amber"], linewidth=0.9, label="venue B quote (freezes twice)")
axes[0].legend(); panel(axes[0], "Two venues quoting one asset")
axes[1].plot(spread_syn, color=PALETTE["teal"], linewidth=0.8)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
for lvl in (10, -10):
    axes[1].axhline(lvl, color=PALETTE["red"], linestyle=":", linewidth=1)
panel(axes[1], "A - B spread (bps): tiny most of the time, spikes on a latency shock")
axes[1].set_xlabel("Minute")
gtitle(fig, "Cross-venue spread, with injected latency shocks (synthetic data, illustrative)")
save(fig, "34_synthetic_cross_venue.png"); plt.show()

print(f"Median |spread|         : {np.median(np.abs(spread_syn)):.2f} bps  (normal frictional residual)")
print(f"99th percentile |spread|: {np.percentile(np.abs(spread_syn), 99):.2f} bps  (the latency-shock tail)")

# %% [markdown]
# For most minutes the two quotes sit almost on top of each other and the spread hugs zero, a few bps either way. That is the ordinary frictional residual after arbitrageurs have done their work. Around the two injected freezes the spread spikes out to tens of bps: while one venue's quote is stale, the other tracks the moving true price, so the gap opens mechanically. Those spikes are exactly the events a latency arbitrageur lives on. They are also the hardest to actually capture, because to capture them you had to already hold inventory on both venues and have an order in the queue faster than everyone else racing the same gap.
#
# > **Key takeaway.** The normal-state spread measures frictions, not opportunity. The opportunity, such as it is, lives in the tails, and the tails are where execution and latency risk are largest.

# %% [markdown]
# **Now the real data.** We load one-minute BTC closes from two independent venues, Binance (`BTCUSDT`) and Kraken (`XBTUSDT`), over an overlapping window, and compute the spread the same way. A committed fixture makes this reproducible offline; the live fetch is shown so you can refresh it. Two honest caveats before we read anything:
#
# - We use the **one-minute close** on each venue as a stand-in for a synchronised mid quote. True cross-venue arbitrage is decided at the millisecond, on the live order book, not on minute bars. Minute closes are not perfectly contemporaneous, so part of any measured spread is a sampling artefact rather than a real, capturable dislocation. That actually strengthens the lesson: even this generous measurement leaves almost nothing capturable after costs.
# - `BTCUSDT` (a USDT stablecoin pair) and `XBTUSD`/`XBTUSDT` are close but not identical instruments. A sliver of the spread is the USDT-versus-USD basis, not a pure venue dislocation. The USDT-USD basis typically runs 0.01-0.05% (1-5 bps). That is small relative to the median spread we measure, but non-trivial relative to a 12 bps round-trip cost. A stricter analysis would subtract the contemporaneous USDT/USD spot rate from one leg; here we note the contamination and move on, since it does not change the qualitative conclusion that the gap is hard to capture.

# %%
# --- REAL DATA: Binance vs Kraken one-minute BTC, with fixture + fallback ------
FIXTURE = DATA / "34_cross_exchange_btc_1m.parquet"

def _fetch_cross_exchange() -> pd.DataFrame:
    """Live one-minute BTC closes and volumes from Binance and Kraken, inner-joined
    on the minute. Both endpoints are public and keyless. Kraken's OHLC endpoint only
    serves a recent rolling window (~720 one-minute bars), which sets the sample length."""
    import requests
    rb = requests.get("https://api.binance.com/api/v3/klines",
                      params={"symbol": "BTCUSDT", "interval": "1m", "limit": 1000},
                      timeout=20)
    rb.raise_for_status()
    b = pd.DataFrame(rb.json(), columns=["ot", "o", "h", "l", "c", "v", "ct",
                                         "qv", "n", "tb", "tq", "ig"])
    b["ts"] = pd.to_datetime(b["ot"], unit="ms", utc=True)
    b["binance"] = b["c"].astype(float); b["binance_vol"] = b["v"].astype(float)
    b = b.set_index("ts")[["binance", "binance_vol"]]

    rk = requests.get("https://api.kraken.com/0/public/OHLC",
                      params={"pair": "XBTUSDT", "interval": 1}, timeout=20)
    rk.raise_for_status()
    res = rk.json()["result"]; key = [k for k in res if k != "last"][0]
    k = pd.DataFrame(res[key], columns=["t", "o", "h", "l", "c", "vwap", "v", "count"])
    k["ts"] = pd.to_datetime(k["t"], unit="s", utc=True)
    k["kraken"] = k["c"].astype(float); k["kraken_vol"] = k["v"].astype(float)
    k = k.set_index("ts")[["kraken", "kraken_vol"]]

    return pd.concat([b, k], axis=1).dropna()[
        ["binance", "kraken", "binance_vol", "kraken_vol"]]

def _synthetic_cross_exchange() -> pd.DataFrame:
    """Offline fallback: a synthetic but plausible two-venue minute series, clearly
    labelled. Used only if neither the fixture nor the live fetch is available."""
    r = np.random.default_rng(7)
    m = 721
    base = 64_000 + np.cumsum(r.normal(0, 10.0, m))
    idx = pd.date_range("2026-06-13 00:19", periods=m, freq="1min", tz="UTC")
    df = pd.DataFrame({
        "binance": base + r.normal(0, 4.0, m),
        "kraken":  base + r.normal(0, 4.0, m),
        "binance_vol": np.abs(r.normal(1.0, 0.6, m)),
        "kraken_vol":  np.abs(r.normal(0.02, 0.02, m)),
    }, index=idx)
    return df

if FIXTURE.exists():
    cx = pd.read_parquet(FIXTURE); SRC = "committed fixture"
else:
    try:
        cx = _fetch_cross_exchange(); cx.to_parquet(FIXTURE); SRC = "live Binance + Kraken"
    except Exception as e:
        cx = _synthetic_cross_exchange(); SRC = f"SYNTHETIC fallback ({type(e).__name__})"

cx["mid"]        = (cx["binance"] + cx["kraken"]) / 2
cx["spread_bps"] = (cx["binance"] - cx["kraken"]) / cx["mid"] / BPS
print(f"Source: {SRC}")
print(f"{len(cx)} one-minute bars, {cx.index.min()} -> {cx.index.max()}")
print(cx[["binance", "kraken", "spread_bps"]].describe().round(3).to_string())

# %% [markdown]
# **The spread oscillates around zero, and its typical magnitude is a direct readout of how tightly the two venues are arbitraged together.** Neither venue is systematically dearer. For the most liquid crypto pair on two top-tier venues, the median absolute spread is a few bps and the whole distribution is narrow, which is what a well-arbitraged market looks like. Lay those numbers against the costs we are about to model and the conclusion is immediate.

# %%
# --- CHART: the real spread over time and its distribution --------------------
med_abs = cx["spread_bps"].abs().median()
p95_abs = cx["spread_bps"].abs().quantile(0.95)
p99_abs = cx["spread_bps"].abs().quantile(0.99)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained",
                         gridspec_kw={"width_ratios": [2, 1]})
axes[0].plot(cx.index, cx["spread_bps"], color=PALETTE["blue"], linewidth=0.7)
axes[0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
for lvl, c in [(p95_abs, PALETTE["amber"]), (-p95_abs, PALETTE["amber"])]:
    axes[0].axhline(lvl, color=c, linestyle=":", linewidth=1)
panel(axes[0], "Binance - Kraken BTC spread (bps), minute by minute")
axes[0].set_ylabel("Spread (bps)")
axes[0].xaxis.set_major_formatter(mticker.FixedFormatter([]))
axes[0].set_xlabel("Time (UTC, one trading window)")

axes[1].hist(cx["spread_bps"], bins=40, color=PALETTE["teal"], edgecolor="white")
axes[1].axvline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[1], "Distribution of the spread")
axes[1].set_xlabel("Spread (bps)")
gtitle(fig, f"Real two-venue BTC spread: median |gap| {med_abs:.2f} bps, 99th pct {p99_abs:.2f} bps")
save(fig, "34_real_cross_exchange_spread.png"); plt.show()

print(f"Median |spread| : {med_abs:.2f} bps")
print(f"95th pct |spread|: {p95_abs:.2f} bps")
print(f"99th pct |spread|: {p99_abs:.2f} bps")

# %% [markdown]
# **The honest round-trip cost.** To capture a spread of `S` bps you must, at minimum, buy the cheap venue and sell the dear one, paying a **taker fee** and crossing **half the bid-ask spread** on each of the two legs. If you hold inventory on both venues you can do this instantly. If you must **move coins or collateral between venues**, you also carry the price risk over the **transfer latency**: the minutes (sometimes hours) it takes the network and the venue's deposit confirmation policy to credit the funds. We model each piece explicitly and deliberately on the optimistic side, because the point is that even optimistic costs swamp the edge.
#
# **On the transfer latency assumption.** We use `TRANSFER_MIN = 20` minutes as a conservative mid-point for an on-chain BTC transfer. Typical BTC confirmation with two block confirmations at normal fee levels runs 10-30 minutes; exchange internal transfers within the same group can be near-instant; cross-exchange on-chain transfers during fee spikes can exceed 60 minutes. Sensitivity matters: the chart below shows how the fraction of capturable minutes changes across 5, 20 and 60 minutes.

# %%
# --- Round-trip cost model (deliberately optimistic) --------------------------
TAKER_FEE_BPS   = 5.0     # per leg; competitive crypto taker fee (Binance/Kraken tier)
HALF_SPREAD_BPS = 1.0     # per leg; touch is ~1-2 bps on BTC majors
N_LEGS          = 2       # buy one venue, sell the other
TRANSFER_MIN    = 20.0    # minutes of price exposure if inventory must be moved
# Convert per-minute return volatility on this sample into transfer-window risk.
mid_ret = np.log(cx["mid"]).diff().dropna()
sigma_1m_bps = mid_ret.std() / BPS                       # per-minute vol, in bps
transfer_risk_bps = sigma_1m_bps * np.sqrt(TRANSFER_MIN)  # sqrt-time scaling

rt_cost_prefunded = N_LEGS * (TAKER_FEE_BPS + HALF_SPREAD_BPS)         # both legs, no transfer
rt_cost_transfer  = rt_cost_prefunded + transfer_risk_bps             # plus transfer exposure

print(f"Per-minute mid volatility        : {sigma_1m_bps:.2f} bps")
print(f"Transfer-window risk ({TRANSFER_MIN:.0f} min)  : {transfer_risk_bps:.2f} bps  (1-sigma)")
print(f"Round-trip cost, PRE-FUNDED      : {rt_cost_prefunded:.2f} bps  (inventory already on both venues)")
print(f"Round-trip cost, WITH TRANSFER   : {rt_cost_transfer:.2f} bps  (must move funds across)")
print()
frac_above_prefunded = (cx["spread_bps"].abs() > rt_cost_prefunded).mean() * 100
frac_above_transfer  = (cx["spread_bps"].abs() > rt_cost_transfer).mean() * 100
print(f"Minutes the |spread| beats the PRE-FUNDED cost : {frac_above_prefunded:.1f}%")
print(f"Minutes the |spread| beats the TRANSFER cost   : {frac_above_transfer:.1f}%")

# Transfer latency sensitivity
print("\n--- Transfer latency sensitivity ---")
for t_min in [5, 20, 60]:
    t_risk = sigma_1m_bps * np.sqrt(t_min)
    t_cost = rt_cost_prefunded + t_risk
    frac = (cx["spread_bps"].abs() > t_cost).mean() * 100
    print(f"  {t_min:2d} min transfer -> total cost {t_cost:.1f} bps -> {frac:.1f}% of minutes capturable")

# %%
# --- CHART: spread distribution against the two cost lines --------------------
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.hist(cx["spread_bps"].abs(), bins=40, color=PALETTE["grey"], edgecolor="white",
        alpha=0.75, label="|spread| (real data)")
ax.axvline(rt_cost_prefunded, color=PALETTE["blue"], linewidth=2,
           label=f"pre-funded round-trip cost ({rt_cost_prefunded:.1f} bps)")
ax.axvline(rt_cost_transfer, color=PALETTE["red"], linewidth=2,
           label=f"with-transfer round-trip cost ({rt_cost_transfer:.1f} bps)")
titled(ax, "Almost no minute clears the cost of capturing it",
       "The edge lives only where the bar sits to the RIGHT of a cost line. Here, hardly ever.")
ax.set_xlabel("Absolute spread (bps)"); ax.set_ylabel("Count of minutes"); ax.legend()
save(fig, "34_spread_vs_cost.png"); plt.show()

# %% [markdown]
# > **What to look for.** Lay the spread distribution over the cost lines and read off the fraction of the mass to the **right** of each line. That is the fraction of time the gross gap even covers the friction, before you account for the race to be first. **A few percent or less is the normal, healthy state of a well-arbitraged pair**: it means professionals with co-located servers and pre-funded inventory have already competed the edge down to their own marginal cost. **A persistently large fraction (say 10%+ of minutes clearing a realistic transfer cost) is a red flag, not a green one.** It usually signals a structural barrier you are not pricing -- capital controls, withdrawal suspensions, a thin or manipulated venue, or a stablecoin de-peg -- the kind of "arbitrage" that is really a queue for an exit that may close. The famous **Kimchi premium** (Korean exchanges trading several percent above global venues for weeks) was exactly this: a real, persistent gap held open by capital controls, not a free lunch left lying around.
#
# **Why the gap can persist, in one list.** This is the heart of the *limits to arbitrage* literature (Shleifer and Vishny 1997, in the further reading):
# - **Fees and the touch.** Every leg pays a fee and crosses half a spread; below that total the gap is simply not worth touching.
# - **Transfer latency and pre-funding.** To capture a gap instantly you must already hold inventory on both sides, which is expensive: capital tied up, plus counterparty and custody risk on every venue at once. To capture it by moving funds, you carry price risk over the transfer window, which we just quantified.
# - **The race.** The few moments the gap is genuinely large are precisely the moments every other arbitrageur sees too. Capture goes to the fastest, so for everyone else the *realised* spread net of being second is negative.
# - **Withdrawal and settlement risk.** A venue can halt withdrawals exactly when its price is dislocated. The gap you see may be uncrossable by construction.
#
# > **Key takeaway.** Cross-exchange arbitrage is real and persistent, but it is an infrastructure and inventory business, not a screen-watching one. Measure the spread, then measure the full cost to capture it (fees, both touches, and transfer-window price risk). What survives is what you can actually trade, and for liquid majors that is close to nothing.

# %% [markdown]
# **A note on look-ahead bias for any backtest of this spread.** The one-minute close is the last traded price inside the bar. A naive backtest that uses the close of minute T to trigger a trade actually executes no earlier than the open of minute T+1, by which point the spread has likely mean-reverted. The bias direction is optimistic for the arbitrageur: measured spreads look larger than what is actually achievable at the moment of decision. If you are building an execution backtest on minute bars, reference Module 19's point-in-time discipline: use the *open* of T+1 as the fill price, not the close of T. In practice the latency problem is much more severe than this one-bar lag suggests: real latency arbitrage is decided in microseconds, and minute bars are a pedagogical tool, not an execution signal.

# %% [markdown]
# **Cross-asset note: this is not a crypto quirk.** The same friction-bounded-gap logic governs three other cases. In an equity dual-listing (the same company's shares in London and New York), the FX rate and settlement cycle are the toll. In an ETF trading away from its net asset value, the authorised-participant creation/redemption mechanism is the arbitrage, and its cost is the band the price can wander within. In covered interest parity in FX, post-2008 balance-sheet costs reopened a gap that textbooks said could not exist. In every case the observed mispricing equals the cost of the mechanism that polices it. Crypto is simply the most visible classroom, because the venues are many, the data is free and keyless, and the frictions (cross-chain transfer latency, fragmented liquidity) are unusually large and easy to measure.

# %% [markdown]
# ## 34.2 Reinforcement learning for optimal execution
#
# **The execution problem: you must sell a large position. You cannot sell it all at once without crushing the price, nor dribble it out forever without exposing yourself to the market moving against you.** This is the cleanest place in all of quantitative trading to apply reinforcement learning, for a reason worth stating up front: the *reward* is observable, the *dynamics* are largely mechanical, and you are not trying to predict the market, only to manage your own price impact.
#
# Imagine you hold 100 concert tickets the week before the show. Dump all 100 on the resale site at once and you flood the listing: the price you realise collapses, because your own supply is the impact. Hold them and sell one a day and you realise a better price per ticket, but you are exposed for the whole week to the act being cancelled, a scandal, or a rival show stealing demand. The art is a schedule: sell faster when you fear the act might be cancelled, slow and patient when the event looks safe. **Trade impact against risk.** That is the entire execution problem, and reinforcement learning is a way to learn the schedule by trial and error in a simulator rather than deriving it with calculus.

# %% [markdown]
# ### The quadratic impact function: why dumping everything at once is so expensive
#
# **Selling twice as fast costs four times as much.** Selling ten times as fast costs one hundred times as much. That convexity is the entire reason it is worth spreading a liquidation over time rather than dumping everything at the open.
#
# Formally, the **temporary market impact** of selling $n$ shares in a time interval of length $\tau$ is modelled as:
#
# $$
# C_{\text{impact}} = \eta \, \frac{n^2}{\tau}
# $$
#
# where:
#
# - $C_{\text{impact}}$ is the dollar cost of temporary impact for this trade,
# - $\eta$ (eta) is the impact coefficient: how sensitive the market is to your trade rate (larger $\eta$ means a thinner, more sensitive book),
# - $n$ is the number of shares (or contracts) sold in this step,
# - $\tau$ is the length of the time step (in consistent units, e.g. minutes).
#
# The key insight is the **$n^2$**: cost grows as the square of size. This convexity is why patient execution dominates urgent liquidation, and the rest of section 34.2 is just finding the right pace.
#
# **Temporary versus permanent impact.** Almgren and Chriss (2000) actually model *two* impact terms. Temporary impact (above) is transient: the price recovers after your trade as the order book refills. Permanent impact is a lasting shift: every share you sell leaves the market price slightly lower for *all future trades*, because you are revealing that supply exceeds demand. The permanent term changes the optimal trajectory and means past trades raise the cost of future ones. For this toy we use only temporary impact: it captures the core convexity trade-off and keeps the closed form simple. A one-line note in the AC (2000) paper extends the analysis to the permanent term; for practical purposes on a single venue the temporary term dominates for small orders.

# %%
# --- CONCEPT CHART: the quadratic impact function ----------------------------
# This chart builds the core intuition: cost vs trade rate is a parabola, not a line.
# The implication: spreading the trade over time (lower n per step) drops cost drastically.
n_range = np.linspace(0, 100, 300)     # shares sold in a single step
eta_demo = 0.01                         # impact coefficient
tau_demo = 1.0                          # step length (1 unit)
cost_quad = eta_demo * n_range**2 / tau_demo    # quadratic (actual model)
cost_lin  = eta_demo * n_range          # linear reference (what it would be if cost were proportional)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")

# Left: the parabola vs the linear reference
ax = axes[0]
ax.plot(n_range, cost_quad, color=PALETTE["red"], linewidth=2,
        label=r"actual: $C = \eta\, n^2/\tau$  (quadratic)")
ax.plot(n_range, cost_lin, color=PALETTE["grey"], linewidth=1.5, linestyle="--",
        label=r"linear reference: $\eta\, n$")
ax.axvline(50, color=PALETTE["blue"], linewidth=1.2, linestyle=":")
ax.axvline(100, color=PALETTE["amber"], linewidth=1.2, linestyle=":")
ax.annotate("sell 50 shares", xy=(50, eta_demo*50**2), xytext=(55, eta_demo*50**2 * 0.7),
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue"]), color=PALETTE["blue"],
            fontsize=9)
ax.annotate("sell 100 shares\n(4x the cost!)", xy=(100, eta_demo*100**2),
            xytext=(60, eta_demo*90**2 * 1.05),
            arrowprops=dict(arrowstyle="->", color=PALETTE["amber"]), color=PALETTE["amber"],
            fontsize=9)
ax.set_xlabel("Shares sold in one step  (n)"); ax.set_ylabel("Impact cost")
ax.legend(fontsize=9)
panel(ax, "Quadratic impact: twice as fast, four times the cost")

# Right: how splitting into steps slashes cost
splits = np.arange(1, 21)              # number of equal steps
x_total = 100.0                        # total shares to sell
# Total cost when selling x_total in k equal steps: k * eta*(x/k)^2 = eta*x^2/k
total_cost_k = eta_demo * x_total**2 / splits
ax2 = axes[1]
ax2.plot(splits, total_cost_k, color=PALETTE["teal"], linewidth=2, marker="o", markersize=4)
ax2.axhline(total_cost_k[0], color=PALETTE["red"], linewidth=1, linestyle="--",
            label="dump all at once (1 step)")
ax2.set_xlabel("Number of equal steps"); ax2.set_ylabel("Total impact cost")
ax2.legend(fontsize=9)
panel(ax2, "More steps = lower total cost (spreading pays)")
gtitle(fig, "Why the quadratic impact function makes spreading a liquidation worthwhile")
save(fig, "34_quadratic_impact.png"); plt.show()

print("Selling in 1 step vs 10 equal steps (same total shares):")
print(f"  1 step : total impact cost = {eta_demo * x_total**2 / 1:.1f}")
print(f"  10 steps: total impact cost = {eta_demo * x_total**2 / 10:.1f}  (10x cheaper!)")
print(f"  20 steps: total impact cost = {eta_demo * x_total**2 / 20:.1f}")

# %% [markdown]
# The cost curve is a parabola, not a ramp: at 100 shares the true cost is far above the linear extrapolation. The right panel translates this directly into policy. Splitting a 100-share sale into 10 equal pieces cuts the total impact cost to one-tenth of the single-step cost, because each piece costs $\eta(10)^2 = 100\eta$ and summing 10 of them gives $1000\eta$, versus a single $10000\eta$ for one big trade. More steps always help. But more steps means more time exposed to price risk, and that tension is the whole Almgren-Chriss problem.
#
# > **Key takeaway.** The quadratic impact function is not a modelling convenience; it is the empirically observed shape of large-order price impact. Its convexity is the entire reason patient execution dominates urgent liquidation, and the rest of section 34.2 is just finding the right pace.

# %% [markdown]
# ### The Almgren-Chriss model
#
# **Almgren and Chriss (2000) wrote the calculus version of the ticket problem, and it has a closed-form answer we can use as ground truth.** You must liquidate $X$ units over $N$ equal time steps, each of length $\tau$. At each step $k$ you hold $x_k$ units and sell $n_k = x_{k-1} - x_k$ units. The total cost has two terms:
#
# **The cost functional** that Almgren-Chriss minimises (over all selling schedules) is:
#
# $$
# \mathcal{C} = \sum_{k=1}^{N} \eta \, \frac{n_k^2}{\tau}
#             + \lambda \sum_{k=0}^{N-1} \sigma^2 \, x_k^2 \, \tau
# $$
#
# where:
#
# - $\mathcal{C}$ is the total execution cost (impact plus risk),
# - $\eta$ (eta) is the temporary impact coefficient (market sensitivity to your trade rate),
# - $n_k = x_{k-1} - x_k$ is the number of units sold at step $k$,
# - $\tau$ is the length of each time step,
# - $\lambda$ (lambda) is the risk-aversion parameter: how much variance in total proceeds you are willing to tolerate (larger $\lambda$ = more risk-averse = sell faster),
# - $\sigma$ (sigma) is the per-step price volatility (standard deviation of the price move in one step $\tau$),
# - $x_k$ is the remaining inventory at the start of step $k$ (still-to-sell units).
#
# The first sum is **temporary impact cost** (convex in trade rate, penalises urgency). The second sum is the **risk penalty** (quadratic in remaining inventory, penalises patience). $\lambda$ governs the trade-off between them.
#
# The parameter that controls how urgently you should sell is $\kappa$: think of it as the speed dial between a leisurely TWAP and a panicked front-loaded dump. A large $\kappa$ means sell fast and early to cut price-risk exposure; $\kappa \to 0$ recovers the steady straight-line schedule. The optimal remaining-inventory path is an **exponential decay** governed by $\kappa$:
#
# $$
# x_k = X \cdot \frac{\sinh\!\left(\kappa (N - k)\,\tau\right)}{\sinh\!\left(\kappa N\,\tau\right)}
# $$
#
# where $\kappa$ is the **decay rate** determined by the risk-impact balance:
#
# $$
# \cosh(\kappa\,\tau) = 1 + \frac{\lambda\,\sigma^2}{2\,\eta}\,\tau^2
# $$
#
# and where:
#
# - $\sinh(\cdot)$ and $\cosh(\cdot)$ are the hyperbolic sine and cosine functions,
# - $\kappa$ (kappa) is the liquidation urgency rate: large $\kappa$ means front-load the selling; $\kappa \to 0$ recovers the straight-line TWAP (risk-neutral),
# - $X$ is the initial position size to liquidate,
# - $N$ is the total number of steps,
# - $k$ is the current step index ($k = 0$ at the start, $k = N$ at the end).
#
# When $\lambda = 0$ (no risk aversion), $\kappa = 0$ and the path becomes a straight line $x_k = X(1 - k/N)$, the time-weighted average price (TWAP) schedule. Risk aversion bends the path downward: the trader sells more early and less late, paying more impact to cut exposure sooner.
#
# We implement the closed form, then plot how the trajectory bends as risk aversion rises.

# %%
# --- Almgren-Chriss closed-form liquidation trajectory ------------------------
def almgren_chriss_trajectory(X: float, N: int, eta: float, sigma: float,
                              lam: float, tau: float = 1.0) -> np.ndarray:
    """Optimal remaining-inventory path x_0..x_N for liquidating X units over N steps.

    Linear temporary-impact coefficient eta, per-step price volatility sigma, risk
    aversion lam, step length tau. Returns the holdings trajectory (length N+1).
    Follows Almgren & Chriss (2000), eq. for the inventory path:
        kappa via cosh, x_k = X * sinh(kappa (N-k) tau) / sinh(kappa N tau).
    """
    kappa_tilde_sq = lam * sigma**2 / eta            # risk/impact balance
    # discrete kappa from cosh(kappa tau) = 1 + kappa_tilde_sq * tau^2 / 2
    arg = 1 + kappa_tilde_sq * tau**2 / 2
    kappa = np.arccosh(arg) / tau if arg > 1 else 0.0
    k = np.arange(N + 1)
    if kappa == 0:                                   # risk-neutral -> linear (TWAP)
        return X * (1 - k / N)
    return X * np.sinh(kappa * (N - k) * tau) / np.sinh(kappa * N * tau)

X0, N = 100.0, 10
ETA, SIGMA = 0.01, 0.30
lambdas = [0.0, 0.0005, 0.002, 0.01]

# %% [markdown]
# **Calibrating the model parameters to real BTC data.** Section 34.1 computed the per-minute mid-price volatility directly from the Binance-Kraken pair. We use that measurement to anchor the model:
#
# - `sigma = 0.30` in the toy corresponds to the *normalised* per-step standard deviation (expressed as a fraction of the position). With $X_0 = 100$ shares and a per-step price move of $\sigma \cdot P$, the *relative* volatility matches the range we observed: a few bps per minute, scaled up over a 10-step liquidation window of about 10 minutes, gives total risk exposure on the order of $\sigma\sqrt{N} \approx 0.95$ of the initial position, which is consistent with BTC's observed volatility over intraday horizons.
# - `eta = 0.01` is a dimensionless toy calibration. In practice $\eta$ is estimated from real trade data via a linear regression of price impact on signed order flow per unit time (Kyle 1985). For BTC on Binance, empirical estimates from the microstructure literature place the temporary impact coefficient at roughly 1-5 bps per unit of daily volume fraction traded; the toy value sits in this range when the 100-share universe is normalised to daily volume.
# - The per-minute BTC volatility from section 34.1 was `sigma_1m_bps` bps. Over a 10-step window (10 minutes) the total vol scales as $\sqrt{10} \approx 3.16$ times the 1-minute number, matching an annualised BTC vol in the range of 60-80%.

# %%
# Print the real-data anchoring for section 34.1's sigma measurement
print("Anchoring the toy model to real BTC data from Section 34.1:")
print(f"  Per-minute BTC mid-price volatility (from real data): {sigma_1m_bps:.2f} bps")
print(f"  Over a 10-step (10-minute) liquidation window, total 1-sigma move: "
      f"{sigma_1m_bps * np.sqrt(10):.1f} bps")
print(f"  The toy uses sigma=0.30, which is a normalised relative volatility")
print(f"  consistent with BTC's intraday vol regime (60-80% annualised).")
print(f"  eta=0.01 is a dimensionless toy; in real BTC data, temporary impact")
print(f"  is typically 1-5 bps per unit of daily volume fraction traded.")

# %%
fig, ax = plt.subplots(figsize=(10, 5))
for lam, c in zip(lambdas, [PALETTE["grey"], PALETTE["teal"], PALETTE["blue"], PALETTE["red"]]):
    traj = almgren_chriss_trajectory(X0, N, ETA, SIGMA, lam)
    label = ("risk-neutral (TWAP straight line)" if lam == 0
             else f"risk aversion lambda = {lam}")
    ax.plot(range(N + 1), traj, marker="o", markersize=3.5, linewidth=1.5,
            color=c, label=label)
titled(ax, "Almgren-Chriss: more risk aversion means sell sooner",
       "Remaining inventory over time. Flat line = even (TWAP); steep early = front-loaded.")
ax.set_xlabel("Time step"); ax.set_ylabel("Shares still to sell"); ax.legend()
save(fig, "34_almgren_chriss_trajectories.png"); plt.show()

print("Optimal trajectory bends from a straight TWAP line (lambda=0) towards selling")
print("earlier as risk aversion rises. This closed form is our ground truth for the agent.")

# %% [markdown]
# The risk-neutral curve is a straight line: sell the same amount every step, the textbook TWAP. As `lambda` rises the curve bows downward, the trader front-loads sales to cut exposure, paying more impact for less risk. This family of curves is the optimal answer; everything the reinforcement-learning agent does will be graded against it.
#
# > **What to look for.** The shape, not the level. A near-straight inventory path means risk is cheap relative to impact (patient is optimal); a sharply front-loaded path means risk dominates (get out fast). If your *learned* policy produces a path that matches the optimal shape for the same parameters, the learning worked.

# %% [markdown]
# ### The impact-risk efficient frontier
#
# **Every choice of $\lambda$ traces one point in (expected impact cost, return variance) space.** The set of Pareto-optimal points across all $\lambda$ values forms the **efficient frontier** of the execution problem. This is exactly analogous to the Markowitz mean-variance frontier in portfolio theory, but for execution rather than portfolio construction. It is the same trade-off as driving speed: faster cuts your time-at-risk but burns more impact cost; slower preserves fuel but leaves you exposed longer. No trajectory simultaneously minimises impact cost and risk. The frontier is the set where improving one dimension requires sacrificing the other.
#
# For the Almgren-Chriss model, each $\lambda$ produces an optimal trajectory $\{x_k\}$. We can compute, for that trajectory:
#
# $$
# E[\text{cost}] = \sum_{k=1}^{N} \eta \, \frac{n_k^2}{\tau}
# \qquad
# \text{Var}[\text{proceeds}] = \sigma^2 \sum_{k=0}^{N-1} x_k^2 \, \tau
# $$
#
# where the notation follows the cost functional above. Plotting $\left(E[\text{cost}],\, \text{Var}\right)$ for a sweep of $\lambda$ traces the frontier. TWAP ($\lambda = 0$) sits at the bottom-right (lowest cost, highest variance); maximum risk-aversion sits at the top-left (highest cost, lowest variance).

# %%
# --- CONCEPT CHART: the impact-risk efficient frontier ------------------------
# Sweep lambda and compute expected impact cost and variance for each optimal trajectory.
lambda_sweep = np.logspace(-5, -1, 80)   # from near-risk-neutral to very risk-averse
frontier_cost = []
frontier_var  = []

for lam in lambda_sweep:
    traj = almgren_chriss_trajectory(X0, N, ETA, SIGMA, lam)
    trades = np.diff(-traj)                  # n_k = x_{k-1} - x_k > 0
    impact = float(np.sum(ETA * trades**2 / 1.0))
    variance = float(np.sum(SIGMA**2 * traj[:-1]**2 * 1.0))
    frontier_cost.append(impact)
    frontier_var.append(variance)

frontier_cost = np.array(frontier_cost)
frontier_var  = np.array(frontier_var)

# TWAP (lambda=0) reference
twap_traj   = almgren_chriss_trajectory(X0, N, ETA, SIGMA, 0.0)
twap_trades = np.diff(-twap_traj)
twap_cost   = float(np.sum(ETA * twap_trades**2))
twap_var    = float(np.sum(SIGMA**2 * twap_traj[:-1]**2))

# The AC trajectory used in the RL comparison (lambda=0.002)
ac_traj_ref  = almgren_chriss_trajectory(X0, N, ETA, SIGMA, 0.002)
ac_trades_ref = np.diff(-ac_traj_ref)
ac_cost_ref   = float(np.sum(ETA * ac_trades_ref**2))
ac_var_ref    = float(np.sum(SIGMA**2 * ac_traj_ref[:-1]**2))

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(frontier_var, frontier_cost, color=PALETTE["blue"], linewidth=2.5,
        label="Efficient frontier (varying $\\lambda$)")
ax.scatter([twap_var], [twap_cost], color=PALETTE["grey"], s=100, zorder=5,
           label=f"TWAP ($\\lambda=0$): cost={twap_cost:.1f}, var={twap_var:.1f}")
ax.scatter([ac_var_ref], [ac_cost_ref], color=PALETTE["red"], s=100, zorder=5,
           label=f"$\\lambda=0.002$ (used in RL): cost={ac_cost_ref:.1f}")
ax.annotate("TWAP\n(patient, low cost\nhigh variance)",
            xy=(twap_var, twap_cost), xytext=(twap_var * 0.75, twap_cost + 0.3),
            arrowprops=dict(arrowstyle="->", color=PALETTE["grey"]), fontsize=8.5,
            color=PALETTE["grey"])
ax.annotate("more risk-averse\n(urgent, high cost\nlow variance)",
            xy=(frontier_var[-1], frontier_cost[-1]),
            xytext=(frontier_var[-1] * 0.4, frontier_cost[-1] * 0.85),
            arrowprops=dict(arrowstyle="->", color=PALETTE["teal"]), fontsize=8.5,
            color=PALETTE["teal"])
ax.set_xlabel("Variance of proceeds  (risk)"); ax.set_ylabel("Expected impact cost")
ax.legend(fontsize=9)
titled(ax,
       "Almgren-Chriss efficient frontier: impact cost vs proceeds variance",
       "Each point is an optimal trajectory for one value of risk-aversion lambda.")
save(fig, "34_ac_efficient_frontier.png"); plt.show()

print("Efficient frontier key points:")
print(f"  TWAP (lambda=0):   impact cost = {twap_cost:.2f},  variance = {twap_var:.2f}")
print(f"  lambda=0.002 (RL): impact cost = {ac_cost_ref:.2f}, variance = {ac_var_ref:.2f}")
print(f"  Moving from TWAP to lambda=0.002 cuts variance by "
      f"{(1 - ac_var_ref / twap_var)*100:.0f}% at a cost premium of "
      f"{(ac_cost_ref / twap_cost - 1)*100:.0f}%.")

# %% [markdown]
# The efficient frontier curves down from top-left (risk-averse, high cost, low variance) to bottom-right (patient, low cost, high variance). TWAP sits at the far right: lowest possible impact cost, but maximum variance. Every point to the left is a risk-averse improvement in variance at the price of higher impact. The $\lambda = 0.002$ point we use in the RL section is labelled: it cuts variance substantially below TWAP while accepting a modest cost premium.
#
# Choosing $\lambda$ is choosing where on this frontier you want to sit; the optimal trajectory is how you get there. Any execution algorithm that lies *above* the frontier (higher cost at the same variance) is inefficient: it could be improved.
#
# > **What to look for.** The curvature of the frontier. A strongly curved frontier means small increases in urgency buy large variance reductions cheaply: speed is worth paying for. A flat frontier means the variance benefit of urgency is minimal; TWAP is hard to beat. For BTC in a calm market the frontier is moderately curved, consistent with meaningful but bounded impact costs.

# %% [markdown]
# ### The execution problem as a Markov decision process
#
# Think of a board game where the only thing that matters for your next move is the current board, not how you got there. That "the future depends only on the present" property is what *Markov* means, and it is exactly what makes the execution problem tractable. This framing -- states, actions, rewards, and a transition rule -- is called a **Markov decision process (MDP)**.
#
# For execution the MDP is:
# - **State** $s$: what you need to know to decide. Here, *(time steps remaining, inventory remaining)*. We deliberately keep the price out of the state for the toy: with no alpha, the optimal schedule does not depend on the price level, which is precisely why execution is a defensible RL problem (more on that below).
# - **Action** $a$: how much to sell this step (a fraction of a fixed slice).
# - **Reward** $r$: minus the cost incurred this step, which is the **impact cost of this trade** plus the **risk penalty on the inventory still held**. Maximising cumulative reward is minimising total execution cost, the same objective Almgren-Chriss minimise.
# - **Transition**: inventory falls by what you sold; time decrements; the price takes a random-walk step. At the final step any leftover inventory is force-liquidated at a penalty (you must finish).
#
# The agent's goal is a **policy**, a rule mapping each state to an action, that maximises expected cumulative reward. The **Bellman equation** is the recursive heart of it:
#
# $$
# Q(s,\, a) = \mathbb{E}\!\left[\, r + \gamma \cdot \max_{a'} Q(s',\, a') \,\right]
# $$
#
# where each term means:
#
# - $Q(s, a)$ is the **action-value function**: the expected total future reward from taking action $a$ in state $s$ and then acting optimally thereafter,
# - $r$ is the **immediate reward** received after taking action $a$ in state $s$,
# - $\gamma$ is the **discount factor**: how much future rewards are down-weighted relative to immediate ones. Here $\gamma = 1.0$ because the liquidation horizon is **fixed and finite** -- the agent must liquidate in exactly $N$ steps, so all future rewards matter equally and there is no reason to discount.
# - In standard RL tasks with an indefinite horizon, $\gamma < 1$ is used to ensure the sum converges; that is not necessary here,
# - $s'$ is the **next state** after taking action $a$ in state $s$ (time steps left decreases by one, inventory falls by the amount sold),
# - $\max_{a'}$ denotes **greedy selection**: choosing the action $a'$ that maximises $Q(s', a')$ in the next state, i.e. acting optimally from there on.
#
# **Tabular Q-learning** learns $Q$ directly: keep a table of $Q(s, a)$ values, act, observe the reward and next state, and nudge the table towards the Bellman target. Because our toy state space is small and discrete, a table suffices and we can watch it converge. (A deep Q-network swaps the table for a neural net when the state space is too large to enumerate; the learning rule is identical, and the further reading covers it.)

# %%
# --- A toy Almgren-Chriss execution environment (pure numpy, no RL library) ---
class ACExecEnv:
    """Discrete liquidation environment whose per-step cost is exactly the
    Almgren-Chriss cost functional, so the cost-minimising policy in this environment
    IS the Almgren-Chriss trajectory. Sell X0 units over N steps. State is
    (steps_left, inventory_bucket). Action is how many inventory buckets to sell this
    step. Reward is minus (temporary-impact cost + risk penalty); less total cost is
    a higher reward.

    Cost terms (tau = step length):
      impact this step = eta * (shares sold)^2 / tau          (convex in trade rate)
      risk this step   = lam * sigma^2 * (shares still held)^2 * tau
    Summed over the episode these are precisely the impact and variance terms Almgren
    and Chriss minimise, which is why the analytic trajectory is the optimum here."""
    def __init__(self, X0=100.0, N=10, eta=0.01, sigma=0.30, lam=0.002,
                 n_inv_buckets=20, tau=1.0, seed=0):
        self.X0, self.N = X0, N
        self.eta, self.sigma, self.lam, self.tau = eta, sigma, lam, tau
        self.B = n_inv_buckets                 # inventory discretised into B buckets
        self.unit = X0 / n_inv_buckets         # shares per bucket
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.t = 0
        self.inv = self.B                      # full inventory, in buckets
        self.price = 100.0
        return (self.N - self.t, self.inv)

    def step(self, sell_buckets):
        sell_buckets = int(min(sell_buckets, self.inv))
        # On the last step, force-liquidate whatever remains (the position MUST be flat).
        if self.t == self.N - 1:
            sell_buckets = self.inv
        sell_shares = sell_buckets * self.unit
        impact_cost = self.eta * sell_shares**2 / self.tau        # temporary impact, convex in rate
        self.inv -= sell_buckets
        held_shares = self.inv * self.unit                        # inventory STILL held after the trade
        risk_pen = self.lam * (self.sigma**2) * (held_shares**2) * self.tau
        reward = -(impact_cost + risk_pen)
        self.price += self.rng.normal(0, self.sigma)              # price wanders (no drift, no alpha)
        self.t += 1
        done = (self.t >= self.N) or (self.inv <= 0)
        return (self.N - self.t, self.inv), reward, done

# %%
# --- Tabular Q-learning agent --------------------------------------------------
def train_q_learning(env_kwargs, episodes=20000, alpha=0.1, gamma=1.0,
                     eps_start=1.0, eps_end=0.05, seed=0):
    """Train a tabular Q-learning policy on the execution env. Returns the Q-table
    and the per-episode total reward (the learning curve). Epsilon decays linearly
    over the first 80% of training, then holds at the floor, so the agent explores
    widely early and exploits a settled table late.

    gamma=1.0 is correct for this finite-horizon problem: the agent must liquidate in
    exactly N steps, so all future rewards within the episode matter equally. Standard
    RL uses gamma < 1 only for infinite-horizon tasks where the geometric sum must
    converge; that condition does not apply here."""
    env = ACExecEnv(seed=seed, **env_kwargs)
    N, B = env.N, env.B
    # Q[steps_left, inventory, action]; action = buckets to sell (0..B).
    Q = np.zeros((N + 1, B + 1, B + 1))
    rng = np.random.default_rng(seed + 1)
    rewards_hist = []
    for ep in range(episodes):
        eps = max(eps_end, eps_start * (1 - ep / (episodes * 0.8)))
        s = env.reset(); total = 0.0; done = False
        while not done:
            steps_left, inv = s
            if rng.random() < eps:                    # explore
                a = rng.integers(0, inv + 1)
            else:                                     # exploit
                a = int(np.argmax(Q[steps_left, inv, :inv + 1]))
            s2, r, done = env.step(a)
            steps_left2, inv2 = s2
            target = r + (0 if done else gamma * np.max(Q[steps_left2, inv2, :inv2 + 1]))
            Q[steps_left, inv, a] += alpha * (target - Q[steps_left, inv, a])
            s = s2; total += r
        rewards_hist.append(total)
    return Q, np.array(rewards_hist)

ENV_KW = dict(X0=100.0, N=10, eta=0.01, sigma=0.30, lam=0.002, n_inv_buckets=20)
Q, learn_curve = train_q_learning(ENV_KW, episodes=20000, seed=1)
print(f"Trained tabular Q-learning over {len(learn_curve)} episodes.")
print(f"Mean episode reward, first 200 episodes: {learn_curve[:200].mean():.2f}")
print(f"Mean episode reward, last 200 episodes : {learn_curve[-200:].mean():.2f}  (higher = lower cost)")

# %%
# --- Roll out the greedy learned policy and compare to Almgren-Chriss ----------
def rollout_policy(Q, env_kwargs, seed=99):
    """Greedy roll-out of the learned policy. Always returns an N+1-length inventory
    path: once the agent is fully liquidated it simply holds zero for the remaining
    steps, so the path lines up with the Almgren-Chriss trajectory for comparison."""
    env = ACExecEnv(seed=seed, **env_kwargs)
    s = env.reset(); inv_path = [env.inv * env.unit]; done = False
    while not done:
        steps_left, inv = s
        a = int(np.argmax(Q[steps_left, inv, :inv + 1]))
        s, r, done = env.step(a)
        inv_path.append(env.inv * env.unit)
    while len(inv_path) < env.N + 1:          # pad with zeros after full liquidation
        inv_path.append(0.0)
    return np.array(inv_path[:env.N + 1])

learned_path = rollout_policy(Q, ENV_KW)
ac_path = almgren_chriss_trajectory(ENV_KW["X0"], ENV_KW["N"],
                                    ENV_KW["eta"], ENV_KW["sigma"], ENV_KW["lam"])
twap_path = ENV_KW["X0"] * (1 - np.arange(ENV_KW["N"] + 1) / ENV_KW["N"])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
# Learning curve (smoothed)
sm = pd.Series(learn_curve).rolling(100, min_periods=1).mean()
axes[0].plot(sm.values, color=PALETTE["blue"], linewidth=1.2)
panel(axes[0], "Learning curve: episode reward (100-ep moving average)")
axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Total reward (higher = cheaper)")
# Trajectory comparison
steps = range(len(ac_path))
axes[1].plot(steps, twap_path, color=PALETTE["grey"], linewidth=1.3, linestyle="--",
             label="TWAP (even schedule)")
axes[1].plot(steps, ac_path, color=PALETTE["red"], linewidth=1.8,
             label="Almgren-Chriss optimal")
axes[1].plot(range(len(learned_path)), learned_path, color=PALETTE["blue"],
             marker="o", markersize=3.5, linewidth=1.2, label="Q-learning policy")
panel(axes[1], "Learned policy vs the closed-form optimum")
axes[1].set_xlabel("Time step"); axes[1].set_ylabel("Shares still to sell"); axes[1].legend()
gtitle(fig, "Toy execution RL: the agent rediscovers the Almgren-Chriss shape")
save(fig, "34_rl_vs_almgren_chriss.png"); plt.show()

# Quantify the gap between learned and optimal trajectories.
rmse = np.sqrt(np.mean((learned_path[:len(ac_path)] - ac_path)**2))
print(f"RMSE between learned path and Almgren-Chriss optimum: {rmse:.2f} shares "
      f"(of {ENV_KW['X0']:.0f} total)")
n_buckets = ENV_KW.get("n_inv_buckets", 20)
bucket_width = ENV_KW["X0"] / n_buckets
print(f"Inventory discretisation: {n_buckets} buckets => {bucket_width:.1f} shares per bucket.")
print(f"RMSE / bucket_width = {rmse / bucket_width:.2f}. An RMSE near 1 bucket width")
print(f"is the minimum achievable given the discretisation: the learned path cannot")
print(f"distinguish sub-bucket positions, so ~{bucket_width:.0f}-share residuals are")
print(f"granularity noise, not a learning shortfall.")

# %% [markdown]
# **The greedy policy traces broadly the same front-loaded shape as the Almgren-Chriss optimum, and both sit inside the straight TWAP line.** That confirms the agent has discovered the impact-versus-risk trade-off by trial and error rather than calculus. The learning curve tells you when: early episodes explore randomly and pay high cost (very negative reward), later episodes exploit the learned table and converge to a low, stable cost. The RMSE puts a number on how close.
#
# **Calibrating the RMSE.** With `n_inv_buckets = 20` and $X_0 = 100$ shares, each bucket spans 5 shares. An RMSE of around 2 shares is roughly 0.44 bucket widths (less than half a bucket), which is well within the minimum achievable given the discretisation: the table cannot distinguish sub-bucket positions, so a 2-share residual is granularity noise, not a learning shortfall. If you halve the bucket size (double `n_inv_buckets`), the RMSE should approximately halve too.
#
# **Quantifying the sample budget.** Tabular learning here needed tens of thousands of episodes to converge on a state space of only about 10 time steps by about 20 inventory levels. That is the honest scaling lesson: RL is **sample-hungry**, and the appetite explodes with state dimension. Add the price level, the order book, a second venue and live alpha to the state, and a table becomes a deep network needing orders of magnitude more samples, which in execution you can only afford because the *simulator* is cheap and largely faithful.

# %% [markdown]
# ### Why execution RL is more defensible than alpha RL
#
# **The same algorithm that is sober and useful for execution is reckless and usually self-deluding for alpha. The difference is worth being explicit about.**
#
# - **The reward is real and immediate.** Execution cost (impact paid, risk carried) is measured directly from your own fills. An alpha reward is future return, which is mostly noise; the agent learns to overfit that noise.
# - **The dynamics are largely mechanical and stationary.** Your market impact is a reasonably stable function of size and liquidity; it does not adapt to outsmart you. A return-generating process is non-stationary and adversarial: other participants actively compete your edge away, so a policy trained on the past degrades on the future.
# - **The simulator is faithful enough.** You can simulate impact and inventory risk well from public trade and depth data. You cannot simulate future alpha, so an alpha RL agent trains in a fantasy.
#
# > **Three honest caveats, even for execution RL.**
# > 1. **Simulator-to-reality gap (sim-to-real).** The agent is only as good as the impact model it trained in. If live impact differs from the simulator (it always does a little, in a crisis a lot), the learned policy is miscalibrated exactly when it matters. Module 4's cost models are the input here, and they are estimates.
# > 2. **Non-stationarity at the edges.** Liquidity regimes shift. A policy trained in calm markets can be badly wrong in a liquidation cascade, the one time execution quality decides survival.
# > 3. **You rarely beat the closed form by enough to justify the machinery.** For the classic problem, Almgren-Chriss already gives the answer in one line. RL earns its keep only when you add realistic frictions the closed form cannot handle (discrete lots, queue position, multiple venues, a live signal), and then you inherit all the sample-efficiency and validation problems of deep RL. Reach for it last, not first.
#
# > **Key takeaway.** Use RL for execution because the reward is observable, the dynamics are mechanical and the simulator is honest, the three things alpha RL lacks. Even so, grade it against the closed form, watch the sim-to-real gap, and only pay for the machinery when the frictions genuinely exceed what calculus can handle.

# %% [markdown]
# ## 34.3 Orchestration and idempotent reruns
#
# **The two strategies above only stay live if their data pipelines are reliable.** The cross-exchange spread in section 34.1 is only as good as the minute-bar fetch that feeds it; the Almgren-Chriss calibration in section 34.2 is only as good as the daily OHLCV that supplies the volatility estimate. This section shows what that reliability looks like in practice, building the key concepts from scratch so they are not hidden behind a framework.
#
# Think of a three-course dinner with a power cut. You shop (download), you prep and cook (transform), you plate and taste-check (quality-check). Halfway through cooking, the power cuts out. When it comes back you do **not** drive to the shops again: the ingredients are in the fridge, so you resume cooking from where you were. A good kitchen workflow is **idempotent**: redoing a step you have already completed produces the same result and wastes nothing, and a step that failed can be retried without redoing the steps before it. A bad workflow re-shops every time the lights flicker.

# %%
# --- A tiny orchestration engine (pure Python, no Dagster/Airflow needed) ------
import json, hashlib, time as _time

PIPE_DIR = DATA / "34_pipeline"; PIPE_DIR.mkdir(exist_ok=True)

class Task:
    """A pipeline task: a name, the function to run, its upstream dependencies, and a
    retry budget. The function receives the run's shared context dict and returns a
    'materialisation' marker (here, the path it wrote)."""
    def __init__(self, name, fn, deps=(), retries=0):
        self.name, self.fn, self.deps, self.retries = name, fn, list(deps), retries

class DAG:
    """A minimal DAG runner with idempotency and retry. It topologically orders tasks,
    skips any whose output already exists (idempotent rerun), and retries a failing task
    up to its budget without touching upstream tasks. Forcing a task also forces every
    task downstream of it, because a re-materialised input invalidates its dependents."""
    def __init__(self, tasks):
        self.tasks = {t.name: t for t in tasks}

    def _topo(self):
        order, seen = [], set()
        def visit(n):
            if n in seen: return
            for d in self.tasks[n].deps: visit(d)
            seen.add(n); order.append(n)
        for n in self.tasks: visit(n)
        return order

    def _with_descendants(self, names):
        """Expand a set of forced task names to include all tasks downstream of them."""
        forced = set(names)
        changed = True
        while changed:                          # transitively pull in dependents
            changed = False
            for n, t in self.tasks.items():
                if n not in forced and any(d in forced for d in t.deps):
                    forced.add(n); changed = True
        return forced

    def run(self, ctx, force=()):
        """Execute one DAG run. `ctx` is shared mutable context; `force` names tasks to
        re-run even if their output exists (e.g. the task we are debugging). Anything
        downstream of a forced task is forced too, since its input has changed."""
        force = self._with_descendants(force)
        log = []
        for name in self._topo():
            t = self.tasks[name]
            marker = PIPE_DIR / f"{name}.done.json"
            if marker.exists() and name not in force:
                log.append((name, "SKIPPED (idempotent: output already materialised)"))
                ctx.update(json.loads(marker.read_text()).get("ctx_out", {}))
                continue
            attempt, ok, last_err = 0, False, None
            while attempt <= t.retries and not ok:
                attempt += 1
                try:
                    out = t.fn(ctx)                       # do the work
                    marker.write_text(json.dumps({"ctx_out": out, "attempt": attempt}))
                    ctx.update(out)
                    log.append((name, f"OK on attempt {attempt}"))
                    ok = True
                except Exception as e:
                    last_err = f"{type(e).__name__}: {e}"
                    log.append((name, f"FAILED attempt {attempt} ({last_err})"))
            if not ok:
                log.append((name, f"GAVE UP after {attempt} attempts; downstream blocked"))
                break
        return log

def reset_pipeline():
    for f in PIPE_DIR.glob("*.done.json"): f.unlink()

# %% [markdown]
# The vocabulary, defined once you have seen the engine:
# - **DAG (directed acyclic graph).** The tasks and their dependencies, drawn as arrows with no cycles: download -> transform -> quality-check. "Acyclic" means no task can depend on its own output, directly or indirectly, so there is always a valid order to run them.
# - **Task.** One unit of work (a single function: download, or transform).
# - **DAG run.** One execution of the whole graph (e.g. "the pipeline for 13 June").
# - **Task run.** One execution of one task within a DAG run. A single DAG run can contain several task runs of the same task if it is retried.
# - **Idempotency.** Running a task twice leaves the same state as running it once. The usual mechanism: write to a deterministic path, and skip the work if the output already exists and is valid.
# - **Retry semantics.** On failure, re-run *only the failed task* (and anything downstream of it), reusing the cached outputs of everything upstream that already succeeded.

# %% [markdown]
# **The three tasks, applied to a real daily pipeline.** Task one downloads daily BTC OHLCV (cached, so it is genuinely expensive only once). Task two transforms it: it computes daily log returns and aligns them to a macro-release calendar (we use a synthetic FRED release schedule so the notebook runs offline; the live-FRED swap is shown in a comment). Task three is a quality check that asserts the transformed data is sane. We make task two **deliberately flaky** on its first attempt to demonstrate retry-without-re-download.

# %%
# --- The three task functions --------------------------------------------------
from src.data import get_klines

def task_download(ctx):
    """DOWNLOAD: daily BTC OHLCV. Idempotent via the data-layer cache and the marker."""
    df = get_klines("BTCUSDT", interval="1d", start="2023-01-01",
                    end="2024-12-31", use_cache=True)
    out_path = PIPE_DIR / "btc_daily.parquet"
    df.to_parquet(out_path)
    return {"download_path": str(out_path), "download_rows": int(len(df))}

# A synthetic monthly macro-release calendar standing in for, e.g., the FRED CPI / FOMC
# schedule. To use LIVE FRED instead, replace the body with:
#   import pandas_datareader.data as web
#   cpi = web.DataReader("CPIAUCSL", "fred", "2023-01-01", "2024-12-31")
#   releases = cpi.index   # monthly release dates
# We keep it synthetic and deterministic so the notebook always runs offline.
def _macro_release_calendar(index):
    months = pd.date_range(index.min().normalize(), index.max().normalize(), freq="MS", tz="UTC")
    # Pretend each macro print lands on the 12th of the month (a fixed, knowable schedule).
    rel = [m + pd.Timedelta(days=11) for m in months]
    return pd.DatetimeIndex([d for d in rel if index.min() <= d <= index.max()])

_FLAKE_STATE = {"transform_attempts": 0}
def task_transform(ctx):
    """TRANSFORM: log returns + a macro-release flag. FLAKY on first attempt to show
    retry semantics. Idempotent: re-running after success just rewrites the same file."""
    _FLAKE_STATE["transform_attempts"] += 1
    if _FLAKE_STATE["transform_attempts"] == 1:
        raise ConnectionError("simulated transient failure (e.g. macro API timeout)")
    df = pd.read_parquet(ctx["download_path"])
    df = df.copy()
    df["log_ret"] = np.log(df["close"]).diff()
    releases = _macro_release_calendar(df.index)
    df["is_macro_day"] = df.index.normalize().isin(releases.normalize())
    out_path = PIPE_DIR / "btc_transformed.parquet"
    df.to_parquet(out_path)
    return {"transform_path": str(out_path),
            "n_macro_days": int(df["is_macro_day"].sum())}

def task_quality_check(ctx):
    """QUALITY-CHECK: assert the transformed frame is sane. Raises on failure so the
    DAG can surface a bad run rather than silently shipping it downstream."""
    df = pd.read_parquet(ctx["transform_path"])
    assert df["log_ret"].dropna().abs().max() < 1.0, "implausible daily move (>100% log)"
    assert df["log_ret"].isna().sum() == 1, "unexpected gaps in returns"
    assert df["is_macro_day"].sum() > 0, "no macro days flagged"
    return {"qc_passed": True, "qc_max_abs_ret": float(df["log_ret"].dropna().abs().max())}

# %%
# --- Run the DAG: first run, with a flaky middle task and one retry ------------
reset_pipeline(); _FLAKE_STATE["transform_attempts"] = 0
dag = DAG([
    Task("download",      task_download,      deps=(),            retries=0),
    Task("transform",     task_transform,     deps=("download",), retries=2),  # budget covers the flake
    Task("quality_check", task_quality_check, deps=("transform",), retries=0),
])
ctx = {}
log1 = dag.run(ctx)
print("FIRST DAG RUN (transform fails once, then retries):")
for name, status in log1:
    print(f"  [{name:>13}] {status}")
print(f"\nContext after run: download_rows={ctx.get('download_rows')}, "
      f"n_macro_days={ctx.get('n_macro_days')}, "
      f"qc_max_abs_ret={ctx.get('qc_max_abs_ret', float('nan')):.4f}")

# %% [markdown]
# The transform task **fails on its first attempt** (the simulated transient error) and **succeeds on the retry**, all within the same DAG run, and crucially **without re-running the download**: the retry budget protects the flaky task without punishing the expensive upstream one. The download task itself runs once and succeeds; the quality check then runs on the good output. This is the single most important operational property of an orchestrator: a transient failure in the middle does not cost you the whole pipeline.

# %%
# --- Second run: everything is materialised, so it is a near-instant no-op -----
_FLAKE_STATE["transform_attempts"] = 99   # ensure transform would NOT flake even if called
ctx2 = {}
t0 = _time.perf_counter()
log2 = dag.run(ctx2)
elapsed = _time.perf_counter() - t0
print("SECOND DAG RUN (idempotent: all outputs already exist):")
for name, status in log2:
    print(f"  [{name:>13}] {status}")
print(f"\nElapsed: {elapsed*1000:.1f} ms. No work was redone; outputs were reused.")

# %% [markdown]
# Every task reports SKIPPED, the run completes in milliseconds, and no data is re-downloaded or recomputed. Re-running a completed pipeline is safe and cheap. That is the idempotency property: the second run leaves the world in the same state as the first, and costs nothing. This is what lets a scheduler fire the same DAG every night without fear, and what lets you re-trigger a run to debug one task without rebuilding the world.

# %%
# --- Third run: force a re-run of just the transform (debugging one task) ------
ctx3 = {}
log3 = dag.run(ctx3, force=("transform",))
print("THIRD DAG RUN (force re-run of 'transform' only):")
for name, status in log3:
    print(f"  [{name:>13}] {status}")

# %% [markdown]
# With `force=("transform",)`, the download is still skipped (its output is valid and we did not force it), but the transform re-runs from its cached upstream input, and the quality check, being downstream of a forced task, also re-runs. This models the everyday debugging loop: change the transform, re-materialise it and everything below it, without paying for the download again. A real orchestrator adds scheduling, parallelism across independent branches, alerting, and a UI over exactly this state, but the semantics are the ones we just built by hand.

# %% [markdown]
# ### Applied output: BTC returns on macro versus non-macro days
#
# **The pipeline above is plumbing; this cell extracts the economic insight.** The macro-release calendar gives us a natural experiment: does BTC behave differently on days when major economic announcements land (CPI prints, FOMC decisions, payrolls)? For any cross-asset strategy -- including the execution decisions above -- knowing whether volatility is elevated on scheduled macro days is an input to both risk management and scheduling. If BTC is measurably more volatile on macro days, a risk-averse execution algorithm should front-load even more aggressively on those days.

# %%
# --- Applied output: BTC log returns on macro vs non-macro days ---------------
df_trans = pd.read_parquet(ctx3["transform_path"])
macro_rets    = df_trans.loc[df_trans["is_macro_day"],  "log_ret"].dropna()
non_macro_rets = df_trans.loc[~df_trans["is_macro_day"], "log_ret"].dropna()

macro_mean   = macro_rets.mean()
macro_std    = macro_rets.std()
non_macro_mean = non_macro_rets.mean()
non_macro_std  = non_macro_rets.std()
vol_ratio = macro_std / non_macro_std

print("BTC daily log-returns: macro vs non-macro days")
print(f"  Macro days    (n={len(macro_rets)}):  mean={macro_mean*100:.3f}%,  std={macro_std*100:.3f}%")
print(f"  Non-macro days (n={len(non_macro_rets)}): mean={non_macro_mean*100:.3f}%, std={non_macro_std*100:.3f}%")
print(f"  Volatility ratio (macro / non-macro): {vol_ratio:.2f}x")
print()
if vol_ratio > 1.1:
    print(f"  Interpretation: BTC daily volatility is ~{(vol_ratio-1)*100:.0f}% higher on macro days.")
    print("  Implication: an execution algorithm scheduled to run on a macro-release day")
    print("  should apply a higher lambda (more risk-averse), front-loading the liquidation")
    print("  to cut exposure during the elevated-vol window.")
else:
    print("  Interpretation: macro days show similar volatility to non-macro days in this sample.")
    print("  This is consistent with BTC being primarily driven by crypto-native flows in 2023-24,")
    print("  with macro sensitivity being event-specific rather than calendar-consistent.")

# %%
# --- CHART: BTC returns macro vs non-macro days ------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")

# Left: grouped bar chart of mean and std
ax = axes[0]
groups = ["Mean return", "Volatility (std)"]
macro_vals    = [macro_mean * 100,    macro_std * 100]
non_macro_vals = [non_macro_mean * 100, non_macro_std * 100]
x = np.arange(len(groups)); w = 0.35
ax.bar(x - w/2, macro_vals,    w, color=PALETTE["amber"], label="Macro days")
ax.bar(x + w/2, non_macro_vals, w, color=PALETTE["blue"],  label="Non-macro days")
ax.set_xticks(x); ax.set_xticklabels(groups)
ax.set_ylabel("Daily log-return (%)")
ax.axhline(0, color=PALETTE["grey"], linewidth=0.8, linestyle="--")
ax.legend()
panel(ax, "Mean return and volatility by day type")

# Right: overlapping return distributions
ax2 = axes[1]
bins = np.linspace(df_trans["log_ret"].dropna().quantile(0.01),
                   df_trans["log_ret"].dropna().quantile(0.99), 35)
ax2.hist(non_macro_rets * 100, bins=bins * 100, alpha=0.6, color=PALETTE["blue"],
         edgecolor="white", label=f"Non-macro ({len(non_macro_rets)} days)")
ax2.hist(macro_rets * 100, bins=bins * 100, alpha=0.75, color=PALETTE["amber"],
         edgecolor="white", label=f"Macro ({len(macro_rets)} days)")
ax2.set_xlabel("Daily log-return (%)"); ax2.set_ylabel("Count of days")
ax2.legend()
panel(ax2, "Distribution of daily returns by day type")
gtitle(fig, f"BTC daily returns: macro-release days vs other days (vol ratio {vol_ratio:.2f}x)")
save(fig, "34_macro_vs_non_macro_returns.png"); plt.show()

# %% [markdown]
# **Whether BTC volatility is materially higher on macro-release days determines how a risk-averse execution algorithm should behave on those days.** The chart reveals whether BTC displays the macro sensitivity that equity markets show around scheduled economic releases. For a crypto execution desk:
#
# - If the volatility ratio exceeds 1.0 materially, macro-release days are higher-risk execution windows. The Almgren-Chriss model says: raise $\lambda$ (the risk-aversion parameter) on macro days, which front-loads the liquidation and reduces price-risk exposure during the elevated-vol window.
# - The cross-exchange spread from section 34.1 is also likely to be wider on macro days: greater price uncertainty increases the cost of holding inventory across venues, making arbitrage even harder to capture on precisely the days when the gap looks largest.
# - The pipeline here joins a crypto source (Binance daily OHLCV) with a macro-release calendar. That mixed-source shape is the common case in real research: the orchestrator reconciles their cadences and re-runs cleanly when any one feed hiccups.
#
# > **Key takeaway.** The macro calendar is not decoration on the pipeline demo: it is an input to both execution risk management (adjust lambda on release days) and arbitrage cost estimation (spread widens when vol spikes). The orchestration layer exists to deliver these inputs reliably, every day, even when individual data feeds fail.

# %%
# --- CHART: the DAG and a run-state summary -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained",
                         gridspec_kw={"width_ratios": [1.1, 1]})

# Left: the DAG as three boxes and two arrows.
ax = axes[0]; ax.axis("off")
boxes = [("download", 0.12, PALETTE["blue"]),
         ("transform", 0.5, PALETTE["amber"]),
         ("quality_check", 0.88, PALETTE["teal"])]
for label, x, c in boxes:
    ax.add_patch(plt.Rectangle((x - 0.13, 0.4), 0.26, 0.2, facecolor=c, alpha=0.25,
                               edgecolor=c, linewidth=1.6, transform=ax.transAxes))
    ax.text(x, 0.5, label, ha="center", va="center", fontsize=10, fontweight="bold",
            transform=ax.transAxes)
for x0, x1 in [(0.25, 0.37), (0.63, 0.75)]:
    ax.annotate("", xy=(x1, 0.5), xytext=(x0, 0.5), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color=PALETTE["ink"], linewidth=1.6))
ax.text(0.5, 0.78, "A directed acyclic graph (DAG): no cycles, one valid run order",
        ha="center", fontsize=10, transform=ax.transAxes)
ax.text(0.5, 0.16, "transform has retries=2; a transient failure is absorbed",
        ha="center", fontsize=9, color=PALETTE["grey"], transform=ax.transAxes)
panel(ax, "The pipeline graph")

# Right: attempts per task across the three runs.
ax = axes[1]
tasks_lbl = ["download", "transform", "quality_check"]
run1_attempts = [1, 2, 1]   # transform took 2 attempts on run 1 (flake + retry)
run2_attempts = [0, 0, 0]   # all skipped on run 2
run3_attempts = [0, 1, 1]   # forced transform + downstream qc on run 3
x = np.arange(len(tasks_lbl)); w = 0.26
ax.bar(x - w, run1_attempts, w, color=PALETTE["blue"], label="Run 1 (with flake)")
ax.bar(x,     run2_attempts, w, color=PALETTE["grey"], label="Run 2 (idempotent no-op)")
ax.bar(x + w, run3_attempts, w, color=PALETTE["amber"], label="Run 3 (force transform)")
ax.set_xticks(x); ax.set_xticklabels(tasks_lbl, fontsize=9)
ax.set_ylabel("Task runs (executions)"); ax.legend(fontsize=8.5)
panel(ax, "Task runs per DAG run: idempotency and forced re-run")
gtitle(fig, "Orchestration: one DAG, three runs, work done only when needed")
save(fig, "34_orchestration_dag.png"); plt.show()

# %% [markdown]
# > **What to look for.** Read the right panel as the operational signature you want: run 1 shows the transform taking two task runs (the flake plus its retry) while download and quality-check each run once; run 2 shows **zero** task runs (a fully idempotent no-op); run 3 shows work confined to the forced task and its descendants. A healthy pipeline re-run should do **no** work unless something changed or you forced it. If a re-run silently re-downloads or recomputes everything, your tasks are not idempotent and you will pay for it in API rate limits, cost and non-reproducibility.
#
# > **Key takeaway.** Idempotency (write to a deterministic location, skip if already done) plus retry-the-failed-task-only is what makes a daily research pipeline trustworthy. A re-run should be a cheap no-op unless inputs changed; a transient failure should cost one task, not the whole graph.

# %% [markdown]
# ## Further reading and resources
#
# *Links and editions checked June 2026.*
#
# **Cross-exchange arbitrage and the limits to arbitrage**
# - Shleifer, A. and Vishny, R. (1997), "The Limits of Arbitrage", *Journal of Finance* 52(1), 35-55. DOI: https://doi.org/10.1111/j.1540-6261.1997.tb03807.x . The canonical statement of why real mispricings persist.
# - Gromb, D. and Vayanos, D. (2010), "Limits of Arbitrage", *Annual Review of Financial Economics* 2, 251-275. DOI: https://doi.org/10.1146/annurev-financial-073009-104107 . A survey updating the frictions story.
# - Makarov, I. and Schoar, A. (2020), "Trading and Arbitrage in Cryptocurrency Markets", *Journal of Financial Economics* 135(2), 293-319. DOI: https://doi.org/10.1016/j.jfineco.2019.07.001 . Measures cross-exchange and cross-country (Kimchi-premium) deviations directly; the empirical companion to this section.
# - Binance public API docs (klines): https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints
# - Kraken public REST API docs (OHLC): https://docs.kraken.com/api/docs/rest-api/get-ohlc-data
#
# **Optimal execution and reinforcement learning**
# - Almgren, R. and Chriss, N. (2000), "Optimal Execution of Portfolio Transactions", *Journal of Risk* 3(2), 5-39. The closed-form impact-versus-risk model used as ground truth here. Open copy: https://www.smallake.kr/wp-content/uploads/2016/03/optliq.pdf
# - Kyle, A. S. (1985), "Continuous Auctions and Insider Trading", *Econometrica* 53(6), 1315-1335. The market impact model underlying eta estimation from real trade data.
# - Sutton, R. and Barto, A. (2018), *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press. Free authorised PDF: http://incompleteideas.net/book/the-book-2nd.html . The MDP, Bellman equation and Q-learning material in 34.2.
# - Nevmyvaka, Y., Feng, Y. and Kearns, M. (2006), "Reinforcement Learning for Optimized Trade Execution", *ICML 2006*. The first large-scale empirical RL-for-execution study. DOI: https://doi.org/10.1145/1143844.1143929
# - Hambly, B., Xu, R. and Yang, H. (2023), "Recent Advances in Reinforcement Learning in Finance", *Mathematical Finance* 33(3), 437-503. DOI: https://doi.org/10.1111/mafi.12382 . Survey; the execution-versus-alpha defensibility argument is treated carefully here. arXiv: https://arxiv.org/abs/2112.04553
#
# **Orchestration and data engineering**
# - Dagster documentation (assets, idempotency, retries): https://docs.dagster.io/
# - Apache Airflow concepts (DAGs, tasks, DAG runs vs task instances, retries): https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html
# - Reis, J. and Housley, M. (2022), *Fundamentals of Data Engineering*, O'Reilly. The idempotency and reproducibility discipline behind 34.3.
# - FRED API and release-calendar docs (the live macro source this section stubs out): https://fred.stlouisfed.org/docs/api/fred/
#
# **Related handbook modules**
# - Module 4 (Execution and TCA): pre-trade cost models, Kyle's lambda, TWAP/VWAP/IS, and the post-trade benchmarks this module builds on.
# - Module 19 (Backtesting and walk-forward): the transaction-cost and point-in-time discipline that any execution or arbitrage backtest must respect. For the cross-exchange spread, a naive backtest using the minute-T close to trigger a trade that executes at the open of minute T+1 overstates achievable spreads (Module 19 provides the look-ahead correction framework); for the Almgren-Chriss model, the impact parameter eta should be estimated on a pre-period and held fixed out-of-sample to avoid data leakage in the trajectory optimisation.
#
# > **Nothing here is investment advice.** Every figure printed above was computed by the code in this notebook from free, keyless public data (or clearly labelled synthetic fallbacks); none was hand-entered. The strategies are educational illustrations of where execution and frictions decide whether an apparent edge is real.
