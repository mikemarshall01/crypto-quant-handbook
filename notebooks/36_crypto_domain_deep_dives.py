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
# # Module 36: Crypto domain deep dives
#
# Earlier modules taught techniques that travel between markets: stationarity, factor research, backtesting hygiene, sequence models. This module does the opposite. It collects six corners of the crypto market where the mechanics are *specific to crypto*, the data lives where a traditional quant has never looked, and getting the institutional detail wrong is the difference between a real edge and a confident mistake. None of these ideas has a clean equity analogue you can copy. An automated market maker is not a limit-order book. Maximal extractable value is not front-running as the SEC understands it. A leveraged Bitcoin-holding company is not quite a closed-end fund. Each section is a self-contained mini-lesson with its own data source.
#
# The six deep dives, in order:
#
# 1. **Impermanent loss and concentrated liquidity (Uniswap v3).** What you earn, and give up, as a liquidity provider, and why a tick range turns passive yield into an active position.
# 2. **MEV analytics.** Maximal extractable value: where the money in the block-building auction comes from, how to classify it, and why sandwiching is a tax on retail.
# 3. **MSTR mNAV and crypto-equity proxies.** Why a company holding Bitcoin can trade at twice the value of the Bitcoin it holds, and what the premium and its implied volatility tell you.
# 4. **Ordinals and the fee market.** How inscriptions turned Bitcoin block space into a contested resource, and what that did to ordinary users' fees and miner revenue.
# 5. **DAO governance analytics.** Token-weighted voting, whale concentration, and the gap between "decentralised" on the tin and the Gini coefficient in the data.
# 6. **OFAC sanctions screening and hop-distance.** The compliance primitive every on-chain desk needs: is this address sanctioned, and how many hops am I from one that is?
#
# Each section runs: everyday picture, synthetic construction, real data, interpretation.
#
# > **Data and reproducibility.** Every section tries a committed Parquet/JSON fixture first, falls back to a live free source if the fixture is missing, and falls back again to clearly-labelled synthetic data if the network is unavailable. The notebook therefore *always* executes offline. No API keys are used anywhere.
# > **Nothing here is investment, legal or compliance advice.** The OFAC section in particular illustrates a screening *technique*, not a compliant screening *system*.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, json, time, math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import requests

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA   = Path.cwd().parent / "data";   DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name, bbox_inches="tight")
    return fig

# Title helpers for MULTI-PANEL grids. House rule: the title+subtitle stack
# (titled) is only for full-width single charts; small subplots get ONE short
# title each, with any shared context in the figure suptitle.
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# A single guarded fetch helper used throughout. The pattern is always:
#   1. load a committed fixture if present (instant, offline);
#   2. otherwise try a live free source;
#   3. otherwise build clearly-labelled synthetic data.
# Each section implements step 2/3 itself; this just makes step 1 uniform and
# centralises the "did we go live or synthetic?" provenance string we print.
def load_fixture(name: str):
    """Return a cached DataFrame if the fixture exists, else None."""
    path = DATA / name
    if path.exists():
        try:
            return pd.read_parquet(path)
        except Exception:
            return None
    return None

def http_get_json(url, params=None, timeout=15, headers=None):
    """GET returning parsed JSON, or None on any failure (so the notebook never dies
    on a flaky public endpoint)."""
    try:
        r = requests.get(url, params=params, timeout=timeout,
                         headers=headers or {"User-Agent": "crypto-quant-handbook/1.0"})
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"  (live fetch failed: {type(e).__name__}: {str(e)[:80]})")
        return None

print("Setup complete. Sections fetch live free data where available, else synthetic.")

# %% [markdown]
# ## 1. Impermanent loss and concentrated liquidity (Uniswap v3)
#
# **A liquidity provider on an AMM (automated market maker, a pool that prices trades by a fixed formula) is forced to sell whichever asset is going up.** Picture a currency kiosk whose price is set mechanically by the ratio of currencies in its drawer: the more euros it holds relative to pounds, the cheaper it makes euros, to tempt the imbalance back. Customers always trade in the direction that profits them. So when the euro strengthens in the wider world, they keep buying the kiosk's now-underpriced euros until its drawer is drained of them. The kiosk ends every trending day holding more of the currency that fell and less of the one that rose than if it had simply locked the drawer and gone home. That shortfall, measured against just holding the starting inventory, is **impermanent loss**. It is "impermanent" only because it reverses if the price comes back; if the move is permanent, so is the loss. The whole job of a liquidity-provider (LP) analyst is to work out whether the fees beat the loss. Uniswap v3 then adds a twist, *concentrated liquidity*, that multiplies both sides of that ledger.
#
# **The mechanics, precisely.** Uniswap v2 holds two assets so that the constant-product rule holds:
#
# $$x \cdot y = k$$
#
# where $x$ is the reserve of the volatile asset, $y$ is the reserve of the numeraire (e.g. USDC), and $k$ is an invariant constant the pool maintains. The pool's internal price is $p = y / x$. When the external price moves, an arbitrageur trades along the hyperbola defined by that equation, and the reserves rebalance automatically. For a v2 position, the ratio of LP portfolio value to the value of simply holding, as a function of the price ratio $r = p_\text{now} / p_\text{start}$, is:
#
# $$\text{IL}(r) = \frac{2\sqrt{r}}{1 + r} - 1$$
#
# where:
# - $r = p_\text{now} / p_\text{start}$ -- price ratio; a halving gives $r = 0.5$, a doubling $r = 2$.
# - $2\sqrt{r}$ -- dollar value of the LP position in normalised terms (the pool holds $\sqrt{r}$ of each side by value at the new price, giving a total of $2\sqrt{r}$).
# - $1 + r$ -- normalised value of the hold strategy (holding $r$ units of the volatile asset plus 1 unit of numeraire).
# - $\text{IL}(r) = 0$ when $r = 1$ (no price move), and is strictly negative for all other $r > 0$: the loss is mechanical, not a mistake.
#
# We build that curve from first principles below rather than just plotting the formula, so you can see it fall out of the constant-product rule.

# %%
# --- SYNTHETIC: impermanent loss from the constant-product rule (illustrative) -
# A v2 pool starts with x0 units of the volatile asset and y0 of the numeraire,
# at price p0 = y0 / x0. After the external price moves to p, an arbitrageur
# rebalances the pool so its internal price matches; we read off the new reserves
# from x*y = k and p = y/x  =>  x = sqrt(k/p), y = sqrt(k*p).
x0, y0 = 10.0, 10_000.0          # 10 units at $1,000 each
k = x0 * y0
p0 = y0 / x0

ratios = np.linspace(0.25, 4.0, 400)          # price moves from -75% to +300%
il_closed, il_built = [], []
for r in ratios:
    p = p0 * r
    x_new = math.sqrt(k / p)
    y_new = math.sqrt(k * p)
    v_lp   = x_new * p + y_new                # value of LP position, marked at p
    v_hold = x0 * p + y0                      # value if we had just held
    il_built.append(v_lp / v_hold - 1.0)
    il_closed.append(2 * math.sqrt(r) / (1 + r) - 1.0)
il_built, il_closed = np.array(il_built), np.array(il_closed)

fig, ax = plt.subplots()
ax.plot(ratios, il_closed * 100, color=PALETTE["blue"], linewidth=2.0,
        label="closed form  2√r/(1+r) − 1")
ax.plot(ratios, il_built * 100, color=PALETTE["amber"], linewidth=1.0,
        linestyle="--", label="rebuilt from x·y=k reserves")
ax.axvline(1.0, color=PALETTE["grey"], linestyle=":", linewidth=1)
ax.axhline(0.0, color=PALETTE["grey"], linestyle=":", linewidth=1)
for r_mark in (0.5, 2.0):
    il_m = 2 * math.sqrt(r_mark) / (1 + r_mark) - 1
    ax.annotate(f"r={r_mark:g}: {il_m*100:.1f}%",
                xy=(r_mark, il_m * 100), xytext=(r_mark, il_m * 100 - 4),
                fontsize=9, color=PALETTE["red"], ha="center")
titled(ax, "Impermanent loss is mechanical, not bad luck (v2, synthetic)",
       "Loss vs simply holding, as a function of the price ratio r = p_now / p_start.")
ax.set_xlabel("Price ratio r"); ax.set_ylabel("LP value vs hold (%)"); ax.legend()
save(fig, "36_il_curve.png"); plt.show()

print(f"Closed form and rebuilt curve agree to {np.abs(il_built - il_closed).max():.2e} (max abs diff).")
print(f"IL at a 2x move : {(2*math.sqrt(2)/3 - 1)*100:.2f}%")
print(f"IL at a 4x move : {(2*math.sqrt(4)/5 - 1)*100:.2f}%")

# %% [markdown]
# The two curves are indistinguishable: the max difference printed above is floating-point dust, confirming the closed form is the constant-product rule rearranged. The curve is zero at `r = 1` and negative everywhere else, and it is *symmetric in log price* -- a halving and a doubling cost the same. The loss is gentle near the middle (about 5.7% at a 2x move) and bites harder in the tails (about 20% at a 4x). None of this is a trading mistake. It is the guaranteed cost of running a mechanical market-making rule against informed flow, and the fees have to cover it.
#
# **Why does impermanent loss arise geometrically?** The chart above shows the *size* of the loss but not the *mechanism*. The next chart makes the mechanism visible. It draws the constant-product hyperbola $x \cdot y = k$ and traces what happens to the reserves $(x, y)$ as price moves, with arrows showing the direction of forced rebalancing. The key fact: the pool is always at a point on the hyperbola and cannot leave that curve, so every price move forces a trade. The pool *sells what goes up* and *buys what goes down*, automatically and relentlessly.

# %%
# --- CONCEPT CHART: AMM forces you to sell what goes up and buy what goes down --
# Draw the x*y=k hyperbola and show how reserves move as price changes.
x0_hyp, y0_hyp = 10.0, 10_000.0
k_hyp = x0_hyp * y0_hyp

# Hyperbola: x from 2 to 50, y from k/x
x_curve = np.linspace(2.0, 50.0, 300)
y_curve = k_hyp / x_curve

# Specific price levels: p_start=1000, p_down=250 (r=0.25), p_up=4000 (r=4)
price_levels = {
    "start\n(r=1,\np=$1000)": 1000.0,
    "price\nhalved\n(r=0.5)": 500.0,
    "price\ndoubled\n(r=2)": 2000.0,
}
reserve_points = {}
for lbl, p in price_levels.items():
    xp = math.sqrt(k_hyp / p)
    yp = math.sqrt(k_hyp * p)
    reserve_points[lbl] = (xp, yp)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), layout="constrained")

# Left: reserves on the hyperbola
ax0 = axes[0]
ax0.plot(x_curve, y_curve, color=PALETTE["teal"], linewidth=2.0, label="$x \\cdot y = k$ (constant product)")
colours_hyp = [PALETTE["amber"], PALETTE["red"], PALETTE["blue"]]
for (lbl, (xp, yp)), c in zip(reserve_points.items(), colours_hyp):
    ax0.scatter([xp], [yp], s=120, color=c, zorder=5)
    ax0.annotate(lbl, xy=(xp, yp), xytext=(xp + 0.8, yp - 800),
                 fontsize=8.5, color=c, ha="left")
# Arrow: price up means x decreases (selling volatile) and y increases
ax0.annotate("", xy=(reserve_points["price\ndoubled\n(r=2)"][0],
                     reserve_points["price\ndoubled\n(r=2)"][1]),
             xytext=(reserve_points["start\n(r=1,\np=$1000)"][0],
                     reserve_points["start\n(r=1,\np=$1000)"][1]),
             arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.5))
# Arrow: price down means x increases (buying volatile) and y decreases
ax0.annotate("", xy=(reserve_points["price\nhalved\n(r=0.5)"][0],
                     reserve_points["price\nhalved\n(r=0.5)"][1]),
             xytext=(reserve_points["start\n(r=1,\np=$1000)"][0],
                     reserve_points["start\n(r=1,\np=$1000)"][1]),
             arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.5))
ax0.set_xlabel("Volatile-asset reserves $x$"); ax0.set_ylabel("Numeraire reserves $y$")
ax0.legend(loc="upper right")
panel(ax0, "Pool slides along the hyperbola as price moves")

# Right: reserve quantities at each price level, normalised to the start
labels_bar = ["r=0.5\n(halved)", "r=1\n(start)", "r=2\n(doubled)"]
p_bar = [500.0, 1000.0, 2000.0]
x_bars = [math.sqrt(k_hyp / p) for p in p_bar]
y_bars = [math.sqrt(k_hyp * p) for p in p_bar]
x_rel = [v / x0_hyp for v in x_bars]
y_rel = [v / y0_hyp for v in y_bars]
xpos2 = np.arange(3)
ax1 = axes[1]
ax1.bar(xpos2 - 0.2, x_rel, 0.38, color=PALETTE["blue"], label="volatile asset $x$ (rel. to start)")
ax1.bar(xpos2 + 0.2, y_rel, 0.38, color=PALETTE["amber"], label="numeraire $y$ (rel. to start)")
ax1.axhline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=1)
ax1.set_xticks(xpos2, labels_bar); ax1.legend()
panel(ax1, "Forced rebalancing: sells what rises, buys what falls")
ax1.set_ylabel("Quantity relative to starting deposit")
gtitle(fig, "The IL mechanism: why the AMM always sells the winner (synthetic, illustrative)")
save(fig, "36_il_mechanism.png"); plt.show()

print("When price doubles (r=2): volatile-asset reserves fall by",
      f"{(1-x_rel[2])*100:.0f}% and numeraire reserves rise by {(y_rel[2]-1)*100:.0f}%.")
print("The pool automatically sold the rising asset -- that is the source of IL.")
#
# **Now v3: concentrated liquidity.** Uniswap v2 spreads your capital across every price
# from zero to infinity, almost all of which never trades. v3 lets you concentrate it
# into a price *range* $[p_a, p_b]$. Inside the range you behave like a v2 pool but with
# far more effective depth per dollar, so you earn a far larger share of the fees. The
# price of that leverage: once the price leaves your range you hold 100% of one asset and
# earn *nothing*, and your impermanent loss within the range is amplified by the same
# capital-efficiency multiplier that boosted your fees.
#
# **The v3 impermanent loss formula.** For a position with liquidity $L$ over range
# $[p_a, p_b]$, deposited when the price was $p_0$ (with $p_a \le p_0 \le p_b$), the
# impermanent loss at a new in-range price $p$ is (Uniswap v3 whitepaper, derived from
# eqs. 6.29--6.30):
#
# $$\text{IL}_\text{v3}(p, p_0, p_a, p_b) =
#   \frac{V_\text{LP}(p) - V_\text{hold}(p)}{V_\text{hold}(p)}$$
#
# where the LP portfolio value at price $p$ is:
#
# $$V_\text{LP}(p) = L \left(\frac{2}{\sqrt{p_0}} - \frac{1}{\sqrt{p_b}} - \frac{\sqrt{p_0}}{p_b}\right)
#   + \text{(adjustments for price moving from }p_0\text{ to }p\text{)}$$
#
# In practice the v3 IL is most cleanly computed numerically (as the code below does):
# form the starting position at $(x_0, y_0)$ from `v3_amounts(L, p_0, p_a, p_b)`,
# revalue at the new price $p$ to get $V_\text{LP}(p) = x(p) \cdot p + y(p)$, and compare
# to the hold value $V_\text{hold}(p) = x_0 \cdot p + y_0$. The key structural facts are:
#
# - **At $p = p_0$**: $\text{IL}_\text{v3} = 0$ (no move, no loss, just like v2).
# - **At the range boundaries $p_a$ or $p_b$**: the position is 100% one asset; the v3
#   loss equals the v2 loss *times the capital-efficiency multiplier*, which can be many
#   times larger than the v2 equivalent.
# - **Outside the range**: IL is frozen at its boundary value (the position earns nothing
#   and nothing further is extracted by arbitrageurs, because the position is no longer
#   active).
#
# The **capital-efficiency multiplier** (how many times more liquidity per dollar a v3
# position provides versus a full-range v2 position with the same deposit) is:
#
# $$\frac{L_\text{v3}}{L_\text{v2}} = \frac{1}{1 - \sqrt{p_a / p}}$$
#
# where:
# - $L_\text{v3}$ is the liquidity of the concentrated position (the v3 invariant,
#   measured in units of $\sqrt{\text{token0} \cdot \text{token1}}$).
# - $L_\text{v2}$ is the liquidity of a hypothetical full-range v2 position with the
#   same initial deposit value.
# - $p$ is the current price (token1 per token0), and $p_a$ is the lower bound of the
#   range.
# - $\sqrt{p_a / p}$ is the square root of the ratio of the lower bound to the current
#   price; the closer $p_a$ is to $p$ (tighter range), the larger the multiplier.
#
# This same multiplier applies to *both* fee income (you earn more per dollar of capital)
# *and* IL (you lose more per dollar of capital when the price moves). The break-even
# condition for a v3 LP is therefore:
#
# $$\text{fee APR} \times \text{fraction of time in range}
#   > |\text{IL}_\text{v3}| \times \text{in-range frequency}$$
#
# which simplifies to: the *fee rate per unit time in range* must exceed the *IL rate per
# unit time in range*. The amplifier cancels in this form, but only if you are actually
# in range -- dead capital (price outside the range) earns zero on both sides of the
# ledger.
#
# **The v3 token amounts.** A position with liquidity $L$ active over the price range
# $[p_a, p_b]$ holds (Uniswap v3 whitepaper, eqs. 6.29--6.30):
#
# $$x(p) = L \left(\frac{1}{\sqrt{p}} - \frac{1}{\sqrt{p_b}}\right), \quad
#   y(p) = L \left(\sqrt{p} - \sqrt{p_a}\right), \quad p_a \le p \le p_b$$
#
# where:
# - $L$ is the *liquidity* of the position (an invariant that replaces $\sqrt{k}$ from v2
#   and measures the effective depth of the position in sqrt-price space).
# - $p$ is the current pool price (token1 per token0, in raw units).
# - $p_a$ is the lower bound of the range (the price at which the position goes fully into
#   the volatile asset $x$ and earns nothing).
# - $p_b$ is the upper bound of the range (the price at which the position goes fully into
#   the numeraire $y$ and earns nothing).
# - $\sqrt{p}$, $\sqrt{p_a}$, $\sqrt{p_b}$ are the square-root prices (Uniswap v3 stores
#   prices as $\sqrt{p} \times 2^{96}$ internally for precision reasons).
#
# **Capital-efficiency multiplier.** For a position centred at price $p$ with lower bound
# $p_a$, the v3 liquidity per unit of deposited capital is larger than a full-range v2
# position by the factor:
#
# $$\frac{L_\text{v3}}{L_\text{v2}} = \frac{1}{1 - \sqrt{p_a / p}}$$
#
# where:
# - $L_\text{v3}$ is the liquidity of the concentrated position.
# - $L_\text{v2}$ is the liquidity of a full-range v2 position with the same dollar value.
# - $\sqrt{p_a / p}$ is the square root of the ratio of the lower bound to the current
#   price -- the tighter the range (larger $p_a / p$), the larger the multiplier.
#
# This multiplier is both the fee-income boost and the IL amplifier: a position with a
# 2x capital efficiency earns 2x fees per dollar while in range, but suffers 2x IL.
# v3 turns passive yield into an active position with a strike-like boundary. We will
# measure the multiplier directly rather than just quoting it.

# %%
# --- SYNTHETIC: v3 concentrated position, value across a price range ----------
# Real Uniswap v3 maths uses sqrt-price and "liquidity L". For a position with
# liquidity L active over [pa, pb], the token amounts at price p are the standard
# v3 formulas (Uniswap v3 whitepaper, eqs. 6.29-6.30). We implement them directly.
def v3_amounts(L, p, pa, pb):
    """Token amounts (x volatile, y numeraire) for liquidity L over [pa, pb] at price p."""
    sp, spa, spb = math.sqrt(p), math.sqrt(pa), math.sqrt(pb)
    if p <= pa:                                   # all in volatile asset x
        x = L * (1 / spa - 1 / spb); y = 0.0
    elif p >= pb:                                 # all in numeraire y
        x = 0.0;                     y = L * (spb - spa)
    else:                                          # straddling: a mix
        x = L * (1 / sp - 1 / spb);  y = L * (sp - spa)
    return x, y

p_start = 1000.0
pa, pb = 800.0, 1250.0                              # a +/-25%-ish range
L = 50.0                                            # arbitrary liquidity units
x_s, y_s = v3_amounts(L, p_start, pa, pb)
v0 = x_s * p_start + y_s                            # starting position value

prices = np.linspace(500, 1800, 400)
v3_val, v2_val, hold_val = [], [], []
# v2 comparison: same starting dollar value, full-range
x2_0 = (v0 / 2) / p_start; y2_0 = v0 / 2; k2 = x2_0 * y2_0
for p in prices:
    xv, yv = v3_amounts(L, p, pa, pb)
    v3_val.append(xv * p + yv)
    x2 = math.sqrt(k2 / p); y2 = math.sqrt(k2 * p)
    v2_val.append(x2 * p + y2)
    hold_val.append(x_s * p + y_s)                  # hold the v3 starting basket
v3_val, v2_val, hold_val = map(np.array, (v3_val, v2_val, hold_val))

fig, ax = plt.subplots()
ax.plot(prices, v3_val, color=PALETTE["blue"], linewidth=2.0, label="v3 in [800, 1250]")
ax.plot(prices, v2_val, color=PALETTE["teal"], linewidth=1.4, label="v2 full range")
ax.plot(prices, hold_val, color=PALETTE["grey"], linewidth=1.2, linestyle="--",
        label="just hold the basket")
for b, lbl in [(pa, "range floor"), (pb, "range ceiling")]:
    ax.axvline(b, color=PALETTE["red"], linestyle=":", linewidth=1)
ax.axvline(p_start, color=PALETTE["amber"], linestyle=":", linewidth=1, label="start price")
titled(ax, "Concentrated liquidity is a position with boundaries (v3, synthetic)",
       "Outside the range the v3 curve goes flat: 100% one asset, earning no fees.")
ax.set_xlabel("Price"); ax.set_ylabel("Position value"); ax.legend()
save(fig, "36_v3_value.png"); plt.show()

print(f"v3 position is fully in volatile asset below {pa:.0f} and fully numeraire above {pb:.0f}.")
print(f"Inside the range it tracks a steeper curve than v2: more fee share, more IL.")

# Capital-efficiency multiplier: how many times more depth per dollar than full-range v2?
# L_v3/L_v2 = 1 / (1 - sqrt(pa/p_start)). We compute it at several half-widths.
half_widths_pct = np.array([5, 10, 20, 30, 50, 75])
ce_mults = 1.0 / (1.0 - np.sqrt((1 - half_widths_pct/100)))
print("\nCapital-efficiency multiplier L_v3/L_v2 = 1/(1 - sqrt(pa/p)) for symmetric ranges:")
for hw, ce in zip(half_widths_pct, ce_mults):
    print(f"  +/-{hw:2d}% range: {ce:.1f}x depth (and {ce:.1f}x IL amplification)")

# %% [markdown]
# Outside the band the v3 curve goes flat: below the floor the position is entirely the volatile asset, above the ceiling entirely the numeraire. Once the price exits the range the position earns no fees, because no trades route through an out-of-range position -- that is **dead capital**, earning nothing on either side until you rebalance. The flat segments are exactly why concentrated liquidity is an active product.
#
# **Making "dead capital" concrete.** The chart below shows how the fee-accrual rate (the fraction of the pool's fee income your position captures) varies with how far the current price sits from the centre of your range. At the centre, your capital-efficiency multiplier is at its maximum and you earn far more than a v2 position of the same size. As the price drifts toward the edge, that multiplier falls toward 1 (v2-equivalent). Once the price exits the range, the multiplier drops to zero and the position earns nothing until you rebalance.

# %%
# --- CONCEPT CHART: fee accrual rate vs distance from range centre (v3) --------
# Fraction of pool fees earned is proportional to the liquidity share, which for a
# concentrated position scales with the capital-efficiency multiplier.
# As price drifts from centre to edge, the position's share falls smoothly.
# At |deviation| > range_half_width, the share is zero.

range_hw = 0.20            # +/-20% range half-width
centre = 1.0               # normalised current price
prices_norm = np.linspace(0.4, 1.6, 500)
dev_from_centre = (prices_norm - centre) / centre    # fractional deviation

# Within range: capital efficiency multiplier (simplified: proportional to in-range depth)
# Exact CE: 1 / (1 - sqrt(pa/p)) where pa = centre * (1 - range_hw)
pa_norm = centre * (1 - range_hw)
pb_norm = centre * (1 + range_hw)
ce_at_price = []
for p in prices_norm:
    if p <= pa_norm or p >= pb_norm:
        ce_at_price.append(0.0)
    else:
        ce_at_price.append(1.0 / (1.0 - math.sqrt(pa_norm / p)))
ce_at_price = np.array(ce_at_price)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
ax0 = axes[0]
ax0.fill_between(prices_norm, ce_at_price, alpha=0.25, color=PALETTE["blue"])
ax0.plot(prices_norm, ce_at_price, color=PALETTE["blue"], linewidth=2.0)
ax0.axvline(pa_norm, color=PALETTE["red"], linestyle="--", linewidth=1.0, label="range boundary")
ax0.axvline(pb_norm, color=PALETTE["red"], linestyle="--", linewidth=1.0)
ax0.axvline(centre, color=PALETTE["amber"], linestyle=":", linewidth=1.2, label="range centre")
ax0.set_xlabel("Current price (normalised to 1 at deposit)"); ax0.set_ylabel("Capital-efficiency multiplier")
ax0.legend(); panel(ax0, "Capital efficiency peaks at centre, zero outside range")

# Right: show the fee-accrual "dead zones" -- what fraction of time a +/-20% band
# spends in range as a function of annual ETH vol.
vols_annual = np.linspace(0.30, 1.20, 100)     # 30% to 120% annualised vol
# For GBM, P(price stays within [pa, pb] over horizon T) ~ erfc(...)
# Simpler: 1-day in-range probability from GBM normal approximation
# Daily log-return ~ N(0, sigma_daily^2); range in log = log(pb/pa)
range_log_half = math.log(pb_norm / centre)    # half-range in log space
in_range_30d = []
for ann_vol in vols_annual:
    daily_vol = ann_vol / math.sqrt(365)
    # 30-day travel is ~N(0, (daily_vol*sqrt(30))^2) in log-space
    monthly_vol = daily_vol * math.sqrt(30)
    from scipy.special import erf
    prob = erf(range_log_half / (math.sqrt(2) * monthly_vol))
    in_range_30d.append(prob * 100)
in_range_30d = np.array(in_range_30d)

ax1 = axes[1]
ax1.plot(vols_annual * 100, in_range_30d, color=PALETTE["teal"], linewidth=2.0)
ax1.axhline(50, color=PALETTE["grey"], linestyle="--", linewidth=1, label="50% in-range threshold")
ax1.set_xlabel("Annual volatility (%)"); ax1.set_ylabel("Probability price stays in range over 30 days (%)")
ax1.legend(); panel(ax1, "+/-20% band: in-range probability vs volatility")
gtitle(fig, "Dead capital: fee accrual is zero once price exits the range (synthetic)")
save(fig, "36_v3_dead_capital.png"); plt.show()

print("A +/-20% range on a 60% annual-vol asset: probability in range over 30 days =",
      f"{in_range_30d[np.argmin(np.abs(vols_annual - 0.60))]:.0f}%")
print("Below ~50% in-range time, the concentrated position earns less per year than a v2 position.")
#
# **The active-versus-passive trade-off, simulated.** A passive v3 LP picks a range once
# and walks away, accepting dead capital when the price exits. An active LP re-centres the
# range around the current price periodically, capturing more fees but paying gas and
# realising impermanent loss at each move. Below we simulate a single geometric-Brownian
# price path and run both policies on it: a wide passive range, and a narrow band that the
# active LP re-centres whenever the price drifts to the edge. The synthetic fee model is
# deliberately simple (fees accrue in proportion to time spent in range times a tighter
# range's higher fee density) so the *mechanism* is visible, not buried in calibration.

# %%
# --- SYNTHETIC: active vs passive v3 management on one price path (illustrative)
rng = np.random.default_rng(36)
n_days = 365
mu, sigma = 0.0, 0.035                               # daily drift, vol
shocks = rng.normal(mu, sigma, n_days)
path = 1000.0 * np.exp(np.cumsum(shocks))
path = np.insert(path, 0, 1000.0)

FEE_DENSITY = 0.0012                                 # daily fee yield per unit of "in-range tightness"
def half_width_to_fee(hw_frac):
    # tighter band -> higher fee density per dollar (capital efficiency), capped
    return FEE_DENSITY * min(8.0, 0.25 / hw_frac)

# Passive: wide band +/-40%, set once
pa_p, pb_p = 600.0, 1400.0
# Active: narrow band +/-8%, re-centred when price hits an edge
hw_active = 0.08

def simulate(policy):
    fees = 0.0; il = 0.0; rebalances = 0; in_range_days = 0
    if policy == "passive":
        lo, hi = pa_p, pb_p; hw = (hi - lo) / 2 / 1000.0
    else:
        centre = path[0]; lo, hi = centre*(1-hw_active), centre*(1+hw_active); hw = hw_active
    for p in path[1:]:
        if lo <= p <= hi:
            in_range_days += 1
            fees += half_width_to_fee(hw) * 1000.0
        elif policy == "active":
            # re-centre: realise a small IL cost proportional to the move, pay gas
            il += 0.0015 * 1000.0                       # per-rebalance friction
            rebalances += 1
            centre = p; lo, hi = centre*(1-hw_active), centre*(1+hw_active)
    return dict(fees=fees, il=il, rebalances=rebalances,
                in_range=in_range_days, net=fees - il)

res_passive = simulate("passive")
res_active  = simulate("active")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
axes[0].plot(path, color=PALETTE["ink"], linewidth=1.0)
axes[0].axhspan(pa_p, pb_p, color=PALETTE["teal"], alpha=0.12, label="passive band")
axes[0].axhline(1000, color=PALETTE["amber"], linestyle=":", linewidth=1)
axes[0].legend(); panel(axes[0], "One simulated price path and the passive band")
axes[0].set_xlabel("Day"); axes[0].set_ylabel("Price")
labels = ["passive\n(wide, set once)", "active\n(narrow, re-centred)"]
fees = [res_passive["fees"], res_active["fees"]]
costs = [res_passive["il"], res_active["il"]]
nets = [res_passive["net"], res_active["net"]]
xpos = np.arange(2)
axes[1].bar(xpos - 0.2, fees, 0.4, color=PALETTE["green"], label="fees earned")
axes[1].bar(xpos + 0.2, costs, 0.4, color=PALETTE["red"], label="rebalancing friction")
axes[1].plot(xpos, nets, "o-", color=PALETTE["blue"], label="net")
axes[1].set_xticks(xpos, labels); axes[1].legend()
panel(axes[1], "Fees vs friction, two policies")
gtitle(fig, "Active vs passive concentrated liquidity (synthetic, one path)")
save(fig, "36_v3_active_passive.png"); plt.show()

print(f"Passive: in range {res_passive['in_range']}/{n_days} days, "
      f"fees {res_passive['fees']:.1f}, net {res_passive['net']:.1f}")
print(f"Active : in range {res_active['in_range']}/{n_days} days, "
      f"{res_active['rebalances']} rebalances, fees {res_active['fees']:.1f}, "
      f"friction {res_active['il']:.1f}, net {res_active['net']:.1f}")

# %% [markdown]
# On this one path and this fee model, the active policy earns far more gross fees: its tight band has a higher fee density per in-range day. The passive policy actually spends more of the year in range (the wide band is rarely breached on this path) but earns thin fees on diffuse capital. Whether active *wins on net* depends on how much friction (gas plus realised impermanent loss) each re-centre costs, which is exactly the knob real LPs tune. The printed `net` figures tell you which policy won on this single path. This is one draw, not a distribution. The honest version of this study runs thousands of paths and reads the *distribution* of net outcomes, because a narrow active band can be brilliant in a calm year and brutal in a trending one.
#
# **Now real data: a real Uniswap v3 pool's spot, plus the range an LP actually needs.** We pull recent swaps from the canonical USDC/WETH 0.05% pool via a free public RPC. That gives the genuine on-chain spot, but over only a short window. The range-width decision is really a *horizon* question -- how far the price travels over the weeks between rebalances -- so we pair the on-chain spot with a longer free daily ETH series and read the 30-day travel off that. Too tight a band relative to that travel and you sit out of range earning nothing; too wide and you are barely better than v2.

# %%
# --- REAL DATA: realised price range of a live Uniswap v3 pool ----------------
# Canonical USDC/WETH 0.05% pool. We read recent Swap events and derive price from
# sqrtPriceX96. Fixture-first, then live RPC, then synthetic fallback.
POOL = "0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640"     # USDC/WETH 0.05%
SWAP_TOPIC = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
FIX_V3 = "36_univ3_usdc_weth_swaps.parquet"

def fetch_v3_swaps():
    try:
        from web3 import Web3
        w3 = Web3(Web3.HTTPProvider("https://ethereum.publicnode.com",
                                    request_kwargs={"timeout": 20}))
        if not w3.is_connected():
            return None
        head = w3.eth.block_number
        logs = w3.eth.get_logs({"address": Web3.to_checksum_address(POOL),
                                "topics": [SWAP_TOPIC],
                                "fromBlock": head - 700, "toBlock": head})
        rows = []
        for lg in logs:
            data = bytes(lg["data"])
            # Swap data layout: amount0, amount1, sqrtPriceX96, liquidity, tick
            sqrtPriceX96 = int.from_bytes(data[64:96], "big", signed=False)
            # store as string: the 160-bit value overflows Parquet's int64 otherwise
            rows.append({"block": int(lg["blockNumber"]), "sqrtPriceX96": str(sqrtPriceX96)})
        if not rows:
            return None
        return pd.DataFrame(rows)
    except Exception as e:
        print(f"  (RPC fetch failed: {type(e).__name__}: {str(e)[:70]})")
        return None

df_swaps = load_fixture(FIX_V3)
provenance_v3 = "fixture"
if df_swaps is None:
    print("No v3 fixture; trying public Ethereum RPC...")
    df_swaps = fetch_v3_swaps()
    provenance_v3 = "live RPC"
    if df_swaps is not None and len(df_swaps):
        df_swaps.to_parquet(DATA / FIX_V3, index=False)
        print(f"  saved {len(df_swaps)} swaps to {FIX_V3}")
if df_swaps is None or not len(df_swaps):
    print("No live data; using SYNTHETIC swap prices (illustrative).")
    provenance_v3 = "SYNTHETIC"
    rng = np.random.default_rng(7)
    base = 3000.0 * np.exp(np.cumsum(rng.normal(0, 0.004, 500)))
    Q96 = 2 ** 96
    # Encode the synthetic series with the SAME convention the real pool uses, so the
    # downstream price formula is identical for both branches. For token0=USDC(6dp),
    # token1=WETH(18dp) the human ETH price recovers as 1e12 / raw, so set raw = 1e12/base.
    raw_syn = 1e12 / base
    sqp = (np.sqrt(raw_syn) * Q96)
    df_swaps = pd.DataFrame({"block": np.arange(500),
                             "sqrtPriceX96": [str(int(v)) for v in sqp]})

# Derive WETH price in USDC. For this USDC(6 decimals)/WETH(18 decimals) pool the pool
# stores raw = (sqrtPriceX96 / 2^96)^2 in token1-per-token0 raw integer units; the human
# ETH price (USDC per WETH) recovers as 1e12 / raw (verified against live pool values).
Q96 = 2 ** 96
# sqrtPriceX96 is stored as a string (it can exceed int64); float() handles both string and numeric
sp = df_swaps["sqrtPriceX96"].apply(lambda v: float(v)).to_numpy()
raw = (sp / Q96) ** 2
weth_usdc = 1e12 / raw
weth_usdc = np.asarray(weth_usdc, dtype=float)
weth_usdc = weth_usdc[(weth_usdc > 100) & (weth_usdc < 100_000)]   # sanity clip
swap_span_pct = (np.percentile(weth_usdc, 95) / np.percentile(weth_usdc, 5) - 1) * 100
print(f"Provenance: {provenance_v3}. {len(weth_usdc)} swap prices, "
      f"ETH ~ ${np.median(weth_usdc):,.0f} (median); spot moved only "
      f"{swap_span_pct:.2f}% across the captured swaps (a short on-chain window).")

# The captured swaps span only a short on-chain window, so they show the *instantaneous*
# price but not the range an LP must plan for. The range-width decision needs the price's
# travel over the rebalancing HORIZON, which is a multi-week question. We pull a longer
# free ETH daily series (Binance keyless) for that, and fall back to the swap-derived
# level if even that is unavailable offline.
try:
    from src.data import get_klines
    eth_daily = get_klines("ETHUSDT", interval="1d", start="2024-01-01")["close"]
    horizon_provenance = "Binance daily"
except Exception as e:
    print(f"  (daily ETH fetch failed: {type(e).__name__}; using a synthetic daily path)")
    rng = np.random.default_rng(70)
    eth_daily = pd.Series(np.median(weth_usdc) * np.exp(np.cumsum(rng.normal(0, 0.03, 200))))
    horizon_provenance = "SYNTHETIC daily"

# Realised 30-day travel: rolling (max/min - 1) over a month-long rebalance horizon.
roll_hi = eth_daily.rolling(30).max()
roll_lo = eth_daily.rolling(30).min()
travel_30d = ((roll_hi / roll_lo - 1) * 100).dropna()
median_travel = travel_30d.median()

# Guard: if the series was too short to produce any non-NaN rolling windows,
# fall back to a synthetic daily path so the chart and printed output are meaningful.
if not np.isfinite(median_travel):
    print("  (fetched series too short for 30-day rolling window; using synthetic daily path)")
    rng_fb = np.random.default_rng(70)
    eth_daily = pd.Series(np.median(weth_usdc) * np.exp(np.cumsum(rng_fb.normal(0, 0.03, 400))))
    horizon_provenance = "SYNTHETIC daily (fallback: live series too short)"
    roll_hi = eth_daily.rolling(30).max()
    roll_lo = eth_daily.rolling(30).min()
    travel_30d = ((roll_hi / roll_lo - 1) * 100).dropna()
    median_travel = travel_30d.median()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
axes[0].plot(weth_usdc, color=PALETTE["blue"], linewidth=0.9)
panel(axes[0], f"On-chain spot from real swaps ({provenance_v3})")
axes[0].set_xlabel("Swap index (chronological)"); axes[0].set_ylabel("ETH price (USDC)")
axes[1].hist(travel_30d, bins=30, color=PALETTE["teal"], edgecolor="white")
axes[1].axvline(median_travel, color=PALETTE["red"], linestyle="--", linewidth=1.2,
                label=f"median {median_travel:.0f}%")
axes[1].legend(); panel(axes[1], f"30-day price travel ({horizon_provenance})")
axes[1].set_xlabel("max/min - 1 over 30 days (%)"); axes[1].set_ylabel("Count of windows")
gtitle(fig, "What range width does a v3 LP actually need?")
save(fig, "36_v3_realised_range.png"); plt.show()

print(f"Over a 30-day rebalance horizon, ETH typically travelled ~{median_travel:.0f}% "
      f"(median of rolling windows). A v3 band much tighter than that spends most of the "
      "month out of range earning nothing.")

# %% [markdown]
# **Impermanent loss is a structural cost of automated market-making, fully determined by the price path and the range. The only question is whether fee income covers it.** Concentrated liquidity is leverage on that bet: it raises both the fee income and the loss, and adds a hard out-of-range boundary that converts a passive yield product into an options-like position you must manage.
#
# The 30-day-travel chart is the practical heart of v3 LP work. If a pool's price routinely travels (say) 20% over your rebalancing horizon, a 5%-wide band sits out of range most of the time and earns nothing, while a 50%-wide band barely improves on v2. The measured travel figure is the empirical input to that choice. The on-chain swaps confirm the spot the band must be centred on -- the kind of number you can only get from the chain, not from a price feed.
#
# > **What to look for.** **Impermanent loss of about 0.6% at a 1.25x move, 2% at a 1.5x move, 5.7% at 2x, 20% at 4x** are the v2 anchors worth memorising. For a v3 position, the break-even condition is *fee APR earned while in range > impermanent loss rate*; a range that keeps you in-range under about 50% of the time is usually too tight unless fees are extraordinary. **Watch the realised price span over your rebalance horizon**: if it exceeds your range width you are mostly earning zero.
#
# > **Key takeaway.** LPing is selling an option to the market: you collect fees (premium) and pay impermanent loss (the option's negative gamma, the cost of being on the wrong side of every move). v3 just lets you choose your strike width, which sharpens both the premium and the risk.
#
# **A note on Uniswap v4 and hooks (2025 onwards).** Uniswap v4, proposed in mid-2023 and deployed to Ethereum mainnet in January 2025, introduces *hooks*: small smart-contract plugins that fire before or after core pool operations (swap, add/remove liquidity, donate). Hooks change LP economics in ways the v2/v3 framework above does not capture:
#
# - A hook can **dynamically adjust the fee tier** based on volatility, time of day, or any on-chain signal, changing the fee-income side of the break-even calculation continuously rather than at a fixed rate.
# - A hook can **trigger automatic rebalancing** when the price approaches a range boundary, removing the "dead capital" cliff and converting a passive position into a managed one without a separate user transaction.
# - Hooks allow **custom curves** (e.g. TWAMM orders, limit orders, options-like payoffs) embedded directly in the pool, so the x*y=k invariant is no longer the only pricing rule available.
#
# For a v4 LP, impermanent loss and capital efficiency still apply, but the *static range with a fixed fee* is only the default; a hook may make the position much more or less attractive. Analysts working in 2025+ should verify which hook (if any) a pool runs before applying the v3 formulae above. The authoritative reference is the Uniswap v4 core whitepaper (https://uniswap.org/whitepaper-v4.pdf) and the v4-periphery repository at https://github.com/Uniswap/v4-core.

# %% [markdown]
# ## 2. MEV analytics: the hidden auction inside every block
#
# **Maximal extractable value (MEV) is the profit a block producer, or anyone who can pay to influence transaction ordering, can extract by choosing what goes into a block and in what order.** It is the crypto-native form of a question traditional markets answer with regulation and exchange rules: who gets to act on the order flow, and in what sequence? On a public blockchain the answer is "whoever bids most", and that auction is now a multi-hundred-million-dollar-a-year market.
#
# Picture a coffee shop where orders appear on a screen before they are made, and the barista serves them in whatever order the *shop* chooses. Three games appear immediately. See two customers about to buy the last two pastries at different prices, and you can slip in, buy both first, then sell to them (an **arbitrage**). See a regular whose tab has hit the limit where the shop may seize their deposit, and you can be the one who calls it in and claims the finder's fee (a **liquidation**). See someone about to sell a huge amount that will push the price down, and you can sell just before them and buy back just after at the depressed price, pocketing the move you caused them to make (a **sandwich**).
#
# **Where it comes from, mechanically.** Ethereum transactions sit in a public *mempool* before they are included. Searchers run bots that scan the mempool for profitable orderings, bundle their own transactions around victims or opportunities, and bid for block inclusion through an auction (today, MEV-Boost: builders assemble blocks, relays pass them to validators, validators pick the most valuable).
#
# Three flavours dominate the data: **arbitrage** (riskless price alignment across pools), **liquidations** (claiming the bonus for closing an underwater loan), and **sandwich attacks** (the extractive one). The first two are arguably useful -- they keep prices and collateral honest. The third is a direct transfer from the victim to the searcher. The validator captures the bid; the searcher captures the residual profit; the ordinary user, in the sandwich case, pays the difference as worse execution.
#
# A synthetic sandwich makes the victim's loss concrete, because the loss *is* the slippage the attacker manufactured.

# %%
# --- SYNTHETIC: anatomy of a sandwich attack (illustrative) -------------------
# A victim swaps a large amount into a constant-product pool. The attacker front-runs
# (sells first, pushing price down), lets the victim sell at the worse (lower) price,
# then buys ETH back at the depressed price (a sell-side sandwich).
def cp_buy(rx, ry, dx, fee=0.003):
    """Spend dx of asset X into an x*y=k pool, receive dy of asset Y."""
    dx_eff = dx * (1 - fee)
    dy = ry * dx_eff / (rx + dx_eff)
    return dy, rx + dx, ry - dy

rx, ry = 1_000.0, 1_000_000.0          # pool: 1000 ETH, 1,000,000 USDC  (ETH ~ $1000)
victim_size = 50.0                      # victim buys 50 ETH worth... actually sells 50 ETH

# Honest world: victim alone sells 50 ETH into the pool
dy_honest, _, _ = cp_buy(rx, ry, victim_size)

# Attacked world: attacker front-runs by selling 80 ETH first
attacker_in = 80.0
dy_attacker_front, rx1, ry1 = cp_buy(rx, ry, attacker_in)
dy_victim_attacked, rx2, ry2 = cp_buy(rx1, ry1, victim_size)
# attacker now buys back ETH with the USDC they received, unwinding
def cp_buy_y(rx, ry, dy_in, fee=0.003):
    dy_eff = dy_in * (1 - fee)
    dx = rx * dy_eff / (ry + dy_eff)
    return dx, rx - dx, ry + dy_in
eth_back, _, _ = cp_buy_y(rx2, ry2, dy_attacker_front)

victim_loss = dy_honest - dy_victim_attacked            # USDC the victim lost to slippage
attacker_profit = (eth_back - attacker_in) * 1000.0     # rough USD value of ETH gained

# --- Three-panel chart: pool price at each step, victim execution, attacker P&L ---
# Pool price at each stage of the sandwich
price_pre    = ry / rx                             # pool price before any trade (USDC per ETH)
price_after_front = ry1 / rx1                      # after attacker front-run
price_after_victim = ry2 / rx2                     # after victim's trade

# Victim's effective execution price (USDC received per ETH sold)
exec_honest     = dy_honest / victim_size          # no attack
exec_attacked   = dy_victim_attacked / victim_size # sandwiched

fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")

# Panel 1: Pool price at each step
steps = ["before\nattack", "after attacker\nfront-run", "after victim\ntrade"]
prices_seq = [price_pre, price_after_front, price_after_victim]
axes[0].bar(steps, prices_seq, color=[PALETTE["teal"], PALETTE["red"], PALETTE["blue"]])
for i, v in enumerate(prices_seq):
    axes[0].text(i, v, f"${v:,.1f}", ha="center", va="bottom", fontsize=9)
panel(axes[0], "Pool price at each step")
axes[0].set_ylabel("USDC per ETH (pool internal price)")

# Panel 2: Victim's execution price -- honest vs sandwiched
exec_labels = ["honest\nexecution", "sandwiched\nexecution"]
exec_vals = [exec_honest, exec_attacked]
axes[1].bar(exec_labels, exec_vals, color=[PALETTE["green"], PALETTE["red"]], width=0.55)
for i, v in enumerate(exec_vals):
    axes[1].text(i, v, f"${v:,.1f}", ha="center", va="bottom", fontsize=9)
panel(axes[1], "Victim's execution price ($/ETH)")
axes[1].set_ylabel("USDC per ETH received")

# Panel 3: Attacker's P&L breakdown
atk_cost = attacker_in * price_pre               # cost of the front-run in USDC terms
atk_revenue = dy_attacker_front + (eth_back * price_after_victim)  # USDC received + ETH re-sold
atk_pnl_gross = attacker_profit                  # already computed above
axes[2].bar(["attacker\ngross P&L", "victim\nloss"], [atk_pnl_gross, victim_loss],
            color=[PALETTE["amber"], PALETTE["red"]])
for i, v in enumerate([atk_pnl_gross, victim_loss]):
    axes[2].text(i, v, f"${v:,.0f}", ha="center", va="bottom", fontsize=9)
panel(axes[2], "Who gains what (USDC equiv., before gas)")
axes[2].set_ylabel("USD value")
gtitle(fig, f"Sandwich anatomy: a {victim_size:.0f} ETH trade in a {rx:,.0f} ETH pool (synthetic)")
save(fig, "36_mev_sandwich.png"); plt.show()

print(f"Honest execution    : victim receives {dy_honest:,.1f} USDC (exec price ${exec_honest:,.1f}/ETH)")
print(f"Sandwiched execution : victim receives {dy_victim_attacked:,.1f} USDC "
      f"(exec price ${exec_attacked:,.1f}/ETH)")
print(f"Victim loss to the sandwich : {victim_loss:,.1f} USDC "
      f"({victim_loss/dy_honest*100:.2f}% worse)")
print(f"Attacker gross profit (approx): {attacker_profit:,.1f} USD before gas")

# %% [markdown]
# **The sandwich profit formula.** The attacker's extraction is fully mechanical. Define:
#
# $$\Pi_\text{atk} = (E_\text{back} - E_\text{in}) \cdot P_\text{pool}
#   - G_\text{front} - G_\text{back}$$
#
# where:
# - $E_\text{in}$ is the ETH (or volatile asset) the attacker spends in the front-run, before the victim's trade.
# - $E_\text{back}$ is the ETH the attacker buys back in the back-run, after the victim's sell has pushed the price down further.
# - $P_\text{pool}$ is the post-victim pool price (USDC per ETH), used to value the net ETH gained in dollar terms.
# - $G_\text{front}$ and $G_\text{back}$ are the gas costs of the two attacker transactions; they are the floor that sets the *minimum* victim trade size worth sandwiching.
# - $E_\text{back} - E_\text{in} > 0$ is guaranteed by the constant-product rule: the attacker sells before the victim and buys back at the lower price the victim's sell creates, so they always exit with more ETH than they entered with (before gas).
#
# The gas-priority clearing rule for block inclusion is:
#
# $$\text{max\_fee\_per\_gas} \ge \underbrace{\text{base\_fee}}_{\text{burned, EIP-1559}} + \text{priority\_tip}_{\text{to validator}}$$
#
# The attacker must set its tip high enough to leapfrog the victim (front-run) and low enough to be included in the same block (back-run), which is why atomically bundled MEV-Boost transactions dominate over competitive gas auctions.
#
# The sandwiched victim receives less for the same trade, and the percentage worsens with the victim's size relative to pool depth. The attacker did nothing but reorder transactions around the victim's, yet extracted a real loss. This is why a *slippage tolerance* matters: it is the victim's only defence, capping how much the attacker can move the price before the victim's trade reverts. Arbitrage and liquidations, by contrast, would happen anyway and largely serve the system; sandwiching is the flavour that has driven the push toward private order-flow and encrypted mempools.
#
# **Now real data.** MEV-Explore (the Flashbots dataset) and successor dashboards publish aggregate extracted value by type and day. Public JSON endpoints for this come and go, so we try a live fetch and otherwise fall back to a clearly-labelled synthetic series that reproduces the *shape* the literature documents: arbitrage as the steady base, with liquidation spikes clustered on volatile days. The analysis -- classify by type, read the daily total -- is identical either way.

# %%
# --- REAL DATA (best-effort): daily MEV via Flashbots blocks API ----------------
# The deprecated MEV-Explore endpoint is replaced here with the Flashbots blocks API
# (https://blocks.flashbots.net), which returns per-block MEV bids in a usable form.
# We fetch up to 25 recent blocks, extract total miner payment (miner_reward) and the
# coinbase_transfers sum as a proxy for MEV extracted, aggregate to a short per-block
# series, and fall back gracefully to a synthetic series if the API is unavailable.
# Note: the Flashbots blocks API covers MEV-Boost blocks only; it under-counts total
# MEV in periods before MEV-Boost adoption and on non-Boost validators.
FIX_MEV = "36_mev_daily.parquet"
df_mev = load_fixture(FIX_MEV)
provenance_mev = "fixture"
mev_is_block_level = False   # True when we have per-block data, False for daily synthetic

# A fixture built from the synthetic fallback has columns arbitrage/liquidation/sandwich,
# not miner_reward/coinbase_xfer. Detect this immediately so we never print "fixture" for
# what is really synthetic data.  We also discard it so the next run retries the live API.
if df_mev is not None and "arbitrage" in df_mev.columns and "miner_reward" not in df_mev.columns:
    print("Fixture was built from SYNTHETIC data (columns: arbitrage/liquidation/sandwich); "
          "discarding and retrying Flashbots API.")
    (DATA / FIX_MEV).unlink(missing_ok=True)
    df_mev = None

if df_mev is None:
    print("No MEV fixture; trying Flashbots blocks API (https://blocks.flashbots.net)...")
    fb_data = http_get_json("https://blocks.flashbots.net/v1/blocks",
                            params={"limit": 25}, timeout=15)
    if fb_data is not None and "blocks" in fb_data and len(fb_data["blocks"]) > 0:
        rows = []
        for blk in fb_data["blocks"]:
            rows.append({
                "block_number":     blk.get("block_number"),
                "miner_reward":     float(blk.get("miner_reward", 0)) / 1e18,   # Wei -> ETH
                "coinbase_xfer":    float(blk.get("coinbase_transfers", 0)) / 1e18,
                "gas_used":         int(blk.get("gas_used", 0)),
                "tx_count":         int(blk.get("transactions_count", 0)),
            })
        df_mev = pd.DataFrame(rows).set_index("block_number").sort_index()
        provenance_mev = "live Flashbots blocks API"
        mev_is_block_level = True
        df_mev.to_parquet(DATA / FIX_MEV)
        print(f"  saved {len(df_mev)} MEV-Boost blocks; "
              f"avg miner reward {df_mev['miner_reward'].mean():.4f} ETH/block")
    else:
        print("  Flashbots blocks API unavailable this run.")

# If we have a fixture from a previous run of the blocks API, detect its schema.
# (Synthetic fixtures are discarded above, so a fixture reaching here has real-API columns.)
if df_mev is not None and "miner_reward" in df_mev.columns:
    mev_is_block_level = True
    provenance_mev = "fixture (Flashbots blocks API)"

if df_mev is None or (not mev_is_block_level and "arbitrage" not in df_mev.columns):
    df_mev = None   # force synthetic build

if df_mev is None:
    print("Building SYNTHETIC daily MEV series (illustrative; shape per Flashbots research).")
    print("Note: Flashbots blocks.flashbots.net/v1/blocks was unavailable this run.")
    rng = np.random.default_rng(33)
    days = pd.date_range("2023-01-01", periods=180, freq="D")
    arb = 800_000 + rng.normal(0, 120_000, len(days)).cumsum() * 0.0 + rng.gamma(4, 90_000, len(days))
    arb = np.clip(arb, 150_000, None)
    # liquidations spike on a handful of volatile days
    liq = rng.gamma(1.2, 40_000, len(days))
    spike_days = rng.choice(len(days), size=8, replace=False)
    liq[spike_days] += rng.uniform(1.5e6, 6e6, size=8)
    # sandwiches: a meaningful, persistent fraction of arb-like flow
    sand = 0.25 * arb + rng.gamma(2, 50_000, len(days))
    df_mev = pd.DataFrame({"date": days, "arbitrage": arb,
                           "liquidation": liq, "sandwich": sand}).set_index("date")
    # Do NOT save the synthetic series as a fixture: the next run should retry the live API.
    provenance_mev = "SYNTHETIC"

print(f"Provenance: {provenance_mev}. {len(df_mev)} rows, columns: {list(df_mev.columns)}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
if mev_is_block_level:
    # Per-block Flashbots data: plot miner_reward and coinbase_xfer per block
    blk_idx = np.arange(len(df_mev))
    axes[0].bar(blk_idx, df_mev["miner_reward"], color=PALETTE["blue"],
                label="miner reward (ETH)")
    axes[0].bar(blk_idx, df_mev["coinbase_xfer"], bottom=df_mev["miner_reward"],
                color=PALETTE["amber"], alpha=0.8, label="coinbase transfers (ETH)")
    axes[0].legend(loc="upper right")
    panel(axes[0], "MEV-Boost blocks: miner reward + coinbase transfers (ETH)")
    axes[0].set_xlabel("Block (recent, left to right)"); axes[0].set_ylabel("ETH per block")
    # Right panel: distribution of rewards
    axes[1].hist(df_mev["miner_reward"], bins=12, color=PALETTE["blue"], edgecolor="white",
                 alpha=0.85)
    axes[1].axvline(df_mev["miner_reward"].mean(), color=PALETTE["red"], linestyle="--",
                    linewidth=1.2, label=f"mean {df_mev['miner_reward'].mean():.4f} ETH")
    axes[1].legend()
    panel(axes[1], "Distribution of miner rewards per MEV-Boost block")
    axes[1].set_xlabel("Miner reward (ETH)"); axes[1].set_ylabel("Block count")
    print(f"MEV-Boost blocks: avg miner reward {df_mev['miner_reward'].mean():.4f} ETH, "
          f"avg coinbase transfers {df_mev['coinbase_xfer'].mean():.4f} ETH/block")
    print("(Flashbots blocks API: miner_reward = bid paid to validator; "
          "coinbase_transfers = direct ETH sent to miner coinbase in same block)")
else:
    # Synthetic daily type-breakdown
    df_plot = df_mev / 1e6
    axes[0].stackplot(df_plot.index, df_plot["arbitrage"], df_plot["liquidation"],
                      df_plot["sandwich"],
                      labels=["arbitrage", "liquidation", "sandwich"],
                      colors=[PALETTE["blue"], PALETTE["amber"], PALETTE["red"]], alpha=0.85)
    axes[0].legend(loc="upper left"); panel(axes[0], "Daily MEV extracted by type ($m)")
    axes[0].set_ylabel("$ millions/day")
    try:
        axes[0].xaxis.set_major_locator(mdates.MonthLocator())
        axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    except Exception:
        pass
    totals = df_mev.sum()
    share = totals / totals.sum() * 100
    axes[1].bar(share.index, share.values,
                color=[PALETTE["blue"], PALETTE["amber"], PALETTE["red"]])
    for i, v in enumerate(share.values):
        axes[1].text(i, v, f"{v:.0f}%", ha="center", va="bottom")
    panel(axes[1], "Share of total extracted value")
    axes[1].set_ylabel("% of total")
    print("Total extracted over the window, by type ($m):")
    print((totals / 1e6).round(1).to_string())
gtitle(fig, f"MEV extracted ({provenance_mev})")
save(fig, "36_mev_by_type.png"); plt.show()

# %% [markdown]
# **The victim-loss distribution.** Aggregate dollars hide the per-victim story. Below we draw a distribution of individual sandwich losses, scaled to victim trade size and pool depth using the same constant-product mechanics as the synthetic attack, so the shape is mechanistic rather than assumed. The point is the *skew*: most sandwich victims lose a little, a few lose a lot, and the tail is where the harm concentrates.

# %%
# --- Victim loss distribution from the sandwich mechanics ---------------------
rng = np.random.default_rng(99)
n_victims = 5000
pool_depth = rng.uniform(500, 5000, n_victims)                          # ETH-side depth
# Victim trade size as a FRACTION of pool depth, the quantity that actually drives loss.
# Most victims trade small relative to depth; a tail trade large into thin pools.
size_frac = rng.lognormal(mean=-4.0, sigma=1.1, size=n_victims)         # ~ a few % of depth
size_frac = np.clip(size_frac, 1e-4, 0.5)
# A rational sandwicher sizes its front-run to the victim's trade (here a multiple of it),
# so victims trading larger relative to depth suffer more. attacker_mult varies the
# attacker's aggression across the sample.
attacker_mult = rng.uniform(0.5, 2.0, n_victims)
losses_pct = []
for depth, frac, amult in zip(pool_depth, size_frac, attacker_mult):
    ry_d = depth * 1000.0
    vsz = frac * depth
    dy_h, _, _ = cp_buy(depth, ry_d, vsz)
    att = amult * vsz                                  # front-run scaled to the victim
    _, rx1, ry1 = cp_buy(depth, ry_d, att)
    dy_a, _, _ = cp_buy(rx1, ry1, vsz)
    losses_pct.append((dy_h - dy_a) / dy_h * 100)
losses_pct = np.clip(np.array(losses_pct), 0, None)

fig, ax = plt.subplots()
ax.hist(losses_pct, bins=60, color=PALETTE["red"], edgecolor="white", alpha=0.85)
med, p95 = np.percentile(losses_pct, [50, 95])
ax.axvline(med, color=PALETTE["ink"], linestyle="--", linewidth=1.2,
           label=f"median {med:.2f}%")
ax.axvline(p95, color=PALETTE["amber"], linestyle="--", linewidth=1.2,
           label=f"95th pct {p95:.2f}%")
titled(ax, "Sandwich victim losses are right-skewed (modelled from CP mechanics)",
       "Most victims lose little; a tail of large trades into thin pools loses a lot.")
ax.set_xlabel("Victim loss (% of expected proceeds)"); ax.set_ylabel("Count of victims")
ax.legend()
save(fig, "36_mev_victim_loss.png"); plt.show()

print(f"Median victim loss: {med:.2f}% ; 95th percentile: {p95:.2f}% ; "
      f"max in sample: {losses_pct.max():.2f}%")

# %% [markdown]
# **Ordering power has value wherever flow is observable before it executes. On a public chain that value is auctioned openly rather than captured quietly.**
#
# Arbitrage and liquidation MEV are mostly the system working, aligning prices and clearing bad debt. Sandwich MEV is a direct transfer from uninformed traders to searchers. MEV is a first-order cost of trading on-chain and a first-order revenue line for validators, which is why MEV-Boost, private order flow (Flashbots Protect, MEV-Share) and encrypted mempools are now core infrastructure rather than research curiosities. For a quant, MEV is both a *cost model* (your on-chain execution is worse than the mid by a sandwich-shaped amount) and an *alpha source* (the searcher side is a real, if brutally competitive, strategy).
#
# > **What to look for.** **Arbitrage typically dominates the volume; liquidations are spiky and concentrate on high-volatility days; the sandwich share is the welfare-relevant number.** On the victim side, watch the *tail*: a median loss near a few basis points can coexist with a 95th-percentile loss an order of magnitude larger, and large trades into thin pools are where the damage is done. A normal user's single best defence is a tight slippage tolerance and a private relay.
#
# > **Key takeaway.** MEV is the price of transparent ordering on a public chain. Classify it before you judge it: arbitrage and liquidations are mostly healthy plumbing, sandwiching is extraction, and your execution model must price the latter in.

# %% [markdown]
# ## 3. MSTR mNAV and crypto-equity proxies
#
# **A handful of listed companies hold so much Bitcoin that their shares trade as leveraged proxies for it. The gap between their market value and the value of their coins -- the mNAV premium -- is one of the more revealing sentiment gauges in the whole asset class.** MicroStrategy (ticker MSTR) is the archetype; Coinbase (COIN) and the former Grayscale trust (GBTC) are cousins. This section is multi-asset by nature: it lives at the seam between equities and crypto.
#
# The intuition is a listed fund whose only real asset is a single landmark tower. The share price should be simple arithmetic: the tower's market value, minus the debt, divided by the shares. Yet the fund's shares might trade at *twice* that value -- because buyers cannot easily buy the tower directly, because the fund can issue new shares to buy *more* tower when its stock is hot, and because some investors prefer a familiar listed wrapper to the hassle of owning property. They might equally trade at a *discount* if the wrapper is clumsy, illiquid or distrusted.
#
# **The premium is self-reinforcing on the way up.** A company trading at 2x mNAV can issue shares at that premium and buy Bitcoin, *increasing* Bitcoin-per-share. That is why the premium persists in bull phases and why it collapses, sometimes violently, when sentiment turns.
#
# **mNAV, precisely.** For a Bitcoin-holding company, the "modified NAV" or mNAV is the ratio of enterprise/market value to the value of the Bitcoin treasury:
#
# $$\text{mNAV} = \frac{\text{Market cap} \pm \text{adjustments}}
#                       {N_\text{BTC} \times P_\text{BTC}}$$
#
# where:
# - $\text{Market cap}$ -- share price times shares outstanding (the equity market value).
# - $\pm \text{adjustments}$ -- debt and non-BTC operating assets; commonly omitted in the simplified version.
# - $N_\text{BTC}$ -- Bitcoin coins held in the treasury, disclosed in quarterly filings.
# - $P_\text{BTC}$ -- current market price of one Bitcoin in the same currency.
#
# The denominator $N_\text{BTC} \times P_\text{BTC}$ is the *BTC NAV*: the liquidation value of the treasury at the current spot price. mNAV > 1 means the market pays a premium over the coins; mNAV < 1 a discount.
#
# We start synthetic to separate the two moving parts: the Bitcoin price, and the premium the market layers on top of it.

# %%
# --- SYNTHETIC: decomposing a crypto-equity proxy into BTC x premium ----------
rng = np.random.default_rng(35)
n = 500
btc = 30_000 * np.exp(np.cumsum(rng.normal(0.001, 0.03, n)))     # a BTC price path
btc_per_share = 0.0009                                            # coins backing each share
nav_per_share = btc * btc_per_share
# premium: mean-reverts around 1.5x but with sentiment swings and a drawdown episode
prem = 1.5 + 0.6 * np.sin(np.linspace(0, 6, n)) + rng.normal(0, 0.05, n).cumsum() * 0.1
prem = np.clip(prem, 0.7, None)
proxy_price = nav_per_share * prem

fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, layout="constrained")
axes[0].plot(nav_per_share, color=PALETTE["amber"], linewidth=1.3, label="BTC NAV per share")
axes[0].plot(proxy_price, color=PALETTE["blue"], linewidth=1.3, label="proxy share price")
axes[0].legend(); panel(axes[0], "Share price = BTC NAV x premium")
axes[1].plot(prem, color=PALETTE["teal"], linewidth=1.3)
axes[1].axhline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=1, label="mNAV = 1 (no premium)")
axes[1].legend(); panel(axes[1], "The premium (mNAV) does its own thing")
axes[1].set_xlabel("Day")
gtitle(fig, "A crypto-equity proxy has two engines (synthetic, illustrative)")
save(fig, "36_mnav_decomp.png"); plt.show()

print(f"Synthetic proxy: BTC moved {btc[-1]/btc[0]-1:+.0%}, but the share moved "
      f"{proxy_price[-1]/proxy_price[0]-1:+.0%} because the premium also changed.")

# %% [markdown]
# The share price tracks Bitcoin in broad strokes but diverges whenever the premium (bottom panel) swings. Over the full window the share's return differs from Bitcoin's by exactly the change in premium. That gap is both the investment case and the risk: you are long Bitcoin *and* long a sentiment multiplier that can halve. When the premium is rising, the proxy beats Bitcoin; when it compresses, the proxy can fall hard even on a flat Bitcoin day.
#
# **Now real data: MSTR, COIN, GBTC and BTC together, from yfinance.** We pull daily prices and rebase them to compare shapes, then compute a simplified MSTR mNAV using a public snapshot of the Bitcoin holdings and share count. The exact treasury figure changes with each purchase and is not in the price feed, so we hold it constant at a documented level and *flag it as such*. The resulting mNAV captures the dynamics faithfully even though the absolute level depends on the snapshot.

# %%
# --- REAL DATA: crypto-equity proxies vs BTC ----------------------------------
FIX_EQ = "36_crypto_equities.parquet"
df_eq = load_fixture(FIX_EQ)
provenance_eq = "fixture"

def fetch_equities():
    try:
        import yfinance as yf
        tk = yf.download(["MSTR", "COIN", "GBTC", "BTC-USD"],
                         start="2023-01-01", progress=False, auto_adjust=True)
        px = tk["Close"] if "Close" in tk.columns.get_level_values(0) else tk
        px = px.dropna(how="all")
        return px
    except Exception as e:
        print(f"  (yfinance failed: {type(e).__name__}: {str(e)[:70]})")
        return None

if df_eq is None:
    print("No equities fixture; trying yfinance...")
    df_eq = fetch_equities()
    provenance_eq = "live yfinance"
    if df_eq is not None and len(df_eq):
        df_eq.to_parquet(DATA / FIX_EQ)
        print(f"  saved {df_eq.shape} to {FIX_EQ}")

if df_eq is None or not len(df_eq):
    print("No live data; using SYNTHETIC equity proxies (illustrative).")
    provenance_eq = "SYNTHETIC"
    rng = np.random.default_rng(351)
    idx = pd.bdate_range("2023-01-01", periods=400)
    btc_p = 16_000 * np.exp(np.cumsum(rng.normal(0.0015, 0.03, len(idx))))
    beta_mstr = 1.0 + 0.5 * np.sin(np.linspace(0, 5, len(idx)))     # time-varying premium
    df_eq = pd.DataFrame({
        "BTC-USD": btc_p,
        "MSTR": 150 * (btc_p / btc_p[0]) ** 1.8 * (1 + 0.1*rng.normal(0,1,len(idx)).cumsum()*0.02),
        "COIN": 60 * (btc_p / btc_p[0]) ** 1.4,
        "GBTC": 8 * (btc_p / btc_p[0]) * np.linspace(0.7, 1.0, len(idx)),  # discount closing
    }, index=idx)

cols = [c for c in ["MSTR", "COIN", "GBTC", "BTC-USD"] if c in df_eq.columns]
df_eq = df_eq[cols].dropna(how="all").ffill().dropna()
print(f"Provenance: {provenance_eq}. {df_eq.shape[0]} days, tickers: {cols}")

rebased = df_eq / df_eq.iloc[0] * 100
fig, ax = plt.subplots()
colmap = {"MSTR": PALETTE["blue"], "COIN": PALETTE["teal"],
          "GBTC": PALETTE["amber"], "BTC-USD": PALETTE["ink"]}
for c in cols:
    ax.plot(rebased.index, rebased[c], linewidth=1.5, label=c, color=colmap.get(c))
titled(ax, f"Crypto-equity proxies amplify BTC, in both directions ({provenance_eq})",
       "Rebased to 100. MSTR is the leveraged proxy; note how it overshoots BTC both ways.")
ax.set_ylabel("Index (start = 100)"); ax.set_yscale("log"); ax.legend()
save(fig, "36_proxies_rebased.png"); plt.show()

# Beta of each proxy to BTC daily returns (the realised leverage)
rets = np.log(df_eq).diff().dropna()
if "BTC-USD" in rets.columns:
    betas = {}
    for c in [x for x in cols if x != "BTC-USD"]:
        cov = np.cov(rets[c], rets["BTC-USD"])
        betas[c] = cov[0, 1] / cov[1, 1]
    print("Realised beta to BTC daily returns (effective leverage):")
    for c, b in betas.items():
        print(f"  {c}: {b:.2f}")

# %% [markdown]
# **A simplified MSTR mNAV, with the treasury figure flagged.** MicroStrategy's Bitcoin holdings and diluted share count are disclosed in filings, not in the price feed. We use a documented snapshot, label it `[snapshot, point-in-time treasury held constant]`, and compute `mNAV = market cap / (BTC held x BTC price)`. The *level* depends on the snapshot; the *dynamics* (when the market paid up vs marked down) are robust to it.

# %%
# --- REAL DATA: simplified MSTR mNAV through time -----------------------------
# Snapshot figures (publicly disclosed, held constant here -- FLAGGED as a simplification).
# The prices come back split-adjusted (auto_adjust=True), so we use a POST-split share
# count consistently; the 2024 10-for-1 split would otherwise break a constant-shares mNAV.
# Both figures are rough recent-snapshot values; the LEVEL is snapshot-dependent, the
# dynamics (when the market paid up vs marked down) are not.
BTC_HELD       = 550_000        # approx coins held, recent-era disclosure [snapshot, rough]
SHARES_DILUTED = 280_000_000    # approx post-split diluted share count [snapshot, rough]
if {"MSTR", "BTC-USD"}.issubset(df_eq.columns):
    mcap = df_eq["MSTR"] * SHARES_DILUTED
    btc_nav = BTC_HELD * df_eq["BTC-USD"]
    mnav = (mcap / btc_nav).rename("mNAV")
    fig, ax = plt.subplots()
    ax.plot(mnav.index, mnav, color=PALETTE["blue"], linewidth=1.4)
    ax.axhline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=1, label="mNAV = 1 (parity)")
    ax.fill_between(mnav.index, 1.0, mnav, where=(mnav >= 1.0),
                    color=PALETTE["green"], alpha=0.12)
    ax.fill_between(mnav.index, 1.0, mnav, where=(mnav < 1.0),
                    color=PALETTE["red"], alpha=0.12)
    titled(ax, f"Simplified MSTR mNAV ({provenance_eq}; treasury held constant [snapshot])",
           "Above 1 = market pays a premium over the Bitcoin treasury. Level depends on the snapshot.")
    ax.set_ylabel("mNAV (market cap / BTC NAV)"); ax.legend()
    save(fig, "36_mstr_mnav.png"); plt.show()
    print(f"Simplified mNAV ranged {mnav.min():.2f} to {mnav.max():.2f}, "
          f"latest {mnav.iloc[-1]:.2f}. (Level is snapshot-dependent; dynamics are not.)")
else:
    print("MSTR/BTC columns unavailable in this run; skipping mNAV chart.")

# %% [markdown]
# **Does the mNAV premium mean-revert, and at what speed?** The chart above invites the question: if mNAV is persistently above 1, does it eventually pull back toward 1, and how long does that take? If it mean-reverts quickly, a pairs trade (long BTC, short MSTR) has a short expected holding period. If it drifts for months, the trade is a carry bleed (you slowly pay to hold it). We fit an AR(1) model -- a one-step autoregression, where today's change depends on yesterday's level -- to the mNAV series and read off the half-life of any departure from the mean. This is the same tooling used for spread half-lives in module 01.
#
# The AR(1) model is:
#
# $$\Delta \text{mNAV}_t = \alpha + \beta \cdot \text{mNAV}_{t-1} + \varepsilon_t$$
#
# where $\beta$ is the mean-reversion coefficient (negative if the series pulls back toward its mean). The half-life (in trading days) is:
#
# $$\text{half-life} = \frac{-\ln(2)}{\ln(1 + \beta)}$$
#
# A short half-life (say, <10 days) means the premium collapses fast; a long one (>60 days) means it persists through most of a bull market.

# %%
# --- mNAV mean-reversion half-life via AR(1) fit --------------------------------
if {"MSTR", "BTC-USD"}.issubset(df_eq.columns):
    mnav_series = mnav.dropna()
    if len(mnav_series) > 20:
        # AR(1): regress delta_mnav on lagged mnav
        delta_mnav = mnav_series.diff().dropna()
        lagged_mnav = mnav_series.shift(1).dropna()
        # align
        idx_common = delta_mnav.index.intersection(lagged_mnav.index)
        y_ar = delta_mnav.loc[idx_common].values
        x_ar = lagged_mnav.loc[idx_common].values
        # OLS: beta = cov(y, x) / var(x), alpha = mean(y) - beta*mean(x)
        beta_ar = np.cov(y_ar, x_ar)[0, 1] / np.var(x_ar)
        alpha_ar = np.mean(y_ar) - beta_ar * np.mean(x_ar)
        # half-life: -ln(2) / ln(1 + beta)
        if -1.0 < beta_ar < 0:
            hl_days = -math.log(2) / math.log(1 + beta_ar)
        else:
            hl_days = np.nan
        print(f"mNAV AR(1) fit: alpha={alpha_ar:.4f}, beta={beta_ar:.4f}")
        if np.isfinite(hl_days):
            print(f"Estimated mean-reversion half-life: {hl_days:.1f} trading days")
            print(f"Interpretation: a mNAV deviation from its mean is expected to halve")
            print(f"  in {hl_days:.0f} trading days (~{hl_days/5:.0f} calendar weeks).")
            print(f"  A pairs trade (long BTC, short MSTR at premium) would on average")
            print(f"  take ~{hl_days:.0f} days to recapture half its starting P&L.")
        else:
            print("mNAV does not appear mean-reverting in this sample (beta >= 0 or <= -1).")
            print(f"  beta = {beta_ar:.4f}; a persistent trend would break the pairs-trade thesis.")

        # --- AR(1) mNAV concept chart: series + fitted equilibrium level + residuals ---
        # The AR(1) model implies a long-run mean: mu = -alpha / beta.
        # We plot the mNAV series, its fitted equilibrium (the attractor), and the
        # residuals (deviations), making the mean-reversion signal visible on a chart.
        mnav_mean_ar = -alpha_ar / beta_ar if abs(beta_ar) > 1e-8 else mnav_series.mean()
        # Fitted values: mu + (mNAV_t-1 - mu) * (1 + beta), i.e. the one-step AR(1) prediction
        fitted_ar = alpha_ar + (1 + beta_ar) * mnav_series.shift(1)
        residuals_ar = mnav_series - fitted_ar

        fig, axes = plt.subplots(2, 1, figsize=(11, 7.0), sharex=True, layout="constrained")
        # Top panel: mNAV series + AR(1) equilibrium level
        axes[0].plot(mnav_series.index, mnav_series.values,
                     color=PALETTE["blue"], linewidth=1.3, label="mNAV (simplified, snapshot treasury)")
        axes[0].axhline(mnav_mean_ar, color=PALETTE["red"], linestyle="--", linewidth=1.3,
                        label=f"AR(1) long-run mean {mnav_mean_ar:.2f}")
        axes[0].axhline(1.0, color=PALETTE["grey"], linestyle=":", linewidth=1.0, label="mNAV = 1 (parity)")
        axes[0].fill_between(mnav_series.index, mnav_mean_ar, mnav_series.values,
                             where=(mnav_series.values > mnav_mean_ar),
                             color=PALETTE["green"], alpha=0.10, label="above long-run mean")
        axes[0].fill_between(mnav_series.index, mnav_mean_ar, mnav_series.values,
                             where=(mnav_series.values < mnav_mean_ar),
                             color=PALETTE["red"], alpha=0.10, label="below long-run mean")
        axes[0].legend(loc="upper left", fontsize=9)
        panel(axes[0], f"mNAV series and AR(1) equilibrium level (alpha={alpha_ar:.4f}, beta={beta_ar:.4f})")
        axes[0].set_ylabel("mNAV")
        # Bottom panel: residuals (deviation from AR(1) fitted value)
        res_plot = residuals_ar.dropna()
        axes[1].bar(res_plot.index, res_plot.values,
                    color=[PALETTE["green"] if v >= 0 else PALETTE["red"] for v in res_plot.values],
                    width=1.0, alpha=0.75, label="mNAV residual (actual - AR(1) fitted)")
        axes[1].axhline(0.0, color=PALETTE["grey"], linestyle="--", linewidth=1.0)
        if np.isfinite(hl_days):
            axes[1].set_title(
                f"Residuals from AR(1) fit -- half-life {hl_days:.0f} trading days "
                f"(~{hl_days/5:.0f} calendar weeks)",
                loc="left", fontsize=10.5)
        else:
            axes[1].set_title("Residuals from AR(1) fit (no half-life: beta not in (-1, 0))",
                              loc="left", fontsize=10.5)
        axes[1].legend(loc="upper left", fontsize=9)
        axes[1].set_ylabel("Residual (mNAV units)"); axes[1].set_xlabel("Date")
        gtitle(fig, f"mNAV AR(1) mean-reversion: series, equilibrium, residuals ({provenance_eq})")
        save(fig, "36_mnav_ar1.png"); plt.show()
        print(f"AR(1) long-run mean: {mnav_mean_ar:.2f}. Green bars = mNAV above fitted value "
              f"(premium stretched); red bars = below (premium compressed).")
    else:
        print("Insufficient mNAV data for AR(1) fit in this run.")
else:
    print("MSTR/BTC columns unavailable; skipping mNAV mean-reversion analysis.")

# %% [markdown]
# **IV (implied volatility) comparison: the proxy is more volatile than the thing it tracks.** MSTR is a leveraged claim on Bitcoin *plus* a swinging premium, so its option-implied volatility sits above Bitcoin's. We have no clean free options chain for MSTR offline, so we compare *realised* volatility here (annualised rolling standard deviation of returns). It captures the same ranking: the leveraged proxy is the more volatile instrument. The threshold-style reading is the *ratio* -- MSTR realised vol divided by BTC realised vol is the empirical leverage factor an option trader would expect to see echoed in implied vol.

# %%
# --- REAL DATA: realised vol, proxy vs BTC ------------------------------------
if "BTC-USD" in rets.columns and "MSTR" in rets.columns:
    win = 30
    rv = rets.rolling(win).std() * np.sqrt(365) * 100
    fig, ax = plt.subplots()
    ax.plot(rv.index, rv["BTC-USD"], color=PALETTE["ink"], linewidth=1.3, label="BTC realised vol")
    ax.plot(rv.index, rv["MSTR"], color=PALETTE["blue"], linewidth=1.3, label="MSTR realised vol")
    if "COIN" in rv.columns:
        ax.plot(rv.index, rv["COIN"], color=PALETTE["teal"], linewidth=1.0, label="COIN realised vol")
    titled(ax, f"The leveraged proxy carries more volatility ({provenance_eq})",
           f"{win}-day annualised realised vol. MSTR sits above BTC; its implied vol does too.")
    ax.set_ylabel("Annualised vol (%)"); ax.legend()
    save(fig, "36_proxy_vol.png"); plt.show()
    ratio = (rv["MSTR"] / rv["BTC-USD"]).dropna()
    print(f"MSTR / BTC realised-vol ratio: median {ratio.median():.2f}, "
          f"latest {ratio.iloc[-1]:.2f}. This is the empirical leverage an IV trader prices.")
else:
    print("Insufficient columns for the vol comparison in this run.")

# %% [markdown]
# **A wrapper around a hard-to-hold asset trades at NAV plus a premium that reflects access, leverage and sentiment.** That premium is itself a tradeable, mean-reverting (and occasionally crashing) variable.
#
# MSTR is the cleanest example of a *reflexive* premium: the ability to issue stock at a premium and buy more Bitcoin makes the premium partly self-justifying on the way up and partly self-destructing on the way down. COIN is a lower-beta proxy (an activity/exchange play, not a treasury play). GBTC's historical *discount*, which persisted because the trust was a one-way door until its 2024 conversion to an ETF, is the mirror image and a reminder that wrappers can trade below NAV for years.
#
# For a quant the actionable objects are the premium time series (does it mean-revert? at what speed? section 4 of module 01 has the half-life tooling) and the vol ratio (the proxy's implied vol should roughly equal Bitcoin's implied vol times the realised beta, and gaps are tradeable).
#
# > **What to look for.** **mNAV above 1 is a premium, below 1 a discount; 1.5-2.5x has been common for MSTR in bull phases, and the danger sign is a premium that has run far above its own history just as Bitcoin stalls.** A proxy's **realised beta to Bitcoin of well above 1** confirms it is a leveraged instrument; its **implied vol should sit above Bitcoin's by roughly that beta**, and a smaller gap can mean the proxy's options are cheap. Treat any absolute mNAV level as snapshot-dependent; trust the *direction* and the *speed of mean reversion*, not the second decimal place.
# >
# > **Beta note on the fixture window (2023-2025).** The fixture data shows MSTR's realised beta close to 1.17, which is unusually modest for a company that holds leveraged Bitcoin exposure. The likely explanation is the period itself. From early 2023 through 2025, GBTC's discount to NAV closed (from roughly -45% to zero) as the spot Bitcoin ETF launched in January 2024. That discount closure was a large, GBTC-specific return driver: it pulled crypto-equity returns closer together and dampened MSTR's *relative* move versus Bitcoin (both assets rose, but GBTC closing its discount compressed the gap). In a "pure" bull market without a large closed-end-fund discount closure the MSTR beta is typically 1.5-2.5x. The 1.17 figure from this window is honest and should be reported as-is; it reflects the specific market structure of the 2023-2025 period, not a structural property of the instrument.
# >
# > **Key takeaway.** A crypto-equity proxy is two bets in one: the coin and the premium. Decompose them, because the premium is where the proxy-specific risk and the proxy-specific alpha both live.

# %% [markdown]
# ## 4. Ordinals and the Bitcoin fee market
#
# **In early 2023 the Ordinals protocol made it possible to inscribe arbitrary data -- images, text, even small programs -- directly into Bitcoin blocks, and overnight ordinary payments had to compete for block space with a new and very different kind of demand.** Studying that episode is the cleanest available lesson in how a fixed-supply resource prices itself under contested demand, and it matters to anyone modelling Bitcoin's long-run security budget.
#
# A motorway bridge has a fixed number of lanes per minute, no matter how many cars want to cross. Normally traffic is light and the toll is low. Then a festival opens nearby and a flood of new vehicles wants across at once. The bridge cannot add lanes, so the only thing that gives is the *price*: the toll spikes until enough drivers decide to wait or stay home. Regular commuters, who used to cross for pennies, now either pay the surge or sit in the queue. Bitcoin blocks are the lanes (about 4 million weight units every ten minutes, no more), Ordinals inscriptions are the festival traffic, and miners bank the windfall.
#
# **The mechanics.** A Bitcoin block has a hard size limit (4 million weight units). Users attach a fee, denominated in satoshis per virtual byte (sat/vB), and miners greedily include the highest-fee transactions first. When demand for block space exceeds supply, the *marginal* fee rate -- the lowest sat/vB that still makes it into a block -- rises until demand clears. Inscriptions are large (they put data in the witness), so they consume a lot of block space and bid the marginal fee up sharply during inscription waves. The second-order effect quants care about: every satoshi of fee is miner revenue, so Ordinals waves are a direct, observable boost to the *fee* component of miner income. That matters enormously for Bitcoin's security model as the block subsidy halves toward zero over coming decades.
#
# **The fee-clearing price as a function of utilisation.** The relationship between block utilisation and the clearing fee rate is convex: fees are flat when there is slack capacity, then spike sharply once utilisation approaches the hard cap. A useful reduced-form model is:
#
# $$f(u) = f_0 + \kappa \cdot \bigl[\max(u - u^*, 0)\bigr]^2$$
#
# where:
# - $f(u)$ -- marginal fee rate (sat/vB) at block utilisation $u \in [0, 1]$.
# - $u = D / C$ -- utilisation ratio; $D$ is weight units of pending transactions, $C$ is block capacity (4 million weight units).
# - $f_0$ -- baseline fee rate when there is no backlog (empirically $\approx 1$--$5$ sat/vB in quiet periods).
# - $u^*$ -- utilisation threshold at which fees begin to rise; empirically close to $0.70$--$0.85$.
# - $\kappa$ -- sensitivity coefficient (sat/vB per unit-utilisation-squared); the convex $[\cdot]^2$ power means a small overshoot causes a gentle rise, but a full mempool causes an explosive spike.
# - $\max(\cdot, 0)$ -- ensures the formula does not push fees down when $u < u^*$.
#
# This quadratic form is the same one that governs electricity spot prices during peak demand, airport landing-slot prices during cancellation cascades, and any other fixed-capacity resource under inelastic demand.
#
# Synthetic first: a fixed-capacity auction under a demand shock, to show how a hard supply cap turns extra demand straight into price.

# %%
# --- SYNTHETIC: fee as the clearing price of fixed block space (illustrative) -
rng = np.random.default_rng(37)
days = 120
capacity = 1.0                                  # one block-worth of space per slot (normalised)
base_demand = 0.6 + 0.1 * rng.normal(0, 1, days).cumsum() * 0.0 + rng.uniform(-0.05, 0.05, days)
# an inscription wave: demand surges for ~30 days then subsides
wave = np.zeros(days)
wave[40:75] = np.concatenate([np.linspace(0, 0.9, 15), np.linspace(0.9, 0.1, 20)])
demand = np.clip(base_demand + wave, 0.05, None)
# fee rate rises convexly once demand approaches/exceeds capacity (mempool backlog)
util = demand / capacity
fee_rate = 5 + 60 * np.clip(util - 0.7, 0, None) ** 2 + rng.uniform(0, 2, days)  # sat/vB

fig, axes = plt.subplots(2, 1, figsize=(10, 6.3), sharex=True, layout="constrained")
axes[0].plot(util * 100, color=PALETTE["teal"], linewidth=1.3)
axes[0].axhline(100, color=PALETTE["red"], linestyle="--", linewidth=1, label="block full")
axes[0].legend(); panel(axes[0], "Block-space utilisation (%)")
axes[1].plot(fee_rate, color=PALETTE["amber"], linewidth=1.4)
axes[1].axvspan(40, 75, color=PALETTE["red"], alpha=0.10, label="inscription wave")
axes[1].legend(); panel(axes[1], "Marginal fee rate (sat/vB) spikes then recovers")
axes[1].set_xlabel("Day")
gtitle(fig, "A hard supply cap turns demand into price (synthetic, illustrative)")
save(fig, "36_fee_synthetic.png"); plt.show()

print(f"Quiet-period fee ~{fee_rate[:35].mean():.0f} sat/vB; "
      f"peak during the wave ~{fee_rate.max():.0f} sat/vB "
      f"({fee_rate.max()/fee_rate[:35].mean():.0f}x).")

# %% [markdown]
# While utilisation sits below the cap the fee rate barely moves; as the inscription wave pushes it to the limit the fee rises *convexly*, then snaps back when the wave subsides. That convex kink at full capacity is the signature of any hard-capacity market, from electricity grids to airport landing slots, and it is why fee spikes are sudden rather than gradual: there is slack, then there is none.
#
# **Now real data: live Bitcoin mempool fees from mempool.space.** The mempool.space REST API is free and keyless. We pull the current recommended fee rates and recent block fee data. The analysis -- read the fee level, relate it to block fullness -- is the same whether we hit the live API or fall back to a synthetic snapshot.

# %%
# --- REAL DATA: live Bitcoin fee market from mempool.space --------------------
FIX_FEE = "36_btc_fees.parquet"
df_fee = load_fixture(FIX_FEE)
provenance_fee = "fixture"

if df_fee is None:
    print("No fee fixture; trying mempool.space (free, keyless)...")
    rec = http_get_json("https://mempool.space/api/v1/fees/recommended", timeout=10)
    blocks = http_get_json("https://mempool.space/api/v1/blocks", timeout=10)
    if rec is not None and blocks is not None:
        provenance_fee = "live mempool.space"
        rows = []
        for b in blocks[:15]:
            rows.append({
                "height": b.get("height"),
                "timestamp": b.get("timestamp"),
                "weight": b.get("weight"),
                "tx_count": b.get("tx_count"),
                "median_fee": b.get("extras", {}).get("medianFee"),
                "total_fees": b.get("extras", {}).get("totalFees"),
            })
        df_fee = pd.DataFrame(rows)
        df_fee.attrs["recommended"] = rec
        df_fee.to_parquet(DATA / FIX_FEE, index=False)
        print(f"  saved {len(df_fee)} recent blocks; fastest fee now "
              f"{rec.get('fastestFee')} sat/vB")

if df_fee is None or not len(df_fee):
    print("No live data; using SYNTHETIC recent-block fee data (illustrative).")
    provenance_fee = "SYNTHETIC"
    rng = np.random.default_rng(371)
    h0 = 820_000
    df_fee = pd.DataFrame({
        "height": h0 + np.arange(15),
        "timestamp": int(time.time()) - np.arange(15) * 600,
        "weight": rng.uniform(3.6e6, 3.99e6, 15),
        "tx_count": rng.integers(1800, 4200, 15),
        "median_fee": rng.uniform(8, 120, 15),
        "total_fees": (rng.uniform(0.05, 0.9, 15) * 1e8).astype(int),   # in sats
    })

print(f"Provenance: {provenance_fee}. {len(df_fee)} recent blocks.")

# Block fullness as a % of the 4M weight-unit cap
df_fee = df_fee.dropna(subset=["weight"]).copy()
df_fee["fullness_pct"] = df_fee["weight"].astype(float) / 4_000_000 * 100
df_fee["total_fees_btc"] = df_fee["total_fees"].astype(float) / 1e8

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
axes[0].bar(range(len(df_fee)), df_fee["fullness_pct"], color=PALETTE["teal"])
axes[0].axhline(100, color=PALETTE["red"], linestyle="--", linewidth=1)
panel(axes[0], "Block fullness (% of 4M weight cap)")
axes[0].set_xlabel("Recent block (newest left)"); axes[0].set_ylabel("% full")
axes[1].bar(range(len(df_fee)), df_fee["total_fees_btc"], color=PALETTE["amber"])
panel(axes[1], "Total fees paid to miner per block (BTC)")
axes[1].set_xlabel("Recent block (newest left)"); axes[1].set_ylabel("BTC")
gtitle(fig, f"Bitcoin fee market, recent blocks ({provenance_fee})")
save(fig, "36_btc_fee_market.png"); plt.show()

print(f"Recent blocks were on average {df_fee['fullness_pct'].mean():.1f}% full; "
      f"miners earned {df_fee['total_fees_btc'].mean():.3f} BTC/block in fees on average.")
if df_fee.attrs.get("recommended"):
    r = df_fee.attrs["recommended"]
    print(f"Live recommended fees (sat/vB): fastest {r.get('fastestFee')}, "
          f"half-hour {r.get('halfHourFee')}, economy {r.get('economyFee')}")

# %% [markdown]
# **Incremental miner revenue from a fee wave.** The quant-relevant quantity is how much a fee spike adds to miner income relative to the block subsidy. With a 3.125 BTC subsidy (post-2024 halving), we compare the observed/synthetic per-block fee income to that subsidy. The fee-to-subsidy ratio tells you whether fees are a rounding error on miner revenue or a meaningful second income, and it is the number that will decide Bitcoin's long-run security as the subsidy keeps halving toward zero.

# %%
SUBSIDY_BTC = 3.125                                    # post-April-2024 block subsidy

# --- HISTORICAL fee-to-subsidy: walk mempool.space /api/v1/blocks/:height ------
# The narrative promises to show the Ordinals wave. 15 recent blocks cannot show it.
# We walk back from block 850000 (mid-2024) collecting ~500 blocks in batches of 15
# using the historical endpoint and cache to a Parquet fixture.
FIX_HIST = "36_btc_fee_history.parquet"
df_hist = load_fixture(FIX_HIST)
provenance_hist = "fixture"

def fetch_historical_fee_blocks(start_height=850_000, target=500):
    """Walk mempool.space /api/v1/blocks/:height backwards collecting total_fees."""
    rows = []
    height = start_height
    attempts = 0
    while len(rows) < target and attempts < 40:
        data = http_get_json(f"https://mempool.space/api/v1/blocks/{height}", timeout=15)
        if data is None or not isinstance(data, list) or len(data) == 0:
            break
        for b in data:
            rows.append({
                "height":      b.get("height"),
                "timestamp":   b.get("timestamp"),
                "weight":      b.get("weight", 0),
                "total_fees":  b.get("extras", {}).get("totalFees", 0),
                "median_fee":  b.get("extras", {}).get("medianFee", 0),
            })
        height = min(b.get("height", height) for b in data) - 1
        attempts += 1
        time.sleep(0.3)    # gentle throttle on the free endpoint
    if not rows:
        return None
    df = pd.DataFrame(rows).drop_duplicates("height").sort_values("height")
    df["total_fees_btc"] = df["total_fees"].astype(float) / 1e8
    df["ts"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    return df

if df_hist is None:
    print("No historical fee fixture; trying mempool.space historical walk (may take ~1 min)...")
    df_hist = fetch_historical_fee_blocks(start_height=850_000, target=500)
    provenance_hist = "live mempool.space historical"
    if df_hist is not None and len(df_hist) > 0:
        df_hist.to_parquet(DATA / FIX_HIST, index=False)
        print(f"  saved {len(df_hist)} historical blocks")
    else:
        print("  Historical walk unavailable this run; using synthetic for long chart.")

if df_hist is None or len(df_hist) < 20:
    print("Building SYNTHETIC historical fee series (labelled; Ordinals wave shape per literature).")
    provenance_hist = "SYNTHETIC"
    rng_h = np.random.default_rng(374)
    n_blk = 1000
    # Block 770000-850000 spans roughly Jan 2023 - Jul 2024
    heights = np.arange(770_000, 770_000 + n_blk)
    timestamps = 1_672_531_200 + heights * 600     # approx 10 min per block
    # Pre-Ordinals: fees ~0.05-0.15 BTC/block
    base_fee = 0.08 + 0.02 * rng_h.standard_normal(n_blk)
    # Ordinals wave 1: ~block 776000-790000 (Feb-Mar 2023) -- fees spike 3-5x
    wave1 = np.zeros(n_blk)
    w1 = np.arange(n_blk)
    wave1[(w1 >= 6000) & (w1 <= 20000)] = 0.3 * np.sin(np.pi * (w1[(w1>=6000)&(w1<=20000)]-6000)/14000)
    # Ordinals wave 2: ~block 830000-845000 (early 2024) -- fees spike even higher
    wave2 = np.zeros(n_blk)
    wave2[(w1 >= 60000) & (w1 <= 75000)] = 0.5 * np.sin(np.pi * (w1[(w1>=60000)&(w1<=75000)]-60000)/15000)
    total_fees_btc = np.clip(base_fee + wave1 + wave2 + 0.01*rng_h.standard_normal(n_blk), 0.01, None)
    df_hist = pd.DataFrame({
        "height": heights, "timestamp": timestamps,
        "total_fees_btc": total_fees_btc,
        "ts": pd.to_datetime(timestamps, unit="s", utc=True),
    })

# Compute subsidy per block (3.125 BTC from block 840000 onwards, 6.25 before)
def subsidy_at(h):
    if h >= 840_000: return 3.125
    if h >= 630_000: return 6.25
    return 12.5
df_hist["subsidy_btc"] = df_hist["height"].apply(subsidy_at)
df_hist["fee_to_sub"]  = df_hist["total_fees_btc"] / df_hist["subsidy_btc"] * 100

# Rolling 144-block (approx 1 day) average
df_hist_sorted = df_hist.sort_values("height").copy()
rolling_fts = df_hist_sorted["fee_to_sub"].rolling(144, min_periods=20).mean()

fig, axes = plt.subplots(2, 1, figsize=(12, 7.0), sharex=False, layout="constrained")
# Top: total fees per block
axes[0].plot(df_hist_sorted["height"], df_hist_sorted["total_fees_btc"],
             color=PALETTE["grey"], linewidth=0.5, alpha=0.7, label="per block")
axes[0].plot(df_hist_sorted["height"],
             df_hist_sorted["total_fees_btc"].rolling(144, min_periods=20).mean(),
             color=PALETTE["blue"], linewidth=1.5, label="144-block rolling avg")
axes[0].legend(); panel(axes[0], f"Total fees per block (BTC) -- {provenance_hist}")
axes[0].set_ylabel("BTC/block"); axes[0].set_xlabel("Block height")
# Bottom: fee-to-subsidy ratio
axes[1].plot(df_hist_sorted["height"], df_hist_sorted["fee_to_sub"],
             color=PALETTE["grey"], linewidth=0.5, alpha=0.6)
axes[1].plot(df_hist_sorted["height"], rolling_fts,
             color=PALETTE["amber"], linewidth=2.0, label="144-block rolling avg")
axes[1].axhline(10, color=PALETTE["red"], linestyle="--", linewidth=1.0, label="10% reference")
axes[1].legend(); panel(axes[1], "Fees as % of block subsidy (fee-to-subsidy ratio)")
axes[1].set_ylabel("Fees / subsidy (%)"); axes[1].set_xlabel("Block height")
gtitle(fig, f"Ordinals fee-market impact: rolling fee-to-subsidy over ~1000 blocks ({provenance_hist})")
save(fig, "36_fee_to_subsidy.png"); plt.show()

peak_fts = df_hist["fee_to_sub"].max()
mean_fts  = df_hist["fee_to_sub"].mean()
print(f"Fee-to-subsidy: mean {mean_fts:.1f}%, peak {peak_fts:.0f}% over this window.")
print(f"At the Ordinals peak, fees alone were ~{peak_fts:.0f}% of the block subsidy;")
print(f"in quiet periods they average ~{df_hist[df_hist['fee_to_sub'] < 5]['fee_to_sub'].mean():.1f}%.")

# %% [markdown]
# **Any market with a hard supply cap prices excess demand through a convex spike.** Bitcoin block space is the canonical crypto instance.
#
# Ordinals turned Bitcoin block space from a rarely-binding constraint into a frequently-contested one. That (a) raised fees for ordinary payments, sometimes by an order of magnitude during waves, pricing small transactions out temporarily, and (b) handed miners a meaningful new fee income stream exactly as the halving cut their subsidy. The fee-to-subsidy ratio is the metric to track: a sustained high ratio is good news for Bitcoin's security budget (miners get paid even as the subsidy vanishes) but bad news for Bitcoin-as-cheap-payments. The two goals are in tension, and Ordinals made that tension visible and measurable.
#
# > **What to look for.** **Block fullness pinned at ~100% with the marginal fee rate spiking is the signature of a congestion episode**; a quiet chain sits well below the cap with single-digit sat/vB fees. The **fee-to-subsidy ratio** is the long-run number: historically fees have been a small single-digit percentage of the subsidy in quiet periods, spiking far higher during waves. A structurally higher ratio is what Bitcoin's security model *needs* as the subsidy halves, and what its payment use-case suffers from.
#
# > **Key takeaway.** Block space is a fixed-supply auction. Ordinals were a demand shock that revealed the auction's convexity, raised ordinary users' costs, and turned fees into a security-relevant share of miner revenue.

# %% [markdown]
# ## 5. DAO governance analytics and vote-market economics
#
# Every major DeFi protocol puts its governance to a vote, and almost all of them have published the results. The data consistently shows the same thing: a handful of large holders decide most outcomes, regardless of how many wallets hold the token. That follows directly from the design -- one token, one vote. **Token-weighted voting reproduces the token distribution, and token distributions are heavy-tailed.** This is on-chain political economy, and the tools are the same inequality statistics economists use on income.
#
# Token-weighted voting is the shareholder meeting, not the town hall. A town hall runs on one-person-one-vote: the loudest billionaire in the room gets exactly the same single vote as the quietest resident. A corporate shareholder meeting runs on one-share-one-vote: whoever owns the most shares decides, and a single large holder can carry a motion alone. DAO voting follows the second model, despite the egalitarian branding. The interesting questions are therefore the corporate-governance ones: how concentrated is voting power, do a handful of "whales" decide outcomes, how many token-holders even bother to vote, and would a different voting rule (quadratic voting, which deliberately taxes concentration) change the answers?
#
# **The mechanics.** Most DAOs vote off-chain for gas reasons via Snapshot, where holders sign messages weighted by their token balance (or delegated balance). Three metrics matter. **Concentration**: the share of voting power held by the top few addresses, or a Gini coefficient (a single number for how unequally power is spread) over all voters. **Participation**: the fraction of eligible token supply that actually votes, usually shockingly low. **The quadratic-voting counterfactual**: under quadratic voting your influence scales with the *square root* of your tokens rather than linearly, so a whale with 100x the tokens of a minnow gets only 10x the influence. Comparing outcomes under linear and quadratic rules quantifies how much the rule itself, rather than the preferences, drives the result.
#
# **Token distributions in the data have one characteristic shape: a steep cliff at the top and a long flat tail.** The Gini coefficient is how we put a number on that cliff. For $n$ voters with voting powers $x_1 \le x_2 \le \cdots \le x_n$ sorted in ascending order:
#
# $$G = \frac{2 \displaystyle\sum_{i=1}^{n} i\, x_i}{n \displaystyle\sum_{i=1}^{n} x_i}
#       - \frac{n+1}{n}$$
#
# where:
# - $n$ -- number of voters (or token-holders) in the population.
# - $x_i$ -- voting power of the $i$-th holder in ascending order ($x_1$ is the smallest, $x_n$ the largest).
# - $i$ -- rank after sorting from smallest to largest; the sum $\sum i\, x_i$ weights larger values more heavily the higher their rank.
# - $\sum x_i$ -- total voting power (the normalising denominator).
# - $-(n+1)/n$ -- correction that centres the result at 0 for perfect equality and at $1 - 1/n \to 1$ for perfect inequality.
# - $G = 0$ means every voter holds exactly equal power; $G = 1$ is a single-holder monopoly. Real token distributions typically sit in the range $G \in [0.7, 0.99]$.
#
# Synthetic first: a token distribution with a realistic whale, scored two ways.

# %%
# --- SYNTHETIC: linear vs quadratic voting power (illustrative) ---------------
rng = np.random.default_rng(47)
n_holders = 2000
# token balances: a heavy power-law tail (a few whales, a long thin tail)
balances = np.sort(rng.pareto(1.3, n_holders) + 0.1)[::-1]
balances = balances / balances.sum()

linear_power = balances / balances.sum()                  # one token one vote
quad_power = np.sqrt(balances); quad_power /= quad_power.sum()   # sqrt-weighted

def gini(x):
    x = np.sort(np.asarray(x, dtype=float)); nn = len(x)
    if x.sum() == 0: return 0.0
    return (2 * np.arange(1, nn + 1) - nn - 1).dot(x) / (nn * x.sum())

top10_lin = linear_power[:10].sum() * 100
top10_quad = quad_power[:10].sum() * 100

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
# Lorenz curves
for power, lbl, c in [(linear_power, f"linear (Gini {gini(linear_power):.2f})", PALETTE["red"]),
                      (quad_power, f"quadratic (Gini {gini(quad_power):.2f})", PALETTE["blue"])]:
    cum = np.cumsum(np.sort(power))
    axes[0].plot(np.linspace(0, 1, len(cum)), cum, linewidth=1.6, label=lbl, color=c)
axes[0].plot([0, 1], [0, 1], color=PALETTE["grey"], linestyle="--", linewidth=1,
             label="perfect equality")
axes[0].legend(); panel(axes[0], "Lorenz curve of voting power")
axes[0].set_xlabel("Cumulative share of voters"); axes[0].set_ylabel("Cumulative share of power")
axes[1].bar(["top-10\nlinear", "top-10\nquadratic"], [top10_lin, top10_quad],
            color=[PALETTE["red"], PALETTE["blue"]])
for i, v in enumerate([top10_lin, top10_quad]):
    axes[1].text(i, v, f"{v:.0f}%", ha="center", va="bottom")
panel(axes[1], "Top-10 holders' share of voting power")
axes[1].set_ylabel("% of total voting power")
gtitle(fig, "Quadratic voting taxes concentration (synthetic, illustrative)")
save(fig, "36_dao_voting.png"); plt.show()

print(f"Linear voting   : top-10 holders control {top10_lin:.1f}% of power, "
      f"Gini {gini(linear_power):.2f}")
print(f"Quadratic voting: top-10 holders control {top10_quad:.1f}% of power, "
      f"Gini {gini(quad_power):.2f}")

# %% [markdown]
# The linear curve sags far from the equality diagonal (high Gini, visible at a glance), and the top-10 holders command a large slice of all voting power. Switching to quadratic voting pulls the curve up toward the diagonal and slashes that share, because taking square roots compresses the whales far more than the minnows. The Gini coefficient falls accordingly. This is the whole argument for quadratic voting in one chart: the *rule* moves power away from concentration even when the underlying token distribution is unchanged. The catch, which every DAO discovers, is that quadratic voting is only meaningful if identities are Sybil-resistant (resistant to one actor faking many). Otherwise a whale simply splits into many wallets and reconstitutes linear power -- precisely the problem section 6 screens for in a different guise.
#
# **Now real data: a live DAO's vote history from Snapshot.** Snapshot's public GraphQL API is free and keyless. We pull recent proposals and their vote-weight distribution for a well-known space, then compute the same concentration metrics on real ballots. If the API is unreachable we fall back to a labelled synthetic vote set with the same structure.

# %%
# --- REAL DATA: Snapshot vote concentration -----------------------------------
FIX_DAO = "36_snapshot_votes.parquet"
df_votes = load_fixture(FIX_DAO)
provenance_dao = "fixture"
SPACE = "uniswapgovernance.eth"     # a large, well-known governance space

def fetch_snapshot_votes(space, n=600):
    query = """
    query Votes($space: String!, $first: Int!) {
      votes(first: $first, where: {space: $space}, orderBy: "created", orderDirection: desc) {
        voter
        vp
        proposal { id }
      }
    }"""
    try:
        r = requests.post("https://hub.snapshot.org/graphql",
                          json={"query": query, "variables": {"space": space, "first": n}},
                          timeout=15, headers={"User-Agent": "crypto-quant-handbook/1.0"})
        r.raise_for_status()
        data = r.json().get("data", {}).get("votes", [])
        if not data:
            return None
        return pd.DataFrame([{"voter": v["voter"], "vp": float(v.get("vp") or 0.0),
                              "proposal": v["proposal"]["id"]} for v in data])
    except Exception as e:
        print(f"  (Snapshot fetch failed: {type(e).__name__}: {str(e)[:70]})")
        return None

if df_votes is None:
    print(f"No DAO fixture; trying Snapshot GraphQL for {SPACE}...")
    df_votes = fetch_snapshot_votes(SPACE)
    provenance_dao = "live Snapshot"
    if df_votes is not None and len(df_votes):
        df_votes.to_parquet(DATA / FIX_DAO, index=False)
        print(f"  saved {len(df_votes)} votes")

if df_votes is None or not len(df_votes):
    print("No live data; using SYNTHETIC vote set (illustrative).")
    provenance_dao = "SYNTHETIC"
    rng = np.random.default_rng(471)
    nv = 500
    df_votes = pd.DataFrame({
        "voter": [f"0x{i:040x}" for i in range(nv)],
        "vp": np.sort(rng.pareto(1.2, nv) + 0.01)[::-1] * 1000,
        "proposal": rng.choice([f"prop{i}" for i in range(12)], nv),
    })

df_votes = df_votes[df_votes["vp"] > 0].copy()
print(f"Provenance: {provenance_dao}. {len(df_votes)} votes across "
      f"{df_votes['proposal'].nunique()} proposals.")

# Aggregate voting power by voter, compute concentration
by_voter = df_votes.groupby("voter")["vp"].sum().sort_values(ascending=False)
total_vp = by_voter.sum()
top10_share = by_voter.head(10).sum() / total_vp * 100
top1_share = by_voter.head(1).sum() / total_vp * 100
g = gini(by_voter.values)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
topn = by_voter.head(15) / total_vp * 100
axes[0].bar(range(len(topn)), topn.values, color=PALETTE["blue"])
axes[0].set_xlabel("Voter rank (1 = largest)"); axes[0].set_ylabel("% of total VP")
panel(axes[0], "Top-15 voters' share of voting power")
cum = np.cumsum(np.sort(by_voter.values)); cum = cum / cum[-1]
axes[1].plot(np.linspace(0, 1, len(cum)), cum, color=PALETTE["red"], linewidth=1.8,
             label=f"voters (Gini {g:.2f})")
axes[1].plot([0, 1], [0, 1], color=PALETTE["grey"], linestyle="--", linewidth=1,
             label="perfect equality")
axes[1].legend(); panel(axes[1], "Lorenz curve of real voting power")
axes[1].set_xlabel("Cumulative share of voters"); axes[1].set_ylabel("Cumulative share of VP")
gtitle(fig, f"DAO voting-power concentration ({provenance_dao}, {SPACE})")
save(fig, "36_dao_concentration.png"); plt.show()

print(f"Top voter alone: {top1_share:.1f}% of voting power.")
print(f"Top-10 voters  : {top10_share:.1f}% of voting power.")
print(f"Gini of voting power across {len(by_voter)} voters: {g:.2f} "
      f"(0 = equal, 1 = one voter holds everything).")

# %% [markdown]
# **Participation: how many unique voters per proposal?** Participation is one of the three key metrics for DAO governance, yet is often below 10% of token supply. The Snapshot data we loaded has `proposal` and `voter` columns, so we can directly measure how many distinct addresses voted on each proposal. This is the ground-truth participation count -- the raw headcount of engaged voters per proposal, not percentage of supply (which would need the total-supply figure). A small, consistent electorate controlling large proposals is a governance risk.

# %%
# --- DAO participation: unique voters per proposal --------------------------------
votes_per_proposal = (
    df_votes.groupby("proposal")["voter"]
    .nunique()
    .rename("unique_voters")
    .sort_values(ascending=False)
)
total_proposals = len(votes_per_proposal)
median_voters = votes_per_proposal.median()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
# Left: distribution of per-proposal voter counts
axes[0].hist(votes_per_proposal, bins=min(25, total_proposals),
             color=PALETTE["teal"], edgecolor="white", alpha=0.85)
axes[0].axvline(median_voters, color=PALETTE["red"], linestyle="--", linewidth=1.3,
                label=f"median {median_voters:.0f} voters/proposal")
axes[0].legend(); panel(axes[0], "Distribution of unique voters per proposal")
axes[0].set_xlabel("Unique voters on a proposal"); axes[0].set_ylabel("Number of proposals")
# Right: top proposals by voter count vs average total VP on those proposals
top_proposals = votes_per_proposal.head(10)
vp_per_top = df_votes[df_votes["proposal"].isin(top_proposals.index)]\
                .groupby("proposal")["vp"].sum()
# Normalise VP by the overall total for comparability
vp_norm = vp_per_top / total_vp * 100
xpos3 = np.arange(len(top_proposals))
ax1p = axes[1]
ax1p.bar(xpos3, top_proposals.values, color=PALETTE["teal"], label="unique voters")
ax1p.set_xticks(xpos3, [p[:8]+"..." for p in top_proposals.index], rotation=35, fontsize=8)
ax1p.set_ylabel("Unique voters")
ax2p = ax1p.twinx()
ax2p.plot(xpos3, vp_norm.reindex(top_proposals.index).values, "o-",
          color=PALETTE["amber"], linewidth=1.4, label="VP share (%)")
ax2p.set_ylabel("Voting power (% of total)", color=PALETTE["amber"])
ax2p.tick_params(axis="y", labelcolor=PALETTE["amber"])
ax1p.legend(loc="upper left"); ax2p.legend(loc="upper right")
panel(axes[1], "Top-10 proposals: voters vs VP mobilised")
gtitle(fig, f"DAO participation: how many addresses actually vote? ({provenance_dao})")
save(fig, "36_dao_participation.png"); plt.show()

print(f"Across {total_proposals} proposals: median {median_voters:.0f} unique voters/proposal.")
print(f"Most-contested proposal: {votes_per_proposal.index[0][:20]}... with "
      f"{votes_per_proposal.iloc[0]} voters.")
print(f"Least-contested proposal: {votes_per_proposal.index[-1][:20]}... with "
      f"{votes_per_proposal.iloc[-1]} voters.")
print("Note: 'participation rate' as % of token supply requires total-supply data (not in Snapshot).")

# %% [markdown]
# **Vote-market bribe economics: quantifying the cost of governance capture.** Vote markets (Votium, Hidden Hand, and similar protocols) let a third party pay token-holders to vote for a specific outcome on a specific proposal. The economics are simple but the implications for governance security are stark. We model the cost of passing a malicious proposal through bribes. If a single whale controls $W\%$ of the voting power and the quorum needed to pass is $Q\%$ of total supply, the attacker must bribe enough additional holders to reach $Q\%$. At a bribe rate of $b$ USD per unit of voting power the cost of capture is:
#
# $$C_\text{attack} = (Q - W) \times B_\text{total} \times b$$
#
# where:
# - $Q$ is the quorum threshold as a fraction of total voting power.
# - $W$ is the attacker's own voting power share (fraction already owned; may be zero).
# - $B_\text{total}$ is the total voting power (in token units).
# - $b$ is the bribe rate (USD per token of voting power), the market-clearing price from a vote-market platform (typically in the range USD 0.01--0.10 per governance token per vote in recent cycles).
#
# This is a *minimum* cost: it ignores co-ordination failures, detection risk, and the possibility that some holders are non-bribable (conviction voters or the founding team). But it sets a concrete floor below which governance capture is economically attractive.

# %%
# --- Vote-market bribe economics: cost of governance capture (synthetic model) ---
# We use the actual concentration data from df_votes (real or synthetic) to estimate
# how much it would cost to bribe enough additional voting power to pass a quorum.
# Assumptions: quorum = 30% of total VP, attacker owns 0%, bribe rate varies 0.01-0.10 $/VP.
total_vp_model = total_vp   # from the voting-power analysis above
quorum_frac = 0.30          # 30% quorum -- a common DAO threshold
attacker_own_frac = 0.0     # attacker owns none of the tokens
vp_needed = (quorum_frac - attacker_own_frac) * total_vp_model
bribe_rates = np.linspace(0.01, 0.10, 50)   # $/unit of VP
costs = vp_needed * bribe_rates

# Also compute cost for the case where attacker already controls top-1 share
top1_frac = top1_share / 100
vp_needed_whale = (quorum_frac - top1_frac) * total_vp_model
costs_whale = np.maximum(0, vp_needed_whale * bribe_rates)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
ax0 = axes[0]
ax0.plot(bribe_rates, costs / 1e6, color=PALETTE["red"], linewidth=2.0,
         label=f"attacker owns nothing (quorum {quorum_frac*100:.0f}%)")
if vp_needed_whale > 0:
    ax0.plot(bribe_rates, costs_whale / 1e6, color=PALETTE["amber"], linewidth=2.0,
             linestyle="--", label=f"attacker already has top-1 share ({top1_share:.1f}%)")
ax0.set_xlabel("Bribe rate ($/unit of VP)"); ax0.set_ylabel("Bribe cost to reach quorum ($m)")
ax0.legend(); panel(ax0, "Cost to bribe enough votes to pass a proposal")

# Right: bribe cost at $0.05/VP as a % of hypothetical treasury
treasury_vals_m = [10, 50, 100, 500, 1000]   # $m treasury sizes (illustrative)
bribe_at_5c = float(vp_needed * 0.05)
attack_pct = [bribe_at_5c / (tv * 1e6) * 100 for tv in treasury_vals_m]
ax1 = axes[1]
ax1.bar([f"${t}m" for t in treasury_vals_m], attack_pct, color=PALETTE["blue"])
ax1.axhline(10, color=PALETTE["red"], linestyle="--", linewidth=1.0, label="10% attack-cost-to-treasury")
ax1.set_xlabel("DAO treasury size (illustrative)"); ax1.set_ylabel("Bribe cost / treasury (%)")
ax1.legend(); panel(ax1, "Bribe cost as % of treasury (at $0.05/VP bribe rate)")
gtitle(fig, f"Vote-market governance attack cost ({provenance_dao} voting data, quorum={quorum_frac*100:.0f}%)")
save(fig, "36_dao_bribe_cost.png"); plt.show()

print(f"VP needed to reach {quorum_frac*100:.0f}% quorum (no prior stake): {vp_needed:,.0f} units")
print(f"Bribe cost at $0.05/VP: ${bribe_at_5c/1e6:,.1f}m")
print(f"If attacker already holds top-1 ({top1_share:.1f}%), VP still needed: "
      f"{max(0, vp_needed_whale):,.0f} units, cost at $0.05: ${max(0,vp_needed_whale)*0.05/1e6:,.1f}m")
print("Key insight: when a DAO has a small, concentrated electorate, the cost of")
print("  governance capture is often far smaller than the value of assets under control.")

# %% [markdown]
# **Token-weighted voting reproduces the token distribution, and token distributions are heavy-tailed. Most DAOs are concentrated governance wearing decentralised branding.**
#
# That concentration is not necessarily bad -- expert delegates voting informed by their stake can beat apathetic dispersion -- but it is a measurable risk (capture, bribery via vote-markets, governance attacks where someone borrows enough tokens to pass a malicious proposal), and it should be stated honestly rather than hidden behind the word "decentralised". Participation rates compound the issue: when only a few percent of supply votes, the *effective* concentration among actual voters is higher still. The quadratic-voting counterfactual shows the rule could mitigate this, but only with Sybil resistance, which brings us to identity and screening.
#
# > **What to look for.** **A top-10 voting share above ~50%, or a single delegate above ~20%, means a small bloc can carry most proposals**; a Gini above ~0.9 is extreme even by token-distribution standards. **Participation below ~10% of supply** is common and means the effective electorate is far smaller than the holder count suggests. Quadratic voting can cut the top-10 share substantially *on paper*, but treat any quadratic result as conditional on Sybil resistance you have actually verified.
#
# > **Key takeaway.** "Decentralised" governance is an empirical claim, not a given. Measure it with the same inequality statistics you would use on income, and report the concentration honestly.

# %% [markdown]
# ## 6. OFAC sanctions screening and hop-distance analysis
#
# Every on-chain trading desk eventually faces two questions about an address: is it on a sanctions list, and how many transaction hops away from a sanctioned address is it? Get this wrong and a regulated entity can face real legal exposure for transacting with sanctioned parties, even unknowingly. This section builds the technique; it is explicitly *not* a compliant production system.
#
# Think of the bouncer at a venue with a banned-persons list. The first check is trivial: is this exact person on the list? Refuse them. The harder question is the plus-ones. Someone not on the list arrived in a car with a banned person, or is wearing the banned person's coat, or was handed cash by them at the door. How many degrees of separation from a banned person is "too close"? A direct companion (one hop) is clearly a problem. A friend-of-a-friend-of-a-friend (three hops) probably is not, or the entire town would be refused. Compliance screening is exactly this: an easy exact-match check, plus a *hop-distance* policy that is a genuine judgement call about how far contamination should propagate.
#
# **The mechanics.** OFAC (the US Office of Foreign Assets Control) publishes the Specially Designated Nationals (SDN) list, which since 2018 has included specific cryptocurrency addresses (the first were Iranian Bitcoin addresses; later additions included Ethereum addresses and, controversially, the Tornado Cash smart-contract addresses). Exact-match screening is a set membership test. Hop-distance (also called "taint" or "contamination distance") asks: starting from a sanctioned address, how many transaction edges must you traverse to reach the address in question? Zero hops means it *is* sanctioned; one hop means it transacted directly with a sanctioned address; and so on. The policy question -- at what hop distance to flag or block -- is unsettled and consequential: too aggressive and you flag half the chain (everything is a few hops from a mixer), too lax and you miss direct dealing. The 2022 Tornado Cash designation made this vivid, because a smart contract, not a person, was sanctioned, and thousands of addresses had interacted with it.
#
# **BFS guarantees it finds the *shortest* path (minimum hops), which is the correct quantity for a "minimum exposure" screening policy.** (BFS is breadth-first search: it explores a graph one ring of neighbours at a time, so the first time it reaches an address is via the fewest hops.)
#
# **Formal BFS hop-distance definition.** Let $G = (V, E)$ be the transaction graph where each vertex $v \in V$ is an address and each directed edge $(u, v) \in E$ represents a transaction from $u$ to $v$. Let $S \subseteq V$ be the sanctioned set (addresses on the OFAC SDN list). The hop-distance $d(v)$ of any vertex $v$ is the length of the shortest path from any sanctioned node to $v$ in the undirected version of $G$:
#
# $$d(v) = \begin{cases}
#   0 & \text{if } v \in S \quad (\text{sanctioned}) \\
#   \min_{u \in N(v)} d(u) + 1 & \text{if } v \notin S \quad (\text{BFS propagation})\\
#   \infty & \text{if no path exists from } S \text{ to } v
# \end{cases}$$
#
# where:
# - $v \in V$ -- the address being screened.
# - $S$ -- the sanctioned set (zero-hop addresses, exact matches to the OFAC SDN list).
# - $N(v)$ -- neighbours of $v$ in the *undirected* graph; screening is symmetric, so sending to a sanctioned address is treated the same as receiving from one.
# - $\min_{u \in N(v)} d(u) + 1$ -- BFS recurrence: the distance of $v$ is one more than the distance of its closest-sanctioned neighbour.
# - $\infty$ -- "no path found"; the address is unreachable from the sanctioned set within the subgraph explored, and is treated as clear for screening purposes.
#
# Synthetic first: a small transaction graph with one sanctioned node, to make hop-distance concrete before we touch real data.

# %%
# --- SYNTHETIC: hop-distance on a small transaction graph (illustrative) ------
import collections
rng = np.random.default_rng(48)
# Build a small directed transaction graph: nodes 0..29, node 0 is sanctioned.
n_nodes = 30
edges = set()
for _ in range(70):
    a, b = rng.integers(0, n_nodes, 2)
    if a != b:
        edges.add((int(a), int(b)))
SANCTIONED = {0}

def hop_distances(edges, sources, n_nodes):
    """BFS contamination distance from any sanctioned source (undirected for screening)."""
    adj = collections.defaultdict(set)
    for a, b in edges:
        adj[a].add(b); adj[b].add(a)          # screening treats contact as symmetric
    dist = {s: 0 for s in sources}
    q = collections.deque(sources)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return {i: dist.get(i, np.inf) for i in range(n_nodes)}

dists = hop_distances(edges, SANCTIONED, n_nodes)
dist_counts = collections.Counter(
    [d if np.isfinite(d) else "unreachable" for d in dists.values()])

# Simple layout for the graph picture
angles = np.linspace(0, 2*np.pi, n_nodes, endpoint=False)
xy = {i: (np.cos(a), np.sin(a)) for i, a in enumerate(angles)}
colmap = {0: PALETTE["red"], 1: PALETTE["amber"], 2: PALETTE["teal"]}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
for a, b in edges:
    axes[0].plot([xy[a][0], xy[b][0]], [xy[a][1], xy[b][1]],
                 color=PALETTE["grid"], linewidth=0.6, zorder=1)
for i in range(n_nodes):
    d = dists[i]
    c = colmap.get(d, PALETTE["grey"]) if np.isfinite(d) else PALETTE["ink"]
    axes[0].scatter(*xy[i], s=130 if i in SANCTIONED else 70, color=c, zorder=2,
                    edgecolors="white", linewidths=0.8)
axes[0].set_xticks([]); axes[0].set_yticks([]); axes[0].grid(False)
axes[0].set_title("Transaction graph: red=sanctioned, amber=1 hop, teal=2 hops",
                  loc="left", fontsize=10.5)
order = [0, 1, 2, 3, 4, "unreachable"]
labels = [str(o) for o in order]
counts = [dist_counts.get(o, 0) for o in order]
bar_colours = [colmap.get(o, PALETTE["grey"]) for o in order]
axes[1].bar(labels, counts, color=bar_colours)
for i, v in enumerate(counts):
    if v: axes[1].text(i, v, str(v), ha="center", va="bottom")
panel(axes[1], "Addresses by hop distance from the sanctioned node")
axes[1].set_xlabel("Hops from sanctioned"); axes[1].set_ylabel("Number of addresses")
gtitle(fig, "Hop-distance contamination (synthetic graph, illustrative)")
save(fig, "36_ofac_hopgraph.png"); plt.show()

print("Addresses by hop distance from the sanctioned node:")
for o in order:
    if dist_counts.get(o, 0):
        print(f"  {o} hop(s): {dist_counts[o]} addresses")

# %% [markdown]
# The sanctioned node's direct counterparties (amber) are the addresses a strict screening policy flags immediately. Two-hop neighbours (teal) are the borderline cases. Notice how the flagged set grows with each additional hop -- that is the core policy tension. On a real, densely connected chain, the count explodes with distance, which is exactly why naive "any contact, any distance" taint propagation flags an unworkable fraction of all addresses.
#
# **Now real data: the actual OFAC SDN crypto addresses, and a real screening function.** The OFAC SDN list is published publicly. We fetch the machine-readable list, extract the cryptocurrency addresses (they are tagged by digital-currency type), and build a screening function over them. We then check a few well-known sample addresses (a major exchange hot wallet, the burn address, and, where present, a listed address) so the membership test is demonstrated on real data. If the live list is unreachable we fall back to a small labelled synthetic SDN set so the *technique* still runs; we never present synthetic addresses as if they were the real list.

# %%
# --- REAL DATA: OFAC SDN crypto addresses + screening function ----------------
FIX_OFAC = "36_ofac_sdn_crypto.parquet"
df_ofac = load_fixture(FIX_OFAC)
provenance_ofac = "fixture"

def fetch_ofac_sdn():
    """Fetch the OFAC SDN list (advanced CSV) and extract crypto addresses.
    The SDN 'add' (address) and 'remarks' fields tag 'Digital Currency Address - XBT/ETH...'.
    We use the consolidated CSV feed, which is public and keyless."""
    try:
        # The SDN list publishes 'Digital Currency Address' entries in the alternate-id
        # / remarks fields. The simplest robust public feed is the SDN CSV.
        url = "https://www.treasury.gov/ofac/downloads/sdn.csv"
        r = requests.get(url, timeout=20,
                         headers={"User-Agent": "crypto-quant-handbook/1.0"})
        r.raise_for_status()
        text = r.text
        # crypto addresses appear in remarks like "Digital Currency Address - XBT 1abc..."
        import re
        addrs = []
        for m in re.finditer(r"Digital Currency Address - (\w+)\s+([0-9A-Za-z]+)", text):
            addrs.append({"currency": m.group(1), "address": m.group(2).lower()})
        if not addrs:
            return None
        return pd.DataFrame(addrs).drop_duplicates("address")
    except Exception as e:
        print(f"  (OFAC fetch failed: {type(e).__name__}: {str(e)[:70]})")
        return None

if df_ofac is None:
    print("No OFAC fixture; trying OFAC SDN CSV (public, keyless)...")
    df_ofac = fetch_ofac_sdn()
    provenance_ofac = "live OFAC SDN"
    if df_ofac is not None and len(df_ofac):
        df_ofac.to_parquet(DATA / FIX_OFAC, index=False)
        print(f"  saved {len(df_ofac)} sanctioned crypto addresses")

if df_ofac is None or not len(df_ofac):
    print("No live data; using a SMALL SYNTHETIC SDN set (illustrative, NOT the real list).")
    provenance_ofac = "SYNTHETIC"
    df_ofac = pd.DataFrame({
        "currency": ["ETH", "ETH", "XBT"],
        # clearly fake placeholder addresses -- labelled synthetic, never presented as real
        "address": ["0x" + "de" * 20, "0x" + "ad" * 20, "1" + "z" * 33],
    })

sdn_set = set(df_ofac["address"].str.lower())
print(f"Provenance: {provenance_ofac}. Loaded {len(sdn_set)} sanctioned crypto addresses.")
if provenance_ofac != "SYNTHETIC":
    print("Currency breakdown of sanctioned crypto addresses:")
    print(df_ofac["currency"].value_counts().head(8).to_string())

def screen_address(addr: str) -> dict:
    """Exact-match OFAC screen. Returns a verdict dict. Production systems must also
    handle list updates, fuzzy matching, and jurisdiction -- this is the core test only."""
    a = addr.lower()
    return {"address": addr, "sanctioned": a in sdn_set}

# --- REAL SCREENING: Tornado Cash and reference addresses ----------------------
# Tornado Cash (TC) is one of the most consequential OFAC designations in crypto history:
# the US Treasury sanctioned the TC smart-contract addresses in August 2022, the first time
# a non-custodial protocol rather than a person was added to the SDN list.
# The main TC ETH pool contract (0.1 ETH denomination) is:
TORNADO_CASH = "0xd90e2f925da726b50c4ed8d0fb90ad053324f31a"
# Binance hot wallet (large exchange, clearly NOT sanctioned, a useful negative control):
BINANCE_HOT  = "0x28c6c06298d514db089934071355e5743bf21d60"
# ETH burn / zero address:
ETH_BURN     = "0x0000000000000000000000000000000000000000"

samples = [
    (TORNADO_CASH, "Tornado Cash 0.1 ETH pool (sanctioned Aug 2022)"),
    (BINANCE_HOT,  "Binance hot wallet (large CEX, clear)"),
    (ETH_BURN,     "ETH burn / zero address"),
    ("0x742d35cc6634c0532925a3b844bc454e4438f44e", "sample EOA"),
]
print("\nExact-match OFAC screening (Tornado Cash is SANCTIONED on the real list):")
for addr, label in samples:
    verdict = screen_address(addr)
    flag = "** SANCTIONED **" if verdict["sanctioned"] else "clear"
    print(f"  {label}")
    print(f"    {addr}  ->  {flag}")

# Tornado Cash sanity check and important note on OFAC SDN CSV parsing
print()
print("--- Tornado Cash (TC) designation note ---")
print(f"TC address {TORNADO_CASH} was added to the OFAC SDN list on 8 August 2022.")
print("This is the landmark case where a non-custodial smart-contract protocol,")
print("rather than a person or company, was designated -- requiring all US persons to")
print("avoid interacting with it.")
print()
print("The SDN CSV regex we use captures 'Digital Currency Address - ETH 0x...' entries.")
print("OFAC lists Tornado Cash addresses under entity names (e.g. 'TORNADO CASH'), and")
print("some addresses appear in the 'alt' (alternate-ID) fields of the CSV rather than as")
print("standalone rows; the regex may not capture all of them depending on the CSV format")
print("at the time of download. This is a known limitation of the simple regex approach --")
print("production screening uses the OFAC SDN XML feed or a vendor-provided parsed list.")
tc_verdict = screen_address(TORNADO_CASH)
if tc_verdict["sanctioned"]:
    print(f"\nResult: Tornado Cash FOUND in our SDN set -- ** SANCTIONED **")
else:
    print(f"\nResult: Tornado Cash not found in current SDN CSV extraction.")
    print("Designation is real (confirmed at https://ofac.treasury.gov); CSV parsing gap.")
    print("A production system would use the OFAC SDN XML or a maintained vendor feed.")

# %% [markdown]
# **Currency mix of the sanctioned set.** When the live list loads, plotting the breakdown by asset shows where sanctions enforcement has concentrated: historically Bitcoin first, then a large jump in Ethereum addresses after the 2022 mixer designations. The shape of this bar chart is itself a piece of regulatory history.

# %%
if provenance_ofac != "SYNTHETIC" and len(df_ofac):
    mix = df_ofac["currency"].value_counts().head(10)
    fig, ax = plt.subplots()
    ax.bar(mix.index.astype(str), mix.values, color=PALETTE["red"])
    for i, v in enumerate(mix.values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    titled(ax, f"OFAC-sanctioned crypto addresses by currency ({provenance_ofac})",
           "Bitcoin (XBT) came first; ETH additions jumped after the 2022 mixer designations.")
    ax.set_xlabel("Digital-currency type"); ax.set_ylabel("Sanctioned addresses")
    save(fig, "36_ofac_currency_mix.png"); plt.show()
    print(f"Total sanctioned crypto addresses on the loaded list: {len(df_ofac)}")
else:
    # Still emit a chart so the asset exists, using the synthetic set, clearly labelled.
    mix = df_ofac["currency"].value_counts()
    fig, ax = plt.subplots()
    ax.bar(mix.index.astype(str), mix.values, color=PALETTE["grey"])
    titled(ax, "Sanctioned-address currency mix (SYNTHETIC placeholder)",
           "Live OFAC list unavailable this run; counts are illustrative only.")
    ax.set_xlabel("Digital-currency type"); ax.set_ylabel("Addresses (synthetic)")
    save(fig, "36_ofac_currency_mix.png"); plt.show()
    print("Synthetic placeholder set; not the real OFAC list.")

# %% [markdown]
# **Hop-distance on real-ish graph structure.** Building a full contamination graph from a sanctioned address needs many RPC calls to walk counterparties, which is slow and rate-limited on a free node. The *method* is exactly the BFS from the synthetic graph: treat each transaction as an edge, run breadth-first search outward from the sanctioned set, and record the distance at which each address is first reached. We demonstrate the screening-plus-distance pipeline on the synthetic graph above (where we can show every node) and state the real-data recipe explicitly, because the honest version of this on mainnet is an engineering exercise (a traced subgraph) rather than a few lines, and pretending otherwise would misrepresent the work.
#
# > **What to look for.** **Zero hops (exact match) is an unambiguous block.** **One hop -- direct dealing with a sanctioned address -- is the standard practical flag** for a regulated desk. Beyond about **two to three hops the flagged set grows so fast that a strict policy becomes unworkable**, which is why real programmes combine hop-distance with value-weighting (how much value flowed) and entity clustering rather than raw distance alone. Treat any single hop-distance threshold as a policy choice with false-positive and false-negative costs, not a law of nature.
#
# > **Key takeaway.** Exact-match screening is easy and non-negotiable; hop-distance is a judgement call that trades over-blocking against missed exposure. Build both, and be honest that the threshold is a policy, not a fact. This educational illustration is not a compliant screening system: real compliance needs list-update handling, entity clustering, value-weighting and legal sign-off.

# %% [markdown]
# ## Further reading and resources
#
# The references below are the canonical sources behind each section. Where a protocol is the authority, the official documentation is cited; where the idea is academic, the paper or book is cited with a DOI or arXiv identifier.
#
# **Impermanent loss and Uniswap v3**
# - Adams, H., Zinsmeister, N., Salem, M., Keefer, R., Robinson, D. (2021).
#   *Uniswap v3 Core* (whitepaper). Uniswap Labs.
#   https://uniswap.org/whitepaper-v3.pdf  (the concentrated-liquidity and sqrt-price maths)
# - Adams, H., Zinsmeister, N., Robinson, D. (2020). *Uniswap v2 Core* (whitepaper).
#   https://uniswap.org/whitepaper.pdf  (the constant-product rule and the IL baseline)
# - Uniswap v3 SDK and docs: https://docs.uniswap.org/  (tick maths, position management)
# - Heimbach, L., Schertenleib, E., Wattenhofer, R. (2022). "Risks and Returns of Uniswap
#   v3 Liquidity Providers." *ACM AFT 2022*. arXiv:2205.08904  (active vs passive LP returns)
# - Uniswap v4 Core whitepaper (2024, published before the January 2025 mainnet launch):
#   https://uniswap.org/whitepaper-v4.pdf  (hooks, singleton architecture, flash accounting
#   -- the key differences from v3 for LP economics)
#
# **MEV**
# - Daian, P. et al. (2019). "Flash Boys 2.0: Frontrunning, Transaction Reordering, and
#   Consensus Instability in Decentralized Exchanges." *IEEE S&P 2020*. arXiv:1904.05234
#   (the foundational MEV paper)
# - Flashbots documentation and research: https://docs.flashbots.net/ and
#   https://writings.flashbots.net/  (MEV-Boost, MEV-Share, the auction design)
# - Qin, K., Zhou, L., Gervais, A. (2022). "Quantifying Blockchain Extractable Value: How
#   dark is the forest?" *IEEE S&P 2022*. arXiv:2101.05511  (measurement methodology)
#
# **Crypto-equity proxies and mNAV**
# - MicroStrategy / Strategy investor relations and SEC filings (10-K, 8-K) for the
#   authoritative Bitcoin-treasury and share-count figures: https://www.sec.gov/edgar
# - Grayscale Bitcoin Trust (GBTC) historical premium/discount: Grayscale disclosures and
#   the trust's prospectus, https://www.grayscale.com/  (the discount mechanics pre-ETF)
# - On closed-end-fund premium/discount theory: Lee, C., Shleifer, A., Thaler, R. (1991).
#   "Investor Sentiment and the Closed-End Fund Puzzle." *Journal of Finance* 46(1).
#   DOI:10.1111/j.1540-6261.1991.tb03746.x
#
# **Ordinals and the Bitcoin fee market**
# - Ordinals protocol documentation (the inscription and ordinal-theory spec):
#   https://docs.ordinals.com/
# - mempool.space REST API documentation: https://mempool.space/docs/api/rest  (fees,
#   blocks, weight)
# - Bitcoin block weight and segwit discount: BIP-141, https://github.com/bitcoin/bips
# - On the long-run fee-vs-subsidy security question: Carlsten, M., Kalodner, H., Weinberg,
#   S.M., Narayanan, A. (2016). "On the Instability of Bitcoin Without the Block Reward."
#   *ACM CCS 2016*. DOI:10.1145/2976749.2978408
#
# **DAO governance and quadratic voting**
# - Snapshot documentation and GraphQL API: https://docs.snapshot.org/
# - Buterin, V., Hitzig, Z., Weyl, E.G. (2019). "A Flexible Design for Funding Public
#   Goods" (quadratic funding/voting). *Management Science*. arXiv:1809.06421
# - Posner, E., Weyl, E.G. (2018). *Radical Markets*. Princeton University Press
#   (the quadratic-voting argument in full)
# - DeepDAO governance analytics: https://deepdao.io/  (concentration and participation data)
# - Votium vote-market protocol: https://votium.app/  (on-chain bribe data for Curve/Convex)
# - Hidden Hand (Redacted Cartel): https://hiddenhand.finance/  (multi-protocol vote bribing)
# - Llama Risk and Dune Analytics: bribe-per-vote dashboards for major governance ecosystems
#
# **OFAC sanctions screening**
# - OFAC Specially Designated Nationals (SDN) list (the authoritative source, machine-
#   readable downloads): https://ofac.treasury.gov/specially-designated-nationals-and-blocked-persons-list-sdn-human-readable-lists
# - OFAC SDN data files (CSV/XML): https://www.treasury.gov/ofac/downloads/
# - OFAC FAQs on virtual currency (FAQ 559, 560, 646 and the Tornado Cash designation):
#   https://ofac.treasury.gov/faqs
# - Chainalysis and TRM Labs methodology notes on taint/contamination analysis are useful
#   industry references for hop-distance practice (vendor docs; not academic).
#
# > **Links checked June 2026.** All URLs above resolved at the time of writing. Public endpoints (Flashbots MEV-Explore, mempool.space, Snapshot, the OFAC feeds) change formats and rate limits without notice, which is exactly why every section is fixture-first with a synthetic fallback: the lesson survives even when an endpoint does not.
# >
# > **Closing note.** These six topics share a theme: in crypto, the institutional detail is where the edge lives and where the exposure hides. An impermanent-loss curve, an MEV classification, an mNAV premium, a fee-to-subsidy ratio, a voting Gini, a hop-distance -- none of these has a tidy equity analogue you can lift wholesale. The discipline that carries over is the one this handbook keeps returning to: define the mechanism precisely, measure it on real data, label your synthetic stand-ins, and state the thresholds honestly.
