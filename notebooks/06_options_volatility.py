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
# # Module 6: Options volatility -- the vol stack
#
# **The options market is a probability-printing machine.** Every price quoted on a call
# or a put encodes a view. It says how wide participants think the distribution of outcomes
# is, where they think the tail risks sit, and how much insurance premium the market demands
# to carry those tails. This module extracts all of that from free Deribit data. It builds
# what practitioners call "the vol stack": a layered read that runs from implied-volatility
# level, to smile, to term structure, to dealer positioning, to the full implied probability
# distribution.
#
# Each section follows the same order: everyday intuition, then a synthetic demonstration,
# then real Deribit data, then interpretation. **Key takeaway** callouts mark the lines worth
# remembering. **What to look for** callouts name the figures, values and thresholds that
# matter. Look-ahead and leakage are covered in full where the topic touches modelling.
#
# **What we will cover**
#
# 1. Option chains, Black-Scholes and implied volatility from scratch
# 2. Implied versus realised volatility and the variance risk premium
# 3. The IV smile: 25-delta skew and risk reversals
# 4. Term structure, DVOL and event-driven kinks
# 5. Dealer gamma exposure (GEX)
# 6. Breeden-Litzenberger: the implied probability distribution
#
# A **Further reading and resources** section at the end collects canonical papers, books
# and documentation.
#
# > **Data:** Deribit public REST (option chain snapshot and DVOL history, free, no key).
# > Fixtures committed under `data/` so the notebook runs offline.
# > BTC daily OHLCV from Binance (free, no key) for the realised-volatility leg.
# > Nothing here is investment advice. It is an educational walkthrough of options
# > analytics built from first principles on public data.
#

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
import scipy.stats as ss
import requests

# np.trapezoid is the NumPy 2.x name (np.trapz is removed in 2.0).
# Use a shim for forward compatibility.
_trapz = getattr(np, "trapezoid", None) or np.trapz

sys.path.append(str(Path.cwd().parent))
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()

REPO   = Path.cwd().parent
ASSETS = REPO / "assets"
DATA   = REPO / "data"
ASSETS.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name)
    return fig

# Title helpers for multi-panel grids. House rule: titled() is for full-width
# single charts only; small subplots each get one short title.
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ## 1. Option chains, Black-Scholes and implied volatility
#
# A call option is insurance against a price move. You pay a premium today for the right
# to buy BTC at a fixed price (the *strike*) on a future date (the *expiry*). A put is
# the symmetric right to sell at the strike, paying off if the price falls. Together they
# let us extract the market's full view of future uncertainty, direction, and tail risk.
# The insurer -- the option seller -- prices the premium by estimating how wide the outcome
# distribution is. That estimate, inferred from the observed market price, is the
# *implied volatility*.
#
# We start with the Black-Scholes formula written out precisely, then build it in code and
# test it on synthetic inputs.
#

# %% [markdown]
# ### 1.1a The Black-Scholes formula: LaTeX and term glossary
#
# What is the fair price of the right to buy BTC at a fixed strike on a future date?
# Black-Scholes answers that question for a European call option:
#
# $$C = S \, N(d_1) - K \, e^{-rT} \, N(d_2)$$
#
# where
#
# $$d_1 = \frac{\ln(S/K) + (r + \tfrac{1}{2}\sigma^2)\,T}{\sigma\sqrt{T}}, \qquad
#   d_2 = d_1 - \sigma\sqrt{T}$$
#
# and the corresponding **put** price (from put-call parity) is:
#
# $$P = K \, e^{-rT} \, N(-d_2) - S \, N(-d_1)$$
#
# **What each symbol means:**
#
# | Symbol | Meaning |
# |--------|---------|
# | $S$ | Current spot price of the underlying (USD per BTC) |
# | $K$ | Strike price: the price at which the option holder may buy (call) or sell (put) |
# | $T$ | Time to expiry in **years** (e.g. 30 days = 30/365 $\approx$ 0.082) |
# | $r$ | Continuously-compounded risk-free interest rate (decimal; 5 % = 0.05) |
# | $\sigma$ | Annualised volatility (decimal; 60 % = 0.60) -- the key unknown |
# | $N(\cdot)$ | Standard normal CDF: $N(x) = \Pr(Z \le x)$ for $Z \sim \mathcal{N}(0,1)$ |
# | $d_1$ | Normalised measure of how far in-the-money the option is, adjusted for carry and vol |
# | $d_2$ | $d_1$ shifted down by one standard deviation over the life of the option |
# | $e^{-rT}$ | Discount factor: present value of \$1 received at time $T$ |
#
# **The Greeks emerge as partial derivatives of $C$ and $P$:**
#
# $$\Delta_{\text{call}} = N(d_1), \qquad \Delta_{\text{put}} = N(d_1) - 1$$
#
# $$\Gamma = \frac{N'(d_1)}{S\,\sigma\sqrt{T}}, \qquad
#   \mathcal{V} = S\,N'(d_1)\,\sqrt{T} \quad \text{(vega per unit vol)}$$
#
# where $N'(x) = \frac{1}{\sqrt{2\pi}}\,e^{-x^2/2}$ is the standard normal PDF.
# Note that **gamma is identical for a call and a put** at the same strike and expiry
# -- a useful sanity check.
#
# > **Why does $d_1$ contain $+\tfrac{1}{2}\sigma^2$?** This is an Ito correction.
# > Under GBM, $\ln S_T \sim \mathcal{N}([\ln S + (r - \tfrac{1}{2}\sigma^2)T],\;\sigma^2 T)$.
# > The drift of the *log-price* is the risk-free rate minus the variance drag. $d_1$
# > uses the *forward price* adjusted drift (add $+\tfrac{1}{2}\sigma^2$) because it
# > measures the share of the lognormal distribution that lies above the strike.
#

# %%
# --- Black-Scholes from scratch (with comments) ----------------------------

def bs_price(S, K, T, r, sigma, option_type="C"):
    """Black-Scholes European option price.

    Parameters
    ----------
    S     : underlying spot price
    K     : strike price
    T     : time to expiry in *years*
    r     : continuously-compounded risk-free rate (decimal)
    sigma : annualised volatility (decimal, e.g. 0.50 for 50 %)
    option_type : 'C' for call, 'P' for put
    """
    if T <= 0:
        return max(S - K, 0) if option_type == "C" else max(K - S, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "C":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_greeks(S, K, T, r, sigma, option_type="C"):
    """Black-Scholes greeks: delta, gamma, vega, theta.

    Returns a dict. Vega is per 1 % move in vol (divided by 100 so callers do
    not need to remember the convention). Gamma and delta are per-share.
    """
    if T <= 0:
        return dict(delta=0.0, gamma=0.0, vega=0.0, theta=0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega  = S * norm.pdf(d1) * np.sqrt(T) / 100        # per 1 vol point
    if option_type == "C":
        delta = norm.cdf(d1)
        theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                 - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        delta = norm.cdf(d1) - 1
        theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                 + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
    return dict(delta=delta, gamma=gamma, vega=vega, theta=theta)


def implied_vol(market_price, S, K, T, r, option_type="C",
                lo=1e-6, hi=20.0, tol=1e-8):
    """Extract implied volatility by root-finding on the BS price.

    Uses Brent's method on the bracket [lo, hi]. Returns NaN when:
      - the market_price is below the intrinsic value (no finite IV exists), or
      - the bracket does not bracket a root.
    """
    intrinsic = max(S - K, 0) if option_type == "C" else max(K - S, 0)
    if market_price <= intrinsic + 1e-9:
        return np.nan
    try:
        f = lambda v: bs_price(S, K, T, r, v, option_type) - market_price
        if f(lo) * f(hi) > 0:
            return np.nan
        return brentq(f, lo, hi, xtol=tol)
    except Exception:
        return np.nan


# %% [markdown]
# ### 1.2 Synthetic demonstration: what the formula feels like
#
# We price a family of calls across a range of strikes for two volatility regimes:
# "calm" (vol = 30 %) and "stormy" (vol = 80 %). The data are entirely synthetic and
# labelled as illustrative. An interpretation note follows the chart.

# %%
# --- SYNTHETIC: call-price profiles across strikes (illustrative) -----------
S0, T_yr, r = 100.0, 0.25, 0.0     # spot, 3-month option, zero rate (simplifies later)
vols = {"30 % (calm)": 0.30, "80 % (stormy)": 0.80}
strikes = np.linspace(60, 140, 200)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

for (label, sigma), color in zip(vols.items(), [PALETTE["blue"], PALETTE["red"]]):
    prices = [bs_price(S0, K, T_yr, r, sigma, "C") for K in strikes]
    axes[0].plot(strikes, prices, color=color, linewidth=2.0, label=label)

axes[0].axvline(S0, color=PALETTE["grey"], linestyle="--", linewidth=1.0, label="at-the-money")
axes[0].set_xlabel("Strike"); axes[0].set_ylabel("Call price (same units as spot)")
axes[0].legend()
panel(axes[0], "Call price vs strike (synthetic)")

# Show how call price changes with vol at a fixed OTM strike
strikes_for_plot = [80, 100, 120]
vols_range = np.linspace(0.01, 2.0, 200)
for K, color in zip(strikes_for_plot, [PALETTE["green"], PALETTE["blue"], PALETTE["amber"]]):
    prices_v = [bs_price(S0, K, T_yr, r, v, "C") for v in vols_range]
    axes[1].plot(vols_range * 100, prices_v, color=color, linewidth=2.0,
                 label=f"K={K}")

axes[1].set_xlabel("Implied volatility (%)")
axes[1].set_ylabel("Call price")
axes[1].legend()
panel(axes[1], "Call price vs volatility at fixed strikes (synthetic)")
gtitle(fig, "Black-Scholes call prices: synthetic illustrative data")
save(fig, "06_bs_call_profiles.png"); plt.show()

# %% [markdown]
# The stormy-regime curve (80 %) sits uniformly above the calm one (30 %). Higher uncertainty
# widens the distribution of outcomes, so even a far OTM (out-of-the-money) option has a
# higher chance of landing in the money. Deep in-the-money options (strike well below spot)
# are worth close to spot minus strike. Deep out-of-the-money options (strike well above
# spot) are worth nearly zero. The transition region between them spans roughly 30-50 % of
# the strike range.
#
# The right panel shows call price as a function of volatility at three fixed strikes.
# At-the-money (K = 100) the relationship is almost linear. Deep OTM calls (K = 120) are
# nearly zero at low vol and only become meaningful once vol rises past about 30 %. This is
# the key intuition: **OTM options are leveraged bets on vol level**. Their price moves are
# driven by changes in implied vol, not by changes in the underlying.
#
# > **Key takeaway.** Implied volatility (IV) is not a forecast. It is the volatility
# > number you would have to plug into Black-Scholes to make the formula match the
# > observed market price. It is the market's price for uncertainty, expressed in
# > volatility units.
#

# %% [markdown]
# ### 1.3 The greeks: delta, gamma, vega, theta
#
# **The greeks measure how the option price responds to small changes in each input.**
# They are the sensitivity dials on the option machine. They matter for this module because
# dealer gamma exposure (section 5) is built from them, and because they explain why options
# behave differently near expiry from far out.
#
# * **Delta** (0 to 1 for calls, -1 to 0 for puts): how much the option price moves per
#   unit move in the underlying. A 50-delta call moves $0.50 for every $1 the spot moves.
# * **Gamma**: how fast delta itself changes per unit move in the spot. High near expiry
#   and near the money; small far out or deep in/out of the money.
# * **Vega**: how much the option price changes per 1 percentage point rise in IV.
# * **Theta**: how much value the option loses per day simply due to time passing
#   (all else equal).

# %%
# --- SYNTHETIC: greek profiles across strikes (illustrative) ----------------
S0, T_yr, sigma, r = 100.0, 0.25, 0.50, 0.0
strikes_g = np.linspace(60, 140, 200)
greeks_c = [bs_greeks(S0, K, T_yr, r, sigma, "C") for K in strikes_g]
greeks_p = [bs_greeks(S0, K, T_yr, r, sigma, "P") for K in strikes_g]

fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
metrics = [("delta", "Delta"), ("gamma", "Gamma"), ("vega", "Vega (per 1 % vol move)"),
           ("theta", "Theta (daily decay)")]
for ax, (key, label) in zip(axes.flat, metrics):
    c_vals = [g[key] for g in greeks_c]
    p_vals = [g[key] for g in greeks_p]
    ax.plot(strikes_g, c_vals, color=PALETTE["blue"], linewidth=2.0, label="call")
    ax.plot(strikes_g, p_vals, color=PALETTE["red"], linewidth=2.0, label="put")
    ax.axvline(S0, color=PALETTE["grey"], linestyle="--", linewidth=1.0)
    ax.legend(); panel(ax, label)
    ax.set_xlabel("Strike")

gtitle(fig, "Option greeks vs strike -- synthetic (S=100, T=3m, vol=50 %, r=0)")
save(fig, "06_greeks_profiles.png"); plt.show()

# %% [markdown]
# Delta runs from near 1 for deep ITM calls to near 0 for deep OTM calls; at-the-money
# the call delta is roughly 0.5. Gamma peaks sharply at the money and falls off quickly
# on both sides, so the strike range where gamma matters is narrow. Vega has a similar dome
# shape but broader; longer-dated options have bigger vega domes. Theta is most negative
# at the money and near zero for deep OTM options that are already nearly worthless.
#
# > **Key takeaway.** A put's delta runs from 0 (OTM) to -1 (deep ITM); it equals call
# > delta minus 1 at the same strike (put-call parity). Gamma is identical for a call and
# > the corresponding put at the same strike and expiry -- a key sanity check on any greek
# > implementation.
#

# %% [markdown]
# ### 1.4 Implied volatility on real Deribit data
#
# With the mechanics in hand, we can invert the formula to extract the IV the market is
# quoting. We load the committed fixture (a snapshot of the Deribit BTC option chain fetched
# during the build) so the notebook reproduces identically offline.

# %%
# --- Load chain fixture and recompute IV for verification -------------------
DATA_MODE = "sample"     # "sample" uses the committed fixture; "live" re-fetches

if DATA_MODE == "live":
    r_api = requests.get(
        "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
        "?currency=BTC&kind=option", timeout=15)
    raw = r_api.json()["result"]
    records = []
    today_d = datetime.now(tz=timezone.utc).date()
    for d in raw:
        nm = d["instrument_name"]
        parts = nm.split("-")
        if len(parts) != 4:
            continue
        exp_str = parts[1]
        try:
            exp_date = datetime.strptime(exp_str, "%d%b%y").date()
        except Exception:
            try:
                exp_date = datetime.strptime(exp_str, "%d%b%Y").date()
            except Exception:
                continue
        dte = (exp_date - today_d).days
        records.append({
            "instrument": nm, "expiry": exp_str, "expiry_date": str(exp_date),
            "dte": dte, "strike": float(parts[2]), "option_type": parts[3],
            "mark_price": float(d.get("mark_price") or 0),
            "mark_iv": float(d.get("mark_iv") or 0),
            "open_interest": float(d.get("open_interest") or 0),
            "underlying_price": float(d.get("underlying_price") or 0),
            "bid_price": float(d.get("bid_price") or 0),
            "ask_price": float(d.get("ask_price") or 0),
        })
    chain = pd.DataFrame(records)
else:
    chain = pd.read_parquet(DATA / "06_deribit_chain_snapshot.parquet")

# Filter to active, liquid options with valid IV
chain = chain[(chain["mark_iv"] > 0) & (chain["dte"] >= 0)].copy()
chain["T_yr"] = chain["dte"] / 365.0

# Spot price: most common underlying_price value
spot = chain["underlying_price"].median()
print(f"Snapshot spot price: ${spot:,.0f}")
print(f"Available expiries and DTE:\n"
      f"{chain.groupby('expiry')['dte'].first().sort_values().to_string()}")

# %% [markdown]
# Deribit quotes options expiring roughly weekly for the near term, then monthly and
# quarterly. The `mark_iv` field is the exchange-computed implied volatility, which we use
# directly for the smile and term-structure analysis. As a sanity check, we recompute IV
# from the `mark_price` for a sub-sample and confirm it agrees with Deribit's own `mark_iv`.
#

# %% [markdown]
# ### 1.4a Deribit settlement mechanics: inverse (coin-margined) options
#
# **Deribit BTC options are settled in BTC, not in USD.** This is called an
# *inverse* or *coin-margined* structure. It has pricing implications that
# vanilla Black-Scholes does not fully capture.
#
# **How the payout works.** A BTC call with strike $K$ (in USD) settled in BTC pays:
#
# $$\text{Payoff} = \max\!\left(\frac{S_T - K}{S_T},\; 0\right) \text{ BTC}
#   = \frac{\max(S_T - K, 0)}{S_T} \text{ BTC}$$
#
# In USD terms this is $\max(S_T - K, 0)$ -- the same as vanilla. But because the
# payoff is *denominated in BTC*, the dollar value of one BTC today is uncertain.
# This introduces a cross-gamma term: the option has positive exposure to both
# $S_T$ (call payoff) and $1/S_T$ (value of BTC in USD). The exact pricing formula
# for a BTC-settled BTC call is:
#
# $$C_{\text{inverse}} = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}\!\left[\frac{\max(S_T - K, 0)}{S_T}\right]$$
#
# | Symbol | Meaning |
# |--------|---------|
# | $C_{\text{inverse}}$ | Price today (in BTC) of the inverse-settled BTC call |
# | $S_T$ | BTC/USD spot price at expiry $T$ |
# | $K$ | Strike price of the call, denominated in USD |
# | $1/S_T$ | USD value of one BTC at expiry -- the source of the cross-gamma; as $S_T$ rises, the BTC payoff buys fewer USD, introducing convexity |
# | $e^{-rT}$ | Risk-free discount factor over the life of the option |
# | $\mathbb{E}^{\mathbb{Q}}[\cdot]$ | Expectation under the risk-neutral measure $\mathbb{Q}$ |
# | Cross-gamma | The second-order sensitivity arising because the payoff depends on both $S_T$ (call payout) and $1/S_T$ (BTC value); it makes the true price lower than vanilla BS for calls |
#
# which differs from the vanilla Black-Scholes $e^{-rT}\,\mathbb{E}^{\mathbb{Q}}[\max(S_T - K, 0)]$
# by a factor of $S_T$ in the denominator inside the expectation. This correction
# adds convexity: the true price is slightly lower than vanilla BS for calls and
# slightly different for puts. For BTC with $\sigma = 50\,\%$, the correction is roughly 2-12 % for
# 1-to-6-month options. At $\sigma = 80$-$100\,\%$ (common during stress
# periods), 3-month corrections reach 15-25 % and 6-month corrections can
# exceed 30 %. The higher the vol and the longer the tenor, the more
# significant the approximation error.
#
# **Practical impact.** In this notebook we apply **vanilla Black-Scholes** as an
# approximation, which Deribit itself does for quoting IV (they use vanilla BS
# as the convention regardless of settlement type). The IV that Deribit quotes is
# therefore a "vanilla-equivalent IV" -- it is what you would put into vanilla BS
# to match the quoted price, even though the true pricing model is more complex.
# This is standard market practice and the numbers are consistent, but a trader
# delta-hedging in USD would need to apply a convexity correction.

# %%
# --- Sanity check: recompute IV from mark_price and compare to Deribit's ----
# Crypto options are settled in BTC (not USD). Deribit mark_price is in BTC.
# We convert to USD by multiplying by the underlying price (USD per BTC), then
# apply Black-Scholes with S = underlying_price. Risk-free rate set to zero
# as a simplification (matches Deribit's convention for short-dated options).
# See section 1.4a for the settlement mechanics and the vanilla-BS approximation.

check_exp = "26JUN26"     # pick a liquid near-term expiry
sub = chain[(chain["expiry"] == check_exp) & (chain["T_yr"] > 0)].copy()
sub["price_usd"]  = sub["mark_price"] * sub["underlying_price"]
sub["iv_check"]   = sub.apply(
    lambda row: implied_vol(
        row["price_usd"], row["underlying_price"], row["strike"],
        row["T_yr"], r=0.0, option_type=row["option_type"]
    ) * 100,
    axis=1
)

fig, ax = plt.subplots(figsize=(8, 4.5))
mask = sub["iv_check"].notna()
ax.scatter(sub.loc[mask, "mark_iv"], sub.loc[mask, "iv_check"],
           color=PALETTE["blue"], alpha=0.6, s=20)
lim = (sub.loc[mask, "mark_iv"].min() * 0.9, sub.loc[mask, "mark_iv"].max() * 1.1)
ax.plot(lim, lim, color=PALETTE["grey"], linestyle="--", linewidth=1.0)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Deribit mark_iv (%)"); ax.set_ylabel("Recomputed IV from mark_price (%)")
titled(ax, "IV sanity check: our formula vs Deribit's",
       f"Expiry: {check_exp}  |  r = 0, settlement-in-BTC convention  |  n = {mask.sum()} options")
save(fig, "06_iv_sanity.png"); plt.show()

corr = sub.loc[mask, ["mark_iv","iv_check"]].corr().iloc[0,1]
mae  = (sub.loc[mask, "mark_iv"] - sub.loc[mask, "iv_check"]).abs().mean()
print(f"Correlation: {corr:.4f}   Mean absolute error: {mae:.2f} vol points")

# %% [markdown]
# The scatter should fall very close to the 45-degree line, with correlation above 0.98
# and mean absolute error below 1 vol point for liquid strikes. Larger deviations appear
# at deep OTM strikes, where the mark price is tiny and numerical precision suffers. The
# agreement confirms that our Black-Scholes implementation is consistent with Deribit's
# conventions.
#
# > **Key takeaway.** The implied vol from a market price is just the volatility that
# > makes Black-Scholes produce that price. It is a transformation of the price, not an
# > independent forecast. Two options at the same strike and expiry should give the same
# > IV by put-call parity; large divergences reveal mispricing or data issues.
#

# %% [markdown]
# ### 1.5 Put-call parity as a live sanity check
#
# Take a call and a put at the same strike and expiry. Their price difference must equal
# the discounted difference between spot and strike -- no more, no less. Any deviation is
# a free lunch. That identity is put-call parity:
#
# $$C - P = S - K \, e^{-rT}$$
#
# or equivalently, in terms of the *forward* price $F = S \, e^{rT}$:
#
# $$C - P = e^{-rT}(F - K)$$
#
# **Symbol glossary:**
#
# | Symbol | Meaning |
# |--------|---------|
# | $C$ | Call price (same strike and expiry as the put) |
# | $P$ | Put price |
# | $S$ | Spot price today |
# | $K$ | Strike price |
# | $T$ | Time to expiry (years) |
# | $r$ | Risk-free rate |
# | $F$ | Forward price: $S \, e^{rT}$ (for zero cost-of-carry) |
# | $e^{-rT}$ | Discount factor |
#
# **For Deribit BTC options the relevant form uses the forward price**, because
# Deribit options are settled in BTC and the carry structure reflects funding rates,
# not a risk-free rate. Setting $r = 0$ as an approximation (which we do throughout),
# the parity reduces to $C - P = S - K$, i.e. the call-put spread equals the intrinsic
# value difference.
#
# **Crypto-specific note on funding rates.** In equities, $F \approx S \, e^{(r-q)T}$
# where $q$ is the dividend yield. In crypto, perpetual futures funding rates replace
# dividends. When the perpetual funding rate is strongly positive (longs paying shorts),
# the implied forward from options can differ from spot by more than the risk-free rate
# implies. A large P-C parity residual across strikes is therefore informative: it
# reveals the market's implied cost-of-carry and can flag mislabelled quotes.
#
# Below we compute the residual $C - P - (S - K)$ for matched call-put pairs at the
# same strike and expiry, converted to USD.
#

# %%
# --- Put-call parity check --------------------------------------------------
pcp_exp = "26JUN26"
sub_pcp = chain[(chain["expiry"] == pcp_exp) & (chain["mark_iv"] > 0)].copy()
sub_pcp["price_usd"] = sub_pcp["mark_price"] * sub_pcp["underlying_price"]

calls_pcp = sub_pcp[sub_pcp["option_type"] == "C"].set_index("strike")[["price_usd","underlying_price","T_yr"]]
puts_pcp  = sub_pcp[sub_pcp["option_type"] == "P"].set_index("strike")[["price_usd"]]

pcp = calls_pcp.join(puts_pcp, rsuffix="_put").dropna()
pcp.columns = ["call_usd", "spot", "T_yr", "put_usd"]

# PCP residual: C - P - (S - K), should be zero when r=0
pcp["pcp_residual"] = pcp["call_usd"] - pcp["put_usd"] - (pcp["spot"] - pcp.index)
pcp["pcp_pct"]      = pcp["pcp_residual"] / pcp["spot"] * 100   # as % of spot

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

axes[0].scatter(pcp.index, pcp["pcp_residual"],
                color=PALETTE["blue"], s=25, alpha=0.7)
axes[0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1.0)
spot_pcp = pcp["spot"].iloc[0]
axes[0].axvline(spot_pcp, color=PALETTE["amber"], linestyle=":", linewidth=1.0,
                label=f"spot ${spot_pcp:,.0f}")
axes[0].set_xlabel("Strike (USD)"); axes[0].set_ylabel("PCP residual (C-P-(S-K), USD)")
axes[0].legend()
panel(axes[0], f"Put-call parity residual -- {pcp_exp}")

axes[1].scatter(pcp.index, pcp["pcp_pct"],
                color=PALETTE["teal"], s=25, alpha=0.7)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1.0)
axes[1].axvline(spot_pcp, color=PALETTE["amber"], linestyle=":", linewidth=1.0)
axes[1].set_xlabel("Strike (USD)"); axes[1].set_ylabel("PCP residual (% of spot)")
panel(axes[1], "PCP residual as % of spot")

gtitle(fig, "Put-call parity sanity check -- BTC Deribit options (real data)")
save(fig, "06_pcp_check.png"); plt.show()

pcp_mae  = pcp["pcp_residual"].abs().mean()
pcp_pmax = pcp["pcp_pct"].abs().max()
print(f"PCP: mean abs residual = ${pcp_mae:,.0f}  |  max residual = {pcp_pmax:.2f} % of spot")
print(f"Note: r=0 assumption; residuals reflect carry/funding embedded in prices")
print(f"      Typical residual for near-dated liquid BTC options: <0.5 % of spot")

# %% [markdown]
# Near-the-money residuals should be well below 1 % of spot, where both legs are liquid.
# Deep OTM strikes show larger residuals because the wide bid-ask spread on one leg
# dominates. A consistent positive or negative tilt across all strikes (rather than noise
# around zero) means the market is embedding a non-zero carry or funding rate into option
# prices: the forward price implied by options differs from spot.
#
# > **Key takeaway.** Put-call parity is a free model-validation step. Before trusting
# > any option analytics, verify that matched call-put pairs satisfy this identity.
# > Large residuals usually mean data quality issues (stale quotes, bid-ask
# > midpoints that are not synchronised, or settlement-convention mismatches).
#

# %% [markdown]
# ## 2. Implied versus realised volatility and the variance risk premium
#
# Over multi-year BTC history, implied vol has traded above subsequent realised vol the
# majority of the time. The gap -- implied vol minus subsequently realised vol -- is the
# *variance risk premium* (VRP). It is the structural loading that option sellers demand:
# they price IV above what they expect to realise, on average, as compensation for the
# risk of being short when a large move arrives. When the VRP is large and positive,
# options are expensive; when it compresses near zero, they are cheap. This is not a
# trading signal by itself -- the loading may be fair compensation for tail risk -- but it
# is a useful structural read on option market conditions.
#
# ### 2.1a Realised volatility estimator: formula and symbol glossary
#
# The standard close-to-close 30-day annualised realised volatility is:
#
# $$\text{RV}_{30} = \sqrt{\frac{365}{30} \sum_{i=1}^{30} r_i^2}
#   \approx \hat{\sigma}_{\log} \times \sqrt{N_{\text{ann}}}$$
#
# where $r_i = \ln(S_i / S_{i-1})$ is the daily log-return and $N_{\text{ann}} = 365$
# for crypto (which trades every day). In practice we use the rolling standard deviation
# of log-returns:
#
# $$\text{RV}_{30}(t) = \sqrt{365} \times \text{std}(r_{t-29}, \ldots, r_t)$$
#
# **Symbol glossary:**
#
# | Symbol | Meaning |
# |--------|---------|
# | $r_i$ | Log-return on day $i$: $\ln(S_i / S_{i-1})$ |
# | $S_i$ | Closing price on day $i$ |
# | $N_{\text{ann}}$ | Annualisation factor: 365 for crypto, 252 for equities |
# | $\text{RV}_{30}$ | 30-day annualised realised volatility (decimal or %) |
# | $\text{DVOL}$ | Deribit's model-free 30-day IV index (analogous to VIX) |
# | $\text{VRP}$ | Variance risk premium: $\text{DVOL} - \text{RV}_{30,\,\text{fwd}}$ (ex-post) |
#

# %%
# --- Load BTC daily price history and compute realised vol ------------------
btc = get_klines("BTCUSDT", interval="1d", start="2022-01-01")
btc["log_ret"] = np.log(btc["close"] / btc["close"].shift(1))

# Annualised 30-day realised volatility: close-to-close log-return standard deviation.
# This is the simplest and most common estimator but not the only one.
# Parkinson (1980) uses high-low ranges for a ~5x efficiency gain; Yang-Zhang (2000)
# accounts for overnight gaps; 5-minute realised variance is theoretically most
# consistent with DVOL (a model-free variance-swap index). The close-to-close estimator
# used here understates realised vol when there are large overnight gaps, which is common
# for crypto. The measured VRP (DVOL minus RV) is therefore estimator-dependent: a
# Parkinson or Yang-Zhang estimate would close some of the gap.
btc["rv30"] = btc["log_ret"].rolling(30).std() * np.sqrt(365) * 100

# Load DVOL (Deribit's model-free 30-day IV index, analogous to VIX for BTC)
if DATA_MODE == "live":
    end_ts   = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    start_ts = int((datetime.now(tz=timezone.utc) - timedelta(days=730)).timestamp() * 1000)
    r_dv = requests.get(
        f"https://www.deribit.com/api/v2/public/get_volatility_index_data"
        f"?currency=BTC&start_timestamp={start_ts}&end_timestamp={end_ts}&resolution=1D",
        timeout=15)
    dvol_raw = r_dv.json()["result"]["data"]
    dvol = pd.DataFrame(dvol_raw, columns=["ts_ms","open","high","low","close"])
    dvol["date"] = pd.to_datetime(dvol["ts_ms"], unit="ms", utc=True)
    dvol = dvol.set_index("date")["close"].sort_index().rename("dvol")
else:
    dvol_df = pd.read_parquet(DATA / "06_deribit_dvol.parquet")
    dvol = dvol_df["close"].rename("dvol")

# Align on common dates
dvol.index = dvol.index.tz_convert("UTC")
btc.index  = btc.index.tz_convert("UTC")
common = pd.concat([dvol, btc[["close","rv30"]]], axis=1, join="inner").dropna()
print(f"Common date range: {common.index[0].date()} to {common.index[-1].date()}, "
      f"{len(common)} days")

# Variance risk premium proxy: DVOL minus 30-day forward RV
# Look-ahead note: "forward RV" uses data that is not yet available at the
# signal date. The VRP here is shown for illustration, labelled ex-post.
# In a live model you would compare IV today against the SUBSEQUENT 30-day RV
# that materialises -- which requires waiting and cannot be computed in real time.
common["vrp_expost"] = common["dvol"] - common["rv30"].shift(-30)   # EX-POST, look-ahead!

# %% [markdown]
# > **Look-ahead warning.** The column `vrp_expost` shifts the *future* realised vol back
# > 30 days so we can see whether today's implied vol was above or below what actually
# > happened. This is purely descriptive: it compares what the market expected against what
# > occurred. You cannot trade it without look-ahead. A real-time VRP signal would use only
# > past realised vol as the IV expectation, or a statistical forecast.

# %%
# --- Chart: DVOL vs realised vol and the VRP --------------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")

axes[0].plot(common.index, common["dvol"],  color=PALETTE["blue"],
             linewidth=1.2, label="DVOL (implied)")
axes[0].plot(common.index, common["rv30"],  color=PALETTE["amber"],
             linewidth=1.2, label="30-day RV (realised)")
axes[0].set_ylabel("Volatility (%)"); axes[0].legend()
panel(axes[0], "DVOL vs realised volatility")

axes[1].fill_between(common.index, common["vrp_expost"],
                     where=common["vrp_expost"] > 0,
                     color=PALETTE["blue"], alpha=0.35, label="IV > RV (expensive)")
axes[1].fill_between(common.index, common["vrp_expost"],
                     where=common["vrp_expost"] <= 0,
                     color=PALETTE["red"], alpha=0.35, label="IV < RV (cheap)")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=1.0)
axes[1].set_ylabel("VRP (vol pts)")
axes[1].legend()
panel(axes[1], "Variance risk premium -- ex-post (look-ahead, illustrative only)")

axes[2].plot(common.index, common["close"], color=PALETTE["ink"], linewidth=1.0)
axes[2].set_ylabel("BTC/USD"); axes[2].set_xlabel("Date")
panel(axes[2], "BTC spot price")

axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
gtitle(fig, "DVOL, realised vol and the variance risk premium (BTC, free Deribit data)")
save(fig, "06_dvol_rv_vrp.png"); plt.show()

dvol_mean = common["dvol"].mean()
rv30_mean  = common["rv30"].mean()
vrp_mean   = common["vrp_expost"].dropna().mean()
vrp_pos_pct = (common["vrp_expost"].dropna() > 0).mean() * 100
print(f"Mean DVOL:  {dvol_mean:.1f} %")
print(f"Mean 30d RV:{rv30_mean:.1f} %")
print(f"Mean VRP (ex-post): {vrp_mean:.1f} vol pts")
print(f"VRP positive {vrp_pos_pct:.0f} % of the time")

# %% [markdown]
# DVOL almost always trades above the 30-day realised vol. The mean VRP is typically
# positive (5-15 vol points for BTC over multi-year history), reflecting the insurance
# premium option sellers demand. During sharp rallies or sell-offs, realised vol
# occasionally spikes above DVOL because the move was larger than the market priced. That
# flips the VRP negative: those are the periods when IV was "cheap" in hindsight.
#
# > **Key takeaway.** DVOL above RV is the structural norm -- option sellers expect
# > compensation. A compressed or negative VRP may indicate that options are cheap versus
# > history, though it can persist for extended periods.
#
# > **What to look for.** Mean VRP for BTC is typically 5-15 vol points positive. DVOL
# > above 80 % indicates extreme fear; below 35 % is exceptionally calm. When DVOL and
# > RV converge within 5 vol points, the market's uncertainty discount has compressed.
#

# %% [markdown]
# ## 3. The IV smile: 25-delta skew and risk reversals
#
# Plot implied vol against strike for a real BTC option chain and the curve tilts: puts
# price at higher IV than equivalent calls. This asymmetry reflects the structural demand
# for downside protection. The market fears the left tail more than it prices the right
# tail. The *25-delta risk reversal* is the standard measure of that tilt.
#
# The 25-delta call sits at the strike where the option's delta is 0.25; the 25-delta put
# sits where it is -0.25 (equivalently 0.25 in absolute terms on the put side). The risk
# reversal is IV(25-delta call) minus IV(25-delta put). A negative risk reversal means
# puts are priced richer than calls: the market carries a directional bearish lean.
#

# %% [markdown]
# ### 3.1a Why a smile? The distribution fingerprint (synthetic concept chart)
#
# **The smile is the fingerprint of non-log-normality.** Black-Scholes assumes the
# distribution of outcomes is log-normal. If the true distribution has fatter tails or
# negative skew (as crypto markets do), the formula must inflate its vol input to match the
# prices of OTM options. That inflation, plotted against strike, is exactly the smile.
#
# The chart below demonstrates this in two steps:
#
# 1. Generate call prices from a **fat-tailed** distribution (Student-t with 5 degrees
#    of freedom) and from a **negatively skewed** distribution (GBM with jump risk on the
#    downside only).
# 2. Back out the Black-Scholes IV from each set of prices. The resulting IV-vs-strike
#    curve is the smile.
#
# **The key intuition in this module: the smile does not mean Black-Scholes is wrong in a
# vacuum. It means Black-Scholes is wrong about the distribution shape. IV at each strike is
# the vol that would be needed if the distribution *were* log-normal.**
#

# %%
# --- SYNTHETIC CONCEPT: smile from non-log-normal distributions -------------
# We construct "true" risk-neutral prices from a fat-tailed and a skewed distribution,
# then recover the IV smile by back-solving Black-Scholes.

S_cpt = 100.0
T_cpt = 0.25
r_cpt = 0.0
strikes_cpt = np.linspace(60, 145, 80)
N_MC = 200_000
rng = np.random.default_rng(42)

# 1. Log-normal (BS flat vol = 50 %) -- baseline
sigma_ln = 0.50
mu_cpt   = (r_cpt - 0.5 * sigma_ln**2) * T_cpt
S_T_lognormal = S_cpt * np.exp(mu_cpt + sigma_ln * np.sqrt(T_cpt) * rng.standard_normal(N_MC))

# 2. Fat-tailed: Student-t with df=5, same variance as log-normal
#    We scale to match annualised vol so the ATM price is roughly the same
t_shocks = rng.standard_t(df=5, size=N_MC)
# Rescale t-shocks to match log-normal variance
std_t5 = np.std(t_shocks)
t_shocks_scaled = t_shocks / std_t5 * (sigma_ln * np.sqrt(T_cpt))
# Apply as log-return shocks (mean-corrected to be risk-neutral approximately)
S_T_fat = S_cpt * np.exp(t_shocks_scaled)

# 3. Negative jump skew: log-normal + downside jump component
#    Poisson(lambda=1) jumps over T, each jump size N(-20%, 5%)
n_jumps   = rng.poisson(lam=1.0 * T_cpt, size=N_MC)  # expect ~0.25 jumps per path
jump_sizes = np.array([np.sum(rng.normal(-0.20, 0.05, nj)) for nj in n_jumps])
sigma_diff = 0.40  # diffusive vol (lower to keep total variance similar)
S_T_skew = S_cpt * np.exp(
    (r_cpt - 0.5 * sigma_diff**2) * T_cpt
    + sigma_diff * np.sqrt(T_cpt) * rng.standard_normal(N_MC)
    + jump_sizes
)

def mc_call_price(S_T, K):
    """Monte Carlo call price: discounted expected payoff."""
    return np.exp(-r_cpt * T_cpt) * np.maximum(S_T - K, 0).mean()

def iv_smile_from_ST(S_T, strikes):
    """Recover the IV smile from a simulated terminal distribution."""
    ivs = []
    for K in strikes:
        price = mc_call_price(S_T, K)
        iv = implied_vol(price, S_cpt, K, T_cpt, r_cpt, "C")
        ivs.append(iv * 100 if iv is not None and not np.isnan(iv) else np.nan)
    return np.array(ivs)

iv_lognormal = iv_smile_from_ST(S_T_lognormal, strikes_cpt)
iv_fat       = iv_smile_from_ST(S_T_fat,       strikes_cpt)
iv_skew      = iv_smile_from_ST(S_T_skew,      strikes_cpt)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

# Left: terminal distributions (PDF estimated from histogram)
axes[0].hist(S_T_lognormal, bins=150, density=True, alpha=0.45,
             color=PALETTE["grey"],  label="Log-normal (BS world)", range=(0, 250))
axes[0].hist(S_T_fat,       bins=150, density=True, alpha=0.45,
             color=PALETTE["blue"],  label="Fat-tailed (Student-t 5df)", range=(0, 250))
axes[0].hist(S_T_skew,      bins=150, density=True, alpha=0.45,
             color=PALETTE["red"],   label="Jump-skew (left tail jumps)", range=(0, 250))
axes[0].axvline(S_cpt, color=PALETTE["ink"], linestyle="--", linewidth=1.0, label="spot")
axes[0].set_xlabel("Terminal price"); axes[0].set_ylabel("Density")
axes[0].set_xlim(0, 230); axes[0].legend(fontsize=9)
panel(axes[0], "True terminal distributions (synthetic)")

# Right: the IV smile that each distribution produces
log_mon = np.log(strikes_cpt / S_cpt) * 100
mask_ln  = np.isfinite(iv_lognormal)
mask_fat = np.isfinite(iv_fat)
mask_skw = np.isfinite(iv_skew)
axes[1].plot(log_mon[mask_ln],  iv_lognormal[mask_ln],
             color=PALETTE["grey"],  linewidth=2.0, label="Log-normal -> flat smile")
axes[1].plot(log_mon[mask_fat], iv_fat[mask_fat],
             color=PALETTE["blue"],  linewidth=2.0, label="Fat-tailed -> symmetric smile")
axes[1].plot(log_mon[mask_skw], iv_skew[mask_skw],
             color=PALETTE["red"],   linewidth=2.0, label="Jump-skew -> left-skewed smile")
axes[1].axvline(0, color=PALETTE["ink"], linestyle="--", linewidth=0.8)
axes[1].set_xlabel("Log moneyness (100 * log K/S)"); axes[1].set_ylabel("Implied vol (%)")
axes[1].legend(fontsize=9)
panel(axes[1], "IV smile recovered from each distribution (synthetic)")

gtitle(fig, "The smile is the fingerprint of non-log-normality -- synthetic concept demonstration")
save(fig, "06_smile_concept_distribution.png"); plt.show()

# %% [markdown]
# The log-normal baseline produces a flat smile: every strike gives the same IV, because
# the distribution *is* log-normal. The fat-tailed distribution produces a symmetric
# U-shape: OTM options on both sides are more expensive than Black-Scholes would predict,
# because tail events are more likely. The jump-skew distribution produces a tilted smile:
# the left side (puts, negative log-moneyness) is elevated by the downside jumps, while the
# right side is roughly flat. This is the shape we observe in crypto.
#
# > **Key takeaway.** The smile is not a flaw in Black-Scholes; it is a message about
# > the true distribution. Each point on the smile tells you the vol Black-Scholes would
# > need at that strike to match the market price. The tilt of the smile reveals the
# > direction of the tail risk; the curvature reveals the thickness of the tails.
#

# %%
# --- Build the IV smile for multiple expiries --------------------------------
EXPIRIES_FOR_SMILE = ["26JUN26", "31JUL26", "25SEP26", "25DEC26"]
colors_exp = [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"], PALETTE["red"]]

fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")

rr_summary = []
for ax, exp, color in zip(axes.flat, EXPIRIES_FOR_SMILE, colors_exp):
    sub = chain[(chain["expiry"] == exp) & (chain["mark_iv"] > 0)].copy()
    if len(sub) < 5:
        panel(ax, f"{exp}: insufficient data"); continue

    spot_exp = sub["underlying_price"].median()
    sub["log_moneyness"] = np.log(sub["strike"] / spot_exp)

    calls = sub[sub["option_type"] == "C"].sort_values("strike")
    puts  = sub[sub["option_type"] == "P"].sort_values("strike")

    ax.scatter(calls["log_moneyness"] * 100, calls["mark_iv"],
               color=color, s=18, alpha=0.7, label="call IV")
    ax.scatter(puts["log_moneyness"] * 100, puts["mark_iv"],
               color=PALETTE["grey"], s=14, alpha=0.5, label="put IV")
    ax.axvline(0, color=PALETTE["ink"], linestyle="--", linewidth=0.8)
    ax.set_xlabel("Log moneyness (100 * log(K/S))")
    ax.set_ylabel("Implied vol (%)")
    ax.legend(fontsize=9)

    dte_val = sub["dte"].iloc[0]
    T_yr    = sub["T_yr"].iloc[0]

    # 25-delta strikes: solve for K where BS delta = 0.25 (call) or -0.25 (put)
    atm_iv = sub[sub["option_type"] == "C"].set_index("strike")["mark_iv"].interpolate()
    atm_vol = sub["mark_iv"].median() / 100  # rough ATM vol

    def delta_from_strike(K, sigma, opt_type):
        if T_yr <= 0:
            return 0.0
        d1 = (np.log(spot_exp / K) + 0.5 * sigma**2 * T_yr) / (sigma * np.sqrt(T_yr))
        return norm.cdf(d1) if opt_type == "C" else norm.cdf(d1) - 1

    # Find 25d call strike
    try:
        K25c = brentq(lambda K: delta_from_strike(K, atm_vol, "C") - 0.25,
                      spot_exp * 0.5, spot_exp * 2.5, xtol=0.1)
        # Find closest IV
        c_row = calls.iloc[(calls["strike"] - K25c).abs().argmin()]
        iv25c = c_row["mark_iv"]
    except Exception:
        K25c = np.nan; iv25c = np.nan

    # Find 25d put strike
    try:
        K25p = brentq(lambda K: delta_from_strike(K, atm_vol, "P") + 0.25,
                      spot_exp * 0.3, spot_exp * 1.5, xtol=0.1)
        p_row = puts.iloc[(puts["strike"] - K25p).abs().argmin()]
        iv25p = p_row["mark_iv"]
    except Exception:
        K25p = np.nan; iv25p = np.nan

    rr = iv25c - iv25p if not (np.isnan(iv25c) or np.isnan(iv25p)) else np.nan

    panel(ax, f"{exp} (DTE {dte_val})")
    rr_str = f"{rr:.1f}" if not np.isnan(rr) else "n/a"
    ax.annotate(f"25d RR = {rr_str} vol pts",
                xy=(0.98, 0.95), xycoords="axes fraction", ha="right",
                fontsize=10, color=PALETTE["ink"])
    rr_summary.append({"expiry": exp, "dte": dte_val, "iv25c": iv25c,
                        "iv25p": iv25p, "rr_25d": rr})

gtitle(fig, "IV smile by expiry -- BTC options (Deribit snapshot, real data)")
save(fig, "06_iv_smile_multi.png"); plt.show()

rr_df = pd.DataFrame(rr_summary).set_index("expiry")
print(rr_df.to_string())

# %% [markdown]
# The smile tilts left: deep OTM puts carry higher implied vol than equivalent OTM calls,
# reflecting the structural demand for downside protection. That asymmetry is the *skew*.
# The 25-delta risk reversal is typically negative for BTC (puts priced richer than calls),
# though during aggressive rallies it can flip positive.
#
# > **Key takeaway.** The shape of the smile encodes the market's view of the *direction*
# > of tail risk. A steep left skew (large negative RR) means the market fears a sharp
# > downside more than it anticipates a rally of equivalent magnitude.
#
# > **What to look for.** For BTC, 25d risk reversals in the range -5 to -15 vol points
# > are typical. Values below -15 indicate heightened crash fear; values near zero or
# > positive suggest the market is positioned for an upside move.
#

# %% [markdown]
# ### 3.2 A cleaner smile: fitting the near-term expiry
#
# The scatter plots above show the raw market quotes. To work with the smile analytically
# (to interpolate at arbitrary strikes, or to compute the Breeden-Litzenberger density in
# section 6) we fit a cubic spline through the call IVs of a single expiry. This is the
# simplest parameterisation that respects the no-arbitrage constraints well enough for
# educational purposes.

# %%
# --- Smooth smile: cubic spline on call IVs (one expiry) --------------------
TARGET_EXP = "26JUN26"
sub_smile = chain[(chain["expiry"] == TARGET_EXP) & (chain["option_type"] == "C") &
                  (chain["mark_iv"] > 0)].copy()
sub_smile = sub_smile.sort_values("strike")
spot_s    = sub_smile["underlying_price"].median()
T_s       = sub_smile["T_yr"].iloc[0]

# Filter to near-money strikes where the smile is well-defined
moneyness_lo, moneyness_hi = 0.70, 1.50
mask_smile = sub_smile["strike"].between(spot_s * moneyness_lo, spot_s * moneyness_hi)
sub_smile  = sub_smile[mask_smile].copy()

cs = CubicSpline(sub_smile["strike"].values, sub_smile["mark_iv"].values, bc_type="not-a-knot")
K_fine = np.linspace(sub_smile["strike"].min(), sub_smile["strike"].max(), 500)
iv_fine = cs(K_fine)
iv_fine = np.clip(iv_fine, 0.1, 300)   # prevent extrapolation artifacts

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.scatter(sub_smile["strike"], sub_smile["mark_iv"],
           color=PALETTE["blue"], s=30, zorder=5, label="market quotes")
ax.plot(K_fine, iv_fine, color=PALETTE["amber"], linewidth=2.0, label="cubic spline")
ax.axvline(spot_s, color=PALETTE["grey"], linestyle="--", linewidth=1.0, label="spot")
ax.set_xlabel("Strike (USD)"); ax.set_ylabel("Implied vol (%)")
ax.legend()
titled(ax, f"Smoothed IV smile -- {TARGET_EXP} calls",
       f"Cubic spline on {len(sub_smile)} market quotes  |  spot = ${spot_s:,.0f}")
save(fig, "06_smile_smooth.png"); plt.show()

# %% [markdown]
# > **Key takeaway.** The fitted smile feeds the Breeden-Litzenberger density
# > calculation in section 6. The quality of the density depends critically on the
# > smoothness of this curve: a spline that oscillates between sparse quotes produces
# > an unstable density. In production, SVI (stochastic-volatility-inspired) parametrisation is
# > the standard choice because it is arbitrage-free by construction. For the educational
# > purpose here, the spline is sufficient.

# %% [markdown]
# ### 3.3 Historical risk reversal in context
#
# A cross-sectional smile (one date, multiple expiries) shows the *shape* of the
# distribution at a point in time. To judge whether the current skew is historically large
# or small, we need a *time series* of the risk reversal.
#
# DVOL history is already loaded (section 2). This free data source gives us no clean
# historical series of Deribit 25-delta risk reversals, so we use the DVOL history as a
# proxy for the overall vol regime and annotate the chart with the snapshot 25d RR values
# computed above. The chart shows DVOL over the full history alongside the snapshot 25d RR
# reading, so you can see how the current skew reads against the vol-level context.

# %%
# --- Historical vol context with snapshot RR annotation ---------------------
# We show DVOL history and mark the current 25d RR on the right axis for context.
# A negative RR (puts more expensive than calls) is the normal crypto state.

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

# Panel 1: DVOL history
axes[0].plot(common.index, common["dvol"], color=PALETTE["blue"], linewidth=1.2)
axes[0].axhline(common["dvol"].quantile(0.75), color=PALETTE["amber"], linestyle=":",
                linewidth=1.0, label=f"75th pct {common['dvol'].quantile(0.75):.0f}%")
axes[0].axhline(common["dvol"].quantile(0.25), color=PALETTE["teal"], linestyle=":",
                linewidth=1.0, label=f"25th pct {common['dvol'].quantile(0.25):.0f}%")
axes[0].set_ylabel("DVOL (%)")
axes[0].legend(fontsize=9)
panel(axes[0], "DVOL history (BTC 30-day IV index)")

# Panel 2: 25d RR from the snapshot, annotated per expiry
rr_vals = rr_df.dropna(subset=["rr_25d"])
rr_colours = [PALETTE["red"] if v < 0 else PALETTE["green"] for v in rr_vals["rr_25d"]]
bar_x = np.arange(len(rr_vals))
ax2 = axes[1]
ax2.bar(bar_x, rr_vals["rr_25d"], color=rr_colours, alpha=0.8)
ax2.axhline(0, color=PALETTE["ink"], linewidth=1.0)
ax2.set_xticks(bar_x)
ax2.set_xticklabels(rr_vals.index.tolist(), fontsize=10)
ax2.set_ylabel("25d Risk Reversal (vol pts)")
ax2.annotate("Negative RR = puts > calls (bearish lean)",
             xy=(0.02, 0.05), xycoords="axes fraction", fontsize=9,
             color=PALETTE["grey"])
panel(ax2, "25-delta risk reversal by expiry (snapshot, Deribit)")

# Turn off x-axis on panel 2 (no date axis needed for bar chart)
ax2.set_xlabel("Expiry")
axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))

gtitle(fig, "Risk reversal context: DVOL history + snapshot 25d RR (BTC, Deribit)")
save(fig, "06_rr_context.png"); plt.show()

rr_min = rr_vals["rr_25d"].min()
rr_max = rr_vals["rr_25d"].max()
print(f"Snapshot 25d RR range: {rr_min:.1f} to {rr_max:.1f} vol points across expiries")
print(f"Typical BTC range: -5 to -15 vol pts (negative = puts richer than calls)")
print(f"Near zero or positive = market leaning bullish; < -15 = elevated crash fear")

# %% [markdown]
# Negative bars (red) mean puts are priced richer than calls: the market has a bearish
# lean. Values near zero or positive (green) indicate bullish positioning or elevated
# demand for upside calls, as seen during bull-run melt-ups. Reading the DTE progression
# from left to right, the near-term RR is typically the most negative (recent news or event
# risk), smoothing out for longer-dated expiries, though this varies.
#
# > **What to look for.** For BTC, 25d risk reversals in the range -5 to -15 vol
# > points are normal. Values more negative than -15 indicate heightened crash fear
# > and correlate historically with elevated DVOL. Values near zero or positive have
# > appeared during the 2021 bull run and following ETF-approval speculation periods.
# > When the near-dated RR is much more negative than the far-dated RR, it often
# > signals a specific short-term fear event rather than a structural bearish view.
#

# %% [markdown]
# ## 4. Term structure and DVOL
#
# ATM implied vol plotted against expiry tenor traces the options market's uncertainty
# calendar. In a normal regime the curve rises gently with maturity: more can happen over a
# longer horizon. Before a known catalyst -- a protocol upgrade, macro print, regulatory
# ruling -- the near-dated leg spikes while further-dated contracts barely move. That
# creates a *kink* in the curve at the event date, where the market prices the specific
# known uncertainty of the event.
#

# %% [markdown]
# ### 4.1a Synthetic concept: normal slope vs event-kink (illustrative)
#
# The live Deribit term structure on any given snapshot may or may not contain a kink.
# The chart below constructs both shapes synthetically so you have a reference.
#
# A smooth term structure follows a rough square-root-of-time relationship:
#
# $$\text{ATM IV}(T) \approx \bar{\sigma} \sqrt{\frac{T}{T_{\text{ref}}}}
#   + \text{const}$$
#
# A kink arises when the near-dated leg prices an event. If the event has a binary
# vol impact of size $\sigma_{\text{event}}$ and occurs at time $t_{\text{event}}$,
# the squared vol for any expiry beyond the event includes the event vol squared:
#
# $$\text{IV}(T)^2 \cdot T \approx \sigma_{\text{diff}}^2 \cdot T
#   + \sigma_{\text{event}}^2 \quad \text{for } T \ge t_{\text{event}}$$
#
# | Symbol | Meaning |
# |--------|---------|
# | $\bar{\sigma}$ | Baseline (anchor) ATM implied vol at the reference tenor $T_{\text{ref}}$; the level the curve passes through at that point |
# | $T_{\text{ref}}$ | Reference maturity used to anchor the smooth curve (e.g. 30 days); all other maturities are scaled relative to this |
# | $\text{IV}(T)$ | ATM implied volatility (in %, annualised) at maturity $T$ |
# | $\sigma_{\text{diff}}$ | Diffusive (background) volatility -- the continuous, day-to-day uncertainty component, excluding identifiable event risk |
# | $\sigma_{\text{event}}$ | Event volatility -- the extra vol budget the market assigns to a specific known catalyst (e.g. CPI print, protocol upgrade); adds in quadrature to $\sigma_{\text{diff}}$ |
# | $t_{\text{event}}$ | Time to the event (in years); contracts expiring before $t_{\text{event}}$ do not straddle it and therefore do not include $\sigma_{\text{event}}^2$ in their variance |
# | $\sigma_{\text{diff}}^2 \cdot T + \sigma_{\text{event}}^2$ | Total variance for a contract that straddles the event: background variance $\sigma_{\text{diff}}^2 T$ plus the discrete event variance $\sigma_{\text{event}}^2$ added in quadrature |
#
# The kink appears because near-dated contracts (expiring before the event) do not
# include $\sigma_{\text{event}}^2$ in their variance budget, while contracts that
# straddle the event do.

# %%
# --- SYNTHETIC CONCEPT: normal term structure vs event-kink ----------------
dte_grid = np.array([7, 14, 21, 30, 45, 60, 90, 120, 180, 240, 365])

# Normal upward-sloping curve: ATM IV rises with sqrt(DTE)
sigma_base  = 50.0   # ATM vol in % at 30-day anchor
iv_normal   = sigma_base * np.sqrt(dte_grid / 30)
iv_normal   = np.clip(iv_normal, 30, 120)  # realistic range

# Event-kink: an event at DTE=14 adds 15 vol points to contracts that straddle it
event_dte   = 14
event_boost = 15.0
iv_kink     = iv_normal.copy()
# Contracts expiring BEFORE the event: no boost
# Contracts expiring ON or AFTER: absorb event vol
iv_kink[dte_grid >= event_dte] = np.sqrt(
    iv_normal[dte_grid >= event_dte]**2 + event_boost**2
)

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(dte_grid, iv_normal, color=PALETTE["blue"], linewidth=2.5,
        marker="o", markersize=7, label="Normal (upward slope)")
ax.plot(dte_grid, iv_kink,   color=PALETTE["red"],  linewidth=2.5,
        marker="s", markersize=7, label="Event-kink (event at DTE 14)")
ax.axvline(event_dte, color=PALETTE["amber"], linestyle=":", linewidth=1.5,
           label=f"Event date (DTE = {event_dte})")
ax.set_xlabel("Days to expiry"); ax.set_ylabel("ATM implied vol (%)")
ax.legend()
titled(ax, "Synthetic term structure: normal slope vs event-driven kink (illustrative)",
       "The kink appears when near-dated contracts straddle a binary event "
       "(earnings, protocol upgrade, macro print)")
save(fig, "06_term_structure_concept.png"); plt.show()

# %% [markdown]
# The blue curve rises smoothly: far-dated options embed more uncertainty simply because
# more can happen over a longer horizon. The red curve shows the kink: at and beyond the
# event date (vertical amber line), contracts spike because they expire on or after the
# event and so carry its outcome in their variance budget. Contracts expiring before the
# event (DTE < 14) stay on the normal curve, because they settle before the event occurs
# and carry no event risk.
#
# In the real Deribit data below, look for a kink as a local elevation of one or two
# near-term expiries above what the rest of the curve would predict. It may not always
# be present: kinks appear only when the market is pricing a known upcoming catalyst.
#
# > **Key takeaway.** The term structure kink is a precise, measurable signal that the
# > market has identified a specific event. Near-term contract holders pay a premium for
# > that event risk; buying the dip back after expiry is the corresponding trade.
#

# %%
# --- Term structure: ATM IV by expiry ---------------------------------------
# Define ATM as the strike closest to the spot for each expiry
ts_rows = []
for exp in chain["expiry"].unique():
    sub_exp = chain[(chain["expiry"] == exp) & (chain["option_type"] == "C") &
                    (chain["mark_iv"] > 0)]
    if len(sub_exp) < 2:
        continue
    spot_e = sub_exp["underlying_price"].median()
    dte_e  = sub_exp["dte"].iloc[0]
    if dte_e < 0:
        continue
    # ATM IV: interpolate at the spot level using the sorted strike-IV series
    sub_sorted = sub_exp.sort_values("strike")
    idx_atm = (sub_sorted["strike"] - spot_e).abs().argmin()
    atm_iv  = sub_sorted.iloc[idx_atm]["mark_iv"]
    ts_rows.append({"expiry": exp, "dte": dte_e, "atm_iv": atm_iv})

ts = pd.DataFrame(ts_rows).sort_values("dte")
print("ATM IV term structure:")
print(ts.to_string(index=False))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

axes[0].plot(ts["dte"], ts["atm_iv"], color=PALETTE["blue"], linewidth=2.0,
             marker="o", markersize=6)
axes[0].set_xlabel("Days to expiry"); axes[0].set_ylabel("ATM implied vol (%)")
panel(axes[0], "ATM IV term structure")

# DVOL history: the continuously-updated 30-day IV benchmark
axes[1].plot(common.index, common["dvol"], color=PALETTE["teal"], linewidth=1.2)
axes[1].set_ylabel("DVOL (30-day IV index)")
axes[1].set_xlabel("Date")
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
axes[1].axhline(common["dvol"].mean(), color=PALETTE["grey"], linestyle="--",
                linewidth=1.0, label=f"mean {common['dvol'].mean():.0f}%")
axes[1].axhline(common["dvol"].quantile(0.85), color=PALETTE["amber"], linestyle=":",
                linewidth=1.0, label=f"85th pct {common['dvol'].quantile(0.85):.0f}%")
axes[1].legend()
panel(axes[1], "DVOL history (Deribit 30-day BTC IV index)")

gtitle(fig, "IV term structure and DVOL -- BTC (real Deribit data)")
save(fig, "06_term_structure_dvol.png"); plt.show()

# %% [markdown]
# The term structure typically rises from left to right (near-dated cheaper than
# far-dated), reflecting that more can happen over a longer horizon. When the curve is
# inverted (near-dated IV higher than far-dated), it signals acute near-term uncertainty,
# common just before large expirations or events. The DVOL history panel shows the mean
# and the 85th-percentile threshold: readings above that threshold are historically
# elevated fear.
#
# > **Key takeaway.** A flat or inverted term structure is a stress indicator. A
# > steeply upward-sloping curve suggests calm near-term conditions.
#
# > **What to look for.** DVOL above 80 % is extreme; 50-80 % is elevated; 30-50 % is
# > normal; below 30 % is historically suppressed. Event-driven kinks appear as
# > spikes in the near-dated leg of the term structure, resetting after the event.
#

# %% [markdown]
# ### 4.2 DVOL percentile and regime context
#
# A single DVOL reading means more when you know where it sits in its own history.

# %%
dvol_current = common["dvol"].iloc[-1]
dvol_pct     = (common["dvol"] < dvol_current).mean() * 100
dvol_p10     = common["dvol"].quantile(0.10)
dvol_p50     = common["dvol"].quantile(0.50)
dvol_p90     = common["dvol"].quantile(0.90)
print(f"Current DVOL: {dvol_current:.1f} %  "
      f"({dvol_pct:.0f}th percentile of the last {len(common)} days)")
print(f"10th / 50th / 90th percentile: "
      f"{dvol_p10:.1f} / {dvol_p50:.1f} / {dvol_p90:.1f} %")

regime_label = ("low"       if dvol_current < dvol_p10 else
                "elevated"  if dvol_current > dvol_p90 else "normal")
print(f"Regime: {regime_label}")

# %% [markdown]
# ## 5. Dealer gamma exposure
#
# **Dealer gamma is the force that either amplifies or dampens price moves.** Picture a
# market maker who sells a large position of call options and then delta-hedges: they are
# short the calls and long the underlying to stay flat on small moves. If the underlying
# rallies, delta rises, so they must buy more -- buying into a rally. If it falls, delta
# falls, so they must sell -- selling into a decline. This is *positive gamma feedback*:
# the dealer chases the move, amplifying it.
#
# The put side is symmetrical, not opposite. A dealer who sold puts is also short gamma.
# As spot falls, the put moves toward the money, the dealer's short-put position
# accumulates positive delta, and they must sell the underlying to re-hedge -- again
# selling into a decline. Both short-call and short-put books are destabilising; the
# difference is directional exposure, not feedback sign.
#
# *Gamma exposure (GEX)* aggregates across all open positions to estimate whether the
# net dealer book is in a stabilising or amplifying posture. It is a widely discussed
# proxy, popularised in equity markets and extended to crypto. The caveats matter: Deribit
# reports per-option open interest but not who holds each side, so we must assume market
# makers net-sold the options to end-users. That assumption is directionally reasonable but
# approximate.
#

# %% [markdown]
# ### 5.1a GEX formula: LaTeX and term glossary
#
# The Black-Scholes **gamma** for a European option is:
#
# $$\Gamma = \frac{N'(d_1)}{S \, \sigma \sqrt{T}}$$
#
# where $N'(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2/2}$ is the standard normal PDF,
# $d_1$ is as defined in section 1.1a, and all other symbols carry their earlier meaning.
#
# The **gamma exposure (GEX)** of a single option in USD-notional terms is:
#
# $$\text{GEX}_i = \Gamma_i \times \text{OI}_i \times S^2 \times L$$
#
# and the **aggregate GEX** across all options on the chain is:
#
# $$\text{GEX} = \sum_{i \in \text{calls}} \text{GEX}_i
#              - \sum_{j \in \text{puts}} \text{GEX}_j$$
#
# **Symbol glossary:**
#
# | Symbol | Meaning |
# |--------|---------|
# | $\Gamma_i$ | Black-Scholes gamma of option $i$ (delta change per \$1 spot move) |
# | $\text{OI}_i$ | Open interest of option $i$ in contracts |
# | $S$ | Spot price (USD/BTC at computation time) |
# | $S^2$ | Converts gamma (per-\$ sensitivity) to USD-notional delta per \$1 spot move |
# | $L$ | Contract size (1 BTC on Deribit) |
# | $\text{GEX}$ | Net gamma exposure in USD; positive = call-dominated OI |
#
# **Sign convention in this notebook (important -- varies across vendors):**
#
# We assign $+1$ to calls and $-1$ to puts, then sum. Under the assumption that
# end-users are net buyers of options and dealers are net sellers, a dealer who sold
# calls is short gamma: they must buy the underlying when price rises (delta of their
# short-call position increases, so they buy more to hedge). That is destabilising --
# they chase the move. A dealer who sold puts is also short gamma from the put side;
# they must sell when price falls, amplifying the decline.
#
# **In this notebook's convention, positive net GEX arises when call OI dominates.
# That means dealers are net short calls, which is net short gamma -- destabilising.**
#
# > **Important sign-convention note.** GEX sign conventions differ across data
# > vendors. SpotGamma and some academic treatments use the *opposite* sign:
# > they define positive GEX as the condition where dealer hedging is stabilising.
# > Under their convention, positive GEX means dealers are net long gamma (they sold
# > options to a hedged end-user, who needed puts for protection -- dealers are long
# > those puts, and long gamma means they fade moves). Always check the vendor
# > definition before using a GEX signal.
# >
# > In this notebook: **positive net GEX = call OI dominates = dealers net short
# > gamma = destabilising (they chase moves).** The bars below are coloured to
# > reflect this: green bars are strikes where call OI exceeds put OI (net short
# > gamma for dealers, so green here means *less stabilising*, not more).
# >
# > The key actionable insight is not the sign per se but the *location* of the
# > gamma concentration relative to spot. A large cluster just below spot means
# > heavy hedging activity in that zone regardless of sign convention.
#

# %%
# --- GEX calculation --------------------------------------------------------
# Sign convention: +1 for calls, -1 for puts.
# Positive aggregate GEX = call OI dominates = dealers net short calls = net short gamma.
# See the sign-convention note above -- this is the OPPOSITE of some vendor definitions.
#
# Deribit greeks normalisation trap (spelled out explicitly):
#   mark_price and gamma are both quoted per contract (1 BTC).
#   GEX for one option = gamma * OI * spot^2
#   (the spot^2 term converts per-share gamma to USD-notional delta/spot-move terms;
#    for BTC at $100k this is a $10B factor -- easy to get wrong by 1x or 100x).
#
# We recompute gamma from BS because Deribit does not expose it on the
# book-summary endpoint.

gex_rows = []
for _, row in chain.iterrows():
    if row["T_yr"] <= 0 or row["open_interest"] == 0 or row["mark_iv"] <= 0:
        continue
    sigma = row["mark_iv"] / 100.0
    S     = row["underlying_price"]
    K     = row["strike"]
    T     = row["T_yr"]
    g     = bs_greeks(S, K, T, r=0.0, sigma=sigma, option_type=row["option_type"])
    # GEX in USD (gamma * OI * S^2 * contract_size)
    gex = g["gamma"] * row["open_interest"] * S * S / 1e9   # billions
    sign = +1 if row["option_type"] == "C" else -1
    gex_rows.append({
        "expiry": row["expiry"],
        "dte":    row["dte"],
        "strike": K,
        "option_type": row["option_type"],
        "gex": sign * gex,        # positive = call OI dominates (dealers net short calls = net short gamma = destabilising per this convention)
    })

gex_df = pd.DataFrame(gex_rows)
gex_by_strike = gex_df.groupby("strike")["gex"].sum().reset_index().sort_values("strike")
net_gex = gex_df["gex"].sum()
print(f"Net GEX across all expiries: {net_gex:.1f} billion USD delta per 1 % move")
print(f"Positive GEX (call OI dominates; dealers net short calls, net short gamma -- destabilising): "
      f"{gex_df[gex_df['gex']>0]['gex'].sum():.1f} B")
print(f"Negative GEX (put OI dominates; dealers net short puts, net short gamma on downside -- also amplifying): "
      f"{gex_df[gex_df['gex']<0]['gex'].sum():.1f} B")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

# Strike-level GEX bar chart
sub_plot = gex_by_strike[gex_by_strike["strike"].between(spot * 0.7, spot * 1.4)]
colors_gex = [PALETTE["green"] if g > 0 else PALETTE["red"] for g in sub_plot["gex"]]
axes[0].bar(sub_plot["strike"], sub_plot["gex"], width=500,
            color=colors_gex, alpha=0.8)
axes[0].axhline(0, color=PALETTE["ink"], linewidth=1.0)
axes[0].axvline(spot, color=PALETTE["blue"], linestyle="--",
                linewidth=1.2, label=f"spot ${spot:,.0f}")
axes[0].set_xlabel("Strike (USD)"); axes[0].set_ylabel("GEX (USD billions)")
axes[0].legend()
panel(axes[0], "Gamma exposure by strike (all expiries)")

# GEX by expiry
gex_by_exp = gex_df.groupby(["expiry","dte"])["gex"].sum().reset_index().sort_values("dte")
colors_exp2 = [PALETTE["green"] if g > 0 else PALETTE["red"]
               for g in gex_by_exp["gex"]]
axes[1].bar(range(len(gex_by_exp)), gex_by_exp["gex"],
            color=colors_exp2, alpha=0.8)
axes[1].set_xticks(range(len(gex_by_exp)))
axes[1].set_xticklabels(gex_by_exp["expiry"], rotation=45, ha="right", fontsize=9)
axes[1].axhline(0, color=PALETTE["ink"], linewidth=1.0)
axes[1].set_ylabel("GEX (USD billions)")
panel(axes[1], "Gamma exposure by expiry")

gtitle(fig, "Dealer gamma exposure (GEX) -- BTC options (Deribit snapshot, real data)")
save(fig, "06_gex.png"); plt.show()

# %% [markdown]
# Near-the-money strikes usually dominate the bar chart, because ATM options have the
# highest gamma. Recall the sign convention from section 5.1a. In this notebook, a positive
# (green) net-GEX cluster means call OI dominates at those strikes and dealers are net short
# gamma: they buy into a rally, amplifying it rather than dampening it. A negative (red)
# cluster at or below spot means put OI dominates; dealers are net short puts and must sell
# additional underlying as spot falls toward those strikes, amplifying the decline.
#
# > **Key takeaway.** GEX is a *proxy* for dealer hedging pressure, not a verified fact
# > about positioning. The direction is informative; the exact magnitude should be
# > treated with caution. The most common mistake is treating GEX as a forecast rather
# > than a mechanical pressure estimate.
#
# > **What to look for.** The printed `net_gex` value above gives the actual scale for
# > this snapshot. For BTC with hundreds of thousands of open-interest contracts,
# > typical aggregate GEX magnitudes run from a few hundred million USD to a few
# > billion USD at peak. A concentration of more than USD 0.5 billion at a single
# > strike (relative to a total chain GEX of, say, USD 2 billion) counts as a
# > meaningful "gamma wall". After major quarterly expiries (last Friday of March,
# > June, September, December), GEX can reset by 30-60 % in a single day, removing
# > the stabilising or amplifying pressure and causing a vol regime shift.
# > Smaller weekly expiries reset 10-20 % of the gamma book each time.
# > As always, check the sign convention of any vendor source before interpreting
# > the direction.
#

# %% [markdown]
# ### 5.2 The exchange-greek-convention normalisation trap
#
# Deribit reports delta and gamma in its own normalisation, which differs from the
# textbook Black-Scholes convention used above.  Specifically:
#
# * **Deribit delta** is in BTC terms (a call delta of 0.5 means the option moves
#   0.5 BTC for each 1 BTC move in the index).
# * **Textbook delta** is unitless (how much the option price moves per unit move in
#   the underlying).
#
# When computing GEX in USD notional terms, you must convert using the spot price.
# The formula above handles this via the `S^2` term.  A common error is to use the
# Deribit delta or gamma directly in a USD-notional GEX formula: that overstates GEX
# by a factor of approximately S (the spot price in USD), which for BTC at $60,000
# means a 60,000x error.  Always be explicit about which convention your source uses.

# %% [markdown]
# ## 6. Breeden-Litzenberger: the implied probability distribution
#
# **Every call option price contains a fragment of the market's probability
# distribution.** Think of a digital insurance policy that pays exactly $1 if BTC
# finishes above $70,000 and nothing otherwise. Its fair price is the probability the
# market assigns to that event, discounted to today. A conventional call is a portfolio
# of infinitely many such digital payoffs: it pays $1 for each dollar BTC finishes above
# the strike. So if you know the prices of calls at every strike, you can recover the full
# probability distribution. The Breeden-Litzenberger result (1978) makes this precise: the
# second derivative of the call price with respect to the strike is proportional to the
# risk-neutral probability density.
#

# %% [markdown]
# ### 6.1a The Breeden-Litzenberger result: LaTeX and term glossary
#
# **The result.** For a complete, arbitrage-free market the risk-neutral probability
# density of the terminal asset price $S_T$ at strike $K$ is:
#
# $$q(K) = e^{rT} \frac{\partial^2 C}{\partial K^2}$$
#
# **Derivation sketch.** The call price is the discounted expected payoff under the
# risk-neutral measure $\mathbb{Q}$:
#
# $$C(K) = e^{-rT} \,\mathbb{E}^{\mathbb{Q}}[\max(S_T - K, 0)]
#         = e^{-rT} \int_K^{\infty} (S_T - K)\, q(S_T)\, \mathrm{d}S_T$$
#
# Differentiating once with respect to $K$ (Leibniz rule):
#
# $$\frac{\partial C}{\partial K} = -e^{-rT} \int_K^{\infty} q(S_T)\, \mathrm{d}S_T
#   = -e^{-rT}\,[1 - Q(K)]$$
#
# where $Q(K) = \Pr^{\mathbb{Q}}(S_T \le K)$ is the risk-neutral CDF. Differentiating
# once more:
#
# $$\frac{\partial^2 C}{\partial K^2} = e^{-rT}\, q(K)
#   \quad\Rightarrow\quad q(K) = e^{rT}\frac{\partial^2 C}{\partial K^2}$$
#
# **Symbol glossary:**
#
# | Symbol | Meaning |
# |--------|---------|
# | $q(K)$ | Risk-neutral probability density at terminal price $K$ |
# | $C(K)$ | Call price as a function of strike $K$ (all else fixed) |
# | $\partial^2 C / \partial K^2$ | Second derivative of call price w.r.t. strike |
# | $e^{rT}$ | Growth factor (inverse discount; equals 1 when $r = 0$) |
# | $\mathbb{Q}$ | Risk-neutral measure (the market-implied probability) |
# | $Q(K)$ | Risk-neutral CDF: $\Pr^{\mathbb{Q}}(S_T \le K)$ |
#
# **Key conditions for validity:**
#
# 1. Options at *all* strikes must be available (or the smile must be smoothly
#    interpolated/extrapolated). We use a cubic spline -- see section 3.2.
# 2. The second derivative must be **non-negative everywhere** (a necessary condition
#    for a valid probability density). If it turns negative, the smile is
#    butterfly-arbitrageable: a long butterfly spread at that strike would have
#    a negative price, violating no-arbitrage. We check this below.
# 3. The density integrates to 1 (checked numerically after recovery).
#
# **No-arbitrage check: butterfly test.** A butterfly spread at strike $K$ with wing
# width $\epsilon$ is long one call at $K-\epsilon$, short two calls at $K$, long one
# call at $K+\epsilon$. Its value is approximately:
# $V_{\text{butterfly}} \approx \epsilon^2\, \partial^2 C / \partial K^2$.
# This must be non-negative (you cannot have a butterfly with negative value -- it
# is a free lunch). Equivalently, $\partial^2 C / \partial K^2 \ge 0$ must hold
# everywhere on the smile.

# %% [markdown]
# ### 6.2 Synthetic demonstration: extracting a known density
#
# We first demonstrate on a synthetic example where we know the "true" distribution
# (log-normal, as assumed by Black-Scholes). We generate call prices from BS with a flat vol
# of 50 %, recover the density, and compare it against the theoretical log-normal. This
# verifies the method before we apply it to the real smile.

# %%
# --- SYNTHETIC: Breeden-Litzenberger on a flat-vol surface (illustrative) ---
S_bl, T_bl, r_bl, sigma_bl = 100.0, 0.25, 0.0, 0.50
K_range = np.linspace(40, 200, 2000)
call_prices_bl = np.array([bs_price(S_bl, K, T_bl, r_bl, sigma_bl, "C") for K in K_range])

# Risk-neutral density: second derivative of call price w.r.t. strike
# (Breeden-Litzenberger: the second derivative equals the risk-neutral pdf
#  under the assumption of a complete, arbitrage-free market)
dK = K_range[1] - K_range[0]
d2C_dK2 = np.gradient(np.gradient(call_prices_bl, dK), dK)
rnd_bl = np.maximum(d2C_dK2, 0)   # clip numerical noise
# Normalise to integrate to 1
rnd_bl /= _trapz(rnd_bl, K_range)

# Theoretical log-normal density
mu_ln   = np.log(S_bl) + (r_bl - 0.5 * sigma_bl**2) * T_bl
std_ln  = sigma_bl * np.sqrt(T_bl)
ln_dist = ss.lognorm(s=std_ln, scale=np.exp(mu_ln))
pdf_theory = ln_dist.pdf(K_range)

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(K_range, rnd_bl, color=PALETTE["blue"], linewidth=2.0,
        label="Breeden-Litzenberger (recovered)")
ax.plot(K_range, pdf_theory, color=PALETTE["amber"], linewidth=1.5, linestyle="--",
        label="Log-normal (theoretical)")
ax.axvline(S_bl, color=PALETTE["grey"], linestyle=":", linewidth=1.0, label="spot (100)")
ax.set_xlabel("Terminal price"); ax.set_ylabel("Probability density")
ax.legend()
titled(ax, "Breeden-Litzenberger on a flat vol surface (synthetic, illustrative)",
       "Second derivative of BS call prices with known vol = 50 %  |  recovery should match log-normal")
save(fig, "06_bl_synthetic.png"); plt.show()

# Mass in tails
left_mass  = _trapz(rnd_bl[K_range < 60],  K_range[K_range < 60])
right_mass = _trapz(rnd_bl[K_range > 150], K_range[K_range > 150])
print(f"Recovered density integrates to: "
      f"{_trapz(rnd_bl, K_range):.4f} (should be ~1.0)")
print(f"Mass below 60 (left tail): {left_mass:.3f}")
print(f"Mass above 150 (right tail): {right_mass:.3f}")

# %% [markdown]
# The recovered density (blue) should closely overlay the theoretical log-normal (dashed
# amber). The two curves diverge only at the extremes of the K range, where numerical
# differentiation amplifies noise. The density integrates to approximately 1. This validates
# the method before we apply it to the real, skewed smile.
#
# > **Key takeaway.** If the vol surface were flat (Black-Scholes world), the risk-neutral
# > density would be log-normal. The smile makes it non-log-normal: negative skew
# > fattens the left tail, making crash scenarios more probable under the risk-neutral
# > measure than a log-normal model implies.
#

# %% [markdown]
# ### 6.3 The implied distribution from real BTC option prices
#
# Now apply the same approach to the smoothed smile from the real option chain.

# %%
# --- Breeden-Litzenberger on the real BTC smile ------------------------------
# Convert the spline of IV-vs-strike to call-price-vs-strike, then differentiate.
spot_bl_r = spot_s
T_bl_r    = T_s
r_bl_r    = 0.0

K_bl  = np.linspace(sub_smile["strike"].min(), sub_smile["strike"].max(), 2000)
iv_bl = cs(K_bl) / 100.0     # spline gives IV in %; convert to decimal
iv_bl = np.clip(iv_bl, 0.001, 5.0)

call_prices_r = np.array([bs_price(spot_bl_r, K, T_bl_r, r_bl_r, iv, "C")
                           for K, iv in zip(K_bl, iv_bl)])

dK_r    = K_bl[1] - K_bl[0]
d2C_r   = np.gradient(np.gradient(call_prices_r, dK_r), dK_r)
rnd_r   = np.maximum(d2C_r, 0)
if _trapz(rnd_r, K_bl) > 0:
    rnd_r /= _trapz(rnd_r, K_bl)

# Flat-vol reference (log-normal at ATM vol)
atm_vol_r = float(cs(spot_bl_r)) / 100.0
ln_dist_r = ss.lognorm(s=atm_vol_r * np.sqrt(T_bl_r),
                        scale=spot_bl_r * np.exp((r_bl_r - 0.5 * atm_vol_r**2) * T_bl_r))
pdf_ln_r  = ln_dist_r.pdf(K_bl)
if _trapz(pdf_ln_r, K_bl) > 0:
    pdf_ln_r /= _trapz(pdf_ln_r, K_bl)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

axes[0].plot(K_bl, rnd_r,   color=PALETTE["blue"],  linewidth=2.0, label="Implied density")
axes[0].plot(K_bl, pdf_ln_r, color=PALETTE["amber"], linewidth=1.5, linestyle="--",
             label="Log-normal (flat ATM vol)")
axes[0].axvline(spot_bl_r, color=PALETTE["grey"], linestyle=":", linewidth=1.0, label="spot")
axes[0].set_xlabel("Terminal price (USD)"); axes[0].set_ylabel("Probability density")
axes[0].legend()
panel(axes[0], f"Implied density vs log-normal ({TARGET_EXP})")

# Cumulative distribution: scenario probabilities
cdf_r    = np.cumsum(rnd_r) * dK_r
axes[1].plot(K_bl, cdf_r,                   color=PALETTE["blue"],  linewidth=2.0)
axes[1].plot(K_bl, ln_dist_r.cdf(K_bl),    color=PALETTE["amber"], linewidth=1.5,
             linestyle="--", label="log-normal CDF")
axes[1].axvline(spot_bl_r, color=PALETTE["grey"], linestyle=":", linewidth=1.0)
axes[1].set_xlabel("Terminal price (USD)"); axes[1].set_ylabel("Cumulative probability")
axes[1].legend()
panel(axes[1], "Implied CDF")

gtitle(fig, "Breeden-Litzenberger implied distribution -- BTC options (real Deribit data)")
save(fig, "06_bl_density.png"); plt.show()

# --- No-arbitrage butterfly check -------------------------------------------
# d2C/dK2 must be everywhere non-negative. We check on the spline.
d2C_check = np.gradient(np.gradient(
    np.array([bs_price(spot_bl_r, K, T_bl_r, r_bl_r, iv, "C")
              for K, iv in zip(K_bl, iv_bl)]), dK_r), dK_r)
n_violated = (d2C_check < -1e-6).sum()
print(f"\nNo-arbitrage butterfly check:")
print(f"  Strike range: ${K_bl[0]:,.0f} to ${K_bl[-1]:,.0f}")
print(f"  d2C/dK2 < 0 violations: {n_violated} out of {len(K_bl)} points")
if n_violated == 0:
    print("  -> Smile is butterfly-arbitrage-free on the fitted range.")
else:
    print("  -> Butterfly arbitrage detected: the spline crosses into negative density territory.")
    print("     An SVI parametrisation or a monotone-cubic spline would eliminate this.")

# Scenario probabilities from the implied CDF
def prob_above(K_thr):
    """Risk-neutral probability of BTC finishing above K_thr.

    Returns NaN if K_thr is outside the spline-fitted strike range and
    prints a warning explaining why. The BL density is only estimated over
    the moneyness range where market quotes exist (0.70 to 1.50 * spot).
    Scenarios beyond those limits fall outside the fitted distribution.
    """
    if K_thr < K_bl[0] or K_thr > K_bl[-1]:
        return np.nan
    idx = np.searchsorted(K_bl, K_thr)
    return 1.0 - float(cdf_r[idx])

def prob_below(K_thr):
    return 1.0 - prob_above(K_thr)

# Compute the actual DTE from the sub_smile dataframe (not from a stale loop variable)
dte_for_target = sub_smile["dte"].iloc[0]

# Scenario strikes and labels -- all chosen to be within the fitted moneyness bounds
# (0.70 to 1.50 of spot). A -30% crash at spot*0.70 is the boundary itself;
# it may or may not be within bounds depending on the snapshot. We include it but
# note that NaN means the strike fell outside the spline range, not that the
# probability is zero.
scenarios = [
    (spot_bl_r * 0.70, f"-30 % crash (<${spot_bl_r*0.70:,.0f})", "below"),
    (spot_bl_r * 0.80, f"-20 % decline (<${spot_bl_r*0.80:,.0f})", "below"),
    (spot_bl_r * 0.90, f"-10 % dip (<${spot_bl_r*0.90:,.0f})", "below"),
    (spot_bl_r * 1.10, f"+10 % rally (>${spot_bl_r*1.10:,.0f})", "above"),
    (spot_bl_r * 1.25, f"+25 % rally (>${spot_bl_r*1.25:,.0f})", "above"),
    (spot_bl_r * 1.50, f"+50 % rally (>${spot_bl_r*1.50:,.0f})", "above"),
]
print(f"\nScenario probabilities (risk-neutral) at expiry {TARGET_EXP}:")
print(f"  DTE: {dte_for_target}  |  spot: ${spot_bl_r:,.0f}")
print(f"  Spline range: ${K_bl[0]:,.0f} to ${K_bl[-1]:,.0f}  "
      f"(moneyness {K_bl[0]/spot_bl_r:.2f}x to {K_bl[-1]/spot_bl_r:.2f}x)")
print(f"  NaN = scenario strike outside the fitted range -- see note below")
print("-" * 60)
for K_scen, label, direction in scenarios:
    in_range = K_bl[0] <= K_scen <= K_bl[-1]
    p = prob_below(K_scen) if direction == "below" else prob_above(K_scen)
    out_flag = "  [outside spline range]" if not in_range else ""
    p_str = f"{p*100:5.1f} %" if not np.isnan(p) else "  NaN"
    print(f"  P({label:42s}) = {p_str}{out_flag}")

print("\nNote: NaN scenarios are outside the moneyness range where Deribit")
print("quotes liquid options (0.70x to 1.50x spot). To extend coverage,")
print("either use an SVI model that extrapolates arbitrage-free, or")
print("substitute a scenario closer to spot (e.g. -20 % instead of -30 %).")

# %% [markdown]
# The implied density carries a fatter left tail than the log-normal: the market assigns
# a higher probability to a -20 % or -30 % crash than a pure log-normal model at the ATM
# vol would predict. The right tail is typically thinner; the market does not price
# outsized rallies as generously as it prices downside protection. This is the skew,
# translated into probability terms.
#
# > **Key takeaway.** The Breeden-Litzenberger density is a *risk-neutral* distribution,
# > not a physical (real-world) probability distribution. It bundles together both
# > subjective probabilities and risk-aversion premiums. It tells you what the market
# > *prices in*, not what it *expects*. To translate to physical probabilities you would
# > need a risk-premium model.
#
# > **What to look for.** Compare P(crash > 20 %) from the implied density against the
# > log-normal baseline. A ratio above 1.5x indicates significant skew premium. These
# > probabilities feed naturally into the scenario-probability framework in Module 18.
#

# %% [markdown]
# ### 6.4 Look-ahead bias and the options vol stack in modelling contexts
#
# **Every forward-looking quantity from an options chain is a live signal that must be
# treated with care when used in historical research.**
#
# The vol stack data -- IV, DVOL, smile slope, GEX, implied density -- is inherently
# *prospective*: it encodes what the market believes *right now* about the future. When
# you build a backtest or train a model, the temptation is to join today's option chain
# data against today's price bar. That join is usually fine if you use the *snapshot*
# time correctly, but several subtle leakage paths exist:
#
# - **DVOL as a feature.** Using today's DVOL to predict tomorrow's return is valid: the
#   information existed at today's close. But suppose your label is the intraday return from
#   open to close on the same day, and you fetched DVOL at mid-session. Then you have
#   partial look-ahead, because the DVOL already incorporates some of the day's move. Always
#   align by close time.
#
# - **The VRP look-ahead trap.** Ex-post VRP subtracts subsequent RV from today's IV,
#   which requires the future (shown explicitly in section 2). A model trained on
#   ex-post VRP is trained on data that cannot exist at signal time.
#
# - **The smile as a signal.** Risk reversals (25d RR) are point-in-time valid: they
#   are observable at the snapshot time. But suppose the smile is built from a mixture of
#   bid and ask midpoints, and you match a chain snapped at 08:00 against a close-price
#   return that closes at 16:00. The 8-hour gap can then introduce information from
#   intervening events. Use consistent snapshot times.
#
# - **GEX as a label.** GEX is estimated from OI, which is reported at end of day.
#   The next day's GEX already incorporates trades that moved OI. If you label a price
#   move by the GEX *after* the move, that is look-ahead. Use only OI from the
#   *previous* settlement.
#
# > **Key takeaway.** Options data is powerful but requires disciplined timestamp
# > alignment. Every quantity has a "valid as of" time. Treat options data like any
# > other feature: set a strict rule that no information after the signal timestamp
# > enters the feature vector.
#

# %% [markdown]
# ## The vol stack: a five-layer read
#
# The module has built each layer of the vol stack individually. Here we assemble them
# into a single five-panel dashboard: the view a practitioner would form before expressing
# a view on options.
#

# %%
# --- The vol stack dashboard -------------------------------------------------
# Panel 1: DVOL with regime bands
# Panel 2: ATM IV term structure
# Panel 3: IV smile for the nearest liquid expiry
# Panel 4: GEX by strike
# Panel 5: Implied density vs log-normal

# Reuse computed objects: common (DVOL), ts (term structure), sub_smile + cs (smile),
# gex_by_strike (GEX), K_bl + rnd_r + pdf_ln_r (density)

fig = plt.figure(figsize=(14, 18), layout="constrained")
gs  = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.28)

ax1 = fig.add_subplot(gs[0, :])    # DVOL full width
ax2 = fig.add_subplot(gs[1, 0])    # term structure
ax3 = fig.add_subplot(gs[1, 1])    # smile
ax4 = fig.add_subplot(gs[2, 0])    # GEX
ax5 = fig.add_subplot(gs[2, 1])    # density

# -- Panel 1: DVOL -----------------------------------------------------------
ax1.plot(common.index, common["dvol"], color=PALETTE["blue"], linewidth=1.2)
ax1.fill_between(common.index, dvol_p10, dvol_p90,
                 color=PALETTE["blue"], alpha=0.08)
ax1.axhline(dvol_p50, color=PALETTE["grey"], linestyle="--", linewidth=1.0,
            label=f"median {dvol_p50:.0f}%")
ax1.axhline(dvol_p90, color=PALETTE["amber"], linestyle=":", linewidth=1.0,
            label=f"90th pct {dvol_p90:.0f}%")
ax1.set_ylabel("DVOL (%)"); ax1.legend(fontsize=9)
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
panel(ax1, "Layer 1: DVOL (30-day BTC IV index)")

# -- Panel 2: term structure -------------------------------------------------
ax2.plot(ts["dte"], ts["atm_iv"], color=PALETTE["teal"], linewidth=2.0,
         marker="o", markersize=5)
ax2.set_xlabel("Days to expiry"); ax2.set_ylabel("ATM IV (%)")
panel(ax2, "Layer 2: Term structure")

# -- Panel 3: smile ----------------------------------------------------------
ax3.scatter(sub_smile["strike"], sub_smile["mark_iv"],
            color=PALETTE["blue"], s=22, zorder=5)
ax3.plot(K_fine, iv_fine, color=PALETTE["amber"], linewidth=1.8)
ax3.axvline(spot_s, color=PALETTE["grey"], linestyle="--", linewidth=1.0)
ax3.set_xlabel("Strike (USD)"); ax3.set_ylabel("IV (%)")
rr_near = rr_df.loc[TARGET_EXP, "rr_25d"] if TARGET_EXP in rr_df.index else np.nan
rr_ann = f"{rr_near:.1f}" if not np.isnan(rr_near) else "n/a"
ax3.annotate(f"25d RR = {rr_ann} vp", xy=(0.02, 0.93), xycoords="axes fraction",
             fontsize=9, color=PALETTE["ink"])
panel(ax3, f"Layer 3: Smile ({TARGET_EXP})")

# -- Panel 4: GEX by strike --------------------------------------------------
sub_gex_plot = gex_by_strike[gex_by_strike["strike"].between(spot * 0.75, spot * 1.35)]
c_gex = [PALETTE["green"] if g > 0 else PALETTE["red"] for g in sub_gex_plot["gex"]]
ax4.bar(sub_gex_plot["strike"], sub_gex_plot["gex"], width=400, color=c_gex, alpha=0.8)
ax4.axhline(0, color=PALETTE["ink"], linewidth=1.0)
ax4.axvline(spot, color=PALETTE["blue"], linestyle="--", linewidth=1.0)
ax4.set_xlabel("Strike (USD)"); ax4.set_ylabel("GEX (USD B)")
ax4.annotate(f"Net GEX = {net_gex:.1f}B", xy=(0.02, 0.93), xycoords="axes fraction",
             fontsize=9, color=PALETTE["ink"])
panel(ax4, "Layer 4: Gamma exposure (GEX)")

# -- Panel 5: implied density ------------------------------------------------
ax5.plot(K_bl, rnd_r,   color=PALETTE["blue"],  linewidth=2.0, label="Implied density")
ax5.plot(K_bl, pdf_ln_r, color=PALETTE["amber"], linewidth=1.5, linestyle="--",
         label="Log-normal")
ax5.axvline(spot_bl_r, color=PALETTE["grey"], linestyle=":", linewidth=1.0)
ax5.set_xlabel("Terminal price (USD)"); ax5.set_ylabel("Density")
ax5.legend(fontsize=9)
panel(ax5, f"Layer 5: Implied distribution ({TARGET_EXP})")

fig.suptitle("The vol stack: five-layer BTC options read\n"
             "(Deribit public data, no API key required)",
             x=0.01, ha="left", fontsize=14, fontweight="bold")
save(fig, "06_vol_stack_dashboard.png"); plt.show()

# %% [markdown]
# **DVOL is at 40.5 %, sitting at the 22nd percentile of the last 731 days (median 48.8 %,
# 90th pct 59.2 %).** This is a low-fear, normal-to-calm regime: the market is not pricing
# elevated near-term uncertainty versus its own history. The 25d risk reversal ranges from
# -8.1 to -4.3 vol points across expiries: puts are richer than calls at every tenor, so
# the market carries a persistent bearish lean, but none of the readings breach the
# "elevated crash fear" threshold of -15 vol pts. Net GEX is +1.4 billion USD: call OI
# dominates, so dealers are net short calls and net short gamma. In this posture, dealer
# hedging flows amplify moves in both directions (they buy into a rally, sell into a dip),
# removing the stabilising buffer that negative GEX would provide. Finally, the
# Breeden-Litzenberger implied density assigns P(-20 % crash) = 0.9 % for the 26 JUN 26
# expiry (DTE 13): a small but non-trivial tail probability for a near-term drawdown.
#
# Putting it together: an options market that is not broadly alarmed (DVOL 22nd pct) but
# carries a clear directional put bias (-5 to -8 vol pt RR), an amplifying dealer book
# (net positive GEX), and a non-trivial near-term left tail (0.9 % on a -20 % move in
# 13 days). This snapshot feeds naturally into Module 18 scenario weighting: the implied
# density gives risk-neutral probabilities for bear/base/bull buckets that can anchor
# stress-test VaR without requiring a separate macro model.
#
# The five panels together tell one coherent story:
#
# * Layer 1 (DVOL): where overall fear sits in its historical range.
# * Layer 2 (term structure): whether the near term is priced calm or stressed
#   relative to the far end.
# * Layer 3 (smile): what the market's directional lean is -- the 25d RR summarises
#   this in one number.
# * Layer 4 (GEX): whether dealer hedging flows are likely to amplify or dampen
#   intraday moves near current spot.
# * Layer 5 (density): the full distribution implied by the smile, showing tail
#   probabilities in scenario terms.
#
# > **Key takeaway.** No single layer tells the whole story. A high DVOL with a steep
# > positive term structure (near end expensive) is a different regime from a high DVOL
# > that is uniformly elevated across expiries. The stack gives the resolution.
#

# %% [markdown]
# ## Further reading and resources
#
# ### Foundational theory
#
# **Black, F. and Scholes, M.** (1973). "The Pricing of Options and Corporate
# Liabilities." *Journal of Political Economy*, 81(3), 637-654.
# The original closed-form solution for European option pricing.
#
# **Merton, R.C.** (1973). "Theory of Rational Option Pricing." *Bell Journal of
# Economics and Management Science*, 4(1), 141-183.
# Extends Black-Scholes; introduces continuous-time hedging arguments.
#
# **Breeden, D.T. and Litzenberger, R.H.** (1978). "Prices of State-Contingent Claims
# Implicit in Option Prices." *Journal of Business*, 51(4), 621-651.
# The second-derivative result that recovers the risk-neutral density from option prices.
#
# ### Volatility surface and smile
#
# **Derman, E. and Kani, I.** (1994). "Riding on a Smile." *Risk*, 7(2), 32-39.
# The implied tree / local-vol approach to fitting the smile.
#
# **Gatheral, J.** (2006). *The Volatility Surface: A Practitioner's Guide*.
# Wiley Finance. The standard graduate-level reference for vol surfaces, SVI fitting
# and calibration.
#
# **Gatheral, J. and Jacquier, A.** (2014). "Arbitrage-Free SVI Volatility Surfaces."
# *Quantitative Finance*, 14(1), 59-71. arXiv:1204.0646.
# The no-arbitrage SVI parametrisation; the no-arbitrage alternative to the spline
# used in this module.
#
# ### Variance risk premium
#
# **Carr, P. and Wu, L.** (2009). "Variance Risk Premiums." *Review of Financial
# Studies*, 22(3), 1311-1341.
# Theoretical and empirical treatment of the VRP as compensation for variance risk.
#
# ### Crypto options and DVOL
#
# **Deribit.** DVOL Index white paper and methodology documentation.
# `https://www.deribit.com/kb/dvol` (accessed June 2026).
# How DVOL is computed: model-free variance-swap replication approach, analogous to CBOE
# VIX methodology.
#
# **Alexander, C. and Imeraj, A.** (2023). "Delta Hedging Bitcoin Options with a
# Smile." *Annals of Operations Research*, 334, 297-323. arXiv:2212.00780.
# Empirical study of BS vs smile-consistent hedging for BTC options on Deribit.
#
# ### Gamma exposure
#
# **Bouchaud, J.-P., Gefen, Y., Potters, M. and Wyart, M.** (2004). "Fluctuations and
# Response in Financial Markets: The Subtle Nature of 'Random' Price Changes."
# *Quantitative Finance*, 4(2), 176-190.
# Foundational work on market impact and dealer-driven price dynamics; context for GEX.
#
# The GEX methodology popularised by SpotGamma and similar services is industry practice
# rather than peer-reviewed literature; treat it accordingly.
#
# ### Textbooks
#
# **Hull, J.C.** *Options, Futures and Other Derivatives*, 11th ed. (2021). Pearson.
# The standard introductory reference for options theory and greeks.
#
# **Natenberg, S.** *Option Volatility and Pricing*, 2nd ed. (1994). McGraw-Hill.
# Practitioner-focused; the standard on how traders actually use vol.
#
# **Gatheral, J.** (2006) (cited above) for the advanced surface material.
#
# *Links checked June 2026. arXiv and Deribit knowledge-base URLs are generally stable;
# journal access depends on institutional subscription or author-deposited preprints.*
