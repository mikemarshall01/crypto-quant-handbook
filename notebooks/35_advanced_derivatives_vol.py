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
# # Module 35: Advanced derivatives and volatility
#
# **This module is about the price of uncertainty itself, and how to trade it.** Module 6
# built the vol stack: how to read implied volatility off an option chain, measure the
# variance risk premium, and recover the market's implied probability distribution. This
# module takes the next four steps a derivatives desk actually takes:
#
# 1. *Harvest* the gap between implied and realised volatility with a delta-hedged option.
# 2. *Summarise* a whole option chain as a smooth, arbitrage-free surface with the SVI
#    parametrisation.
# 3. *Model the dynamics* of that surface with the Heston stochastic-volatility model and its
#    modern critique (rough volatility, and the humble HAR forecaster that often beats it).
# 4. *Isolate* the variance risk premium in its purest tradeable form with a variance swap
#    replicated from a strip of options.
#
# These four sit together because they are the same object seen four ways. Gamma scalping is
# the variance risk premium experienced as a daily cash flow. The SVI surface is the
# cross-section of implied variance at one instant. Heston is a story about how that surface
# moves. The variance swap is the cleanest instrument for the premium the first section
# scalps. Learn one and the others click into place.
#
# Each section follows the same pattern: a synthetic demonstration on hand-built data, then
# the same technique on real Deribit/Binance data, then a cross-asset read where useful.
#
# **What we will cover**
#
# 1. Gamma scalping: trading realised against implied volatility (35.1)
# 2. The SVI volatility surface: a smooth, arbitrage-free fit to the whole chain (35.2)
# 3. The Heston model, rough volatility and the HAR forecaster (35.3)
# 4. Variance swaps and the variance risk premium via log-contract replication (35.4)
#
# A **Further reading and resources** section at the end collects the canonical papers,
# books and documentation behind every technique used here.
#
# > **Assumes:** Module 6 (Black-Scholes, implied vol, the smile, DVOL, the variance risk
# > premium) and Module 5 (futures, basis, carry). Module 19's leakage discipline is assumed
# > whenever we simulate a trade.
# >
# > **Data:** Deribit public REST (BTC option chain snapshot and DVOL history, free, no key),
# > Binance public daily klines for realised volatility, and yfinance / Stooq for the equity
# > cross-check. Fixtures are committed under `data/` and a synthetic fallback is wired in, so
# > the notebook always executes offline.
# >
# > Nothing here is investment advice. It is an educational walkthrough of derivatives
# > analytics built from first principles on public data.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)
from scipy.stats import norm
from scipy.optimize import brentq, minimize, least_squares
from scipy.integrate import quad
import requests

# np.trapezoid is the NumPy 2.x name (np.trapz is removed in 2.0). Shim for safety.
_trapz = getattr(np, "trapezoid", None) or np.trapz

sys.path.append(str(Path.cwd().parent))           # so we can import src/
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()

REPO   = Path.cwd().parent
ASSETS = REPO / "assets"; ASSETS.mkdir(exist_ok=True)
DATA   = REPO / "data";   DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name, bbox_inches="tight"); return fig

# Title helpers for MULTI-PANEL grids. House rule: titled() (title + subtitle stack)
# is for full-width single charts only; small subplots each get ONE short title.
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# Black-Scholes, re-stated here so this module is self-contained (Module 6 derives it).
def bs_price(S, K, T, r, sigma, opt="C"):
    """European Black-Scholes price. T in years, sigma annualised, r continuous."""
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0) if opt == "C" else max(K - S, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if opt == "C":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def bs_delta(S, K, T, r, sigma, opt="C"):
    """Black-Scholes delta (per unit of underlying)."""
    if T <= 0 or sigma <= 0:
        intrinsic_in = (S > K) if opt == "C" else (S < K)
        base = 1.0 if opt == "C" else -1.0
        return base if intrinsic_in else 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1) if opt == "C" else norm.cdf(d1) - 1.0

def bs_vega(S, K, T, r, sigma):
    """Black-Scholes vega per 1.00 (100 vol-point) change in sigma."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S * norm.pdf(d1) * np.sqrt(T)

def implied_vol(price, S, K, T, r, opt="C"):
    """Invert Black-Scholes for IV by Brent root-finding. NaN if no finite root."""
    intrinsic = max(S - K, 0.0) if opt == "C" else max(K - S, 0.0)
    if price <= intrinsic + 1e-10 or T <= 0:
        return np.nan
    try:
        f = lambda v: bs_price(S, K, T, r, v, opt) - price
        if f(1e-6) * f(8.0) > 0:
            return np.nan
        return brentq(f, 1e-6, 8.0, xtol=1e-8)
    except Exception:
        return np.nan

# %% [markdown]
# ## 35.1 Gamma scalping: trading realised against implied volatility
#
# Buying an option at 50% implied vol and watching the underlying move 80% is not luck. It is
# a position, and it pays every day the market moves harder than you paid for. You pay a fixed
# premium, set by the market's forecast of realised volatility -- the **implied volatility**.
# Then every time the underlying moves, you harvest a small gain by delta-hedging against the
# move. The rent you collect depends on how much it *actually* moves: the **realised
# volatility**. Gamma scalping is therefore a bet that realised volatility will exceed implied.
#
# To make this concrete we need three Black-Scholes ideas from Module 6.
#
# - **Delta** is the option's sensitivity to the underlying: how many units of the underlying
#   the option behaves like right now. A position that is **delta-hedged** holds the opposite
#   amount of the underlying, so the combined value does not move for a small change in price.
#   It is locally insensitive to direction.
# - **Gamma** is the rate of change of delta as the price moves. A long-option position has
#   **positive gamma**: as the price rises, its delta rises, so a delta-hedged position has
#   quietly become *long* the underlying into the rally, and short into a sell-off. Re-hedging
#   back to flat therefore systematically *sells high and buys low*. That is the rent.
# - **Theta** is the option's time decay: every day that passes, the option is worth a little
#   less, all else equal. That is the fixed fee bleeding away.
#
# **The trade-off in one line.** Over a short time interval $dt$, the profit from a
# delta-hedged long-option position is approximately
#
# $$
# dP \approx \tfrac{1}{2}\,\Gamma\,S^2\!\left(\sigma_r^2 - \sigma_i^2\right)dt
# $$
#
# where:
# - $\Gamma$ is the option's **gamma** -- the rate of change of delta with spot price
# - $S$ is the **current spot price** of the underlying asset
# - $\sigma_r$ is the **realised volatility** the asset actually achieves over $dt$
# - $\sigma_i$ is the **implied volatility** baked into the option price you paid
# - $dt$ is the length of the **rebalancing interval** in years
#
# When the squared realised move $\sigma_r^2 dt$ exceeds the implied variance $\sigma_i^2 dt$,
# gamma wins; when the market is quiet, theta wins. Gamma and theta are two faces of the same
# coin: you cannot be long one without being short the other. The break-even is the realised
# volatility at which the gamma rent exactly pays the theta bleed, and that break-even is
# essentially the implied volatility you bought at.
#
# Before any market data, let us first *see* gamma and theta as functions of spot and time, so
# the "two faces of the same coin" picture becomes concrete rather than asserted.

# %%
# --- Concept chart: gamma and theta across moneyness and time (illustrative) --
# We use a long straddle (call + put at ATM) to show both Greeks simultaneously.
# Parameters: S0=100, K=100, r=0, sigma=50% (the same IV we will pay in the simulation).
S_plot = np.linspace(75, 125, 200)
K_plot, r_plot, sigma_plot = 100.0, 0.0, 0.50
TTEs = [90/365, 30/365, 7/365]   # 90d, 30d, 7d to expiry
dk = 0.01  # finite-difference step for Greeks

def straddle_gamma(S, K, T, r, sigma):
    """Gamma of a straddle: 2 * single-leg gamma (call and put have equal gammas, so total is twice either leg)."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return 2 * norm.pdf(d1) / (S * sigma * np.sqrt(T))

def straddle_theta(S, K, T, r, sigma):
    """Theta of a straddle per calendar day (price decay per day)."""
    dt_small = 1.0 / 365
    v0 = bs_price(S, K, T, r, sigma, "C") + bs_price(S, K, T, r, sigma, "P")
    v1 = (bs_price(S, K, max(T - dt_small, 1e-9), r, sigma, "C")
          + bs_price(S, K, max(T - dt_small, 1e-9), r, sigma, "P"))
    return v1 - v0   # negative: time decay

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
colours_tte = [PALETTE["blue"], PALETTE["amber"], PALETTE["red"]]
for col, T_tte in zip(colours_tte, TTEs):
    lbl = f"T = {int(T_tte*365)}d"
    gamma_vals = np.array([straddle_gamma(S, K_plot, T_tte, r_plot, sigma_plot)
                           for S in S_plot])
    theta_vals = np.array([straddle_theta(S, K_plot, T_tte, r_plot, sigma_plot)
                           for S in S_plot])
    axes[0].plot(S_plot, gamma_vals, color=col, linewidth=1.4, label=lbl)
    axes[1].plot(S_plot, theta_vals, color=col, linewidth=1.4, label=lbl)
axes[0].axvline(K_plot, color=PALETTE["grey"], linestyle="--", linewidth=0.9, label="strike")
axes[1].axvline(K_plot, color=PALETTE["grey"], linestyle="--", linewidth=0.9, label="strike")
panel(axes[0], "Gamma peaks at the money, spikes as expiry nears")
axes[0].set_xlabel("spot S"); axes[0].set_ylabel("straddle gamma"); axes[0].legend()
panel(axes[1], "Theta (daily decay) mirrors gamma: same shape, opposite sign")
axes[1].set_xlabel("spot S"); axes[1].set_ylabel("theta (USD/day, negative)"); axes[1].legend()
gtitle(fig, "Gamma and theta are two faces of the same coin (ATM straddle, 50% IV, illustrative)")
save(fig, "35_gamma_theta_profile.png"); plt.show()

# %% [markdown]
# Both panels share the same shape: a peak at the money that sharpens dramatically as expiry
# approaches. Gamma is *highest* for near-dated ATM options -- maximum rent-collecting
# potential per day of life -- and so is the matching theta bleed, the maximum daily cost. Move
# away from the money in either direction, or further from expiry, and both decay. A
# deep-in-the-money option has little gamma and little theta because its delta is nearly
# constant: there is no re-hedging rent to collect and no uncertainty left to price.
#
# The two panels are mirror images in sign. That is the inseparability: every extra unit of
# gamma you gain comes with an equal extra unit of theta you pay. The only way to have large
# gamma without large theta is in a crisis, when realised vol explodes well above implied --
# and that is exactly the regime where the option-buyer profits.
#
# We now simulate the trade on a path whose volatility we *set ourselves*, so we can watch the
# P&L behave exactly as the theory says.

# %%
# --- SYNTHETIC: one delta-hedged straddle, vol we control (illustrative) ------
# A straddle = one call + one put at the same strike. It starts delta-neutral (the call's
# +delta and the put's -delta cancel at the money), is pure gamma/theta, and is the
# canonical gamma-scalping vehicle.

def simulate_gamma_scalp(S_path, K, T0, r, iv, dt, rehedge_every=1):
    """Daily delta-rehedged ATM straddle P&L decomposed into option MTM and hedge cash.

    S_path    : array of underlying prices, one per step (step length dt years)
    K, T0     : strike, initial time-to-expiry (years)
    iv        : implied vol we PAID (used to price the straddle each day, held fixed)
    rehedge_every : rehedge the delta back to flat every k steps

    Returns a DataFrame: option value, hedge position, cumulative hedge cash, total P&L.
    Convention: we are LONG one straddle. We short `delta` units of underlying to hedge.
    """
    n = len(S_path)
    straddle = np.array([
        bs_price(S_path[t], K, max(T0 - t * dt, 1e-9), r, iv, "C")
        + bs_price(S_path[t], K, max(T0 - t * dt, 1e-9), r, iv, "P")
        for t in range(n)])
    delta_str = np.array([
        bs_delta(S_path[t], K, max(T0 - t * dt, 1e-9), r, iv, "C")
        + bs_delta(S_path[t], K, max(T0 - t * dt, 1e-9), r, iv, "P")
        for t in range(n)])
    hedge_units = np.zeros(n)        # units of underlying held (negative = short)
    hedge_cash  = np.zeros(n)        # cumulative cash from hedge trades
    cur = 0.0
    for t in range(n):
        if t % rehedge_every == 0:
            target = -delta_str[t]                 # offset the straddle's delta
            trade = target - cur                   # buy(+)/sell(-) this many units
            hedge_cash[t] = (hedge_cash[t-1] if t else 0.0) - trade * S_path[t]
            cur = target
        else:
            hedge_cash[t] = hedge_cash[t-1]
        hedge_units[t] = cur
    option_pnl = straddle - straddle[0]
    hedge_book = hedge_cash + hedge_units * S_path   # total hedge book MTM
    hedge_pnl  = hedge_book - hedge_book[0]          # P&L relative to initial book value
    total = option_pnl + hedge_pnl
    return pd.DataFrame({"S": S_path, "straddle": straddle, "delta": delta_str,
                         "option_pnl": option_pnl, "hedge_pnl": hedge_pnl,
                         "total_pnl": total})

rng = np.random.default_rng(35)
n_days = 60
dt = 1 / 365
iv_paid = 0.50                  # we bought the straddle at 50% implied vol
S0, K = 100.0, 100.0
r = 0.0

# Build three paths from the SAME shocks, scaled to realise 30%, 50% and 80% vol.
z = rng.normal(0, 1, n_days)
def make_path(real_vol):
    rets = real_vol * np.sqrt(dt) * z          # same z, different amplitude
    return S0 * np.exp(np.cumsum(np.r_[0.0, rets[:-1]]))
paths = {rv: make_path(rv) for rv in (0.30, 0.50, 0.80)}
sims  = {rv: simulate_gamma_scalp(p, K, n_days * dt, r, iv_paid, dt) for rv, p in paths.items()}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
colours = {0.30: PALETTE["red"], 0.50: PALETTE["grey"], 0.80: PALETTE["green"]}
for rv, sim in sims.items():
    axes[0].plot(sim["S"].values, color=colours[rv], linewidth=1.1,
                 label=f"realised {rv:.0%}")
panel(axes[0], "Three price paths, same shocks, different amplitude")
axes[0].set_xlabel("Day"); axes[0].set_ylabel("Price"); axes[0].legend()
for rv, sim in sims.items():
    axes[1].plot(sim["total_pnl"].values, color=colours[rv], linewidth=1.4,
                 label=f"realised {rv:.0%}, final P&L {sim['total_pnl'].iloc[-1]:+.1f}")
axes[1].axhline(0, color=PALETTE["ink"], linewidth=0.8)
panel(axes[1], "Delta-hedged straddle P&L (bought at 50% IV)")
axes[1].set_xlabel("Day"); axes[1].set_ylabel("Cumulative P&L"); axes[1].legend()
gtitle(fig, "Gamma scalping: realised vs implied (synthetic data, illustrative)")
save(fig, "35_gamma_synthetic.png"); plt.show()

for rv, sim in sims.items():
    print(f"realised vol {rv:.0%} vs implied 50%: final delta-hedged P&L = "
          f"{sim['total_pnl'].iloc[-1]:+.2f}")

# %% [markdown]
# The 80% path ends clearly positive; the 30% path ends clearly negative; the 50% path, which
# realises exactly what we paid, lands near zero, drifting only from discretisation and the
# path's own luck. The sign of the final P&L is set almost entirely by whether realised
# volatility beat the 50% we paid, *not* by the direction the price ended up going. That is the
# whole point: a delta-hedged option is a clean bet on the *size* of moves, with direction
# hedged away.
#
# **Why the hedge frequency matters (and a leakage warning).** We re-hedged once a day, using
# the delta computed *from the price we could actually observe that day*. This is the
# point-in-time discipline of Module 19 applied to a derivatives book: the hedge at day `t` may
# use only information available at day `t`. A common backtest lie is to hedge using the
# *closing* delta against the *same* day's close while booking the move as if you had traded
# earlier; that quietly grants foresight. We avoid it by rehedging at the observed price and
# only then letting the next shock arrive.
#
# Hedging more often captures the gamma rent more completely but pays more transaction cost.
# Hedging less often leaves "hedging error" (a noisier P&L) on the table. The demo below holds
# the path fixed and varies only the rehedge interval, so you can see the bias-variance
# trade-off of hedge frequency with nothing else changing.

# %%
# --- SYNTHETIC: hedge frequency is a bias-variance dial (illustrative) --------
rng = np.random.default_rng(7)
n_hi = 60 * 6                       # six intraday steps per day for 60 days
dt_hi = (1 / 365) / 6
real_vol = 0.70
z_hi = rng.normal(0, 1, n_hi)
path_hi = S0 * np.exp(np.cumsum(np.r_[0.0, real_vol * np.sqrt(dt_hi) * z_hi[:-1]]))

freqs = {"every step (6x/day)": 1, "daily": 6, "every 3 days": 18}
fig, ax = plt.subplots(figsize=(9.5, 4.6))
for lbl, k in freqs.items():
    sim = simulate_gamma_scalp(path_hi, K, n_hi * dt_hi, r, iv_paid, dt_hi, rehedge_every=k)
    ax.plot(sim["total_pnl"].values, linewidth=1.3,
            label=f"{lbl}: final {sim['total_pnl'].iloc[-1]:+.1f}")
ax.axhline(0, color=PALETTE["ink"], linewidth=0.8)
titled(ax, "Same 70%-vol path, three rehedge frequencies",
       "More frequent hedging tracks the theoretical gamma P&L more tightly (less hedging-error noise).")
ax.set_xlabel("Intraday step"); ax.set_ylabel("Cumulative P&L"); ax.legend()
save(fig, "35_gamma_hedge_freq.png"); plt.show()

# %% [markdown]
# All three lines end positive because realised vol (70%) beat the implied paid (50%) on every
# schedule. The infrequently hedged line is visibly *noisier*: it lets the position drift
# directional between hedges, so its P&L picks up extra path-dependent wobble. The
# continuous-hedging limit is the smooth theoretical curve; real desks hedge discretely and
# accept that wobble as the cost of finite transaction costs. The expectation is the same; the
# variance is not.
#
# > **What to look for.** A delta-hedged long-option P&L should track the *sign of (realised
# > vol minus implied vol)*, not the direction of the underlying. If your backtest shows P&L
# > correlated with the underlying's return, your hedge is broken or leaking. Hedging error
# > shrinks as you hedge more often (toward the continuous limit) and grows with transaction
# > costs. The realistic sweet spot is "often enough that hedging-error variance is small
# > relative to the gamma edge, rarely enough that costs do not eat it".
#
# ### Real data: a BTC straddle delta-hedged against Binance klines
#
# Now the real trade. We take an at-the-money BTC straddle from the committed Deribit snapshot,
# read off the implied vol the market charged, then delta-rehedge it daily against real Binance
# BTC closes over the option's life. The realised-vs-implied bet plays out in actual cash.

# %%
# --- Load the Deribit BTC option chain (committed fixture; live re-fetch optional) ---
DATA_MODE = "sample"      # "sample" = committed fixture (offline-safe); "live" = re-fetch

def load_deribit_chain():
    if DATA_MODE == "live":
        try:
            r_api = requests.get(
                "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
                "?currency=BTC&kind=option", timeout=15)
            raw = r_api.json()["result"]
            today_d = datetime.now(tz=timezone.utc).date()
            recs = []
            for d in raw:
                p = d["instrument_name"].split("-")
                if len(p) != 4:
                    continue
                try:
                    exp = datetime.strptime(p[1], "%d%b%y").date()
                except Exception:
                    continue
                recs.append(dict(instrument=d["instrument_name"], expiry=p[1],
                                 expiry_date=str(exp), dte=(exp - today_d).days,
                                 strike=float(p[2]), option_type=p[3],
                                 mark_price=float(d.get("mark_price") or 0),
                                 mark_iv=float(d.get("mark_iv") or 0),
                                 open_interest=float(d.get("open_interest") or 0),
                                 underlying_price=float(d.get("underlying_price") or 0)))
            return pd.DataFrame(recs)
        except Exception as e:
            print(f"Live fetch failed ({e}); falling back to committed fixture.")
    return pd.read_parquet(DATA / "06_deribit_chain_snapshot.parquet")

chain = load_deribit_chain()
chain = chain[(chain["mark_iv"] > 0) & (chain["dte"] >= 0)].copy()
chain["T_yr"] = chain["dte"] / 365.0
spot = float(chain["underlying_price"].median())
print(f"Deribit snapshot spot: ${spot:,.0f}")
print("Expiries (days to expiry):")
print(chain.groupby("expiry")["dte"].first().sort_values().to_string())

# %%
# --- Pick a liquid ~1-month expiry and the strike nearest spot ----------------
# We want a horizon long enough to scalp over but short enough that the fixture's history
# covers it. Choose the expiry with DTE closest to 30, then the ATM strike.
target_dte = 30
exp_choice = (chain.groupby("expiry")["dte"].first()
              .sub(target_dte).abs().idxmin())
exp_rows = chain[chain["expiry"] == exp_choice]
dte = int(exp_rows["dte"].iloc[0])
K_atm = float(exp_rows.iloc[(exp_rows["strike"] - spot).abs().argmin()]["strike"])
atm = exp_rows[exp_rows["strike"] == K_atm]
iv_call = float(atm[atm["option_type"] == "C"]["mark_iv"].iloc[0]) / 100
iv_put  = float(atm[atm["option_type"] == "P"]["mark_iv"].iloc[0]) / 100
iv_atm  = 0.5 * (iv_call + iv_put)
print(f"Chosen expiry {exp_choice}: {dte} days to expiry")
print(f"ATM strike {K_atm:,.0f}; call IV {iv_call:.1%}, put IV {iv_put:.1%}, "
      f"mid {iv_atm:.1%}")

# %% [markdown]
# **A note on the simulation, point-in-time.** The Deribit snapshot is dated; its options
# expire on a fixed calendar date. To delta-hedge "the straddle's life" we need spot prices
# over a window of `dte` days. We anchor the hedge window to the most recent `dte` days of real
# BTC closes in the cached series, treat the first close as the entry spot, and re-strike the
# straddle to that entry spot so it starts at the money. This keeps the option's *implied vol*
# (the price we paid) real, while the *realised* path is real BTC. We are not claiming this is
# the exact path that traded against this exact option; we are demonstrating the mechanics on
# genuine BTC volatility. Every number the cell prints is computed from the data, not assumed.

# %%
# --- Real BTC closes for the hedge window (cached Binance klines) -------------
def load_btc_daily():
    try:
        df = get_klines("BTCUSDT", interval="1d", start="2021-01-01")
        if len(df) > 200:
            return df
    except Exception as e:
        print(f"Binance fetch failed ({e}); using committed fixture.")
    return pd.read_parquet(DATA / "12_btcusdt_1d_fixture.parquet")

btc = load_btc_daily()
window = btc["close"].iloc[-(dte + 1):].copy()          # last dte+1 closes
S_btc = window.values.astype(float)
S_entry = float(S_btc[0])
K_btc = S_entry                                          # re-strike ATM at entry
r_btc = 0.0
sim_btc = simulate_gamma_scalp(S_btc, K_btc, dte / 365, r_btc, iv_atm, 1 / 365)

# Realised vol over the window (close-to-close, annualised)
log_ret = np.diff(np.log(S_btc))
realised_vol = float(np.std(log_ret, ddof=1) * np.sqrt(365))
print(f"Hedge window: {window.index[0].date()} -> {window.index[-1].date()}")
print(f"Entry spot (re-struck ATM): ${S_entry:,.0f}")
print(f"Implied vol paid: {iv_atm:.1%}   Realised vol over window: {realised_vol:.1%}")
print(f"Final delta-hedged P&L: {sim_btc['total_pnl'].iloc[-1]:+,.2f} USD per straddle")

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True, layout="constrained")
axes[0].plot(window.index, sim_btc["S"].values, color=PALETTE["blue"], linewidth=1.3)
axes[0].axhline(K_btc, color=PALETTE["grey"], linestyle="--", linewidth=1, label="strike")
panel(axes[0], f"BTC over the straddle's {dte}-day life")
axes[0].set_ylabel("BTC (USD)"); axes[0].legend()
axes[1].plot(window.index, sim_btc["option_pnl"].values, color=PALETTE["amber"],
             linewidth=1.3, label="long straddle MTM (theta bleed)")
axes[1].plot(window.index, sim_btc["hedge_pnl"].values, color=PALETTE["teal"],
             linewidth=1.3, label="delta-hedge cash (gamma rent)")
axes[1].plot(window.index, sim_btc["total_pnl"].values, color=PALETTE["ink"],
             linewidth=1.8, label="total delta-hedged P&L")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.8)
panel(axes[1], "P&L decomposition: gamma rent vs theta bleed")
axes[1].set_ylabel("USD per straddle"); axes[1].legend()
gtitle(fig, "Gamma scalping a real BTC straddle (Deribit IV, Binance realised)")
save(fig, "35_gamma_btc.png"); plt.show()

# %% [markdown]
# The orange line (the raw long-straddle value) decays as expiry approaches -- the theta
# bleed. The teal line (cumulative hedge cash) climbs each time a move lets us sell-high,
# buy-low -- the gamma rent. The black total is the net.
#
# **On interpreting the result.** Whether the total P&L ends positive or negative depends on
# two separate comparisons: (1) did realised vol over the hedge window beat the implied vol we
# paid, and (2) did we enter the straddle at a spot that matched the hedge-window entry? In
# this demonstration those two things *can decouple*. The Deribit snapshot and the BTC Binance
# history may come from materially different calendar dates, so the implied vol we paid was
# quoted at one spot level while the hedge window begins at another. This is a known limitation
# of any "committed fixture" demonstration: the option chain and the price path are not
# perfectly contemporaneous. Read the numbers as "this is what the gamma-scalping mechanics
# produce on genuine BTC volatility at this IV", not as a backtest of a specific trade. The
# sign of the P&L tells you which of implied or realised volatility was higher *on this
# particular window pair*, accounting for any spot gap between them.
#
# Crypto-specifically: BTC's implied vol carries a persistent premium over realised (the
# variance risk premium of Module 6 and section 35.4), so the *typical* gamma-scalp buyer of
# BTC vol fights a headwind, paying for insurance that on average does not pay for itself. The
# edge, when it exists, is in *timing*: buying gamma cheap before a regime of large moves,
# which is hard, or systematically *selling* it and being short the umbrella, which earns the
# premium but wears the tail risk of a storm.
#
# ### Cross-asset: the same trade on an equity index
#
# Gamma scalping is asset-agnostic. To show what changes, we run the identical machinery on SPY
# (the S&P 500 ETF). We have no free clean SPY option chain offline, so we read SPY's implied
# vol from VIX (the market's 30-day implied vol for the S&P 500, a free FRED series) and its
# realised vol from SPY prices. The mechanics are identical; only the numbers differ.

# %%
# --- Cross-asset: SPY realised vol vs VIX implied (yfinance/Stooq + FRED) ------
def load_equity_vol():
    """Return (spy_close: Series, vix_close: Series) aligned on date.
    Tries yfinance, then Stooq, then FRED for VIX, then a labelled synthetic fallback."""
    spy = vix = None
    try:
        import yfinance as yf
        spy = yf.download("SPY", start="2018-01-01", progress=False, auto_adjust=True)["Close"]
        if isinstance(spy, pd.DataFrame):
            spy = spy.iloc[:, 0]
        vix = yf.download("^VIX", start="2018-01-01", progress=False, auto_adjust=True)["Close"]
        if isinstance(vix, pd.DataFrame):
            vix = vix.iloc[:, 0]
    except Exception:
        pass
    if spy is None or len(spy) < 200:
        try:
            import pandas_datareader.data as web
            spy = web.DataReader("SPY", "stooq").sort_index()["Close"]
            vix = web.DataReader("VIXCLS", "fred")["VIXCLS"].dropna()
        except Exception:
            pass
    if spy is None or len(spy) < 200 or vix is None or len(vix) < 200:
        # Labelled synthetic fallback so the notebook always executes.
        print("Equity data unavailable; using SYNTHETIC illustrative SPY/VIX.")
        idx = pd.bdate_range("2018-01-01", periods=1800)
        rngq = np.random.default_rng(99)
        vlvl = 0.16 + 0.06 * np.abs(np.cumsum(rngq.normal(0, 0.05, len(idx)))) % 0.4
        rets = rngq.normal(0, 1, len(idx)) * vlvl / np.sqrt(252)
        spy = pd.Series(300 * np.exp(np.cumsum(rets)), index=idx, name="Close")
        vix = pd.Series((vlvl + 0.03) * 100, index=idx, name="VIX")  # implied > realised
        return spy, vix, True
    spy.index = pd.to_datetime(spy.index); vix.index = pd.to_datetime(vix.index)
    common = spy.index.intersection(vix.index)
    return spy.loc[common], vix.loc[common], False

spy, vix, eq_synth = load_equity_vol()
spy_ret = np.log(spy).diff().dropna()
spy_rv20 = spy_ret.rolling(20).std() * np.sqrt(252) * 100      # 20-day realised, vol points
spy_rv20 = spy_rv20.dropna()
comp = pd.DataFrame({"realised_20d": spy_rv20, "vix_implied": vix}).dropna()
spy_vrp = (comp["vix_implied"] - comp["realised_20d"]).mean()
print(f"SPY rows: {len(comp)}  ({'SYNTHETIC' if eq_synth else 'real'})")
print(f"Mean VIX implied vol: {comp['vix_implied'].mean():.1f}  |  "
      f"mean SPY 20d realised: {comp['realised_20d'].mean():.1f}  vol points")
print(f"Mean implied-minus-realised gap (the gamma-seller's edge): {spy_vrp:+.1f} vol points")

fig, ax = plt.subplots(figsize=(10, 4.4))
ax.plot(comp.index, comp["vix_implied"], color=PALETTE["red"], linewidth=1.0,
        label="VIX (30d implied vol)")
ax.plot(comp.index, comp["realised_20d"], color=PALETTE["blue"], linewidth=1.0,
        label="SPY 20d realised vol")
ax.fill_between(comp.index, comp["realised_20d"], comp["vix_implied"],
                where=comp["vix_implied"] >= comp["realised_20d"],
                color=PALETTE["green"], alpha=0.15, label="implied > realised (premium)")
titled(ax, "SPY: implied volatility usually sits above realised",
       f"Mean gap {spy_vrp:+.1f} vol points. A gamma buyer pays this gap; a gamma seller collects it.")
ax.set_ylabel("Annualised vol (points)"); ax.legend(ncol=2)
save(fig, "35_gamma_spy_vrp.png"); plt.show()

# %% [markdown]
# Every liquid options market shows the same structural feature: implied vol trades above
# realised on average, because sellers of options demand compensation for bearing crash risk.
# The gamma scalper's umbrella is, on average, overpriced. What differs across assets is the
# *size* and *stability* of that gap and the *jumpiness* of realised vol. Equity indices have a
# fat, persistent premium and a strong leverage effect (vol spikes when price falls). Crypto
# has an even larger premium in calm times but far more violent realised-vol bursts, so a
# crypto gamma buyer is wrong more often but occasionally very right. The cross-asset lesson:
# gamma scalping is the *same trade* everywhere; the edge is in correctly forecasting when
# realised will outrun the implied you are charged, and that forecast is asset-specific.
#
# > **Key takeaway.** A delta-hedged long option is a clean long-realised-vol /
# > short-implied-vol position: it profits when realised beats implied, regardless of
# > direction. Gamma (the rent) and theta (the bleed) are inseparable. Because implied usually
# > exceeds realised (the variance risk premium), the passive gamma *buyer* faces a headwind
# > and the passive *seller* earns a premium in exchange for tail risk.

# %% [markdown]
# ## 35.2 The SVI volatility surface
#
# A live Deribit chain has one implied vol per strike per expiry: hundreds of noisy points. To
# price or hedge anything *between* those points you need a smooth curve, and the curve must be
# arbitrage-free, so you cannot draw just any smooth line through the dots. Quotes are wide,
# stale and gappy, yet you constantly need the volatility between quoted strikes. The art is
# fitting a curve that is both smooth *and* respects the no-arbitrage constraints: a vol surface
# cannot imply negative probabilities or free money. **SVI** (Stochastic Volatility Inspired)
# is the industry-standard functional form for exactly this.
#
# **Why this functional form?** Real smiles have two wings that broaden roughly linearly in
# log-moneyness far from the money, joined by a smooth rounded body near ATM. A hyperbola in
# $k = \ln(K/F)$ matches this shape with only five parameters and two linear inequalities for
# no-arbitrage. Gatheral's insight was that this is the minimal form capable of fitting a
# realistic smile without violating probability constraints.
#
# **What SVI actually is.** Gatheral's raw SVI describes the *total implied variance*
# $w(k) = \sigma_{BS}^2 \cdot T$ (Black-Scholes implied variance multiplied by time) as a
# function of **log-moneyness** $k = \ln(K/F)$ (the log of strike over forward price) for a
# *single* expiry slice:
#
# $$
# w(k) = a + b\!\left[\rho\,(k - m) + \sqrt{(k-m)^2 + s^2}\right]
# $$
#
# where every symbol has a clean economic meaning:
# - $w(k)$ is the **total implied variance** at log-moneyness $k$; divide by $T$ and take the
#   square root to recover the familiar annualised implied vol $\sigma_{BS}$
# - $k = \ln(K/F)$ is **log-moneyness**: zero is at-the-money ($K = F$), negative is
#   out-of-the-money put territory, positive is out-of-the-money call territory
# - $a \geq 0$ sets the **overall level** of implied variance (lifts or lowers the whole slice)
# - $b \geq 0$ controls the **slope** of the two wings (steeper $b$ means a sharper smile)
# - $\rho \in (-1,1)$ is the **tilt** or skew parameter: $\rho < 0$ means puts are richer than
#   calls (the equity convention), $\rho > 0$ means calls are richer
# - $m$ shifts the **minimum** of the smile left or right along the $k$ axis
# - $s > 0$ controls the **curvature** at the minimum: smaller $s$ gives a sharper V-shape,
#   larger $s$ gives a gentle round bottom
#
# It is a hyperbola in $k$: linear wings with slope $b(1 \pm \rho)$, a smooth rounded minimum.
# This shape matches what real smiles look like remarkably well with only five numbers per
# expiry.
#
# **No-arbitrage, stated plainly.** Two things must hold or you have printed free money.
# *Butterfly arbitrage* (within one expiry): the implied risk-neutral density must be
# non-negative everywhere, which is a curvature condition on `w(k)`. *Calendar arbitrage*
# (across expiries): total variance must not decrease as you extend the expiry at fixed
# log-moneyness -- longer-dated options cannot price less total uncertainty than shorter-dated
# ones. We check both after fitting.
#
# First, synthetic: we *generate* a smile from known SVI parameters, add noise to mimic quote
# scatter, and confirm the fit recovers the truth.

# %%
# --- SVI core functions -------------------------------------------------------
def svi_total_var(k, a, b, rho, m, s):
    """Raw SVI total implied variance w(k) = sigma^2 * T."""
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s ** 2))

def svi_iv(k, T, params):
    """Implied vol from an SVI slice: sqrt(w / T)."""
    w = svi_total_var(k, *params)
    return np.sqrt(np.maximum(w, 1e-12) / T)

def fit_svi_slice(k, w, weights=None):
    """Least-squares fit of raw SVI to (log-moneyness, total-variance) points.
    Bounds keep b>=0 and |rho|<1 and s>0, which rules out the grossest arbitrage."""
    if weights is None:
        weights = np.ones_like(k)
    w_floor = max(np.min(w) * 0.5, 1e-6)

    def resid(p):
        a, b, rho, m, s = p
        return np.sqrt(weights) * (svi_total_var(k, a, b, rho, m, s) - w)

    a0 = max(np.min(w), 1e-4); b0 = 0.1; rho0 = -0.3
    m0 = float(k[np.argmin(w)]); s0 = 0.1
    lb = [1e-8, 1e-8, -0.999, -1.0, 1e-4]
    ub = [w_floor + np.max(w), 5.0, 0.999, 1.0, 2.0]
    p0 = np.clip([a0, b0, rho0, m0, s0], lb, ub)
    res = least_squares(resid, p0, bounds=(lb, ub), max_nfev=20000)
    return res.x

# --- SYNTHETIC: recover known SVI parameters from noisy quotes (illustrative) -
true_params = (0.025, 0.09, -0.45, 0.02, 0.12)   # a, b, rho, m, s
T_syn = 0.10
k_grid = np.linspace(-0.6, 0.6, 41)
w_true = svi_total_var(k_grid, *true_params)
rng = np.random.default_rng(202)
w_noisy = w_true * (1 + rng.normal(0, 0.04, len(k_grid)))     # 4% multiplicative noise
fit_params = fit_svi_slice(k_grid, w_noisy)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
axes[0].scatter(k_grid, np.sqrt(w_noisy / T_syn), s=18, color=PALETTE["grey"],
                label="noisy quotes")
axes[0].plot(k_grid, np.sqrt(w_true / T_syn), color=PALETTE["blue"], linewidth=1.6,
             label="true smile")
axes[0].plot(k_grid, svi_iv(k_grid, T_syn, fit_params), color=PALETTE["red"],
             linewidth=1.4, linestyle="--", label="SVI fit")
panel(axes[0], "Implied vol smile: fit recovers truth")
axes[0].set_xlabel("log-moneyness k = ln(K/F)"); axes[0].set_ylabel("implied vol")
axes[0].legend()
labels = ["a", "b", "rho", "m", "s"]
x = np.arange(len(labels))
axes[1].bar(x - 0.2, true_params, 0.4, color=PALETTE["blue"], label="true")
axes[1].bar(x + 0.2, fit_params, 0.4, color=PALETTE["red"], label="fitted")
axes[1].set_xticks(x, labels); panel(axes[1], "SVI parameters: true vs fitted")
axes[1].legend()
gtitle(fig, "SVI calibration on synthetic data (illustrative)")
save(fig, "35_svi_synthetic.png"); plt.show()

print("param   true     fitted")
for lbl, t, f in zip(labels, true_params, fit_params):
    print(f"{lbl:>4}  {t:8.4f}  {f:8.4f}")

# %% [markdown]
# The dashed fit lies almost on top of the true smile, and rho is correctly negative (a
# downward skew). The fitted parameters are close to the ones we hid in the data, though the
# match will not be exact: quotes are noisy and SVI parameters trade off against each other --
# several combinations produce nearly the same curve, a mild identifiability issue. The *shape*
# is recovered cleanly. This is the reassurance we want before trusting the fit on real,
# messier data: when the truth is an SVI smile, the calibrator finds it.
#
# ### SVI parameter sensitivity: what each dial actually does to the smile
#
# Before fitting real data it is worth *seeing* what each of the five SVI parameters does when
# you turn it, holding the others fixed. This is the fastest way to build calibration
# intuition: when you see a real smile, you immediately know which parameters to push.

# %%
# --- SVI parameter sensitivity (concept-building chart, illustrative) ----------
# Base parameters: moderate skew, gentle smile.
base = dict(a=0.04, b=0.10, rho=-0.3, m=0.0, s=0.15)
k_scan = np.linspace(-0.6, 0.6, 120)
T_scan = 0.25    # 3-month slice, for converting w to IV

# For each parameter we vary one at a time; the others stay at base.
param_sweeps = {
    "a (level)":   ("a",   [0.01, 0.04, 0.10],         PALETTE["blue"]),
    "b (slope)":   ("b",   [0.04, 0.10, 0.20],         PALETTE["red"]),
    "rho (skew)":  ("rho", [-0.7, -0.3,  0.3],         PALETTE["amber"]),
    "m (shift)":   ("m",   [-0.15, 0.0,  0.15],        PALETTE["teal"]),
    "s (curvature)": ("s", [0.05,  0.15, 0.40],        PALETTE["green"]),
}
fig, axes = plt.subplots(1, 5, figsize=(14, 4.0), layout="constrained")
for ax, (label, (pname, vals, col)) in zip(axes, param_sweeps.items()):
    alphas = [0.50, 1.00, 0.50]
    lws    = [1.2,  1.8,  1.2]
    for val, alpha, lw in zip(vals, alphas, lws):
        p = {**base, pname: val}
        w = svi_total_var(k_scan, p["a"], p["b"], p["rho"], p["m"], p["s"])
        iv = np.sqrt(np.maximum(w, 1e-12) / T_scan) * 100
        ax.plot(k_scan, iv, color=col, linewidth=lw, alpha=alpha,
                label=f"{pname}={val}")
    panel(ax, label)
    ax.set_xlabel("log-moneyness k")
    ax.set_ylabel("implied vol (pts)" if ax is axes[0] else "")
    ax.legend(fontsize=7)
gtitle(fig, "SVI parameter sensitivity: one dial at a time (illustrative, T=3m)")
save(fig, "35_svi_param_sensitivity.png"); plt.show()

# %% [markdown]
# - **$a$ (level)**: all three curves have the same shape; only the floor rises, like pulling
#   the whole smile up without changing its form.
# - **$b$ (slope)**: larger $b$ widens the smile, steepening both wings symmetrically.
# - **$\rho$ (skew)**: the most important dial in practice. Negative $\rho$ tilts the smile
#   left (puts richer than calls); positive tilts it right. This is the knob that sets the risk
#   reversal.
# - **$m$ (shift)**: slides the whole smile left or right along the log-moneyness axis without
#   changing its shape; it moves the minimum away from ATM.
# - **$s$ (curvature)**: smaller $s$ sharpens the bottom of the smile into a V; larger $s$
#   rounds it into a U. This is the knob that sets the butterfly.
#
# When you see a real smile that looks skewed but not curved, reach first for $\rho$. When the
# wings look too fat relative to the body, raise $b$ and $s$ together. When the fit misses the
# ATM level, $a$ is the first adjuster.
#
# ### Real data: fit SVI to the Deribit BTC chain, expiry by expiry
#
# We now fit one SVI slice per expiry to the real Deribit chain. We use out-of-the-money options
# only (calls above the forward, puts below), because OTM quotes are the liquid,
# information-rich ones and avoid the deep-in-the-money strikes where the mark is mostly
# intrinsic value. We weight by a rough liquidity proxy (open interest) so thin strikes do not
# drag the fit.

# %%
# --- Build clean per-expiry slices from the Deribit chain ---------------------
# Forward ~ spot for r=0 short-dated; we use spot as the forward F (Module 6 convention).
F = spot
chain["k"] = np.log(chain["strike"] / F)
chain["w_mkt"] = (chain["mark_iv"] / 100) ** 2 * chain["T_yr"]    # market total variance

# Keep liquid expiries with enough strikes for a stable 5-parameter fit.
exp_counts = chain.groupby("expiry")["strike"].nunique()
good_exps = (chain.groupby("expiry")["dte"].first()
             .loc[exp_counts[exp_counts >= 8].index])
good_exps = good_exps[(good_exps >= 2) & (good_exps <= 320)].sort_values()
sel_exps = list(good_exps.index)
print(f"Fitting SVI to {len(sel_exps)} expiries: "
      f"{', '.join(f'{e}({d}d)' for e, d in good_exps.items())}")

svi_fits = {}
for exp in sel_exps:
    sl = chain[chain["expiry"] == exp].copy()
    # OTM filter: calls with k>0, puts with k<0, drop near-zero-OI noise
    otm = sl[((sl["option_type"] == "C") & (sl["k"] >= -0.02)) |
             ((sl["option_type"] == "P") & (sl["k"] <= 0.02))]
    otm = otm[(otm["w_mkt"] > 0) & (otm["k"].between(-0.9, 0.9))]
    otm = otm.sort_values("k").drop_duplicates("k")
    if len(otm) < 6:
        continue
    wts = np.sqrt(otm["open_interest"].values + 1.0)
    params = fit_svi_slice(otm["k"].values, otm["w_mkt"].values, wts)
    svi_fits[exp] = dict(T=float(otm["T_yr"].iloc[0]), dte=int(otm["dte"].iloc[0]),
                         params=params, k=otm["k"].values, w=otm["w_mkt"].values,
                         iv=otm["mark_iv"].values / 100)
print(f"Successfully fitted {len(svi_fits)} slices.")

# %%
# --- Plot the fitted slices ---------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5.2))
cmap = plt.cm.viridis(np.linspace(0, 0.9, len(svi_fits)))
for c, (exp, f) in zip(cmap, sorted(svi_fits.items(), key=lambda kv: kv[1]["dte"])):
    ax.scatter(f["k"], f["iv"], s=14, color=c, alpha=0.5)
    kk = np.linspace(f["k"].min(), f["k"].max(), 100)
    ax.plot(kk, svi_iv(kk, f["T"], f["params"]), color=c, linewidth=1.5,
            label=f"{exp} ({f['dte']}d)")
titled(ax, "SVI smiles fitted to the BTC chain, one slice per expiry",
       "Dots = OTM Deribit quotes; lines = SVI fits. Note the downward skew and how the smile flattens with maturity.")
ax.set_xlabel("log-moneyness k = ln(K/F)"); ax.set_ylabel("implied vol")
ax.legend(ncol=2, fontsize=8)
save(fig, "35_svi_slices.png"); plt.show()

# %% [markdown]
# Each colour is one expiry. Short-dated smiles are steep and curved (a sharp, deep U);
# long-dated ones are flatter and shallower. That *term structure of skew* is a real feature:
# near-dated options price imminent jump risk, so their smile is pronounced, while far-dated
# options average over many possible regimes and look smoother. For BTC the smile is roughly
# symmetric to mildly put-skewed, unlike equities where it is strongly put-skewed (the
# crash-insurance bid). The SVI lines should thread the OTM dots without wild oscillation; if a
# line whips up at one wing, that slice had a thin or stale quote dragging it -- exactly why we
# weighted by open interest.
#
# ### Reading the surface: risk reversal and butterfly
#
# Two numbers summarise a smile for trading. The **25-delta risk reversal (RR)** is the IV of
# the 25-delta call minus the IV of the 25-delta put: it measures *skew*, how much more the
# market pays for upside than downside protection. A negative RR (puts richer) is the equity
# default; crypto often runs closer to flat or positive. The **25-delta butterfly (BF)** is the
# average of the 25-delta call and put IV minus the ATM IV: it measures *convexity*, how much
# the wings are bid relative to the body, a gauge of how much fat tail the market is pricing.
# We extract both from each fitted SVI slice.

# %%
# --- 25-delta risk reversal and butterfly from each SVI slice -----------------
def k_for_delta(target_delta, T, params, opt, F):
    """Find log-moneyness k whose BS delta (using the SVI IV at that k) equals target."""
    def f(k):
        K = F * np.exp(k)
        sig = svi_iv(np.array([k]), T, params)[0]
        d = bs_delta(F, K, T, 0.0, sig, opt)
        return d - (target_delta if opt == "C" else -target_delta)
    try:
        if opt == "C":
            return brentq(f, 1e-4, 1.2)
        return brentq(f, -1.2, -1e-4)
    except Exception:
        return np.nan

rows = []
for exp, fobj in sorted(svi_fits.items(), key=lambda kv: kv[1]["dte"]):
    T, p = fobj["T"], fobj["params"]
    k_c25 = k_for_delta(0.25, T, p, "C", F)
    k_p25 = k_for_delta(0.25, T, p, "P", F)
    iv_c25 = svi_iv(np.array([k_c25]), T, p)[0] if np.isfinite(k_c25) else np.nan
    iv_p25 = svi_iv(np.array([k_p25]), T, p)[0] if np.isfinite(k_p25) else np.nan
    iv_atm = svi_iv(np.array([0.0]), T, p)[0]
    rows.append(dict(expiry=exp, dte=fobj["dte"], atm_iv=iv_atm,
                     rr_25=(iv_c25 - iv_p25), bf_25=(0.5 * (iv_c25 + iv_p25) - iv_atm)))
surf = pd.DataFrame(rows)
print(surf.assign(atm_iv=lambda d: (d["atm_iv"] * 100).round(1),
                  rr_25=lambda d: (d["rr_25"] * 100).round(2),
                  bf_25=lambda d: (d["bf_25"] * 100).round(2)).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
axes[0].plot(surf["dte"], surf["atm_iv"] * 100, "o-", color=PALETTE["blue"])
panel(axes[0], "ATM implied vol term structure")
axes[0].set_xlabel("days to expiry"); axes[0].set_ylabel("vol points")
axes[1].plot(surf["dte"], surf["rr_25"] * 100, "o-", color=PALETTE["amber"])
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[1], "25-delta risk reversal (skew)")
axes[1].set_xlabel("days to expiry"); axes[1].set_ylabel("call IV - put IV, points")
axes[2].plot(surf["dte"], surf["bf_25"] * 100, "o-", color=PALETTE["teal"])
panel(axes[2], "25-delta butterfly (convexity)")
axes[2].set_xlabel("days to expiry"); axes[2].set_ylabel("wing - body, points")
gtitle(fig, "Reading the BTC surface: level, skew, convexity (Deribit, real data)")
save(fig, "35_svi_rr_bf.png"); plt.show()

# %% [markdown]
# An upward-sloping ATM term structure means the market fears later storms more than today;
# inverted means stress now. The risk-reversal sign tells you the directional fear: in crypto
# it swings with sentiment, positive (calls bid) in euphoric phases, negative (puts bid) in
# fear. The butterfly tells you how much tail the market is pricing; it tends to *rise* into
# events and *fall* in quiet regimes. Read against the actual printed numbers, these three
# series are how a vol trader compresses a 900-row chain into a daily dashboard.
#
# ### The full 3D surface and the no-arbitrage checks
#
# Stitching the per-expiry slices together gives the surface. We render it, then run the two
# arbitrage tests: butterfly (density non-negativity within each slice) and calendar (total
# variance monotone in maturity at fixed log-moneyness).

# %%
# --- Build a dense surface grid from the fitted slices ------------------------
slices_sorted = sorted(svi_fits.items(), key=lambda kv: kv[1]["dte"])
k_axis = np.linspace(-0.5, 0.5, 60)
T_axis = np.array([f["T"] for _, f in slices_sorted])
dte_axis = np.array([f["dte"] for _, f in slices_sorted])
IVsurf = np.array([svi_iv(k_axis, f["T"], f["params"]) for _, f in slices_sorted]) * 100
Wsurf  = np.array([svi_total_var(k_axis, *f["params"]) for _, f in slices_sorted])

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection="3d")
KK, DD = np.meshgrid(k_axis, dte_axis)
surf_plot = ax.plot_surface(KK, DD, IVsurf, cmap="viridis", linewidth=0,
                            antialiased=True, alpha=0.92)
ax.set_xlabel("log-moneyness k"); ax.set_ylabel("days to expiry")
ax.set_zlabel("implied vol (points)")
ax.view_init(elev=24, azim=-128)
ax.set_title("BTC implied-volatility surface (SVI-fitted, Deribit real data)",
             loc="left", fontsize=12, fontweight="bold")
fig.colorbar(surf_plot, ax=ax, shrink=0.5, pad=0.1, label="IV (points)")
save(fig, "35_svi_surface_3d.png"); plt.show()

# %%
# --- No-arbitrage diagnostics -------------------------------------------------
# Butterfly: the risk-neutral density g(k) implied by a slice must be >= 0. Gatheral's
# density-positivity function (a known closed form in w, w', w''); negative => butterfly
# arbitrage. We evaluate it numerically per slice.
def gatheral_g(k, params):
    a, b, rho, m, s = params
    w = svi_total_var(k, *params)
    dk = 1e-4
    wp = (svi_total_var(k + dk, *params) - svi_total_var(k - dk, *params)) / (2 * dk)
    wpp = (svi_total_var(k + dk, *params) - 2 * w + svi_total_var(k - dk, *params)) / dk ** 2
    term1 = (1 - k * wp / (2 * w)) ** 2
    term2 = -(wp ** 2) / 4 * (1 / w + 0.25)
    return term1 + term2 + wpp / 2

butterfly_ok = {}
for exp, f in slices_sorted:
    g = gatheral_g(k_axis, f["params"])
    butterfly_ok[exp] = bool(np.all(g >= -1e-6))

# Calendar: total variance must be non-decreasing in T at fixed k.
cal_violations = int(np.sum(np.diff(Wsurf, axis=0) < -1e-6))
total_cells = (Wsurf.shape[0] - 1) * Wsurf.shape[1]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
for (exp, f), c in zip(slices_sorted, plt.cm.viridis(np.linspace(0, 0.9, len(slices_sorted)))):
    axes[0].plot(k_axis, gatheral_g(k_axis, f["params"]), color=c, linewidth=1.2,
                 label=f"{exp}")
axes[0].axhline(0, color=PALETTE["red"], linestyle="--", linewidth=1.2)
panel(axes[0], "Butterfly: implied density g(k) must stay >= 0")
axes[0].set_xlabel("log-moneyness k"); axes[0].set_ylabel("density factor g(k)")
axes[0].legend(ncol=2, fontsize=7)
for j in range(0, len(k_axis), 8):
    axes[1].plot(dte_axis, Wsurf[:, j], "o-", linewidth=1.0,
                 label=f"k={k_axis[j]:+.2f}")
panel(axes[1], "Calendar: total variance must rise with maturity")
axes[1].set_xlabel("days to expiry"); axes[1].set_ylabel("total variance w")
axes[1].legend(ncol=2, fontsize=7)
gtitle(fig, "No-arbitrage diagnostics on the fitted surface (real data)")
save(fig, "35_svi_arbitrage.png"); plt.show()

n_bf_ok = sum(butterfly_ok.values())
print(f"Butterfly check: {n_bf_ok} of {len(butterfly_ok)} slices arbitrage-free "
      f"(density g(k) >= 0 across the grid).")
print(f"Calendar check: {cal_violations} of {total_cells} adjacent-maturity cells "
      f"show a variance decrease (0 is ideal; small counts are usually wing/edge noise).")

# %% [markdown]
# A surface fit you would actually trade on must pass both checks. Butterfly violations mean
# your fitted smile implies a *negative probability* somewhere, which is nonsense and will hand
# an arbitrageur free money if you quote off it. Calendar violations mean a shorter option
# prices more total uncertainty than a longer one, also free money. Raw SVI fitted
# slice-by-slice does not *guarantee* either condition. The arbitrage-free SVI (SSVI) of
# Gatheral and Jacquier (2014) constrains the parameters across slices so both hold by
# construction, and is what a production desk uses. Our slice-wise fit is the pedagogically
# clearer object: it lets you *see* a violation rather than having it engineered away.
# Crypto-specifically: thin far-wing quotes and stale marks make edge violations common on
# crypto chains, so these checks are not academic -- they are the daily reality of fitting a
# surface to a 24/7 market with uneven liquidity.
#
# > **What to look for -- SVI calibration quality.**
# > - **RMSE < 1 vol point**: the fit is tight; you can trade off it with confidence. RMSE 1-4
# >   vol points is acceptable for liquid chains; anything above 5 usually means the SVI
# >   functional form is the wrong shape for this slice (common at very short expiries where
# >   jump risk makes the smile asymmetric rather than SVI-hyperbolic).
# > - **Butterfly (density g(k) >= 0)**: a violation means your fitted smile implies a negative
# >   probability somewhere. Any slice failing this test must be re-fit with tighter bounds on
# >   $b$ and $s$ before you quote off it.
# > - **Calendar monotonicity**: a few isolated violations at the wings are normal on
# >   thin-quote crypto chains; more than ~2% of grid cells violating is a sign the slice-wise
# >   fit needs an SSVI constraint (see Further reading).
# > - **Risk reversal sign**: positive (calls richer than puts) is crypto's typical
# >   euphoric-phase signature; negative (puts richer) signals a hedging bid or fear. Absolute
# >   values above 10 vol points are elevated and worth watching.
# > - **Butterfly width**: values above 5 vol points in the near-dated slice mean the market is
# >   pricing fat tails; above 10 means stress or event risk.
#
# > **Key takeaway.** SVI turns a noisy 900-row chain into five numbers per expiry with clean
# > meanings (level a, slope b, skew rho, shift m, curvature s). A tradeable surface must pass
# > the butterfly (density >= 0 within a slice) and calendar (variance rising with maturity)
# > checks. The 25-delta risk reversal reads skew, the 25-delta butterfly reads convexity, and
# > both have a term structure worth watching.

# %% [markdown]
# ## 35.3 The Heston model, rough volatility and HAR
#
# **Black-Scholes assumes volatility is a constant; everyone who has watched a market knows it
# is not.** Volatility itself moves: calm weeks, then a storm, then calm again. It clusters (a
# turbulent day is usually followed by another), and it mean-reverts (no market stays at 200%
# vol forever, nor at 5%). Picture a thermostat with a shaky hand: a target temperature it
# pulls back towards (the long-run vol), a speed at which it pulls (mean-reversion), and a
# trembling hand that keeps nudging the dial (the vol-of-vol). The **Heston model** is precisely
# that thermostat written as two coupled equations: one for the price, and one for its
# *variance*, which is itself a mean-reverting random process correlated with the price.
#
# Heston's two coupled stochastic differential equations are:
#
# $$
# dS = \mu S\,dt + \sqrt{v}\,S\,dW_1
# $$
# $$
# dv = \kappa(\theta - v)\,dt + \xi\sqrt{v}\,dW_2, \qquad
# \mathbb{E}[dW_1\,dW_2] = \rho\,dt
# $$
#
# where every symbol has a direct economic meaning:
# - $S$ is the **spot price** of the underlying asset
# - $v = \sigma^2$ is the **instantaneous variance** (the square of spot volatility)
# - $\kappa > 0$ is the **mean-reversion speed** -- how fast the thermostat snaps back; large
#   $\kappa$ means vol cannot stray far for long
# - $\theta > 0$ is the **long-run variance** (the target temperature); $\sqrt{\theta}$ is the
#   long-run volatility level
# - $\xi > 0$ is the **vol-of-vol** (how shaky the thermostat's hand); higher $\xi$ means wilder
#   swings in instantaneous vol and fatter tails in the option smile
# - $\rho \in (-1,1)$ is the **correlation** between the spot Brownian $dW_1$ and the variance
#   Brownian $dW_2$; $\rho < 0$ encodes the **leverage effect** (price drops raise vol), the
#   root cause of put skew in equity markets
# - $v_0$ is the **initial variance** (today's spot vol squared), a fifth free parameter
#
# These five parameters generate an entire implied-vol surface. Each has a distinct surface
# fingerprint: $\rho$ controls the left-right tilt (skew), $\xi$ controls the wing curvature
# (butterfly convexity), and $\kappa$/$\theta$ jointly control the term structure -- how quickly
# the ATM level reverts toward its long-run value as maturity extends.
#
# **Local vol vs stochastic vol, the distinction to hold onto.** A *local volatility* model
# (Dupire) makes volatility a deterministic function of price and time, fitted to exactly
# reproduce today's surface. It is an interpolation device: perfect static fit, but wrong
# dynamics. It predicts the smile flattens as spot moves, whereas in reality the smile moves
# *with* spot ("sticky" behaviour).
#
# A *stochastic volatility* model like Heston gives volatility its own random source, so it
# produces realistic smile dynamics, at the cost of not fitting today's surface perfectly.
# Desks use local vol to mark and stochastic vol to risk-manage; the tension between them is the
# heart of vol modelling.
#
# We start synthetic: simulate Heston paths with known parameters and watch variance cluster and
# mean-revert, so the parameters become tangible before we calibrate.

# %%
# --- Heston simulation (full-truncation Euler) --------------------------------
def simulate_heston(S0, v0, kappa, theta, xi, rho, T, n_steps, n_paths, rng):
    """Simulate Heston price and variance paths. Full-truncation keeps v >= 0."""
    dt = T / n_steps
    S = np.full((n_paths, n_steps + 1), float(S0))
    v = np.full((n_paths, n_steps + 1), float(v0))
    for t in range(n_steps):
        z1 = rng.normal(0, 1, n_paths)
        z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, n_paths)
        vt = np.maximum(v[:, t], 0.0)
        S[:, t + 1] = S[:, t] * np.exp(-0.5 * vt * dt + np.sqrt(vt * dt) * z1)
        v[:, t + 1] = (v[:, t] + kappa * (theta - vt) * dt
                       + xi * np.sqrt(vt * dt) * z2)
    return S, np.maximum(v, 0.0)

rng = np.random.default_rng(35)
S_h, v_h = simulate_heston(S0=100, v0=0.04, kappa=3.0, theta=0.09, xi=0.6,
                           rho=-0.6, T=1.0, n_steps=252, n_paths=6, rng=rng)
# One long path to show variance clustering clearly
S_long, v_long = simulate_heston(100, 0.04, 3.0, 0.09, 0.6, -0.6, 3.0, 756, 1, rng)

fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=False, layout="constrained")
for i in range(S_h.shape[0]):
    axes[0].plot(S_h[i], linewidth=1.0, alpha=0.8)
panel(axes[0], "Six Heston price paths (v0=4%, theta=9% var, rho=-0.6)")
axes[0].set_xlabel("trading day"); axes[0].set_ylabel("price")
axes[1].plot(np.sqrt(v_long[0]) * 100, color=PALETTE["red"], linewidth=1.0)
axes[1].axhline(np.sqrt(0.09) * 100, color=PALETTE["grey"], linestyle="--", linewidth=1,
                label="long-run vol sqrt(theta)")
panel(axes[1], "Instantaneous vol on one 3-year path: clusters then reverts")
axes[1].set_xlabel("trading day"); axes[1].set_ylabel("vol (points)"); axes[1].legend()
gtitle(fig, "Heston dynamics with known parameters (synthetic data, illustrative)")
save(fig, "35_heston_paths.png"); plt.show()

print(f"Long-run vol target sqrt(theta) = {np.sqrt(0.09):.1%}")
print(f"Realised vol of the long sim    = {np.std(np.diff(np.log(S_long[0])))*np.sqrt(252):.1%}")

# %% [markdown]
# The vol path in the bottom panel is the story: it wanders up into clusters of high volatility
# and decays back toward the dashed long-run line `sqrt(theta)`, never settling. The price paths
# in the top panel look like ordinary asset paths, but the variance dynamics are what the model
# is built for. Raise `xi` and the vol line gets shakier; raise `kappa` and it snaps back
# faster; push `rho` more negative and vol spikes would line up with price drops. The realised
# vol of the simulated price (printed) lands near the target, confirming the engine does what
# the parameters say.
#
# ### Pricing under Heston: the characteristic function
#
# To calibrate Heston to market prices we need to *price* options under it. Heston has a
# semi-closed form via its characteristic function and a Fourier integral. We implement the
# (Albrecher et al. "Little Heston Trap"-stable) version, then sanity-check it against a Monte
# Carlo price.

# %% [markdown]
# ### How the characteristic function turns into an option price
#
# To calibrate Heston to market prices we need to price options under it thousands of times --
# fast. The characteristic function gives us a semi-closed form that takes milliseconds where
# Monte Carlo takes seconds. Here is the walk-through so the code below is not just incantation.
#
# **Step 1 -- the characteristic function.** For any log-normal-ish process, the risk-neutral
# distribution of the log-spot $\ln S_T$ can be summarised by its characteristic function:
# $\phi(u) = \mathbb{E}[e^{iu\ln S_T}]$, a function of the complex-valued frequency $u$. Heston
# derived $\phi$ in closed form: it is a complex exponential in $u$ with coefficients built from
# the model parameters. The Albrecher et al. "Little Heston Trap" (2007) form we use here avoids
# a discontinuity in the principal branch of the complex logarithm that silently corrupts the
# naive form for certain parameter values.
#
# **Step 2 -- the P1/P2 decomposition.** A European call price under any process whose
# characteristic function is known satisfies the Heston-Carr-Madan identity:
#
# $$
# C(K,T) = S_0\,P_1 - K\,e^{-rT}\,P_2
# $$
#
# where $P_1$ and $P_2$ are two **risk-neutral probabilities** that the call finishes in the
# money:
# - $P_2 = \Pr(S_T > K)$ under the **risk-neutral measure** $\mathbb{Q}$: the usual probability
#   of expiring in the money
# - $P_1 = \Pr(S_T > K)$ under the **stock-numeraire measure**: the probability weighted by
#   $S_T$, which accounts for the fact that a call holder's payoff is proportional to the
#   terminal stock price, not a flat dollar
#
# Recognise this: in Black-Scholes, $P_2 = N(d_2)$ and $P_1 = N(d_1)$. Heston gives the same
# structure but with non-normal distributions, so we compute $P_j$ by a Fourier inversion
# integral:
#
# $$
# P_j = \frac{1}{2} + \frac{1}{\pi}\int_0^\infty
#        \mathrm{Re}\!\left[\frac{e^{-iu\ln K}\,\phi_j(u)}{iu}\right]du
# $$
#
# where $\phi_1(u) = \phi(u - i)/\phi(-i)$ (the stock-measure characteristic function) and
# $\phi_2(u) = \phi(u)$ (the risk-neutral characteristic function). The Fourier integral is
# computed numerically by `scipy.integrate.quad`. This is fast enough to be called inside a
# calibration loop.

# %%
# --- Heston characteristic-function pricer ------------------------------------
def heston_cf(u, S0, v0, kappa, theta, xi, rho, T, r=0.0):
    """Heston characteristic function of log-spot (Albrecher et al. stable form).

    Uses the 'Little Heston Trap' fix to avoid the principal-branch discontinuity in the
    complex logarithm that corrupts the naive Heston CF for some parameter combinations.
    """
    xi2 = xi * xi
    d = np.sqrt((rho * xi * 1j * u - kappa) ** 2 + xi2 * (1j * u + u ** 2))
    g = (kappa - rho * xi * 1j * u - d) / (kappa - rho * xi * 1j * u + d)
    exp_dt = np.exp(-d * T)
    C = (r * 1j * u * T + (kappa * theta / xi2)
         * ((kappa - rho * xi * 1j * u - d) * T
            - 2 * np.log((1 - g * exp_dt) / (1 - g))))
    D = ((kappa - rho * xi * 1j * u - d) / xi2) * ((1 - exp_dt) / (1 - g * exp_dt))
    return np.exp(C + D * v0 + 1j * u * np.log(S0))

def heston_call(S0, K, v0, kappa, theta, xi, rho, T, r=0.0):
    """European call under Heston via the P1/P2 Fourier-inversion formula.

    C = S0 * P1 - K * exp(-rT) * P2, where P1 and P2 are the two risk-neutral
    exercise probabilities recovered by Fourier inversion of the characteristic function.
    P1 uses the stock-numeraire (share-measure) characteristic function phi(u-i)/phi(-i);
    P2 uses the risk-neutral characteristic function phi(u) directly.
    """
    def Pj(j):
        def f(u):
            if j == 1:
                # Stock-numeraire CF: change of measure by dividing out phi(-i)
                cf = heston_cf(u - 1j, S0, v0, kappa, theta, xi, rho, T, r) / \
                     heston_cf(-1j, S0, v0, kappa, theta, xi, rho, T, r)
            else:
                # Risk-neutral CF: standard phi(u)
                cf = heston_cf(u, S0, v0, kappa, theta, xi, rho, T, r)
            return np.real(np.exp(-1j * u * np.log(K)) * cf / (1j * u))
        val, _ = quad(f, 1e-8, 200, limit=200)
        return 0.5 + val / np.pi
    P1, P2 = Pj(1), Pj(2)
    return S0 * P1 - K * np.exp(-r * T) * P2

# Sanity check against Monte Carlo
hp = dict(S0=100, v0=0.04, kappa=3.0, theta=0.09, xi=0.6, rho=-0.6, T=0.5)
cf_price = heston_call(K=100, r=0.0, **hp)
rng = np.random.default_rng(1)
S_mc, _ = simulate_heston(n_steps=200, n_paths=80000, rng=rng, **hp)
mc_price = np.mean(np.maximum(S_mc[:, -1] - 100, 0.0))
print(f"Heston ATM call, T=0.5: characteristic-function = {cf_price:.4f}, "
      f"Monte Carlo = {mc_price:.4f}")
print(f"Agreement within {abs(cf_price - mc_price):.4f} (MC noise ~ a few cents).")

# %% [markdown]
# The two prices agree to within Monte Carlo noise (a few cents on a roughly 6-7 dollar
# option), which is the check that licenses using the fast Fourier pricer inside a calibration
# loop, where it will be called thousands of times. If these two disagreed, every calibrated
# parameter downstream would be meaningless -- which is why we verify the pricer before trusting
# it.
#
# ### Heston parameters map to surface features: seeing the fingerprints
#
# The SDE above states that $\rho$ controls skew, $\xi$ controls convexity, and $\kappa$/$\theta$
# control the term structure. The chart below makes each claim *visible* by varying one
# parameter at a time and showing how the Heston-implied smile across three expiries responds.
# This is the calibration intuition you need when a surface looks wrong and you must decide which
# parameter to adjust.

# %%
# --- Heston parameter sensitivity: surface fingerprints (illustrative) ---------
# Base Heston parameters: moderate skew, mild vol-of-vol.
base_h = dict(S0=100, v0=0.04, kappa=3.0, theta=0.09, xi=0.8, rho=-0.4)
k_h = np.linspace(-0.4, 0.4, 60)
T_plot_list = [30/365, 90/365, 180/365]   # short / medium / long
T_labels = ["30d", "90d", "180d"]
col_T = [PALETTE["blue"], PALETTE["amber"], PALETTE["red"]]

def heston_smile(k_arr, T, params):
    """Compute Heston-implied vol smile at a grid of log-moneyness values."""
    S0 = params["S0"]; F_h = S0   # r=0, forward = spot
    vols = []
    for ki in k_arr:
        K_h = F_h * np.exp(ki)
        price = heston_call(S0, K_h, params["v0"], params["kappa"], params["theta"],
                            params["xi"], params["rho"], T, r=0.0)
        iv = implied_vol(price, S0, K_h, T, 0.0, "C")
        vols.append(iv * 100 if np.isfinite(iv) else np.nan)
    return np.array(vols)

# We vary: rho (skew), xi (convexity), kappa (term-structure speed)
param_variants = [
    ("rho (skew)",       "rho",  [-0.7, -0.4, 0.0]),
    ("xi (convexity)",   "xi",   [0.3,   0.8, 1.5]),
    ("kappa (term str)", "kappa",[1.0,   3.0, 8.0]),
]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained",
                         sharey=False)
for ax, (title, pname, vals) in zip(axes, param_variants):
    for val_idx, pval in enumerate(vals):
        p = {**base_h, pname: pval}
        for Ti, Tlbl, colT in zip(T_plot_list, T_labels, col_T):
            iv_smile = heston_smile(k_h, Ti, p)
            lw = 1.8 if val_idx == 1 else 1.0
            alpha = 1.0 if val_idx == 1 else 0.55
            ls = ["-", "--", ":"][val_idx]
            ax.plot(k_h, iv_smile, color=colT, linewidth=lw, alpha=alpha,
                    linestyle=ls,
                    label=f"{Tlbl}" if val_idx == 1 else None)
    # Annotate with parameter values on the right edge
    for val_idx, pval in enumerate(vals):
        ls = ["-", "--", ":"][val_idx]
        ax.plot([], [], color=PALETTE["ink"], linestyle=ls, linewidth=1.2,
                label=f"{pname}={pval}")
    panel(ax, title)
    ax.set_xlabel("log-moneyness k")
    ax.set_ylabel("implied vol (pts)" if ax is axes[0] else "")
    ax.legend(fontsize=7, ncol=1)
gtitle(fig, "Heston: each parameter has a distinct surface fingerprint (synthetic, illustrative)")
save(fig, "35_heston_param_sensitivity.png"); plt.show()

# %% [markdown]
# The three panels each isolate one parameter:
# - **$\rho$ (left panel)**: moving $\rho$ from $-0.7$ to $0$ tilts the smile: negative $\rho$
#   pushes puts (left wing) up and calls (right wing) down, creating the downward slope
#   characteristic of equity markets. At $\rho = 0$ the smile is symmetric. This is the
#   risk-reversal dial in Heston.
# - **$\xi$ (middle panel)**: larger $\xi$ (vol-of-vol) fattens both wings simultaneously,
#   increasing the butterfly (curvature) without much affecting the ATM level. This is the
#   convexity dial.
# - **$\kappa$ (right panel)**: the effect shows up in the *term structure*. High $\kappa$ (fast
#   mean-reversion) makes the smile flatten quickly with maturity -- long-dated options revert
#   toward the long-run vol $\sqrt{\theta}$ faster. Low $\kappa$ means the current vol level
#   persists, so the smiles across maturities stay similar in shape.

# %%
# --- Local vol vs stochastic vol smile dynamics (synthetic, illustrative) ------
# Heston (stochastic vol): calibrate at S0=100, then re-evaluate at S0=90 and S0=110.
# Because Heston has its own volatility process, the smile *floats* with the spot:
# the option implied vol at fixed log-moneyness k stays roughly the same.
#
# A local-vol model would fix sigma(S,t) to today's surface and then, when spot moves,
# the implied vol at fixed log-moneyness changes -- specifically it tends to flatten for
# an equity-like setup. We approximate the local-vol "sticky-strike" prediction by
# holding the *absolute-strike* implied vol constant (sigma(K) fixed, not sigma(k) fixed)
# and computing what the resulting smile looks like at each spot.

base_lv = dict(v0=0.04, kappa=3.0, theta=0.09, xi=0.8, rho=-0.5)
spots_dyn = [90.0, 100.0, 110.0]
col_spot = [PALETTE["red"], PALETTE["blue"], PALETTE["green"]]
T_dyn = 30 / 365

# Heston at each spot -- compute the model-implied smile in k-space
# (Heston parameters unchanged; only S0 changes, demonstrating sticky-moneyness)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
k_dyn = np.linspace(-0.45, 0.45, 50)

for S_dyn, col in zip(spots_dyn, col_spot):
    iv_h = heston_smile(k_dyn, T_dyn,
                        dict(S0=S_dyn, **base_lv))
    axes[0].plot(k_dyn, iv_h, color=col, linewidth=1.6, label=f"S={S_dyn:.0f}")
axes[0].set_xlabel("log-moneyness k = ln(K/S)")
axes[0].set_ylabel("implied vol (pts)")
panel(axes[0], "Heston (stochastic vol): smile floats with spot")

# Sticky-strike (local-vol approximation): the smile in K-space is fixed to the S0=100 smile.
# Re-express in k=ln(K/S) as spot changes.
S_ref = 100.0
K_ref_grid = S_ref * np.exp(k_dyn)   # absolute strikes from the reference smile
iv_ref = np.array(heston_smile(k_dyn, T_dyn, dict(S0=S_ref, **base_lv)))

for S_dyn, col in zip(spots_dyn, col_spot):
    # Sticky-strike: sigma(K) = sigma_ref(K), but now k = ln(K/S_dyn)
    k_shifted = np.log(K_ref_grid / S_dyn)
    axes[1].plot(k_shifted, iv_ref, color=col, linewidth=1.6, label=f"S={S_dyn:.0f}")
axes[1].set_xlabel("log-moneyness k = ln(K/S)")
axes[1].set_ylabel("implied vol (pts)")
panel(axes[1], "Local vol (sticky-strike): smile flattens as spot moves")

for ax in axes:
    ax.legend(fontsize=9)
gtitle(fig, "Local vol vs stochastic vol dynamics: a key model-choice distinction (illustrative)")
save(fig, "35_local_vs_stoch_vol.png"); plt.show()

# %% [markdown]
# In the *Heston panel* (left), the three smiles at different spot levels all have the same
# shape in log-moneyness space: the smile *follows* the spot. An ATM option stays at the same
# position in the smile regardless of where spot has moved. This is the "floating smile" or
# sticky-moneyness behaviour.
#
# In the *local-vol panel* (right), the absolute-strike smile is held fixed. When spot drops
# from 100 to 90, the smile stretches: what was the ATM point is now in-the-money, and the new
# ATM point sits in the left tail of the old surface, where there is less curvature. The
# practical consequence: the local-vol model predicts the near-the-money smile *flattens* after
# a big spot move. Empirically, smiles in equity and crypto tend to ride with the spot, not
# flatten, which is why Heston and stochastic-vol models were introduced in the first place. The
# gap between these two panels is the core reason a risk manager who marks with local vol must
# re-hedge their delta differently from a manager who marks with Heston.
#
# **SSVI: the surface-consistent version.** The slice-wise SVI fit above is the pedagogical
# object; the SSVI parametrisation of Gatheral and Jacquier (2014) constrains SVI parameters
# *across* slices so that butterfly and calendar no-arbitrage hold by construction. In the SSVI
# form, the parameter $\phi(\theta_T)$ links the per-slice parameters to a surface-wide function
# of forward variance $\theta_T$, ensuring monotone total variance. Production desks use SSVI
# (or the power-law SSVI variant) rather than the independent slice-by-slice fit shown here; the
# SVI fit here is the building block that makes SSVI interpretable. See Gatheral-Jacquier (2014)
# in the Further reading.
#
# **Jump risk and the short-end smile.** The steep near-dated wings that Heston cannot fit are a
# jump-risk premium. A pure-diffusion process like Heston cannot produce a steep $T$-day smile
# as $T \to 0$ because diffusion paths are continuous. Jump-diffusion models (Merton 1976, CGMY)
# add a Poisson jump component and can match the short-end wing steepness. The intuition: if the
# market prices a 5% gap risk in the next 7 days, the 7-day out-of-the-money put must be much
# richer than a Heston model with the same ATM vol would predict. A calibrator who ignores this
# will systematically under-price short-dated wings.
#
# ### Calibrating Heston to the real BTC surface
#
# We now fit the five Heston parameters so the model's implied vols match the Deribit market
# implied vols across strikes and the available expiries, minimising squared IV error. Crypto's
# near-symmetric smile (rho near zero) and high vol-of-vol make this a good stress test of the
# model.

# %%
# --- Calibrate Heston to Deribit IVs ------------------------------------------
# Assemble a calibration set: a manageable grid of (K, T, market_iv) from liquid OTM quotes.
calib = []
for exp, f in slices_sorted:
    Kk = F * np.exp(f["k"])
    for k_i, iv_i, T_i in zip(f["k"], f["iv"], [f["T"]] * len(f["k"])):
        if abs(k_i) <= 0.4:                    # focus on the liquid core
            calib.append((F * np.exp(k_i), T_i, iv_i))
calib = pd.DataFrame(calib, columns=["K", "T", "mkt_iv"]).dropna()
# Thin to keep calibration fast but representative
calib = calib.iloc[::2].reset_index(drop=True)
print(f"Calibration set: {len(calib)} option points across {calib['T'].nunique()} expiries")

def heston_iv(K, T, params, S0, F):
    kappa, theta, xi, rho, v0 = params
    price = heston_call(S0, K, v0, kappa, theta, xi, rho, T, r=0.0)
    return implied_vol(price, S0, K, T, 0.0, "C")

def calib_objective(params):
    kappa, theta, xi, rho, v0 = params
    err = []
    for _, row in calib.iterrows():
        iv_model = heston_iv(row["K"], row["T"], params, spot, F)
        if np.isfinite(iv_model):
            err.append((iv_model - row["mkt_iv"]) * 100)   # in vol points
        else:
            err.append(50.0)                                 # penalise failures
    return np.array(err)

# Feller-respecting bounds: kappa, theta, xi, rho, v0
lb = [0.5, 0.01, 0.1, -0.9, 0.01]
ub = [15.0, 1.5, 4.0, 0.9, 1.5]
atm_var0 = (surf["atm_iv"].iloc[0]) ** 2
p0 = [3.0, max(atm_var0, 0.2), 1.5, -0.1, max(atm_var0, 0.2)]
res = least_squares(calib_objective, np.clip(p0, lb, ub), bounds=(lb, ub),
                    max_nfev=300, xtol=1e-8)
kappa_h, theta_h, xi_h, rho_h, v0_h = res.x
rmse = np.sqrt(np.mean(res.fun ** 2))
feller = 2 * kappa_h * theta_h - xi_h ** 2
print(f"Calibrated Heston parameters:")
print(f"  kappa (mean-rev speed)   = {kappa_h:6.3f}")
print(f"  theta (long-run var)     = {theta_h:6.3f}  -> long-run vol {np.sqrt(theta_h):.1%}")
print(f"  xi    (vol-of-vol)       = {xi_h:6.3f}")
print(f"  rho   (price/vol corr)   = {rho_h:6.3f}")
print(f"  v0    (initial var)      = {v0_h:6.3f}  -> spot vol {np.sqrt(v0_h):.1%}")
print(f"Calibration RMSE: {rmse:.2f} vol points")
print(f"Feller condition 2*kappa*theta - xi^2 = {feller:+.3f} "
      f"({'satisfied' if feller > 0 else 'violated: vol can hit zero, common in crypto fits'})")

# %%
# --- Compare calibrated Heston smiles to the market ---------------------------
fig, ax = plt.subplots(figsize=(10, 5.2))
cmap = plt.cm.plasma(np.linspace(0, 0.85, len(slices_sorted)))
for c, (exp, f) in zip(cmap, slices_sorted):
    Kk = F * np.exp(f["k"])
    ax.scatter(f["k"], f["iv"] * 100, s=16, color=c, alpha=0.5)
    kk = np.linspace(f["k"].min(), f["k"].max(), 40)
    iv_model = [heston_iv(F * np.exp(x), f["T"],
                          (kappa_h, theta_h, xi_h, rho_h, v0_h), spot, F) for x in kk]
    ax.plot(kk, np.array(iv_model) * 100, color=c, linewidth=1.5, label=f"{exp}")
titled(ax, "Calibrated Heston vs market BTC smiles",
       f"Dots = market; lines = single Heston fit across all expiries. RMSE {rmse:.2f} vol points.")
ax.set_xlabel("log-moneyness k"); ax.set_ylabel("implied vol (points)")
ax.legend(ncol=2, fontsize=8)
save(fig, "35_heston_fit.png"); plt.show()

# %% [markdown]
# One set of five Heston parameters has to fit *every* strike and *every* expiry at once, so an
# RMSE of around 4-5 vol points is a normal, honest result -- this calibration landed at 4.55
# vol points. Where Heston struggles is the very short end: a diffusion cannot manufacture the
# steep near-dated smile that real jump risk creates, so the model under-prices short-dated
# wings, a known limitation that motivates jump-diffusion and rough-vol extensions.
#
# Crypto-specifically: BTC's smile is close to symmetric, so the calibrated `rho` lands near
# zero (unlike equities' strongly negative rho), and the vol-of-vol `xi` calibrates high, which
# is the model's way of accommodating crypto's violent vol bursts. Here xi hit the optimiser's
# upper bound of 4.0, confirming the model is straining against its diffusion constraint -- a
# signal that Heston's stochastic-diffusion vol-of-vol is insufficient for BTC. The Feller
# condition is frequently violated on crypto fits, which is the model honestly telling you that
# BTC variance can plausibly visit very low levels.
#
# > **What to look for -- Heston calibration and HAR forecasting.**
# > - **Calibration RMSE 2-5 vol points**: typical for a single Heston fit across multiple BTC
# >   expiries. Below 2 may indicate over-fit (too few expiry slices used). Above 5 usually
# >   means BTC's short-end skew has outrun what a pure-diffusion model can fit, and a
# >   jump-diffusion or rough-vol extension is warranted.
# > - **Feller condition $2\kappa\theta > \xi^2$**: when satisfied, variance is almost surely
# >   positive. Violation is common on crypto fits ($\xi$ calibrates large) and is the model
# >   honestly saying BTC variance can visit near-zero; the full-truncation simulator handles
# >   this but analytic results get approximate.
# > - **Calibrated $\kappa$**: typical range 1-6 on crypto. Below 1 implies a half-life of
# >   variance of more than a year, which contradicts the empirical clustering. Above 10 is
# >   numerically suspect (mean-reversion is so fast the variance barely moves).
# > - **Calibrated $\xi$**: values above 2.5 on crypto are common; values above 4 are
# >   implausible and usually mean the optimizer is fitting residual from a mismatched smile
# >   shape, not genuine vol-of-vol.
# > - **Hurst exponent H**: Brownian vol gives H ~0.5. The rough-vol literature consistently
# >   finds H ~0.05-0.15 on realised vol. Values above 0.3 on a long crypto history should
# >   prompt a check of the lag range and whether the series is stationary.
# > - **HAR improvement over naive baseline**: 5-10% reduction in RMSE is a healthy result.
# >   Below 2% improvement is not economically meaningful -- the baseline is not beaten. Above
# >   15% in-sample signals the walk-forward window may be too short.
#
# > **Key takeaway.** Heston explains the surface with five interpretable parameters
# > (mean-reversion kappa, long-run var theta, vol-of-vol xi, leverage rho, spot var v0) and
# > produces realistic *dynamics* a local-vol model cannot, but it cannot match the steep
# > short-end smile because real vol is *rough* (Hurst ~ 0.1, which we measured on BTC). For
# > practical vol forecasting, the three-feature HAR model is the baseline that is genuinely
# > hard to beat.

# %%
# --- Measure the roughness of BTC realised vol --------------------------------
# Build a daily realised-vol proxy from BTC returns, then estimate its Hurst exponent.
btc_ret = np.log(btc["close"]).diff().dropna()
# Realised vol proxy: rolling 5-day std (annualised), then log it (vol is ~ log-normal)
rv = (btc_ret.rolling(5).std() * np.sqrt(365)).dropna()
log_rv = np.log(rv)

def hurst_exponent(ts, max_lag=40):
    """Hurst via the log-log slope of dispersion of increments vs lag."""
    ts = np.asarray(ts)
    lags = np.arange(2, max_lag)
    tau = [np.std(ts[l:] - ts[:-l]) for l in lags]
    return float(np.polyfit(np.log(lags), np.log(tau), 1)[0]), lags, np.array(tau)

H_rv, lags, tau = hurst_exponent(log_rv.values)
print(f"Hurst exponent of log realised vol (BTC): H = {H_rv:.3f}")
print(f"(Brownian vol would give H ~ 0.5; rough-vol literature finds H ~ 0.1)")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
axes[0].plot(rv.index, rv.values * 100, color=PALETTE["red"], linewidth=0.8)
panel(axes[0], "BTC realised vol (5-day, annualised): jagged, clustered")
axes[0].set_ylabel("vol (points)")
axes[1].loglog(lags, tau, "o-", color=PALETTE["blue"], linewidth=1.2)
sl = np.polyfit(np.log(lags), np.log(tau), 1)
axes[1].loglog(lags, np.exp(np.polyval(sl, np.log(lags))), color=PALETTE["grey"],
               linestyle="--", label=f"slope (Hurst) = {H_rv:.2f}")
panel(axes[1], "Dispersion vs lag: slope is the Hurst exponent")
axes[1].set_xlabel("lag (days)"); axes[1].set_ylabel("dispersion of log-vol increments")
axes[1].legend()
gtitle(fig, "Volatility is rough: measuring it on real BTC data")
save(fig, "35_rough_vol.png"); plt.show()

# %%
# --- HAR realised-vol forecast, with strict point-in-time discipline ----------
# Features at day t use ONLY data up to day t; target is realised vol at t+1.
rv_df = pd.DataFrame({"rv": rv})
rv_df["rv_d"] = rv_df["rv"].shift(1)                       # yesterday
rv_df["rv_w"] = rv_df["rv"].rolling(5).mean().shift(1)     # past week (lagged)
rv_df["rv_m"] = rv_df["rv"].rolling(22).mean().shift(1)    # past month (lagged)
rv_df["target"] = rv_df["rv"]                              # today's rv = forecast target
rv_df = rv_df.dropna()

# Expanding-window walk-forward (no peeking): fit on past, predict next day.
import statsmodels.api as sm
split = int(len(rv_df) * 0.5)
preds_har, preds_rw, actuals, dates = [], [], [], []
for i in range(split, len(rv_df)):
    train = rv_df.iloc[:i]
    X = sm.add_constant(train[["rv_d", "rv_w", "rv_m"]])
    model = sm.OLS(train["target"], X).fit()
    row = rv_df.iloc[i]
    xrow = np.array([1.0, row["rv_d"], row["rv_w"], row["rv_m"]])
    preds_har.append(float(model.params.values @ xrow))
    preds_rw.append(float(row["rv_d"]))                    # random-walk baseline
    actuals.append(float(row["target"])); dates.append(rv_df.index[i])

preds_har = np.array(preds_har); preds_rw = np.array(preds_rw); actuals = np.array(actuals)
rmse_har = np.sqrt(np.mean((preds_har - actuals) ** 2)) * 100
rmse_rw = np.sqrt(np.mean((preds_rw - actuals) ** 2)) * 100
print(f"Out-of-sample RMSE (vol points): HAR = {rmse_har:.2f}, "
      f"random-walk (yesterday's vol) = {rmse_rw:.2f}")
print(f"HAR improvement over the naive baseline: "
      f"{(1 - rmse_har / rmse_rw) * 100:+.1f}%")

fig, ax = plt.subplots(figsize=(10, 4.4))
ax.plot(dates, actuals * 100, color=PALETTE["grey"], linewidth=1.0, label="realised vol (actual)")
ax.plot(dates, preds_har * 100, color=PALETTE["blue"], linewidth=1.0, label="HAR forecast")
titled(ax, "HAR forecasts BTC realised volatility (walk-forward, no look-ahead)",
       f"Three lagged averages (day/week/month). OOS RMSE {rmse_har:.2f} vs naive {rmse_rw:.2f} vol points.")
ax.set_ylabel("vol (points)"); ax.legend()
save(fig, "35_har_forecast.png"); plt.show()

# %% [markdown]
# BTC log realised vol has a Hurst exponent well below 0.5, confirming the rough-vol stylised
# fact on a fresh asset: vol is jagged and anti-persistent at short scales, not the smooth
# Brownian process Heston assumes. That is the empirical reason rough models exist.
#
# Yet for *forecasting*, the three-line HAR model captures most of the predictable structure
# (its OOS RMSE beats the naive yesterday's-vol baseline), which is the standing lesson of
# Module 18: a simple, correctly-specified model with the right features usually beats a complex
# one, and the burden of proof is on complexity.
#
# The leakage discipline matters here: every HAR feature is explicitly lagged and the model is
# refit on an expanding window, so no future vol leaks into a forecast. Drop the `.shift(1)` and
# the RMSE would collapse to near zero, the unmistakable signature of look-ahead -- exactly the
# trap Module 19 warns about.

# %% [markdown]
# ## 35.4 Variance swaps and the variance risk premium
#
# A delta-hedged option only approximates a variance exposure: delta is discrete, rehedging is
# costly, and the P&L retains gamma-dollar path dependence. A variance swap removes all of that.
# It pays realised variance minus a fixed strike, with no path or direction dependence at all.
# It is the purest possible bet on volatility, cleaner even than the delta-hedged option of
# section 35.1.
#
# **The log-contract result.** Realised variance equals (under the risk-neutral measure) a
# position in a *log contract*, a claim that pays $-2 \ln(S_T / S_0)$. And a log contract, in
# turn, can be statically replicated by holding a *continuum of options across all strikes*,
# weighted by $1/K^2$. Put those together and you read the market's fair variance straight off
# option prices with no model at all:
#
# $$
# K_{var}^2 \cdot T
#   = 2\,e^{rT}\!\left[
#       \int_0^F \frac{P(K)}{K^2}\,dK
#     + \int_F^\infty \frac{C(K)}{K^2}\,dK
#     \right]
# $$
#
# where:
# - $K_{var}$ is the **fair variance-swap strike** (annualised); $K_{var}^2$ is the fair
#   variance; compare $K_{var}$ directly to ATM implied vol to read the VRP in vol-point units
# - $T$ is **time to expiry** in years
# - $r$ is the **risk-free rate** (continuous, annualised)
# - $F = S_0 e^{rT}$ is the **forward price**: the natural boundary splitting puts ($K < F$)
#   from calls ($K > F$) in the replication
# - $P(K)$, $C(K)$ are **OTM put and call prices** at strike $K$
# - $1/K^2$ is the **replication weight**: every strike contributes its option price scaled by
#   the inverse square of the strike; low strikes (crash puts) therefore carry the most weight,
#   which is why the fair variance strike is sensitive to tail liquidity and why a truncated
#   grid slightly under-estimates the true fair value
#
# This is the same model-free logic the VIX and Deribit's DVOL are built on. The $1/K^2$
# weighting is what makes the replication exact: it gives every strike the right dollar-gamma so
# the portfolio's aggregate payoff is constant-dollar-gamma, i.e. pure variance with no path or
# direction dependence.
#
# We start synthetic: price a variance swap two ways, once by the option-strip integral and once
# by simulating the asset and measuring realised variance directly, and confirm they agree.

# %%
# --- SYNTHETIC: replicate a variance swap from an option strip (illustrative) -
# Under flat Black-Scholes vol, the fair variance strike must equal sigma^2 exactly.
# We verify the strip integral recovers it, which validates the replication code.
sigma_true = 0.60
S0_v, T_v, r_v = 100.0, 0.25, 0.0
F_v = S0_v * np.exp(r_v * T_v)

# Strip of strikes around the forward
Kgrid = np.linspace(20, 300, 561)
put_mask = Kgrid < F_v
call_mask = ~put_mask
opt_prices = np.where(put_mask,
                      [bs_price(S0_v, K, T_v, r_v, sigma_true, "P") for K in Kgrid],
                      [bs_price(S0_v, K, T_v, r_v, sigma_true, "C") for K in Kgrid])

def variance_strike_from_strip(Kgrid, opt_prices, F, T, r):
    """Carr-Madan model-free variance from an OTM option strip (1/K^2 weighting)."""
    weights = 1.0 / Kgrid ** 2
    integ = _trapz(opt_prices * weights, Kgrid)
    return 2 * np.exp(r * T) * integ / T            # this is K_var^2 (variance, annualised)

Kvar2 = variance_strike_from_strip(Kgrid, opt_prices, F_v, T_v, r_v)
print(f"True variance (sigma^2)          : {sigma_true**2:.4f}  (vol {sigma_true:.1%})")
print(f"Strip-replicated variance strike : {Kvar2:.4f}  (vol {np.sqrt(Kvar2):.1%})")
print(f"Replication error: {abs(Kvar2 - sigma_true**2):.5f} variance units "
      f"(shrinks as the strike grid widens and densifies)")

# Monte-Carlo realised variance for the same flat-vol world
rng = np.random.default_rng(7)
n_steps, n_paths = 252, 40000
dt_v = T_v / n_steps
incr = rng.normal(-0.5 * sigma_true**2 * dt_v, sigma_true * np.sqrt(dt_v), (n_paths, n_steps))
logS = np.cumsum(incr, axis=1)
realised_var = np.mean(np.sum(incr**2, axis=1)) / T_v
print(f"Monte-Carlo realised variance   : {realised_var:.4f}  (vol {np.sqrt(realised_var):.1%})")

fig, ax = plt.subplots(figsize=(9.5, 4.4))
ax.plot(Kgrid, opt_prices * (1 / Kgrid**2) * 1e3, color=PALETTE["blue"], linewidth=1.4)
ax.axvline(F_v, color=PALETTE["grey"], linestyle="--", linewidth=1, label="forward F")
titled(ax, "The variance-swap replication weight: OTM option price / K^2",
       "Each strike contributes its option price times 1/K^2. The integral IS the fair variance.")
ax.set_xlabel("strike K"); ax.set_ylabel("contribution (price / K^2, x1000)"); ax.legend()
save(fig, "35_varswap_synthetic.png"); plt.show()

# %% [markdown]
# Three numbers nearly coincide: the true `sigma^2` we built the world with, the strip-integral
# variance (a *price-based, model-free* number), and the Monte-Carlo realised variance. They
# agree to within discretisation error, which is the whole proof: you can read the market's fair
# variance straight off option prices without assuming any model of how vol moves. The small
# residual shrinks as the strike grid widens (capturing more tail) and densifies. The
# replication-weight chart shows *which* strikes matter: the `1 / K^2` weighting means
# low-strike puts contribute heavily, which is why a variance swap is so sensitive to the crash
# tail and why discrete, truncated strips slightly *under*-estimate fair variance.
#
# ### Real data: implied variance from the Deribit strip vs realised, and the VRP
#
# We now compute the fair variance strike from the real Deribit option strip for a chosen expiry
# (the *implied* variance the market is charging), compare it to the *realised* variance BTC
# actually delivered over a matched lookback, and the difference is the **variance risk premium
# (VRP)** in its cleanest form.

# %%
# --- Implied variance from the real Deribit strip -----------------------------
# Use a liquid ~30-45d expiry. Build an OTM strip in USD prices (mark_price * spot).
vs_exp = (chain.groupby("expiry")["dte"].first().sub(35).abs().idxmin())
strip = chain[(chain["expiry"] == vs_exp)].copy()
strip["price_usd"] = strip["mark_price"] * strip["underlying_price"]
T_strip = float(strip["T_yr"].iloc[0])
# OTM only: puts below spot, calls above spot
otm_strip = strip[((strip["option_type"] == "P") & (strip["strike"] <= spot)) |
                  ((strip["option_type"] == "C") & (strip["strike"] > spot))]
otm_strip = otm_strip.sort_values("strike").drop_duplicates("strike")
otm_strip = otm_strip[otm_strip["price_usd"] > 0]
Kv = otm_strip["strike"].values.astype(float)
Pv = otm_strip["price_usd"].values.astype(float)
Kvar2_btc = variance_strike_from_strip(Kv, Pv, spot, T_strip, r=0.0)
implied_vol_strip = np.sqrt(Kvar2_btc)
print(f"Variance-swap expiry {vs_exp} ({int(strip['dte'].iloc[0])}d), {len(Kv)} OTM strikes")
print(f"Strip-implied variance strike : {Kvar2_btc:.4f}  -> implied vol {implied_vol_strip:.1%}")

# Compare to ATM IV and DVOL as cross-checks
atm_iv_strip = float(strip.iloc[(strip['strike'] - spot).abs().argmin()]["mark_iv"]) / 100
print(f"ATM IV for the same expiry    : {atm_iv_strip:.1%} "
      f"(strip vol sits a touch higher: it integrates the skew/wings)")

# Realised variance BTC delivered over a matched lookback ending at the snapshot
lookback = int(strip["dte"].iloc[0])
rv_window = np.log(btc["close"]).diff().dropna().iloc[-lookback:]
realised_var_btc = float(np.sum(rv_window**2) / (lookback / 365))   # annualised
realised_vol_btc = np.sqrt(realised_var_btc)
vrp_var = Kvar2_btc - realised_var_btc
print(f"Realised variance (last {lookback}d) : {realised_var_btc:.4f}  -> realised vol {realised_vol_btc:.1%}")
print(f"Variance risk premium (implied - realised): {vrp_var:+.4f} variance units")
print(f"  -> in vol points: {implied_vol_strip*100 - realised_vol_btc*100:+.1f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
axes[0].plot(Kv, Pv / Kv**2 * 1e6, "o-", color=PALETTE["blue"], markersize=3, linewidth=1.0)
axes[0].axvline(spot, color=PALETTE["grey"], linestyle="--", linewidth=1, label="spot")
panel(axes[0], f"BTC OTM strip replication weights ({vs_exp})")
axes[0].set_xlabel("strike (USD)"); axes[0].set_ylabel("price / K^2 (x1e6)"); axes[0].legend()
bars = ["implied\n(strip)", "realised\n(BTC)"]
axes[1].bar(bars, [implied_vol_strip*100, realised_vol_btc*100],
            color=[PALETTE["red"], PALETTE["blue"]])
axes[1].set_ylabel("annualised vol (points)")
panel(axes[1], f"Implied vs realised: VRP = {implied_vol_strip*100-realised_vol_btc*100:+.1f} pts")
gtitle(fig, "Variance swap from the BTC option strip vs realised (Deribit, real data)")
save(fig, "35_varswap_btc.png"); plt.show()

# %% [markdown]
# The strip-implied vol sits above both ATM IV (because integrating the skewed wings adds
# variance the ATM point alone misses) and above realised vol -- the variance risk premium. A
# buyer of the variance swap pays the implied strike and receives realised; on average they lose
# the premium, which is the compensation variance *sellers* demand for warehousing tail risk.
#
# Crypto-specifically: whether this particular window shows a positive VRP depends on what BTC
# actually did over the matched lookback, and the printed numbers tell you. Across long samples
# the BTC VRP is positive and sizeable in calm regimes and can flip sharply negative during
# crashes (when realised explodes past the implied that was charged beforehand), which is exactly
# the tail the seller is being paid for.
#
# ### The VRP through time, and the variance-vs-volatility-swap convexity
#
# A single snapshot is one data point. To see the premium as a *time series* we use the DVOL
# history (Deribit's model-free 30-day implied vol, the same log-contract logic applied daily)
# as implied, against BTC's trailing 30-day realised vol. This is the tradeable VRP signal a vol
# desk actually watches.

# %%
# --- VRP time series: DVOL (implied) vs trailing realised ---------------------
def load_dvol():
    if DATA_MODE == "live":
        try:
            end_ms = int(pd.Timestamp.utcnow().timestamp() * 1000)
            start_ms = end_ms - 760 * 86400 * 1000
            rr = requests.get(
                "https://www.deribit.com/api/v2/public/get_volatility_index_data",
                params=dict(currency="BTC", start_timestamp=start_ms,
                            end_timestamp=end_ms, resolution=86400), timeout=15)
            d = rr.json()["result"]["data"]
            df = pd.DataFrame(d, columns=["ts", "open", "high", "low", "close"])
            df["date"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
            return df.set_index("date")[["open", "high", "low", "close"]]
        except Exception as e:
            print(f"DVOL live fetch failed ({e}); using fixture.")
    return pd.read_parquet(DATA / "06_deribit_dvol.parquet")

dvol = load_dvol()
btc_rv30 = (np.log(btc["close"]).diff().rolling(30).std() * np.sqrt(365) * 100).dropna()
vrp_ts = pd.DataFrame({"implied_dvol": dvol["close"],
                       "realised_30d": btc_rv30}).dropna()
vrp_ts["vrp"] = vrp_ts["implied_dvol"] - vrp_ts["realised_30d"]
mean_vrp = vrp_ts["vrp"].mean()
pct_positive = (vrp_ts["vrp"] > 0).mean() * 100
print(f"BTC VRP series: {len(vrp_ts)} days, "
      f"{vrp_ts.index[0].date()} -> {vrp_ts.index[-1].date()}")
print(f"Mean VRP (DVOL - realised): {mean_vrp:+.1f} vol points")
print(f"VRP positive on {pct_positive:.0f}% of days "
      f"(implied above realised: the seller's edge in calm regimes)")

fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, layout="constrained")
axes[0].plot(vrp_ts.index, vrp_ts["implied_dvol"], color=PALETTE["red"], linewidth=1.0,
             label="DVOL (implied, 30d)")
axes[0].plot(vrp_ts.index, vrp_ts["realised_30d"], color=PALETTE["blue"], linewidth=1.0,
             label="BTC realised (30d)")
panel(axes[0], "Implied vs realised volatility, BTC")
axes[0].set_ylabel("vol (points)"); axes[0].legend(ncol=2)
axes[1].fill_between(vrp_ts.index, vrp_ts["vrp"], 0,
                     where=vrp_ts["vrp"] >= 0, color=PALETTE["green"], alpha=0.5,
                     label="VRP > 0 (sell-vol edge)")
axes[1].fill_between(vrp_ts.index, vrp_ts["vrp"], 0,
                     where=vrp_ts["vrp"] < 0, color=PALETTE["red"], alpha=0.5,
                     label="VRP < 0 (vol shock)")
axes[1].axhline(mean_vrp, color=PALETTE["ink"], linestyle="--", linewidth=1,
                label=f"mean {mean_vrp:+.1f}")
panel(axes[1], "Variance risk premium = implied - realised")
axes[1].set_ylabel("vol points"); axes[1].legend(ncol=3, fontsize=8)
gtitle(fig, "The BTC variance risk premium through time (Deribit DVOL + Binance realised)")
save(fig, "35_vrp_timeseries.png"); plt.show()

# %% [markdown]
# The VRP is positive most of the time -- the green dominates -- which is why systematically
# *selling* variance, harvesting the premium, is a crowded and genuinely profitable trade in
# calm markets, and why it blows up spectacularly in the rare red episodes when realised vol
# gaps above the implied that was sold. The premium is compensation for exactly that crash
# exposure; it is not free money, it is paid-for tail insurance flowing from buyers to sellers.
# The percentage of positive days and the mean premium are printed above.
#
# Crypto-specifically: BTC's VRP is larger and more volatile than equities', and the red shocks
# (LUNA, FTX, deleveraging cascades) are more frequent and more violent, so the sell-vol trade in
# crypto carries a heavier tail than in the S&P.
#
# ### Variance swap vs volatility swap: the convexity that bites
#
# A final, practical subtlety. A **variance** swap pays on `realised variance` (vol squared); a
# **volatility** swap pays on `realised vol` itself. Because variance is a *convex* function of
# vol, a variance swap is worth more than a naive "square the vol swap" would suggest, and the
# gap -- the *convexity adjustment* -- grows with vol-of-vol. This is why variance swaps, not vol
# swaps, dominate the market: variance replicates exactly from options (the log-contract
# result), whereas a vol swap requires a model for vol-of-vol to price. The demonstration
# quantifies the convexity gap.

# %%
# --- Convexity: variance-swap fair vol exceeds volatility-swap fair vol --------
# Simulate realised vol outcomes with mean mu_vol and spread (vol-of-vol); compare
# E[sqrt(variance)] (vol swap) to sqrt(E[variance]) (variance swap fair vol).
rng = np.random.default_rng(35)
mu_vol = 0.60
vov_levels = np.linspace(0.0, 0.5, 21)        # vol-of-vol from 0 to 50%
fair_var_vol, fair_vol_vol = [], []
for vov in vov_levels:
    sampled_vol = np.clip(rng.normal(mu_vol, vov * mu_vol, 200000), 1e-3, None)
    var_swap_fair_vol = np.sqrt(np.mean(sampled_vol**2))   # sqrt(E[var])
    vol_swap_fair_vol = np.mean(sampled_vol)               # E[vol]
    fair_var_vol.append(var_swap_fair_vol)
    fair_vol_vol.append(vol_swap_fair_vol)
fair_var_vol = np.array(fair_var_vol); fair_vol_vol = np.array(fair_vol_vol)

fig, ax = plt.subplots(figsize=(9.5, 4.6))
ax.plot(vov_levels * 100, fair_var_vol * 100, color=PALETTE["red"], linewidth=1.6,
        label="variance-swap fair vol = sqrt(E[var])")
ax.plot(vov_levels * 100, fair_vol_vol * 100, color=PALETTE["blue"], linewidth=1.6,
        label="volatility-swap fair vol = E[vol]")
ax.fill_between(vov_levels * 100, fair_vol_vol * 100, fair_var_vol * 100,
                color=PALETTE["amber"], alpha=0.25, label="convexity adjustment")
titled(ax, "Variance swaps cost more than volatility swaps: the convexity adjustment",
       "Both centred on 60% vol. The gap widens with vol-of-vol; it is zero only when vol is certain.")
ax.set_xlabel("vol-of-vol (% of mean vol)"); ax.set_ylabel("fair strike (vol points)")
ax.legend()
save(fig, "35_varswap_convexity.png"); plt.show()

gap_at_max = (fair_var_vol[-1] - fair_vol_vol[-1]) * 100
print(f"At zero vol-of-vol the two swaps agree exactly (gap "
      f"{(fair_var_vol[0]-fair_vol_vol[0])*100:.2f} vol points).")
print(f"At 50% vol-of-vol the variance swap's fair vol exceeds the vol swap's by "
      f"{gap_at_max:.1f} vol points (the convexity premium).")

# %% [markdown]
# At zero vol-of-vol the two swaps agree exactly. The gap widens as vol-of-vol rises -- the
# amber wedge is real money. A desk that hedges a vol-swap exposure with variance swaps, or vice
# versa, must price this convexity or be systematically picked off.
#
# Crypto-specifically: BTC's vol-of-vol is high (we saw it in the calibrated Heston `xi`), so the
# convexity adjustment is materially larger than in equity-index vol, one more reason the crypto
# vol market trades variance, and DVOL is built on the variance (log-contract) replication rather
# than a vol-swap construction.
#
# **The desk-discipline consequence.** The two instruments hedge differently:
# - A variance-swap book is hedged with a static vanilla options strip -- truly model-free, no
#   ongoing vol model required.
# - A volatility-swap book requires a stochastic-vol model (Heston or similar) for the
#   vol-of-vol-dependent hedge ratios, and those ratios change as the surface moves: it is
#   model-*dependent*.
# - The convexity adjustment is the error a desk would commit by naively pricing a vol swap from
#   a variance-swap quote without accounting for the non-linearity. At BTC vol-of-vol levels that
#   error is not trivial.
#
# > **What to look for -- variance swaps and the VRP.**
# > - **Strip-implied vol vs ATM IV**: the strip vol should sit 1-4 vol points *above* ATM IV on
# >   a crypto chain (the skew and wings add variance the ATM point misses). A gap above 8-10
# >   points signals an unusually steep or fat-tailed surface worth investigating.
# > - **VRP in vol points**: the long-run mean BTC VRP has historically run +5 to +15 vol points
# >   in calm regimes. A reading near zero or negative is unusual and often coincides with a
# >   post-crash period where realised spiked and implied has not yet recovered.
# > - **Percentage of days VRP > 0**: above 60% is the typical figure for BTC over long samples,
# >   consistent with the structurally positive premium. If your sample shows this below 55%,
# >   check that the DVOL and realised-vol series are properly aligned in time (the VRP must
# >   compare the *ex-ante* implied to the *ex-post* realised it predicted).
# > - **Convexity gap (var swap minus vol swap fair vol)**: at BTC vol-of-vol levels
# >   ($\xi \approx 3$-4 on this snapshot; xi calibrated to the upper bound, implying Heston's
# >   diffusion is insufficient to capture BTC vol-of-vol), the convexity adjustment is typically
# >   1-5 vol points. A desk that hedges a vol swap with a variance swap (or vice versa) must
# >   price this gap; it is *not* model-free and requires an assumption about vol-of-vol.
#
# > **Key takeaway.** A variance swap pays realised variance minus strike with no path or
# > direction dependence, and its fair strike is read *model-free* from a $1/K^2$-weighted strip
# > of OTM options (the same logic as VIX and DVOL). Implied variance usually exceeds realised (a
# > positive VRP), which sellers earn as tail-risk compensation and which gaps negative in
# > crashes. Variance swaps trump volatility swaps because variance replicates exactly from
# > options, while the vol-swap convexity adjustment requires a vol-of-vol model and is therefore
# > not model-free -- a real desk-discipline gap covered above.

# %% [markdown]
# ## What this module taught, in one paragraph
#
# Volatility is a tradeable asset, and these four sections are four windows onto its price.
# **Gamma scalping** harvests the gap between realised and implied vol as a daily cash flow from
# a delta-hedged option, and showed that the passive buyer fights the variance risk premium
# while the seller earns it. **SVI** compressed a noisy 900-row Deribit chain into five
# interpretable numbers per expiry and made the no-arbitrage conditions (butterfly, calendar)
# visible rather than assumed. **Heston** explained the surface's shape with five dynamic
# parameters and produced realistic vol dynamics, while honestly failing at the short end
# because real volatility is *rough* (we measured Hurst ~ 0.1 on BTC), and the three-line HAR
# model reminded us that simple, leakage-free forecasters are hard to beat. **Variance swaps**
# isolated the premium in its purest, model-free, path-independent form and quantified the
# convexity that makes variance, not volatility, the instrument the market actually trades. The
# throughline is the variance risk premium: it is what gamma scalping experiences, what the
# surface encodes, what Heston's drift implies, and what the variance swap pays.

# %% [markdown]
# ## Further reading and resources
#
# Canonical sources behind every technique in this module. Where a paper is freely
# available as a preprint, the arXiv id is given.
#
# ### Gamma scalping and dynamic hedging
#
# **Carr, P. and Madan, D.** (1998). "Towards a Theory of Volatility Trading." In
# *Volatility: New Estimation Techniques for Pricing Derivatives* (R. Jarrow, ed.),
# Risk Books, 417-427. The foundational treatment of trading realised against implied
# variance and the option-strip replication used in section 35.4.
#
# **Bossu, S., Strasser, E. and Guichard, R.** (2005). "Just What You Need to Know About
# Variance Swaps." JPMorgan Equity Derivatives report. The clearest practitioner
# walkthrough of variance-swap replication and gamma-theta P&L.
#
# **Wilmott, P.** (2006). *Paul Wilmott on Quantitative Finance*, 2nd ed., Wiley. Chapter
# on dynamic hedging and the gamma-theta-vega relationship; the source of the
# `0.5 * gamma * S^2 * (realised - implied)` decomposition.
#
# ### The SVI volatility surface
#
# **Gatheral, J.** (2004). "A Parsimonious Arbitrage-Free Implied Volatility
# Parameterization with Application to the Valuation of Volatility Derivatives."
# Presentation, Global Derivatives & Risk Management, Madrid. The original SVI.
#
# **Gatheral, J. and Jacquier, A.** (2014). "Arbitrage-Free SVI Volatility Surfaces."
# *Quantitative Finance*, 14(1), 59-71. arXiv:1204.0646. The SSVI parametrisation with
# guaranteed no-arbitrage; the no-arbitrage version of the slice-wise fit shown here.
#
# **Gatheral, J.** (2006). *The Volatility Surface: A Practitioner's Guide*. Wiley
# Finance. The standard reference for surface fitting, the density-positivity (butterfly)
# condition and calendar no-arbitrage.
#
# ### Stochastic and rough volatility
#
# **Heston, S.L.** (1993). "A Closed-Form Solution for Options with Stochastic Volatility
# with Applications to Bond and Currency Options." *Review of Financial Studies*, 6(2),
# 327-343. The model and its characteristic-function pricing.
#
# **Albrecher, H., Mayer, P., Schoutens, W. and Tistaert, J.** (2007). "The Little Heston
# Trap." *Wilmott Magazine*, January, 83-92. Why the naive characteristic-function branch
# is numerically unstable and the stable formulation used in this module.
#
# **Dupire, B.** (1994). "Pricing with a Smile." *Risk*, 7(1), 18-20. The local-volatility
# model and the static-fit-vs-dynamics distinction.
#
# **Gatheral, J., Jaisson, T. and Rosenbaum, M.** (2018). "Volatility Is Rough."
# *Quantitative Finance*, 18(6), 933-949. arXiv:1410.3394. The empirical Hurst ~ 0.1
# finding we reproduce on BTC.
#
# **Corsi, F.** (2009). "A Simple Approximate Long-Memory Model of Realized Volatility."
# *Journal of Financial Econometrics*, 7(2), 174-196. The HAR model.
#
# ### Variance swaps and the variance risk premium
#
# **Demeterfi, K., Derman, E., Kamal, M. and Zou, J.** (1999). "More Than You Ever Wanted
# to Know About Volatility Swaps." Goldman Sachs Quantitative Strategies Research Notes.
# The definitive derivation of static replication, the log contract, and the variance-vs-
# volatility-swap convexity adjustment.
#
# **Carr, P. and Wu, L.** (2009). "Variance Risk Premiums." *Review of Financial Studies*,
# 22(3), 1311-1341. The empirical VRP across assets and its interpretation as tail-risk
# compensation.
#
# **CBOE** (2019). *White Paper: Cboe Volatility Index (VIX)*.
# `https://www.cboe.com/tradable_products/vix/` The model-free variance replication
# underlying VIX, the equity analogue of the strip calculation here.
#
# **Deribit.** DVOL Index methodology. `https://www.deribit.com/kb/dvol`
# The BTC model-free 30-day implied-vol index used for the VRP time series; same
# log-contract logic as VIX.
#
# ### Crypto options, empirical
#
# **Alexander, C. and Imeraj, A.** (2023). "Delta Hedging Bitcoin Options with a Smile."
# *Annals of Operations Research*, 334, 297-323. arXiv:2212.00780. Empirical hedging of
# BTC options, directly relevant to the gamma-scalping section.
#
# **Hou, A.J., Wang, W., Chen, C.Y.H. and Härdle, W.K.** (2020). "Pricing Cryptocurrency
# Options." *Journal of Financial Econometrics*, 18(2), 250-279. Stochastic-volatility and
# jump models calibrated to crypto option data.
#
# ### Textbooks
#
# **Gatheral, J.** (2006), above, for the surface and stochastic-vol material.
# **Hull, J.C.** *Options, Futures and Other Derivatives*, 11th ed. (2021), Pearson, for
# the greeks and Black-Scholes foundations assumed throughout.
#
# *Links checked June 2026. arXiv ids and the CBOE / Deribit knowledge-base URLs are
# generally stable; journal access depends on institutional subscription or
# author-deposited preprints.*
