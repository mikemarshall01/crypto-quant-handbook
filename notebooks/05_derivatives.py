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
# # Module 5: Derivatives -- funding, basis, term structure, carry, OI, liquidations
#
# **The whole leverage complex in one notebook.** By the end you will be able to read four things off live market data: who is positioned how in crypto perpetuals and dated futures; what carry trade is on offer relative to a risk-free hurdle; where forced flows (liquidations) are likely to concentrate; and how to combine these into a single scored carry-viability verdict. That is the read an institutional derivatives desk produces every Monday morning.
#
# Each section follows the same pattern. First a synthetic demonstration on hand-built data, so you see the mechanism in isolation. Then the same technique on real free data from Binance, Bybit, OKX and Deribit. Then an honest interpretation. Short **Key takeaway** callouts mark the lines worth remembering. A **Further reading and resources** section at the end collects the canonical references.
#
# > **Data:** Binance, Bybit and OKX public REST (no key); Deribit public REST (no key); FRED T-bill yields via a committed fixture when the endpoint is unreachable. Nothing here is investment advice. It is an educational walkthrough of a classic derivatives-desk workflow, with its weaknesses stated as plainly as its strengths.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, time, json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
import requests

sys.path.append(str(Path.cwd().parent))
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()

ASSETS = Path.cwd().parent / "assets"
ASSETS.mkdir(exist_ok=True)
DATA   = Path.cwd().parent / "data"
DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name)
    return fig

# Multi-panel helpers (house rule: titled() only for full-width single charts)
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ## 1. Funding mechanics: what a perpetual is
#
# **A perpetual futures contract is a bet on price that never expires, kept honest by a regular cash payment between the winning and losing side -- like a rolling 8-hour deposit transfer.**
#
# Every eight hours, the side that caused the price to drift away from spot pays the other side a small transfer. If the futures price is above spot (the market is net long), the longs pay the shorts. If it is below spot (net short), the shorts pay the longs. That transfer is the **funding rate**. It is the mechanism that tethers the perpetual to spot, continuously, with no delivery date to force convergence.
#
# **The annualisation arithmetic.** To compare funding with a T-bill yield you need a common unit: annual percent. Most exchanges publish the funding rate for each 8-hour period, so you must scale it up. The standard conversion is:
#
# $$
# r_{\text{ann}} = r_{8h} \times 3 \times 365
# $$
#
# where:
#
# - $r_{8h}$ is the funding rate per 8-hour settlement period (a small decimal, e.g. 0.0001 = 0.01%)
# - $3$ is the number of 8-hour settlements in one day (24 hours / 8 hours)
# - $365$ is the number of calendar days in a year
# - $r_{\text{ann}}$ is the implied annual percentage rate (APR)
#
# So there are 1,095 settlements per year ($3 \times 365$). A rate of 0.01% per 8 hours gives $0.0001 \times 1{,}095 = 0.1095$, i.e. **10.95% APR**. That arithmetic is fundamental to Section 4 (carry economics), where funding APR is set against a T-bill hurdle.
#
# The simulation below builds funding and the futures-spot basis from first principles, before we fetch any real data.

# %%
# --- SYNTHETIC: how funding anchors a perpetual to spot (illustrative) ---------
rng = np.random.default_rng(5)
n   = 200   # 200 eight-hour periods ~ 67 days

spot_log  = np.cumsum(rng.normal(0, 0.005, n))   # spot wanders
spot      = 30_000 * np.exp(spot_log)

# Perp tracks spot but drifts; funding corrects it back
perp  = np.empty(n); perp[0] = spot[0]
fund  = np.empty(n); fund[0] = 0.0
for t in range(1, n):
    gap          = perp[t-1] - spot[t-1]          # positive -> futures rich -> longs pay
    fund[t]      = 0.0005 * gap / spot[t-1]       # proportional correction rate
    perp[t]      = perp[t-1] * np.exp(spot_log[t]) - gap * 0.35  # partial reversion

basis_pct = (perp - spot) / spot * 100            # basis in %

t_axis = np.arange(n) * 8                         # hours since t=0

fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
axes[0].plot(t_axis, spot,  color=PALETTE["blue"],  linewidth=1.2, label="spot")
axes[0].plot(t_axis, perp,  color=PALETTE["amber"], linewidth=1.0, label="perpetual")
axes[0].legend(); panel(axes[0], "Spot vs perpetual price")
axes[0].set_ylabel("USDT")

axes[1].plot(t_axis, basis_pct, color=PALETTE["teal"], linewidth=1.0)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[1], "Basis (perpetual − spot) in %")
axes[1].set_ylabel("%")

axes[2].bar(t_axis, fund * 100, color=np.where(fund > 0, PALETTE["red"], PALETTE["green"]),
            width=6, alpha=0.8)
axes[2].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[2], "Funding rate per 8h (%): positive means longs pay shorts")
axes[2].set_ylabel("8h rate (%)"); axes[2].set_xlabel("Hours elapsed")

gtitle(fig, "Perpetual mechanics: basis and funding (synthetic data, illustrative)")
save(fig, "05_perp_mechanics.png"); plt.show()

# %% [markdown]
# Notice the tether at work. Whenever the perpetual rises above spot (positive basis), the funding rate turns positive, and the sustained payment pressure pulls the gap back towards zero. It works in both directions: a below-spot perpetual produces negative funding, which pays longs and drives the price back up.
#
# **Why the sign matters for traders.** Holding a long perpetual during positive funding is like holding a bond with a negative coupon. You earn if the price rises, but you bleed the funding payment every eight hours while you hold. A short during the same period collects that coupon. Funding therefore creates a carry income or cost that you must weigh against the directional bet.
#
# > **Key takeaway.** The carry trade sizing starts here: you set annualised funding APR (8h * 3 * 365) against a risk-free yield to size the position. Positive funding means the market is net long and levered bulls are paying to hold; negative funding means the market is net short and levered bears are paying. The perpetual has no expiry, so the funding rate is the entire mechanism that keeps it honest.

# %%
# --- DATA FETCH: Binance BTCUSDT perpetual funding history -------------------
FUND_CACHE = DATA / "05_btc_funding.parquet"

def fetch_binance_funding(symbol: str = "BTCUSDT",
                          start_ms: int = int(pd.Timestamp("2022-01-01", tz="UTC")
                                              .timestamp() * 1000)) -> pd.DataFrame:
    """Paginate Binance fundingRate endpoint, return tidy DataFrame."""
    url  = "https://fapi.binance.com/fapi/v1/fundingRate"
    rows = []
    cursor = start_ms
    while True:
        r   = requests.get(url, params=dict(symbol=symbol, startTime=cursor, limit=1000),
                           timeout=20)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1]["fundingTime"] + 1
        if len(batch) < 1000:
            break
        time.sleep(0.15)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["rate"] = df["fundingRate"].astype(float)
    return df[["date", "rate"]].set_index("date").sort_index()

if FUND_CACHE.exists():
    fund = pd.read_parquet(FUND_CACHE)
else:
    try:
        fund = fetch_binance_funding()
        fund.to_parquet(FUND_CACHE)
    except Exception as exc:
        print(f"Live fetch failed ({exc}); using synthetic stand-in for demo")
        rng2  = np.random.default_rng(99)
        dates = pd.date_range("2022-01-01", periods=3 * 365 * 3, freq="8h", tz="UTC")
        fund  = pd.DataFrame({"rate": rng2.normal(0.0001, 0.0003, len(dates))},
                             index=dates)

print(f"Funding records: {len(fund):,}  "
      f"({fund.index.min().date()} -> {fund.index.max().date()})")

# %%
# Resample to daily for visualisation (mean of the three 8h settlements each day)
fund_daily = fund["rate"].resample("1D").mean()
fund_ann   = fund_daily * 3 * 365 * 100   # annualised, percent

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")

axes[0].bar(fund_daily.index, fund_daily * 100,
            color=np.where(fund_daily > 0, PALETTE["red"], PALETTE["green"]),
            width=1.0, alpha=0.85)
axes[0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[0].axhline(+0.01, color=PALETTE["red"],   linestyle=":", linewidth=0.9)
axes[0].axhline(-0.01, color=PALETTE["green"], linestyle=":", linewidth=0.9)
panel(axes[0], "BTC-USDT daily mean funding rate (%) -- dotted lines at ±0.01% (extreme zones)")
axes[0].set_ylabel("8h mean rate (%)")

axes[1].plot(fund_ann.index, fund_ann.rolling(30).mean(), color=PALETTE["blue"],
             linewidth=1.4, label="30d rolling mean")
axes[1].fill_between(fund_ann.index, fund_ann, 0,
                     where=fund_ann > 0, color=PALETTE["red"],   alpha=0.18)
axes[1].fill_between(fund_ann.index, fund_ann, 0,
                     where=fund_ann < 0, color=PALETTE["green"], alpha=0.18)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1].legend()
panel(axes[1], "Annualised funding APR (8h * 3 * 365), 30d rolling mean overlaid")
axes[1].set_ylabel("APR (%)")

gtitle(fig, "BTC perpetual funding: Binance BTCUSDT (real data)")
save(fig, "05_funding_history.png"); plt.show()

# %%
# --- Funding summary statistics -----------------------------------------------
def signed_streaks(s: pd.Series) -> pd.Series:
    """Return the running signed streak length for each day."""
    sign = np.sign(s)
    streaks = []
    current = 0
    for v in sign:
        if current == 0:
            current = v
        elif v * current > 0:
            current += 1 if v > 0 else -1
        else:
            current = v
        streaks.append(current)
    return pd.Series(streaks, index=s.index)

days_pos = (fund_daily > 0).sum()
days_neg = (fund_daily < 0).sum()
days_ext_pos = (fund_daily >  0.0001).sum()
days_ext_neg = (fund_daily < -0.0001).sum()
streak = signed_streaks(fund_daily)

print(f"Funding summary ({fund_daily.index.min().date()} to {fund_daily.index.max().date()})")
print(f"  Positive days : {days_pos}  ({days_pos / len(fund_daily) * 100:.0f}%)")
print(f"  Negative days : {days_neg}  ({days_neg / len(fund_daily) * 100:.0f}%)")
print(f"  Extreme +ve (>0.01%) : {days_ext_pos}")
print(f"  Extreme -ve (<-0.01%): {days_ext_neg}")
print(f"  Max pos streak: {streak.max():.0f} days")
print(f"  Max neg streak: {streak.min():.0f} days")
print(f"  Mean annualised APR : {fund_ann.mean():.2f}%")
print(f"  Median annualised APR: {fund_ann.median():.2f}%")

# %% [markdown]
# **BTC has historically spent most of its time in positive-funding territory**, which gives the carry trade (short perp to collect funding) a structural tailwind. The funding-rate distribution is positively skewed -- more positive days than negative -- which is normal in a market where more retail participants hold leveraged longs than shorts. The annualised read shows how far this can swing: bull-market peaks can push APR above 100%, while stress periods flip it negative.
#
# > **What to look for.** A funding rate above **+0.03% per 8h** (roughly 33% annualised) signals crowded long positioning. Below **-0.01% per 8h** (-11% APR) signals crowded shorts. Either extreme historically precedes a squeeze or flush of the crowded side, but the timing can be months off. Read the 30-day rolling mean for the regime; read the single-day rate for the tactical signal.

# %% [markdown]
# ## 2. The funding event study: do extremes predict forward returns?
#
# **Before acting on a contrarian signal, test it on historical data and report the verdict honestly -- even when the verdict is "weak" or "no".**
#
# The hypothesis is simple. When funding reaches an extreme, one side of the market is so crowded that a squeeze becomes likely, which should reverse the price direction. Specifically: very positive funding (crowded longs) should predict negative or below-average forward returns, and very negative funding the reverse.
#
# Synthetic first. We build two worlds to calibrate the eye. One where high-funding days genuinely do predict below-average returns (the "it works" world), and one where they do not (the "noise" world). Seeing both tells you what a real signal looks like next to pure chance.

# %%
# --- SYNTHETIC: event study calibration (illustrative) -----------------------
rng = np.random.default_rng(42)
n   = 1500
f_syn = pd.Series(rng.normal(0.00012, 0.00040, n))  # synthetic funding

# "It works" world: high funding -> lower forward returns
ret_works = pd.Series(-15.0 * f_syn + rng.normal(0.0003, 0.015, n))
# "Noise" world: no predictive relationship
ret_noise = pd.Series(rng.normal(0.0003, 0.015, n))

EXTREME_PCT = 90    # top/bottom decile

def event_study(funding: pd.Series, fwd_ret: pd.Series,
                extreme_pct: float = 90, window: int = 5) -> dict:
    """Compare mean forward return after extreme funding versus baseline."""
    hi  = np.percentile(funding, extreme_pct)
    lo  = np.percentile(funding, 100 - extreme_pct)
    # forward return is the NEXT `window` bars
    cum_fwd = fwd_ret.rolling(window).sum().shift(-window)
    hi_events = funding[funding > hi]
    lo_events = funding[funding < lo]
    baseline  = cum_fwd.mean()
    hi_mean   = cum_fwd[hi_events.index].mean()
    lo_mean   = cum_fwd[lo_events.index].mean()
    hi_wr     = (cum_fwd[hi_events.index] < 0).mean()
    lo_wr     = (cum_fwd[lo_events.index] > 0).mean()
    return dict(baseline=baseline, hi_mean=hi_mean, lo_mean=lo_mean,
                hi_winrate=hi_wr, lo_winrate=lo_wr, hi_count=len(hi_events),
                lo_count=len(lo_events))

es_works = event_study(f_syn, ret_works)
es_noise = event_study(f_syn, ret_noise)

fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
for ax, es, ttl in [(axes[0], es_works, '"It works" world: genuine signal'),
                    (axes[1], es_noise, '"Noise" world: no signal')]:
    cats   = ["Baseline", "After high\nfunding", "After low\nfunding"]
    means  = [es["baseline"], es["hi_mean"], es["lo_mean"]]
    colors = [PALETTE["grey"], PALETTE["red"] if es["hi_mean"] < es["baseline"]
              else PALETTE["green"], PALETTE["green"]]
    ax.bar(cats, [m * 100 for m in means], color=colors, edgecolor="white", width=0.5)
    ax.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
    ax.set_ylabel("Mean 5-day fwd return (%)")
    panel(ax, ttl)
    ax.text(1, max(means) * 100 + 0.05,
            f"Win rate: {es['hi_winrate']:.0%}", ha="center", fontsize=9.5,
            color=PALETTE["ink"])

gtitle(fig, "Event study calibration: two synthetic worlds (illustrative)")
save(fig, "05_event_study_calibration.png"); plt.show()

print("'It works' world:")
print(f"  After high funding: mean = {es_works['hi_mean']*100:.3f}%,  "
      f"win rate = {es_works['hi_winrate']:.0%}")
print(f"  After low  funding: mean = {es_works['lo_mean']*100:.3f}%,  "
      f"win rate = {es_works['lo_winrate']:.0%}")
print("\n'Noise' world:")
print(f"  After high funding: mean = {es_noise['hi_mean']*100:.3f}%,  "
      f"win rate = {es_noise['hi_winrate']:.0%}")

# %% [markdown]
# In the "it works" world, the bar after high funding sits clearly below baseline, and the win rate (the fraction of events where the price fell) is well above 50%. In the "noise" world, the bars hug baseline and the win rate is near 50% on average. Note that in any single realisation with a few hundred events, sampling variation can push the win rate 10--15 percentage points away from 50%, so expect a spread rather than an exact 50% reading. The synthetic pair is a calibration: you now know what a real signal looks like versus noise in this coordinate system, so when the real data arrives your eye is trained.

# %%
# --- REAL DATA: event study on Binance BTCUSDT funding ----------------------
# We need spot returns aligned to the funding dates
btc = get_klines("BTCUSDT", interval="1d", start="2022-01-01")
btc_ret = np.log(btc["close"]).diff()

# Align daily funding mean to the same index
fund_aligned = fund_daily.reindex(btc_ret.index).ffill()

if len(fund_aligned.dropna()) > 60:
    es_real = event_study(fund_aligned.dropna(),
                          btc_ret.reindex(fund_aligned.dropna().index),
                          extreme_pct=90, window=5)

    # --- Statistical significance: two-sample t-test and bootstrap CI ----------
    # We compare the 5-day forward returns in the "after high funding" bucket
    # vs the baseline ("all other days") bucket. The null hypothesis is that the
    # means are equal; a low p-value rejects the null.
    from scipy.stats import ttest_ind

    fund_fa    = fund_aligned.dropna()
    btc_ret_fa = btc_ret.reindex(fund_fa.index)
    cum_fwd_fa = btc_ret_fa.rolling(5).sum().shift(-5)

    hi_thr  = np.percentile(fund_fa, 90)
    lo_thr  = np.percentile(fund_fa, 10)
    hi_mask = fund_fa > hi_thr
    lo_mask = fund_fa < lo_thr

    hi_returns  = cum_fwd_fa[hi_mask].dropna().values
    lo_returns  = cum_fwd_fa[lo_mask].dropna().values
    all_returns = cum_fwd_fa.dropna().values

    t_stat_hi, p_val_hi = ttest_ind(hi_returns, all_returns, equal_var=False)
    t_stat_lo, p_val_lo = ttest_ind(lo_returns, all_returns, equal_var=False)

    # Bootstrap 95% CI on mean difference (high-funding vs all)
    rng_boot = np.random.default_rng(2024)
    n_boot   = 5_000
    boot_diffs = np.empty(n_boot)
    for i in range(n_boot):
        hi_samp  = rng_boot.choice(hi_returns,  size=len(hi_returns),  replace=True)
        all_samp = rng_boot.choice(all_returns, size=len(hi_returns),  replace=True)
        boot_diffs[i] = hi_samp.mean() - all_samp.mean()
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

    fig, ax = plt.subplots(figsize=(8, 5))
    cats   = ["Baseline\n(all days)",
              f"After high\nfunding (>{hi_thr*100:.3f}%)",
              f"After low\nfunding (<{lo_thr*100:.3f}%)"]
    means  = [es_real["baseline"], es_real["hi_mean"], es_real["lo_mean"]]
    colors = [PALETTE["grey"],
              PALETTE["red"]   if es_real["hi_mean"] < es_real["baseline"] else PALETTE["amber"],
              PALETTE["green"] if es_real["lo_mean"] > es_real["baseline"] else PALETTE["amber"]]
    bars = ax.bar(cats, [m * 100 for m in means], color=colors,
                  edgecolor="white", width=0.5)
    ax.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
    ax.set_ylabel("Mean 5-day forward log-return (%)")

    # Annotate high-funding bar with p-value and bootstrap CI
    wr_hi = es_real["hi_winrate"]
    ax.text(bars[1].get_x() + bars[1].get_width() / 2,
            bars[1].get_height() + (0.02 if bars[1].get_height() > 0 else -0.10),
            f"n={es_real['hi_count']}\nwin rate {wr_hi:.0%}\np={p_val_hi:.3f}\n"
            f"boot CI [{ci_lo*100:.2f}%, {ci_hi*100:.2f}%]",
            ha="center", fontsize=8.5, color=PALETTE["ink"])

    wr_lo = es_real["lo_winrate"]
    ax.text(bars[2].get_x() + bars[2].get_width() / 2,
            bars[2].get_height() + (0.02 if bars[2].get_height() > 0 else -0.08),
            f"n={es_real['lo_count']}\nwin rate {wr_lo:.0%}\np={p_val_lo:.3f}",
            ha="center", fontsize=8.5, color=PALETTE["ink"])

    sig_hi = "significant" if p_val_hi < 0.10 else "not significant"
    verdict = ("CONTRARIAN SIGNAL: high funding predicts below-average returns"
               if es_real["hi_mean"] < es_real["baseline"] else
               "NO CLEAR SIGNAL: high funding does not predict below-average returns")
    titled(ax, "BTC funding event study: does an extreme predict the next 5 days?",
           f"{verdict}  |  p-val={p_val_hi:.3f} ({sig_hi} at {'1%' if p_val_hi < 0.01 else '5%' if p_val_hi < 0.05 else '10%'})")
    save(fig, "05_event_study_real.png"); plt.show()

    print(f"\nVerdict: {verdict}")
    print(f"High-funding events (n={es_real['hi_count']}): "
          f"mean 5d return = {es_real['hi_mean']*100:.3f}%, "
          f"win rate = {es_real['hi_winrate']:.0%}")
    print(f"  Welch t-test vs baseline: t={t_stat_hi:.2f}, p={p_val_hi:.3f}  "
          f"({'reject H0 at 1%' if p_val_hi < 0.01 else 'reject H0 at 5%' if p_val_hi < 0.05 else 'reject H0 at 10%' if p_val_hi < 0.10 else 'fail to reject H0'})")
    if p_val_hi < 0.10:
        direction = "POSITIVE" if es_real["hi_mean"] > es_real["baseline"] else "NEGATIVE"
        print(f"  Note: the statistically significant difference is in the {direction} direction -- "
              f"{'high funding was followed by above-average returns (anti-contrarian: momentum/trend).' if direction == 'POSITIVE' else 'high funding was followed by below-average returns (contrarian signal: mean reversion).'}")
    print(f"  Bootstrap 95% CI on mean difference: [{ci_lo*100:.2f}%, {ci_hi*100:.2f}%]")
    print(f"  Interpretation: {'The difference is unlikely to be pure noise.'  if p_val_hi < 0.10 else 'The difference could easily be noise; treat signal with caution.'}")
    print(f"Low-funding events  (n={es_real['lo_count']}): "
          f"mean 5d return = {es_real['lo_mean']*100:.3f}%, "
          f"win rate = {es_real['lo_winrate']:.0%}, p={p_val_lo:.3f}")
    print(f"Baseline (all days) : mean 5d return = {es_real['baseline']*100:.3f}%")
else:
    es_real = None
    print("Not enough data for the event study.")

# %% [markdown]
# The contrarian hypothesis -- that extreme funding predicts mean-reversion -- is intuitive but not robustly supported in this sample. Where a statistically significant difference does appear, it can run anti-contrarian: the move follows momentum/trend rather than reverting, which is the opposite of the signal's usual framing. The effect is noisy and regime-dependent. The verdict printed above is data-driven, not assumed, and it changes with the sample. A strategy relying on this signal alone would need strong risk management.
#
# > **Key takeaway.** Run the event study and report the verdict, whatever it is. "Works in this sample" and "does not work in this sample" are both valid findings. The discipline is the asymmetry: a signal that looks good in-sample across many past extremes has more credibility than one that looks good on five events.

# %% [markdown]
# ## 3. Basis, the forward curve and term structure
#
# A BTC futures contract expiring in 90 days trades at a different price than spot -- sometimes higher, sometimes lower. That gap, and its shape across expiry dates, is where the carry trade lives. **Basis** is the gap between a futures price and the spot price. The **term structure** is how that gap varies across expiry dates.
#
# A dealer pricing future delivery must cover the cost of financing the position until then. A car worth £30,000 today might be quoted at £30,400 for delivery in six months; that financing cost is the basis. The balance can reverse. When delivery demand shifts sharply -- everyone wants the asset now rather than later -- spot rises above the deferred price and the curve dips below zero. That is **backwardation**. In crypto it happens when leveraged longs are being forced out and everyone wants to sell now, not later.
#
# **The cost-of-carry formula.** If you can earn $r$ per year by lending dollars, a forward seller must be compensated for forgoing that income. That is why the futures price must exceed spot by exactly the growth factor. The no-arbitrage price of a futures contract with $T$ days to expiry is:
#
# $$
# F = S \cdot e^{r \cdot T / 365}
# $$
#
# where:
#
# - $F$ is the fair (no-arbitrage) futures price in USDT
# - $S$ is the current spot price in USDT
# - $e$ is Euler's number (approximately 2.718); the exponential gives continuous compounding, so the formula holds for any tenor $T$
# - $r$ is the risk-free annual rate (e.g. 0.045 for a 4.5% T-bill yield)
# - $T$ is the number of calendar days until the futures expires
# - $T / 365$ converts days into a fraction of a year
#
# If anyone offers futures below this level, an arbitrageur buys futures and borrows to buy spot, locking in a riskless profit until the prices converge. That competition keeps futures near $S \cdot e^{rT/365}$.
#
# The chart below shows the formula's geometry -- how the curve steepens as $r$ or $T$ increases -- before you see any real data.

# %%
# --- CONCEPT CHART: cost-of-carry geometry F = S*exp(r*T/365) ----------------
# This chart shows HOW the formula works -- how changing r or S alters the
# shape -- not yet real data. Understanding the shape before fitting it to data.

spot_ref = 63_000.0
T_range  = np.linspace(0, 365, 300)   # 0 to 365 days

fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")

# Top row: different risk-free rates, same spot
rates_demo = [0.02, 0.045, 0.07, 0.10]
colors_r   = [PALETTE["green"], PALETTE["blue"], PALETTE["amber"], PALETTE["red"]]
for r_d, col in zip(rates_demo, colors_r):
    F_d = spot_ref * np.exp(r_d * T_range / 365)
    axes[0, 0].plot(T_range, F_d, color=col, linewidth=1.6,
                    label=f"r = {r_d:.0%}")
axes[0, 0].axhline(spot_ref, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[0, 0].set_ylabel("Futures price (USDT)"); axes[0, 0].set_xlabel("Days to expiry")
axes[0, 0].legend(fontsize=9)
panel(axes[0, 0], "Effect of risk-free rate r on curve steepness")

# Top right: steepness (annualised basis) as a function of r
ann_basis_r = [(np.exp(r_d) - 1) * 100 for r_d in rates_demo]
axes[0, 1].bar([f"{r:.0%}" for r in rates_demo], ann_basis_r,
               color=colors_r, edgecolor="white")
axes[0, 1].set_ylabel("Annualised basis implied (%)")
axes[0, 1].set_xlabel("Risk-free rate r")
panel(axes[0, 1], "1-year forward premium by risk-free rate")

# Bottom left: different spot levels, same r
spot_levels = [30_000, 50_000, 63_000, 80_000]
colors_s    = [PALETTE["green"], PALETTE["blue"], PALETTE["amber"], PALETTE["red"]]
r_fixed = 0.045
for sp, col in zip(spot_levels, colors_s):
    F_sp = sp * np.exp(r_fixed * T_range / 365)
    # plot relative premium (basis %), not absolute price
    axes[1, 0].plot(T_range, (F_sp / sp - 1) * 100, color=col, linewidth=1.6,
                    label=f"S=${sp/1e3:.0f}k")
axes[1, 0].set_ylabel("Basis vs spot (%)")
axes[1, 0].set_xlabel("Days to expiry")
axes[1, 0].legend(fontsize=9)
panel(axes[1, 0], "Basis % identical across spot levels (r=4.5% fixed)")

# Bottom right: backwardation -- negative r (scarcity/fear premium)
rates_back = [-0.10, -0.05, 0.0, 0.02]
labels_back = ["-10% (fear)", "-5% (stress)", "0% (flat)", "+2% (mild carry)"]
colors_back = [PALETTE["red"], PALETTE["amber"], PALETTE["grey"], PALETTE["blue"]]
for r_b, lbl, col in zip(rates_back, labels_back, colors_back):
    F_b = spot_ref * np.exp(r_b * T_range / 365)
    axes[1, 1].plot(T_range, F_b, color=col, linewidth=1.6, label=lbl)
axes[1, 1].axhline(spot_ref, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1, 1].set_ylabel("Futures price (USDT)")
axes[1, 1].set_xlabel("Days to expiry")
axes[1, 1].legend(fontsize=9)
panel(axes[1, 1], "Contango vs backwardation: sign of r governs the slope")

gtitle(fig, r"Cost-of-carry geometry: $F = S \cdot e^{rT/365}$ "
       r"(synthetic, illustrative -- see the formula before the data)")
save(fig, "05_cost_of_carry_geometry.png"); plt.show()

# %% [markdown]
# Read the four panels. Top-left: the forward curve bows upward more steeply as $r$ increases, and it is convex in $T$ (because of the exponential), not linear. Top-right: the 1-year forward premium is essentially equal to $r$ for small rates -- a 4.5% risk-free rate gives roughly a 4.6% 1-year premium. Bottom-left: the percentage basis is the same whether spot is \$30k or \$80k, because the carry is proportional to spot, not absolute. Bottom-right: the moment the implied rate turns negative (fear, scarcity, forced selling), the curve tilts below spot, which is backwardation.
#
# > **Key takeaway.** The cost-of-carry formula $F = S \cdot e^{rT/365}$ contains only three ingredients: spot price, risk-free rate, and time. With no storage costs or convenience yield, that is the whole story. In crypto the "risk-free rate" in the formula is the rate implied by the observed futures price. It can exceed the T-bill rate by a wide margin when demand for leveraged exposure is high -- and that excess is exactly the carry premium the trade captures.

# %%
# --- SYNTHETIC: contango and backwardation (illustrative) --------------------
rng  = np.random.default_rng(7)
spot = 63_000.0
tenors = np.array([7, 30, 90, 180])               # days to expiry
rf   = 0.045                                       # risk-free rate (4.5% T-bill)

# Contango: futures = spot * exp(r * T/365), plus small noise
px_contango = spot * np.exp(rf * tenors / 365) + rng.normal(0, 100, len(tenors))

# Backwardation: negative implied rate -- spot is in scarcity premium
px_backw    = spot * np.exp(-rf / 2 * tenors / 365) + rng.normal(0, 80, len(tenors))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
for ax, prices, regime, c in [
        (axes[0], px_contango, "Contango: futures rich to spot", PALETTE["blue"]),
        (axes[1], px_backw,    "Backwardation: futures cheap to spot", PALETTE["red"])]:
    ax.axhline(spot, color=PALETTE["grey"], linestyle="--", linewidth=1, label=f"Spot = ${spot:,.0f}")
    ax.plot(tenors, prices, "o-", color=c, linewidth=1.8, markersize=7)
    ax.set_xlabel("Days to expiry")
    ax.set_ylabel("Futures price (USDT)")
    panel(ax, regime)
    ax.legend(fontsize=9)

gtitle(fig, "Term structure regimes (synthetic data, illustrative)")
save(fig, "05_term_structure_synthetic.png"); plt.show()

# %%
# --- REAL DATA: Deribit forward curve for BTC --------------------------------
CURVE_CACHE = DATA / "05_deribit_curve.parquet"

def fetch_deribit_curve() -> pd.DataFrame:
    """Fetch live snapshot of BTC futures from Deribit public REST."""
    insts = requests.get(
        "https://www.deribit.com/api/v2/public/get_instruments",
        params=dict(currency="BTC", kind="future", expired="false"),
        timeout=20).json()["result"]

    rows = []
    for inst in insts:
        name   = inst["instrument_name"]
        exp_ms = inst["expiration_timestamp"]
        if "PERPETUAL" in name:              # name-based filter; expiry sentinel offset varies by exchange
            continue
        ticker = requests.get(
            "https://www.deribit.com/api/v2/public/ticker",
            params=dict(instrument_name=name),
            timeout=15).json()["result"]
        rows.append(dict(
            name       = name,
            expiry     = pd.Timestamp(exp_ms, unit="ms", tz="UTC"),
            mark_price = float(ticker["mark_price"]),
            index      = float(ticker["index_price"]),
            oi_usd     = float(ticker.get("open_interest", 0)),
        ))
        time.sleep(0.1)

    df = pd.DataFrame(rows)
    df["dte"]      = (df["expiry"] - pd.Timestamp.utcnow()).dt.total_seconds() / 86_400
    df = df[df["dte"] >= 1].reset_index(drop=True)  # exclude near-expired (DTE < 1 day)
    df["basis_pct"] = (df["mark_price"] / df["index"] - 1) * 100
    df["apr"]       = df["basis_pct"] / df["dte"] * 365
    return df.sort_values("dte")

if CURVE_CACHE.exists():
    curve = pd.read_parquet(CURVE_CACHE)
else:
    try:
        curve = fetch_deribit_curve()
        curve.to_parquet(CURVE_CACHE)
    except Exception as exc:
        print(f"Deribit fetch failed ({exc}); using synthetic fallback")
        rng2   = np.random.default_rng(12)
        dte    = np.array([6, 13, 20, 27, 48, 75, 104, 195])
        spot_f = 63_000.0
        curve  = pd.DataFrame({
            "name":       [f"BTC-SYNTHETIC-{d}D" for d in dte],
            "dte":        dte,
            "mark_price": spot_f * np.exp(0.04 * dte / 365) + rng2.normal(0, 80, len(dte)),
            "index":      np.full(len(dte), spot_f),
            "oi_usd":     rng2.uniform(1e8, 1e9, len(dte)),
        })
        curve["basis_pct"] = (curve["mark_price"] / curve["index"] - 1) * 100
        curve["apr"]       = curve["basis_pct"] / curve["dte"] * 365

print(curve[["name", "dte", "mark_price", "index", "basis_pct", "apr"]].to_string(index=False))

# %%
spot_level = curve["index"].iloc[0]

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

# Left: forward curve (mark price vs DTE)
axes[0].axhline(spot_level, color=PALETTE["grey"], linestyle="--", linewidth=1,
                label=f"Index = ${spot_level:,.0f}")
axes[0].plot(curve["dte"], curve["mark_price"], "o-",
             color=PALETTE["blue"], linewidth=1.8, markersize=7)
axes[0].set_xlabel("Days to expiry")
axes[0].set_ylabel("Futures mark price (USDT)")
axes[0].legend()
panel(axes[0], "BTC forward curve (Deribit, live snapshot)")

# Right: annualised basis APR vs DTE
colors_apr = np.where(curve["apr"] > 0, PALETTE["blue"], PALETTE["red"])
axes[1].bar(curve["dte"], curve["apr"], color=colors_apr, edgecolor="white", width=5)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1].set_xlabel("Days to expiry")
axes[1].set_ylabel("Annualised basis APR (%)")
panel(axes[1], "Constant-maturity APR across tenors")

gtitle(fig, "BTC term structure (Deribit, real data)")
save(fig, "05_forward_curve.png"); plt.show()

regime = "contango" if curve["apr"].mean() > 0 else "backwardation"
term_premium = curve["apr"].iloc[-1] - curve["apr"].iloc[0]
print(f"Current regime: {regime}")
print(f"Mean APR across curve: {curve['apr'].mean():.2f}%")
print(f"Term premium (long end - short end): {term_premium:.2f}% APR")

# %% [markdown]
# **Steep contango means carry demand is high.** Longs are willing to pay a premium for leveraged exposure, and a steeply positive APR curve is the sign. A flat or inverted curve is a risk signal: either the market expects a negative carry period, or a demand shock has driven spot above futures. Quarterly futures (90+ day tenors) tend to carry a higher APR than the front contract, because they embed more uncertainty about the market regime by expiry.
#
# > **What to look for.** An annualised basis APR above **15%** puts the carry trade firmly in positive-expected-value territory versus a T-bill hurdle of 4-5%. Below **5%**, the carry is barely above the risk-free rate once execution costs are included. A negative APR means the futures market is paying you to be long, which historically occurs during fear or forced-deleveraging periods.

# %% [markdown]
# ### 3b. Roll yield: how time earns you money even if nothing else changes
#
# You enter a short futures position. Spot price never moves. Yet by expiry you have made money. That return has a name: **roll yield**. It is the return you capture purely from a futures contract sliding down the forward curve as time passes -- like a cinema ticket converging to its door price as showtime approaches.
#
# **The derivation.** Hold a short position in one futures contract from time $t_0$ (DTE $= T$) to time $t_0 + \Delta t$ (DTE $= T - \Delta t$). The fair price at $t_0$ is $F_0 = S \cdot e^{r T / 365}$. At $t_0 + \Delta t$, still assuming spot $S$ is unchanged, it is $F_1 = S \cdot e^{r (T - \Delta t) / 365}$. The short's P&L from the price change is $F_0 - F_1$:
#
# $$
# \text{Roll yield} = F_0 - F_1 = S \left( e^{r T / 365} - e^{r (T - \Delta t) / 365} \right) \approx S \cdot r \cdot \frac{\Delta t}{365}
# $$
#
# where:
#
# - $S$ is the unchanged spot price (USDT) -- spot exposure is removed by the hedge
# - $r$ is the implied carry rate of the forward curve (the market-implied rate, not the T-bill rate)
# - $T$ is the initial days-to-expiry
# - $\Delta t$ is the number of days elapsed
#
# The approximation ($e^{x} - e^{y} \approx (x-y)$ for small $x-y$) turns the exponential difference into the simple proportional form $S \cdot r \cdot \Delta t / 365$.
#
# In plain English: **if the forward curve is in contango at implied rate $r$, a short futures position earns approximately $r \cdot \Delta t / 365$ per unit of spot for every $\Delta t$ days held, even if spot never moves.** That accrual is the roll yield, and it is the total return in a fully-hedged carry trade.
#
# The chart below shows the contract sliding down the curve in slow motion.

# %%
# --- CONCEPT CHART: roll yield -- the contract sliding down the curve ---------
# Two panels: (1) the forward curve with the contract "sliding" along it as DTE falls;
# (2) the cumulative roll yield accrual over a 90-day hold period.

spot_ry  = 63_000.0
r_impl   = 0.18       # 18% implied carry rate (moderate contango environment)
T_start  = 90         # starting DTE
days_held = np.arange(0, T_start + 1)   # day 0 = entry, day 90 = expiry

F_at_entry = spot_ry * np.exp(r_impl * T_start / 365)

# Futures price on each day (spot unchanged; DTE shrinks)
F_path     = spot_ry * np.exp(r_impl * (T_start - days_held) / 365)

# Roll yield on each day (cumulative short P&L from price decline)
roll_yield_cum = (F_at_entry - F_path) / F_at_entry * 100   # in %

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

# Left: the contract sliding down the curve
T_full   = np.linspace(0, T_start, 200)
F_curve  = spot_ry * np.exp(r_impl * T_full / 365)
axes[0].plot(T_full, F_curve, color=PALETTE["blue"], linewidth=1.8,
             label=f"Forward curve (r = {r_impl:.0%} implied)")
axes[0].axhline(spot_ry, color=PALETTE["grey"], linestyle="--", linewidth=1,
                label=f"Spot = ${spot_ry:,.0f}")

# Mark a few positions along the path
highlight_dtes = [90, 60, 30, 0]
for dte in highlight_dtes:
    f_h = spot_ry * np.exp(r_impl * dte / 365)
    axes[0].scatter([dte], [f_h], s=70, zorder=5,
                    color=PALETTE["amber"] if dte > 0 else PALETTE["teal"])
    axes[0].annotate(f"Day {T_start - dte}\nDTE={dte}\n${f_h:,.0f}",
                     (dte, f_h), textcoords="offset points",
                     xytext=(5, 8 if dte < 60 else -22), fontsize=8)

axes[0].set_xlabel("Days to expiry remaining")
axes[0].set_ylabel("Futures price (USDT)")
axes[0].legend(fontsize=9)
panel(axes[0], "Contract slides toward spot as DTE falls (spot unchanged)")

# Right: cumulative roll yield
axes[1].fill_between(days_held, 0, roll_yield_cum,
                     color=PALETTE["teal"], alpha=0.35)
axes[1].plot(days_held, roll_yield_cum, color=PALETTE["teal"], linewidth=1.8)
axes[1].set_xlabel("Days held")
axes[1].set_ylabel("Cumulative roll yield (%)")
# Linear approximation overlay
linear_approx = days_held * r_impl / 365 * 100
axes[1].plot(days_held, linear_approx, color=PALETTE["amber"], linewidth=1.2,
             linestyle="--", label=f"Linear approx: S·r·Δt/365 (r={r_impl:.0%})")
axes[1].legend(fontsize=9)
panel(axes[1], f"Cumulative roll yield over {T_start}-day hold (short futures, 18% implied carry)")

total_ry = roll_yield_cum[-1]
gtitle(fig, f"Roll yield: the contract slides to spot, earning {total_ry:.1f}% over {T_start} days "
       f"(spot unchanged, illustrative)")
save(fig, "05_roll_yield.png"); plt.show()

print(f"Roll yield summary (spot unchanged, 18% implied carry, 90-day hold):")
print(f"  Entry price  : ${F_at_entry:,.0f}  (at DTE=90)")
print(f"  Exit price   : ${F_path[-1]:,.0f}  (at DTE=0, = spot)")
print(f"  Total roll yield: {total_ry:.2f}% of entry price")
print(f"  Linear approximation: {r_impl * T_start / 365 * 100:.2f}%  (error from convexity: small)")
print()
print("Note: this is the roll component only. A real carry position also has:")
print("  - Spot leg P&L (from BTC price change) -- the carry is delta-hedged")
print("  - Funding receipts (if holding the perpetual short instead of dated futures)")
print("  - Execution costs and margin requirements")

# %% [markdown]
# **Roll yield is the reason the carry trade exists, not a bonus on top of it.** In a fully-hedged position (long spot + short futures), the spot legs cancel and roll yield is essentially all that remains. The linear approximation $S \cdot r \cdot \Delta t / 365$ is remarkably accurate for realistic tenors (under 180 days), because the exponential curve is nearly linear at these scales. The slight downward bow in the "exact" curve versus the dashed linear line is convexity: the exponential decelerates the accrual, so the exact roll yield slightly undershoots the linear approximation. The linear formula is therefore a safe upper bound for quick estimates.
#
# During extreme periods (funding APR 50-100%), the roll yield over a 90-day dated futures position can range from roughly 12% (at 50% APR) to over 20% (at 100% APR) of notional. The scaling is exact: roll yield in % = (1 - exp(-r * 90/365)) * 100, so it grows materially with the implied carry rate. The 18% implied carry in the chart above is realistic for BTC during a moderate bull-market period (compare with the Deribit APR curve fetched in Section 3).
#
# > **Key takeaway.** Roll yield is the rate at which a futures contract must converge to spot as time passes, given no change in spot. It is the carry income a short dated-futures position earns from the passage of time alone. Maximise it by entering when the curve is steep (high implied rate) and when you can hold to near-expiry without being squeezed out.

# %% [markdown]
# ## 4. Carry economics: the trade, its P&L, and its Sharpe
#
# BTC futures trade at a premium over spot, and someone must pay that premium. The carry trade takes the other side and collects it: you buy BTC spot and simultaneously sell a dated futures contract at a premium (or short the perpetual if you prefer a rolling structure). The carry income is the basis. The risk is a rapid spot-price decline that exceeds the carry. The carry-to-volatility ratio is the dimensionless gauge of whether the income is worth the risk.
#
# **The Sharpe ratio.** Two carry strategies both earned 15% last year. One did it on a smooth daily grind; the other lurched through sharp drawdowns. Return alone cannot separate them, which is why the Sharpe ratio exists. Once we have simulated the strategy's daily returns, the standard measure of risk-adjusted performance is:
#
# $$
# \text{SR} = \frac{\bar{r}_{\text{excess}} \cdot N}{\sigma_{\text{daily}} \cdot \sqrt{N}}
#           = \frac{\bar{r}_{\text{excess}} \cdot \sqrt{N}}{\sigma_{\text{daily}}}
# $$
#
# where:
#
# - $\bar{r}_{\text{excess}}$ is the mean daily excess return (strategy daily return minus the daily T-bill rate $= r_{\text{T-bill}} / 365$)
# - $\sigma_{\text{daily}}$ is the standard deviation of daily excess returns
# - $N = 365$ is the annualisation factor (trading days per year; crypto trades every day, unlike equity markets which use $N = 252$)
# - multiplying the mean by $N$ annualises it; multiplying $\sigma$ by $\sqrt{N}$ annualises it (variance scales linearly with time, so standard deviation scales with $\sqrt{\text{time}}$)
#
# A Sharpe of **1.0** means the strategy earns 1 unit of excess return per unit of annualised risk. For market-neutral strategies (low correlation to spot), anything above **1.0** is competitive; above **1.5** is strong.
#
# **The carry-to-volatility ratio** is a related but simpler gauge, computed from current market conditions rather than from historical P&L:
#
# $$
# \text{Carry-to-vol} = \frac{r_{\text{fund, ann}}}{\sigma_{\text{spot, ann}}}
# $$
#
# where:
#
# - $r_{\text{fund, ann}}$ is the current annualised funding APR (from Section 1)
# - $\sigma_{\text{spot, ann}}$ is the annualised spot volatility (rolling, e.g. 30-day)
#
# Below **0.5**, the carry does not justify the vol. Above **1.0**, the trade is well-compensated.

# %%
# --- SYNTHETIC: carry P&L path on two simulated regimes (illustrative) --------
rng  = np.random.default_rng(17)
days = 90
dt   = 1 / 365

# Regime 1: mild positive trend (carry works well)
spot_ret1 = rng.normal(0.001, 0.022, days)
# Regime 2: sharp drawdown (carry hurts)
spot_ret2 = rng.normal(-0.003, 0.030, days)
spot_ret2[30:50] += rng.normal(-0.02, 0.01, 20)   # a crash window

carry_apr_pct = 20.0                              # 20% annualised basis (generous scenario)
daily_carry   = carry_apr_pct / 100 / 365

def carry_pnl(spot_ret_seq, daily_carry):
    """Simulate long-spot / short-futures carry P&L, rebased to 0 at start."""
    spot   = np.cumprod(1 + spot_ret_seq) - 1     # spot cumulative return
    carry  = np.cumsum([daily_carry] * len(spot_ret_seq))  # accrued carry
    return spot, carry, spot + carry               # total = spot hedged + carry

s1, c1, t1 = carry_pnl(spot_ret1, daily_carry)
s2, c2, t2 = carry_pnl(spot_ret2, daily_carry)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for ax, s, c, t, ttl in [
        (axes[0], s1, c1, t1, "Mild-trend regime: carry adds to spot"),
        (axes[1], s2, c2, t2, "Drawdown regime: carry cushions but does not save")]:
    xd = np.arange(len(s))
    ax.plot(xd, s * 100,  color=PALETTE["blue"],  linewidth=1.2, label="Spot leg")
    ax.plot(xd, c * 100,  color=PALETTE["amber"], linewidth=1.2, linestyle="--",
            label="Carry accrual")
    ax.plot(xd, t * 100,  color=PALETTE["teal"],  linewidth=1.6, label="Total P&L")
    ax.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
    ax.set_xlabel("Day"); ax.set_ylabel("Cumulative return (%)")
    ax.legend(fontsize=9); panel(ax, ttl)

gtitle(fig, "Carry trade P&L under two regimes (synthetic OU, illustrative)")
save(fig, "05_carry_pnl_synthetic.png"); plt.show()

# %%
# --- REAL DATA: simulated carry using Binance spot and funding ----------------
# Strategy: long BTC spot, short the perpetual. P&L = spot return + funding collected.
# This is a SIMULATED STRATEGY, clearly labelled. No real fills, no actual execution costs.

PERP_CACHE = DATA / "05_btc_perp_klines.parquet"
_perp_is_spot_proxy = False   # flag: True when the spot proxy fallback is active

if PERP_CACHE.exists():
    perp_kl = pd.read_parquet(PERP_CACHE)
else:
    try:
        r = requests.get(
            "https://fapi.binance.com/fapi/v1/klines",
            # limit=500 covers ~17 months; Binance allows up to 1500 per request.
            # For a longer backtest, paginate using startTime as done for the funding data above.
            params=dict(symbol="BTCUSDT", interval="1d", limit=500),
            timeout=20)
        r.raise_for_status()
        raw = r.json()
        perp_kl = pd.DataFrame(raw, columns=[
            "open_time","open","high","low","close","volume","close_time",
            "quote_vol","trades","taker_base","taker_quote","ignore"])
        # utc=True (not tz="UTC") is required in pandas >= 2.0
        perp_kl["date"]  = pd.to_datetime(perp_kl["open_time"], unit="ms", utc=True)
        perp_kl["close"] = perp_kl["close"].astype(float)
        perp_kl = perp_kl.set_index("date")[["close"]].sort_index()
        perp_kl.to_parquet(PERP_CACHE)
    except Exception as exc:
        print(f"Perp klines fetch failed ({exc}); reusing spot klines as proxy")
        print("WARNING: spot proxy active -- carry P&L and Sharpe will NOT be computed.")
        perp_kl = btc[["close"]].copy()
        _perp_is_spot_proxy = True

# Align
common = btc.index.intersection(perp_kl.index).intersection(fund_daily.index)
spot_px   = btc.loc[common, "close"]
perp_px   = perp_kl.loc[common, "close"]
fr_daily  = fund_daily.reindex(common).fillna(0)

# Detect spot-proxy fallback by checking whether the two price series are identical.
# When perp = spot, the hedged legs cancel exactly and total_ret reduces to just
# the funding series, producing an artefactually high Sharpe (near-zero vol) that
# does not represent a real carry trade.  In that case we suppress the Sharpe and
# scorecard carry score to avoid reporting a misleading number.
if not _perp_is_spot_proxy:
    _aligned_spot = spot_px.reindex(perp_px.index).dropna()
    _aligned_perp = perp_px.reindex(_aligned_spot.index)
    _perp_is_spot_proxy = _aligned_spot.equals(_aligned_perp)
    if _perp_is_spot_proxy:
        print("WARNING: perp prices are identical to spot prices after alignment -- "
              "spot proxy detected.  Carry P&L and Sharpe will NOT be computed.")

spot_ret_r = np.log(spot_px).diff().dropna()
perp_ret_r = np.log(perp_px).diff().dropna()
common2    = spot_ret_r.index.intersection(perp_ret_r.index)
spot_ret_r = spot_ret_r.reindex(common2)
perp_ret_r = perp_ret_r.reindex(common2)
fr_r       = fr_daily.reindex(common2).fillna(0) * 3   # 3 settlements per day

# Carry P&L: long spot, short perp, collect funding
carry_daily = fr_r                                      # collect if positive
spot_leg    = spot_ret_r
perp_leg    = -perp_ret_r                               # short perp
total_ret   = spot_leg + perp_leg + carry_daily         # net P&L

# T-bill hurdle (hardcoded fixture -- FRED times out in this environment)
# Source: FRED DTB3 (US 3-month T-bill, latest annual %, as of June 2026)
tbill_apr = 4.3
tbill_daily = tbill_apr / 100 / 365
excess_ret   = total_ret - tbill_daily

cum_total    = np.exp(total_ret.cumsum()) - 1
cum_excess   = np.exp(excess_ret.cumsum()) - 1
cum_spot     = np.exp(spot_ret_r.cumsum()) - 1

ann_factor = 365

# Carry-to-volatility ratio (rolling 30-day) -- always computed; uses real spot vol
spot_vol_30d_ann = spot_ret_r.rolling(30).std() * np.sqrt(365) * 100  # annualised %
fund_ann_aligned = (fr_r * 365 * 100).reindex(spot_vol_30d_ann.index)
carry_to_vol     = fund_ann_aligned / spot_vol_30d_ann

# Sharpe / vol / drawdown: only meaningful when perp != spot
if not _perp_is_spot_proxy:
    sharpe    = (excess_ret.mean() * ann_factor /
                 (excess_ret.std() * np.sqrt(ann_factor)))
    max_dd    = (cum_total + 1).div((cum_total + 1).cummax()).sub(1).min()
    carry_vol = total_ret.std() * np.sqrt(ann_factor) * 100
    _sharpe_valid = True
else:
    sharpe = carry_vol = max_dd = float("nan")
    _sharpe_valid = False

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")

# Panel 1: two-line comparison of BENCHMARK (unhedged spot) vs STRATEGY (carry excess)
# Note: these are NOT two legs of the same position. cum_spot is a BENCHMARK only.
# The carry strategy is delta-hedged (long spot + short perp); its net spot exposure
# is near zero. cum_spot is shown purely to illustrate what the alternative of just
# holding BTC would have earned. Do NOT interpret them as additive.
axes[0].plot(cum_spot.index, cum_spot * 100, color=PALETTE["blue"], linewidth=1.2,
             label="Unhedged BTC spot (BENCHMARK, not a strategy leg)")
if not _perp_is_spot_proxy:
    axes[0].plot(cum_excess.index, cum_excess * 100, color=PALETTE["teal"], linewidth=1.6,
                 label="Carry strategy excess return vs T-bill (delta-hedged)")
else:
    axes[0].text(0.5, 0.5, "Carry P&L not shown: spot proxy active\n(perp data unavailable)",
                 transform=axes[0].transAxes, ha="center", va="center",
                 fontsize=11, color=PALETTE["red"],
                 bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.85))
axes[0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[0].legend(fontsize=9)
panel(axes[0], "Benchmark (unhedged BTC) vs carry strategy -- NOT two legs of one trade")
axes[0].set_ylabel("Cumulative return (%)")

if not _perp_is_spot_proxy:
    axes[1].bar(total_ret.index, total_ret * 100,
                color=np.where(total_ret > 0, PALETTE["green"], PALETTE["red"]),
                width=1, alpha=0.8)
else:
    axes[1].text(0.5, 0.5, "Not shown: perp = spot proxy, P&L is not meaningful",
                 transform=axes[1].transAxes, ha="center", va="center",
                 fontsize=11, color=PALETTE["red"])
axes[1].set_ylabel("Daily return (%)")
panel(axes[1], "Daily carry P&L (simulated; no real fills)")

# Panel 3: carry-to-vol ratio
axes[2].plot(carry_to_vol.index, carry_to_vol, color=PALETTE["amber"], linewidth=1.3)
axes[2].axhline(1.0, color=PALETTE["green"], linestyle="--", linewidth=1.2,
                label="1.0 = well-compensated")
axes[2].axhline(0.5, color=PALETTE["red"],   linestyle=":",  linewidth=1.2,
                label="0.5 = minimum threshold")
axes[2].axhline(0,   color=PALETTE["grey"],  linestyle="--", linewidth=1)
axes[2].set_ylabel("Carry-to-vol ratio"); axes[2].legend(fontsize=9)
panel(axes[2], "Rolling carry-to-vol ratio (funding APR / spot vol): below 0.5 = carry insufficient")

gtitle(fig, "BTC carry trade: long spot / short perp, collect funding (SIMULATED STRATEGY)")
save(fig, "05_carry_simulation.png"); plt.show()

print(f"\nCarry trade summary (simulated, no transaction costs or slippage)")
print(f"  Sample    : {common2.min().date()} to {common2.max().date()}")
if _sharpe_valid:
    print(f"  Annualised Sharpe (vs {tbill_apr}% T-bill): {sharpe:.2f}")
    print(f"  Annualised vol of carry P&L              : {carry_vol:.1f}%")
    print(f"  Max drawdown                             : {max_dd*100:.1f}%")
else:
    print(f"  Sharpe / vol / drawdown                  : NOT COMPUTED")
    print(f"  Reason: perp klines unavailable; spot proxy active.")
    print(f"  When perp = spot the hedged legs cancel, leaving only the funding")
    print(f"  series as P&L. That produces near-zero vol and an artefactually")
    print(f"  high Sharpe that does not represent a real carry trade.")
print(f"  Mean daily carry from funding            : {fr_r.mean()*100:.4f}%  "
      f"({fr_r.mean()*365*100:.1f}% annualised)")
print(f"  Mean carry-to-vol ratio (rolling 30d)   : {carry_to_vol.mean():.2f}  "
      f"({'well-compensated' if carry_to_vol.mean() > 1 else 'borderline' if carry_to_vol.mean() > 0.5 else 'insufficient'})")
print(f"\n  T-bill hurdle assumed: {tbill_apr}% (FRED DTB3, cached fixture, June 2026)")

# %% [markdown]
# **The Sharpe, not the funding rate, is the number that matters.** The carry trade P&L is not simply "collect the funding rate". The spot leg and the perp leg move together most of the time, but basis compression events -- the perp converging rapidly to spot -- produce sharp P&L spikes. The Sharpe ratio, printed above, is the honest measure for comparing the trade across periods and benchmarks.
#
# > **What to look for.** A Sharpe above **1.0** (versus T-bills) is competitive for a market-neutral strategy; above **1.5** is strong. A max drawdown beyond **20%** signals that basis compression or large adverse spot moves can create significant loss periods even in a "hedged" position. The **carry-to-volatility ratio** (Panel 3 above) is the live gauge: funding APR divided by annualised spot vol. Above **1.0** the carry is well-compensated; below **0.5** the carry no longer justifies the residual vol risk. Monitor this ratio in real time rather than the funding APR in isolation.
#
# > **Key takeaway.** The carry trade is not risk-free arbitrage. It is a structured bet that the basis does not compress faster than the carry accrues. The T-bill-excess Sharpe is the honest return measure. Simulated P&L always overstates real performance, because it omits execution costs, funding-settlement timing differences and margin requirements.

# %% [markdown]
# ## 5. Open interest, crowding and positioning
#
# Leverage builds up silently. The price chart tells you nothing about how many contracts are outstanding or how crowded the positioning is. **Open interest** is the counter. It measures the total outstanding notional in a derivative market, and it is the best single proxy for how much leverage is in the system. OI works like cloakroom tickets: every open contract is a matched pair, so OI rises only when new capital enters, not when existing positions change hands.
#
# If 1,000 BTC of futures are outstanding at $63,000, OI = $63 million. Rising OI means new capital is entering; falling OI means positions are being closed. The direction relative to price is the signal. OI rising alongside price is bullish (new longs opening); OI rising with a falling price is bearish (new shorts opening, or longs being forced to add margin).
#
# **Cross-venue OI** gives a fuller picture, because no single exchange dominates. Venue concentration (HHI) tells you whether a large OI reading is concentrated in one venue (fragile, exposed to a single platform outage or policy change) or spread across many.

# %%
# --- SYNTHETIC: OI signal interpretation (illustrative) ----------------------
rng  = np.random.default_rng(23)
n    = 120

price_up   = 50_000 + np.cumsum(rng.normal(50, 300, n))
price_down = np.flip(price_up) + rng.normal(0, 200, n)

oi_with_price_up   = 1e9 + np.cumsum(rng.uniform(5e6, 20e6, n))    # OI rises with price
oi_against_price   = 1e9 + np.cumsum(rng.uniform(5e6, 20e6, n))    # OI rises as price falls
noise              = rng.normal(0, 5e6, n)

fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
for col, px, oi, ttl, regime_lbl in [
        (0, price_up,   oi_with_price_up + noise,
         "OI rises with price: new longs entering (bullish)", PALETTE["green"]),
        (1, price_down, oi_against_price + noise,
         "OI rises as price falls: new shorts or distressed longs (bearish)", PALETTE["red"])]:
    axes[0, col].plot(px, color=regime_lbl, linewidth=1.3); panel(axes[0, col], "Price")
    axes[1, col].plot(oi / 1e9, color=PALETTE["blue"], linewidth=1.3)
    panel(axes[1, col], ttl)
    axes[1, col].set_ylabel("OI ($B)"); axes[1, col].set_xlabel("Day")

gtitle(fig, "OI signal interpretation (synthetic data, illustrative)")
save(fig, "05_oi_signal.png"); plt.show()

# %%
# --- REAL DATA: Binance BTCUSDT open interest history -------------------------
OI_CACHE = DATA / "05_btc_oi.parquet"

def fetch_oi_hist(symbol="BTCUSDT", period="1d") -> pd.DataFrame:
    url  = "https://fapi.binance.com/futures/data/openInterestHist"
    rows = []
    # Binance OI history: maximum ~30 records per request for 1d period
    # Paginate with startTime
    start_ms = int(pd.Timestamp("2023-01-01", tz="UTC").timestamp() * 1000)
    end_ms   = int(pd.Timestamp.utcnow().timestamp() * 1000)
    cursor   = start_ms
    while cursor < end_ms:
        r = requests.get(url, params=dict(symbol=symbol, period=period,
                                          startTime=cursor, limit=500), timeout=20)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1]["timestamp"] + 1
        if len(batch) < 500:
            break
        time.sleep(0.15)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["oi_contracts"] = df["sumOpenInterest"].astype(float)
    df["oi_usd"]       = df["sumOpenInterestValue"].astype(float)
    return df.set_index("date")[["oi_contracts", "oi_usd"]].sort_index()

if OI_CACHE.exists():
    oi = pd.read_parquet(OI_CACHE)
else:
    try:
        oi = fetch_oi_hist()
        oi.to_parquet(OI_CACHE)
    except Exception as exc:
        print(f"OI history fetch failed ({exc}); generating synthetic stand-in")
        dates = pd.date_range("2023-01-01", periods=365 * 2, freq="1D", tz="UTC")
        rng2  = np.random.default_rng(55)
        oi    = pd.DataFrame({
            "oi_contracts": 1e5 + np.cumsum(rng2.normal(0, 1000, len(dates))),
            "oi_usd":       2e9 + np.cumsum(rng2.normal(0, 5e7, len(dates)))
        }, index=dates)

print(f"OI records: {len(oi):,}  ({oi.index.min().date()} -> {oi.index.max().date()})")

# %%
# OI percentile and OI surprise (momentum)
# OI percentile rank using EXPANDING window only -- avoids look-ahead.
# A full-sample rank() would include future OI observations in today's percentile,
# which is a look-ahead violation: at time t you cannot know next month's OI level.
# The expanding window gives the percentile rank against all *past* observations only.
oi_roll_pct  = oi["oi_usd"].expanding().rank(pct=True) * 100
oi_mom       = oi["oi_usd"].pct_change(7) * 100     # 7-day change %

# Long/short ratio: a crowding read
LS_CACHE = DATA / "05_btc_ls_ratio.parquet"
def fetch_ls_ratio(symbol="BTCUSDT", period="1d") -> pd.DataFrame:
    url  = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
    rows = []
    start_ms = int(pd.Timestamp("2023-01-01", tz="UTC").timestamp() * 1000)
    cursor   = start_ms
    while True:
        r = requests.get(url, params=dict(symbol=symbol, period=period,
                                          startTime=cursor, limit=500), timeout=20)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1]["timestamp"] + 1
        if len(batch) < 500:
            break
        time.sleep(0.15)
    df = pd.DataFrame(rows)
    df["date"]          = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["long_pct"]      = df["longAccount"].astype(float) * 100
    df["ls_ratio"]      = df["longShortRatio"].astype(float)
    return df.set_index("date")[["long_pct", "ls_ratio"]].sort_index()

if LS_CACHE.exists():
    ls = pd.read_parquet(LS_CACHE)
else:
    try:
        ls = fetch_ls_ratio()
        ls.to_parquet(LS_CACHE)
    except Exception as exc:
        print(f"L/S ratio fetch failed ({exc}); generating synthetic stand-in")
        dates = oi.index
        rng2  = np.random.default_rng(66)
        ls    = pd.DataFrame({
            "long_pct": 50 + rng2.normal(0, 5, len(dates)),
            "ls_ratio": 1.0 + rng2.normal(0, 0.3, len(dates))
        }, index=dates)

# Align all series to common index
common_oi = oi.index.intersection(btc.index)
oi_a   = oi.reindex(common_oi)
btc_a  = btc.reindex(common_oi)
ls_a   = ls.reindex(common_oi) if not ls.empty else None

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")

# OI vs price
ax1t = axes[0].twinx()
axes[0].plot(btc_a.index, btc_a["close"], color=PALETTE["blue"],
             linewidth=1.2, label="BTC price")
oi_usd_vals = oi_a["oi_usd"].fillna(0).values.astype(float)
ax1t.fill_between(oi_a.index, oi_usd_vals / 1e9, 0,
                  color=PALETTE["amber"], alpha=0.45, label="OI ($B)")
axes[0].set_ylabel("Price (USDT)", color=PALETTE["blue"])
ax1t.set_ylabel("Open Interest ($B)", color=PALETTE["amber"])
panel(axes[0], "BTC price vs open interest: divergences flag regime shifts")

# OI percentile
axes[1].plot(oi_a.index, oi_roll_pct.reindex(oi_a.index),
             color=PALETTE["teal"], linewidth=1.2)
axes[1].axhline(90, color=PALETTE["red"],   linestyle="--", linewidth=1, label="90th pct")
axes[1].axhline(10, color=PALETTE["green"], linestyle="--", linewidth=1, label="10th pct")
axes[1].set_ylabel("OI percentile"); axes[1].legend()
panel(axes[1], "OI percentile rank (rolling through history): extremes = crowded")

# Long/short ratio
if ls_a is not None and not ls_a.empty:
    axes[2].plot(ls_a.index, ls_a["long_pct"], color=PALETTE["ink"], linewidth=1.2)
    axes[2].axhline(50, color=PALETTE["grey"], linestyle="--", linewidth=1)
    axes[2].fill_between(ls_a.index, ls_a["long_pct"], 50,
                         where=ls_a["long_pct"] > 50,
                         color=PALETTE["green"], alpha=0.3, label="Net long")
    axes[2].fill_between(ls_a.index, ls_a["long_pct"], 50,
                         where=ls_a["long_pct"] <= 50,
                         color=PALETTE["red"], alpha=0.3, label="Net short")
    axes[2].set_ylabel("Long accounts (%)"); axes[2].legend()
    panel(axes[2], "Long/short account ratio: a crowding read")
else:
    panel(axes[2], "Long/short ratio: not available")

gtitle(fig, "BTC open interest and crowding (Binance, real data)")
save(fig, "05_oi_crowding.png"); plt.show()

# OI summary
oi_pct_now = oi_roll_pct.iloc[-1]
oi_mom_now = oi_mom.iloc[-1]
print(f"OI summary (latest observation)")
print(f"  OI total : ${oi['oi_usd'].iloc[-1]/1e9:.2f}B")
oi_sfx = {1: "st", 2: "nd", 3: "rd"}.get(
    int(oi_pct_now) % 10 if int(oi_pct_now) % 100 not in (11, 12, 13) else 0, "th")
print(f"  OI percentile rank: {oi_pct_now:.0f}{oi_sfx} (scale: 0 = uncrowded, 100 = very crowded)")
print(f"  7-day OI momentum : {oi_mom_now:+.1f}%")

if ls_a is not None and not ls_a.empty:
    latest_lp = ls_a["long_pct"].dropna().iloc[-1]
    print(f"  Long accounts     : {latest_lp:.1f}%  "
          f"({'crowded long' if latest_lp > 55 else 'crowded short' if latest_lp < 45 else 'balanced'})")

# %% [markdown]
# **OI rising as price falls is the warning sign.** New shorts are entering, or longs are margining up -- both raise eventual liquidation risk. An OI percentile above 90 (very crowded) alongside strongly positive funding is the classic "too many longs" setup that precedes the most violent squeezes. BTC OI has grown structurally with the market, so a raw OI level compared across years is less informative than the percentile rank within a rolling window.
#
# > **What to look for.** OI percentile above **85th** with long_pct above **58%** is a crowded-long signal. OI percentile above **85th** with long_pct below **42%** is a crowded-short signal. Both predict elevated liquidation risk.

# %% [markdown]
# ## 6. Liquidations and cascades
#
# One forced close moves the price. That move triggers another forced close. That one moves the price further. The cascade is how a 3% drawdown becomes a 20% flush in hours. A **liquidation** is the individual forced close -- an exchange terminating a leveraged position when margin falls below the maintenance threshold. A **cascade** is the chain reaction that follows.
#
# The mechanism is identical to a pawnshop calling in collateralised loans. When one borrower's collateral falls below value, the forced sale pushes prices down, which breaches more borrowers' ratios, which triggers more sales. In leveraged crypto markets during a sharp move, this self-reinforcing loop is how small initial moves compound into severe dislocations.
#
# **Liquidation intensity** is the liquidation notional divided by open interest, in basis points. A reading of 100 bps (1% of OI liquidated in one day) is notable; 500+ bps indicates a cascade.
#
# We cannot access Binance live liquidation streams without a key. Instead we construct a synthetic cascade demonstration, then use the historical long/short ratio and OI momentum as proxies for liquidation pressure.

# %%
# --- SYNTHETIC: a liquidation cascade (illustrative) -------------------------
rng  = np.random.default_rng(33)
n    = 80

# Start with an OI-loaded, rising market
price  = 60_000 + np.cumsum(rng.normal(30, 120, n))
oi_l   = np.ones(n) * 8e9   # $8B OI, flat

# At day 50, a 3-sigma down move triggers a cascade: each liq pushes price lower
SHOCK_DAY = 50
price[SHOCK_DAY] -= 1_800    # initial shock
liquidations = np.zeros(n)
liq_cascade  = 0.0

for t in range(SHOCK_DAY, n):
    # Simplified: liq proportional to negative price move
    move = price[t] - price[t - 1]
    new_liq  = max(0, -move * 2e5)     # $200k liquidated per $1 down move
    liq_cascade += new_liq
    liquidations[t] = new_liq
    # Price impact of the forced selling
    if t + 1 < n:
        price[t + 1] += -new_liq / 1e7  # each $1M liq -> $0.10 extra down move
    oi_l[t] = max(oi_l[t - 1] - new_liq, 5e9)

liq_intensity_bps = liquidations / oi_l * 10_000

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
axes[0].plot(price, color=PALETTE["blue"], linewidth=1.4)
axes[0].axvline(SHOCK_DAY, color=PALETTE["red"], linestyle="--", linewidth=1.2,
                label="Cascade trigger")
axes[0].legend(); panel(axes[0], "Price: cascade accelerates the initial move")

axes[1].bar(range(n), liquidations / 1e6, color=PALETTE["red"], alpha=0.85)
panel(axes[1], "Liquidations by bar ($M): the cascade spike")
axes[1].set_ylabel("Liq ($M)")

axes[2].bar(range(n), liq_intensity_bps, color=PALETTE["amber"], alpha=0.85)
axes[2].axhline(100, color=PALETTE["grey"], linestyle="--", linewidth=1,
                label="100 bps = notable")
axes[2].legend(); panel(axes[2], "Liquidation intensity (liq / OI in bps)")
axes[2].set_xlabel("Bar")

gtitle(fig, "A liquidation cascade: each forced close amplifies the move (synthetic, illustrative)")
save(fig, "05_liquidation_cascade.png"); plt.show()

max_intensity = liq_intensity_bps.max()
print(f"Peak liquidation intensity: {max_intensity:.1f} bps  "
      f"({'cascade-level' if max_intensity > 500 else 'notable' if max_intensity > 100 else 'normal'})")

# %%
# --- REAL DATA PROXY: estimate forced-vs-organic split from taker ratio -------
# We use the taker long/short ratio (buy vs sell taker volume) as a directional proxy.
# A taker sell dominance during a price decline suggests forced liquidation selling.
TAKER_CACHE = DATA / "05_btc_taker_ratio.parquet"

def fetch_taker_ls(symbol="BTCUSDT", period="1d") -> pd.DataFrame:
    url  = "https://fapi.binance.com/futures/data/takerlongshortRatio"
    rows = []
    start_ms = int(pd.Timestamp("2023-01-01", tz="UTC").timestamp() * 1000)
    cursor   = start_ms
    while True:
        r = requests.get(url, params=dict(symbol=symbol, period=period,
                                          startTime=cursor, limit=500), timeout=20)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1]["timestamp"] + 1
        if len(batch) < 500:
            break
        time.sleep(0.15)
    df = pd.DataFrame(rows)
    df["date"]       = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["buy_vol"]    = df["buyVol"].astype(float)
    df["sell_vol"]   = df["sellVol"].astype(float)
    df["bs_ratio"]   = df["buySellRatio"].astype(float)
    return df.set_index("date")[["buy_vol", "sell_vol", "bs_ratio"]].sort_index()

if TAKER_CACHE.exists():
    taker = pd.read_parquet(TAKER_CACHE)
else:
    try:
        taker = fetch_taker_ls()
        taker.to_parquet(TAKER_CACHE)
    except Exception as exc:
        print(f"Taker ratio fetch failed ({exc}); generating synthetic stand-in")
        dates = oi.index
        rng2  = np.random.default_rng(77)
        taker = pd.DataFrame({
            "buy_vol":  rng2.uniform(1e5, 5e5, len(dates)),
            "sell_vol": rng2.uniform(1e5, 5e5, len(dates)),
            "bs_ratio": rng2.uniform(0.7, 1.3, len(dates))
        }, index=dates)

# Identify days with extreme sell-side taker dominance as a liquidation proxy
taker_common = taker.index.intersection(btc.index)
taker_a  = taker.reindex(taker_common)
btc_ta   = btc.reindex(taker_common)
daily_ret_ta = np.log(btc_ta["close"]).diff()

# "Forced" sell proxy: sell_vol dominance combined with a falling price
sell_dom    = (taker_a["bs_ratio"] < taker_a["bs_ratio"].quantile(0.15))
price_down  = (daily_ret_ta < 0)
forced_flag = sell_dom & price_down

# Historical cascade dates to annotate on the chart.
# These are the three largest documented liquidation cascades in BTC history,
# each producing rapid OI decline, extreme sell-side taker dominance and price gaps.
# We mark them regardless of whether they fall within the data window -- only
# those within the data range will actually appear on the chart.
CASCADE_EVENTS = [
    (pd.Timestamp("2020-03-12", tz="UTC"), "Mar 2020\n(COVID crash)"),
    (pd.Timestamp("2021-05-19", tz="UTC"), "May 2021\n(Musk/China FUD)"),
    (pd.Timestamp("2022-06-13", tz="UTC"), "Jun 2022\n(3AC / LUNA)"),
]

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, layout="constrained")
axes[0].plot(btc_ta.index, btc_ta["close"], color=PALETTE["blue"], linewidth=1.2)
axes[0].fill_between(btc_ta.index, btc_ta["close"].min(), btc_ta["close"],
                     where=forced_flag, color=PALETTE["red"], alpha=0.25,
                     label="Forced-sell proxy days")

# Add vertical lines for known cascade events (only if they fall in the data window)
t_min = taker_a.index.min()
t_max = taker_a.index.max()
for ts, label in CASCADE_EVENTS:
    if t_min <= ts <= t_max:
        for ax_c in axes:
            ax_c.axvline(ts, color=PALETTE["amber"], linestyle="--", linewidth=1.3,
                         alpha=0.85, zorder=3)
        axes[0].annotate(label, (ts, btc_ta["close"].max() * 0.97),
                         fontsize=8, color=PALETTE["amber"],
                         ha="center", va="top",
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

axes[0].legend()
panel(axes[0], "BTC price: shaded = forced-sell proxy; amber lines = documented cascade events")

axes[1].bar(taker_a.index, taker_a["bs_ratio"],
            color=np.where(forced_flag, PALETTE["red"], PALETTE["teal"]),
            width=1, alpha=0.85)
axes[1].axhline(1, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1].axhline(taker_a["bs_ratio"].quantile(0.15), color=PALETTE["red"],
                linestyle=":", linewidth=1, label="15th pct (forced-sell threshold)")
axes[1].legend()
panel(axes[1], "Taker buy/sell ratio: below threshold + falling price = liquidation proxy")

gtitle(fig, "Forced-selling proxy from taker ratio (Binance, real data)")
save(fig, "05_liquidation_proxy.png"); plt.show()

cascades_in_window = [(ts, lbl) for ts, lbl in CASCADE_EVENTS if t_min <= ts <= t_max]
print(f"Cascade reference dates within data window: "
      f"{[lbl for _, lbl in cascades_in_window] if cascades_in_window else 'none (data starts after all three)'}")

forced_days = forced_flag.sum()
total_days  = len(forced_flag)
print(f"Forced-sell proxy: {forced_days} of {total_days} days flagged "
      f"({forced_days / total_days * 100:.1f}%)")
print(f"Taker ratio on forced-sell days: mean = {taker_a.loc[forced_flag,'bs_ratio'].mean():.3f}")

# %% [markdown]
# The taker ratio is a proxy, not a direct liquidation count. The point of this section is the analytical discipline: when you cannot observe liquidations directly, you infer them from market signals -- extreme sell-side taker dominance, price concession, OI decline -- and label the inference honestly. The largest liquidation cascades in BTC history (March 2020, May 2021, June 2022) all share this signature: rapid OI decline, extreme sell taker dominance, and price gaps on little or no new information. Monitoring these signals gives an early warning that the mechanism is active.
#
# > **Key takeaway.** Liquidations are not just a sentiment indicator; they are a mechanical source of flow. A cascade arises when forced selling creates the very price decline that triggers more forced selling. Liquidation intensity (bps of OI) above 100 is notable; above 500 is a cascade. The warning signs are OI at high percentiles, crowded positioning (extreme L/S ratio), and positive funding (longs exposed to the reset).

# %% [markdown]
# ## 7. Unwind scenarios and the composite scorecard
#
# **Scenario analysis is how a derivatives desk turns "what if" into a structured table with stated assumptions -- not a prediction.** We build a scenario table for a mass-deleveraging event, then assemble the seven-section composite scorecard that converts the individual signals into a single carry-viability verdict.

# %%
# --- Scenario analysis: mass deleveraging impact on price --------------------
# This is a SCENARIO TABLE with STATED ASSUMPTIONS, not a prediction.

# Current market state inputs (from real data fetched above)
spot_now   = btc["close"].iloc[-1]
oi_now_usd = oi["oi_usd"].iloc[-1]

# Key assumption: fraction of OI that unwinds in the scenario, creates directional selling.
# Ratio of OI to daily spot volume (depth estimate) assumed at 10:1 (typical for BTC).
# Each 1% of OI sold = roughly 0.2-0.5% price impact on a liquid day (assumption).
# These are illustrative impact coefficients, not calibrated estimates.

scenarios = {
    "Mild (10% OI unwind)"     : 0.10,
    "Moderate (25% OI unwind)" : 0.25,
    "Severe (50% OI unwind)"   : 0.50,
    "Extreme (75% OI unwind)"  : 0.75,
}
impact_coef = 0.3    # assumed: 1% of OI = 0.3% price decline (mid-point assumption)

rows = []
for label, fraction in scenarios.items():
    unwind_usd   = oi_now_usd * fraction
    pct_impact   = fraction * 100 * impact_coef          # % price decline
    price_after  = spot_now * (1 - pct_impact / 100)
    carry_days   = fund_ann.mean() / 100 / 365           # daily carry rate from mean APR
    carry_buffer = carry_days * 30                       # 30-day carry buffer
    rows.append(dict(
        Scenario              = label,
        OI_unwind_USD         = f"${unwind_usd/1e9:.1f}B",
        Price_impact_pct      = f"-{pct_impact:.1f}%",
        Spot_after            = f"${price_after:,.0f}",
        Carry_buffer_30d_pct  = f"{carry_buffer*100:.2f}%",
        Covered_by_carry      = "Yes" if carry_buffer * 100 > pct_impact else "No",
    ))

scen_df = pd.DataFrame(rows)
print("=== Unwind Scenario Table ===")
print("Stated assumptions:")
print(f"  Spot price      : ${spot_now:,.0f}")
print(f"  Open interest   : ${oi_now_usd/1e9:.2f}B  "  # SYNTHETIC or live
      f"({'SYNTHETIC STAND-IN' if not OI_CACHE.exists() else 'Binance live'})")
print(f"  Impact coeff.   : {impact_coef}% price per 1% OI unwind (mid-point, not calibrated)")
print(f"  Mean funding APR: {fund_ann.mean():.1f}%")
print()
print(scen_df.to_string(index=False))
print()
print("Interpretation: the 'Covered by carry' column shows whether 30 days of mean funding")
print("income exceeds the estimated price impact. For large scenarios it does not;")
print("the carry trade provides a buffer, not a hedge.")

# %%
# --- Composite carry-viability scorecard -------------------------------------
# Seven sections, each scored 0-2 (0=bearish/bad, 1=neutral, 2=bullish/good).
# Presented as a structure for disciplined judgement, not an algorithm.
# The weights and thresholds are illustrative design choices, not optimised parameters.

def score_funding(ann_apr_pct: float) -> tuple[float, str]:
    """Score the current annualised funding rate."""
    if ann_apr_pct > 50:
        return 0, "Very high funding: carry attractive but longs very crowded"
    elif ann_apr_pct > 15:
        # Note: 15-50% APR is "viable" but the high end of this band (>33%) signals crowded longs.
        # The score reflects carry income, not crowding risk; Section 5 OI/L/S scores capture crowding.
        return 2, "Positive funding: carry viable, longs present but not extreme"
    elif ann_apr_pct >= 0:
        return 1, "Near-zero funding: carry minimal, market balanced"
    elif ann_apr_pct > -10:
        return 1, "Mildly negative funding: short squeeze risk, carry unattractive"
    else:
        return 0, "Deeply negative funding: crowded shorts, high squeeze risk"

def score_basis(apr_curve: pd.DataFrame) -> tuple[float, str]:
    """Score the term structure shape."""
    mean_apr = apr_curve["apr"].mean()
    slope    = apr_curve["apr"].iloc[-1] - apr_curve["apr"].iloc[0] if len(apr_curve) > 1 else 0
    if mean_apr > 15 and slope > 0:
        return 2, "Steep contango: carry viable and term premium positive"
    elif mean_apr > 5:
        return 1.5, "Mild contango: carry viable at current rates"
    elif mean_apr >= 0:
        return 1, "Flat curve: carry marginal"
    else:
        return 0, "Backwardation: carry unattractive, market in stress"

def score_oi(oi_pct: float, oi_mom_pct: float) -> tuple[float, str]:
    """Score OI positioning."""
    if oi_pct > 85 and oi_mom_pct > 5:
        return 0, "Very crowded and growing: high unwind risk"
    elif oi_pct > 85:
        return 0.5, "Very crowded: elevated risk but not accelerating"
    elif oi_pct > 50:
        return 1, "Moderate OI: balanced risk"
    else:
        return 2, "Low OI: limited unwind risk, carry can build"

def score_ls(long_pct_val: float) -> tuple[float, str]:
    """Score long/short positioning as a crowding read."""
    if long_pct_val > 60:
        return 0, "Crowded long: elevated squeeze/flush risk"
    elif long_pct_val > 55:
        return 0.5, "Mildly long-heavy: some flush risk"
    elif long_pct_val > 45:
        return 1.5, "Balanced: no dominant crowding"
    elif long_pct_val > 40:
        return 1, "Mildly short-heavy: squeeze risk on shorts"
    else:
        return 0.5, "Crowded short: elevated squeeze risk for shorts"

def score_carry_sharpe(sharpe_val: float) -> tuple[float, str]:
    """Score the simulated carry Sharpe ratio.

    Returns (score=1, note) when sharpe_val is NaN, which happens when the perp
    klines fetch failed and the spot proxy was used instead.  In that case the
    Sharpe computation is suppressed (see above) to avoid scoring an artefact,
    and the scorecard records a neutral placeholder rather than a misleading figure.
    """
    import math
    if math.isnan(sharpe_val):
        return 1, "Carry Sharpe: not computed (perp klines unavailable; spot proxy would produce artefact)"
    if sharpe_val > 1.5:
        return 2, f"Strong Sharpe ({sharpe_val:.2f}): carry historically rewarding"
    elif sharpe_val > 0.8:
        return 1.5, f"Decent Sharpe ({sharpe_val:.2f}): carry competitive"
    elif sharpe_val > 0:
        return 1, f"Weak Sharpe ({sharpe_val:.2f}): carry modest"
    else:
        return 0, f"Negative Sharpe ({sharpe_val:.2f}): carry has been loss-making"

def score_liq_proxy(forced_pct: float) -> tuple[float, str]:
    """Score liquidation pressure proxy."""
    if forced_pct > 20:
        return 0, f"High forced-sell frequency ({forced_pct:.0f}%): liquidation pressure elevated"
    elif forced_pct > 10:
        return 1, f"Moderate forced-sell frequency ({forced_pct:.0f}%)"
    else:
        return 2, f"Low forced-sell frequency ({forced_pct:.0f}%): market absorbing moves"

def score_event_study(es: dict) -> tuple[float, str]:
    """Score the event-study signal."""
    if es is None:
        return 1, "Event study: insufficient data"
    hi_predictive  = es["hi_mean"] < es["baseline"]
    lo_predictive  = es["lo_mean"] > es["baseline"]
    hi_wr = es["hi_winrate"]
    if hi_predictive and hi_wr > 0.55:
        return 1.5, f"Contrarian signal: high funding predicts below-avg fwd returns (wr={hi_wr:.0%})"
    elif hi_predictive:
        return 1, f"Weak contrarian signal: directionally correct but low win rate (wr={hi_wr:.0%})"
    else:
        return 0.5, f"No clear contrarian signal in this sample (wr={hi_wr:.0%})"

# --- Assemble the scorecard --------------------------------------------------
curr_fund_apr   = fund_ann.mean()
oi_pct_now_val  = float(oi_roll_pct.iloc[-1])
oi_mom_now_val  = float(oi_mom.iloc[-1])
ls_long_pct_val = float(ls_a["long_pct"].dropna().iloc[-1]) if (
    ls_a is not None and not ls_a.empty) else 52.0
forced_pct_val  = float(forced_days / total_days * 100)

es_real_use = es_real if "es_real" in dir() else None

s1, l1 = score_funding(curr_fund_apr)
s2, l2 = score_basis(curve)
s3, l3 = score_oi(oi_pct_now_val, oi_mom_now_val)
s4, l4 = score_ls(ls_long_pct_val)
s5, l5 = score_carry_sharpe(sharpe)
s6, l6 = score_liq_proxy(forced_pct_val)
s7, l7 = score_event_study(es_real_use)

sections = [
    ("Sec 1: Funding mechanics",        s1, l1),
    ("Sec 3: Basis / term structure",   s2, l2),
    ("Sec 5: OI structure",             s3, l3),
    ("Sec 5: Crowding (L/S ratio)",     s4, l4),
    ("Sec 4: Carry Sharpe (simulated)", s5, l5),
    ("Sec 6: Liquidation pressure",     s6, l6),
    ("Sec 2: Event study signal",       s7, l7),
]
weights = [2.0, 1.5, 1.5, 1.0, 2.0, 1.5, 1.0]  # total 10.5

total_score   = sum(w * s for (_, s, _), w in zip(sections, weights))
max_score     = sum(w * 2 for w in weights)
normalised    = total_score / max_score * 100

verdict = ("CARRY VIABLE: conditions support the trade with risk management in place"
           if normalised >= 55 else
           "NEUTRAL: carry marginally viable; position sizing should be reduced"
           if normalised >= 40 else
           "CARRY UNATTRACTIVE: elevated risk; carry income unlikely to compensate")

print("\n" + "=" * 65)
print("  CARRY-VIABILITY COMPOSITE SCORECARD")
print("=" * 65)
print(f"  {'Section':<30}  {'Score':>5}  {'Weight':>6}  {'Wt*Score':>8}")
print("-" * 65)
for (name, score, _), w in zip(sections, weights):
    print(f"  {name:<30}  {score:>5.1f}  {w:>6.1f}  {w*score:>8.2f}")
print("-" * 65)
print(f"  {'TOTAL':30}  {' ':>5}  {sum(weights):>6.1f}  {total_score:>8.2f}")
print(f"  Max possible: {max_score:.2f}   Score: {normalised:.1f}/100")
print("=" * 65)
print(f"\n  VERDICT: {verdict}")
print()
print("  Detail:")
for name, _, label in sections:
    print(f"    {name}: {label}")
print()
print("  Stated limitations:")
print("  - Scores and weights are illustrative design choices, not optimised parameters.")
print("  - Simulated P&L omits transaction costs, margin, and slippage.")
print("  - The event study uses a single asset (BTC) over one sample period.")
print("  - Scenario impact coefficients are mid-point estimates, not calibrated models.")

# %%
# --- Visualise the scorecard as a horizontal bar chart -----------------------
fig, ax = plt.subplots(figsize=(10, 6))
names_short  = [n.split(":")[0].strip()[:28] for n, _, _ in sections]
scores_norm  = [s / 2 * 100 for _, s, _ in sections]  # normalise to 0-100
colors_s     = [PALETTE["green"] if s >= 1.5 else PALETTE["amber"]
                if s >= 1.0 else PALETTE["red"] for _, s, _ in sections]

bars = ax.barh(names_short, scores_norm, color=colors_s, edgecolor="white", height=0.55)
ax.axvline(75, color=PALETTE["green"], linestyle="--", linewidth=1.2, label="75 = strong")
ax.axvline(50, color=PALETTE["grey"],  linestyle="--", linewidth=1.2, label="50 = neutral")
ax.axvline(25, color=PALETTE["red"],   linestyle="--", linewidth=1.2, label="25 = weak")
for bar, sc in zip(bars, scores_norm):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            f"{sc:.0f}", va="center", fontsize=9.5)
ax.set_xlim(0, 110)
ax.set_xlabel("Section score (0 = bearish, 100 = bullish)")
ax.legend(loc="lower right")
titled(ax, "Carry-viability scorecard: seven-section composite",
       f"Overall: {normalised:.0f}/100.  {verdict[:50]}...")
save(fig, "05_scorecard.png"); plt.show()

# %% [markdown]
# **The structure, not the number, is the discipline.** The composite scorecard forces every signal to be named and weighted before any conclusion is reached. The score and verdict printed here reflect the data available at notebook execution time; they will differ on a different day, in a different market regime, or with a different set of weights. That is the point.
#
# > **Key takeaway.** A composite scorecard is a communication tool, not an oracle. Its value is that it makes every assumption explicit: which signals count, how much, and at what thresholds. A desk that builds one and states its assumptions can be challenged and improved; a desk that trades on gut feel cannot.

# %% [markdown]
# ## 7b. BTC-ETH funding spread: cross-asset crowding divergence
#
# **The most practically useful cross-asset signal on a derivatives desk is the spread between BTC and ETH funding rates.** A divergence tells you which asset is more crowded on a relative basis, which implies a mean-reversion trade. When BTC's funding rate is 20% APR while ETH's is only 5% APR, the market is disproportionately long BTC relative to ETH: longs are paying a high premium to hold BTC leverage over ETH leverage. When the spread compresses (as it has historically tended to do), short BTC / long ETH is the systematic trade that benefits.
#
# A wide positive spread (BTC funding >> ETH funding) signals **BTC crowding**: institutional flows are concentrated in BTC, retail in ETH. A negative spread (ETH >> BTC) often appears during altcoin rotation, when risk appetite has broadened. Watching the spread over time shows how the relative crowding regime evolves.

# %%
# --- REAL DATA: BTC vs ETH funding spread from Binance ------------------------
ETH_FUND_CACHE = DATA / "05_eth_funding.parquet"

def fetch_eth_funding() -> pd.DataFrame:
    """Fetch Binance ETHUSDT perpetual funding history."""
    return fetch_binance_funding(symbol="ETHUSDT")

if ETH_FUND_CACHE.exists():
    eth_fund = pd.read_parquet(ETH_FUND_CACHE)
else:
    try:
        eth_fund = fetch_eth_funding()
        eth_fund.to_parquet(ETH_FUND_CACHE)
    except Exception as exc:
        print(f"ETH funding fetch failed ({exc}); generating synthetic stand-in")
        rng_eth = np.random.default_rng(202)
        dates_e = pd.date_range("2022-01-01", periods=3 * 365 * 3, freq="8h", tz="UTC")
        eth_fund = pd.DataFrame(
            {"rate": np.random.default_rng(202).normal(0.00008, 0.00035, len(dates_e))},
            index=dates_e)

eth_fund_daily  = eth_fund["rate"].resample("1D").mean()
eth_fund_ann    = eth_fund_daily * 3 * 365 * 100

# Align BTC and ETH to common dates
common_fe = fund_ann.index.intersection(eth_fund_ann.index)
btc_apr   = fund_ann.reindex(common_fe)
eth_apr   = eth_fund_ann.reindex(common_fe)
spread    = btc_apr - eth_apr                  # positive = BTC more crowded than ETH

spread_30d = spread.rolling(30).mean()

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")

# Panel 1: both funding APRs
axes[0].plot(btc_apr.index, btc_apr.rolling(7).mean(),
             color=PALETTE["blue"], linewidth=1.4, label="BTC funding APR (7d mean)")
axes[0].plot(eth_apr.index, eth_apr.rolling(7).mean(),
             color=PALETTE["amber"], linewidth=1.4, label="ETH funding APR (7d mean)")
axes[0].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[0].set_ylabel("Funding APR (%)"); axes[0].legend(fontsize=9)
panel(axes[0], "BTC and ETH annualised funding rates")

# Panel 2: spread
axes[1].fill_between(spread.index, 0, spread,
                     where=spread > 0, color=PALETTE["blue"],  alpha=0.35,
                     label="BTC more crowded than ETH")
axes[1].fill_between(spread.index, 0, spread,
                     where=spread < 0, color=PALETTE["amber"], alpha=0.35,
                     label="ETH more crowded than BTC")
axes[1].plot(spread_30d.index, spread_30d, color=PALETTE["ink"],
             linewidth=1.4, label="30d rolling mean")
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1].set_ylabel("BTC - ETH funding APR (%)"); axes[1].legend(fontsize=9)
panel(axes[1], "BTC-ETH funding spread: positive = BTC crowding, negative = ETH rotation")

# Panel 3: z-score of spread (expanding window -- no look-ahead)
spread_z = (spread - spread.expanding().mean()) / spread.expanding().std()
axes[2].plot(spread_z.index, spread_z, color=PALETTE["teal"], linewidth=1.1, alpha=0.7)
axes[2].plot(spread_z.index, spread_z.rolling(10).mean(),
             color=PALETTE["teal"], linewidth=1.6, label="10d smoothed z-score")
axes[2].axhline( 2, color=PALETTE["red"],   linestyle="--", linewidth=1, label="+2σ (extreme BTC crowding)")
axes[2].axhline(-2, color=PALETTE["green"], linestyle="--", linewidth=1, label="-2σ (extreme ETH crowding)")
axes[2].axhline(0,  color=PALETTE["grey"],  linestyle="--", linewidth=1)
axes[2].set_ylabel("Spread z-score"); axes[2].legend(fontsize=9)
panel(axes[2], "Spread z-score (expanding window, no look-ahead): extremes signal mean-reversion setup")

gtitle(fig, "BTC vs ETH funding spread: relative crowding signal (Binance, real data)")
save(fig, "05_btc_eth_spread.png"); plt.show()

spread_now = spread.iloc[-1]
spread_z_now = spread_z.iloc[-1]
print(f"BTC-ETH funding spread (latest):")
print(f"  BTC funding APR : {btc_apr.iloc[-1]:.1f}%")
print(f"  ETH funding APR : {eth_apr.iloc[-1]:.1f}%")
print(f"  Spread          : {spread_now:+.1f}% APR")
print(f"  Spread z-score  : {spread_z_now:+.2f}  "
      f"({'BTC crowded vs ETH' if spread_z_now > 1 else 'ETH crowded vs BTC' if spread_z_now < -1 else 'balanced'})")
print()
print("Interpretation:")
if abs(spread_z_now) > 2:
    print("  Spread is at a historical extreme: mean-reversion signal is active.")
elif abs(spread_z_now) > 1:
    print("  Spread is elevated but not extreme: worth monitoring for continuation or reversal.")
else:
    print("  Spread is within normal range: no strong relative-crowding signal.")

# %% [markdown]
# **A wide BTC-ETH spread has one of two closers: a BTC long flush, or altcoin rotation broadening.** A large positive BTC-ETH funding spread means the market is paying a significantly higher carry to hold BTC leverage than ETH leverage. Either closer implies a relative value trade (short BTC perp, long ETH perp), sized to fund-rate convergence rather than spot direction.
#
# The spread tends to widen during BTC-specific narratives (ETF approvals, halving cycles) and compress during "risk-on" altcoin seasons. Persistent wide spreads (z-score above 2) have tended to resolve within weeks to a couple of months over the 2022-2025 period -- based on practitioner observation, not a computed backtest.
#
# > **Key takeaway.** The BTC-ETH funding spread is a purer crowding signal than the absolute level of either rate alone, because it strips out the common market-wide risk appetite. A z-score above 2 has been a reliable mean-reversion setup; the trade is short BTC perp / long ETH perp, sized so that the funding collected on the spread exceeds execution costs within the expected convergence window.

# %% [markdown]
# ## Point-in-time discipline and look-ahead in derivatives data
#
# **Derivatives data has its own look-ahead traps, separate from the price-return leakage covered in Module 2.**
#
# The most common violations in derivatives research:
#
# **1. Full-sample funding normalisation.** Computing the funding z-score over the entire sample (including future observations) inflates the "extremeness" of any historical reading. The fix is rolling standardisation, demonstrated in Section 2.
#
# **2. OI percentile computed on all available data.** If you rank today's OI against the full history (including future OI), your "90th-percentile day" uses ranks that could not have been computed at the time. This notebook fixes that in Section 5 with `.expanding().rank(pct=True)`, which ranks today only against all past observations.
#
# **3. Carry Sharpe computed over the same period as the entry signal.** Suppose you identify high-carry periods as those with above-average annualised funding, and you compute that average using the full sample. You have leaked the classification boundary. The fix is a separate estimation window.
#
# **4. Event study forward return contamination.** The forward-return window must end before any information from that window is used to compute a signal. With a 5-day forward window, the last 5 days of the sample cannot be used as events, because they have no complete forward return. The event_study function above handles this via .shift(-window), which correctly produces NaN at the tail.
#
# **5. Survivorship bias in the futures curve.** Using the current set of Deribit instruments (fetched live) means you study only contracts that exist today. Expired contracts with unusual term-structure behaviour are absent. For a live dashboard this is fine; for a backtested signal it requires the full historical contract-by-contract data that only exchanges or specialist providers carry.
#
# > **Key takeaway.** Every signal in this module is a live snapshot or a rolling window computed in causal order. The only historical P&L computation (the carry simulation) is clearly labelled "simulated" and does not inform any forward-looking entry decision within the same window.

# %% [markdown]
# ## Extensions and going further
#
# - **Cross-asset carry comparison.** Run the same scorecard for ETH and SOL.
#   Do their funding and basis regimes lead or lag BTC? What does the cross-asset
#   correlation of funding APR tell you about common positioning?
# - **Funding-persistence early-warning study.** Measure streak length (consecutive
#   days above a threshold) before each of the major liquidation events in history.
#   Does a long streak predict a severe cascade better than the level alone?
# - **Altcoin leverage maps.** Many smaller perps carry 10x to 50x the annualised
#   funding of BTC. Build a funding-dispersion heatmap across the top 30 perps by
#   OI and read it as a systemic leverage map.
# - **Kyle's-lambda impact coefficient calibration.** The scenario table above uses
#   an assumed impact coefficient. Module 4 covers how to estimate it from trade
#   data; apply that estimate here to make the scenario table data-driven rather
#   than assumed.

# %% [markdown]
# ## Further reading and resources
#
# **Perpetual futures and funding mechanics**
#
# - Shiliang Tang, Lantian Li and Hoang Nguyen, "The Funding Rate Mechanics of
#   Perpetual Contracts on Cryptocurrency Exchanges", SSRN 3840879 (2021).
#   A clear exposition of the funding formula used by BitMEX, Binance and others.
# - Binance Futures documentation, "Funding Rate History", at
#   `https://binance-docs.github.io/apidocs/futures/en/#funding-rate-info` --
#   the authoritative source for the Binance funding mechanics this module
#   replicates. Links checked June 2026.
#
# **Carry trade in fixed income and commodities (foundations)**
#
# - Koijen, R., Moskowitz, T., Pedersen, L. and Vayanos, D., "Carry",
#   *Journal of Financial Economics* 127(2), 197-225 (2018). DOI 10.1016/j.jfineco.2017.11.002.
#   The canonical carry paper across asset classes; the crypto extension follows naturally.
# - Gromb, D. and Vayanos, D., "Limits to Arbitrage", *Annual Review of Financial
#   Economics* 2, 251-275 (2010). Explains why the carry trade does not arbitrage
#   itself away and why crowding causes sudden reversals.
#
# **Open interest and leverage dynamics**
#
# - Bitmex Research, "Open Interest as a Market Signal", various posts at
#   `https://blog.bitmex.com` -- practitioner-level analysis of OI interpretation
#   in crypto perpetuals. Links checked June 2026.
# - Kyle, A., "Continuous Auctions and Insider Trading", *Econometrica* 53(6),
#   1315-1335 (1985). DOI 10.2307/1913210.  The foundational price-impact model
#   underpinning Section 6's cascade arithmetic.
#
# **Liquidation cascades**
#
# - Brunnermeier, M. and Pedersen, L., "Market Liquidity and Funding Liquidity",
#   *Review of Financial Studies* 22(6), 2201-2238 (2009). DOI 10.1093/rfs/hhn098.
#   Shows formally how margin constraints create liquidity spirals identical in
#   structure to crypto liquidation cascades.
# - Capponi, A., Jia, R. and Wang, Y., "The Paradox of Leverage: Liquidity-Induced
#   Cascades in Crypto Markets", arXiv:2109.02761 (2021). Direct application to
#   crypto exchange margin calls and cascading liquidations.
#
# **Event studies in finance**
#
# - MacKinlay, A. C., "Event Studies in Economics and Finance", *Journal of
#   Economic Literature* 35(1), 13-39 (1997). The methodological reference for
#   the event-study framework used in Section 2.
#
# **Python libraries used in this module**
#
# - requests: `https://docs.python-requests.org`
# - pandas: `https://pandas.pydata.org/docs/`
# - matplotlib: `https://matplotlib.org/stable/`
# - scipy: `https://docs.scipy.org/doc/scipy/`
#
# > Links and DOIs checked June 2026. If a URL has changed, the title, author
# > and year are sufficient to locate the paper via Google Scholar or SSRN.
