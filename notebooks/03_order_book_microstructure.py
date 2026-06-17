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
# # Module 3: Order-book microstructure
#
# **The order book is the market's balance sheet of intentions, and microstructure is the
# craft of reading it.** A price chart shows one number per bar. Behind each of those
# numbers is a live, second-by-second auction: buyers queue at bid prices, sellers queue
# at ask prices, each willing to transact but not yet committed. Every later module that
# asks "how expensive would it be to trade this signal?" lands on the questions answered
# here. How deep is the book? How stable is it? How informed is the flow? And how do all
# three shift across time and market conditions?

# %% [markdown]
# Every section follows the same four steps: analogy, synthetic data, real data,
# interpretation. Nine topics, in order: the book itself, then static depth, then flow
# measures, then composite diagnostics.
#
# Two callouts recur. **Key takeaway** marks the line worth remembering. **What to look
# for** names the figures, values and thresholds, and says what good, borderline and bad
# look like.
#
# > **Data:** Binance public REST API (no key: `/api/v3/depth`, `/api/v3/aggTrades`,
# > `/api/v3/klines`). A committed fixture Parquet at `data/03_btcusdt_fixture.parquet`
# > guarantees the notebook runs offline. When a live fetch succeeds the fresh numbers
# > print; when it fails the fixture replaces them transparently.
# >
# > **Nothing here is investment advice.** This is an educational walkthrough.

# %%
# --- Setup -------------------------------------------------------------------
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
from scipy.signal import find_peaks

sys.path.append(str(Path.cwd().parent))
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"
ASSETS.mkdir(exist_ok=True)
DATA = Path.cwd().parent / "data"
DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name)
    return fig

# Panel helpers for multi-panel grids.
# House rule: titled() (bold + subtitle) is for full-width single charts only;
# subplots get one short title each, with shared context in a suptitle.
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

SYMBOL = "BTCUSDT"
BINANCE = "https://api.binance.com"

# %% [markdown]
# ## Fetching the raw data
#
# We need two snapshots: a **depth snapshot** (the current book) and a **recent trade
# tape** (aggTrades). Both come from the Binance public REST API at no cost and with no
# key. We also pull 90 days of daily klines for the stress-indicator and KDE sections.
#
# The fallback logic is simple: try the live endpoint, and if the network is unavailable
# fall back to a committed fixture. This is the reproducibility discipline from Module 0.
# A notebook that works only when online is not a reproducible notebook.

# %%
import requests

FIXTURE_PATH = DATA / "03_btcusdt_fixture.parquet"
KLINES_CACHE = DATA / f"{SYMBOL}_1d.parquet"

def _fetch_depth(symbol=SYMBOL, limit=1000):
    r = requests.get(f"{BINANCE}/api/v3/depth",
                     params={"symbol": symbol, "limit": limit}, timeout=10)
    r.raise_for_status()
    j = r.json()
    bids = pd.DataFrame(j["bids"], columns=["price", "qty"]).astype(float)
    asks = pd.DataFrame(j["asks"], columns=["price", "qty"]).astype(float)
    bids = bids.sort_values("price", ascending=False).reset_index(drop=True)
    asks = asks.sort_values("price", ascending=True).reset_index(drop=True)
    return bids, asks, j.get("lastUpdateId")

def _fetch_trades(symbol=SYMBOL, target_minutes: int = 22):
    """Pull aggTrades covering at least target_minutes of history.

    Strategy: anchor on startTime = now - (target_minutes + 5) minutes so the
    first batch already starts well before the target window, then page forward
    with fromId until the span exceeds target_minutes.  This reliably produces
    ≥ 15-20 minutes of data at BTC Binance trade rates (~4 trades/s) in 7-10 pages.
    """
    target_ms = target_minutes * 60 * 1000
    start_ms  = int(time.time() * 1000) - (target_minutes + 5) * 60 * 1000

    rows: list = []
    # Anchor: first batch starting target_minutes + 5 min ago
    params = {"symbol": symbol, "limit": 1000, "startTime": start_ms}
    r = requests.get(f"{BINANCE}/api/v3/aggTrades", params=params, timeout=10)
    r.raise_for_status()
    batch = r.json()
    if not batch:
        raise RuntimeError("No trades returned from anchor batch")
    rows.extend(batch)
    last_id = batch[-1]["a"] + 1
    time.sleep(0.15)

    # Page forward until we cover target_minutes
    for _ in range(20):                    # safety cap: 20 pages beyond anchor
        span_ms = rows[-1]["T"] - rows[0]["T"]
        if span_ms >= target_ms:
            break
        params = {"symbol": symbol, "limit": 1000, "fromId": last_id}
        r = requests.get(f"{BINANCE}/api/v3/aggTrades", params=params, timeout=10)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        last_id = batch[-1]["a"] + 1
        time.sleep(0.15)

    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["T"], unit="ms", utc=True)
    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="first")]   # de-dup (pagination overlap)
    df["price"] = df["p"].astype(float)
    df["qty"]   = df["q"].astype(float)
    df["quote"] = df["price"] * df["qty"]
    # buyer_maker=True means the buyer was the maker => aggressor was a seller => taker side = -1
    df["taker_side"] = df["m"].apply(lambda v: -1 if v else 1)
    return df[["price", "qty", "quote", "taker_side"]]

# --- Try live; fall back to fixture ------------------------------------------
try:
    bids, asks, last_update_id = _fetch_depth()
    trades = _fetch_trades()
    book_src  = "live Binance REST"
    trade_src = "live Binance REST"
    # Persist a fresh fixture so the notebook always has a recent offline copy.
    trades.to_parquet(FIXTURE_PATH)
except Exception as exc:
    print(f"Live fetch failed ({type(exc).__name__}: {exc}). Using committed fixture.")
    book_src  = "offline fixture"
    trade_src = "offline fixture"
    if FIXTURE_PATH.exists():
        trades = pd.read_parquet(FIXTURE_PATH)
    else:
        # Build a synthetic fixture large enough to drive all analytical cells
        # (ACF/half-life needs ≥10 one-minute bars; log-log fit needs ≥5;
        # look-ahead demo needs ≥8; Markov matrix needs varied states).
        # We simulate 25 minutes at ~4 trades/s = 6000 trades.
        rng_f = np.random.default_rng(99)
        n_f = 6000
        px_f = 60000 + np.cumsum(rng_f.normal(0, 8, n_f))
        # Mix of buy/sell pressure with a slow trend
        p_buy_f = 0.52 + 0.06 * np.sin(np.linspace(0, 4 * np.pi, n_f))
        sides_f = np.where(rng_f.uniform(size=n_f) < p_buy_f, 1, -1)
        qty_f   = np.abs(rng_f.lognormal(-1.5, 1.2, n_f))
        # 25 minutes of data at ~0.25 s per trade
        ts_f = pd.date_range("2025-01-01 09:00", periods=n_f,
                             freq="250ms", tz="UTC")
        trades = pd.DataFrame({"price": px_f, "qty": qty_f,
                               "quote": px_f * qty_f, "taker_side": sides_f}, index=ts_f)
        trades.to_parquet(FIXTURE_PATH)
    # Build synthetic book consistent with the fixture's last price.
    last_px = float(trades["price"].iloc[-1])
    mid_f   = last_px
    rng_b   = np.random.default_rng(42)
    bid_px  = mid_f - 0.5 * np.arange(1, 501) * (mid_f * 1e-4)
    ask_px  = mid_f + 0.5 * np.arange(1, 501) * (mid_f * 1e-4)
    qty_b   = np.abs(rng_b.lognormal(0, 1.2, 500))
    qty_a   = np.abs(rng_b.lognormal(0, 1.2, 500))
    bids    = pd.DataFrame({"price": bid_px, "qty": qty_b})
    asks    = pd.DataFrame({"price": ask_px, "qty": qty_a})
    last_update_id = 0

mid = (bids["price"].iloc[0] + asks["price"].iloc[0]) / 2
spread_bps = (asks["price"].iloc[0] - bids["price"].iloc[0]) / mid * 1e4

print(f"Book source      : {book_src}")
print(f"Trade source     : {trade_src}")
print(f"Best bid         : {bids['price'].iloc[0]:,.2f}")
print(f"Best ask         : {asks['price'].iloc[0]:,.2f}")
print(f"Mid              : {mid:,.2f}")
print(f"Spread           : {spread_bps:.3f} bps")
print(f"Levels loaded    : {len(bids)} bids, {len(asks)} asks")
print(f"Trades loaded    : {len(trades):,} over "
      f"{(trades.index.max()-trades.index.min()).total_seconds()/60:.1f} minutes")

# %% [markdown]
# ---
# ## 3.1 Book reconstruction: bids, asks, mid and spread
#
# **The book is a queue of intentions, not a record of facts.** Every entry says "I will
# buy (or sell) this much at this price or better", and every entry can be withdrawn in
# microseconds. The executed tape (section 3.4) is the harder evidence; the resting book
# is the softer signal. But the resting book is where the price forms before anyone trades.
#
# ### Why does the spread exist? The adverse-selection origin
#
# Consider a car boot sale. Buyers walk the stalls with a budget in mind: "I will pay up
# to £50 for that lamp". Sellers keep their price tags face-down until asked: "I would
# accept £40 but I will ask £60". The **best bid** is the highest any buyer has disclosed;
# the **best ask** is the lowest any seller will state. The gap between them is the
# **spread**: the no-man's land where nobody has yet committed. Something trades only when
# a buyer decides their budget exceeds the best ask, or a seller accepts the best bid.
#
# Now add a twist. Suppose *some* buyers know from an expert appraisal that the lamp is
# worth £200. They will eagerly pay £60. The seller does not know who knows, so every time
# an eager buyer turns up the seller loses money at £60 -- they should have asked £80. The
# rational response, proved formally by Glosten and Milgrom (1985), is to **widen the
# spread**: charge every buyer a premium that covers the expected losses to the informed
# few. In a liquid crypto market the market maker is that seller. The maker quotes both
# sides, earns the spread on uninformed retail flow, and systematically loses to informed
# flow (algorithms, whales, arbitrageurs). VPIN in section 3.6 measures the proportion of
# flow the maker suspects is informed; OFI in section 3.3 measures its recent direction.
# Without this adverse-selection origin, both measures look like arbitrary ratios.

# %% [markdown]
# ### The three key quantities
#
# The book reduces to three portable numbers that carry into every later section: the mid,
# the quoted spread, and the taker side of each trade.
#
# **Mid price** sits in the middle of the spread:
#
# $$m = \frac{p^{\text{bid}} + p^{\text{ask}}}{2}$$
#
# where $p^{\text{bid}}$ is the best (highest) bid price and $p^{\text{ask}}$ is the best
# (lowest) ask price.
#
# **Quoted spread in basis points** normalises the spread across assets:
#
# $$s_{\text{bps}} = \frac{p^{\text{ask}} - p^{\text{bid}}}{m} \times 10{,}000$$
#
# where 1 bp = 0.01%. A spread of 1 bp on BTC at \$100,000 means the bid-ask gap is \$10.
#
# **Taker side** labels each trade on the tape by who crossed the spread. A buyer who
# lifts the ask is a taker buy (+1); a seller who hits the bid is a taker sell (-1). This
# asymmetry is the foundation of every flow measure in sections 3.3-3.6.

# %% [markdown]
# > **Cross-exchange note.** The Binance REST snapshot is one venue's state at one moment.
# > BTC trades simultaneously on Binance, Bybit, Kraken and OKX, and arbitrageurs
# > synchronise prices across venues within milliseconds. Price discovery -- which venue's
# > order book leads the others -- is studied via the Hasbrouck (1995) information-share
# > measure. It is typically concentrated in the highest-volume futures venue (often
# > Binance or CME for BTC). Every spread and depth number here is venue-specific;
# > comparing venues would require parallel REST calls or co-located tick feeds.
#
# ### Synthetic first: the anatomy of a book
#
# First a five-level book built by hand with round numbers, so the anatomy is legible.
# This data is illustrative only; it exists to teach the shape.

# %%
# --- SYNTHETIC: five-level toy book (illustrative only) ----------------------
toy_bids = pd.DataFrame({"price": [99.5, 99.0, 98.5, 98.0, 97.5],
                         "qty":   [2.0,  3.5,  6.0,  9.0,  14.0]})
toy_asks = pd.DataFrame({"price": [100.5, 101.0, 101.5, 102.0, 102.5],
                         "qty":   [2.0,   4.0,   7.0,  11.0,  16.0]})
toy_mid = (toy_bids["price"].iloc[0] + toy_asks["price"].iloc[0]) / 2
toy_spread_bps = (toy_asks["price"].iloc[0] - toy_bids["price"].iloc[0]) / toy_mid * 1e4
print(f"Toy: best bid {toy_bids['price'].iloc[0]:.1f}, best ask {toy_asks['price'].iloc[0]:.1f}, "
      f"mid {toy_mid:.1f}, spread {toy_spread_bps:.0f} bps")

fig, ax = plt.subplots()
ax.bar(toy_bids["price"], toy_bids["qty"], width=0.35,
       color=PALETTE["green"], alpha=0.85, label="bids (buyers queueing)")
ax.bar(toy_asks["price"], toy_asks["qty"], width=0.35,
       color=PALETTE["red"], alpha=0.85, label="asks (sellers queueing)")
ax.axvline(toy_mid, color=PALETTE["grey"], linestyle="--", linewidth=1.2)
ax.annotate("spread: empty gap\nbetween best quotes",
            xy=(toy_mid, 11), ha="center", fontsize=9, color=PALETTE["grey"])
titled(ax, "A toy order book (synthetic, illustrative only)",
       "Buyers queue below mid; sellers above. Size grows away from the mid: front of the queue is risky.")
ax.set_xlabel("Price"); ax.set_ylabel("Resting size (units)")
ax.legend()
save(fig, "03_toy_book.png"); plt.show()

# %% [markdown]
# The green bars (bids) cluster left of the dashed mid-line, the red bars (asks) right of
# it, and the gap between the best bid (99.5) and best ask (100.5) is empty. Size grows
# away from the mid on both sides. Quoting close to the touch is risky, because your order
# is the first to be filled if news arrives, so larger resting intentions park further from
# the price.
#
# Now the real book from the Binance REST API, zoomed to the top 40 levels each side.

# %%
NEAR = 40
b40 = bids.head(NEAR)
a40 = asks.head(NEAR)

fig, ax = plt.subplots()
tick_width = mid * 1.5e-4
ax.bar(b40["price"], b40["qty"], width=tick_width,
       color=PALETTE["green"], alpha=0.85, label="bids")
ax.bar(a40["price"], a40["qty"], width=tick_width,
       color=PALETTE["red"], alpha=0.85, label="asks")
ax.axvline(mid, color=PALETTE["grey"], linestyle="--", linewidth=1.2)
titled(ax, f"{SYMBOL} top-of-book (top {NEAR} levels each side, {book_src})",
       "Irregular real-market texture: size clusters at round numbers and algorithm-favoured levels.")
ax.set_xlabel("Price (USDT)"); ax.set_ylabel("Resting size (BTC)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.legend()
save(fig, "03_book_top.png"); plt.show()

print(f"Best bid: {bids['price'].iloc[0]:,.2f}   Best ask: {asks['price'].iloc[0]:,.2f}")
print(f"Spread  : {spread_bps:.3f} bps of mid")

# %% [markdown]
# **Real books cluster at round numbers.** A live book has *texture*: resting size
# concentrates at round-number prices where algorithms like to queue, and bid/ask depth
# asymmetries reflect current positioning. The quoted spread is the cost of the first unit;
# everything behind it is the subject of section 3.2.
#
# > **Key takeaway.** Use the mid for "the price" and the spread for "the cost of
# > impatience". The single quoted number is the least informative part of the book.

# %% [markdown]
# ---
# ## 3.2 Depth, spread and slope
#
# **A tight spread tells you the price of the first unit; depth tells you the price of
# size.** Two markets can quote identical spreads yet differ tenfold in how much they
# absorb before the price moves. Booking a conference of 200 needs room count, not just the
# cheapest rate -- depth is the order-book equivalent. This section builds the full depth
# picture: USD depth at standard bps bands, the depth accumulation curve, book slope and
# convexity, and book stability.
#
# ### USD depth at standard bps bands
#
# The portable way to quote depth is **USD within N bps of the mid**, which normalises
# across assets and across time. The standard bands are 5, 10, 20, 50, 100 and 200 bps.

# %%
BUCKETS_BPS = [5, 10, 20, 50, 100, 200]

def usd_depth(side: pd.DataFrame, mid: float, bps: float) -> float:
    band = mid * bps / 1e4
    lo, hi = mid - band, mid + band
    inside = side[(side["price"] >= lo) & (side["price"] <= hi)]
    return float((inside["price"] * inside["qty"]).sum())

depth_tbl = pd.DataFrame({
    "bps":     BUCKETS_BPS,
    "bid_usd": [usd_depth(bids, mid, b) for b in BUCKETS_BPS],
    "ask_usd": [usd_depth(asks, mid, b) for b in BUCKETS_BPS],
})
depth_tbl["total_usd"] = depth_tbl["bid_usd"] + depth_tbl["ask_usd"]
depth_tbl["imbalance"] = ((depth_tbl["bid_usd"] - depth_tbl["ask_usd"])
                          / depth_tbl["total_usd"])

pd.options.display.float_format = lambda v: f"{v:,.0f}"
print(depth_tbl[["bps", "bid_usd", "ask_usd", "total_usd"]].to_string(index=False))
pd.reset_option("display.float_format")

# %%
fig, ax = plt.subplots()
ax.plot(depth_tbl["bps"], depth_tbl["bid_usd"] / 1e6, marker="o",
        color=PALETTE["green"], linewidth=1.8, label="cumulative bid depth")
ax.plot(depth_tbl["bps"], depth_tbl["ask_usd"] / 1e6, marker="o",
        color=PALETTE["red"], linewidth=1.8, label="cumulative ask depth")
titled(ax, f"{SYMBOL} depth accumulation curve ({book_src})",
       "Cumulative resting liquidity (USD millions) within each bps band of the mid.")
ax.set_xlabel("Distance from mid (bps)"); ax.set_ylabel("Cumulative depth ($m)")
ax.legend()
save(fig, "03_depth_curve.png"); plt.show()

depth_50 = depth_tbl.loc[depth_tbl["bps"] == 50, "total_usd"].iloc[0]
print(f"Total depth within 50 bps: ${depth_50:,.0f}  (${depth_50/1e6:.1f}m)")

# %% [markdown]
# > **What to look for.** Depth within 50 bps in USD is the standard headline number.
# > Compare it with the order size you intend to trade: if your order exceeds a few percent
# > of that number, you are a price mover, not a price taker.
# >
# > A depth curve that climbs steeply near the touch then flattens means liquidity is
# > concentrated close in (good for medium-sized orders). One that keeps climbing means you
# > can find size but must reach for it. Bid and ask curves of similar height are normal; a
# > large persistent gap is worth investigating.
#
# ### Bid/ask imbalance
#
# When buyers stack more resting size than sellers at a given depth band, the queue is
# tilted. The resting-order imbalance quantifies by how much:
#
# $$\text{imbalance} = \frac{D^{\text{bid}} - D^{\text{ask}}}{D^{\text{bid}} + D^{\text{ask}}} \in [-1, +1]$$
#
# where $D^{\text{bid}}$ is the total resting USD volume on the bid side within the band
# and $D^{\text{ask}}$ is the equivalent on the ask side. A value of +1 means all resting
# money is on the buy side; -1 means all is on the sell side. More resting buy depth is
# sometimes read as short-term upward pressure. The critical caveat: resting orders cost
# nothing to place or cancel, so imbalance is manipulable (spoofing). Treat it as a
# description of the queue, not a forecast.

# %%
fig, ax = plt.subplots()
cols_imb = [PALETTE["green"] if v >= 0 else PALETTE["red"]
            for v in depth_tbl["imbalance"]]
ax.bar(depth_tbl["bps"].astype(str), depth_tbl["imbalance"], color=cols_imb, alpha=0.85)
ax.axhline(0, color=PALETTE["grey"], linewidth=1)
titled(ax, f"{SYMBOL} bid/ask imbalance by depth band",
       "+1 = all resting money on the bid; -1 = all on the ask. Noisy; easily spoofed at the touch.")
ax.set_xlabel("Distance from mid (bps)"); ax.set_ylabel("Imbalance  (-1 to +1)")
ax.set_ylim(-1, 1)
save(fig, "03_imbalance.png"); plt.show()

# %% [markdown]
# ### Depth accumulation curve, order book slope and convexity
#
# The depth table gives how much is resting at fixed bands. Two further numbers compress
# the whole shape of the curve. The **slope** is how fast depth thins as you reach further
# from the price. The **convexity** is whether that thinning accelerates or slows.
#
# For both, we use the full continuous depth curve rather than discrete bands.
#
# The **slope** is how fast cumulative depth $D(x)$ grows as we move $x$ bps away from the
# mid. A linear fit gives:
#
# $$D(x) \approx \alpha + \beta \cdot x$$
#
# where $\beta$ (\$m per bps) is the slope and $\alpha$ is the near-zero intercept (depth
# right at the touch). A steeper slope on the bid side than the ask side means more resting
# buy interest for a given reach from the mid -- asymmetric depth.
#
# **Convexity** asks whether the true curve bends away from the linear fit. We compute
# residuals $\varepsilon(x) = D(x) - (\hat{\alpha} + \hat{\beta} x)$. Positive residuals
# in the mid-range ($50$-$150$ bps) mean depth accumulates faster than linear there -- a
# **convex** curve, with liquidity spread out. Negative mid-range residuals mean depth is
# concentrated near the touch and thins quickly -- a **concave** curve.
#
# First, two synthetic curves show the difference. Illustrative only.

# %%
# --- SYNTHETIC: convex vs concave depth curves (illustrative only) ------------
_bps_syn = np.linspace(1, 200, 100)
_convex  = 0.5 * _bps_syn + 0.003 * _bps_syn**2        # accelerates: spread-out liquidity
_concave = 3.5 * np.log1p(_bps_syn / 5)                 # decelerates: concentrated near touch
_lin_fit_cvx = np.polyfit(_bps_syn, _convex, 1)
_lin_fit_ccv = np.polyfit(_bps_syn, _concave, 1)
_res_cvx = _convex  - np.polyval(_lin_fit_cvx, _bps_syn)
_res_ccv = _concave - np.polyval(_lin_fit_ccv, _bps_syn)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
axes[0].plot(_bps_syn, _convex,  color=PALETTE["blue"],  linewidth=1.8, label="convex (spread-out)")
axes[0].plot(_bps_syn, _concave, color=PALETTE["amber"], linewidth=1.8, label="concave (concentrated)")
axes[0].plot(_bps_syn, np.polyval(_lin_fit_cvx, _bps_syn),
             color=PALETTE["blue"],  linestyle="--", linewidth=0.9, alpha=0.5)
axes[0].plot(_bps_syn, np.polyval(_lin_fit_ccv, _bps_syn),
             color=PALETTE["amber"], linestyle="--", linewidth=0.9, alpha=0.5)
axes[0].set_xlabel("Distance from mid (bps)"); axes[0].set_ylabel("Cumulative depth (arb. units)")
axes[0].legend(fontsize=9)
panel(axes[0], "Convex vs concave accumulation")

axes[1].plot(_bps_syn, _res_cvx,  color=PALETTE["blue"],  linewidth=1.8, label="convex residuals")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=1)
axes[1].set_xlabel("Distance from mid (bps)"); axes[1].set_ylabel("Residual (curve minus linear fit)")
axes[1].legend(fontsize=9)
panel(axes[1], "Convex: positive mid-range residuals")

axes[2].plot(_bps_syn, _res_ccv,  color=PALETTE["amber"], linewidth=1.8, label="concave residuals")
axes[2].axhline(0, color=PALETTE["grey"], linewidth=1)
axes[2].set_xlabel("Distance from mid (bps)"); axes[2].set_ylabel("Residual (curve minus linear fit)")
axes[2].legend(fontsize=9)
panel(axes[2], "Concave: negative mid-range residuals")

gtitle(fig, "Book slope convexity concept (synthetic, illustrative only)")
save(fig, "03_book_slope_concept.png"); plt.show()
print("Convex: liquidity spread out, positive mid-range residuals.")
print("Concave: concentrated near touch, negative mid-range residuals.")

# %%
# Now the real book slope and convexity from the Binance snapshot.
def depth_vs_bps(side: pd.DataFrame, mid: float, n_points: int = 100) -> pd.DataFrame:
    """Cumulative USD depth at n evenly-spaced bps distances from the mid."""
    max_bps = 200.0
    bps_grid = np.linspace(0.1, max_bps, n_points)
    depths = []
    for b in bps_grid:
        band = mid * b / 1e4
        lo, hi = mid - band, mid + band
        ins = side[(side["price"] >= lo) & (side["price"] <= hi)]
        depths.append(float((ins["price"] * ins["qty"]).sum()))
    return pd.DataFrame({"bps": bps_grid, "cum_usd": depths})

bid_curve = depth_vs_bps(bids, mid)
ask_curve = depth_vs_bps(asks, mid)

# Linear regression for slope; residuals for convexity
def _slope_and_residuals(curve: pd.DataFrame) -> tuple[float, float, np.ndarray]:
    x = curve["bps"].values
    y = curve["cum_usd"].values / 1e6
    slope, intercept, r, p, _ = stats.linregress(x, y)
    residuals = y - (slope * x + intercept)
    return slope, r**2, residuals

bid_slope, bid_r2, bid_res = _slope_and_residuals(bid_curve)
ask_slope, ask_r2, ask_res = _slope_and_residuals(ask_curve)
print(f"Bid-side slope: {bid_slope:.3f} $m per bps  (R² {bid_r2:.3f})")
print(f"Ask-side slope: {ask_slope:.3f} $m per bps  (R² {ask_r2:.3f})")
print(f"Slope asymmetry (bid/ask): {bid_slope/ask_slope:.3f}")
bid_convex_sign = "convex (spread-out)" if bid_res[50] > 0 else "concave (concentrated near touch)"
ask_convex_sign = "convex (spread-out)" if ask_res[50] > 0 else "concave (concentrated near touch)"
print(f"Bid-side convexity: {bid_convex_sign}")
print(f"Ask-side convexity: {ask_convex_sign}")

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
# Panel 1: bid depth curve with fit
axes[0].plot(bid_curve["bps"], bid_curve["cum_usd"] / 1e6, color=PALETTE["green"], linewidth=1.8)
_bm, _bc = np.polyfit(bid_curve["bps"], bid_curve["cum_usd"] / 1e6, 1)
axes[0].plot(bid_curve["bps"], _bm * bid_curve["bps"] + _bc, color=PALETTE["grey"],
            linestyle="--", linewidth=1, label=f"linear fit ({_bm:.2f})")
axes[0].set_xlabel("Distance from mid (bps)"); axes[0].set_ylabel("Cumulative depth ($m)")
axes[0].legend(fontsize=9)
panel(axes[0], "Bid-side depth curve")
# Panel 2: ask depth curve with fit
axes[1].plot(ask_curve["bps"], ask_curve["cum_usd"] / 1e6, color=PALETTE["red"], linewidth=1.8)
_am, _ac = np.polyfit(ask_curve["bps"], ask_curve["cum_usd"] / 1e6, 1)
axes[1].plot(ask_curve["bps"], _am * ask_curve["bps"] + _ac, color=PALETTE["grey"],
            linestyle="--", linewidth=1, label=f"linear fit ({_am:.2f})")
axes[1].set_xlabel("Distance from mid (bps)"); axes[1].set_ylabel("Cumulative depth ($m)")
axes[1].legend(fontsize=9)
panel(axes[1], "Ask-side depth curve")
# Panel 3: residuals (convexity signal)
axes[2].plot(bid_curve["bps"], bid_res, color=PALETTE["green"], linewidth=1.5, label="bid residuals")
axes[2].plot(ask_curve["bps"], ask_res, color=PALETTE["red"],   linewidth=1.5, label="ask residuals")
axes[2].axhline(0, color=PALETTE["grey"], linewidth=1)
axes[2].fill_between(bid_curve["bps"], bid_res, 0,
                     where=bid_res > 0, color=PALETTE["green"], alpha=0.15)
axes[2].fill_between(bid_curve["bps"], bid_res, 0,
                     where=bid_res < 0, color=PALETTE["red"], alpha=0.15)
axes[2].set_xlabel("Distance from mid (bps)"); axes[2].set_ylabel("Residual ($m vs linear)")
axes[2].legend(fontsize=9)
panel(axes[2], "Convexity residuals: +ve = convex, -ve = concave")
gtitle(fig, f"{SYMBOL} book slope and convexity ({book_src})")
save(fig, "03_book_slope.png"); plt.show()

# %% [markdown]
# **Slope tells you how fast you run out; convexity tells you whether the thinning is
# front-loaded or back-loaded.** Positive mid-range residuals (convex) mean there is more
# depth further out than a linear extrapolation predicts -- reassuring for large orders.
# Negative residuals (concave) mean depth is front-loaded and thins fast.
#
# In practice, BTC on Binance tends to be mildly concave: heavy activity near the touch
# from market-making algos, with relatively little resting depth at 100-200 bps out.

# %% [markdown]
# ### Book stability: rolling coefficient of variation
#
# A tight spread right now means nothing if the depth behind it vanishes in 30 seconds.
# Stability asks how much the depth *fluctuates* over recent snapshots. From the single
# current snapshot, we proxy it with the coefficient of variation (CV = std/mean) of the
# level-by-level sizes on each side. A uniform, stable book has low CV. A spiky book --
# large clusters at a few levels, almost nothing elsewhere -- has high CV.
#
# > **Key takeaway.** Spread and 50-bps depth are the two headline numbers. The slope says
# > how fast liquidity thins away from the mid; the CV says whether what you see will still
# > be there in 30 seconds.

# %%
def book_stability_cv(side: pd.DataFrame, top_n: int = 100) -> float:
    qtys = side["qty"].head(top_n).values
    return float(qtys.std() / qtys.mean()) if qtys.mean() > 0 else np.nan

bid_cv = book_stability_cv(bids)
ask_cv = book_stability_cv(asks)
print(f"Bid-side CV (top 100 levels): {bid_cv:.3f}   (low = uniform; high = spiky)")
print(f"Ask-side CV (top 100 levels): {ask_cv:.3f}")
print(f"Interpretation: CV below ~1.0 is a well-distributed book; "
      f"above ~2.0 is concentrated at specific levels.")

# %% [markdown]
# ---
# ## 3.3 Taker-flow imbalance, OFI proxy and decay half-life
#
# **The formal OFI and our tape-derived proxy are not the same thing -- an important
# distinction.**
#
# The Cont, Kukanov and Stoikov (2014) Order Flow Imbalance (OFI) measure is defined from
# *changes at the best bid and ask across consecutive L2 book snapshots*. At the best bid,
# each update is a positive event if the queue size grew (new limit orders arrived) or a
# negative event if it shrank (cancellations or fills consumed it). The same logic applies
# at the best ask. This requires tick-level L2 book data: the full book event stream, not
# just the aggTrades tape.
#
# What we compute from the aggTrades tape is a **taker-flow imbalance proxy**: within each
# time bucket, signed taker volume normalised to $[-1, +1]$. This measures which side of
# the spread participants chose to *cross*. It misses two things: (a) limit-order arrivals
# and cancellations that never traded, and (b) events at the best quotes that did not
# result in a print. It is a useful and commonly used proxy -- the two measures are
# correlated -- but it is not the formal Cont-Kukanov-Stoikov OFI. We label it
# **taker-flow imbalance** throughout.

# %% [markdown]
# Watching who actually hails a cab tells you more about urgency than counting people near
# the rank. The trade tape is the hailing, not the queueing. The formal OFI adds one more
# dimension: it also counts people who join or leave the queue without ever flagging a cab
# down -- the limit-order arrivals and cancellations the trade tape cannot see.
#
# ### Taker-flow imbalance formula
#
# The TFI z-score tells you how aggressive this bar's taker buying is, relative to recent
# session norms. Here is how we get there.
#
# Within each 1-minute bar $t$, let $V^+_t$ be the total taker-buy volume and $V^-_t$ the
# total taker-sell volume. The taker-flow imbalance is:
#
# $$\text{TFI}_t = \frac{V^+_t - V^-_t}{V^+_t + V^-_t} \in [-1, +1]$$
#
# where $V^+_t + V^-_t$ is the total taker volume in the bar. We z-score this over the
# session:
#
# $$z_t = \frac{\text{TFI}_t - \bar{\text{TFI}}}{\sigma_{\text{TFI}}}$$
#
# where $\bar{\text{TFI}}$ and $\sigma_{\text{TFI}}$ are the session mean and standard
# deviation. A z-score above +1.5 means this bar's taker buying is unusually aggressive
# relative to the session norm. (The code uses an expanding mean and standard deviation, so
# each bar's z-score uses only data up to that point and avoids look-ahead; see section
# 3.10 for why.)
#
# ### Taker-flow imbalance from the tape

# %%
# Bucket trades into 1-minute bars
trades["signed_qty"] = trades["taker_side"] * trades["qty"]
trades["buy_qty"]  = trades["qty"].where(trades["taker_side"] == 1,  0.0)
trades["sell_qty"] = trades["qty"].where(trades["taker_side"] == -1, 0.0)

ofi_raw = trades.resample("1min").agg(
    buy_vol =("buy_qty",  "sum"),
    sell_vol=("sell_qty", "sum"),
    price   =("price",    "last"),
).dropna(subset=["price"])

ofi_raw["total_vol"] = ofi_raw["buy_vol"] + ofi_raw["sell_vol"]
ofi_raw["ofi"] = ((ofi_raw["buy_vol"] - ofi_raw["sell_vol"])
                  / ofi_raw["total_vol"].replace(0, np.nan)).fillna(0)
ofi_mean = ofi_raw["ofi"].mean()   # full-sample summary for the print below
ofi_std  = ofi_raw["ofi"].std()
# Use expanding window so each bar's z-score only uses data up to that point
exp_mean = ofi_raw["ofi"].expanding().mean()
exp_std  = ofi_raw["ofi"].expanding().std()
ofi_raw["ofi_z"] = ((ofi_raw["ofi"] - exp_mean)
                    / exp_std.replace(0.0, np.nan)).fillna(0.0)

print(f"1-minute OFI bars computed: {len(ofi_raw)}")
print(f"OFI mean: {ofi_mean:.3f}  std: {ofi_std:.3f}")
print(f"OFI range: [{ofi_raw['ofi'].min():.3f}, {ofi_raw['ofi'].max():.3f}]")

# %%
if len(ofi_raw) >= 3:
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
    axes[0].plot(ofi_raw.index, ofi_raw["price"], color=PALETTE["ink"], linewidth=1.0)
    panel(axes[0], "Traded price (1-min last)")
    axes[0].set_ylabel("Price (USDT)")
    colors_ofi = [PALETTE["green"] if v >= 0 else PALETTE["red"] for v in ofi_raw["ofi"]]
    axes[1].bar(ofi_raw.index, ofi_raw["ofi"], width=0.0006,
                color=colors_ofi, alpha=0.85)
    axes[1].axhline(0, color=PALETTE["grey"], linewidth=1)
    panel(axes[1], "1-min order flow imbalance (OFI): +1 = all taker buys, -1 = all sells")
    axes[1].set_ylabel("OFI"); axes[1].set_ylim(-1.05, 1.05)
    gtitle(fig, f"{SYMBOL} price and OFI ({trade_src})")
    save(fig, "03_ofi.png"); plt.show()

# %% [markdown]
# ### AR(1) half-life concept: seeing the formula before the data
#
# First a synthetic chart for the intuition, before computing the half-life on real data.
# An AR(1) process $z_t = \phi z_{t-1} + \varepsilon_t$ decays geometrically: after $k$
# steps a shock of size 1 has decayed to $\phi^k$. The **half-life** $h$ is the number of
# steps for the impulse to reach 0.5:
#
# $$\phi^h = \tfrac{1}{2} \implies h = \frac{-\ln 2}{\ln \phi}$$
#
# where $\phi \in (0, 1)$ is the lag-1 autocorrelation (the AR coefficient), $\ln 2
# \approx 0.693$ is a constant, and $h$ is measured in the same units as the bar interval.
# A series with $\phi = 0.8$ has half-life $h = -\ln 2 / \ln 0.8 \approx 3.1$ bars; one
# with $\phi = 0.3$ has $h \approx 0.6$ bars (it decays in under one bar). Synthetic and
# illustrative only.

# %%
# --- SYNTHETIC: AR(1) half-life concept (illustrative only) -------------------
_phi_vals = [0.80, 0.30]
_phi_cols  = [PALETTE["blue"], PALETTE["amber"]]
_lags_hl   = np.arange(0, 15)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
for phi, col in zip(_phi_vals, _phi_cols):
    hl = -np.log(2) / np.log(phi)
    axes[0].plot(_lags_hl, phi ** _lags_hl, color=col, linewidth=1.8,
                 label=f"φ = {phi:.2f}  (half-life = {hl:.1f} bars)")
axes[0].axhline(0.5, color=PALETTE["grey"], linestyle="--", linewidth=1, label="0.5 threshold")
axes[0].set_xlabel("Lag (bars)"); axes[0].set_ylabel("Impulse remaining (fraction)")
axes[0].legend(fontsize=9)
panel(axes[0], "AR(1) impulse-response decay")

# Half-life as a function of phi
_phi_range = np.linspace(0.05, 0.97, 200)
_hl_range  = -np.log(2) / np.log(_phi_range)
axes[1].plot(_phi_range, _hl_range, color=PALETTE["ink"], linewidth=1.8)
for phi, col in zip(_phi_vals, _phi_cols):
    hl = -np.log(2) / np.log(phi)
    axes[1].scatter([phi], [hl], color=col, zorder=5, s=60)
    axes[1].annotate(f"φ={phi:.2f}\nh={hl:.1f}", xy=(phi, hl),
                     xytext=(phi + 0.03, hl + 0.4), fontsize=8, color=col)
axes[1].set_xlabel("Lag-1 autocorrelation φ"); axes[1].set_ylabel("Half-life (bars)")
axes[1].set_ylim(0, 8)
panel(axes[1], "Half-life vs φ")

gtitle(fig, "AR(1) half-life concept (synthetic, illustrative only)")
save(fig, "03_halflife_concept.png"); plt.show()

# %% [markdown]
# ### Taker-flow imbalance z-score and half-life
#
# When the TFI z-score spikes above a threshold (say $z > 1.5$), how quickly does it revert
# to neutral? The **decay half-life** is estimated from the lag-1 autocorrelation
# $\hat{\phi}$ of the z-score series, treating it as approximately AR(1):
#
# $$h = \frac{-\ln 2}{\ln |\hat{\phi}|}$$
#
# where $\hat{\phi}$ is the sample lag-1 autocorrelation and $h$ is in 1-minute bars. A
# long half-life means pressure is persistent; a short one means it is transient.

# %%
if len(ofi_raw) >= 10 and ofi_raw["ofi_z"].std() > 0:
    acf1 = ofi_raw["ofi_z"].autocorr(lag=1)
    half_life_bars = -np.log(2) / np.log(abs(acf1)) if abs(acf1) > 0 and abs(acf1) < 1 else np.nan
    print(f"TFI z-score: lag-1 autocorrelation = {acf1:.3f}")
    print(f"Implied half-life: {half_life_bars:.1f} 1-minute bars "
          f"({'~{:.0f} minutes'.format(half_life_bars) if not np.isnan(half_life_bars) else 'n/a'})")

    lags = range(1, min(20, len(ofi_raw) // 2))
    acf_vals = [ofi_raw["ofi_z"].autocorr(lag=k) for k in lags]

    fig, ax = plt.subplots()
    ax.bar(list(lags), acf_vals, color=PALETTE["blue"], alpha=0.8)
    ax.axhline(0, color=PALETTE["grey"], linewidth=1)
    ax.axhline(2 / np.sqrt(len(ofi_raw)), color=PALETTE["grey"],
               linestyle="--", linewidth=1, label="95% significance band")
    ax.axhline(-2 / np.sqrt(len(ofi_raw)), color=PALETTE["grey"],
               linestyle="--", linewidth=1)
    titled(ax, "ACF of 1-min taker-flow imbalance z-score",
           f"Lag-1 autocorr = {acf1:.3f}; half-life ≈ {half_life_bars:.1f} bars. Dashed = 95% band.")
    ax.set_xlabel("Lag (1-min bars)"); ax.set_ylabel("Autocorrelation")
    ax.legend(fontsize=9)
    save(fig, "03_ofi_acf.png"); plt.show()
else:
    print("Insufficient bars for ACF (need >= 10). Skipping ACF chart.")
    fig, ax = plt.subplots()
    ax.text(0.5, 0.5, "Insufficient data for ACF\n(need >= 10 bars)",
            ha="center", va="center", transform=ax.transAxes, fontsize=12,
            color=PALETTE["grey"])
    titled(ax, "ACF of 1-min taker-flow imbalance z-score",
           "Skipped: insufficient data in this capture window.")
    save(fig, "03_ofi_acf.png"); plt.show()

# %% [markdown]
# > **What to look for.** A lag-1 ACF near 0.5 on 1-minute OFI means persistent pressure
# > lasting roughly 1.0 bar. Below ~0.2 is essentially memoryless: each minute's
# > imbalance is uninformative about the next. Values above 0.6 suggest sustained
# > directional campaigns or illiquid conditions where imbalance cannot resolve quickly.
# >
# > **Key takeaway.** TFI is executed-flow imbalance: the cost-of-crossing proxy for
# > urgency, not the resting-order queue. The z-score tells you where today's pressure
# > sits relative to recent history; the half-life tells you how long it is likely to persist.

# %% [markdown]
# ---
# ## 3.4 CVD and taker flow
#
# **CVD is the scoreboard of who paid to move the market.** Cumulative Volume Delta (CVD)
# is the running sum of signed taker volume: taker buys add, taker sells subtract. It
# measures the net urgency of everyone who chose to cross the spread rather than wait.
#
# The key read is divergence. **Price and CVD should trend together** when the price move
# is driven by real aggression. When they diverge -- price flat while CVD climbs, or price
# moving while CVD is flat -- it signals either absorption or a liquidity-driven move.
# Those divergences are where information lives.
#
# ### Synthetic absorption: what the pattern looks like
#
# We manufacture a tape where 65% of trades are taker buys but the price is pinned, as if a
# large passive seller is absorbing all the aggression. Synthetic and illustrative only.

# %%
rng = np.random.default_rng(7)
n_syn = 500
syn = pd.DataFrame(index=pd.RangeIndex(n_syn))
syn["side"] = rng.choice([1, -1], size=n_syn, p=[0.65, 0.35])
syn["qty"]  = rng.lognormal(0.0, 1.0, n_syn)
syn["price"] = (100 + 0.05 * np.sin(np.linspace(0, 6 * np.pi, n_syn))
                + rng.normal(0, 0.015, n_syn))
syn["cvd"]   = (syn["side"] * syn["qty"]).cumsum()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, layout="constrained")
ax1.plot(syn.index, syn["price"], color=PALETTE["ink"], linewidth=1.0)
panel(ax1, "Synthetic price: pinned in a narrow band")
ax1.set_ylabel("Price")
ax2.plot(syn.index, syn["cvd"], color=PALETTE["green"], linewidth=1.3)
ax2.fill_between(syn.index, syn["cvd"], 0, color=PALETTE["green"], alpha=0.15)
ax2.axhline(0, color=PALETTE["grey"], linewidth=1)
panel(ax2, "Synthetic CVD: relentless net buying absorbed by resting sells")
ax2.set_ylabel("CVD (units)"); ax2.set_xlabel("Trade number")
gtitle(fig, "Absorption pattern (synthetic, illustrative only)")
save(fig, "03_cvd_absorption.png"); plt.show()

# %% [markdown]
# The price meanders in a narrow band (top) while CVD climbs monotonically (bottom). The
# buying is real: it cost money. The price refuses to move because a large passive seller
# is refilling the ask faster than the buyers consume it. When that seller exhausts their
# inventory, the buying pressure becomes unopposed and price should move. The synthetic
# tape cannot tell you when; the real tape tells you *where to watch*.

# %%
# --- Real CVD from the tape ---------------------------------------------------
trades["signed_qty"] = trades["taker_side"] * trades["qty"]
trades["cvd"] = trades["signed_qty"].cumsum()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, layout="constrained")
ax1.plot(trades.index, trades["price"], color=PALETTE["ink"], linewidth=0.8)
panel(ax1, f"{SYMBOL} traded price")
ax1.set_ylabel("Price (USDT)")
cvd_col = PALETTE["green"] if trades["cvd"].iloc[-1] >= 0 else PALETTE["red"]
ax2.plot(trades.index, trades["cvd"], color=cvd_col, linewidth=1.2)
ax2.fill_between(trades.index, trades["cvd"], 0, color=cvd_col, alpha=0.15)
ax2.axhline(0, color=PALETTE["grey"], linewidth=1)
panel(ax2, "Cumulative volume delta (CVD): net taker buys minus taker sells")
ax2.set_ylabel("CVD (BTC)"); ax2.set_xlabel("Time (UTC)")
gtitle(fig, f"{SYMBOL} price and CVD ({trade_src})")
save(fig, "03_cvd.png"); plt.show()

net_cvd = trades["cvd"].iloc[-1]
buy_share = (trades["taker_side"] == 1).mean()
print(f"Net CVD over window: {net_cvd:+.4f} BTC")
print(f"Taker buy share: {buy_share:.1%}   Taker sell share: {1-buy_share:.1%}")

# %% [markdown]
# **CVD confirming price means real aggression; divergence means something is off.** Read
# the two panels together. CVD trending with price means the move has real aggression
# behind it. CVD diverging from price signals either absorption (price stalls, CVD climbs)
# or a liquidity-vacuum move (price moves on thin volume with little net taker activity).
#
# > **What to look for.** The *slope* of CVD against the *slope* of price. Agreement is
# > confirmation; sustained divergence is the signal worth investigating. Never compare
# > CVD *levels* across different capture windows; only shapes within one window.
# >
# > **Key takeaway.** CVD is the executed-flow cousin of resting-order imbalance. It cost
# > real money to move it, which makes it harder to fake.

# %% [markdown]
# ---
# ## 3.5 Trade-size structure and market-impact fits
#
# **Who is on the tape, and what do they pay to trade?** The distribution of trade sizes
# reveals the participant mix: many tiny fills from retail algos and retail market orders,
# a handful of large prints from institutional flow. The gap between median and mean trade
# size is itself a retail/institutional gauge. In a retail-dominated tape the median is
# close to the mean; in an institutional one, a few large prints pull the mean far above
# the median.
#
# Beyond the trade-size histogram, we fit the empirical **market impact** function: how
# does the price move as a function of signed order size? Across a broad empirical
# literature (Bouchaud et al. 2018), impact grows approximately as the square root of size,
# across many asset classes. We test this on the real tape.

# %%
# --- Trade-size bucketing ---------------------------------------------------
EDGES = [0, 100, 1_000, 10_000, 100_000, np.inf]
LABELS = ["< $100", "$100-1k", "$1k-10k", "$10k-100k", "> $100k"]
trades["size_band"] = pd.cut(trades["quote"], bins=EDGES, labels=LABELS)

by_band = trades.groupby("size_band", observed=False).agg(
    n_trades  =("quote", "size"),
    volume_usd=("quote", "sum"),
).reindex(LABELS).fillna(0.0)
by_band["vol_share"]   = by_band["volume_usd"] / by_band["volume_usd"].sum()
by_band["trade_share"] = by_band["n_trades"]   / by_band["n_trades"].sum()

med_size = trades["quote"].median()
mea_size = trades["quote"].mean()
inst_share = by_band.loc["> $100k", "vol_share"] if "> $100k" in by_band.index else 0.0
print(f"Median trade size: ${med_size:,.0f}")
print(f"Mean trade size  : ${mea_size:,.0f}")
print(f"Mean/median ratio: {mea_size/med_size:.1f}x  (higher = more concentrated in large prints)")
print(f"Institutional share (>$100k) of volume: {inst_share:.1%}")
print(by_band[["n_trades", "vol_share", "trade_share"]].to_string(
    formatters={"vol_share": "{:.1%}".format, "trade_share": "{:.1%}".format}))

# %%
fig, ax = plt.subplots()
x = np.arange(len(LABELS))
ax.bar(x - 0.2, by_band["trade_share"].values, width=0.4,
       color=PALETTE["grey"], alpha=0.9, label="share of trade count")
ax.bar(x + 0.2, by_band["vol_share"].values, width=0.4,
       color=PALETTE["blue"], alpha=0.9, label="share of volume")
ax.set_xticks(x); ax.set_xticklabels(LABELS, rotation=15, ha="right")
titled(ax, f"{SYMBOL} trade-size distribution",
       "Tiny fills dominate by count; larger prints carry disproportionate volume share.")
ax.set_ylabel("Share")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend()
save(fig, "03_trade_sizes.png"); plt.show()

# %% [markdown]
# ### Square-root market impact model
#
# How much does price move when you trade \$1m versus \$10m? Not proportionally. A broad
# empirical literature (Bouchaud et al. 2009, 2018) finds that market impact -- the price
# move caused by an order of size $Q$ -- grows approximately as the square root of $Q$:
#
# $$\Delta p \propto \sigma \sqrt{\frac{Q}{V_{\text{daily}}}}$$
#
# where $\Delta p$ is the realised price impact (bps), $\sigma$ is daily volatility, and
# $V_{\text{daily}}$ is the daily traded volume. Taking logs:
#
# $$\ln |\Delta p| = \alpha + \beta \cdot \ln Q + \varepsilon$$
#
# where $\beta \approx 0.5$ under the square-root law. $\beta < 0.5$ means impact grows
# slower than the square root (a deep, resilient book); $\beta > 0.5$ means super-linear
# impact (a thin book, or an order size that exceeds the depth available at each price
# level).
#
# **The critical caveat comes first.** This is a *contemporaneous* relationship: the flow
# that moved the price in bar $t$ and the return in bar $t$ are measuring the same event.
# This is physics, not alpha. Any backtest that uses within-bar impact as a predictive
# signal has a look-ahead leak.
#
# We aggregate the tape into 1-minute bars and test this on the real data.

# %%
bars_1m = trades.resample("1min").agg(
    open    =("price",    "first"),
    close   =("price",    "last"),
    buy_vol =("buy_qty",  "sum"),
    sell_vol=("sell_qty", "sum"),
).dropna(subset=["close"])

bars_1m = bars_1m[bars_1m["open"] > 0].copy()
bars_1m["ret_bps"]    = (bars_1m["close"] - bars_1m["open"]) / bars_1m["open"] * 1e4
bars_1m["net_vol"]    = bars_1m["buy_vol"] - bars_1m["sell_vol"]
bars_1m["tot_vol"]    = bars_1m["buy_vol"] + bars_1m["sell_vol"]
bars_1m["log_vol"]    = np.log1p(bars_1m["tot_vol"].abs().clip(lower=1e-8))
bars_1m["log_impact"] = np.log1p(bars_1m["ret_bps"].abs().clip(lower=1e-8))

valid_impact = bars_1m.dropna(subset=["log_vol", "log_impact"])
valid_impact = valid_impact[np.isfinite(valid_impact["log_vol"]) &
                            np.isfinite(valid_impact["log_impact"])]

if len(valid_impact) >= 5:
    slope_imp, intercept_imp, r_imp, p_imp, _ = stats.linregress(
        valid_impact["log_vol"], valid_impact["log_impact"])
    print(f"Log-log impact fit: slope = {slope_imp:.3f} "
          f"(expected ~0.5 for square-root law), R² = {r_imp**2:.3f}, p = {p_imp:.3f}")
    print(f"Interpretation: slope < 0.5 = impact grows slower than sqrt; "
          f"slope > 0.5 = super-linear impact (thin book or large orders).")

    fig, ax = plt.subplots()
    ax.scatter(valid_impact["log_vol"], valid_impact["log_impact"],
               s=20, color=PALETTE["blue"], alpha=0.5)
    xline = np.linspace(valid_impact["log_vol"].min(), valid_impact["log_vol"].max(), 100)
    ax.plot(xline, slope_imp * xline + intercept_imp,
            color=PALETTE["red"], linewidth=1.8, label=f"fit slope = {slope_imp:.3f}")
    ax.plot(xline, 0.5 * xline + intercept_imp,
            color=PALETTE["grey"], linestyle="--", linewidth=1,
            label="sqrt law (slope = 0.5)")
    titled(ax, f"{SYMBOL} log-log market impact (1-min bars, {trade_src})",
           "Each point is one minute. Contemporaneous, not predictive. Slope ~0.5 = square-root law.")
    ax.set_xlabel("log(1 + |volume|)"); ax.set_ylabel("log(1 + |return bps|)")
    ax.legend()
    save(fig, "03_impact_loglog.png"); plt.show()
else:
    print(f"Only {len(valid_impact)} valid bars; skipping log-log fit.")
    fig, ax = plt.subplots()
    ax.text(0.5, 0.5, f"Insufficient data for log-log fit\n({len(valid_impact)} bars)",
            ha="center", va="center", transform=ax.transAxes, fontsize=12,
            color=PALETTE["grey"])
    titled(ax, f"{SYMBOL} log-log market impact", "Skipped: insufficient bars.")
    save(fig, "03_impact_loglog.png"); plt.show()

# %% [markdown]
# ### Level-walk slippage: the dollar cost of size
#
# The log-log fit describes the *statistical* impact pattern. The **level-walk** gives the
# exact cost for a specific order size by consuming the book level by level.

# %%
def walk_book(side: pd.DataFrame, mid: float, notional_usd: float) -> dict:
    spent = filled_base = 0.0
    last_px = mid
    for price, qty in zip(side["price"].values, side["qty"].values):
        level_usd = price * qty
        if spent + level_usd >= notional_usd:
            take_usd = notional_usd - spent
            filled_base += take_usd / price
            spent = notional_usd; last_px = price
            break
        spent += level_usd; filled_base += qty; last_px = price
    filled = spent >= notional_usd * 0.999
    vwap   = spent / filled_base if filled_base > 0 else np.nan
    slip   = (vwap - mid) / mid * 1e4
    return {"vwap": vwap, "slippage_bps": slip, "worst_price": last_px, "filled": filled}

SIZES = [50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000]
impact_tbl = pd.DataFrame({
    "notional_usd": SIZES,
    "buy_bps" : [walk_book(asks, mid, n)["slippage_bps"] for n in SIZES],
    "sell_bps": [-walk_book(bids, mid, n)["slippage_bps"] for n in SIZES],
})

fig, ax = plt.subplots()
ax.plot(impact_tbl["notional_usd"] / 1e6, impact_tbl["buy_bps"], marker="o",
        color=PALETTE["red"], label="buy (walk the asks)")
ax.plot(impact_tbl["notional_usd"] / 1e6, impact_tbl["sell_bps"], marker="o",
        color=PALETTE["green"], label="sell (walk the bids)")
titled(ax, f"{SYMBOL} level-walk slippage curve",
       "Slippage vs order size. Each bp on $1m = $100. Past the fee line, orders need splitting.")
ax.set_xlabel("Order size ($m)"); ax.set_ylabel("Slippage (bps)")
ax.axhline(10, color=PALETTE["amber"], linestyle="--", linewidth=1, label="~10 bps fee reference")
ax.legend()
save(fig, "03_slippage_curve.png"); plt.show()

print(impact_tbl.to_string(index=False,
    formatters={"notional_usd": lambda v: f"${v/1e3:.0f}k",
                "buy_bps": lambda v: f"{v:.2f}", "sell_bps": lambda v: f"{v:.2f}"}))

# %% [markdown]
# ### Kyle's lambda: the linear impact coefficient
#
# Kyle (1985) proposed a simpler linear model alongside the square-root law. It describes
# the same physical relationship, but is easier to estimate and to compare across sessions
# and venues. The model states that price change is proportional to signed order flow:
#
# $$\Delta p = \lambda \cdot \Delta F + \varepsilon$$
#
# where $\Delta p$ is the price change in bps per bar, $\Delta F$ is the signed net taker
# volume (buys minus sells in that bar), $\lambda$ is **Kyle's lambda** (price impact per
# unit of flow), and $\varepsilon$ is noise. A higher $\lambda$ means each unit of flow
# moves the price more -- a less liquid market. We estimate $\lambda$ as the OLS slope of
# per-bar price change on per-bar net taker volume.

# %%
if len(bars_1m) >= 5 and "net_vol" in bars_1m.columns:
    _kyle_df = bars_1m[["ret_bps", "net_vol"]].dropna()
    _kyle_df = _kyle_df[np.isfinite(_kyle_df["ret_bps"]) & np.isfinite(_kyle_df["net_vol"])]
    if len(_kyle_df) >= 5:
        lam, lam_int, lam_r, lam_p, lam_se = stats.linregress(
            _kyle_df["net_vol"], _kyle_df["ret_bps"])
        print(f"Kyle's lambda (OLS slope): {lam:.6f} bps per BTC of net flow")
        print(f"  Standard error: {lam_se:.6f}   R² = {lam_r**2:.3f}   p = {lam_p:.4f}")
        print(f"  Interpretation: 1 BTC of net taker buy flow moves price ~{lam:.4f} bps")
        if len(valid_impact) >= 5:
            print(f"  Square-root law slope for comparison: {slope_imp:.3f} "
                  f"(log-log, different functional form)")
        print(f"  Kyle's lambda is contemporaneous like the sqrt fit -- not a predictive signal.")
    else:
        print("Insufficient bars for Kyle's lambda.")
else:
    print("Insufficient data for Kyle's lambda.")

# %% [markdown]
# **The log-log slope is the single number that tells you whether this book can absorb your
# order.** A slope below 0.5 means sub-linear impact: the book is deep enough that
# successive units cost less per unit than the first. A slope above 0.5 means super-linear
# cost: large orders bite into thin levels and get progressively more expensive.
#
# Kyle's lambda gives the same information in linear form: each BTC of net taker flow moves
# the price by $\hat{\lambda}$ bps. The two models connect the academic literature (Kyle)
# to the practitioner measurement (square-root fit) -- different parametric forms for the
# same physical phenomenon. The level-walk slippage table then converts both into dollar
# terms for actual order sizes.
#
# > **What to look for.** The order size where slippage crosses your taker fee (often
# > around 5-10 bps) is the "execution strategy required" threshold. Past that point a
# > single market order is the most expensive possible approach; splitting the order over
# > time is the Almgren-Chriss insight. Asymmetry between the buy and sell curves means the
# > book is unbalanced on one side. A Kyle's lambda that is statistically significant
# > (p < 0.05) confirms that net taker flow has a measurable contemporaneous price impact
# > in the data window.

# %% [markdown]
# ---
# ## 3.6 VPIN, flow toxicity and realised spread
#
# **VPIN estimates how one-sided recent flow has been, because one-sided flow is what
# poisons market makers.** Recall from section 3.1: a market maker quotes both sides of the
# spread to earn the bid-ask gap on balanced flow. When flow turns one-sided, every fill is
# against a better-informed counterparty. The maker buys at the bid, price falls; buys
# again, price falls more. This is the adverse-selection loss the spread was meant to
# compensate. When the informed fraction of flow is high enough, the spread no longer
# compensates, and the rational defensive responses are to widen spreads, pull depth and
# step back from the touch.
#
# VPIN (Volume-synchronised Probability of INformed trading, Easley, Lopez de Prado and
# O'Hara 2012) was proposed as a real-time measure of this toxicity risk.
#
# The construction: divide the tape into $n$ equal-volume buckets, so busy,
# information-rich periods contribute more buckets than quiet ones. Within each bucket,
# compute the **bucket imbalance**:
#
# $$\text{VPIN bucket} = \frac{|V^+ - V^-|}{V^+ + V^-}$$
#
# where $V^+$ is taker-buy volume and $V^-$ is taker-sell volume within the bucket. Then
# average over a rolling window of $n$ buckets. Fully balanced flow ($V^+ = V^-$) gives 0;
# fully one-sided ($V^- = 0$) gives 1.
#
# **The critique.** Andersen and Bondarenko (2014) showed that VPIN's out-of-sample
# performance in the 2010 Flash Crash was overstated, and that the measure mostly proxies
# trading intensity and volatility rather than the probability of informed trading
# specifically. This module presents VPIN as a **flow-toxicity proxy**, not as an
# informed-trading probability, and always compares it against a noise-floor baseline from
# balanced synthetic data before drawing conclusions.

# %% [markdown]
# ### Perpetual funding rate as a complementary signal
#
# **VPIN high and funding strongly positive together suggest sustained informed long
# positioning, not just short-term tape noise.**
#
# In crypto, BTC trades both as a spot asset and as a perpetual futures contract. The
# perpetual's **funding rate** is paid every 8 hours between longs and shorts to keep the
# perpetual price near the spot price. When takers buy aggressively (high positive OFI and
# CVD), long demand exceeds supply and funding turns positive: longs pay shorts. The
# funding rate is therefore a crypto-native signal that compresses sustained taker-buy
# pressure across the perpetual market into one number, connecting sections 3.3 (OFI) and
# 3.4 (CVD) to an economically meaningful risk premium. Monitoring funding alongside VPIN
# builds a cross-product toxic-flow picture. Fetching Binance futures funding history uses
# the `/fapi/v1/fundingRate` endpoint (no key needed); it is a natural extension exercise.
#
# ### Synthetic first: balanced vs one-sided flow

# %%
def vpin_proxy(tr: pd.DataFrame, n_buckets: int = 20) -> tuple[float, pd.Series]:
    q, side = tr["qty"].values, tr["taker_side"].values
    target  = q.sum() / n_buckets
    imbalances = []
    cum = buy = sell = 0.0
    for qi, si in zip(q, side):
        if si == 1: buy  += qi
        else:       sell += qi
        cum += qi
        if cum >= target:
            tot = buy + sell
            if tot > 0:
                imbalances.append(abs(buy - sell) / tot)
            cum = buy = sell = 0.0
    s = pd.Series(imbalances, name="bucket_imbalance")
    return (float(s.mean()) if len(s) else np.nan), s

def make_synth_tape(p_buy: float, n: int = 2000, seed: int = 11) -> pd.DataFrame:
    """SYNTHETIC tape with a known fraction of taker buys."""
    r = np.random.default_rng(seed)
    return pd.DataFrame({
        "qty":        r.lognormal(0.0, 1.0, n),
        "taker_side": r.choice([1, -1], size=n, p=[p_buy, 1 - p_buy]),
    })

v_balanced, b_balanced = vpin_proxy(make_synth_tape(0.50), n_buckets=20)
v_toxic,    b_toxic    = vpin_proxy(make_synth_tape(0.90), n_buckets=20)
print(f"Synthetic balanced tape (50% buys) : VPIN proxy = {v_balanced:.3f}")
print(f"Synthetic one-sided tape (90% buys): VPIN proxy = {v_toxic:.3f}")
print(f"(Random-flow noise floor at this bucket size: ~{v_balanced:.2f})")

fig, ax = plt.subplots()
ax.plot(range(1, len(b_balanced) + 1), b_balanced, marker="o",
        color=PALETTE["teal"], linewidth=1.2,
        label=f"balanced flow (mean {v_balanced:.2f})")
ax.plot(range(1, len(b_toxic) + 1), b_toxic, marker="o",
        color=PALETTE["red"], linewidth=1.2,
        label=f"one-sided flow (mean {v_toxic:.2f})")
titled(ax, "VPIN proxy on two synthetic tapes (illustrative only)",
       "Balanced flow sits above zero by chance; one-sided flow saturates near its theoretical value.")
ax.set_xlabel("Volume bucket"); ax.set_ylabel("|buy - sell| / total"); ax.set_ylim(0, 1)
ax.legend()
save(fig, "03_vpin_synth.png"); plt.show()

# %% [markdown]
# The balanced tape (blue-green) sits around its noise-floor value -- a fair coin still
# produces some imbalance by chance within a finite bucket. The one-sided tape (red)
# saturates near 0.8, close to the theoretical |0.9 - 0.1| = 0.8. The gap between them is
# what matters: never read a VPIN value against zero. The noise floor is the benchmark.

# %%
vpin_live, vpin_buckets = vpin_proxy(trades, n_buckets=20)
print(f"\nReal tape VPIN proxy: {vpin_live:.3f}")
print(f"  Noise floor reference (balanced flow): ~{v_balanced:.2f}")
print(f"  Toxic flow reference  (90% one-sided): ~{v_toxic:.2f}")
if not np.isnan(vpin_live):
    frac_raw = (vpin_live - v_balanced) / (v_toxic - v_balanced)
    # Clamp to [0, 1]: values outside this range arise when live VPIN falls
    # below the noise-floor reference (frac < 0) or briefly exceeds the
    # one-sided reference (frac > 1) due to small-sample variance.
    frac = float(np.clip(frac_raw, 0.0, 1.0))
    if frac_raw != frac:
        print(f"  (Raw position = {frac_raw:.3f} clamped to [{0:.0f}, {1:.0f}])")
    print(f"  Position in range:  {frac:.2f} "
          f"(0 = noise floor, 1 = fully one-sided)")

fig, ax = plt.subplots()
ax.plot(range(1, len(vpin_buckets) + 1), vpin_buckets, marker="o",
        color=PALETTE["amber"], linewidth=1.3)
ax.axhline(vpin_live, color=PALETTE["red"], linestyle="--", linewidth=1,
           label=f"mean = {vpin_live:.3f}")
ax.axhline(v_balanced, color=PALETTE["grey"], linestyle=":", linewidth=1,
           label=f"noise floor ~ {v_balanced:.2f}")
titled(ax, f"{SYMBOL} VPIN proxy ({trade_src})",
       "Each point is one equal-volume bucket. Higher = more one-sided flow. Compare against noise floor.")
ax.set_xlabel("Volume bucket"); ax.set_ylabel("|buy - sell| / total"); ax.set_ylim(0, 1)
ax.legend()
save(fig, "03_vpin.png"); plt.show()

# %% [markdown]
# > **What to look for.** Calibrate against the noise floor, not against zero. Readings
# > near the noise floor are ordinary two-sided traffic. Sustained readings several
# > times the noise floor, especially while depth is thinning and spreads are widening,
# > are the full toxic-flow picture assembling itself from multiple independent signals.
# >
# > **Key takeaway.** VPIN is a flow-toxicity *proxy*, not an informed-trading
# > probability. Its value is the comparison over time against its own history: extreme
# > *percentiles* of VPIN, not any absolute level, are what preceded trouble in the
# > original Flash Crash study.

# %% [markdown]
# ### Realised spread and adverse selection decomposition
#
# Quoting a 2 bps spread earns 2 bps when the next trade is uninformed; it costs money when
# the next trade comes from someone who knows more. We make the link between VPIN
# (toxicity) and maker P&L concrete by splitting the quoted spread into two parts:
#
# $$s_{\text{quoted}} = s_{\text{realised}} + s_{\text{adverse}}$$
#
# The **realised spread** is what the maker *keeps* after price impact:
#
# $$s_{\text{realised}} = 2 \cdot |p_{\text{fill}} - m_{t+N}|$$
#
# where $p_{\text{fill}}$ is the trade price, $m_{t+N}$ is the mid-price $N$ bars later
# (here $N = 5$ bars), and the factor of 2 converts a one-sided spread to a round-trip. The
# **adverse selection component** is the difference:
#
# $$s_{\text{adverse}} = s_{\text{quoted}} - s_{\text{realised}}$$
#
# A large $s_{\text{adverse}}$ means adverse price movement after the fill consumed most of
# the quoted spread: the maker provided liquidity to informed flow and lost. When
# $s_{\text{realised}}$ is close to $s_{\text{quoted}}$, the maker captured most of the
# spread. This is the economic motivation for VPIN: when VPIN is high, adverse selection is
# high and realised spread collapses toward zero or turns negative.

# %%
# Compute realised spread from the tape using a 5-bar forward mid lag.
# We use the traded price as a proxy for fill price, and the mid derived from
# a 5-bar forward shift of the 1-minute price series as the future mid.
if len(ofi_raw) >= 10:
    _px_1m = trades.resample("1min")["price"].last().dropna()
    _mid_shift = _px_1m.shift(-5)   # approximate future mid (5 bars forward)
    _rs_df = pd.DataFrame({"fill_px": _px_1m, "future_mid": _mid_shift,
                            "taker_side": trades.resample("1min")["taker_side"].mean()}).dropna()

    _rs_df["quoted_half_spread"] = spread_bps / 2   # constant snapshot spread (bps)
    _rs_df["realised_half"] = (
        _rs_df["taker_side"] * (_rs_df["fill_px"] - _rs_df["future_mid"])
        / _rs_df["fill_px"] * 1e4
    )
    _rs_df["adverse_sel"] = _rs_df["quoted_half_spread"] - _rs_df["realised_half"]

    rs_mean  = _rs_df["realised_half"].mean()
    adv_mean = _rs_df["adverse_sel"].mean()
    print(f"Mean realised half-spread : {rs_mean:.3f} bps")
    print(f"Mean adverse selection    : {adv_mean:.3f} bps")
    print(f"Quoted half-spread        : {spread_bps/2:.4f} bps  (snapshot at REST call time)")
    # The percentage is meaningful only when the quoted spread is comparable to the
    # realised spread; when the snapshot spread is sub-bps (< 0.1 bps) the ratio
    # is not informative because the two are measured at very different time scales.
    if spread_bps / 2 >= 0.1:
        print(f"Maker kept {rs_mean / (spread_bps/2) * 100:.0f}% of the quoted half-spread on average.")
    else:
        print("  (Quoted spread is sub-bps -- percentage-kept metric is not meaningful here; "
              "compare realised and adverse selection values in bps directly.)")
    print("(Positive adverse selection means the price moved against the maker after the fill.)")
else:
    print("Insufficient bars for realised spread decomposition.")

# %% [markdown]
# ---
# ## 3.7 Pressure dynamics and Markov state transitions
#
# **Pressure is OFI made spatial: how is net taker flow distributed across depth bands?**
# At the best quotes, a small price move has little to push through; at 50 bps out, a large
# order starts to show up. How net pressure is distributed across these levels, and how it
# transitions between states, gives a picture of momentum structure.
#
# This section:
# 1. Computes net taker pressure at multiple depth levels, binning trades into price
#    buckets relative to the mid.
# 2. Classifies each minute's pressure state as one of {strongly buying, mildly buying,
#    balanced, mildly selling, strongly selling}, using quintile thresholds.
# 3. Estimates a Markov transition matrix over those states.
# 4. Reads off persistence (the probability of staying in the same state), implied state
#    durations, and lead-lag cross-correlations across depth levels.
#
# Pressure at different depth bands works like wind at different altitudes: the near-touch
# reading and the 50-bps reading can agree or diverge, and divergence signals a developing
# front.

# %%
# Classify each trade as near-touch (within 20 bps) or far (20-100 bps) by
# how close its executed price is to the mid at the time of the trade.
# Because we have only the trade price (not the book at each trade), we use
# price distance from the rolling mid as a proxy for which side of the depth
# bands it belongs to.
#
# **Caveat on the rolling-mid proxy.** Accurate depth-band classification requires a
# contemporaneous mid -- the book snapshot at each trade's exact timestamp. That data is
# available from L2 tick feeds or from `data.binance.vision` book-depth dumps, but not
# from the aggTrades endpoint alone. The 20-bar rolling price mean used here is a lagged,
# smoothed quantity that can lag by minutes in trending conditions, systematically
# misclassifying trades as "near-touch" that were actually mid-book or vice versa.
# Treat the depth-band decomposition as an approximation; in fast-moving markets it will
# be noticeably inaccurate. The Markov matrix below is directionally informative but
# should not be relied on for precise transition probabilities without L2 data.

# Rolling mid from last traded price as a rough proxy for mid-at-trade-time
trades["rolling_mid"] = trades["price"].rolling(20, min_periods=1).mean()
trades["dist_bps"]    = (trades["price"] - trades["rolling_mid"]).abs() / trades["rolling_mid"] * 1e4

PRESSURE_BANDS = [(0, 10), (10, 30), (30, 100)]
PBAND_LABELS   = ["0-10 bps", "10-30 bps", "30-100 bps"]

pressure_rows = {}
for (lo, hi), label in zip(PRESSURE_BANDS, PBAND_LABELS):
    mask = (trades["dist_bps"] >= lo) & (trades["dist_bps"] < hi)
    sub  = trades[mask]
    if len(sub) == 0:
        pressure_rows[label] = pd.Series(0.0, index=ofi_raw.index)
        continue
    pr_series = sub.resample("1min")["signed_qty"].sum().reindex(ofi_raw.index).fillna(0)
    pressure_rows[label] = pr_series

pressure_df = pd.DataFrame(pressure_rows)

# Normalise each column to z-scores for comparability
for col in pressure_df.columns:
    s, m = pressure_df[col].std(), pressure_df[col].mean()
    if s > 0:
        pressure_df[col] = (pressure_df[col] - m) / s
    else:
        pressure_df[col] = 0.0

print("Pressure by depth band (z-scored, 1-min bars):")
print(pressure_df.describe().round(3))

# %%
if len(pressure_df) >= 5:
    fig, axes = plt.subplots(len(PBAND_LABELS), 1, figsize=(11, 6),
                             sharex=True, layout="constrained")
    for ax, col, color in zip(axes, PBAND_LABELS,
                               [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"]]):
        vals = pressure_df[col].values
        bar_cols = [color if v >= 0 else PALETTE["red"] for v in vals]
        ax.bar(pressure_df.index, vals, color=bar_cols, alpha=0.7, width=0.0007)
        ax.axhline(0, color=PALETTE["grey"], linewidth=0.8)
        panel(ax, f"Net taker pressure at {col} (z-scored)")
        ax.set_ylabel("z-score")
    gtitle(fig, f"{SYMBOL} pressure dynamics across depth bands")
    save(fig, "03_pressure_bands.png"); plt.show()

# %% [markdown]
# ### Markov state transition matrix
#
# One bar's pressure tells you where the market is. The transition matrix tells you where
# it tends to go next, and how quickly it escapes each state.
#
# We discretise the near-touch pressure series into five states by z-score threshold:
# strongly selling ($z < -1$), mildly selling ($-1 \le z < -0.25$), balanced
# ($-0.25 \le z < 0.25$), mildly buying ($0.25 \le z < 1$), and strongly buying
# ($z \ge 1$). The Markov transition matrix $T_{ij}$ gives the empirical probability of
# moving from state $i$ to state $j$ in one 1-minute bar:
#
# $$T_{ij} = \Pr(\text{state}_{t+1} = j \mid \text{state}_t = i)$$
#
# Each row sums to 1. The diagonal entry $T_{ii}$ is the **persistence** of state $i$:
#
# $$\text{persistence}_i = T_{ii}$$
#
# The **implied average duration** in state $i$ (assuming a geometric holding time) is:
#
# $$d_i = \frac{1}{1 - T_{ii}}$$
#
# in 1-minute bars. A state with $T_{ii} = 0.8$ persists for an average of 5 bars (5
# minutes in this aggregation).
#
# The diagram below shows the five states with typical escape arrows. It is illustrative of
# the concept; the exact probabilities come from the data that follows.

# %%
# --- SYNTHETIC: state-transition diagram (illustrative, concept only) ---------
# Draw a visual diagram of the five states with arrows, using matplotlib patches.
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe

_fig_std, _ax_std = plt.subplots(figsize=(11, 4))
_ax_std.set_xlim(0, 10); _ax_std.set_ylim(-0.5, 2.5)
_ax_std.axis("off")

_state_x = [1.0, 3.0, 5.0, 7.0, 9.0]
_state_labels = ["Strong\nSell", "Mild\nSell", "Balanced", "Mild\nBuy", "Strong\nBuy"]
_state_cols   = [PALETTE["red"], "#e07070", PALETTE["grey"], "#70b870", PALETTE["green"]]

for _xi, _lbl, _col in zip(_state_x, _state_labels, _state_cols):
    _circ = plt.Circle((_xi, 1.0), 0.55, color=_col, alpha=0.85, zorder=3)
    _ax_std.add_patch(_circ)
    _ax_std.text(_xi, 1.0, _lbl, ha="center", va="center", fontsize=8.5,
                 color="white", fontweight="bold", zorder=4)

# Adjacent-state transitions (typical: can stay or move one step)
_arrows = [
    (1.0, 3.0, "stay\nor→"),
    (3.0, 5.0, "stay\nor→"),
    (5.0, 7.0, "stay\nor→"),
    (7.0, 9.0, "stay\nor→"),
    (3.0, 1.0, "←"),
    (5.0, 3.0, "←"),
    (7.0, 5.0, "←"),
    (9.0, 7.0, "←"),
]
for _x0, _x1, _lbl in _arrows:
    _dy = 0.12 if _x1 > _x0 else -0.12
    _ax_std.annotate("", xy=(_x1 - 0.55 * np.sign(_x1 - _x0), 1.0 + _dy),
                     xytext=(_x0 + 0.55 * np.sign(_x1 - _x0), 1.0 + _dy),
                     arrowprops=dict(arrowstyle="->", color=PALETTE["ink"], lw=1.2))

_ax_std.text(5.0, 2.2, "Five pressure states -- transition diagram (concept only)",
             ha="center", va="center", fontsize=11, fontweight="bold", color=PALETTE["ink"])
_ax_std.text(5.0, -0.2,
             "Arrows show typical adjacent-state transitions. "
             "Heatmap below shows actual empirical probabilities.",
             ha="center", va="center", fontsize=9, color=PALETTE["grey"])
save(_fig_std, "03_markov_states_diagram.png"); plt.show()

# %%
near_col = PBAND_LABELS[0]
pnear = pressure_df[near_col].values
thresholds = [-1.0, -0.25, 0.25, 1.0]
STATE_LABELS = ["Strong sell", "Mild sell", "Balanced", "Mild buy", "Strong buy"]

def classify_state(x: float) -> int:
    if x <= thresholds[0]: return 0
    if x <= thresholds[1]: return 1
    if x <= thresholds[2]: return 2
    if x <= thresholds[3]: return 3
    return 4

states = np.array([classify_state(v) for v in pnear])
N_STATES = 5
T_counts = np.zeros((N_STATES, N_STATES), dtype=int)
for i in range(len(states) - 1):
    T_counts[states[i], states[i + 1]] += 1

T_matrix = T_counts.astype(float)
row_sums  = T_matrix.sum(axis=1, keepdims=True)
row_sums[row_sums == 0] = 1   # avoid divide-by-zero for unvisited states
T_matrix /= row_sums

state_dist = np.bincount(states, minlength=N_STATES) / len(states)
print("Markov transition matrix (rows = from state, cols = to state):")
print(pd.DataFrame(T_matrix, index=STATE_LABELS, columns=STATE_LABELS).round(3).to_string())
print(f"\nStationary distribution: {dict(zip(STATE_LABELS, state_dist.round(3)))}")

# Persistence = diagonal, implied duration = 1/(1-p_ii)
persistence   = np.diag(T_matrix)
implied_dur   = np.where(persistence < 1, 1 / (1 - persistence), np.inf)
print("\nPersistence (stay probability) and implied average duration (1-min bars):")
for lbl, p, d in zip(STATE_LABELS, persistence, implied_dur):
    print(f"  {lbl:12s}: persist {p:.3f}, avg duration {d:.1f} bars")

# %%
fig, ax = plt.subplots(figsize=(8, 5.5))
im = ax.imshow(T_matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(N_STATES)); ax.set_yticks(range(N_STATES))
ax.set_xticklabels(STATE_LABELS, rotation=25, ha="right", fontsize=9)
ax.set_yticklabels(STATE_LABELS, fontsize=9)
for i in range(N_STATES):
    for j in range(N_STATES):
        ax.text(j, i, f"{T_matrix[i, j]:.2f}", ha="center", va="center",
                fontsize=8, color="white" if T_matrix[i, j] > 0.5 else PALETTE["ink"])
plt.colorbar(im, ax=ax, label="Transition probability")
titled(ax, f"{SYMBOL} pressure Markov transition matrix ({len(states)} observations)",
       "Diagonal = persistence. Off-diagonal rows show where pressure tends to go next.")
save(fig, "03_markov_transition.png"); plt.show()

# %% [markdown]
# **The diagonal is the one number to watch.** A diagonal value of 0.6 means 60% of bars in
# "Strong Buy" are followed by another "Strong Buy" minute -- meaningful momentum for a
# 1-minute trader. The implied duration $d_i = 1/(1-T_{ii})$ converts this to expected
# minutes-in-state: $T_{ii}=0.6$ gives $d=2.5$ min; $T_{ii}=0.8$ gives $d=5$ min.
#
# Off the diagonal, check whether "Strong Buy" tends to escape to "Mild Buy" (gradual
# mean-reversion) or jump straight to "Mild Sell" (sharp reversal). The pattern of escape
# probabilities reveals whether pressure fades gradually or reverses abruptly.
#
# The stationary distribution shows how much time the market spends in each state over the
# session: if "Balanced" accounts for only 20% of bars, the market has been directional,
# not two-sided.
#
# > **What to look for.** High diagonal values (above ~0.5) mean persistent pressure
# > states: a bullish minute tends to be followed by another bullish minute. Low diagonal
# > values mean rapid oscillation between states, typical of balanced, well-two-sided flow.
# > Asymmetric off-diagonal patterns (strong buys escaping preferentially to mild buys
# > rather than to balanced) reveal momentum structure in the pressure series.
# >
# > **Key takeaway.** The Markov matrix turns a series of pressure readings into a
# > structured picture of how pressure *evolves*. The persistence diagonal is the one
# > number to watch; everything else in the matrix is context.

# %% [markdown]
# ---
# ## 3.8 The multi-horizon problem
#
# **The right measurement window depends on the decision you are making.** A scalper cares
# about the order book in the next 30 seconds; a swing trader cares about it over the next
# hour or day. These are not the same thing: a book that is stable at the 1-minute level
# can be volatile at the 1-hour level, and a signal that is informative at one horizon can
# be noise at another.
#
# From the aggTrades endpoint, the best we can do within a single capture session is
# compare the taker-flow imbalance (TFI) at 1-minute and 5-minute aggregations, to see
# whether the short and long horizons agree or conflict. True multi-horizon microstructure
# analysis -- comparing spread, depth and OFI at 1-second, 1-minute and 5-minute
# aggregations on the *same* intra-session data -- requires a real-time L2 feed or a
# historical tick database.
#
# ### Part A: Within-session horizon comparison (1-min vs 5-min TFI)

# %%
# Within-session horizon comparison: 1-min vs 5-min taker-flow imbalance
# Build 5-minute TFI by resampling the same trades to 5-min bars.
ofi_5m = trades.resample("5min").agg(
    buy_vol =("buy_qty",  "sum"),
    sell_vol=("sell_qty", "sum"),
    price   =("price",    "last"),
).dropna(subset=["price"])
ofi_5m["total_vol"] = ofi_5m["buy_vol"] + ofi_5m["sell_vol"]
ofi_5m["tfi_5m"] = ((ofi_5m["buy_vol"] - ofi_5m["sell_vol"])
                    / ofi_5m["total_vol"].replace(0, np.nan)).fillna(0)

if len(ofi_raw) >= 3 and len(ofi_5m) >= 2:
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), layout="constrained")

    axes[0].plot(ofi_raw.index, ofi_raw["price"], color=PALETTE["ink"], linewidth=0.9)
    panel(axes[0], "Traded price")
    axes[0].set_ylabel("Price (USDT)")

    c1m = [PALETTE["green"] if v >= 0 else PALETTE["red"] for v in ofi_raw["ofi"]]
    axes[1].bar(ofi_raw.index, ofi_raw["ofi"], width=0.0006, color=c1m, alpha=0.85)
    axes[1].axhline(0, color=PALETTE["grey"], linewidth=1)
    panel(axes[1], "1-min taker-flow imbalance (TFI)")
    axes[1].set_ylabel("TFI"); axes[1].set_ylim(-1.05, 1.05)

    c5m = [PALETTE["teal"] if v >= 0 else PALETTE["amber"] for v in ofi_5m["tfi_5m"]]
    axes[2].bar(ofi_5m.index, ofi_5m["tfi_5m"], width=0.003, color=c5m, alpha=0.85)
    axes[2].axhline(0, color=PALETTE["grey"], linewidth=1)
    panel(axes[2], "5-min taker-flow imbalance (same session, resampled)")
    axes[2].set_ylabel("TFI 5m"); axes[2].set_ylim(-1.05, 1.05)

    gtitle(fig, f"{SYMBOL} multi-horizon TFI: 1-min vs 5-min ({trade_src})")
    save(fig, "03_multi_horizon_tfi.png"); plt.show()

    # Horizon agreement: correlation of 5-min TFI with 1-min TFI resampled to same bars
    tfi_1m_resamp = ofi_raw["ofi"].resample("5min").mean().dropna()
    _common = tfi_1m_resamp.index.intersection(ofi_5m.index)
    if len(_common) >= 4:
        corr_horizons = tfi_1m_resamp[_common].corr(ofi_5m.loc[_common, "tfi_5m"])
        print(f"1-min vs 5-min TFI correlation: {corr_horizons:.3f}")
        print(f"  >0.7 = horizons agree (persistent directional pressure)")
        print(f"  <0.4 = horizons conflict (scalp vs swing picture differs)")
else:
    print("Insufficient bars for horizon comparison chart.")

# %% [markdown]
# **When the two horizons agree, the pressure is real; when they conflict, the short signal
# is probably noise.** When 1-minute and 5-minute TFI agree (correlation above ~0.7), a
# directional pressure reading is sustained across horizons and more likely to be
# meaningful. When they conflict -- 1-minute spikes that are absent in the 5-minute bars --
# the short-horizon signal is probably noise from a single large trade or an algorithmic
# burst that did not reflect sustained positioning. This within-session horizon diagnostic
# is the minimum bar for "is my microstructure signal real or artefactual?"
#
# ### Part B: Daily-klines market-regime context
#
# > **Note.** The daily-klines section provides **market-regime context**: whether the
# > current session is occurring in a high- or low-volatility regime. This is useful for
# > interpreting microstructure signals, but is not itself a microstructure measurement.
# > The H-L spread from daily bars is a daily-range measure, not a bid-ask spread.

# %%
# Load or build daily klines for the last 180 days
try:
    klines = get_klines(SYMBOL, interval="1d", start="2024-01-01", use_cache=True)
    klines_src = "Binance klines (cached)"
except Exception as exc:
    print(f"Klines fetch failed ({exc}). Building synthetic stand-in.")
    klines_src = "synthetic stand-in"
    n_k = 180
    rng_k = np.random.default_rng(55)
    px_k  = 50000 + np.cumsum(rng_k.normal(0, 500, n_k))
    px_k  = np.maximum(px_k, 10000)
    klines = pd.DataFrame({
        "open":   px_k * (1 + rng_k.normal(0, 0.003, n_k)),
        "high":   px_k * (1 + np.abs(rng_k.normal(0, 0.008, n_k))),
        "low":    px_k * (1 - np.abs(rng_k.normal(0, 0.008, n_k))),
        "close":  px_k,
        "volume": np.abs(rng_k.lognormal(10, 0.5, n_k)),
    }, index=pd.date_range("2024-01-01", periods=n_k, freq="D", tz="UTC"))

klines["log_ret"]  = np.log(klines["close"]).diff()
klines["hl_spread_bps"] = (klines["high"] - klines["low"]) / ((klines["high"] + klines["low"]) / 2) * 1e4

HORIZONS = [7, 30, 90]
for h in HORIZONS:
    klines[f"rv_{h}d"]    = klines["log_ret"].rolling(h).std() * np.sqrt(365) * 100
    klines[f"spread_{h}d"] = klines["hl_spread_bps"].rolling(h).mean()

klines_valid = klines.dropna(subset=[f"rv_{h}d" for h in HORIZONS]).copy()
print(f"Klines source: {klines_src}")
print(f"Rows available for multi-horizon analysis: {len(klines_valid)}")

# %%
if len(klines_valid) >= 5:
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")

    for h, col in zip(HORIZONS, [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"]]):
        axes[0].plot(klines_valid.index, klines_valid[f"rv_{h}d"],
                     label=f"{h}d rolling RV", color=col, linewidth=1.2)
    panel(axes[0], "Market-regime context: rolling realised vol (annualised %) -- NOT microstructure")
    axes[0].set_ylabel("RV (%)")
    axes[0].legend(fontsize=9)

    for h, col in zip(HORIZONS, [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"]]):
        axes[1].plot(klines_valid.index, klines_valid[f"spread_{h}d"],
                     label=f"{h}d rolling H-L range proxy", color=col, linewidth=1.2)
    panel(axes[1], "Market-regime context: H-L daily range proxy (bps) -- not a bid-ask spread")
    axes[1].set_ylabel("H-L range proxy (bps)")
    axes[1].legend(fontsize=9)

    gtitle(fig, f"{SYMBOL} daily-klines regime context ({klines_src}) -- market background, not tick microstructure")
    save(fig, "03_multi_horizon.png"); plt.show()

    # Coefficient of variation per horizon
    print("\nCoefficient of variation of realised volatility per horizon:")
    for h in HORIZONS:
        s = klines_valid[f"rv_{h}d"]
        cv_h = s.std() / s.mean() if s.mean() > 0 else np.nan
        print(f"  {h:2d}-day RV: mean {s.mean():.1f}%, std {s.std():.1f}%, CV {cv_h:.2f}")

    # Cross-horizon correlations
    print("\nCross-horizon correlations of realised volatility:")
    cols_rv = [f"rv_{h}d" for h in HORIZONS]
    print(klines_valid[cols_rv].corr().round(3).to_string())

# %% [markdown]
# > **What to look for.** High CV (above ~0.4) on a given horizon means that metric is
# > volatile and regime-dependent: it is not a stable baseline you can quote without a
# > timestamp. Cross-horizon correlation above ~0.8 means the horizons are telling the
# > same story (one typical in trending vol regimes); below ~0.5 means different time
# > scales are in different states, which is the condition where horizon selection
# > matters most.
# >
# > **Key takeaway.** There is no "correct" window for microstructure metrics. For intra-
# > session book analysis, the 1-min vs 5-min TFI correlation is the practical horizon
# > check; for regime context, 7-day and 30-day realised volatility frames the session.
# > Always state the horizon alongside the number, and always check whether the short-
# > horizon signal is consistent with the long-horizon context before acting.

# %% [markdown]
# ---
# ## 3.9 Stress indicators, KDE support/resistance and the composite liquidity score
#
# Three tools, built in turn. A spread z-score against 90-day history flags stress regimes.
# A volume-weighted KDE identifies structural levels. A transparent three-component score
# compresses the book into one dial.
#
# ### 3.9.1 Liquidity stress indicators
#
# A stress regime is one where the book behaves abnormally relative to its own recent
# history: spreads are wide, depth is thin, and impact is elevated. We build a simple
# stress indicator from the rolling z-score of the H-L spread proxy.
#
# The 90-day window is the "normal" baseline. A z-score above 2 is elevated stress; above 3
# is extreme.

# %%
if len(klines) >= 30:
    STRESS_WINDOW = min(90, len(klines) - 5)
    klines["spread_z"] = (
        (klines["hl_spread_bps"] - klines["hl_spread_bps"].rolling(STRESS_WINDOW).mean())
        / klines["hl_spread_bps"].rolling(STRESS_WINDOW).std()
    )

    def stress_level(z: float) -> str:
        if np.isnan(z):  return "n/a"
        if z > 3.0:      return "EXTREME"
        if z > 2.0:      return "ELEVATED"
        if z > 1.0:      return "WATCH"
        return "normal"

    klines["stress"] = klines["spread_z"].apply(stress_level)
    stress_valid = klines.dropna(subset=["spread_z"])

    print(f"Spread stress z-score (last 5 days):")
    print(stress_valid[["hl_spread_bps", "spread_z", "stress"]].tail(5).round(3).to_string())

    if len(stress_valid) >= 5:
        fig, ax = plt.subplots()
        ax.plot(stress_valid.index, stress_valid["spread_z"],
                color=PALETTE["blue"], linewidth=1.2)
        ax.axhline(0, color=PALETTE["grey"], linewidth=0.8)
        ax.axhline(2.0, color=PALETTE["amber"], linestyle="--", linewidth=1,
                   label="elevated stress (z=2)")
        ax.axhline(3.0, color=PALETTE["red"], linestyle="--", linewidth=1,
                   label="extreme stress (z=3)")
        ax.fill_between(stress_valid.index, stress_valid["spread_z"], 0,
                        where=stress_valid["spread_z"] > 2,
                        color=PALETTE["amber"], alpha=0.25, label="elevated zone")
        ax.fill_between(stress_valid.index, stress_valid["spread_z"], 0,
                        where=stress_valid["spread_z"] > 3,
                        color=PALETTE["red"], alpha=0.3, label="extreme zone")
        titled(ax, f"{SYMBOL} liquidity stress indicator (spread z-score vs {STRESS_WINDOW}-day normal)",
               "Above 2σ = elevated; above 3σ = extreme. Calibrated against the instrument's own history.")
        ax.set_xlabel("Date"); ax.set_ylabel("Spread z-score")
        ax.legend(fontsize=9)
        save(fig, "03_stress_indicator.png"); plt.show()

# %% [markdown]
# **A z-score above 2 means today's intra-day range is more than 2 standard deviations
# above the 90-day normal.** The market is swinging more within the day than usual -- a
# signal that the bid-ask spread is likely wider than normal, depth at the touch is
# thinner, and the cost of crossing the spread has risen. Stress periods cluster: once the
# z-score enters the ELEVATED zone it typically stays there for several days, because
# volatility is persistent.
#
# The stress indicator does not predict reversals. It scales position sizing and execution:
# in elevated stress, halve the order size relative to depth, or accept wider slippage
# estimates.

# %% [markdown]
# ### 3.9.2 KDE-based support and resistance
#
# Where has the market repeatedly found two-sided interest? Price levels where buyers and
# sellers have historically met tend to attract resting depth again. KDE (kernel density
# estimation, a smooth histogram) makes this precise.
#
# **Volume-weighted KDE turns price history into a density map of where the market has
# wanted to transact.** High-density regions are where large two-sided interest existed;
# peaks in the density are natural support (below) and resistance (above) levels. Unlike
# subjective chart drawing, this is reproducible and model-based.
#
# We use a Gaussian KDE over log-prices, weighted by volume, with a bandwidth tuned to
# recent volatility. The peaks of the KDE are the structural levels.

# %%
if len(klines) >= 30:
    LOOKBACK = min(120, len(klines))
    recent = klines.tail(LOOKBACK).copy()
    recent = recent[recent["close"] > 0].dropna(subset=["close", "volume"])

    log_prices = np.log(recent["close"].values)
    volumes    = recent["volume"].values
    volumes    = volumes / volumes.sum()           # normalise to weights

    # Bandwidth: Scott's rule scaled by recent vol
    daily_vol = recent["log_ret"].std()
    bw = max(daily_vol * 0.5, 0.001)

    from scipy.stats import gaussian_kde
    kde = gaussian_kde(log_prices, bw_method=bw, weights=volumes)

    px_range = np.linspace(log_prices.min() - 2 * bw,
                           log_prices.max() + 2 * bw, 500)
    kde_vals  = kde(px_range)

    # Extract peaks (local maxima with prominence filter)
    peaks, props = find_peaks(kde_vals,
                              prominence=kde_vals.max() * 0.05,
                              distance=15)
    peak_prices = np.exp(px_range[peaks])

    print(f"KDE support/resistance levels (last {LOOKBACK} days):")
    for i, (pp, ki) in enumerate(zip(peak_prices, peaks)):
        below_mid = "support    " if pp < mid else "resistance "
        print(f"  Level {i+1}: ${pp:,.0f}  ({below_mid}, KDE density {kde_vals[ki]:.6f})")

    fig, ax = plt.subplots()
    ax.fill_between(np.exp(px_range), kde_vals, alpha=0.25, color=PALETTE["blue"])
    ax.plot(np.exp(px_range), kde_vals, color=PALETTE["blue"], linewidth=1.5)
    ax.scatter(peak_prices, kde_vals[peaks], zorder=5,
               color=PALETTE["red"], s=60, label="structural levels")
    for pp in peak_prices:
        ax.axvline(pp, color=PALETTE["amber"], linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axvline(mid, color=PALETTE["grey"], linestyle="-", linewidth=1.2,
               label=f"current mid {mid:,.0f}")
    titled(ax, f"{SYMBOL} volume-weighted KDE support/resistance (last {LOOKBACK} days)",
           "Peaks in the density are natural support/resistance levels. Vol-weighted Gaussian KDE.")
    ax.set_xlabel("Price (USDT)"); ax.set_ylabel("KDE density")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend(fontsize=9)
    save(fig, "03_kde_levels.png"); plt.show()

# %% [markdown]
# **The peaks of the density are the price regions where cumulative traded volume has been
# highest over the lookback window.** In order-book terms these are the levels where the
# market found consistent two-sided interest: buyers and sellers met there repeatedly, so
# resting depth tends to cluster at and around these prices. A peak below the current mid
# is a support level -- a price at which buyers have historically absorbed selling and
# which may again attract resting bids. A peak above the current mid is a resistance level.
#
# The KDE approach is reproducible and parameter-sensitive only through bandwidth, so it is
# strictly more objective than hand-drawn levels. Its limitation: the density is
# backward-looking. If the market has moved into a new regime (say after a large macro
# event), last quarter's peaks may no longer be structurally relevant, and a shorter
# lookback window is warranted.

# %% [markdown]
# ### 3.9.3 Composite liquidity score
#
# **A single composite score compresses the three facets of a healthy book into one dial.**
# The design principle: state the ingredients, state the weights, justify the anchors. A
# score nobody can decompose is useless for debugging when conditions change.
#
# **Three ingredients:**
# 1. **Spread component** (tight = good): 1 bp scores 100, 20 bps scores 0.
# 2. **Depth component** (deep = good): depth within 50 bps; \$50m scores 100, \$1m scores
#    0, on a log scale.
# 3. **Balance component** (balanced = good): |imbalance| at 50 bps; zero scores 100, 0.25
#    scores 50, 0.5 and above scores 0.
#
# The weights (equal thirds) and the anchors (deliberately round numbers, not fitted to
# anything) are stated here. A real trading desk would recalibrate them on its own
# universe; the purpose here is to *show the shape* of a composite, not to be
# authoritative.

# %%
def clip01(x): return float(np.clip(x, 0.0, 1.0))

imbalance_50 = float(depth_tbl.loc[depth_tbl["bps"] == 50, "imbalance"].iloc[0])
depth_50_local = float(depth_tbl.loc[depth_tbl["bps"] == 50, "total_usd"].iloc[0])

# Spread component
spread_score  = clip01((20 - spread_bps)  / (20 - 1)) * 100

# Depth component (log scale between $1m and $50m)
depth_score   = clip01(
    (np.log10(max(depth_50_local, 1)) - np.log10(1e6))
    / (np.log10(5e7) - np.log10(1e6))
) * 100

# Balance component
balance_score = clip01(1 - abs(imbalance_50) / 0.5) * 100

composite = np.mean([spread_score, depth_score, balance_score])

score_dict = {
    "Spread score (tighter = better)":    round(spread_score, 1),
    "Depth score (deeper = better)":      round(depth_score, 1),
    "Balance score (balanced = better)":  round(balance_score, 1),
    "COMPOSITE (equal-weight average)":   round(composite, 1),
}
for k, v in score_dict.items():
    print(f"  {k:<40s}: {v}")

fig, ax = plt.subplots(figsize=(10, 3.5))
parts = ["Spread", "Depth", "Balance", "Composite"]
vals  = [spread_score, depth_score, balance_score, composite]
cols  = [PALETTE["teal"], PALETTE["blue"], PALETTE["green"], PALETTE["ink"]]
ax.barh(parts, vals, color=cols, alpha=0.9)
for i, v in enumerate(vals):
    ax.text(v + 1, i, f"{v:.0f}", va="center", fontsize=10, color=PALETTE["ink"])
titled(ax, f"{SYMBOL} composite liquidity score: {composite:.0f} / 100",
       "Equal-weight average of spread, depth and balance. Decompose before trusting the composite.")
ax.set_xlim(0, 108); ax.set_xlabel("Score (0-100)")
ax.invert_yaxis()
save(fig, "03_liquidity_score.png"); plt.show()

# %% [markdown]
# **Together they answer "how liquid is BTC right now, and is that unusual?"** Read the
# score alongside its three components, printed above. A composite near 100 means BTC on
# Binance is in near-ideal liquidity: sub-bps spread, tens of millions in depth within 50
# bps, and balanced resting interest. A composite near 50 is ordinary market conditions --
# a tight spread offset by moderate depth and some imbalance. A composite below 30 is a
# warning: at least one component has deteriorated sharply.
#
# The stress indicator in section 3.9.1 supplies the time-series context: whether today's
# score is normal or extreme relative to the last 90 days of daily bars. Components that
# disagree matter more than the composite. A composite of 80 carried by a strong depth
# score but a weak spread score is a different market from a composite of 80 where all three
# components agree. Spreads and balance tend to deteriorate first during stress; depth
# follows with a lag.
#
# > **What to look for.** Use the composite for trend-watching and regime-detection; use
# > the components for diagnosis.
# >
# > **Key takeaway.** A composite score is always a design choice. State the weights, state
# > the anchors, and state what each component measures. Anyone who gives you a single
# > liquidity number without decomposition is asking you to trust a black box.

# %% [markdown]
# ---
# ## 3.10 The look-ahead discipline: microstructure edition
#
# **Everything so far describes one moment. The instant you ask whether these measures
# *predict* anything, a different class of error appears.** This section gives the
# microstructure-specific version of the look-ahead warning that runs through the whole
# handbook.
#
# Three pitfalls unique to order-book research:
#
# 1. **The impact trap.** The strong positive correlation between OFI and same-bucket
#    returns (section 3.3) is market impact: the flow that moved the price in bar t
#    and the return in bar t are measuring the same event from different angles. A
#    backtest that uses OFI_t to trade within bar t has a mechanical leak. The only
#    honest number is the cross-correlation of OFI_t with return_{t+1}.
#
# 2. **The book-as-history trap.** A depth snapshot fetched today cannot tell you what
#    the book looked like in January. The REST API serves the current book; the
#    historical book is only accessible from real-time captures or from daily `bookDepth`
#    dumps at `data.binance.vision`. Any "historical" depth metric built from the current
#    snapshot is a fabrication.
#
# 3. **The normalisation trap.** Z-scoring OFI with the full-sample mean and standard
#    deviation lets every historical bar "know" the future mean. Use rolling or expanding
#    windows for normalisation. The `ofi_z` column in section 3.3 uses an expanding mean
#    and standard deviation as a minimal fix.
#
# We demonstrate the impact trap on the real tape.

# %%
# OFI predictive vs contemporaneous (the canonical look-ahead demonstration)
if len(ofi_raw) >= 8:
    px_bars = trades.resample("1min")["price"].last().dropna()
    ret_bars = (px_bars.pct_change() * 1e4).rename("ret_bps")
    flow = pd.concat([ofi_raw["ofi"].rename("ofi"), ret_bars], axis=1).dropna()
    flow["next_ret_bps"] = flow["ret_bps"].shift(-1)
    flow = flow.dropna()

    c_same = flow["ofi"].corr(flow["ret_bps"])
    c_next = flow["ofi"].corr(flow["next_ret_bps"])
    n_bars = len(flow)
    sig_threshold = 2 / np.sqrt(n_bars) if n_bars > 0 else np.nan

    print(f"corr(OFI_t, return_t)    = {c_same:+.3f}  (contemporaneous: impact, not tradeable)")
    print(f"corr(OFI_t, return_t+1)  = {c_next:+.3f}  (predictive: the only one worth trading)")
    print(f"n = {n_bars} bars; |corr| < {sig_threshold:.2f} is indistinguishable from zero")

    if len(flow) >= 4:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
        ax1.scatter(flow["ofi"], flow["ret_bps"], s=25, color=PALETTE["blue"], alpha=0.6)
        ax1.axhline(0, color=PALETTE["grey"], linewidth=1); ax1.axvline(0, color=PALETTE["grey"], linewidth=1)
        panel(ax1, f"Same bucket (corr = {c_same:+.2f})")
        ax1.set_xlabel("OFI in bucket t"); ax1.set_ylabel("Bucket return (bps)")
        ax2.scatter(flow["ofi"], flow["next_ret_bps"], s=25, color=PALETTE["amber"], alpha=0.6)
        ax2.axhline(0, color=PALETTE["grey"], linewidth=1); ax2.axvline(0, color=PALETTE["grey"], linewidth=1)
        panel(ax2, f"Next bucket (corr = {c_next:+.2f})")
        ax2.set_xlabel("OFI in bucket t"); ax2.set_ylabel("Next bucket return (bps)")
        gtitle(fig, f"{SYMBOL}: OFI vs same-bucket and next-bucket returns (impact trap)")
        save(fig, "03_ofi_lookahead.png"); plt.show()
else:
    print("Insufficient bars for OFI look-ahead demo (need >= 8). Skipping chart.")
    fig, ax = plt.subplots()
    ax.text(0.5, 0.5, "Insufficient data for OFI look-ahead demo",
            ha="center", va="center", transform=ax.transAxes, fontsize=12,
            color=PALETTE["grey"])
    titled(ax, "OFI vs same- and next-bucket returns", "Skipped: insufficient bars.")
    save(fig, "03_ofi_lookahead.png"); plt.show()

# %% [markdown]
# **The gap between the two panels is the look-ahead contamination.** The left panel (same
# bucket) shows a positive relationship between OFI and return; this is impact, a physical
# phenomenon. The right panel (next bucket) is the only one you could ever trade, and in a
# well-watched, liquid market it is typically much weaker. A system that trades on the
# left-panel relationship instead of the right-panel one is systematically back-dating its
# own intelligence.
#
# > **Key takeaway.** Microstructure signals are the most dangerous place for look-ahead
# > bias, because the contemporaneous correlation is mechanically strong and visually
# > convincing. The first question about any order-flow alpha claim: "was the signal lagged
# > by at least one bar?"

# %% [markdown]
# ---
# ## Summary dashboard: ten-panel microstructure view
#
# A single figure assembling the ten key microstructure readings from this module -- the
# kind of dashboard a practitioner uses to assess a market at a glance.

# %%
fig = plt.figure(figsize=(14, 10))
gs  = fig.add_gridspec(3, 4, hspace=0.55, wspace=0.45)

# Panel 1: Depth curve
ax1 = fig.add_subplot(gs[0, :2])
ax1.plot(depth_tbl["bps"], depth_tbl["bid_usd"] / 1e6, marker="o",
         color=PALETTE["green"], linewidth=1.5, label="bid")
ax1.plot(depth_tbl["bps"], depth_tbl["ask_usd"] / 1e6, marker="o",
         color=PALETTE["red"], linewidth=1.5, label="ask")
ax1.set_xlabel("Bps from mid"); ax1.set_ylabel("Depth ($m)")
ax1.legend(fontsize=8); panel(ax1, "1 Depth curve")

# Panel 2: Imbalance by band
ax2 = fig.add_subplot(gs[0, 2:])
c2 = [PALETTE["green"] if v >= 0 else PALETTE["red"] for v in depth_tbl["imbalance"]]
ax2.bar(depth_tbl["bps"].astype(str), depth_tbl["imbalance"], color=c2, alpha=0.85)
ax2.axhline(0, color=PALETTE["grey"], linewidth=1)
ax2.set_xlabel("Bps from mid"); ax2.set_ylabel("Imbalance"); ax2.set_ylim(-1, 1)
panel(ax2, "2 Bid/ask imbalance")

# Panel 3: OFI (if available)
ax3 = fig.add_subplot(gs[1, :2])
if len(ofi_raw) >= 3:
    c3 = [PALETTE["green"] if v >= 0 else PALETTE["red"] for v in ofi_raw["ofi"]]
    ax3.bar(ofi_raw.index, ofi_raw["ofi"], color=c3, alpha=0.8, width=0.0005)
    ax3.axhline(0, color=PALETTE["grey"], linewidth=1)
    ax3.set_ylim(-1.05, 1.05)
else:
    ax3.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax3.transAxes)
ax3.set_ylabel("OFI")
panel(ax3, "3 Order flow imbalance (1-min)")

# Panel 4: CVD
ax4 = fig.add_subplot(gs[1, 2:])
ax4.plot(trades.index, trades["cvd"], color=cvd_col, linewidth=1.2)
ax4.fill_between(trades.index, trades["cvd"], 0, color=cvd_col, alpha=0.15)
ax4.axhline(0, color=PALETTE["grey"], linewidth=1)
ax4.set_ylabel("CVD (BTC)")
panel(ax4, "4 Cumulative volume delta")

# Panel 5: Trade size volume share
ax5 = fig.add_subplot(gs[2, 0])
ax5.bar(range(len(LABELS)), by_band["vol_share"].values,
        color=PALETTE["blue"], alpha=0.85)
ax5.set_xticks(range(len(LABELS))); ax5.set_xticklabels(["<100","1k","10k","100k",">100k"], fontsize=7)
ax5.set_ylabel("Vol share"); ax5.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
panel(ax5, "5 Trade-size vol share")

# Panel 6: Slippage curve
ax6 = fig.add_subplot(gs[2, 1])
ax6.plot(impact_tbl["notional_usd"] / 1e6, impact_tbl["buy_bps"], marker=".",
         color=PALETTE["red"], linewidth=1.2, label="buy")
ax6.plot(impact_tbl["notional_usd"] / 1e6, impact_tbl["sell_bps"], marker=".",
         color=PALETTE["green"], linewidth=1.2, label="sell")
ax6.set_xlabel("Size ($m)"); ax6.set_ylabel("Slip (bps)")
ax6.legend(fontsize=7); panel(ax6, "6 Slippage curve")

# Panel 7: VPIN
ax7 = fig.add_subplot(gs[2, 2])
ax7.plot(range(1, len(vpin_buckets) + 1), vpin_buckets, color=PALETTE["amber"],
         marker=".", linewidth=1.2)
ax7.axhline(vpin_live, color=PALETTE["red"], linestyle="--", linewidth=1)
ax7.axhline(v_balanced, color=PALETTE["grey"], linestyle=":", linewidth=1)
ax7.set_ylim(0, 1)
ax7.set_xlabel("Volume bucket"); ax7.set_ylabel("Abs imbalance")
panel(ax7, f"7 VPIN proxy ({vpin_live:.2f})")

# Panel 8: Composite score bar
ax8 = fig.add_subplot(gs[2, 3])
score_vals = [spread_score, depth_score, balance_score, composite]
score_lbls = ["Spread", "Depth", "Balance", "Comp."]
score_cols = [PALETTE["teal"], PALETTE["blue"], PALETTE["green"], PALETTE["ink"]]
ax8.barh(score_lbls, score_vals, color=score_cols, alpha=0.9)
ax8.set_xlim(0, 108); ax8.set_xlabel("Score (0-100)")
panel(ax8, f"8 Liquidity score ({composite:.0f}/100)")

gtitle(fig, f"{SYMBOL} microstructure dashboard | mid {mid:,.0f} | spread {spread_bps:.2f} bps")
save(fig, "03_dashboard.png"); plt.show()

# %% [markdown]
# ---
# ## Extensions and going further
#
# The two highest-leverage extensions are spoofing/iceberg detection (which requires
# tick-level L2 data this module cannot provide) and the perpetual funding rate as an OFI
# confirmation signal (which requires one extra REST call and no key).
#
# - **Spoofing and iceberg detection** (links to Module 16): large resting orders that
#   consistently pull before being executed, or size that keeps replenishing at a level
#   after being consumed, are the two canonical manipulation signatures in an L2 feed.
#   Detecting them requires tick-by-tick book updates, not just snapshots.
#
# - **Kyle's lambda** (links to Module 4): computed in section 3.5 above as the OLS
#   slope of per-bar price change on per-bar net taker volume. It is the foundation of
#   the pre-trade cost models in Module 4's TCA framework. The square-root law and Kyle's
#   lambda are complementary parametrisations of the same physical impact relationship.
#
# - **Cross-exchange price discovery**: BTC trades simultaneously on Binance, Bybit,
#   Kraken and OKX spot markets, and on the Binance, CME and Deribit perpetual and
#   options markets. Hasbrouck (1995) information share measures which venue leads price
#   discovery; in practice it is typically the highest-volume perpetuals venue. Parallel
#   REST calls to each exchange's depth endpoint would allow a cross-venue depth
#   comparison; the limiting factor is synchronisation (calls seconds apart are not
#   simultaneous) and rate limits. Cross-venue book overlap -- when one venue's best ask
#   is below another's best bid -- is a direct stat-arb signal, exploitable within the
#   transfer time and cost.
#
# - **Perpetual funding rate as OFI confirmation**: the Binance perpetual futures funding
#   rate (`/fapi/v1/fundingRate`, free, no key) accumulates sustained taker-buy pressure
#   into a 8-hourly signal. Funding positive and climbing + OFI positive = sustained long
#   positioning; funding negative + VPIN elevated = shorts in pain. This crypto-native
#   signal has no equity analogue and closes the loop between sections 3.3, 3.4 and 3.6.
#
# - **CNN/LSTM book-state classifiers**: the 10-level best-bid/ask snapshot, updated at
#   a fixed millisecond interval, can be represented as a 2D image per timestamp and
#   fed into a convolutional classifier for directional prediction. The book-image
#   representation appears in Zhang et al. 2019 and is the standard starting point for
#   deep-learning book research; results in the literature are encouraging in clean
#   conditions and mixed in production.
#
# - **Realised spread and adverse selection decomposition**: computed in section 3.6
#   above. The realised spread $= 2|p_{\text{fill}} - m_{t+N}|$ measures what the maker
#   keeps after price impact; adverse selection $=$ quoted spread $-$ realised spread
#   is the cost of trading against informed flow. The cell in section 3.6 computes a
#   5-bar forward approximation from the aggTrades tape.

# %% [markdown]
# ---
# ## Further reading and resources
#
# ### Foundational microstructure theory
#
# - **Glosten, L. R. and Milgrom, P. R. (1985).** "Bid, ask and transaction prices in a
#   specialist market with heterogeneously informed traders." *Journal of Financial
#   Economics* 14(1), 71-100. The model that explained why spreads exist as an adverse-
#   selection fee.
#
# - **Kyle, A. S. (1985).** "Continuous auctions and insider trading." *Econometrica*
#   53(6), 1315-1335. The linear-impact model; Kyle's lambda is the foundation of every
#   pre-trade cost model in Module 4.
#
# - **Almgren, R. and Chriss, N. (2000).** "Optimal execution of portfolio transactions."
#   *Journal of Risk* 3(2), 5-39. The execution-optimisation result that formally ties
#   the convex impact curve to the optimal order-splitting schedule.
#
# ### Order flow and CVD
#
# - **Cont, R., Kukanov, A. and Stoikov, S. (2014).** "The price impact of order book
#   events." *Journal of Financial Econometrics* 12(1), 47-88. The formal OFI measure
#   from changes at the best quotes; our trade-side version is the publicly available
#   cousin.
#
# - **Bouchaud, J.-P., Farmer, J. D. and Lillo, F. (2009).** "How markets slowly digest
#   changes in supply and demand." In T. Hens and K. R. Schenk-Hoppé (eds.), *Handbook
#   of Financial Markets: Dynamics and Evolution*, 57-160. The canonical review of
#   market-impact phenomenology, including the square-root law.
#
# - **Bouchaud, J.-P. et al. (2018).** *Trades, Quotes and Prices: Financial Markets
#   Under the Microscope.* Cambridge University Press. The modern textbook for
#   practitioners; chapters on OFI, CVD and impact are directly applicable.
#
# ### VPIN and flow toxicity
#
# - **Easley, D., Lopez de Prado, M. M. and O'Hara, M. (2012).** "Flow toxicity and
#   liquidity in a high-frequency world." *Review of Financial Studies* 25(5), 1457-1493.
#   The original VPIN paper, including the Flash Crash application.
#
# - **Andersen, T. G. and Bondarenko, O. (2014).** "VPIN and the flash crash." *Journal
#   of Financial Markets* 17, 1-46. The principal critique: VPIN mostly proxies trading
#   intensity, not informed-trading probability. Essential context before deploying the
#   measure.
#
# ### Market impact fitting
#
# - **Bouchaud, J.-P. (2010).** "Price impact." In R. Cont (ed.), *Encyclopedia of
#   Quantitative Finance*. Wiley. The square-root-law review; arXiv:0903.2428.
#
# - **Tóth, B., Eisler, Z., Lillo, F., Kockelkoren, J., Bouchaud, J.-P. and Farmer,
#   J. D. (2012).** "How does the market react to your order flow?" *Quantitative
#   Finance* 12(7), 1015-1024. Empirical confirmation of the square-root law across
#   multiple assets and venues.
#
# ### Data sources and tools
#
# - **Binance public REST API**: `https://binance-docs.github.io/apidocs/spot/en/`
#   (documentation for `/api/v3/depth`, `/api/v3/aggTrades`, `/api/v3/klines`; no key
#   required for these endpoints).
#
# - **data.binance.vision**: `https://data.binance.vision/` (historical L2 book-depth
#   dumps for futures; the only free source of deep historical order-book data from
#   Binance).
#
# - **Pandas, NumPy, SciPy, Matplotlib**: the full computation and visualisation stack
#   used in this module runs on the standard scientific Python environment. See
#   `requirements.txt` in the repo root.
#
# > *Links checked June 2026. arXiv papers are available at their stated identifiers.
# > Wiley and Cambridge University Press publications are behind paywalls; check your
# > institutional access or SSRN for preprint versions.*
