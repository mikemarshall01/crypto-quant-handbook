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
# # Module 0: Environment, ingestion and a mini medallion pipeline
#
# **The unglamorous module that makes everything else honest.** Most teaching material hand-waves data acquisition: "assume you have a clean DataFrame of prices". Real research never starts there. It starts with a raw, free, public endpoint and the discipline to turn it into something you can trust and re-run. This module builds that discipline from scratch. It finishes with the single most important idea in quantitative research: point-in-time data, and the look-ahead bias that creeps in when you ignore it.
#
# Each section states its key idea first. It then demonstrates that idea on small *synthetic* data (a clean, controlled example that isolates one concept), and only then on real market data. Short **Key takeaway** callouts mark the lines worth remembering; **What to look for** callouts name the figures and thresholds that matter.
#
# By the end you will have a local store that is:
#
# * **reproducible** (anyone can rebuild it from scratch with one function call),
# * **incremental** (re-running only fetches what is new, not the whole history again), and
# * **idempotent** (re-running never duplicates a row, no matter how many times you run it).
#
# Those three properties are the whole game. If you cannot trust your data layer, every clever model downstream is just a confident way of being wrong.
#
# **What we will cover**
# 1. Why a pipeline at all (and not just a downloaded DataFrame)
# 2. The free, keyless data source and what an OHLCV bar is
# 3. The medallion pattern: bronze, silver, gold
# 4. Idempotence: re-running must not duplicate a row
# 5. Incrementality: only fetch what is new
# 6. Point-in-time data, look-ahead bias and data leakage
# 7. A tidy multi-symbol store, ready for every later module
#
# (A **Further reading and resources** section at the end collects the canonical papers, books and documentation behind every technique used here.)
#
# > **Data:** Binance public daily klines (free, no key; multi-year daily history).
# > Nothing here is investment advice. It is an educational walkthrough of how a real data
# > pipeline is built.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.data import get_klines
from src import pipeline as pl
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
def save(fig, name): fig.savefig(ASSETS / name); return fig

# %% [markdown]
# ## 1. Why a pipeline at all
#
# **A downloaded DataFrame is a snapshot; a pipeline is a system.** Picture a restaurant kitchen versus a home cook's shopping bag. The restaurant has a loading dock, a prep station and a pass. Each has one job, each is inspectable by anyone, and tomorrow's service runs the same way as today's. A pipeline gives your data that same structure.
#
# Research data needs the restaurant version, for three concrete reasons:
#
# * **Reproducibility.** "It worked on my laptop with the CSV I downloaded in March" is not a result anyone can check. A pipeline rebuilds the same store from the same source with one call, so a colleague (or you, in six months) gets the same numbers.
# * **Freshness.** Markets add a new bar every day. A one-off download is stale the moment it lands; a pipeline is designed to be re-run on a schedule.
# * **Trust.** When a number looks wrong, you need to trace it backwards: which layer introduced it, what did the source actually send, has it been silently revised? A pipeline with layers gives that audit trail. A lone DataFrame gives you nothing.
#
# The rest of this notebook builds the smallest pipeline that genuinely has these properties. It is laptop-scale on purpose. The *discipline* is identical to what runs on a production data platform; only the machinery is smaller.
#
# > **Key takeaway.** The question a data layer must answer is not "do I have the data?"
# > but "can I rebuild, extend and audit the data without thinking about it?". Everything
# > below serves that question.

# %% [markdown]
# ## 2. The data source: free, public, keyless
#
# **This handbook's foundation runs on one free endpoint: Binance's public `klines` (candlestick) API.** It needs no key, no account and no payment, and serves daily history back to 2017 for the liquid majors. "Klines" is exchange jargon for OHLCV bars. For each time bucket you get five numbers: the **O**pen, **H**igh, **L**ow and **C**lose prices in the quote currency, plus the traded **V**olume in the base asset.
#
# Those five numbers summarise thousands of individual trades. That compression is the power of bars (compact, comparable) and also their blind spot: everything that happened *between* them is gone. Module 1 dissects the bar properly; here we only need to ingest it faithfully.
#
# Two mechanical realities of public REST endpoints are worth knowing, because every data source you ever use will share them:
#
# * **Pagination.** The endpoint returns at most 1000 rows per request, so a multi-year history takes several requests, each starting where the last finished. The fetcher in `src/data.py` handles this loop and sleeps briefly between pages to stay polite.
# * **Rate limits.** Public endpoints throttle heavy users. A pipeline that re-downloads the whole history every run is not just slow; it is the kind of client that gets blocked. Section 5 (incrementality) is the structural fix.
#
# The fetcher also caches each series to Parquet, a compressed columnar file format that is the de facto standard for analytical data, so re-runs are instant and work offline after the first fetch. Let us pull one symbol and look at the raw material.

# %%
# --- Pull one symbol's raw history -------------------------------------------
btc = get_klines("BTCUSDT", interval="1d", start="2021-01-01")
print(f"{btc.shape[0]} daily bars, {btc.index.min().date()} -> {btc.index.max().date()}")
btc.tail(3)

# %% [markdown]
# A tidy, UTC-indexed OHLCV table: one row per day, numeric types, sorted, no duplicate timestamps (the fetcher enforces the last two). It is already cleaner than most real feeds. But "I called an API once and got a DataFrame" is not a data platform. The moment you need a second symbol, a daily refresh, or a colleague to reproduce your numbers, you need structure. That structure is the **medallion pattern**.
#
# > **What to look for.** Three quick reads on any freshly ingested table. First, the row
# > count should roughly match the calendar span (about 365 rows per year for daily crypto,
# > which trades every calendar day). Second, the index should be timezone-aware UTC, because
# > a naive index invites silent off-by-one-day joins later. Third, the last bar should be
# > recent. A stale last bar is the most common silent failure in any scheduled feed.
#
# > **Note on row counts.** The row count here depends on what is already in the flat cache from a prior run; the pipeline in section 3 manages its own bronze-layer store and will show a different (and typically shorter) history starting from 2021.

# %% [markdown]
# ## 3. The medallion pattern: bronze, silver, gold
#
# **The medallion pattern organises a data platform into three layers, each one cleaner than the last, with strict rules about what each layer can read.** Mapped onto the restaurant analogy from section 1, it looks like this:
#
# | Layer  | Kitchen analogue | What lives there | Who reads it |
# |--------|------------------|------------------|--------------|
# | **Bronze** | Loading dock | Raw data exactly as fetched, append-only. The source of truth you can always replay. | The pipeline only |
# | **Silver** | Prep station | Typed, de-duplicated, one row per timestamp. Trusted. | Pipeline + careful analysis |
# | **Gold**   | The pass | Analysis-ready: derived columns (returns, volatility) computed once, reused everywhere. | Every notebook |
#
# The rule of thumb: **never let a notebook read bronze.** Notebooks read gold. If a number is wrong, you fix it once in the layer that owns it, and every consumer downstream inherits the fix. That single discipline removes a whole class of "but it was right in *my* notebook" bugs. It is the data equivalent of every chef seasoning the same dish differently because each one keeps a private salt cellar.
#
# Why keep bronze at all, if nobody analyses it? Because bronze is the *replay log*. When (not if) you discover a bug in the cleaning logic, you re-run silver and gold from bronze without touching the network. And when a source revises its history, bronze is the only place where "what did they originally send us?" can still be answered. That second point becomes the hero of section 6.
#
# Real platforms implement this with Delta Lake, partition pruning and a Spark cluster. None of that is necessary to learn the *discipline*, so `src/pipeline.py` rebuilds the same shape on plain Parquet files. First, the shape itself.

# %%
# --- The medallion flow, as a picture -----------------------------------------
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")

stages = [
    (1.1, "Source",  "Binance REST\n(public klines)",      PALETTE["grey"]),
    (3.5, "Bronze",  "raw, as fetched\nappend-only",       "#b08d57"),
    (5.9, "Silver",  "typed, de-duplicated\none row per key", "#8a9099"),
    (8.3, "Gold",    "analysis-ready\nderived columns",    "#c9a227"),
]
for x, name, desc, colour in stages:
    ax.add_patch(plt.Rectangle((x - 0.95, 1.15), 1.9, 1.25, facecolor=colour,
                               edgecolor=PALETTE["ink"], linewidth=1.0, alpha=0.92))
    ax.text(x, 2.05, name, ha="center", va="center", fontweight="bold",
            fontsize=12, color="white")
    ax.text(x, 1.52, desc, ha="center", va="center", fontsize=8.5, color="white")
for x0, label in [(2.05, "ingest"), (4.45, "clean"), (6.85, "derive")]:
    ax.annotate("", xy=(x0 + 0.5, 1.78), xytext=(x0, 1.78),
                arrowprops=dict(arrowstyle="->", lw=1.4, color=PALETTE["ink"]))
    ax.text(x0 + 0.25, 0.85, label, ha="center", fontsize=9, color=PALETTE["grey"])
ax.annotate("", xy=(8.3, 0.45), xytext=(8.3, 1.1),
            arrowprops=dict(arrowstyle="->", lw=1.4, color=PALETTE["ink"]))
ax.text(8.3, 0.22, "notebooks read here, and only here",
        ha="center", fontsize=9.5, color=PALETTE["ink"], fontweight="bold")
titled(ax, "The medallion pattern: each layer is cleaner than the last",
       "Bronze is the replay log, silver is trusted, gold is what analysis consumes")
save(fig, "00_medallion_flow.png"); plt.show()

# %%
# --- Build bronze -> silver -> gold for one symbol ---------------------------
gold = pl.run_pipeline("BTCUSDT", interval="1d", start="2021-01-01")
print("Layers on disk:")
for layer in (pl.BRONZE, pl.SILVER, pl.GOLD):
    f = layer / "BTCUSDT_1d.parquet"
    print(f"  {layer.name:7s} {f.exists()}  ({pd.read_parquet(f).shape[0]} rows)")
print("\nGold table (analysis-ready):")
gold.tail(3)

# %% [markdown]
# Three physical files now exist, one per layer. The gold table carries something bronze did not: a `log_return` column and a 30-day **realised volatility** (`rv_30`), both defined once in the pipeline. Module 1 leans on exactly these columns, and because they live in the gold layer, every later module gets the same definition for free. That is the payoff of computing derived fields once: when the definition of "volatility" needs to change, it changes in one place.
#
# > **Key takeaway.** Bronze preserves, silver cleans, gold serves. Fix data bugs in the
# > layer that owns them, and never let analysis code touch raw data directly.

# %% [markdown]
# **The two derived columns, precisely defined.**
#
# The log return on day $t$ is:
#
# $$r_t = \ln\!\left(\frac{P_t}{P_{t-1}}\right)$$
#
# where $P_t$ is the closing price on day $t$ and $P_{t-1}$ is the previous day's close. We use log returns rather than simple returns $\bigl(\tfrac{P_t - P_{t-1}}{P_{t-1}}\bigr)$ for three reasons. They are time-additive (a weekly return is the sum of five daily log returns). They are symmetric around zero for equal up-and-down moves. And they are well-behaved in the statistical sense (variance does not depend on the price level). The practical difference is small for daily moves under 5 %, large for crisis days.
#
# The 30-day realised volatility on day $t$ is:
#
# $$\mathrm{rv}_{30,t} = \sqrt{365} \cdot \mathrm{std}(r_{t-29},\, r_{t-28},\, \ldots,\, r_t)$$
#
# where:
#
# * $\mathrm{std}(\cdot)$ is the sample standard deviation of the 30 most recent log returns,
# * the factor $\sqrt{365}$ annualises from daily to annual units. Crypto markets trade every calendar day, including weekends and holidays, so we scale by 365, **not 252** (the equity convention, which counts only business days). Using 252 on crypto would understate annualised volatility by a factor of $\sqrt{365/252} \approx 1.20$. Equity notebooks throughout this handbook would use 252; here we use 365.
# * the result is in the same units as a one-year standard deviation of returns, the conventional way to quote volatility in risk and options markets.
#
# The general lesson holds far beyond crypto: any analytical team, in any field, that lets each analyst derive their own "obvious" columns ends up with three subtly different versions of the same metric. The crypto-specific bite is sharper because conventions genuinely differ (365 vs 252? quote volume in coins or dollars?), so two honest analysts *will* diverge unless the layer decides for them.

# %% [markdown]
# ## 4. Idempotence: re-running must not duplicate a row
#
# **A pipeline you cannot safely re-run is a liability, because re-runs are the normal case, not an edge case.** Cron jobs fire twice, laptops sleep mid-run, you hit Ctrl-Enter again by reflex. The formal name for the property we want is **idempotence**: an operation is idempotent when applying it twice gives the same result as applying it once. In one line of maths: $f(f(x)) = f(x)$. A good pipeline shrugs off a hundred re-runs; the table is identical to running it once.
#
# The mechanism here is a poor man's MERGE (the SQL operation also called *upsert*, for update-or-insert). We concatenate the new rows onto the old, then drop duplicate timestamps, keeping the last version. The timestamp is the **key**, and idempotence always hangs off a key. The naive alternative, appending without a key, fails in the way the synthetic demo below makes visible.
#
# The common pitfalls: appending without de-duplicating; de-duplicating on the wrong key (two venues, one timestamp, rows silently merged); and "delete everything and reload", which is idempotent but throws away the incrementality we build in section 5 and, worse, destroys the historical record that section 6 depends on.

# %%
# --- SYNTHETIC demo: append vs MERGE over repeated runs ----------------------
# Illustrative toy data: the same 5-row batch "arrives" four times, as it would if a
# scheduled job fired repeatedly. An append-only store grows; a keyed MERGE does not.
batch = pd.DataFrame({"price": [101.0, 102.5, 101.8, 103.2, 104.0]},
                     index=pd.date_range("2026-01-01", periods=5, name="date"))

append_store, merge_store = None, None
append_counts, merge_counts = [], []
for run in range(1, 5):
    append_store = batch.copy() if append_store is None else pd.concat([append_store, batch])
    merged = batch.copy() if merge_store is None else pd.concat([merge_store, batch])
    merge_store = merged[~merged.index.duplicated(keep="last")].sort_index()
    append_counts.append(len(append_store)); merge_counts.append(len(merge_store))

runs = np.arange(1, 5)
fig, ax = plt.subplots()
ax.bar(runs - 0.18, append_counts, width=0.36, color=PALETTE["red"], label="naive append")
ax.bar(runs + 0.18, merge_counts, width=0.36, color=PALETTE["green"], label="keyed MERGE")
ax.axhline(len(batch), color=PALETTE["grey"], linestyle="--", linewidth=1)
ax.set_xticks(runs); ax.set_xlabel("Number of times the same batch was loaded")
ax.set_ylabel("Rows in store"); ax.legend()
titled(ax, "Idempotence, isolated on a toy table (synthetic data)",
       "The same 5-row batch loaded four times: append quadruples the table, MERGE leaves it alone")
save(fig, "00_idempotence_toy.png"); plt.show()
print(f"After 4 loads of the same 5 rows: append store has {append_counts[-1]} rows, "
      f"MERGE store has {merge_counts[-1]}.")

# %% [markdown]
# The red bars grow linearly with each reload; the green bars stay flat at the dashed line. Every duplicated row in the red store is a future bug: duplicated timestamps double-count returns, break joins, and make "how many observations do I have?" unanswerable. The MERGE store is boring, and boring is the goal.
#
# Now the same property proven on the *real* pipeline, by building the same symbol twice and checking the row count does not move.

# %%
# --- Prove idempotence on the real pipeline: build twice, count rows ---------
rows_first = pd.read_parquet(pl.GOLD / "BTCUSDT_1d.parquet").shape[0]
pl.run_pipeline("BTCUSDT", interval="1d", start="2021-01-01")     # run it again
rows_second = pd.read_parquet(pl.GOLD / "BTCUSDT_1d.parquet").shape[0]

print(f"Rows after first build:  {rows_first}")
print(f"Rows after second build: {rows_second}")
assert rows_first == rows_second, "pipeline is NOT idempotent: the row count changed!"
print("PASS: re-running the pipeline did not duplicate a single row.")

# %% [markdown]
# > **What to look for.** One number: the row count before and after a repeated run. Equal
# > counts (and, stricter, an identical table) mean idempotent. If a re-run adds rows when
# > no new data exists upstream, the store is a kettle, and every downstream statistic
# > drifts a little with every accidental re-run. In production the same check runs as an
# > automated test, not a notebook cell.
#
# > **Key takeaway.** Idempotence is a design property, not luck: it comes from writing
# > through a key (here, the timestamp) with last-write-wins semantics. Re-running must be
# > free, because re-running is inevitable.

# %% [markdown]
# ## 5. Incrementality: only fetch what is new
#
# **The second property is incrementality: a re-run should cost what the *new* data costs, not what the whole history costs.** The first build of a multi-year history is slow, and that is fine; you pay it once. Every build after that should be nearly free, because almost nothing has changed.
#
# The pipeline's bookmark is the **watermark**: the latest timestamp already stored. On a re-run we ask the source only for rows *after* the watermark. In fact we start from one bar before it, so the boundary bar is refreshed rather than trusted, a cheap insurance against a partially formed final bar.
#
# This is also why backfill and incremental updates can coexist without fighting. Backfill (reaching back for older history) extends the table downward; the watermark fetch extends it upward; and the idempotent MERGE from section 4 stitches both in safely. Incrementality without idempotence is dangerous, because any overlap between fetches becomes duplicate rows. The two properties are a pair, not alternatives.
#
# First, the *why* on synthetic numbers: what a daily full refresh costs versus a watermarked fetch, accumulated over a month of scheduled runs.

# %%
# --- SYNTHETIC demo: cost of full refresh vs incremental, over 30 days -------
# Illustrative toy numbers: a 5-year daily history (~1825 rows) refreshed once a day.
history_rows = 1825
days = np.arange(1, 31)
full_refresh = np.cumsum(history_rows + days)        # refetch everything, every day
incremental = np.cumsum(np.full_like(days, 2))       # watermark + 1-bar overlap

fig, ax = plt.subplots()
ax.plot(days, full_refresh, color=PALETTE["red"], linewidth=1.6, label="full refresh daily")
ax.plot(days, incremental, color=PALETTE["green"], linewidth=1.6, label="incremental (watermark)")
ax.set_yscale("log")
ax.set_xlabel("Days of scheduled re-runs"); ax.set_ylabel("Cumulative rows fetched (log scale)")
ax.legend()
titled(ax, "What the watermark saves (synthetic cost model)",
       "A month of daily re-runs on a 5-year history: the gap is roughly a thousandfold")
save(fig, "00_incremental_cost.png"); plt.show()
print(f"Rows fetched over 30 days: full refresh {full_refresh[-1]:,}, "
      f"incremental {incremental[-1]:,} "
      f"(ratio ~{full_refresh[-1] / incremental[-1]:,.0f}x)")

# %% [markdown]
# Two lines, separated by about three orders of magnitude on the log axis. The slope is the point: full refresh pays the whole history *every day*, the watermark pays only the news. On a rate-limited public endpoint that gap is the difference between a polite client and one that gets throttled; on a paid API it is a bill.
#
# Now the real thing. To demonstrate incrementality without waiting for tomorrow's bar, we truncate the bronze table to a fortnight ago, then re-run. The pipeline should notice the watermark sitting in the past and fetch only the missing days.

# %%
# --- Inspect the watermark, then demonstrate an incremental update -----------
wm = pl._watermark(pl.BRONZE, "BTCUSDT", "1d")
print(f"Current watermark (latest stored bar): {wm.date()}")

bronze_p = pl.BRONZE / "BTCUSDT_1d.parquet"
full = pd.read_parquet(bronze_p)
cut = full.index.max() - pd.Timedelta(days=14)
truncated = full.loc[:cut]
rows_before = truncated.shape[0]
truncated.to_parquet(bronze_p)                     # pretend we are 14 days behind
watermark_before = pd.read_parquet(bronze_p).index.max().date()
print(f"Truncated bronze to {watermark_before} ({rows_before} rows). Now re-running...")

pl.run_pipeline("BTCUSDT", interval="1d", start="2021-01-01")
restored = pd.read_parquet(bronze_p)
fetched_rows = restored.shape[0] - rows_before
print(f"After incremental re-run: {restored.index.max().date()} "
      f"({restored.shape[0]} rows total).")
print(f"Watermark before: {watermark_before}  -->  after: {restored.index.max().date()}")
print(f"Rows actually fetched from the API this run: ~{fetched_rows} "
      f"(expected ~15, covering the 14-day gap plus the 1-bar overlap refresh).")

# %% [markdown]
# The pipeline detected the watermark two weeks in the past, fetched only the missing fortnight, and MERGEd it back to a complete table. It did **not** re-download the whole history. On a real daily schedule that is the difference between a job that finishes in a second and one that hammers the endpoint for minutes every morning.
#
# > **What to look for.** Time the second run, or count the fetched rows. An incremental
# > re-run on an up-to-date store should fetch a single-digit number of rows and finish in
# > about a second. If a "no new data" re-run takes as long as the first build, the
# > watermark is not being honoured and you are one schedule change away from a rate-limit
# > ban.
#
# > **Key takeaway.** Store a watermark, fetch from just before it, MERGE the result.
# > Incrementality makes re-runs cheap; idempotence makes them safe; you need both.

# %% [markdown]
# ## 6. Point-in-time data, look-ahead bias and data leakage
#
# **This is the single most expensive lesson in quantitative finance, and it is a data engineering lesson, not a modelling one: every decision in a backtest must use only information that existed at the moment of the decision.**
#
# Picture marking your own mock exam with the answer sheet open on the desk. The mark you give yourself is real ink on real paper, and completely meaningless as a predictor of the actual exam. Nobody does this deliberately; the answer sheet just has a way of being *visible*. Backtests fail the same way. Not through dishonesty, but because future information is lying around in the dataset and one indexing slip lets it into view.
#
# Three terms, defined precisely, because they are often blurred together:
#
# * **Point-in-time (as-of) data** is data as it appeared on a given date, including its errors, gaps and not-yet-revised values. The opposite is "current" data: history as it looks today, after every correction and restatement.
# * **Look-ahead bias** is any use, in a simulated decision, of information that was not available at decision time. Using today's close to decide today's trade is the classic case: the close is only knowable *at* the close.
# * **Data leakage** is the machine learning umbrella term: any path, however indirect, by which information from outside the training window contaminates what the model sees. Look-ahead bias is one kind of leakage; normalising features with full-sample statistics is another, quieter kind.
#
# How strong is the effect? Strong enough that a leak of a *single day* turns pure noise into an apparently brilliant strategy. We prove that on synthetic data, where we know with certainty there is no real signal, then run the identical construction on real BTC returns.

# %%
# --- SYNTHETIC then REAL: one day of look-ahead turns noise into "profit" ----
rng = np.random.default_rng(42)
noise = pd.Series(rng.normal(0.0, 0.02, 750))        # synthetic: pure noise, zero edge

def leak_vs_honest(returns: pd.Series):
    """Cumulative PnL of a sign-following rule, with and without a one-day leak.

    The 'leaky' rule sets today's position from today's return (it peeks at the future);
    the 'honest' rule uses yesterday's return, the information actually available.
    """
    leaky = (np.sign(returns) * returns).cumsum()
    honest = (np.sign(returns.shift(1)) * returns).dropna().cumsum()
    return leaky, honest

# **What the y-axis measures and what these curves really are.**
#
# Both curves plot cumulative log return in the units of `returns` (a pure dimensionless
# ratio, not a dollar P&L or a percentage unless the returns themselves are percentages).
# Treating the value as "profit" is a simplification that isolates the leak effect; neither
# series is an executable strategy:
#
# * The **leaky (red) curve** is an oracle upper bound. Its rule is
#   "go long if today's return is positive, short if negative", but that decision requires
#   knowing the sign of the close-to-close move at the same moment the move completes --
#   physically impossible in any live system. You cannot observe today's close and
#   simultaneously trade at today's close; by the time you know it, the session is over.
#   The curve exists purely as a didactic device: it shows the maximum extractable signal
#   if you had a perfect crystal ball for the sign of each daily bar.
#
# * The **honest (blue) curve** is a next-bar continuation rule: "if yesterday's return was
#   positive, hold long for today; otherwise hold short". This *is* knowable at the open,
#   but it is not tradeable at the open price unless you assume the open equals yesterday's
#   close (a mild slippage fiction). It is still gross of any transaction costs.
#
# The comparison is therefore: oracle upper bound (red) vs a naive signal (blue). The point
# is not that blue is a good strategy -- it usually is not -- but that the gap between the
# two curves is the size of the look-ahead gift. On pure noise, blue should hover near zero
# (no edge), and the red curve's climb is entirely a measurement artefact.

btc_lr = gold["log_return"].dropna()
panels = [("Synthetic: pure random noise", noise),
          ("Real: BTC daily log returns", btc_lr.reset_index(drop=True))]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (label, series) in zip(axes, panels):
    leaky, honest = leak_vs_honest(series)
    ax.plot(leaky.index, leaky.values, color=PALETTE["red"], linewidth=1.4,
            label="leaky (uses today)")
    ax.plot(honest.index, honest.values, color=PALETTE["blue"], linewidth=1.4,
            label="honest (uses yesterday)")
    ax.axhline(0, color=PALETTE["grey"], linewidth=0.8)
    ax.set_title(label, loc="left")
    ax.set_xlabel("Day"); ax.set_ylabel("Cumulative log return")
    ax.legend()
fig.suptitle("A one-day leak manufactures an edge out of nothing",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "00_lookahead_leak.png"); plt.show()

for label, series in panels:
    leaky, honest = leak_vs_honest(series)
    print(f"{label:35s} leaky total: {leaky.iloc[-1]:+7.2f}   "
          f"honest total: {honest.iloc[-1]:+7.2f}")

# %% [markdown]
# In the left panel the data is noise *by construction* (there is nothing to predict), yet the red curve climbs relentlessly. Peeking at today's return and then "trading" it earns the absolute value of every move. The honest blue curve wanders around zero, which is the truth. The right panel shows the same pair of curves on real BTC returns: the leak manufactures a similarly spectacular equity curve, and the honest version is dramatically humbler. The leak, not the market, generated the performance.
#
# **The general interpretation** is that a backtest is only as honest as its weakest index. `shift(1)` on the signal, rolling windows that end strictly before the decision date, and train/test splits that respect time order are the standard defences.

# %% [markdown]
# **The crypto-specific reading** is that this market gives leakage more doors to walk through than most:
#
# * **Listings and delistings.** Today's symbol list is not yesterday's. Build a universe from "coins currently on Binance" and your backtest quietly knew, years early, which projects would survive. That is survivorship bias, a form of leakage through the universe rather than the prices; Module 2 demonstrates it numerically.
# * **Forks and redenominations.** A chain split or a token migration rewrites a price series. Data vendors usually splice the history into one continuous series *as it looks now*, which is convenient and quietly point-in-time-false.
# * **Depegs and restatements.** Stablecoin prices and on-chain metrics get corrected after the fact. On-chain data is especially treacherous: a metric like active addresses can be restated when the provider improves its labelling, so the series you download today is not the series anyone could have seen then.
# * **Exchange data repairs.** Exchanges occasionally backfill or correct bars after outages. A cache that silently overwrites old rows with corrected values destroys the as-of record. This is exactly why our bronze layer is append-only with last-write-wins on a key: the design keeps the replay log, and a production version would version rows rather than overwrite (a *slowly changing dimension*, in warehousing terms) so both "as published" and "as corrected" survive.
#
# Prevention, ranked by impact: keep an append-only raw layer (done, section 3); make every transformation windowed or expanding, never full-sample; lag every signal with `shift(1)` as a reflex; snapshot any slow-moving input (universes, parameters, labels) with an as-of date; and when a result looks too good, assume leakage before genius. The sibling disciplines (survivorship bias, overfitting and multiple testing, and transaction costs) get their own treatment where they bite: survivorship in Module 2, the rest in the backtesting modules of the full handbook.
#
# > **What to look for.** The one-line diagnostic: re-run any backtest with the signal
# > lagged one extra period. A genuine edge degrades modestly; a leak collapses to roughly
# > zero, as the blue curves above show. Treat a Sharpe ratio that halves (or worse) under
# > a one-bar lag as a leak detector firing, and treat *any* equity curve that rises as
# > smoothly as the red ones above with outright suspicion. Real edges look noisy.
#
# > **Key takeaway.** Point-in-time discipline is built into the data layer or it is
# > nowhere. Bronze keeps what the source actually said; windows and lags keep decisions
# > inside their own past; and the cheapest leak test is one extra day of lag.

# %% [markdown]
# ## 7. A tidy multi-symbol store
#
# **A platform with one symbol is a demo; the same three functions scale to a basket unchanged.** Each symbol gets its own Parquet partition per layer. That keeps writes independent (one bad symbol cannot corrupt another) and reads cheap (a notebook loads only what it asks for). Partitioning by the natural access key is the same instinct that makes a real warehouse partition by date or asset.

# %%
# --- Build a small basket through the full pipeline --------------------------
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
golds = {s.replace("USDT", ""): pl.run_pipeline(s, interval="1d", start="2021-01-01")
         for s in SYMBOLS}

summary = pd.DataFrame({
    "rows":      {k: len(v) for k, v in golds.items()},
    "first":     {k: v.index.min().date() for k, v in golds.items()},
    "last":      {k: v.index.max().date() for k, v in golds.items()},
    "ann_vol":   {k: round(v["rv_30"].iloc[-1], 3) for k, v in golds.items()},
})
print("Gold store summary (one partition per symbol):")
summary

# %% [markdown]
# Four symbols, one consistent schema, aligned date ranges, and a derived volatility column whose definition is identical across the basket because it was written once in the gold builder. The `ann_vol` column is itself a small data-quality probe: the values should sit in the same broad neighbourhood for liquid majors, and a symbol showing a wildly different figure would deserve investigation before analysis, not after.
#
# An annualised volatility of, say, 60 % for ETH implies a *typical* daily move of roughly $60\% \div \sqrt{365} \approx 3.1\%$ (one standard deviation of the daily log return). For comparison, the S&P 500 in calm periods runs around 15 % annualised, implying typical daily moves under 1 %. Even BTC at 50 % annualised vol is approximately three times more volatile than US equities in normal conditions; altcoins and smaller caps routinely exceed 100 %. This is the risk budget that every position-size and risk-management calculation in later modules must account for: a strategy that works well at 15 % vol equity may need to hold one-third as large a notional in BTC to target the same daily dollar volatility.
#
# > **Key takeaway.** The `rv_30` values in the summary table are not abstract numbers;
# > they translate directly into "how much can I lose in a typical day?". An annualised
# > vol of $v$ implies a one-sigma daily move of $v / \sqrt{365}$. Keep that conversion
# > in mind every time you see a volatility figure.
#
# > **What to look for.** Across a basket: equal or explainably different row counts
# > (a later listing date explains a shorter history; anything else is a gap), identical
# > `last` dates (a symbol lagging the others means its feed stalled), and derived columns
# > on a common scale.

# %% [markdown]
# ## 8. The store at a glance
#
# **A chart is itself a data-quality instrument.** A picture that looks obviously wrong (a flat line, a spike to zero, a gap) catches problems no row count would. We rebase every series to 100 at the start (divide each series by its own first value, multiply by 100) so they share an axis and the *relative* journey is legible. Without rebasing, a chart of raw prices is just the most expensive asset's chart with some floor decoration.

# %%
# --- Visual sanity check: the gold close panel, rebased to 100 ---------------
closes = pd.DataFrame({k: v["close"] for k, v in golds.items()}).dropna()
rebased = 100 * closes / closes.iloc[0]

fig, ax = plt.subplots()
for col in rebased.columns:
    ax.plot(rebased.index, rebased[col], label=col, linewidth=1.4)
ax.axhline(100, color=PALETTE["grey"], linewidth=0.8, linestyle="--")
ax.set_ylabel("Rebased to 100 at start")
ax.legend(ncol=len(rebased.columns))
titled(ax, "The gold layer at a glance",
       "Free Binance daily closes, rebased to 100, built through the bronze/silver/gold pipeline")
save(fig, "00_pipeline_store.png")
plt.show()

# %% [markdown]
# Four continuous lines, no gaps, no spikes to zero, plausible relative journeys. That is all this chart needs to say; the analytical reading of these series (returns, volatility, drawdowns) is Module 1's job, and the formal audit of the same data is Module 2's.
#
# > **Key takeaway.** End every build with a picture. Eyes catch a class of defect that
# > assertions miss, and assertions catch what eyes miss; a real platform uses both.

# %% [markdown]
# ### A first look at what your gold data actually contains
#
# BTC daily log returns are not normally distributed: the histogram shows a narrow peak around zero with heavy tails. Volatility is not constant either; it clusters into calm and stressed regimes. The two panels below confirm both on the data you just built, grounding the theory in section 6 on something concrete.
#
# The left panel shows the histogram of BTC daily log returns. Log returns have **fat tails**, meaning extreme moves are far more common than a Gaussian would predict. Eyeballing the histogram is the first check that the data looks plausible (no returns of +500 % or --100 %, roughly symmetric, a visible peak near zero).
#
# The right panel shows the 30-day realised volatility time-series. This is the empirical fact that motivates volatility-targeting, GARCH models, and risk-on/risk-off regime frameworks covered in later modules. Seeing it here on the data you just built anchors the later theory to something concrete.

# %%
# --- A first look at returns and vol: histogram + time-series -----------------
btc_lr   = golds["BTC"]["log_return"].dropna()
btc_rv30 = golds["BTC"]["rv_30"].dropna()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Left: daily log-return histogram
ax = axes[0]
ax.hist(btc_lr, bins=80, color=PALETTE["blue"], edgecolor="white", linewidth=0.3,
        alpha=0.85)
mu, sigma = btc_lr.mean(), btc_lr.std()
ax.axvline(mu, color=PALETTE["amber"], linewidth=1.6, linestyle="--", label=f"mean = {mu:.4f}")
ax.axvline(mu + sigma, color=PALETTE["grey"], linewidth=1.2, linestyle=":", label=f"±1σ = {sigma:.4f}")
ax.axvline(mu - sigma, color=PALETTE["grey"], linewidth=1.2, linestyle=":")
ax.set_xlabel("Daily log return")
ax.set_ylabel("Count of days")
ax.legend(fontsize=9)
titled(ax, "BTC daily log return distribution",
       "Fat tails visible: more extreme moves than a normal distribution predicts")

# Right: 30-day realised vol time-series
ax = axes[1]
ax.plot(btc_rv30.index, btc_rv30.values, color=PALETTE["teal"], linewidth=1.2)
ax.axhline(btc_rv30.mean(), color=PALETTE["amber"], linewidth=1.4, linestyle="--",
           label=f"long-run mean = {btc_rv30.mean():.2f}")
ax.set_ylabel("Annualised volatility (rv_30)")
ax.legend(fontsize=9)
titled(ax, "BTC 30-day realised volatility over time",
       "Volatility clusters into regimes -- calm and stressed periods alternate")

fig.tight_layout()
save(fig, "00_btc_returns_vol.png"); plt.show()

print(f"\nBTC log returns: mean={mu:.5f}, std={sigma:.4f}, "
      f"min={btc_lr.min():.4f}, max={btc_lr.max():.4f}")
print(f"BTC rv_30: long-run mean={btc_rv30.mean():.3f}, "
      f"range [{btc_rv30.min():.3f}, {btc_rv30.max():.3f}]")
print(f"Implied typical daily move (long-run mean vol): "
      f"{btc_rv30.mean() / np.sqrt(365) * 100:.2f}% (1 std dev)")

# %% [markdown]
# The histogram shows the characteristic shape of crypto returns: a tall narrow peak around zero (most days are small moves) and visible tail weight (occasional very large moves in both directions). The dashed vertical lines mark plus and minus one sample standard deviation; the proportion of bars falling outside those lines is the empirical tail-heaviness check that Module 2 formalises with kurtosis (how much weight sits in the tails).
#
# The volatility time-series confirms that `rv_30` is not a flat line: crypto markets cycle through compressed (calm) and elevated (stressed) vol regimes, often switching abruptly. A long-run mean around 50--55 % annualised is consistent with BTC over this period (as printed above); peaks during market dislocations can reach or exceed 100 %. This regime structure is why a single static vol number is a poor risk estimate, and why rolling estimates like `rv_30` exist in the gold layer rather than a single scalar.
#
# > **What to look for.** In the histogram: the tails extending well beyond the ±1σ markers
# > (more than about 32 % of data should be outside them if tails are fat -- check with
# > `(btc_lr.abs() > sigma).mean()`). In the vol chart: clear regime differences visible
# > to the naked eye, with at least one period of substantially elevated vol. Both are
# > normal and expected; their absence would be the surprise worth investigating.

# %% [markdown]
# ## What you built, and what comes next
#
# You now have a small but genuine data platform: a free, keyless source feeding a bronze/silver/gold store that is **reproducible**, **incremental** and **idempotent**, and a working grasp of the discipline that data engineering exists to protect: **point-in-time honesty**. Every later module reads from this gold layer rather than re-fetching, so the whole handbook inherits one trustworthy source of truth.
#
# **Honest limits of this toy version.** A laptop-scale Parquet store is not a production platform. The real version of this pattern adds: a proper transaction log (Delta Lake) so concurrent writers do not corrupt the table; partition pruning and compaction so queries stay fast at billions of rows; an orchestrator (Airflow, Dagster) over the build steps; schema-evolution handling; and row versioning so corrections coexist with the as-published record instead of replacing it. The *discipline* is identical; only the machinery scales.
#
# **Next:** Module 1 takes this gold layer and does the proper market-data work (returns, realised volatility, rolling statistics), before Module 2 audits the same data for the gaps, outliers and survivorship traps a trusting analyst would otherwise miss.

# %% [markdown]
# ## Further reading and resources
#
# Grouped by topic, original sources first. Links were checked at the time of writing (June 2026); papers are cited with venue and year so they remain findable if a URL rots.
#
# **The medallion / lakehouse pattern**
# - Databricks, "What is a medallion architecture?", the canonical description of the
#   bronze/silver/gold convention this module miniaturises.
#   https://www.databricks.com/glossary/medallion-architecture
# - Armbrust, M. et al. (2020), "Delta Lake: High-Performance ACID Table Storage over
#   Cloud Object Stores", *Proceedings of the VLDB Endowment* 13(12), 3411-3424. The
#   transaction-log machinery the production version of this pipeline would stand on.
#   https://doi.org/10.14778/3415478.3415560
# - Armbrust, M., Ghodsi, A., Xin, R. and Zaharia, M. (2021), "Lakehouse: A New Generation
#   of Open Platforms that Unify Data Warehousing and Advanced Analytics", *CIDR 2021*.
#   The argument for one store serving both raw and analysis-ready data.
#
# **Data engineering fundamentals**
# - Kleppmann, M. (2017), *Designing Data-Intensive Applications*, O'Reilly. The standard
#   text on reliability, idempotence and exactly-once semantics; chapter 11 covers why
#   keyed, replayable logs beat mutable state.
# - Reis, J. and Housley, M. (2022), *Fundamentals of Data Engineering*, O'Reilly. The
#   lifecycle view: ingestion, storage, transformation, serving, exactly the arc of this
#   notebook at industrial scale.
# - Apache Parquet documentation (the storage format used by every layer here):
#   https://parquet.apache.org/docs/
# - pandas user guide (indexing, merging and time series machinery):
#   https://pandas.pydata.org/docs/
#
# **Point-in-time data, look-ahead bias and leakage**
# - Kaufman, S., Rosset, S. and Perlich, C. (2012), "Leakage in Data Mining: Formulation,
#   Detection, and Avoidance", *ACM Transactions on Knowledge Discovery from Data* 6(4).
#   The paper that gave data leakage its precise formulation.
#   https://doi.org/10.1145/2382577.2382579
# - López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley. Chapters
#   on purged cross-validation and backtest hygiene; the book-length version of section 6.
# - Bailey, D. H., Borwein, J. M., López de Prado, M. and Zhu, Q. J. (2014),
#   "Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on
#   Out-of-Sample Performance", *Notices of the American Mathematical Society* 61(5),
#   458-471. https://www.ams.org/notices/201405/rnoti-p458.pdf
#
# **The data source**
# - Binance spot API documentation (the free klines endpoint behind `src/data.py`),
#   including rate limits and pagination rules:
#   https://developers.binance.com/docs/binance-spot-api-docs

# %% [markdown]
# ## Recap
#
# **Point-in-time discipline is the most expensive lesson here -- a single day of look-ahead turns noise into apparent profit.** The bronze/silver/gold pipeline is the structural answer: reproducible, incremental, idempotent.
#
# Step by step, we: built the **medallion pattern** (bronze preserves, silver cleans, gold serves); proved **idempotence** on a toy table and then on the real pipeline; measured what the **watermark** saves and demonstrated an incremental fill; then spent the time the topic deserves on **point-in-time discipline**: a synthetic proof that one day of look-ahead turns noise into apparent profit, the crypto doors leakage walks through, and the design choices (append-only bronze, windowed transforms, lagged signals) that keep it out.
#
# If one section deserves a second read, make it section 6. Pipelines can be rebuilt; conclusions drawn from leaked backtests follow you around.
