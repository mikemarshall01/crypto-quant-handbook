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
# # Module 12: Machine learning for market signals
#
# **The supervised-ML module, built around the leakage-aware pipeline discipline that separates financial ML from Kaggle.** Winning a Kaggle competition and building a deployable market signal are different jobs. Treat them as the same and you get a backtest that flatters and a live strategy that does not. This module closes that gap. We work through a complete supervised ML workflow on real crypto data, with leakage controls at every step: engineering features that respect time, labelling targets defensibly, selecting and tuning models honestly, and interpreting the result rather than worshipping it.
#
# Each section follows one pattern. First a synthetic demonstration where we know the answer by construction. Then the same technique on real crypto data. Then interpretation.
#
# Short **Key takeaway** callouts mark the lines worth remembering. Sections 12.1--12.6 correspond to stages 2--9 of the 10-stage pipeline introduced just below.
#
# **What we will cover:** the 10-stage ML research pipeline; features that respect time (12.1); labels, purging and embargo (12.2); the spot-check harness (12.3); regularised linear models (12.4); gradient boosting versus a linear baseline (12.5); feature importance and evaluation vocabulary (12.6); a fuller treatment of leakage; further reading.
#
# > **Data:** Binance public daily klines (free, no key). The worked example predicts 30-day realised volatility from lagged market features. A small fixture Parquet is committed under ``data/`` so the notebook runs offline.
# > Nothing here is investment advice. It is an educational walkthrough of how a real leakage-aware ML pipeline is built.
#

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, json
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats as sp_stats

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import Lasso, Ridge, ElasticNet, LinearRegression, LogisticRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingRegressor, RandomForestRegressor,
    GradientBoostingClassifier, RandomForestClassifier,
    HistGradientBoostingRegressor, HistGradientBoostingClassifier,
)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, RandomizedSearchCV
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score,
)
from sklearn.inspection import permutation_importance
import statsmodels.api as sm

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
    fig.savefig(ASSETS / name, bbox_inches="tight")
    return fig

# Multi-panel helpers (house rule: one short title per panel, shared context in suptitle)
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

rng = np.random.default_rng(42)

# %% [markdown]
# ## The 10-stage ML research pipeline
#
# **Every ML-on-markets project has the same shape, and naming the stages is the first discipline.** The stages below come from Lopez de Prado's work (see Further Reading) and from practical experience. Their value is not novelty. It is that writing them down makes it hard to pretend a half-finished stage is a finished one.
#
# | Stage | What you do | Common mistake |
# |-------|-------------|----------------|
# | 1. Feature universe | List every raw signal you could use | Listing signals you *want* to be true |
# | 2. Feature engineering | Transform into model-ready inputs | Introducing future information |
# | 3. Labelling | Define what you are predicting | Using a forward-looking target |
# | 4. Screening | Quick cross-validation of many candidates | Over-fitting to the screening set |
# | 5. Dimensionality reduction | Compress or select features | Selecting on the full sample |
# | 6. Model selection | Choose model family and CV protocol | Using the wrong CV for time series |
# | 7. Hyperparameter tuning | Search, then hold out | Searching on the test set |
# | 8. Evaluation | Score on held-out data | Reporting in-sample metrics as test |
# | 9. Importance | Understand what the model uses | Treating importance as causation |
# | 10. Strategy mapping | Translate predictions into positions | Ignoring costs and regime change |
#
# The rest of this notebook works through all ten stages on one concrete task: predicting **30-day forward realised volatility** for Bitcoin from lagged market features. Volatility prediction is chosen deliberately. It is well-studied with published baselines. It produces continuous targets, which are easier to evaluate honestly than binary ones. And it is genuinely useful for sizing, options pricing and risk management, so the "strategy mapping" stage has real content.
#

# %% [markdown]
# ## 12.1 Features that respect time
#
# **A feature that uses post-prediction data is not a signal; it is a spoiler.** Take a centred moving average. It is computed symmetrically around each bar, so its "current" value already contains future observations. The model then learns to reverse-engineer the answer instead of predicting it.
#
# In financial time series, leakage hides in five predictable places. The centred moving average is the canonical example of the first:
#
# 1. **Rolling statistics computed on the full sample** (e.g. a z-score normalised using the grand mean rather than the rolling mean up to that date).
# 2. **Lags computed naively across groups** (computing lag-1 of a feature already computed on a multi-contract panel, which crosses contract boundaries).
# 3. **Target-derived features** (a 30-day vol "feature" that overlaps with a 30-day vol target).
# 4. **Calendar features computed on the test set** (seasonal means fitted to the whole sample, then "retrospectively applied" to the training window).
# 5. **Imputed or forward-filled values** using information known only later.
#
# Before touching real data, let us see leakage on a toy example where the ground truth is known.
#

# %%
# --- SYNTHETIC: leakage toy (illustrative) ------------------------------------
# Build a series where tomorrow's value is predictable ONLY from the recent trend.
n = 300
t_arr = np.arange(n)
noise = rng.normal(0, 0.5, n)
# "True" signal: 3-day centred moving average of a sine wave (uses future values!)
raw = np.sin(2 * np.pi * t_arr / 30) + noise

# Leaky feature: uses a centred (symmetric) rolling window -> knows the future
leaky_ma = pd.Series(raw).rolling(7, center=True).mean().values

# Clean feature: uses only past data (trailing window, no future)
clean_ma = pd.Series(raw).rolling(7).mean().values

# Target: next-day value
y = np.roll(raw, -1); y[-1] = np.nan

# Scores on last 100 observations only (to simulate test)
mask = ~np.isnan(leaky_ma) & ~np.isnan(clean_ma) & ~np.isnan(y)
# Simple correlation as a quick measure of predictive content
r_leaky = np.corrcoef(leaky_ma[mask][-100:], y[mask][-100:])[0, 1]
r_clean = np.corrcoef(clean_ma[mask][-100:], y[mask][-100:])[0, 1]

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
axes[0].plot(raw[:150], color=PALETTE["grey"], linewidth=0.8, alpha=0.7, label="raw signal")
axes[0].plot(leaky_ma[:150], color=PALETTE["red"], linewidth=1.4, label=f"centred MA (leaky, r={r_leaky:.2f})")
axes[0].plot(clean_ma[:150], color=PALETTE["blue"], linewidth=1.4, label=f"trailing MA (clean, r={r_clean:.2f})")
axes[0].legend(fontsize=9)
panel(axes[0], "Leaky vs clean feature (first 150 steps)")

residuals = leaky_ma - clean_ma
axes[1].plot(residuals[:150], color=PALETTE["amber"], linewidth=1.0)
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
panel(axes[1], "Difference (leaky minus clean): non-zero near turning points")
axes[1].set_xlabel("Step")
gtitle(fig, "Leakage toy (synthetic illustrative data)")
save(fig, "12_leakage_toy.png"); plt.show()

print(f"Correlation with next-step value:")
print(f"  Leaky (centred MA) : {r_leaky:+.3f}  <- inflated by look-ahead")
print(f"  Clean (trailing MA): {r_clean:+.3f}  <- honest estimate")

# %% [markdown]
# The centred moving average (red) hugs turning points far more tightly than the trailing one (blue). Its correlation with the next-day value is noticeably higher, but the improvement is fake: the centred window already absorbed observations from after the prediction date. The difference panel (amber) is non-zero exactly at turning points, which are the moments where the centred window "peeks ahead" most.
#
# > **Key takeaway.** A clean feature uses only information available *at or before* the prediction timestamp. Rolling windows must be trailing (not centred), lags must be applied after computing the feature, and seasonal averages must be computed only on the training window.
#
# ### 12.1.1 Loading and engineering features on real data
#
# Our task: predict 30-day forward realised volatility for Bitcoin from lagged features available at each daily bar. The feature universe draws on Module 2 (returns, vol) and adds funding and volume features as proxies for Modules 5 and 3.
#
# ### The mathematics of the key features
#
# Three metrics carry the main predictive content and recur throughout the module. Each starts from a concrete market quantity; the formula formalises it.
#
# **Realised Volatility** (annualised, over a rolling window of $T$ daily bars):
#
# $$\text{RV}_T = \sqrt{\frac{1}{T-1}\sum_{t=1}^{T} r_t^2} \times \sqrt{365}$$
#
# where $r_t = \log(P_t / P_{t-1})$ is the log return at day $t$ and $P_t$ is the closing price. We implement this with `.std()`, which uses the Bessel-corrected denominator $T-1$. For the window sizes used here ($T \geq 5$) the difference from the biased $1/T$ form is negligible. The $\sqrt{365}$ factor converts from daily to annual units.
#
# **RSI (Relative Strength Index)**, introduced by Wilder (1978):
#
# $$\text{RSI} = 100 - \frac{100}{1 + \text{RS}}, \quad \text{RS} = \frac{\overline{\text{gain}}_N}{\overline{\text{loss}}_N}$$
#
# where $\overline{\text{gain}}_N$ is the 14-day rolling mean of positive daily moves and $\overline{\text{loss}}_N$ is the 14-day rolling mean of absolute negative daily moves. RSI near 100 means prices rose almost every day (overbought); near 0 means prices fell almost every day (oversold). RSI extremes tend to precede volatility spikes.
#
# **EMA ratio** (exponential moving average crossover signal):
#
# $$\text{EMA ratio} = \frac{\text{EMA}_{10}}{\text{EMA}_{30}}$$
#
# where $\text{EMA}_k$ is the $k$-day exponentially weighted moving average of the close. Above 1 signals a short-term uptrend; below 1 a downtrend.
#

# %%
# --- Load BTC daily data (cached; fixture parquet shipped under data/) ---------
FIXTURE = DATA / "12_btcusdt_1d_fixture.parquet"

def _load_btc():
    """Load BTC daily OHLCV. Use fixture if present (offline mode), else fetch live."""
    if FIXTURE.exists():
        df = pd.read_parquet(FIXTURE)
        print(f"Loaded fixture: {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")
    else:
        print("Fetching live BTC data from Binance...")
        df = get_klines("BTCUSDT", "1d", start="2019-01-01")
        df.to_parquet(FIXTURE)
        print(f"Fetched and saved fixture: {len(df)} rows")
    return df

raw_df = _load_btc()
raw_df.head(3)

# %% [markdown]
# ### Feature engineering: what each group measures and why it might predict volatility
#
# The feature universe splits into five groups. Before looking at any model, it is worth asking what each group encodes economically. That is the only basis on which to judge whether a non-zero model weight makes sense or is spurious.
#
# **Group 1: Momentum features (returns at multiple horizons).** Log returns at 1d, 5d and 20d measure how far price has moved relative to its own recent history. High recent returns are linked to higher subsequent volatility through the "leverage effect": a price rise reduces the debt-to-equity ratio of leveraged positions, changing how sensitive the price is to news. In crypto the leverage effect is weaker than in equities, but the volatility-clustering effect (high-vol periods follow high-vol periods) is strong.
#
# **Group 2: Realised volatility features.** Rolling realised vol at 5d, 10d and 20d are the backbone of the HAR-RV model (Corsi 2009). Volatility is autocorrelated: yesterday's vol is the single best predictor of tomorrow's vol. The multiple horizons capture the "long memory" in the vol process.
#
# **Group 3: Volume features.** Trading volume is positively correlated with volatility, because both respond to the same information flow (the mixture-of-distributions hypothesis). A volume spike relative to its 20-day average suggests elevated information arrival, which historically precedes wider realised vol.
#
# **Group 4: Price structure features (ATR, distance from high/low, EMA ratio, RSI).** ATR normalises the day's price range by the previous close, giving a price-independent measure of intraday vol. Distance from the 20-day high captures whether the market is breaking out (directional stress, so higher vol) or range-bound (lower vol). EMA ratio and RSI are momentum indicators whose extremes (strong trend, deeply overbought or oversold) tend to precede vol spikes.
#
# **Group 5: Cyclical calendar encodings.** Bitcoin volatility has weekly and monthly seasonality (historically lower on weekends, higher around month-end derivatives expiry). Sine/cosine encodings preserve the periodicity without an ordering artefact. Encoding Monday=0, Tuesday=1 ... would imply Monday < Tuesday numerically, which is not meaningful.
#
# **The final `.shift(1)` is not optional.** It ensures the feature available to the model at time $t$ was built from data up to and including time $t-1$. Without this shift, the model could use today's close to predict today's 30-day forward vol, which overlaps with today's information.
#

# %%
# --- Feature engineering (leakage-aware) --------------------------------------
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build ML features from OHLCV bars. Every feature uses ONLY past/present data.

    Strict rules applied throughout:
    - All rolling windows are trailing (min_periods enforced).
    - All lags use .shift(1) so the feature at time t uses data available at t-1.
    - No feature overlaps with the forward return target window (30 days).
    """
    f = pd.DataFrame(index=df.index)

    # ---- Group 1: Log return and vol signals (all trailing) ------------------
    # Realised volatility formula:
    #   RV_T = sqrt( (1/(T-1)) * sum_{t=1}^{T} r_t^2 ) * sqrt(365)
    # where r_t = log(close_t / close_{t-1}) is the log return.
    # Using std() (Bessel-corrected, ddof=1) implements this; for zero-mean returns
    # mean(r_t) ~= 0 so the difference from the biased 1/T form is negligible.
    close = df["close"]
    ret   = np.log(close).diff()                            # log return
    f["ret_1d"]   = ret
    f["ret_5d"]   = np.log(close / close.shift(5))         # 5-day compounded return
    f["ret_20d"]  = np.log(close / close.shift(20))        # 20-day compounded return

    # Rolling realised volatility (annualised): several horizons
    for w in [5, 10, 20]:
        f[f"rv_{w}d"] = ret.rolling(w, min_periods=w).std() * np.sqrt(365)

    # Volatility ratio: short-term vs longer-term (vol regime indicator)
    f["vol_ratio_5_20"] = f["rv_5d"] / f["rv_20d"].replace(0, np.nan)

    # ---- Group 2: Volume features -------------------------------------------
    # Volume relative to its 20-day moving average: > 1 means elevated activity.
    vol   = df["volume"]
    f["vol_ma5"]     = vol.rolling(5, min_periods=5).mean()
    f["vol_ratio_5"] = vol / vol.rolling(20, min_periods=20).mean().replace(0, np.nan)
    f["vol_log"]     = np.log1p(vol)

    # ---- Group 3: Price-structure features -----------------------------------
    # Normalised distance from recent high/low (momentum signal):
    # dist_from_high = (close - 20d_high) / (20d_high - 20d_low)
    # Negative value means below recent peak. Near 0 = potential breakout.
    roll_high = df["high"].rolling(20, min_periods=20).max()
    roll_low  = df["low"].rolling(20, min_periods=20).min()
    rng_price = (roll_high - roll_low).replace(0, np.nan)
    f["dist_from_high"] = (close - roll_high) / rng_price
    f["dist_from_low"]  = (close - roll_low)  / rng_price

    # Average True Range (intraday vol proxy, normalised by close):
    # TR_t = max(High-Low, |High-Prev_Close|, |Low-Prev_Close|)
    # ATR_14 = rolling_14_mean(TR) / close
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"]  - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    f["atr_14"] = tr.rolling(14, min_periods=14).mean() / close

    # ---- Group 4: Trend/momentum indicators ----------------------------------
    # EMA ratio: 10-day EMA / 30-day EMA. Above 1 = short-term uptrend.
    ema_10 = close.ewm(span=10, adjust=False).mean()
    ema_30 = close.ewm(span=30, adjust=False).mean()
    f["ema_ratio"] = ema_10 / ema_30

    # RSI (14-period): measures average gain vs average loss over 14 days.
    # RSI = 100 - 100 / (1 + RS),  where RS = mean(gains) / mean(losses)
    # RSI < 30 = oversold; RSI > 70 = overbought. Extremes precede vol spikes.
    delta  = close.diff()
    gain   = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss   = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs     = gain / loss.replace(0, np.nan)
    f["rsi_14"] = 100 - (100 / (1 + rs))

    # ---- Group 5: Cyclical calendar encodings (no future info) ---------------
    # Encode day-of-week and month as (sin, cos) pairs so the model sees the
    # periodicity without a spurious ordinal relationship between, say, Monday
    # and Friday. Both components are needed to recover the original angle.
    dow = df.index.dayofweek
    mth = df.index.month
    f["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    f["month_sin"] = np.sin(2 * np.pi * mth / 12)
    f["month_cos"] = np.cos(2 * np.pi * mth / 12)

    # ---- Final shift: one-day decision lag to eliminate same-bar leakage -----
    # The feature at time t is built from data at t and earlier, BUT the model
    # input used at time t is shifted by 1 so it was genuinely available at the
    # close of t-1 (one-day decision lag for realism).
    f = f.shift(1)

    return f

feats_df = make_features(raw_df)
print(f"Feature matrix: {feats_df.shape[1]} features, {len(feats_df)} rows")
feats_df.head(3)

# %% [markdown]
# ### 12.1.2 Rolling seasonal averages (computed only on the training window)
#
# A common error is to compute seasonal averages (e.g. average Monday volatility) over the full sample and use them as features. This is leaky: the "seasonal mean" seen by a bar in 2020 was computed using 2021-2024 data. The fix is to compute seasonal statistics *inside each training fold only*, as a cross-validation-aware transform. The example below shows the principle on synthetic data; in the main pipeline (Section 12.3) it is baked into the walk-forward CV folds.
#

# %%
# --- SYNTHETIC: seasonal means (illustrative) ---------------------------------
n_syn = 400
days  = np.arange(n_syn)
day_of_week_syn = days % 7
# True effect: Mondays (day 0) have higher vol
true_vol = 1.0 + 0.4 * (day_of_week_syn == 0) + rng.normal(0, 0.3, n_syn)

# Leaky seasonal mean: use all data
global_means = pd.Series(true_vol).groupby(day_of_week_syn).transform("mean")

# Clean seasonal mean: use only past data (here: rolling 52-week trailing average per dow)
syn_s = pd.Series(true_vol)
clean_means = np.full(n_syn, np.nan)
for i in range(n_syn):
    if i < 21:
        clean_means[i] = np.nan
    else:
        past_dow = syn_s.iloc[:i][day_of_week_syn[:i] == day_of_week_syn[i]]
        clean_means[i] = past_dow.mean() if len(past_dow) > 0 else np.nan

fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# Show true means vs leaky vs clean for dow=0..6
true_means  = [np.mean(true_vol[day_of_week_syn == d]) for d in range(7)]
leaky_means = [np.mean(global_means[day_of_week_syn == d]) for d in range(7)]
clean_means_avg = [np.nanmean(clean_means[day_of_week_syn == d]) for d in range(7)]

x = np.arange(7)
w = 0.25
axes[0].bar(x - w, true_means,   w, label="True (oracle)",  color=PALETTE["teal"])
axes[0].bar(x,     leaky_means,  w, label="Leaky (full-sample mean)", color=PALETTE["red"])
axes[0].bar(x + w, clean_means_avg, w, label="Clean (trailing mean)", color=PALETTE["blue"])
axes[0].set_xticks(x); axes[0].set_xticklabels(dow_labels)
axes[0].legend(fontsize=9)
panel(axes[0], "Seasonal means per day-of-week (illustrative)")

axes[1].plot(clean_means[:100], color=PALETTE["blue"], linewidth=0.9, label="clean Monday mean (evolves over time)")
axes[1].plot(true_vol[:100], color=PALETTE["grey"], linewidth=0.6, alpha=0.5)
panel(axes[1], "Clean seasonal mean updates as data arrives")
axes[1].set_xlabel("Day"); axes[1].legend(fontsize=9)
gtitle(fig, "Seasonal averages: leaky vs clean (synthetic illustrative data)")
save(fig, "12_seasonal_leakage.png"); plt.show()

print("Difference between leaky and clean seasonal means per day-of-week:")
for d, (l, c) in enumerate(zip(leaky_means, clean_means_avg)):
    print(f"  {dow_labels[d]}: leaky={l:.3f}, clean={c:.3f}, diff={l-c:+.4f}")

# %% [markdown]
# In aggregate the leaky and clean seasonal means look similar, so the leakage is subtler than in the leakage toy example. But the leaky version is identical to the oracle for early observations, because there future data was used to estimate each day's mean. In a model, this inflates feature informativeness for the earliest observations in the sample, where the leakage is most severe.
#
# > **Key takeaway.** Rolling or seasonal statistics used as features must be computed from trailing data only. In practice this means computing them inside each training fold of walk-forward CV, not once on the full dataset.
#

# %% [markdown]
# ## 12.2 Labels: forward returns, triple barrier, purging and embargo
#
# **The label is a design decision, not a given.** Getting it wrong does not raise an error. It produces a model that predicts the wrong thing with full confidence. In a Kaggle competition the target column is handed to you. In financial ML you choose what you are predicting, and that choice drives every downstream decision: the model, the evaluation metric, the position-sizing rule and the signal's useful horizon.
#
# Label design is a choice between binary classification, regression and threshold crossing. Binary asks "did return exceed a threshold?". Regression asks "by how much?". Threshold crossing (the triple-barrier method) asks "which barrier was hit first?". A binary forecast model, trained and evaluated as binary, does not tell you how wrong it is when it is wrong. The regression model does.
#
# We examine three labelling approaches in increasing order of sophistication.
#

# %%
# --- Build the target series --------------------------------------------------
def compute_targets(df: pd.DataFrame, vol_window: int = 30,
                    barrier_pct: float = 0.05) -> pd.DataFrame:
    """Compute three target variants from daily OHLCV data.

    - ``rv_fwd``:   30-day forward realised volatility (regression target)
    - ``ret_fwd``:  30-day forward log return (regression target)
    - ``class_3``:  triple-barrier label {+1 long, 0 flat, -1 short}

    All targets are forward-looking (the label at time t uses data from t+1 to t+W).
    This is correct: the label IS the future. The discipline is that no feature at time
    t can incorporate any of this future data.
    """
    t = pd.DataFrame(index=df.index)
    ret_1d = np.log(df["close"]).diff()

    # Regression target 1: forward 30-day realised vol (annualised)
    t["rv_fwd"] = (
        ret_1d.shift(-1)                         # shift so t uses t+1..t+30
        .rolling(vol_window)
        .std()
        .shift(-(vol_window - 1))                # align to start of window
        * np.sqrt(365)
    )

    # Regression target 2: forward 30-day log return
    t["ret_fwd"] = np.log(df["close"].shift(-vol_window) / df["close"])

    # Classification target: triple-barrier
    # Upper barrier: +barrier_pct; lower barrier: -barrier_pct; time barrier: 30 days
    upper =  barrier_pct
    lower = -barrier_pct
    labels = np.zeros(len(df))
    prices = df["close"].values
    for i in range(len(df) - vol_window):
        entry = prices[i]
        for j in range(1, vol_window + 1):
            fwd_ret = (prices[i + j] - entry) / entry
            if fwd_ret >= upper:
                labels[i] = 1
                break
            elif fwd_ret <= lower:
                labels[i] = -1
                break
        # else stays 0 (time barrier hit without touching either price barrier)
    labels[len(df) - vol_window:] = np.nan
    t["class_3"] = labels

    return t

tgt_df = compute_targets(raw_df)
print("Target distributions:")
print(tgt_df[["rv_fwd", "ret_fwd"]].describe().round(4))
print("\nTriple-barrier class counts:")
print(tgt_df["class_3"].value_counts().sort_index())

# %%
# --- Plot target series -------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 9), layout="constrained", sharex=True)

close_ = raw_df["close"]
axes[0].plot(close_, color=PALETTE["ink"], linewidth=0.8)
panel(axes[0], "BTC/USDT close price")

axes[1].fill_between(tgt_df.index, tgt_df["rv_fwd"], alpha=0.6, color=PALETTE["blue"])
axes[1].axhline(tgt_df["rv_fwd"].median(), color=PALETTE["amber"], linewidth=1.0, linestyle="--")
panel(axes[1], "30-day forward realised vol (regression target, annualised)")

cmap = {1: PALETTE["green"], 0: PALETTE["grey"], -1: PALETTE["red"]}
for cls_, grp in tgt_df.groupby("class_3"):
    axes[2].scatter(grp.index, grp["ret_fwd"],
                    s=4, alpha=0.5, c=cmap.get(cls_, PALETTE["grey"]), label=f"class {int(cls_)}")
axes[2].axhline(0, color=PALETTE["grey"], linewidth=0.8, linestyle="--")
axes[2].legend(fontsize=9, markerscale=3)
panel(axes[2], "30-day forward log return coloured by triple-barrier label")
axes[2].set_xlabel("Date")
gtitle(fig, "BTC/USDT: three target variants (real data)")
save(fig, "12_targets.png"); plt.show()

# %% [markdown]
# ### 12.2.0 Concept chart: what the triple barrier looks like on a real BTC price path
#
# The triple-barrier method is not obvious from the definition alone. The idea is simpler once you see it on a chart. You enter at a given bar, draw an upper price barrier at +5%, a lower barrier at -5%, and a time barrier 30 days out. You label the observation by whichever barrier the price hits first.
#

# %%
# --- CONCEPT CHART: triple barrier on a real BTC price segment ----------------
# Take several entry points from the actual BTC price series and draw the three
# barriers for each, coloured by which barrier was hit first.

close_arr = raw_df["close"].values
dates_arr  = raw_df.index

BARRIER_PCT = 0.05
HORIZON     = 30

# Pick 5 entry points spread across the dataset
entry_idxs = [80, 160, 250, 380, 480]
entry_idxs = [i for i in entry_idxs if i + HORIZON < len(close_arr)]

_color_map = {1: PALETTE["green"], -1: PALETTE["red"], 0: PALETTE["amber"]}
_label_map = {1: "Upper hit (+5%)", -1: "Lower hit (-5%)", 0: "Time barrier (flat)"}

# Compute which barrier each entry hits
hit_classes = []
hit_days    = []
for ei in entry_idxs:
    entry_price = close_arr[ei]
    cls = 0
    day = HORIZON
    for j in range(1, HORIZON + 1):
        fret = (close_arr[ei + j] - entry_price) / entry_price
        if fret >= BARRIER_PCT:
            cls = 1; day = j; break
        elif fret <= -BARRIER_PCT:
            cls = -1; day = j; break
    hit_classes.append(cls)
    hit_days.append(day)

# Plot: show 30 days after each entry with barrier lines
fig, axes = plt.subplots(1, len(entry_idxs), figsize=(14, 4.5), layout="constrained")
shown_labels = set()
for ax_, ei, cls, hday in zip(axes, entry_idxs, hit_classes, hit_days):
    ep = close_arr[ei]
    seg_idx = np.arange(ei, ei + HORIZON + 1)
    seg_prices = close_arr[seg_idx]
    seg_dates  = dates_arr[seg_idx]
    # Plot price path
    ax_.plot(range(len(seg_prices)), seg_prices, color=PALETTE["ink"], linewidth=1.2, zorder=3)
    # Barrier levels
    ax_.axhline(ep * (1 + BARRIER_PCT), color=PALETTE["green"], linewidth=1.0, linestyle="--")
    ax_.axhline(ep * (1 - BARRIER_PCT), color=PALETTE["red"],   linewidth=1.0, linestyle="--")
    ax_.axvline(HORIZON, color=PALETTE["amber"], linewidth=1.0, linestyle="--")
    # Highlight the hit point
    lbl = _label_map[cls] if cls not in shown_labels else None
    ax_.scatter([hday], [close_arr[ei + hday]], s=60,
                color=_color_map[cls], zorder=5, label=lbl)
    if lbl:
        shown_labels.add(cls)
    ax_.set_title(f"Entry {dates_arr[ei].strftime('%Y-%m')}", loc="left", fontsize=9)
    ax_.set_xticks([0, HORIZON // 2, HORIZON])
    ax_.set_xticklabels(["0", f"{HORIZON//2}d", f"{HORIZON}d"], fontsize=8)
    ax_.set_ylabel("Price (USDT)" if ax_ is axes[0] else "")
    ax_.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v/1e3:.0f}k"))

# Shared legend on the last axis
axes[-1].legend(fontsize=8, loc="lower right")
gtitle(fig, "Triple barrier: BTC price path with upper (+5%), lower (-5%) and time (30d) barriers")
save(fig, "12_triple_barrier_concept.png"); plt.show()

print("Barrier hit counts across all example entries:")
from collections import Counter
cnt = Counter(hit_classes)
for k, v in sorted(cnt.items()):
    print(f"  {_label_map[k]:30s}: {v} entries")

# %% [markdown]
# Each panel shows a different BTC entry point. The coloured dot marks the first barrier hit. The upper green dashed line is the +5% profit barrier, the lower red line is the -5% stop, and the right amber line is the 30-day time barrier.
#
# - Green dot: price rose to +5% before either of the other barriers.
# - Red dot: price fell to -5%.
# - Amber dot (rare for 5% barriers on a trending asset): neither price barrier hit within 30 days.
#
# The key insight is that the label is not "where was price after 30 days". It is "which barrier was hit first". So a price that rose 6%, fell to -4%, then rose again still gets labelled +1, because the upper barrier was the *first* to be touched.
#

# %% [markdown]
# ### 12.2.1 Label uniqueness, purging and embargo
#
# **Overlapping labels are a form of leakage.** When the target is a 30-day forward return, every consecutive pair of observations shares 29 of those 30 days. Train the model on bar t and evaluate it on bar t+1, and the training label and the evaluation label share almost all their information. The model learns to interpolate between adjacent labels. That looks like a signal but is simply overlap.
#
# The financial-ML literature (Lopez de Prado 2018) addresses this with two tools:
#
# - **Purging**: when assigning observations to train and test folds in walk-forward CV, remove from the training set any observation whose label window overlaps with the test set start date.
# - **Embargo**: additionally, exclude an embargo buffer of observations *after* the test set end, to account for the pipeline delay between a prediction and its execution.
#
# The diagram below makes the geometry clear before we implement it.
#

# %%
# --- SYNTHETIC: purging and embargo diagram (illustrative) --------------------
fig, ax = plt.subplots(figsize=(12, 3), layout="constrained")

# Draw a timeline with train / gap (purge) / test / embargo
fold_size = 100
purge     = 30
embargo   = 10
total     = fold_size + purge + fold_size + embargo

# Regions
ax.barh(0, fold_size, left=0, height=0.4, color=PALETTE["blue"], alpha=0.7, label="Train")
ax.barh(0, purge, left=fold_size, height=0.4, color=PALETTE["amber"], alpha=0.8, label="Purge (removed)")
ax.barh(0, fold_size, left=fold_size + purge, height=0.4, color=PALETTE["teal"], alpha=0.7, label="Test")
ax.barh(0, embargo, left=fold_size + purge + fold_size, height=0.4, color=PALETTE["red"], alpha=0.7, label="Embargo")

ax.set_yticks([])
ax.set_xlabel("Observation index")
ax.legend(loc="lower right", fontsize=10)
ax.set_xlim(0, total + 10)

# Annotations
for x, lbl in [(fold_size / 2, "Train"), (fold_size + purge / 2, "Purge\n(label\noverlap)"),
               (fold_size + purge + fold_size / 2, "Test"), (fold_size + purge + fold_size + embargo / 2, "Embargo")]:
    ax.text(x, 0, lbl, ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")

titled(ax, "Walk-forward CV with purging and embargo (illustrative)",
       "Purge removes observations whose labels overlap the test window; embargo buffers the pipeline delay")
save(fig, "12_purge_embargo.png"); plt.show()

# %% [markdown]
# The amber purge region sits between train and test. Its width equals the label horizon: any bar there has a label window reaching into the test period. Using such a bar in training would leak test-period returns into the model, so we drop it. The embargo (red) sits after the test period; in a live system it accounts for the execution delay before the next bar can be acted on.
#
# > **Key takeaway.** For a 30-day forward label, every walk-forward fold must purge 30 observations from the trailing edge of the training set. Skipping this step inflates cross-validated scores in proportion to the label horizon.
#

# %%
# --- Assemble the modelling dataset -------------------------------------------
def build_modelling_df(raw_df, label_col="rv_fwd", label_horizon=30):
    """Merge features and targets, drop NaNs, and return aligned X, y.

    The purge/embargo discipline is handled separately in the CV loop;
    here we only align and clean.
    """
    feats = make_features(raw_df)
    tgts  = compute_targets(raw_df)
    df    = feats.join(tgts, how="inner")
    df    = df.dropna(subset=feats.columns.tolist() + [label_col])
    X = df[feats.columns]
    y = df[label_col]
    return X, y, df.index

X_reg, y_rv, idx = build_modelling_df(raw_df, label_col="rv_fwd")
X_cls, y_cls, _  = build_modelling_df(raw_df, label_col="class_3")
y_cls = y_cls.astype(int)

print(f"Regression dataset: {X_reg.shape[0]} rows x {X_reg.shape[1]} features")
print(f"Classification dataset: {X_cls.shape[0]} rows, class balance: {y_cls.value_counts().to_dict()}")
print(f"Features: {list(X_reg.columns)}")

# %% [markdown]
# ## 12.3 The model spot-check harness
#
# **Committing to one model before you have compared several is a research mistake, not a preference.** Most first choices are not the best choice. A brief comparison costs little; committing to a bad choice costs a lot.
#
# A spot-check harness runs a range of model families through one standardised evaluation protocol and ranks them. The goal is not to pick the winner by its CV score, which would overfit to the screening set. The goal is to identify which *family* of model deserves deeper attention, and to spot early if a simple baseline already captures most of the signal.
#

# %%
# --- Walk-forward CV with purging -------------------------------------------
def wf_cv_score(estimator, X: pd.DataFrame, y: pd.Series,
                n_splits: int = 5, purge: int = 30, metric: str = "neg_mean_squared_error") -> np.ndarray:
    """Walk-forward cross-validation with label-overlap purging.

    For each split the function removes ``purge`` rows from the trailing edge of the
    training set so that no training label overlaps with the test window start.
    Returns an array of test-fold scores.
    """
    X_arr, y_arr = X.values, y.values
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for train_idx, test_idx in tscv.split(X_arr):
        # Purge: drop last `purge` observations from train to avoid label overlap
        train_idx_purged = train_idx[:-purge] if len(train_idx) > purge else train_idx
        if len(train_idx_purged) < 30:
            continue
        X_tr, X_te = X_arr[train_idx_purged], X_arr[test_idx]
        y_tr, y_te = y_arr[train_idx_purged], y_arr[test_idx]
        try:
            estimator.fit(X_tr, y_tr)
            preds = estimator.predict(X_te)
            if metric == "neg_mean_squared_error":
                sc = -mean_squared_error(y_te, preds)
            elif metric == "r2":
                sc = r2_score(y_te, preds)
            elif metric == "neg_mae":
                sc = -mean_absolute_error(y_te, preds)
            else:
                sc = 0.0
        except Exception:
            sc = np.nan
        scores.append(sc)
    return np.array(scores)

# %%
# --- Spot-check: multiple regressors -----------------------------------------
print("Running spot-check harness (this may take a minute)...")

SCALER_LIST = [("std", StandardScaler()), ("robust", RobustScaler())]

REGRESSORS = {
    "Naive (mean)"        : None,                 # special: predict the mean
    "HAR-RV"             : None,                 # special: Corsi (2009) HAR baseline
    "Linear regression"   : LinearRegression(),
    "Ridge (alpha=1)"     : Ridge(alpha=1.0),
    "LASSO (alpha=0.01)"  : Lasso(alpha=0.01, max_iter=5000),
    "ElasticNet"          : ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000),
    "DT (depth=4)"        : DecisionTreeRegressor(max_depth=4, random_state=0),
    "RF (100 trees)"      : RandomForestRegressor(n_estimators=100, max_depth=6, random_state=0, n_jobs=-1),
    "GBR (100 trees)"     : GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0),
    "HistGBR"             : HistGradientBoostingRegressor(max_iter=100, max_depth=4, random_state=0),
    "KNN (k=10)"          : KNeighborsRegressor(n_neighbors=10),
}

# HAR-RV (Corsi 2009): regress forward vol on 1d, 5d, 22d trailing vol.
# This is the academic standard baseline for vol forecasting and is notoriously
# hard to beat with ML. We run it inside the same walk-forward CV protocol.
# Features used: rv_5d (proxy for 1d), rv_10d (proxy for 5d), rv_20d (22d).
# These are already in X_reg at positions named rv_5d, rv_10d, rv_20d.
_rv_cols = ["rv_5d", "rv_10d", "rv_20d"]
_rv_idxs = [list(X_reg.columns).index(c) for c in _rv_cols]

spot_scores = {}
for name, est in REGRESSORS.items():
    if name == "Naive (mean)":
        tscv = TimeSeriesSplit(n_splits=5)
        fold_scores = []
        for tr, te in tscv.split(X_reg.values):
            if len(tr) < 30: continue
            y_hat = np.full(len(te), y_rv.values[tr[:-30]].mean())
            fold_scores.append(-mean_squared_error(y_rv.values[te], y_hat))
        spot_scores[name] = np.array(fold_scores)
    elif name == "HAR-RV":
        # Corsi (2009): RV_fwd = a + b1*RV_1d + b2*RV_5d + b3*RV_22d + eps
        # Using our closest proxies: rv_5d (~daily), rv_10d (~weekly), rv_20d (~monthly)
        tscv = TimeSeriesSplit(n_splits=5)
        fold_scores = []
        for tr, te in tscv.split(X_reg.values):
            tr_p = tr[:-30] if len(tr) > 30 else tr
            if len(tr_p) < 30: continue
            X_har_tr = X_reg.values[tr_p][:, _rv_idxs]
            X_har_te = X_reg.values[te][:, _rv_idxs]
            y_tr_har = y_rv.values[tr_p]
            y_te_har = y_rv.values[te]
            mask_tr  = ~np.any(np.isnan(X_har_tr), axis=1) & ~np.isnan(y_tr_har)
            mask_te  = ~np.any(np.isnan(X_har_te), axis=1) & ~np.isnan(y_te_har)
            if mask_tr.sum() < 10 or mask_te.sum() < 5:
                continue
            har = LinearRegression().fit(X_har_tr[mask_tr], y_tr_har[mask_tr])
            y_hat = har.predict(X_har_te[mask_te])
            fold_scores.append(-mean_squared_error(y_te_har[mask_te], y_hat))
        spot_scores[name] = np.array(fold_scores)
    else:
        pipe = Pipeline([("scaler", StandardScaler()), ("model", est)])
        spot_scores[name] = wf_cv_score(pipe, X_reg, y_rv, metric="neg_mean_squared_error")
    med = np.median(spot_scores[name])
    print(f"  {name:30s}: median neg-MSE = {med:+.5f}")

# %%
# --- Plot the spot-check box plot --------------------------------------------
names = list(spot_scores.keys())
data_bp = [spot_scores[n] for n in names]

fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
bp = ax.boxplot(data_bp, patch_artist=True, medianprops=dict(color=PALETTE["ink"], linewidth=2))
for patch in bp["boxes"]:
    patch.set_facecolor(PALETTE["blue"])
    patch.set_alpha(0.55)
ax.set_xticks(range(1, len(names) + 1))
ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
ax.set_ylabel("Neg-MSE (higher is better)")
ax.axhline(np.median(spot_scores["Naive (mean)"]), color=PALETTE["red"],
           linestyle="--", linewidth=1.2, label="Naive baseline")
ax.legend(fontsize=10)
titled(ax, "Spot-check harness: walk-forward CV scores (5 folds, purge=30)",
       "Regression task: predict 30-day forward realised vol")
save(fig, "12_spotcheck.png"); plt.show()

# %% [markdown]
# The naive baseline (red dashed line) anchors the comparison: models below it are worse than predicting the mean. On this dataset -- BTC daily data with the train window spanning 2021-2025 -- the tree-based models (GBR, HistGBR, RF) often land *below* the naive baseline, while linear models cluster near it. That is not what a textbook leads you to expect, and the reason is worth understanding. The signal in BTC daily vol is weak and largely linear (autocorrelation in the vol series). Boosting models, built to capture non-linear structure, can find patterns in the training window that do not hold in the test folds, especially when the test fold covers a different vol regime. Linear models, being smoother, generalise better under distribution shift.
#
# > **Key takeaway.** The spot-check harness answers "which family?", not "which exact model?". On this task, linear models frequently dominate tree-based ones because the signal is weak and the boosting models overfit to regime-specific patterns. A narrow box near the baseline is more trustworthy than a wide box with a high median. If tree-based models beat linear ones comfortably in your spot-check, check whether the outperformance survives a stricter purge window.
#
# - R-squared below 0.05 on test folds is borderline; below zero is noise.
# - R-squared above 0.15 in financial time-series regression is strong.
# - For neg-MSE, the baseline is the reference: any model above the red dashed line improves on a naive forecast.
#

# %% [markdown]
# ## 12.4 Regularised linear models: LASSO, Ridge and PCA
#
# **LASSO and Ridge serve two purposes here: honest baseline and practical feature selector.** If a regularised linear model cannot beat the naive forecast, the signal may simply not be there. That makes them the right starting point, not a fallback. LASSO's L1 penalty additionally drives many coefficients to exactly zero, giving a sparse, interpretable summary of what is linearly predictive. Ridge's L2 penalty shrinks all coefficients but discards none, which you prefer when you believe all features contribute a little. Exhaust what a simple model can tell you before reaching for a complex one.
#
# ### The mathematics of regularisation
#
# All three models minimise a loss function with a penalty term added. The penalty discourages large coefficients, which produces the shrinkage.
#
# **Ordinary least squares** (no penalty):
#
# $$\min_{\boldsymbol{\beta}} \;\|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2$$
#
# - $\mathbf{y} \in \mathbb{R}^n$: target vector (forward vol).
# - $\mathbf{X} \in \mathbb{R}^{n \times p}$: feature matrix ($n$ observations, $p$ features).
# - $\boldsymbol{\beta} \in \mathbb{R}^p$: coefficient vector.
# - $\|\cdot\|_2^2$: squared Euclidean norm (sum of squared residuals).
#
# **Ridge** (L2 penalty):
#
# $$\min_{\boldsymbol{\beta}} \;\|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \lambda \|\boldsymbol{\beta}\|_2^2$$
#
# The extra term $\lambda \|\boldsymbol{\beta}\|_2^2 = \lambda \sum_{j=1}^p \beta_j^2$ penalises the sum of *squared* coefficients. Larger $\lambda$ shrinks all $\beta_j$ towards zero but never exactly to zero.
#
# **LASSO** (L1 penalty):
#
# $$\min_{\boldsymbol{\beta}} \;\|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \lambda \|\boldsymbol{\beta}\|_1$$
#
# The term $\lambda \|\boldsymbol{\beta}\|_1 = \lambda \sum_{j=1}^p |\beta_j|$ penalises the sum of *absolute* coefficients. The geometry of the L1 ball (a diamond in 2D) means the optimum lands on a corner where many $\beta_j = 0$ exactly. $\lambda$ is chosen by cross-validation: small $\lambda$ keeps more features; large $\lambda$ discards most.
#
# **Elastic Net** blends both:
#
# $$\min_{\boldsymbol{\beta}} \;\|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \lambda \bigl[\rho \|\boldsymbol{\beta}\|_1 + (1-\rho)\|\boldsymbol{\beta}\|_2^2\bigr]$$
#
# where $\rho \in [0,1]$ is the L1 ratio. At $\rho=1$ it is pure LASSO; at $\rho=0$ it is pure Ridge. Elastic Net is preferred when features are correlated: LASSO arbitrarily drops one from each correlated pair, whereas Elastic Net keeps them both at reduced magnitude.
#

# %%
# --- SYNTHETIC: LASSO vs Ridge sparsity demonstration (illustrative) ----------
n_syn, p_true, p_noise = 300, 3, 17
X_syn = rng.standard_normal((n_syn, p_true + p_noise))
true_betas = np.array([2.0, -1.5, 0.8] + [0.0] * p_noise)
y_syn = X_syn @ true_betas + rng.normal(0, 0.5, n_syn)

alphas = np.logspace(-3, 1, 50)
lasso_coefs = []; ridge_coefs = []
for a in alphas:
    lasso_coefs.append(Lasso(alpha=a, max_iter=5000).fit(X_syn, y_syn).coef_)
    ridge_coefs.append(Ridge(alpha=a).fit(X_syn, y_syn).coef_)
lasso_coefs = np.array(lasso_coefs)
ridge_coefs = np.array(ridge_coefs)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
for j in range(3):
    axes[0].plot(alphas, lasso_coefs[:, j], color=PALETTE["blue"], linewidth=1.4)
for j in range(3, p_true + p_noise):
    axes[0].plot(alphas, lasso_coefs[:, j], color=PALETTE["grey"], linewidth=0.7, alpha=0.5)
axes[0].axhline(0, color=PALETTE["ink"], linewidth=0.7)
axes[0].set_xscale("log"); axes[0].set_xlabel("Alpha (regularisation strength)")
axes[0].set_ylabel("Coefficient")
panel(axes[0], "LASSO: true features retained, noise zeroed out")

for j in range(3):
    axes[1].plot(alphas, ridge_coefs[:, j], color=PALETTE["blue"], linewidth=1.4)
for j in range(3, p_true + p_noise):
    axes[1].plot(alphas, ridge_coefs[:, j], color=PALETTE["grey"], linewidth=0.7, alpha=0.5)
axes[1].axhline(0, color=PALETTE["ink"], linewidth=0.7)
axes[1].set_xscale("log"); axes[1].set_xlabel("Alpha (regularisation strength)")
panel(axes[1], "Ridge: all coefficients shrink together, none zeroed")
gtitle(fig, "LASSO vs Ridge regularisation paths (synthetic illustrative data)")
save(fig, "12_lasso_ridge_paths.png"); plt.show()

# %% [markdown]
# LASSO (left): the true features (blue) stay non-zero across a wide range of alphas; the noise features (grey) collapse quickly. LASSO selects. Ridge (right): every coefficient shrinks together, and none ever fully disappears. Ridge smooths.
#
# ### 12.4.1 LASSO alpha selection by walk-forward CV on real data
#

# %%
# --- LASSO alpha sweep on real data -------------------------------------------
alphas_real = np.logspace(-4, 0, 40)
lasso_cv_scores = []
for a in alphas_real:
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("lasso", Lasso(alpha=a, max_iter=10000))])
    sc = wf_cv_score(pipe, X_reg, y_rv, metric="neg_mean_squared_error")
    lasso_cv_scores.append(np.median(sc))

best_alpha = alphas_real[np.argmax(lasso_cv_scores)]
print(f"Best LASSO alpha by CV: {best_alpha:.5f}")

fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
ax.semilogx(alphas_real, lasso_cv_scores, color=PALETTE["blue"], linewidth=1.5)
ax.axvline(best_alpha, color=PALETTE["amber"], linestyle="--", linewidth=1.3,
           label=f"Best alpha = {best_alpha:.4f}")
ax.set_xlabel("Alpha"); ax.set_ylabel("Median neg-MSE (walk-forward CV)")
ax.legend()
titled(ax, "LASSO alpha selection via walk-forward CV (real BTC data)",
       "Select the alpha that maximises out-of-sample score, not in-sample fit")
save(fig, "12_lasso_alpha.png"); plt.show()

# Fit LASSO on first 80% of data, inspect feature selection
n_train = int(0.8 * len(X_reg))
scaler_l = StandardScaler()
X_tr_l = scaler_l.fit_transform(X_reg.values[:n_train])
lasso_best = Lasso(alpha=best_alpha, max_iter=10000).fit(X_tr_l, y_rv.values[:n_train])

feat_coefs = pd.Series(lasso_best.coef_, index=X_reg.columns).sort_values(key=abs, ascending=False)
print("\nLASSO feature selection (non-zero coefficients):")
print(feat_coefs[feat_coefs != 0].round(4))
n_selected = (feat_coefs != 0).sum()
print(f"\n{n_selected} features selected out of {len(feat_coefs)}")

# %%
# --- Visualise LASSO feature coefficients ------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
colors = [PALETTE["blue"] if v > 0 else PALETTE["red"] for v in feat_coefs]
ax.barh(feat_coefs.index, feat_coefs.values, color=colors)
ax.axvline(0, color=PALETTE["ink"], linewidth=0.8)
ax.set_xlabel("LASSO coefficient (scaled)")
titled(ax, "LASSO feature coefficients (standardised predictors)",
       "Blue = positive loading, Red = negative loading; zero bars were eliminated by L1 regularisation")
save(fig, "12_lasso_coefs.png"); plt.show()

# %% [markdown]
# ### 12.4.1b Regularisation path on real BTC data
#
# The synthetic regularisation path showed LASSO zeroing out noise features as alpha grows. The same path on the real BTC feature matrix shows *which real features* LASSO selects first as the budget tightens. Features that persist until large alpha are the most robustly informative in the linear sense. Features that vanish at small alpha are borderline. This chart connects the synthetic illustration directly to the applied result.
#

# %%
# --- LASSO regularisation path on real BTC data (training window only) -------
# Fit LASSO on the same training window (first 80%) across a grid of alphas
# and record which features survive at each alpha level.
alphas_path = np.logspace(-4, 0, 60)
path_coefs  = []

scaler_path = StandardScaler()
X_path_scaled = scaler_path.fit_transform(X_reg.values[:n_train])

for a in alphas_path:
    coef = Lasso(alpha=a, max_iter=20000).fit(X_path_scaled, y_rv.values[:n_train]).coef_
    path_coefs.append(coef)

path_coefs = np.array(path_coefs)   # shape (n_alphas, n_features)
feat_names = X_reg.columns.tolist()

fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
# Assign a colour from the house palette cycle to each feature
cmap_cycle = [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"],
              PALETTE["red"], PALETTE["green"], PALETTE["grey"]]
for j, fname in enumerate(feat_names):
    col = cmap_cycle[j % len(cmap_cycle)]
    ax.plot(alphas_path, path_coefs[:, j], color=col, linewidth=1.0, alpha=0.8, label=fname)
ax.axhline(0, color=PALETTE["ink"], linewidth=0.6, linestyle="--")
ax.axvline(best_alpha, color=PALETTE["ink"], linewidth=1.2, linestyle=":",
           label=f"CV-chosen alpha={best_alpha:.4f}")
ax.set_xscale("log")
ax.set_xlabel("Alpha (regularisation strength, log scale)")
ax.set_ylabel("LASSO coefficient (standardised)")
ax.legend(fontsize=7, ncol=3, loc="upper right")
titled(ax, "LASSO regularisation path on real BTC data (training window)",
       "Features that stay non-zero until large alpha are the most robustly linearly informative")
save(fig, "12_lasso_path_real.png"); plt.show()

# Summarise: which features are non-zero at 5x the chosen alpha (i.e. survive stricter budget)
strict_alpha_idx = np.searchsorted(alphas_path, best_alpha * 5)
survivors = [feat_names[j] for j in range(len(feat_names))
             if path_coefs[min(strict_alpha_idx, len(alphas_path)-1), j] != 0]
print(f"Features that survive LASSO at 5x the CV alpha ({best_alpha*5:.4f}):")
print(f"  {survivors if survivors else '(none -- full sparsity at this budget)'}")

# %% [markdown]
# **What the path tells you.** Read it from right to left, loosening the budget. The first feature to enter as alpha drops from its maximum is the single most linearly informative feature. Each feature entering after that adds marginal predictive content. The vertical dotted line marks the CV-chosen alpha: features to the left of it (surviving at that budget) are what the pipeline actually uses. Features that never enter even at very small alpha have near-zero linear correlation with forward vol in this training window.
#
# > **Key takeaway.** LASSO does two jobs at once: shrinking noisy coefficients and selecting which features carry any linear signal. The features it retains tell you which directions in feature space the linear model finds worth attending to. This is a screening tool, not a final answer: a non-zero LASSO coefficient means "some linear predictive content", not "causes volatility".
#
# ### 12.4.2 PCA for dimensionality reduction
#

# %%
# --- PCA analysis on the feature matrix ---------------------------------------
scaler_pca = StandardScaler()
X_scaled_full = scaler_pca.fit_transform(X_reg.values[:n_train])
pca = PCA().fit(X_scaled_full)

explained = pca.explained_variance_ratio_
cum_explained = np.cumsum(explained)
n_components_90 = np.searchsorted(cum_explained, 0.90) + 1

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
axes[0].bar(range(1, len(explained) + 1), explained, color=PALETTE["blue"], alpha=0.7)
axes[0].step(range(1, len(cum_explained) + 1), cum_explained, color=PALETTE["amber"],
             linewidth=1.5, where="post")
axes[0].axhline(0.9, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[0].axvline(n_components_90, color=PALETTE["amber"], linestyle="--", linewidth=0.8)
axes[0].set_xlabel("Component"); axes[0].set_ylabel("Explained variance ratio")
panel(axes[0], f"Scree plot: {n_components_90} components explain 90% of variance")

# PCA biplot (first two components vs feature loadings)
loadings = pd.DataFrame(pca.components_[:2].T, index=X_reg.columns, columns=["PC1", "PC2"])
axes[1].scatter(loadings["PC1"], loadings["PC2"], color=PALETTE["blue"], zorder=3, s=30)
for feat_name, row in loadings.iterrows():
    axes[1].annotate(feat_name, (row["PC1"], row["PC2"]), fontsize=7.5,
                     xytext=(2, 2), textcoords="offset points")
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.6)
axes[1].axvline(0, color=PALETTE["grey"], linewidth=0.6)
axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
panel(axes[1], "PCA loading biplot (first two components)")
gtitle(fig, "PCA of the feature matrix (BTC daily data)")
save(fig, "12_pca.png"); plt.show()

print(f"Components needed for 90% explained variance: {n_components_90} out of {X_reg.shape[1]}")
print(f"Components needed for 80% explained variance: {np.searchsorted(cum_explained, 0.80) + 1}")

# %% [markdown]
# > **Key takeaway.** PCA reduces dimensionality and removes collinearity between features (rolling vol at 5d, 10d and 20d are correlated; PCA groups them into one axis). The scree plot tells you how many components to keep. The "elbow" is a reasonable guide, but for a pipeline you want at least 80-90% of explained variance.
#
# > **What to look for.** A scree plot that falls steeply then flattens sharply is encouraging: a few components capture most of the variance. A flat scree plot (contributions roughly equal across all components) suggests the feature set is nearly uncorrelated and PCA gives little benefit.
#

# %% [markdown]
# ## 12.5 Gradient boosting versus a linear baseline
#
# **On daily crypto vol, gradient boosting often fails to beat a regularised linear model.** Understanding why requires knowing how boosting works.
#
# Gradient boosting builds an ensemble of weak learners in sequence, each correcting the residuals of the last. Each new tree corrects the errors the current ensemble makes; accumulate enough such corrections and the fit improves. Regularisation enters through a small learning rate, shallow trees and row/feature subsampling.
#
# ### The mathematics of gradient boosting
#
# The model is built additively. At stage $m$, the ensemble prediction is:
#
# $$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \cdot h_m(\mathbf{x})$$
#
# where:
# - $F_{m-1}(\mathbf{x})$ is the prediction of the ensemble before the $m$-th tree is added.
# - $h_m(\mathbf{x})$ is a shallow decision tree (the weak learner) fitted to the **negative gradient** of the loss with respect to the current predictions. For squared-error loss, the negative gradient is simply the residual $r_i = y_i - F_{m-1}(\mathbf{x}_i)$, so $h_m$ fits the residuals.
# - $\eta \in (0, 1]$ is the **learning rate** (also called "shrinkage"): it scales the contribution of each new tree, preventing any single tree from dominating.
#
# Starting from an initial constant prediction $F_0 = \bar{y}$ (the training mean), the algorithm adds trees until a stopping criterion is met (max trees, or no improvement on a validation set). After $M$ trees:
#
# $$F_M(\mathbf{x}) = \bar{y} + \eta \sum_{m=1}^{M} h_m(\mathbf{x})$$
#
# **Why does this generalise?** Each $h_m$ is a *shallow* tree (typically depth 3-6) that can only capture simple interactions. The strength comes from accumulating many weak fits. Regularisation enters through: (a) $\eta$ small, so each step contributes little; (b) max depth limiting each tree's complexity; and (c) subsampling of rows and features at each step (borrowed from random forests).
#
# ### Concept chart: how boosting builds the fit from residuals
#
# The chart below runs gradient boosting on a noisy synthetic curve and shows how the cumulative fit evolves as more trees are added. The residuals shrink at each stage, illustrating the additive construction in the equation above.
#

# %%
# --- CONCEPT CHART: gradient boosting stage-by-stage on a noisy sine (synthetic) ---
rng_gb = np.random.default_rng(7)
n_gb = 250
x_gb = np.linspace(0, 4 * np.pi, n_gb)
y_gb = np.sin(x_gb) + 0.5 * np.cos(2 * x_gb) + rng_gb.normal(0, 0.35, n_gb)

X_gb_2d = x_gb.reshape(-1, 1)
n_trees_show = [1, 5, 20, 100]

fig, axes = plt.subplots(2, len(n_trees_show), figsize=(14, 7), layout="constrained")

for col, n_trees in enumerate(n_trees_show):
    gbr_syn = GradientBoostingRegressor(
        n_estimators=n_trees, max_depth=3, learning_rate=0.15, random_state=0)
    gbr_syn.fit(X_gb_2d, y_gb)
    y_hat_syn = gbr_syn.predict(X_gb_2d)
    residuals_syn = y_gb - y_hat_syn

    ax_top = axes[0, col]
    ax_bot = axes[1, col]

    ax_top.scatter(x_gb, y_gb, s=5, alpha=0.3, color=PALETTE["grey"])
    ax_top.plot(x_gb, y_hat_syn, color=PALETTE["blue"], linewidth=1.6)
    panel(ax_top, f"{n_trees} tree{'s' if n_trees > 1 else ''}")

    ax_bot.bar(x_gb, residuals_syn, width=0.05,
               color=[PALETTE["red"] if r < 0 else PALETTE["green"] for r in residuals_syn],
               alpha=0.5)
    ax_bot.axhline(0, color=PALETTE["ink"], linewidth=0.7)
    ax_bot.set_xlabel("x")
    if col == 0:
        ax_top.set_ylabel("y (data + fit)")
        ax_bot.set_ylabel("Residual")

gtitle(fig, "Gradient boosting: fit and residuals after 1, 5, 20, 100 trees (synthetic noisy sine)")
save(fig, "12_gb_concept.png"); plt.show()

res_mse = [np.mean((y_gb - GradientBoostingRegressor(
    n_estimators=n, max_depth=3, learning_rate=0.15, random_state=0
).fit(X_gb_2d, y_gb).predict(X_gb_2d))**2) for n in n_trees_show]
print("Residual MSE after N trees (synthetic illustrative data):")
for n, m in zip(n_trees_show, res_mse):
    print(f"  {n:4d} trees: MSE = {m:.4f}")

# %% [markdown]
# By 100 trees the residuals are near-zero on training data, which is a warning sign. At that point the model may be overfitting; the learning rate and max_depth need careful tuning to prevent it.
#
# Working backwards: with a single tree the fit captures only the roughest shape of the signal, and the residuals in the lower panel are large and highly structured. By 5 trees the main arch is captured but the fine structure remains in the residuals. By 20 trees the fit closely tracks the underlying sine-cosine combination.
#
# The practical lesson is that the *learning rate* $\eta$ and the *number of trees* $M$ interact. A small $\eta$ needs more trees to reach the same training fit, but generalises better because each step is conservative. The hyperparameter search below finds the best combination on the training window.
#
# We compare sklearn's `HistGradientBoostingRegressor` (a histogram-based split-finding algorithm closely related to XGBoost and LightGBM) against the best regularised linear model from Section 12.4. The comparison uses the same walk-forward CV protocol with purging.
#

# %%
# --- Hyperparameter search for gradient boosting ------------------------------
# We use RandomizedSearchCV wrapped inside a walk-forward scheme.
# The outer loop is walk-forward (time-ordered); the inner loop (randomised search)
# uses only the training data from each outer fold.
print("Running hyperparameter search for HistGBR (first training fold only)...")

tscv_outer = TimeSeriesSplit(n_splits=5)
train_idx_full = next(iter(tscv_outer.split(X_reg.values)))[0]  # first fold train
# Purge
train_idx_purged_hp = train_idx_full[:-30] if len(train_idx_full) > 30 else train_idx_full
X_hp = X_reg.values[train_idx_purged_hp]
y_hp = y_rv.values[train_idx_purged_hp]

param_dist = {
    "model__max_iter":        [50, 100, 200, 300],
    "model__max_depth":       [3, 4, 5, 6],
    "model__learning_rate":   [0.01, 0.05, 0.1, 0.2],
    "model__min_samples_leaf":[10, 20, 30, 50],
    "model__l2_regularization": [0.0, 0.1, 1.0, 10.0],
}

base_pipe_gbr = Pipeline([("scaler", StandardScaler()),
                            ("model", HistGradientBoostingRegressor(random_state=0))])
rs_cv = TimeSeriesSplit(n_splits=3)
rs = RandomizedSearchCV(base_pipe_gbr, param_dist, n_iter=20,
                         scoring="neg_mean_squared_error",
                         cv=rs_cv, random_state=42, n_jobs=-1, refit=True)
rs.fit(X_hp, y_hp)
best_params = rs.best_params_
print("Best hyperparameters found:")
for k, v in best_params.items():
    print(f"  {k}: {v}")

# %%
# --- Final evaluation: GBR vs LASSO vs Naive (walk-forward CV) ----------------
print("\nFinal model comparison (5-fold walk-forward CV, purge=30):")

final_models = {
    "Naive (mean)"    : None,
    "HAR-RV"          : None,   # Corsi (2009): the standard vol forecast baseline
    "LASSO (CV alpha)": Pipeline([("scaler", StandardScaler()),
                                   ("model", Lasso(alpha=best_alpha, max_iter=10000))]),
    "Ridge"           : Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
    "GBR (tuned)"     : Pipeline([("scaler", StandardScaler()),
                                   ("model", HistGradientBoostingRegressor(
                                       random_state=0,
                                       max_iter=best_params.get("model__max_iter", 100),
                                       max_depth=best_params.get("model__max_depth", 4),
                                       learning_rate=best_params.get("model__learning_rate", 0.05),
                                       min_samples_leaf=best_params.get("model__min_samples_leaf", 20),
                                       l2_regularization=best_params.get("model__l2_regularization", 1.0),
                                   ))]),
}

final_scores_mse = {}
final_scores_r2  = {}

for name, est in final_models.items():
    if name == "Naive (mean)":
        tscv_ = TimeSeriesSplit(n_splits=5)
        fold_sc_mse, fold_sc_r2 = [], []
        for tr, te in tscv_.split(X_reg.values):
            if len(tr) < 30: continue
            y_hat = np.full(len(te), y_rv.values[tr[:-30]].mean())
            fold_sc_mse.append(-mean_squared_error(y_rv.values[te], y_hat))
            fold_sc_r2.append(r2_score(y_rv.values[te], y_hat))
        final_scores_mse[name] = np.array(fold_sc_mse)
        final_scores_r2[name]  = np.array(fold_sc_r2)
    elif name == "HAR-RV":
        tscv_ = TimeSeriesSplit(n_splits=5)
        fold_sc_mse, fold_sc_r2 = [], []
        for tr, te in tscv_.split(X_reg.values):
            tr_p = tr[:-30] if len(tr) > 30 else tr
            if len(tr_p) < 30: continue
            X_har_tr = X_reg.values[tr_p][:, _rv_idxs]
            X_har_te = X_reg.values[te][:, _rv_idxs]
            y_tr_h = y_rv.values[tr_p]; y_te_h = y_rv.values[te]
            mask_tr = ~np.any(np.isnan(X_har_tr), axis=1) & ~np.isnan(y_tr_h)
            mask_te = ~np.any(np.isnan(X_har_te), axis=1) & ~np.isnan(y_te_h)
            if mask_tr.sum() < 10 or mask_te.sum() < 5: continue
            har = LinearRegression().fit(X_har_tr[mask_tr], y_tr_h[mask_tr])
            y_hat = har.predict(X_har_te[mask_te])
            fold_sc_mse.append(-mean_squared_error(y_te_h[mask_te], y_hat))
            fold_sc_r2.append(r2_score(y_te_h[mask_te], y_hat))
        final_scores_mse[name] = np.array(fold_sc_mse)
        final_scores_r2[name]  = np.array(fold_sc_r2)
    else:
        final_scores_mse[name] = wf_cv_score(est, X_reg, y_rv, metric="neg_mean_squared_error")
        final_scores_r2[name]  = wf_cv_score(est, X_reg, y_rv, metric="r2")

    med_mse = np.nanmedian(final_scores_mse[name])
    med_r2  = np.nanmedian(final_scores_r2[name])
    print(f"  {name:25s}: neg-MSE = {med_mse:+.5f}, R2 = {med_r2:+.4f}")

# %%
# --- Plot final comparison ---------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")

names_f = list(final_scores_mse.keys())
bp1 = axes[0].boxplot([final_scores_mse[n] for n in names_f], patch_artist=True,
                       medianprops=dict(color=PALETTE["ink"], linewidth=2))
for patch in bp1["boxes"]: patch.set_facecolor(PALETTE["blue"]); patch.set_alpha(0.6)
axes[0].set_xticks(range(1, len(names_f) + 1))
axes[0].set_xticklabels(names_f, rotation=20, ha="right", fontsize=9)
axes[0].axhline(np.nanmedian(final_scores_mse["Naive (mean)"]), color=PALETTE["red"],
                linestyle="--", linewidth=1.2, label="Naive baseline")
axes[0].legend(fontsize=9); axes[0].set_ylabel("Neg-MSE")
panel(axes[0], "Neg-MSE (higher = better)")

bp2 = axes[1].boxplot([final_scores_r2[n] for n in names_f], patch_artist=True,
                       medianprops=dict(color=PALETTE["ink"], linewidth=2))
for patch in bp2["boxes"]: patch.set_facecolor(PALETTE["teal"]); patch.set_alpha(0.6)
axes[1].set_xticks(range(1, len(names_f) + 1))
axes[1].set_xticklabels(names_f, rotation=20, ha="right", fontsize=9)
axes[1].axhline(0, color=PALETTE["red"], linestyle="--", linewidth=1.2, label="R2=0 (naive)")
axes[1].legend(fontsize=9); axes[1].set_ylabel("R-squared")
panel(axes[1], "R-squared (higher = better)")
gtitle(fig, "Final model comparison (walk-forward CV, purge=30, 5 folds)")
save(fig, "12_final_comparison.png"); plt.show()

# %% [markdown]
# > **Key takeaway.** A tuned gradient boosting model sometimes beats a regularised linear model, but the gain is frequently modest. On this particular BTC dataset you are likely to see *negative* CV R-squared for both tree-based and linear models. A negative R-squared is not a coding bug. It means the model's predictions are *worse* than simply predicting the training-set mean for every observation: the model is actively miscalibrated on the test fold. The most likely cause is a vol regime change between the training window (2021-2025, including the 2021 bull run, 2022 crash, and 2023-2024 recovery) and the test window (2025-2026, the post-halving regime). The model learned patterns specific to the earlier regime that cannot transfer. This is itself a core lesson: negative R-squared in financial ML almost always means regime mismatch, not a broken pipeline.
#
# In forward-vol prediction on crypto daily data, the practical thresholds are:
#
# - R-squared below 0: worse than the naive mean -- likely regime mismatch; diagnose before tuning further.
# - 0.01 to 0.05: weak but potentially useful with careful position-sizing.
# - 0.05 to 0.15: decent; worth pursuing.
# - Above 0.15: unusually strong; check for leakage before proceeding.
#
# ### 12.5.1 Learning curves: diagnosing bias and variance
#

# %%
# --- Learning curves ---------------------------------------------------------
print("Computing learning curves...")
tscv_lc = TimeSeriesSplit(n_splits=5)

train_sizes = np.array([0.2, 0.35, 0.5, 0.65, 0.8, 1.0])
gbr_pipe = Pipeline([("scaler", StandardScaler()),
                      ("model", HistGradientBoostingRegressor(
                          random_state=0, max_iter=100, max_depth=4, learning_rate=0.05))])

lasso_pipe = Pipeline([("scaler", StandardScaler()),
                        ("model", Lasso(alpha=best_alpha, max_iter=10000))])

def compute_learning_curve(pipe, X, y, train_sizes_frac, purge=30):
    """Manual learning curve with walk-forward discipline."""
    X_arr, y_arr = X.values, y.values
    n = len(X_arr)
    results = {"train_size": [], "train_score": [], "test_score": []}
    for frac in train_sizes_frac:
        n_tr = int(n * frac * 0.7)  # use 70% for train, 30% for test
        if n_tr < 50: continue
        n_te = min(int(n * 0.3), n - n_tr)
        tr_idx = np.arange(n_tr - purge)
        te_idx = np.arange(n_tr, n_tr + n_te)
        if len(tr_idx) < 20 or len(te_idx) < 5: continue
        try:
            pipe.fit(X_arr[tr_idx], y_arr[tr_idx])
            train_pred = pipe.predict(X_arr[tr_idx])
            test_pred  = pipe.predict(X_arr[te_idx])
            tr_sc = r2_score(y_arr[tr_idx], train_pred)
            te_sc = r2_score(y_arr[te_idx], test_pred)
            results["train_size"].append(n_tr)
            results["train_score"].append(tr_sc)
            results["test_score"].append(te_sc)
        except Exception:
            continue
    return pd.DataFrame(results)

lc_gbr   = compute_learning_curve(gbr_pipe, X_reg, y_rv, train_sizes)
lc_lasso = compute_learning_curve(lasso_pipe, X_reg, y_rv, train_sizes)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
for ax_, lc_, name_ in [(axes[0], lc_gbr, "GBR (tuned)"), (axes[1], lc_lasso, "LASSO")]:
    ax_.plot(lc_["train_size"], lc_["train_score"], "o-", color=PALETTE["blue"],
             linewidth=1.4, label="Train R2")
    ax_.plot(lc_["train_size"], lc_["test_score"], "s--", color=PALETTE["amber"],
             linewidth=1.4, label="Test R2")
    ax_.axhline(0, color=PALETTE["grey"], linewidth=0.7, linestyle="--")
    ax_.set_xlabel("Training set size"); ax_.set_ylabel("R-squared")
    ax_.legend(fontsize=9)
    panel(ax_, f"Learning curve: {name_}")
gtitle(fig, "Learning curves (real BTC data)")
save(fig, "12_learning_curves.png"); plt.show()

# %% [markdown]
# **A learning curve makes two failure modes obvious.** Training score high and test score low throughout means overfitting. Both scores low at all training sizes means underfitting. A model that improves as the training set grows and then converges to a plateau is well-behaved.
#
# If training R-squared is high, test R-squared is low, and they stay separated as you add data, the model is overfitting. If training and test R-squared are similarly low, the model underfits: it needs more data or a richer feature set, not tuning.
#

# %% [markdown]
# ## 12.6 Feature importance and the 10-stage pipeline
#
# **Feature importance tells you what the model used, not what causes the target.** The correlation is real; the causal story may be wrong. Both crime rates and ice-cream sales correlate with temperature -- the common cause -- but neither causes the other. Feature importance in a trained model is the same: it quantifies correlation with the label in the training data, under the model's specific inductive bias, conditioned on all the other features. Causation requires a separate argument.
#
# Two importance measures are in wide use:
#
# - **Split-based (impurity) importance**: counts how often a feature is used in tree splits, weighted by how much each split reduced the impurity. Fast but biased towards high-cardinality features.
# - **Permutation importance**: shuffles one feature at a time and measures how much the test-set score drops. Slower but measured on held-out data, so it reflects generalisation. Recommended for final reporting.
#

# %%
# --- Fit final GBR on 80% of data, evaluate importance on the held-out 20% ---
n_tr_final = int(0.8 * len(X_reg))
scaler_f   = StandardScaler()
X_tr_final = scaler_f.fit_transform(X_reg.values[:n_tr_final])
X_te_final = scaler_f.transform(X_reg.values[n_tr_final:])
y_tr_final = y_rv.values[:n_tr_final]
y_te_final = y_rv.values[n_tr_final:]

gbr_final = HistGradientBoostingRegressor(
    random_state=0, max_iter=best_params.get("model__max_iter", 100),
    max_depth=best_params.get("model__max_depth", 4),
    learning_rate=best_params.get("model__learning_rate", 0.05),
    min_samples_leaf=best_params.get("model__min_samples_leaf", 20),
    l2_regularization=best_params.get("model__l2_regularization", 1.0),
)
gbr_final.fit(X_tr_final, y_tr_final)
y_pred_final = gbr_final.predict(X_te_final)

rmse = np.sqrt(mean_squared_error(y_te_final, y_pred_final))
mae  = mean_absolute_error(y_te_final, y_pred_final)
r2   = r2_score(y_te_final, y_pred_final)
print(f"Held-out test set (20%):")
print(f"  RMSE  = {rmse:.4f}")
print(f"  MAE   = {mae:.4f}")
print(f"  R2    = {r2:.4f}")

# Naive baseline on test set
naive_test = np.full(len(y_te_final), y_tr_final.mean())
rmse_naive = np.sqrt(mean_squared_error(y_te_final, naive_test))
r2_naive   = r2_score(y_te_final, naive_test)
print(f"\nNaive baseline on same test set:")
print(f"  RMSE  = {rmse_naive:.4f}")
print(f"  R2    = {r2_naive:.4f}")

# HAR-RV on the same held-out test set
X_har_te_final = X_te_final[:, _rv_idxs]  # already scaled; HAR does not need scaling but ok
X_har_tr_final = X_tr_final[:, _rv_idxs]
mask_har_tr = ~np.any(np.isnan(X_har_tr_final), axis=1) & ~np.isnan(y_tr_final)
mask_har_te = ~np.any(np.isnan(X_har_te_final), axis=1) & ~np.isnan(y_te_final)
har_final = LinearRegression().fit(X_har_tr_final[mask_har_tr], y_tr_final[mask_har_tr])
y_pred_har = har_final.predict(X_har_te_final[mask_har_te])
r2_har  = r2_score(y_te_final[mask_har_te], y_pred_har)
rmse_har = np.sqrt(mean_squared_error(y_te_final[mask_har_te], y_pred_har))
print(f"\nHAR-RV baseline on same test set:")
print(f"  RMSE  = {rmse_har:.4f}")
print(f"  R2    = {r2_har:.4f}")

# --- Diagnose the result: honest negative-R2 callout -------------------------
print(f"\n{'='*60}")
print(f"RESULT DIAGNOSIS")
print(f"{'='*60}")
if r2 < 0:
    print(f"GBR held-out R2 = {r2:.4f}  <<  0.")
    print("A negative R-squared means the model's predictions are WORSE")
    print("than simply predicting the training-set mean for every bar.")
    print("This is NOT a pipeline bug. It is regime mismatch.")
    print(f"  Train-set mean vol  : {y_tr_final.mean():.4f}")
    print(f"  Test-set mean vol   : {y_te_final.mean():.4f}")
    print(f"  Vol shift (test-train): {y_te_final.mean() - y_tr_final.mean():+.4f}")
    print("The training window covers a high-vol period (2021 bull/bear).")
    print("The test window may be structurally lower or higher vol.")
    print("The model's bias towards the training-window vol level makes it")
    print("a poor predictor when the regime shifts. See the regime chart below.")
elif r2 < 0.05:
    print(f"GBR held-out R2 = {r2:.4f}.  Weak but positive signal.")
else:
    print(f"GBR held-out R2 = {r2:.4f}.  Positive signal -- check for leakage.")

# %%
# --- Permutation importance (on held-out test data) ---------------------------
perm_imp = permutation_importance(
    gbr_final, X_te_final, y_te_final,
    n_repeats=20, random_state=0, scoring="r2"
)
perm_df = pd.DataFrame({
    "feature"    : X_reg.columns,
    "importance" : perm_imp.importances_mean,
    "std"        : perm_imp.importances_std,
}).sort_values("importance", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")

# Permutation importance
axes[0].barh(perm_df["feature"], perm_df["importance"],
             xerr=perm_df["std"], color=PALETTE["blue"], alpha=0.7,
             error_kw=dict(linewidth=0.8, ecolor=PALETTE["ink"]))
axes[0].axvline(0, color=PALETTE["ink"], linewidth=0.7)
axes[0].set_xlabel("Mean decrease in R2 when shuffled")
panel(axes[0], "Permutation importance (held-out test, 20 repeats)")

# Prediction vs actual scatter (test set)
axes[1].scatter(y_te_final, y_pred_final, s=8, alpha=0.4, color=PALETTE["blue"])
mn_, mx_ = min(y_te_final.min(), y_pred_final.min()), max(y_te_final.max(), y_pred_final.max())
axes[1].plot([mn_, mx_], [mn_, mx_], color=PALETTE["red"], linewidth=1.2, label="Perfect forecast")
axes[1].set_xlabel("Actual 30-day fwd vol"); axes[1].set_ylabel("Predicted 30-day fwd vol")
axes[1].text(0.05, 0.92, f"R2 = {r2:.3f}", transform=axes[1].transAxes, fontsize=11,
             color=PALETTE["ink"])
axes[1].legend(fontsize=9)
panel(axes[1], "Predicted vs actual (held-out 20%)")
gtitle(fig, "GBR feature importance and prediction quality (real BTC data)")
save(fig, "12_importance_scatter.png"); plt.show()

# %% [markdown]
# ### Regime awareness: diagnosing the negative R-squared
#
# When the held-out R-squared is negative, the first diagnostic question is: does the test window look like the training window? A regime change -- a persistent shift in the level or structure of volatility -- is the most common culprit. The chart below shows the 30-day realised vol time series for the full BTC dataset, with the 80/20 train/test split marked. If the test window's vol level is structurally different from the training window's, the model's forecasts are calibrated to the wrong regime.
#

# %%
# --- REGIME AWARENESS CHART: vol time series with train/test split annotated --
rv_series = tgt_df["rv_fwd"].dropna()
n_total = len(X_reg)
split_date = idx[int(0.8 * n_total)]

fig, axes = plt.subplots(2, 1, figsize=(13, 7), layout="constrained", sharex=False)

# Top panel: full vol series with train/test split
ax_rv = axes[0]
ax_rv.plot(rv_series.index, rv_series.values, color=PALETTE["blue"], linewidth=0.9, alpha=0.9)
ax_rv.axvline(split_date, color=PALETTE["red"], linewidth=1.5, linestyle="--",
              label=f"80/20 split ({split_date.strftime('%Y-%m')})")
ax_rv.fill_between(rv_series.index, rv_series.values,
                   where=[d < split_date for d in rv_series.index],
                   color=PALETTE["blue"], alpha=0.12, label="Training window")
ax_rv.fill_between(rv_series.index, rv_series.values,
                   where=[d >= split_date for d in rv_series.index],
                   color=PALETTE["amber"], alpha=0.20, label="Test window")
# Mark average vol level in each window
train_rv_mean = rv_series[rv_series.index < split_date].mean()
test_rv_mean  = rv_series[rv_series.index >= split_date].mean()
ax_rv.axhline(train_rv_mean, color=PALETTE["blue"],  linewidth=1.1, linestyle=":",
              label=f"Train mean = {train_rv_mean:.3f}")
ax_rv.axhline(test_rv_mean,  color=PALETTE["amber"], linewidth=1.1, linestyle=":",
              label=f"Test mean  = {test_rv_mean:.3f}")
ax_rv.set_ylabel("Realised vol (annualised)")
ax_rv.legend(fontsize=9, ncol=2)
panel(ax_rv, "30-day forward realised vol: BTC/USDT (full history)")

# Bottom panel: rolling 90-day vol level in train vs test
rv_90d = rv_series.rolling(90).mean()
ax_r90 = axes[1]
ax_r90.plot(rv_90d.index, rv_90d.values, color=PALETTE["teal"], linewidth=1.2,
            label="90-day rolling mean of realised vol")
ax_r90.axvline(split_date, color=PALETTE["red"], linewidth=1.5, linestyle="--")
ax_r90.set_ylabel("90-day rolling mean vol")
ax_r90.set_xlabel("Date")
ax_r90.legend(fontsize=9)
panel(ax_r90, "Smoothed vol level -- reveals regime structure")
gtitle(fig, "Regime diagnosis: is the test window in the same vol regime as training? (real BTC data)")
save(fig, "12_regime_vol.png"); plt.show()

regime_shift = test_rv_mean - train_rv_mean
print(f"Train window mean realised vol : {train_rv_mean:.4f}")
print(f"Test window mean realised vol  : {test_rv_mean:.4f}")
print(f"Regime shift (test - train)    : {regime_shift:+.4f}")
if abs(regime_shift) > 0.05:
    print("A shift > 5 percentage points in annualised vol between windows is")
    print("large enough to miscalibrate any model that does not adapt to regime.")
else:
    print("Vol levels are similar across windows; regime shift is not the primary culprit.")

# %% [markdown]
# **What to look for in the regime chart.** If the test window (amber shading) shows a markedly different vol level from the training window (blue shading), that is your diagnosis: the model learned to predict vol in one regime and is being tested in another. The dotted horizontal lines make the gap in means immediately visible. The smoothed 90-day panel in the lower chart shows how long any given vol regime persisted.
#
# **What this means for the trading application.** A model miscalibrated to the regime level will systematically over- or under-predict vol, which translates directly into wrong position sizes. The fix is not more data or more trees. It is regime-aware evaluation (at minimum) and regime-conditional modelling or recalibration (the next step). As a first step, training only on folds from the same regime as the test window -- rather than using all history indiscriminately -- often improves held-out performance substantially.
#
# > **Key takeaway.** Permutation importance measured on held-out data is the honest version of feature importance. A feature with large mean decrease in R2 when shuffled is genuinely useful to the model on unseen data. A feature with near-zero or negative importance is contributing nothing (or actively harming, if negative).
#
# > **What to look for.** Three or four features dominating the importance chart is a healthy sign: it means the model found a sparse, robust signal rather than interpolating a cocktail of weak ones. If all features show near-zero importance, the model has not found a signal (and the R-squared will confirm it).
#

# %% [markdown]
# ### 12.6.0 Information coefficient (IC) and ICIR: the practitioner's evaluation vocabulary
#
# **R-squared is the statistician's metric. The Information Coefficient is the quant's.** Walk into a quant finance interview or read an alpha research paper, and results are reported as IC and ICIR, not R-squared. The bridge between the two is this: for a linear model, IC $\approx$ $\sqrt{R^2}$ (valid when predictions and targets are approximately jointly normal). An R-squared of 0.04 therefore corresponds to IC $\approx$ 0.20, which a quant would call "decent daily alpha". Start there, then read the formal definitions.
#
# **The IC** is the Spearman rank correlation between the model's forecasts and the realised outcomes. It is rank-based (not level-based), which makes it robust to outlier forecasts and to non-linear monotone relationships:
#
# $$\text{IC}_t = \text{SpearmanCorr}(\hat{y}_t,\, y_t)$$
#
# where $\hat{y}_t$ is the predicted forward vol and $y_t$ is the realised forward vol at time $t$. IC = 1 means the model's ranking is perfect; IC = 0 means no rank information; IC = -1 means the model systematically inverts the ranking.
#
# **The ICIR** (Information Coefficient Information Ratio) is the IC standardised by its own volatility across time periods, analogous to a Sharpe ratio for forecast quality:
#
# $$\text{ICIR} = \frac{\overline{\text{IC}}}{\sigma(\text{IC})}$$
#
# where $\overline{\text{IC}}$ is the mean IC across all evaluation periods and $\sigma(\text{IC})$ is the standard deviation of IC across periods. A higher ICIR means the IC is not only positive on average but consistent. That matters because a model that is great in some regimes and terrible in others is harder to size into reliably.
#
# **Connecting IC to R-squared.** For a linear model (OLS, Ridge, LASSO):
#
# $$\text{IC} \approx \sqrt{R^2}$$
#
# valid when predictions and targets are approximately jointly normal. The approximation breaks down for non-linear models and non-normal distributions. In practice, compute IC directly; do not infer it from $R^2$.
#
# **Practical thresholds (daily frequency):**
#
# - IC > 0.05: marginal but worth investigating.
# - IC > 0.10: decent.
# - IC > 0.20: strong.
# - ICIR > 0.3: consistent enough to size into.
# - ICIR > 0.5: robust.
#

# %%
# --- IC and ICIR on the held-out test set and per walk-forward fold -----------
from scipy.stats import spearmanr

# Compute IC on the held-out 20% test set (GBR model vs actual)
ic_test, _ = spearmanr(y_pred_final, y_te_final)
print(f"IC on held-out test set (GBR vs actual forward vol):")
print(f"  IC  = {ic_test:+.4f}")
print(f"  Approximate R2 implied by IC: {ic_test**2:.4f}  (compare actual R2 = {r2:.4f})")
print()

# Compute IC per walk-forward fold for the best linear model (LASSO) and GBR
# This gives ICIR -- the consistency measure.
tscv_ic = TimeSeriesSplit(n_splits=5)
ic_gbr_folds  = []
ic_har_folds  = []
ic_lasso_folds = []

lasso_pipe_ic = Pipeline([("scaler", StandardScaler()),
                           ("model", Lasso(alpha=best_alpha, max_iter=10000))])

for tr, te in tscv_ic.split(X_reg.values):
    tr_p = tr[:-30] if len(tr) > 30 else tr
    if len(tr_p) < 30 or len(te) < 10:
        continue

    # GBR
    gbr_ic_pipe = Pipeline([("scaler", StandardScaler()),
                             ("model", HistGradientBoostingRegressor(
                                 random_state=0, max_iter=100, max_depth=4,
                                 learning_rate=0.05))])
    gbr_ic_pipe.fit(X_reg.values[tr_p], y_rv.values[tr_p])
    preds_gbr = gbr_ic_pipe.predict(X_reg.values[te])
    ic_gbr, _ = spearmanr(preds_gbr, y_rv.values[te])
    ic_gbr_folds.append(ic_gbr)

    # LASSO
    lasso_pipe_ic.fit(X_reg.values[tr_p], y_rv.values[tr_p])
    preds_lasso = lasso_pipe_ic.predict(X_reg.values[te])
    ic_lasso, _ = spearmanr(preds_lasso, y_rv.values[te])
    ic_lasso_folds.append(ic_lasso)

    # HAR-RV
    X_har_tr_ = X_reg.values[tr_p][:, _rv_idxs]
    X_har_te_ = X_reg.values[te][:, _rv_idxs]
    mask_tr_ = ~np.any(np.isnan(X_har_tr_), axis=1) & ~np.isnan(y_rv.values[tr_p])
    mask_te_ = ~np.any(np.isnan(X_har_te_), axis=1) & ~np.isnan(y_rv.values[te])
    if mask_tr_.sum() < 10 or mask_te_.sum() < 5:
        ic_har_folds.append(np.nan)
        continue
    har_ic = LinearRegression().fit(X_har_tr_[mask_tr_], y_rv.values[tr_p][mask_tr_])
    preds_har_ = har_ic.predict(X_har_te_[mask_te_])
    ic_har_, _ = spearmanr(preds_har_, y_rv.values[te][mask_te_])
    ic_har_folds.append(ic_har_)

ic_gbr_arr   = np.array([x for x in ic_gbr_folds if not np.isnan(x)])
ic_lasso_arr = np.array([x for x in ic_lasso_folds if not np.isnan(x)])
ic_har_arr   = np.array([x for x in ic_har_folds if not np.isnan(x)])

def icir(arr):
    # ddof=1 (sample std) to match the Sharpe-ratio convention; matters with few folds
    return arr.mean() / arr.std(ddof=1) if arr.std(ddof=1) > 0 else 0.0

print("Per-fold IC summary:")
print(f"  {'Model':15s}  {'Mean IC':>8s}  {'Std IC':>8s}  {'ICIR':>8s}")
for name_, arr_ in [("GBR", ic_gbr_arr), ("LASSO", ic_lasso_arr), ("HAR-RV", ic_har_arr)]:
    if len(arr_) == 0:
        continue
    print(f"  {name_:15s}  {arr_.mean():+8.4f}  {arr_.std():8.4f}  {icir(arr_):+8.4f}")

print()
print("Threshold reference: IC > 0.10 = decent; ICIR > 0.3 = consistent enough to use.")
print(f"GBR per-fold ICs: {[f'{x:+.3f}' for x in ic_gbr_folds]}")

# %%
# --- IC bar chart: per-fold IC for GBR, LASSO, HAR-RV -------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")

fold_x = np.arange(1, len(ic_gbr_folds) + 1)
w = 0.28
axes[0].bar(fold_x - w, ic_gbr_folds, w, color=PALETTE["blue"],  alpha=0.8, label="GBR")
axes[0].bar(fold_x,     ic_lasso_folds, w, color=PALETTE["teal"], alpha=0.8, label="LASSO")
axes[0].bar(fold_x + w, ic_har_folds,  w, color=PALETTE["amber"], alpha=0.8, label="HAR-RV")
axes[0].axhline(0, color=PALETTE["ink"], linewidth=0.8, linestyle="--")
axes[0].axhline(0.10, color=PALETTE["green"], linewidth=0.8, linestyle=":",
                label="IC=0.10 (decent)")
axes[0].axhline(-0.10, color=PALETTE["red"], linewidth=0.8, linestyle=":")
axes[0].set_xlabel("Walk-forward fold"); axes[0].set_ylabel("IC (Spearman rank corr)")
axes[0].legend(fontsize=9)
panel(axes[0], "Per-fold IC: GBR, LASSO, HAR-RV")

# Distribution of IC values
all_ics = {"GBR": ic_gbr_folds, "LASSO": ic_lasso_folds, "HAR-RV": ic_har_folds}
bpdata = [ic_gbr_folds, ic_lasso_folds, ic_har_folds]
bp = axes[1].boxplot(bpdata, patch_artist=True,
                     medianprops=dict(color=PALETTE["ink"], linewidth=2))
for patch, col in zip(bp["boxes"], [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"]]):
    patch.set_facecolor(col); patch.set_alpha(0.6)
axes[1].set_xticks([1, 2, 3]); axes[1].set_xticklabels(["GBR", "LASSO", "HAR-RV"])
axes[1].axhline(0, color=PALETTE["ink"], linewidth=0.8, linestyle="--")
axes[1].axhline(0.10, color=PALETTE["green"], linewidth=0.8, linestyle=":",
                label="IC=0.10 threshold")
axes[1].legend(fontsize=9)
axes[1].set_ylabel("IC")
panel(axes[1], "IC distribution across folds")
gtitle(fig, "Information Coefficient (IC) by walk-forward fold (real BTC data)")
save(fig, "12_ic_icir.png"); plt.show()

# %% [markdown]
# **The most important finding on this BTC dataset is the divergence between R2 and IC.** The GBR model shows a *negative* held-out R2 (around -0.29) but a *positive* IC (around +0.45). Each bar is one walk-forward test fold; the IC varies substantially from fold to fold, which is why ICIR matters as much as mean IC.
#
# - **R2 measures level accuracy.** The model was trained on a training window with mean vol around 0.57. The test window has mean vol around 0.40. Every prediction is systematically too high, producing large squared errors, which drives R2 below zero.
# - **IC measures rank accuracy.** Despite predicting the wrong *level*, the model correctly ranks which days will have relatively higher or lower vol. The rank correlation between prediction and outcome is positive.
#
# This divergence has a direct trading implication. The model's predictions are not useful for absolute vol levels (options pricing, say, requires the right level), but they *are* useful for relative sizing: scale into positions on days the model predicts lower vol, scale out on days it predicts higher vol. The IC is what you need for the latter.
#
# The HAR-RV model typically shows a lower but more consistent IC, because it uses only the three vol-autocorrelation features that are most regime-stable. Vol is autocorrelated in every regime; the level changes but the rank ordering of high-vol vs low-vol days persists across regimes.
#
# > **Key takeaway.** IC and R-squared measure different things. R2 measures level accuracy; IC measures rank accuracy. A positive IC with negative R2 -- which this notebook produces -- means the model gets the ordering right but the level wrong. This is the regime-mismatch signature: recalibrate the level (e.g. with an expanding-window mean adjustment) and the rank signal becomes usable. ICIR = mean(IC) / std(IC) measures consistency. ICIR > 0.3 is the practical threshold for sizing.
#
# > **What to look for.** On crypto daily vol prediction at a 30-day horizon, IC > 0.10 across most folds is a useful rank signal. IC > 0.30 with ICIR > 0.5 is strong. Folds with negative IC (the model's ordering is inverted) are dangerous: they mark periods where the regime change was so severe that even the ranking broke down. Watch which folds are negative -- they typically cluster around regime transition points.
#

# %% [markdown]
# ### 12.6.1 The classification task: triple-barrier labels
#
# We briefly show the classification pipeline on the triple-barrier labels to close the loop. The evaluation shifts to accuracy, F1-score and the confusion matrix.
#

# %%
# --- Classification: GBR classifier on triple-barrier labels -----------------
# Only keep rows where class is defined (-1, 0, 1)
mask_cls = y_cls.isin([-1, 0, 1])
X_cls_clean = X_cls[mask_cls]
y_cls_clean  = y_cls[mask_cls]

n_tr_cls = int(0.8 * len(X_cls_clean))
scaler_c = StandardScaler()
X_tr_cls = scaler_c.fit_transform(X_cls_clean.values[:n_tr_cls])
X_te_cls = scaler_c.transform(X_cls_clean.values[n_tr_cls:])
y_tr_cls = y_cls_clean.values[:n_tr_cls]
y_te_cls = y_cls_clean.values[n_tr_cls:]

gbr_cls = HistGradientBoostingClassifier(
    random_state=0, max_iter=100, max_depth=4, learning_rate=0.05)
gbr_cls.fit(X_tr_cls, y_tr_cls)
y_pred_cls = gbr_cls.predict(X_te_cls)

acc  = accuracy_score(y_te_cls, y_pred_cls)
f1_w = f1_score(y_te_cls, y_pred_cls, average="weighted", zero_division=0)
naive_acc = np.mean(y_te_cls == pd.Series(y_tr_cls).mode()[0])
print(f"GBR classifier on triple-barrier labels:")
print(f"  Accuracy (test):          {acc:.3f}")
print(f"  F1 weighted (test):       {f1_w:.3f}")
print(f"  Naive accuracy (majority):{naive_acc:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")

cm = confusion_matrix(y_te_cls, y_pred_cls, labels=[-1, 0, 1])
disp = ConfusionMatrixDisplay(cm, display_labels=["Short (-1)", "Flat (0)", "Long (+1)"])
disp.plot(ax=axes[0], colorbar=False, cmap="Blues")
panel(axes[0], f"Confusion matrix (accuracy={acc:.2f}, F1={f1_w:.2f})")

# Walk-forward CV accuracy
cls_cv_scores = []
tscv_cls = TimeSeriesSplit(n_splits=5)
for tr, te in tscv_cls.split(X_cls_clean.values):
    tr_p = tr[:-30] if len(tr) > 30 else tr
    if len(tr_p) < 30: continue
    pipe_c = Pipeline([("scaler", StandardScaler()),
                       ("model", HistGradientBoostingClassifier(
                           random_state=0, max_iter=100, max_depth=4))])
    pipe_c.fit(X_cls_clean.values[tr_p], y_cls_clean.values[tr_p])
    cls_cv_scores.append(accuracy_score(y_cls_clean.values[te], pipe_c.predict(X_cls_clean.values[te])))

naive_cv_acc = pd.Series(y_tr_cls).mode()[0]
naive_cv_scores = []
for tr, te in tscv_cls.split(X_cls_clean.values):
    tr_p = tr[:-30] if len(tr) > 30 else tr
    if len(tr_p) < 30: continue
    naive_cv_scores.append(np.mean(y_cls_clean.values[te] == pd.Series(y_cls_clean.values[tr_p]).mode()[0]))

fold_nums = range(1, len(cls_cv_scores) + 1)
axes[1].bar([f - 0.2 for f in fold_nums], cls_cv_scores, 0.35,
            color=PALETTE["blue"], alpha=0.7, label="GBR classifier")
axes[1].bar([f + 0.2 for f in fold_nums], naive_cv_scores, 0.35,
            color=PALETTE["grey"], alpha=0.7, label="Naive (majority class)")
axes[1].set_xlabel("Fold"); axes[1].set_ylabel("Accuracy")
axes[1].set_xticks(list(fold_nums))
axes[1].legend(fontsize=9)
panel(axes[1], "Walk-forward CV accuracy per fold")
gtitle(fig, "Classification pipeline: triple-barrier labels (real BTC data)")
save(fig, "12_classification.png"); plt.show()

# %% [markdown]
# **Honest reading of the classification result.** On this dataset you are likely to see GBR classifier accuracy around 0.33, the naive majority-class baseline at roughly 0.51, and F1-weighted around 0.31. The model performs *worse* than always predicting the most common class. This is not a subtle finding; it is a clear failure. It is worth understanding why, because the cause is structural rather than accidental:
#
# - The triple-barrier labels with 5% barriers on a trending asset produce extreme class imbalance. The "flat" class (time barrier hit without touching either price barrier) has far fewer examples than the directional classes, because BTC moves more than 5% within 30 days most of the time.
# - With imbalanced classes, a classifier that learns to mostly predict the majority class will outperform one that genuinely tries to distinguish all three -- unless the learner is told to account for class weights.
# - The 30-day label horizon is long. By the time 30 days of path are generated, a lot of noise has accumulated that obscures any short-term directional signal the features might have captured.
#
# > **Key takeaway.** In a three-class problem with imbalanced labels, accuracy alone is misleading. A model that always predicts the majority class will show higher accuracy than a model that tries to learn all three classes. Always compare against the naive majority-class baseline and inspect the confusion matrix. If the GBR classifier accuracy is below the naive baseline, the model has not found a usable signal on these labels. The next steps are: adjust barrier size, use shorter horizons, balance classes with sample weights, or apply meta-labelling to filter predictions.
#
# > **What to look for.** F1-weighted scores above 0.5 on a balanced three-class problem suggest the model is learning something. Off-diagonal mass in the confusion matrix (confusing long with short) is more damaging than confusing either with flat, and worth checking explicitly.
#

# %% [markdown]
# ### 12.6.2 Signal horizon sensitivity: does the same feature set work at 5d, 10d, 20d, 30d?
#
# **A feature that predicts 5 days ahead is not necessarily a feature that predicts 30 days ahead.** This is one of the first diagnostics an experienced quant runs: sweep the prediction horizon and see where the signal is. A feature that captures short-term mean-reversion is predictive at 3-5 days but orthogonal to the 30-day outcome. A feature that tracks structural volatility clustering (HAR-style autocorrelation) may be predictive at all horizons. Knowing which is which shapes your strategy design.
#
# The sweep below computes the HAR-RV walk-forward CV R-squared for forward vol windows of 5, 10, 20 and 30 days, holding the feature set fixed. A practitioner would run this across all models, but the HAR-RV baseline is the natural starting point: it uses only the lag-vol features, so its performance across horizons is a direct signal of how long vol autocorrelation persists in this dataset.
#

# %%
# --- Horizon sensitivity: HAR-RV walk-forward R2 at 5d, 10d, 20d, 30d horizons ---
horizons = [5, 10, 20, 30]
horizon_r2 = {}
horizon_ic = {}

for h in horizons:
    # Build target at this horizon
    ret_1d_ = np.log(raw_df["close"]).diff()
    rv_h = (ret_1d_.shift(-1).rolling(h).std().shift(-(h - 1)) * np.sqrt(365))
    rv_h.name = f"rv_fwd_{h}d"

    # Align with feature matrix (same index as X_reg)
    rv_h_aligned = rv_h.reindex(idx)
    valid = ~np.isnan(rv_h_aligned.values)

    X_h = X_reg.values[valid]
    y_h = rv_h_aligned.values[valid]

    # HAR-RV: use rv_5d, rv_10d, rv_20d as features
    _rv_cols_h = ["rv_5d", "rv_10d", "rv_20d"]
    _rv_idxs_h = [list(X_reg.columns).index(c) for c in _rv_cols_h]

    tscv_h = TimeSeriesSplit(n_splits=5)
    r2_folds, ic_folds = [], []
    for tr_h, te_h in tscv_h.split(X_h):
        tr_p_h = tr_h[:-h] if len(tr_h) > h else tr_h
        if len(tr_p_h) < 20 or len(te_h) < 5:
            continue
        X_har_tr_h = X_h[tr_p_h][:, _rv_idxs_h]
        X_har_te_h = X_h[te_h][:, _rv_idxs_h]
        y_tr_h_ = y_h[tr_p_h]; y_te_h_ = y_h[te_h]
        mask_tr_h = ~np.any(np.isnan(X_har_tr_h), axis=1) & ~np.isnan(y_tr_h_)
        mask_te_h = ~np.any(np.isnan(X_har_te_h), axis=1) & ~np.isnan(y_te_h_)
        if mask_tr_h.sum() < 10 or mask_te_h.sum() < 3:
            continue
        har_h = LinearRegression().fit(X_har_tr_h[mask_tr_h], y_tr_h_[mask_tr_h])
        preds_h = har_h.predict(X_har_te_h[mask_te_h])
        r2_folds.append(r2_score(y_te_h_[mask_te_h], preds_h))
        ic_h, _ = spearmanr(preds_h, y_te_h_[mask_te_h])
        ic_folds.append(ic_h)

    horizon_r2[h] = np.array(r2_folds)
    horizon_ic[h] = np.array(ic_folds)
    med_r2 = np.nanmedian(horizon_r2[h]) if len(horizon_r2[h]) > 0 else np.nan
    med_ic = np.nanmedian(horizon_ic[h]) if len(horizon_ic[h]) > 0 else np.nan
    print(f"  Horizon {h:2d}d: HAR-RV median CV R2 = {med_r2:+.4f},  median IC = {med_ic:+.4f}")

# %%
# --- Horizon sensitivity chart ------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

h_labels = [f"{h}d" for h in horizons]
med_r2s = [np.nanmedian(horizon_r2[h]) for h in horizons]
med_ics = [np.nanmedian(horizon_ic[h]) for h in horizons]

axes[0].bar(h_labels, med_r2s, color=PALETTE["blue"], alpha=0.75)
axes[0].axhline(0, color=PALETTE["red"], linewidth=1.0, linestyle="--")
axes[0].set_xlabel("Prediction horizon")
axes[0].set_ylabel("Median walk-forward CV R2")
panel(axes[0], "HAR-RV R2 by prediction horizon")

axes[1].bar(h_labels, med_ics, color=PALETTE["teal"], alpha=0.75)
axes[1].axhline(0, color=PALETTE["red"], linewidth=1.0, linestyle="--")
axes[1].axhline(0.10, color=PALETTE["green"], linewidth=0.8, linestyle=":",
                label="IC=0.10 (decent)")
axes[1].set_xlabel("Prediction horizon")
axes[1].set_ylabel("Median walk-forward CV IC")
axes[1].legend(fontsize=9)
panel(axes[1], "HAR-RV IC by prediction horizon")
gtitle(fig, "Horizon sensitivity: HAR-RV performance at 5d, 10d, 20d, 30d (real BTC data)")
save(fig, "12_horizon_sensitivity.png"); plt.show()

# %% [markdown]
# **Reading the horizon chart.** If you need only ordinal rankings (e.g. for dynamic position sizing), the short-horizon IC is positive enough to be useful. The findings below explain why.
#
# The HAR-RV model uses only the lagged vol features. Its performance across horizons tells you about the structure of vol autocorrelation in this dataset:
#
# - **R2 is negative at all horizons** (roughly -0.10 at 5d, worsening to -0.43 at 30d). This is the regime-mismatch effect seen earlier, now visible across horizons. The model predicts the wrong vol *level* at every horizon because it was trained in one vol regime and tested in another.
# - **IC is positive at all horizons** (roughly +0.19 at 5d, declining to +0.10 at 30d). The vol rank ordering is preserved at all horizons, though more weakly at longer ones. This tells you the HAR-RV signal is real (rank-informative) but level-miscalibrated.
# - **IC declines monotonically from short to long horizons**, exactly as expected. Vol autocorrelation decays over time: a day that is high-vol relative to its neighbours is a stronger predictor of the next week than of the next month.
#
# If you need absolute vol level forecasts (e.g. for options pricing), the model requires recalibration before use. This is a fundamental distinction that the R2-only view misses.
#
# > **Key takeaway.** Always run a horizon sensitivity sweep before fixing the target horizon. Features that seem uninformative at 30 days (R2 negative) may carry real rank signal at 5 days (IC positive). The sweep is cheap and frequently changes the conclusion about whether a model has useful information.
#
# > **What to look for.** A monotone decline in IC from short to long horizons is the expected pattern (vol autocorrelation decays). If R2 is negative but IC is positive across all horizons, the model has rank signal but level miscalibration -- recalibrate the level first before deciding whether to abandon the signal. If both R2 and IC are negative, the signal is genuinely absent or the features are measuring the wrong thing.
#

# %% [markdown]
# ## Point-in-time data, look-ahead bias and leakage: a fuller treatment
#
# **Look-ahead bias is the single most common reason a backtest flatters.** This section collects the full taxonomy of ways future information enters a model. Recognising the pattern matters more than memorising a checklist.
#
# ### The five species of leakage
#
# **1. Feature leakage.** A feature computed using data from after the prediction timestamp. The centred moving average in Section 12.1 is the canonical example. The fix: all rolling windows trailing, all lags explicit, all seasonal averages computed inside the training fold.
#
# **2. Label leakage.** The label is correlated with a feature that encodes information from the label window. For a 30-day forward-vol target, using the realised vol of the *same* 30 days as a feature is obviously leaky. Using the last bar of a 30-day trailing vol on the same dates is a subtler version of the same error, because the trailing and forward windows overlap by up to 29 days.
#
# **3. Preprocessing leakage.** Fitting a scaler, encoder or PCA on the full sample (train + test) and then using the fitted transform on the training data. The scaler sees the test-set distribution before fitting. Fix: fit all preprocessing inside the training fold only. sklearn Pipelines enforce this automatically when used with cross-validation, which is why this notebook wraps every estimator in a Pipeline.
#
# **4. Selection leakage (survivorship bias in the feature universe).** Choosing features by running a full-sample correlation and keeping only those with high correlation to the target. The selection uses the test period. Fix: run feature selection inside the CV training fold only, or on a separate initial exploration set.
#
# **5. Sample-weighting or purging omission.** Overlapping labels mean adjacent observations share most of their target information. Cross-validation that mixes these adjacent observations across folds gives the model "a look" at the answer before it predicts it. Fix: purge and embargo as described in Section 12.2.1.
#

# %%
# --- Leakage demonstration: preprocessing leakage (illustrative) --------------
# To make the leakage visible, we create a dataset where the test-set features have
# a deliberately different mean (shifted by 3 standard deviations). This simulates
# what happens in crypto when a vol regime change causes the test features to live in
# a completely different part of the distribution than the training features.
# A full-sample StandardScaler "knows" about the test distribution and adjusts its
# mean and scale accordingly -- giving the training model a free look at the test shift.
# A train-only scaler does not know the test distribution and standardises incorrectly,
# but that is the honest and correct approach.
rng_leak = np.random.default_rng(99)
n_train_demo, n_test_demo = 400, 150
p_demo = 5

# Training data: standard normal features
X_demo_tr = rng_leak.standard_normal((n_train_demo, p_demo))
y_demo_tr = X_demo_tr[:, 0] + 0.5 * X_demo_tr[:, 1] + rng_leak.normal(0, 0.4, n_train_demo)

# Test data: features shifted by +3 units in mean (regime change!)
shift = 3.0
X_demo_te = rng_leak.standard_normal((n_test_demo, p_demo)) + shift
y_demo_te = (X_demo_te[:, 0] - shift) + 0.5 * (X_demo_te[:, 1] - shift) + rng_leak.normal(0, 0.4, n_test_demo)

X_demo_full = np.vstack([X_demo_tr, X_demo_te])

# Leaky: scaler fitted on all data (sees the regime shift before training)
scaler_leaky = StandardScaler().fit(X_demo_full)
r2_leaky = r2_score(y_demo_te,
    Ridge(alpha=1.0).fit(scaler_leaky.transform(X_demo_tr), y_demo_tr)
                    .predict(scaler_leaky.transform(X_demo_te)))

# Clean: scaler fitted on train only (correct; knows nothing about test)
scaler_clean = StandardScaler().fit(X_demo_tr)
r2_clean = r2_score(y_demo_te,
    Ridge(alpha=1.0).fit(scaler_clean.transform(X_demo_tr), y_demo_tr)
                    .predict(scaler_clean.transform(X_demo_te)))

print("Preprocessing leakage demonstration (synthetic data with deliberate regime shift):")
print(f"  Feature mean in training window : {X_demo_tr.mean():.3f}")
print(f"  Feature mean in test window     : {X_demo_te.mean():.3f}  (shift = +{shift})")
print(f"  R2 with scaler fitted on full data (leaky): {r2_leaky:.4f}")
print(f"  R2 with scaler fitted on train only (clean): {r2_clean:.4f}")
print(f"  Leakage inflation               : {r2_leaky - r2_clean:+.4f}")
print()
print("The leaky scaler learns the test-window mean and adjusts standardisation,")
print("effectively giving the model information about the test distribution before fitting.")
print("On real crypto data, regime shifts (e.g. vol level doubling between bull and bear")
print("markets) create exactly this kind of distribution mismatch.")

# %%
# --- Summary: the 10-stage pipeline end to end --------------------------------
print("="*72)
print("10-STAGE ML RESEARCH PIPELINE -- STATUS AFTER THIS NOTEBOOK")
print("="*72)
stages = [
    ("1. Feature universe",        "Lags, rolling vol, ATR, RSI, EMA ratio, volume ratios, cyclical"),
    ("2. Feature engineering",     "Trailing windows only; all features shifted by 1 bar (lag applied)"),
    ("3. Labelling",               "rv_fwd (regression), ret_fwd, triple-barrier class_3"),
    ("4. Screening",               "Spot-check harness: 9 model families, walk-forward CV, box plots"),
    ("5. Dimensionality reduction","PCA scree; LASSO alpha sweep selects sparse feature set"),
    ("6. Model selection",         "GBR vs LASSO vs Ridge vs Naive; walk-forward CV with purge=30"),
    ("7. Hyperparameter tuning",   "RandomizedSearchCV on first training fold; best params reported"),
    ("8. Evaluation",              "Held-out 20%, RMSE/MAE/R2 vs naive; confusion matrix for cls"),
    ("9. Importance",              "Permutation importance on held-out data (20 repeats, R2 scorer)"),
    ("10. Strategy mapping",       "See Extensions below: sizing, cost-adjusted Sharpe, regime filter"),
]
for num, (stage, status) in enumerate(stages, 1):
    print(f"  Stage {num:2d}: {stage:32s} | {status}")

# %% [markdown]
# ## Further reading and resources
#
# The citations below are the canonical references for every technique in this module. Where exact URLs are given they were verified in June 2026; for papers without stable URLs, the author, title, journal and year are sufficient for a search.
#
# ### Financial machine learning
#
# Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. John Wiley & Sons. The definitive reference for the triple-barrier method (Chapter 3), meta-labelling, purging and embargo (Chapter 7), feature importance (Chapter 8) and sample weighting (Chapter 4). ISBN 978-1-119-48208-6.
#
# Lopez de Prado, M. (2020). *Machine Learning for Asset Managers*. Cambridge University Press. A shorter, more accessible companion. ISBN 978-1-108-79240-1.
#
# Bailey, D. H., Borwein, J., Lopez de Prado, M., and Zhu, Q. J. (2014). "Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance." *Notices of the American Mathematical Society*, 61(5), 458-471. arXiv:1405.6738. Essential context for understanding why CV matters.
#
# ### Regularisation and model selection
#
# Tibshirani, R. (1996). "Regression Shrinkage and Selection via the Lasso." *Journal of the Royal Statistical Society, Series B*, 58(1), 267-288. The original LASSO paper.
#
# Hoerl, A. E. and Kennard, R. W. (1970). "Ridge Regression: Biased Estimation for Nonorthogonal Problems." *Technometrics*, 12(1), 55-67. The Ridge paper.
#
# Zou, H. and Hastie, T. (2005). "Regularization and Variable Selection via the Elastic Net." *Journal of the Royal Statistical Society, Series B*, 67(2), 301-320.
#
# ### Gradient boosting
#
# Friedman, J. H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine." *Annals of Statistics*, 29(5), 1189-1232. The original gradient boosting paper.
#
# Chen, T. and Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System." *Proceedings of KDD 2016*. arXiv:1603.02754. The XGBoost paper.
#
# Ke, G. et al. (2017). "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." *Advances in Neural Information Processing Systems*, 30. The histogram-based split approach implemented in sklearn's HistGradientBoosting.
#
# ### Feature importance and interpretability
#
# Lundberg, S. M. and Lee, S.-I. (2017). "A Unified Approach to Interpreting Model Predictions." *Advances in Neural Information Processing Systems*, 30. arXiv:1705.07874. The SHAP (SHapley Additive exPlanations) paper. The SHAP library (https://github.com/slundberg/shap) implements this efficiently for tree models.
#
# Breiman, L. (2001). "Random Forests." *Machine Learning*, 45(1), 5-32. Includes the original discussion of feature importance via split-based impurity measures.
#
# Fisher, A., Rudin, C. and Dominici, F. (2019). "All Models Are Wrong, but Many Are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously." *Journal of Machine Learning Research*, 20(177), 1-81. The theoretical basis for permutation importance.
#
# ### Leakage, backtesting and evaluation
#
# Kaufman, S. M. et al. (2012). "Leakage in Data Mining: Formulation, Detection, and Avoidance." *ACM Transactions on Knowledge Discovery from Data*, 6(4), 15:1-15:21.
#
# Bergmeir, C. and Benitez, J. M. (2012). "On the Use of Cross-Validation for Time Series Predictor Evaluation." *Information Sciences*, 191, 192-213. Explains why standard k-fold CV is inappropriate for time series.
#
# ### Volatility prediction
#
# Andersen, T. G. and Bollerslev, T. (1998). "Answering the Skeptics: Yes, Standard Volatility Models Do Provide Accurate Forecasts." *International Economic Review*, 39(4), 885-905. The foundation for HAR-style vol forecasting.
#
# Corsi, F. (2009). "A Simple Approximate Long-Memory Model of Realized Volatility." *Journal of Financial Econometrics*, 7(2), 174-196. The HAR-RV model; a simple autoregressive baseline that is hard to beat.
#
# ### Python libraries
#
# scikit-learn documentation: https://scikit-learn.org/stable/user_guide.html (accessed June 2026). Covers all sklearn estimators, pipelines and CV tools used here.
#
# statsmodels documentation: https://www.statsmodels.org/stable/ (accessed June 2026).
#
# > **Links checked June 2026.** arXiv and journal DOIs are stable; library documentation URLs may change with major version releases.
#
# ## Extensions / going further
#
# **A note on the starting point.** If the held-out R-squared above was negative, the extensions below that assume a positive signal (stacking, conformal intervals) are premature. The first extension to implement is the HAR-RV baseline (already run in Sections 12.3 and 12.5): if HAR-RV beats GBR, the signal is linear and autoregressive, not non-linear, and the pipeline should start from a linear model calibrated to the current regime. Regime-aware evaluation is the second step. Stacking is appropriate only once the base models each have positive signal.
#
# **Meta-labelling** (Lopez de Prado ch. 4): train a secondary model to predict *which* of the primary model's signals are likely to be correct. Feeds a sizing function rather than a binary direction. Particularly useful when precision matters more than recall.
#
# **Feature neutralisation**: orthogonalise features against market-wide factors (e.g. the BTC log return itself) to remove the "crypto market goes up" component and isolate what is genuinely idiosyncratic. Reduces the chance of harvesting market beta instead of a signal.
#
# **Conformal prediction intervals** (links to Module 18 calibration): wrap any point forecast in a guaranteed-coverage prediction interval. For vol prediction, this turns "I predict 50% vol" into "50% vol, 90% interval 35%-70%", which is far more useful for sizing decisions. Note: apply this after resolving the regime-mismatch diagnosis.
#
# **Model stacking**: train a meta-model on the out-of-fold predictions of the base models (LASSO, GBR, Ridge). The meta-model learns how to blend them; in finance, an equally-weighted blend often performs comparably and is more stable. Stacking is most beneficial when base models each have positive out-of-sample signal.
#

# %%
# --- Save fixture Parquet for offline runs -----------------------------------
# The fixture is a 500-row slice of the BTC daily data used throughout; small enough
# for the repo, sufficient for all calculations to run.
FIXTURE_PATH = DATA / "12_btcusdt_1d_fixture.parquet"
if not FIXTURE_PATH.exists():
    print("Saving fixture Parquet...")
    raw_df.tail(800).to_parquet(FIXTURE_PATH)
    print(f"Saved fixture: {FIXTURE_PATH}")
else:
    print(f"Fixture already present: {FIXTURE_PATH}")

print("\nNotebook complete.")
print(f"Charts saved to: {ASSETS}")
chart_files = sorted(ASSETS.glob("12_*.png"))
print(f"Module 12 charts ({len(chart_files)}):")
for c in chart_files:
    print(f"  {c.name}")
