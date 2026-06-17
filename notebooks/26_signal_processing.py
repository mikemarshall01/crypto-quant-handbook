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
# # Module 26: Signal processing and spectral methods
#
# **A price series is a signal. A century of signal-processing tools was built to pull
# the slow part, the repeating part and the noise apart from one another.** Modules 02 and
# 11 treated a return series in the time domain: its mean, its variance, its
# autocorrelation. This module changes the lens. It asks what the series is made of, and at
# what scale. Is there a daily cycle hiding in the volume? Is the "trend" a real slow
# component, or just noise that happens to drift? Can a smoother see the underlying move
# without lagging a week behind it? And when two signals overlap, how do you strip the
# shared part out, so what is left carries new information?
#
# The **frequency domain** (describing a series by the cycles it contains) and the
# **time-frequency domain** (cycles plus when each one was active) answer these questions.
# The module sits in Part III, the methods toolbox, right after Module 11 (statistics and
# signals). It assumes you are comfortable with stationarity, autocorrelation, and the idea
# that a financial series is mostly noise. Module 11 measured *how strong* a calendar effect
# is. This module shows you the machinery to *find, separate and remove* cyclical and trend
# components properly. Throughout, a synthetic demonstration on hand-built data comes before
# each real-data application, so the answer is known before the unknown begins.
#
# Short **Key takeaway** callouts mark the lines worth remembering. **What to look for**
# callouts name the figures, values and thresholds that matter, and say what good, bad and
# borderline look like. If you only skim, read those.
#
# **What we will cover**
#
# 1. Fourier analysis, the periodogram and low-pass filtering (and the lag tax every causal
#    filter charges)
# 2. Wavelets and multi-resolution analysis: when the cycle itself moves through time
# 3. STL decomposition and Fourier seasonal features: separating trend, season and remainder
# 4. Orthogonalisation and factor neutralisation: stripping the shared part out of a signal
#
# A **Further reading and resources** section at the end collects the canonical papers,
# books and documentation behind every technique used here.
#
# > **Data:** free Binance public klines (no key), FRED macro series via
# > `pandas_datareader` (no key), and equities via `yfinance` (no key). Each fetch is cached
# > to `data/` and falls back to a committed fixture, then to clearly labelled synthetic
# > data, so the notebook **always executes offline**.
# > Nothing here is investment advice. It is an educational walkthrough of a classical
# > toolkit, with its weaknesses stated as plainly as its strengths.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf
from statsmodels.tsa.seasonal import STL
from scipy.signal import periodogram, butter, filtfilt, savgol_filter
import pywt

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA = Path.cwd().parent / "data"; DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name)
    return fig

# Title helpers for MULTI-PANEL grids. House rule: titled() (title + subtitle stack)
# is for full-width single charts only; small subplots get ONE short title each via
# panel(), with shared context carried in the figure suptitle via gtitle().
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ### A note on the data-loading pattern
#
# Each real-data block below tries three sources in order: a live keyless fetch, a committed
# Parquet fixture under `data/`, and finally a synthetic fallback that is *clearly labelled*
# whenever it is used. This is what lets a teaching notebook run on a plane. The helper below
# tries to load a cached fixture; if it is absent, it runs a fetch function and caches the
# result. If both fail it returns `None`, and the calling cell substitutes labelled synthetic
# data so the lesson still executes.

# %%
def load_or_fetch(fixture_name: str, fetch_fn):
    """Return a cached fixture if present; else fetch, cache and return; else None.

    ``fetch_fn`` is a zero-argument callable that returns a DataFrame/Series, called only
    when the fixture is missing. Any network error is swallowed and reported, so the
    notebook can fall through to a synthetic fallback rather than crashing offline.
    """
    path = DATA / fixture_name
    if path.exists():
        try:
            return pd.read_parquet(path)
        except Exception as e:                       # corrupt cache: re-fetch below
            print(f"  cache read failed ({e}); re-fetching")
    try:
        obj = fetch_fn()
        if obj is None or len(obj) == 0:
            return None
        df = obj.to_frame() if isinstance(obj, pd.Series) else obj
        df.to_parquet(path)
        return df
    except Exception as e:
        print(f"  live fetch failed ({type(e).__name__}: {str(e)[:80]}); "
              "falling back")
        return None

# %% [markdown]
# ## 1. Fourier analysis, the periodogram and low-pass filtering
#
# **Any wiggly line can be rebuilt by stacking simple waves, and Fourier analysis tells you
# exactly which waves and how loud each one is.** That one fact powers MP3 compression, image
# formats, noise-cancelling headphones, and here, the question: does this market series
# contain a repeating cycle, and can I separate the slow part from the fast part?
#
# Press three keys together and your ear hears one rich sound, but a tuner app draws three
# sharp spikes, one per note, because the combined pressure wave is just those three pure
# tones added up. Fourier analysis is that tuner app for any signal. It takes a wiggly line
# in time and reports, for every frequency, *how much* of that frequency is present. The
# **periodogram** is the bar chart of those amounts, the loudness at each pitch. A tall spike
# means a strong, regular cycle at that frequency. A flat carpet of small bars means no
# dominant cycle, just noise spread evenly across all pitches.
#
# A few definitions, used freely from here on. A **cycle** repeats every so many samples. Its
# **period** is how many samples one repeat takes (24 hours, say). Its **frequency** is one
# divided by the period (cycles per sample). High frequency means a fast wiggle (a period of
# a few samples); low frequency means a slow swell (a period of hundreds of samples). A
# **low-pass filter** keeps the low frequencies, the slow swell, and removes the high ones,
# the fast wiggle. That is exactly what "smoothing" means, expressed in the frequency domain.
#
# We start with data we built ourselves, so the answer is known. The synthetic series below
# is three pure cosine waves (periods of 50, 12 and 4 samples) plus random noise. The
# periodogram should light up at exactly those three periods and nowhere else.

# %%
# --- SYNTHETIC: three known waves buried in noise (illustrative) --------------
rng = np.random.default_rng(7)
N = 1000
t = np.arange(N)
true_periods = [50, 12, 4]
true_amps = [3.0, 1.5, 0.8]
clean = sum(a * np.cos(2 * np.pi * t / p) for a, p in zip(true_amps, true_periods))
noisy = clean + rng.normal(0, 2.0, N)               # bury the waves in noise

# Periodogram via scipy. fs=1 means "per sample"; we convert frequency -> period = 1/freq.
freqs, power = periodogram(noisy, fs=1.0, detrend="constant")
periods = np.where(freqs > 0, 1.0 / np.where(freqs > 0, freqs, np.nan), np.nan)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
axes[0].plot(t[:200], noisy[:200], color=PALETTE["grey"], linewidth=0.8, label="noisy signal")
axes[0].plot(t[:200], clean[:200], color=PALETTE["blue"], linewidth=1.6, label="true (hidden) signal")
axes[0].legend(); panel(axes[0], "Three waves + noise (first 200 samples)")
axes[0].set_xlabel("Sample")
mask = freqs > 0
axes[1].plot(periods[mask], power[mask], color=PALETTE["teal"], linewidth=1.0)
for p in true_periods:
    axes[1].axvline(p, color=PALETTE["red"], linestyle="--", linewidth=1)
axes[1].set_xlim(2, 80); panel(axes[1], "Periodogram: spikes at the true periods")
axes[1].set_xlabel("Period (samples per cycle)"); axes[1].set_ylabel("Power")
gtitle(fig, "The periodogram is a tuner app for a signal (synthetic data, illustrative)")
save(fig, "26_periodogram_synthetic.png"); plt.show()

peak_periods = periods[mask][np.argsort(power[mask])[::-1][:3]]
print("Three loudest periods recovered:", np.sort(np.round(peak_periods, 1)),
      " | true:", sorted(true_periods))

# %% [markdown]
# Three sharp spikes sit on the red dashed lines at periods 50, 12 and 4, while
# everything else settles into the low ragged carpet of the noise. The left panel shows the
# noisy series almost burying the clean signal; the right panel pulls the structure straight
# back out. The recovered peak periods printed underneath match the three we built in. That
# contrast -- sharp spikes for genuine cycles, a flat carpet for noise -- is the entire
# reading skill for a periodogram.
#
# ### The maths with every term explained
#
# The **discrete Fourier transform (DFT)** decomposes a finite signal into complex sinusoidal
# coefficients (numbers that record the amplitude and phase of each frequency). The **forward
# DFT** is the analysis step, what `scipy.fft.fft` and `scipy.signal.periodogram` compute. It
# maps the time-domain signal to frequency-domain coefficients:
#
# $$X_k = \sum_{t=0}^{N-1} x_t \cdot \exp\!\left(\frac{-2\pi i\, k\, t}{N}\right)$$
#
# where:
# - $x_t$ is the observed value at time index $t = 0, 1, \dots, N-1$,
# - $N$ is the total number of samples in the series,
# - $k$ is the frequency bin index (integer from 0 to $N-1$),
# - $X_k$ is the complex Fourier coefficient for bin $k$, capturing amplitude and phase,
# - $i = \sqrt{-1}$ is the imaginary unit,
# - $k/N$ is the frequency in cycles per sample (so period $= N/k$ samples).
#
# The **inverse DFT** is the synthesis step. It reconstructs the original signal from those
# coefficients:
#
# $$x_t = \frac{1}{N} \sum_{k=0}^{N-1} X_k \cdot \exp\!\left(\frac{2\pi i\, k\, t}{N}\right)$$
#
# The **periodogram** converts each complex coefficient to a real power (loudness) value:
#
# $$P_k = \frac{|X_k|^2}{N}$$
#
# where:
# - $|X_k|^2 = X_k \cdot \overline{X_k}$ is the squared magnitude (real$^2$ + imaginary$^2$),
# - dividing by $N$ normalises so that power is independent of series length.
#
# We use `scipy.signal.periodogram`, which handles this normalisation and accepts
# `detrend="constant"` to subtract the mean first. A non-zero mean dumps all its power into
# $k = 0$ and would dwarf every other bin.
#
# **Spectral leakage: why real-world spikes are smeared, not sharp.** The periodogram is
# "noisy by construction" for two reasons. First, each bin's variance does not shrink as you
# add data; the estimator is inconsistent. Second, and more important in practice, comes
# **spectral leakage**. If a true cycle's period does not divide evenly into the window length
# $N$, the DFT cannot fit it into a single bin, so its power spills into neighbouring bins.
# The result is a smeared hump instead of a sharp spike. This is why the funding-cycle spike
# at 8 hours in BTC perpetual data often looks broad rather than needle-sharp. The fix is to
# **taper** the series before the FFT: multiply by a Hann or Tukey window, which fades the
# edges of the window towards zero and so reduces the power that leaks out of them. See
# Percival & Walden (1993) in the Further reading section.

# %%
# --- CONCEPT CHART: spectral leakage -- sharp vs smeared spike (synthetic) -------
# A cycle whose period divides exactly into N lands on a single DFT bin (sharp).
# A cycle whose period is slightly off-grid leaks power into neighbouring bins (smeared).
rng_leak = np.random.default_rng(99)
N_leak = 256
t_leak = np.arange(N_leak)

# Exact period: 32 samples divides evenly into 256 (256/32 = 8, an integer bin).
exact_period = 32.0
off_period   = 35.7   # does NOT divide evenly into 256 -> leakage

sig_exact = np.cos(2 * np.pi * t_leak / exact_period)
sig_off   = np.cos(2 * np.pi * t_leak / off_period)

# Hann taper: reduces leakage by weighting the edges of the window towards zero.
hann = np.hanning(N_leak)

def _pgram(x):
    f, p = periodogram(x, fs=1.0, detrend="constant")
    per = np.where(f > 0, 1.0 / np.where(f > 0, f, np.nan), np.nan)
    mask = f > 0
    return per[mask], p[mask]

per_exact, pow_exact = _pgram(sig_exact)
per_off,   pow_off   = _pgram(sig_off)
per_off_h, pow_off_h = _pgram(sig_off * hann)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
axes[0].plot(per_exact, pow_exact, color=PALETTE["blue"], linewidth=1.2)
axes[0].axvline(exact_period, color=PALETTE["red"], linestyle="--", linewidth=1)
axes[0].set_xlim(10, 80); panel(axes[0], "Exact fit: one sharp spike")
axes[0].set_xlabel("Period (samples)"); axes[0].set_ylabel("Power")

axes[1].plot(per_off, pow_off, color=PALETTE["amber"], linewidth=1.2)
axes[1].axvline(off_period, color=PALETTE["red"], linestyle="--", linewidth=1)
axes[1].set_xlim(10, 80); panel(axes[1], "Off-grid: leakage smears the peak")
axes[1].set_xlabel("Period (samples)")

axes[2].plot(per_off_h, pow_off_h, color=PALETTE["teal"], linewidth=1.2)
axes[2].axvline(off_period, color=PALETTE["red"], linestyle="--", linewidth=1)
axes[2].set_xlim(10, 80); panel(axes[2], "Off-grid + Hann taper: leakage reduced")
axes[2].set_xlabel("Period (samples)")

gtitle(fig, "Spectral leakage: off-grid cycles smear across bins; tapering helps (synthetic)")
save(fig, "26_spectral_leakage.png"); plt.show()

# %% [markdown]
# The left panel is a textbook spike at period 32, because the cycle fits perfectly into the
# 256-sample window: one bin, one spike. The middle panel runs the same analysis on a period
# of 35.7. The peak is still roughly in the right place, but it has broadened into a hump,
# with noticeable power in the adjacent bins. The right panel applies a Hann taper first
# (multiply the series by a bell-shaped weight that fades smoothly to zero at both ends),
# which concentrates the power back towards the true period. In real BTC data, a smeared
# 8-hour or 24-hour spike is almost always leakage, not evidence that the cycle spans a broad
# band of periods.
#
# ### Nyquist sampling theorem and aliasing
#
# Take a 30-minute cycle in BTC tick data. Resample to 1-hour bars and that cycle is now
# faster than the sampling grid can resolve: there are not enough time points to pin down one
# full oscillation. Worse, the cycle **aliases**. It folds back and shows up in the
# periodogram as a spurious lower-frequency spike at a completely wrong period, masquerading
# as a real market rhythm when it is only a sampling artefact.
#
# The underlying limit is the **Nyquist theorem**. When you sample at intervals of $\Delta t$
# (once per hour, say), the highest frequency you can observe without ambiguity is
#
# $$f_{\max} = \frac{f_s}{2} = \frac{1}{2\,\Delta t}$$
#
# which corresponds to a **minimum observable period of $2\,\Delta t$ (two samples per
# cycle)**. Cycles faster than this limit are **unrecoverable**: they alias onto the wrong
# frequency, and no analysis can tell the ghost from a genuine slower cycle.

# %%
# --- CONCEPT CHART: Nyquist aliasing (synthetic) ---------------------------------
# Sampling rate fs = 1 sample/hour. Nyquist limit = 0.5 cyc/hr = period 2 hours.
# A 3-hour cycle is safely within the limit. A 1.4-hour cycle is BELOW the limit
# and aliases onto a different, spurious frequency.

fs = 1.0          # 1 sample per hour
N_alias = 200
t_alias = np.arange(N_alias)

true_period  = 3.0           # safely above Nyquist minimum (period > 2 samples)
alias_period = 1.4           # BELOW Nyquist: 1.4 < 2 samples per cycle

sig_ok    = np.cos(2 * np.pi * t_alias / true_period)
sig_alias = np.cos(2 * np.pi * t_alias / alias_period)

per_ok,    pow_ok    = _pgram(sig_ok)
per_alias, pow_alias = _pgram(sig_alias)

# Where does the aliased frequency appear?
alias_freq_true = 1.0 / alias_period          # true frequency
alias_freq_obs  = abs(alias_freq_true - round(alias_freq_true / fs) * fs)  # folded
alias_period_obs = 1.0 / alias_freq_obs if alias_freq_obs > 0 else np.nan

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
axes[0].plot(per_ok, pow_ok, color=PALETTE["blue"], linewidth=1.2)
axes[0].axvline(true_period, color=PALETTE["red"], linestyle="--", linewidth=1,
                label=f"true period = {true_period}h")
axes[0].set_xlim(1.5, 20); axes[0].legend()
panel(axes[0], f"Safe: period {true_period}h > 2 x sampling interval")
axes[0].set_xlabel("Period (hours)"); axes[0].set_ylabel("Power")

axes[1].plot(per_alias, pow_alias, color=PALETTE["amber"], linewidth=1.2)
axes[1].axvline(alias_period, color=PALETTE["red"], linestyle="--", linewidth=1,
                label=f"true period = {alias_period}h")
axes[1].axvline(alias_period_obs, color=PALETTE["teal"], linestyle="--", linewidth=1.4,
                label=f"aliased to ~{alias_period_obs:.1f}h")
axes[1].set_xlim(1.5, 20); axes[1].legend()
panel(axes[1], f"Aliased: period {alias_period}h < Nyquist 2h -> spurious spike")
axes[1].set_xlabel("Period (hours)")

gtitle(fig, "Aliasing: sub-Nyquist cycles fold back as spurious frequencies (synthetic)")
save(fig, "26_nyquist_aliasing.png"); plt.show()

print(f"Nyquist limit at fs=1/hour: minimum period = 2 hours.")
print(f"A {alias_period}h cycle aliases and appears at period ~{alias_period_obs:.1f}h -- a ghost.")

# %% [markdown]
# The 1.4-hour cycle does not land where it belongs. Instead it appears as a spike at a
# completely wrong period. The left panel recovers the 3-hour cycle cleanly at its true
# period; the right shows the ghost. This is not a software bug; it is a mathematical
# certainty. **Practical rule:** before running a periodogram on resampled bar data, check
# that the shortest cycle you could plausibly care about (2-hour funding intervals, 4-hour
# blocks) has a period of at least two samples in your bar size. From hourly bars, cycles
# shorter than 2 hours are simply not detectable.
#
# > **What to look for.** A genuine cycle is a **tall, narrow spike that stands several times
# > above the surrounding carpet**, at a period that makes economic sense (24h, 7d, a funding
# > interval). A broad smear is usually spectral leakage. A spike at an implausible period you
# > cannot explain by a known market rhythm may be an alias of a faster cycle from a coarser
# > resampling step. Be sceptical: the periodogram is *noisy by construction* on real returns,
# > which are close to white noise, so the carpet is nearly flat. Treat any single unexplained
# > spike as a hypothesis, not a finding.
#
# **Now the real data, three asset classes.** Returns themselves are almost spectrally flat,
# which is itself the lesson. So for the cycle hunt we use series where a cycle plausibly
# exists: crypto **trading volume** (which has a strong time-of-day rhythm), and a macro
# series with a known annual season. We load Binance BTC hourly bars first.

# %%
# --- REAL DATA: Binance BTC hourly bars (fixture -> live -> synthetic) ---------
def _fetch_btc_hourly():
    df = get_klines("BTCUSDT", interval="1h", start="2024-01-01", end="2024-06-01")
    return df[["close", "volume"]]

btc_h = load_or_fetch("26_btc_hourly.parquet", _fetch_btc_hourly)
USING_SYNTH_BTC = btc_h is None
if USING_SYNTH_BTC:
    # Labelled synthetic fallback: a flat-return price plus a strong 24h volume cycle.
    print("Using SYNTHETIC BTC hourly data (offline fallback).")
    n = 24 * 150
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    hour = idx.hour.values
    vol = (1.0 + 0.6 * np.cos(2 * np.pi * (hour - 16) / 24)        # peak ~16:00 UTC
           + 0.15 * (idx.dayofweek.values >= 5)) * np.exp(rng.normal(0, 0.3, n))
    price = 42000 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    btc_h = pd.DataFrame({"close": price, "volume": vol * 1000}, index=idx)

btc_h.index = pd.to_datetime(btc_h.index, utc=True)
print(f"{len(btc_h)} hourly bars, {btc_h.index[0]} -> {btc_h.index[-1]}")
btc_h.tail(3)

# %% [markdown]
# **The contrast that matters: returns are flat, volume is not.** Below we put the
# periodogram of hourly *log returns* next to the periodogram of hourly *log volume*. The
# returns should be a flat carpet: if a tradeable hourly cycle existed in returns, it would
# have been arbitraged away. The volume should show a clear spike at a period of 24 hours,
# because exchange activity follows the world's waking hours, and that is *not* arbitraged
# away because it is a usage pattern, not a price prediction.

# %%
log_ret = np.log(btc_h["close"]).diff().dropna()
log_vol = np.log(btc_h["volume"].replace(0, np.nan)).dropna()

f_r, p_r = periodogram(log_ret.values, fs=1.0, detrend="constant")
f_v, p_v = periodogram(log_vol.values, fs=1.0, detrend="constant")
per_r = np.where(f_r > 0, 1.0 / np.where(f_r > 0, f_r, np.nan), np.nan)
per_v = np.where(f_v > 0, 1.0 / np.where(f_v > 0, f_v, np.nan), np.nan)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
m_r = f_r > 0
axes[0].plot(per_r[m_r], p_r[m_r], color=PALETTE["grey"], linewidth=0.8)
axes[0].set_xlim(2, 60); panel(axes[0], "Hourly RETURNS: a flat carpet (no cycle)")
axes[0].set_xlabel("Period (hours)"); axes[0].set_ylabel("Power")
m_v = f_v > 0
axes[1].plot(per_v[m_v], p_v[m_v], color=PALETTE["teal"], linewidth=1.0)
axes[1].axvline(24, color=PALETTE["red"], linestyle="--", linewidth=1, label="24h")
axes[1].axvline(12, color=PALETTE["amber"], linestyle="--", linewidth=1, label="12h")
axes[1].set_xlim(2, 60); axes[1].legend(); panel(axes[1], "Hourly VOLUME: a 24h spike")
axes[1].set_xlabel("Period (hours)"); axes[1].set_ylabel("Power")
gtitle(fig, "Returns carry no cycle; volume carries a daily rhythm (real Binance data)")
save(fig, "26_periodogram_btc.png"); plt.show()

# The very lowest frequencies (slow multi-week drift in activity) carry the most raw power,
# so to surface the *cyclical* rhythm we look for the loudest peak in the sub-48h band.
band = m_v & (per_v >= 3) & (per_v <= 48)
top_vol_period = per_v[band][np.argmax(p_v[band])]
print(f"Loudest cycle in the 3-48h band of hourly log-volume: period = {top_vol_period:.1f} "
      f"hours (the daily activity rhythm; returns have no comparable spike).")

# %% [markdown]
# **The flat returns carpet is the efficient-market null made visible**: no free lunch sitting
# at any single frequency. The volume spike is a genuine, non-tradeable usage rhythm. Together
# they teach the discipline. Finding a cycle in an auxiliary series (volume, activity) is
# common and real; finding one in returns is rare and usually spurious. In crypto, the 24-hour
# volume rhythm reflects global waking hours and the US/Asia handover, and perpetual-futures
# venues add an extra cycle at the **8-hour funding interval** (the interval at which longs
# and shorts exchange a funding payment), which you can sometimes see as a secondary spike.
# None of this predicts the *direction* of returns. It predicts *when liquidity is thick*,
# which matters for execution (Module 04), not for alpha.
#
# **From spectrum to smoothing: the low-pass filter.** A low-pass filter keeps the slow part
# and discards the fast part. The crudest version does it directly in the frequency domain:
# transform to frequencies, zero out everything above a cutoff, transform back. The result is
# a smoothed series. The synthetic demonstration below low-pass-filters our three-wave signal
# at a cutoff that keeps only the period-50 swell. You should see the fast wiggles vanish
# while the slow swell survives intact.

# %%
# --- SYNTHETIC: low-pass filtering in the frequency domain (illustrative) ------
def fft_lowpass(x, keep_period_at_least):
    """Zero out frequencies faster than 1 / keep_period_at_least, then invert.

    Anything with a period SHORTER than keep_period_at_least is removed (it is too fast),
    so a larger threshold keeps only slower swells. This is a non-causal (centred) filter:
    it uses the whole series at once and so must not be used for live signals (see below).
    """
    x = np.asarray(x, dtype=float)
    coeffs = np.fft.rfft(x - x.mean())
    fr = np.fft.rfftfreq(len(x), d=1.0)
    cutoff = 1.0 / keep_period_at_least
    coeffs[fr > cutoff] = 0.0
    return np.fft.irfft(coeffs, n=len(x)) + x.mean()

smooth = fft_lowpass(noisy, keep_period_at_least=25)   # keep only the slow swell

fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(t[:300], noisy[:300], color=PALETTE["grey"], linewidth=0.7, label="noisy")
ax.plot(t[:300], clean[:300], color=PALETTE["blue"], linewidth=1.4, label="true signal")
ax.plot(t[:300], smooth[:300], color=PALETTE["amber"], linewidth=1.8, label="low-pass filtered")
ax.legend(); titled(ax, "A low-pass filter recovers the slow swell",
                    "Cutoff keeps periods >= 25 samples. Fast wiggles removed; the slow component survives.")
ax.set_xlabel("Sample")
save(fig, "26_lowpass_synthetic.png"); plt.show()

corr_recovered = np.corrcoef(smooth, clean)[0, 1]
print(f"Correlation of the filtered series with the true hidden signal: {corr_recovered:.3f}")

# %% [markdown]
# The amber filtered line tracks the blue true signal while ignoring the grey noise, and the
# correlation printed underneath is high. The filter rebuilt the slow component without ever
# being told what it was: it simply kept the low frequencies and discarded the rest.
#
# **The crucial catch, treated at length because this is where backtests die.** The FFT
# low-pass above is a **non-causal** filter: at sample `t` it uses values from *after* `t`,
# because the transform sees the whole series at once. That is harmless for *describing*
# history in a chart, and fatal for *trading*.
#
# If you smooth a price with a centred filter and then act on the smoothed value at time `t`,
# you have used future prices to decide a past trade. This is the classic **look-ahead /
# leakage** trap. It is especially seductive with filters, because the smoothed line looks so
# clean and prescient -- precisely because it cheated.
#
# The demonstration below makes the leak concrete and puts a number on its cost. We compare
# two smoothers of the same noisy series:
# - a **centred (non-causal)** moving average, which peeks at the future, and
# - a **trailing (causal)** moving average, which uses only the past.
#
# Then we measure the **lag**: how many samples late the causal smoother is when it turns a
# corner. Centred filters have *zero* lag because they cheat. Causal filters always lag, and
# that lag is the unavoidable tax you pay for not seeing the future.

# %%
# --- SYNTHETIC: causal vs non-causal smoothing and the lag tax (illustrative) --
rng2 = np.random.default_rng(19)
n = 400
step = np.where(np.arange(n) < 200, 0.0, 5.0)         # a clean regime shift at t=200
sig = step + rng2.normal(0, 1.0, n)
sig = pd.Series(sig)

W = 21
centred = sig.rolling(W, center=True, min_periods=1).mean()
trailing = sig.rolling(W, center=False, min_periods=1).mean()
# Lag of the trailing MA at the step: where does it first cross halfway (2.5)?
cross_true = 200
cross_trail = int((trailing.values[200:] > 2.5).argmax()) + 200
lag_trailing = cross_trail - cross_true

fig, ax = plt.subplots(figsize=(11, 4.4))
ax.plot(sig.values, color=PALETTE["grey"], linewidth=0.6, label="noisy signal")
ax.plot(step, color=PALETTE["ink"], linewidth=1.0, linestyle=":", label="true step")
ax.plot(centred.values, color=PALETTE["blue"], linewidth=1.6, label="centred MA (peeks at future)")
ax.plot(trailing.values, color=PALETTE["amber"], linewidth=1.6, label="trailing MA (causal, lags)")
ax.axvline(200, color=PALETTE["red"], linestyle="--", linewidth=1)
ax.legend(loc="upper left")
titled(ax, "The lag tax: causal filters always arrive late at a turn",
       f"Centred filter turns instantly (it cheats). Trailing filter lags ~{lag_trailing} samples behind the step.")
ax.set_xlabel("Sample  (red dashed = the true regime shift)")
save(fig, "26_filter_lag.png"); plt.show()

print(f"Trailing moving average reaches the halfway mark {lag_trailing} samples "
      f"AFTER the true shift. The centred filter appears to turn instantly only because "
      f"it uses values from after the turn.")

# %% [markdown]
# The blue centred line bends at the step almost exactly on the red dashed line, looking
# impressively responsive, because half its window sits in the future. The amber trailing line
# is visibly late, reaching the halfway point a number of samples after the true shift (the
# printed lag). That lag is not a bug to be tuned away; it is the price of honesty. The only
# way to reduce it is a shorter window, which lets more noise through. **Smoothness and
# timeliness trade off against each other**, and any filter that seems to give you both for
# free is reading the future.
#
# > **What to look for.** Before trusting any smoothed series in a strategy, ask one question:
# > *is this filter causal?* A trailing/rolling window, an exponential moving average, a
# > one-sided Savitzky-Golay or a causal Butterworth are fine. A centred rolling window, an FFT
# > low-pass over the whole series, or any `filtfilt` (zero-phase) call is **non-causal** and
# > must be confined to charts and post-hoc description. The tell-tale of a leaked filter in a
# > backtest: the equity curve looks too smooth and the signal seems to anticipate turns. If
# > your smoother predicts the future, it is because it saw the future.
#
# **Real data: smoothing macro and crypto, honestly.** We apply a causal low-pass to two real
# series: US **industrial production** from FRED (a slow macro series where the trend is the
# point) and BTC daily price. We use a causal Butterworth low-pass. (`filtfilt` is the
# zero-phase, non-causal version; we deliberately apply the filter forward only, `lfilter`-style, which is causal.) We
# compare it to a naive trailing moving average. The point is interpretive, not a trade: a
# frequency-domain filter and a moving average are *both* low-pass filters, just with
# different shapes.

# %%
# --- REAL DATA: FRED industrial production (fixture -> live -> synthetic) -------
def _fetch_indpro():
    import pandas_datareader.data as web
    s = web.DataReader("INDPRO", "fred", dt.datetime(2000, 1, 1), dt.datetime(2025, 1, 1))
    return s

indpro_df = load_or_fetch("26_fred_indpro.parquet", _fetch_indpro)
if indpro_df is None:
    print("Using SYNTHETIC industrial-production data (offline fallback).")
    midx = pd.date_range("2000-01-01", periods=300, freq="MS")
    trend = 80 + 0.08 * np.arange(300)
    season = 2.0 * np.cos(2 * np.pi * midx.month / 12)
    shock = np.zeros(300); shock[110:116] = -12          # a synthetic recession dip
    indpro = pd.Series(trend + season + shock + rng.normal(0, 0.8, 300),
                       index=midx, name="INDPRO")
else:
    indpro = indpro_df.iloc[:, 0].dropna()
    indpro.name = "INDPRO"

print(f"Industrial production: {len(indpro)} monthly points, "
      f"{indpro.index[0].date()} -> {indpro.index[-1].date()}")

# %%
def causal_butter_lowpass(x, cutoff_period, order=3):
    """One-directional (causal) Butterworth low-pass. cutoff_period in samples.

    We filter forward only (not filtfilt) so the output at time t uses only past inputs,
    which is the version that is safe to act on in a live setting.
    """
    from scipy.signal import lfilter
    x = np.asarray(x, dtype=float)
    wn = (1.0 / cutoff_period) / 0.5                  # normalised to Nyquist (= 0.5 cyc/sample)
    wn = min(max(wn, 1e-3), 0.99)
    b, a = butter(order, wn, btype="low")
    return lfilter(b, a, np.asarray(x, dtype=float).copy())

ip_vals = indpro.values
ip_butter = causal_butter_lowpass(ip_vals, cutoff_period=18)      # keep ~1.5y+ swells
ip_ma = pd.Series(ip_vals).rolling(12, min_periods=1).mean().values

fig, ax = plt.subplots(figsize=(11, 4.4))
ax.plot(indpro.index, ip_vals, color=PALETTE["grey"], linewidth=0.8, label="industrial production")
ax.plot(indpro.index, ip_butter, color=PALETTE["blue"], linewidth=1.8, label="causal Butterworth low-pass")
ax.plot(indpro.index, ip_ma, color=PALETTE["amber"], linewidth=1.5, label="12-month trailing MA")
ax.legend(); titled(ax, "Two low-pass filters on US industrial production (FRED)",
                    "A Butterworth filter and a moving average are both low-pass; the MA just has a blunter shape.")
ax.set_ylabel("Index (2017=100)")
save(fig, "26_lowpass_indpro.png"); plt.show()

print("Both filters track the slow trend; the Butterworth has a sharper frequency cutoff, "
      "the moving average a gentler roll-off but is simpler and just as causal.")

# %% [markdown]
# Smoothing *is* low-pass filtering. The choice between a moving average, an exponential moving
# average and a Butterworth filter is a choice about the *shape* of the frequency cutoff (how
# abruptly high frequencies are killed), not about whether you are filtering at all. The
# familiar trading indicators (SMA, EMA, MACD) are all low-pass or band-pass filters in
# disguise, and they all carry the lag tax. In macro, industrial production is a textbook case
# where the low-frequency trend *is* the signal of interest and the high-frequency wiggle is
# genuinely noise, so heavy smoothing is defensible. In crypto the opposite often holds: the
# high-frequency part of a return series is where the action is, and over-smoothing throws
# away the very moves you trade while leaving you lagging every reversal.
#
# > **Key takeaway.** The periodogram answers "what cycles are in here?" (sharp spike =
# > genuine cycle, flat carpet = noise). A low-pass filter answers "show me the slow part",
# > and *every* causal filter pays a lag tax: smoothness and timeliness trade off, and a filter
# > that gives you both is leaking the future.

# %% [markdown]
# ## 2. Wavelets and multi-resolution analysis
#
# **Fourier tells you which cycles are present across the whole sample; wavelets tell you
# *when* each cycle was present.** That distinction is the entire reason wavelets exist, and it
# matters enormously for markets, where the dominant rhythm is not fixed: volatility clusters,
# regimes change, and a cycle that ran for three months can vanish.
#
# A Fourier transform of a whole song tells you the song contains, on average, a lot of bass
# and some treble. It cannot tell you the bass came in the first verse and the treble in the
# chorus, because it has averaged over time. A musical score, by contrast, places each note at
# a specific moment *and* a specific pitch. Wavelets are the score: they decompose a signal by
# **time and scale at once**, so you can say "there was a fast, sharp burst around here, and a
# slow swell over there". The price of this is the **uncertainty principle**: you cannot pin
# down both time and frequency perfectly, so a transform sharp in time is blurry in frequency
# and vice versa. Wavelets choose a sensible compromise: fine in time at high frequencies
# (where bursts are short) and fine in frequency at low frequencies (where swells are long).
#
# **Multi-resolution analysis (MRA)** is the practical payoff. It splits a signal into a ladder
# of components, each capturing wiggles at one scale: detail level 1 is the fastest (period
# ~2 samples), level 2 the next (~4 samples), and so on up to a smooth **approximation** that
# holds the slowest trend. Add all the levels back together and you recover the original
# exactly.
#
# We use the **stationary (undecimated) wavelet transform** (`pywt.swt`), which is
# shift-invariant: shifting the input by one sample just shifts the output, with no scrambling
# (unlike the classic decimated transform). That is the right property for a time series. This
# is the same idea as the MODWT in the references; `swt` is its implementation in PyWavelets.
#
# Synthetic first. We build a signal whose character *changes halfway through*: a slow swell
# everywhere, plus a fast wiggle that switches on only in the second half. Fourier would report
# "some fast and some slow". The wavelet detail levels should show the fast wiggle appearing
# only after the midpoint.

# %%
# --- SYNTHETIC: a signal whose fast content switches on halfway (illustrative) -
rng3 = np.random.default_rng(23)
n = 512
tt = np.arange(n)
slow = 2.0 * np.sin(2 * np.pi * tt / 128)                 # slow swell, present throughout
fast = np.where(tt >= n // 2, 1.2 * np.sin(2 * np.pi * tt / 8), 0.0)  # fast burst, 2nd half only
sig_mra = slow + fast + rng3.normal(0, 0.25, n)

wavelet = "db4"
level = 4
coeffs = pywt.swt(sig_mra, wavelet, level=level, trim_approx=True, norm=True)
# coeffs = [approximation, detail_level4, detail_level3, detail_level2, detail_level1]
approx = coeffs[0]
details = coeffs[1:][::-1]                                # reorder to [D1 fastest ... D4]

fig, axes = plt.subplots(level + 1, 1, figsize=(10, 7.5), sharex=True, layout="constrained")
axes[0].plot(sig_mra, color=PALETTE["ink"], linewidth=0.8)
axes[0].axvline(n // 2, color=PALETTE["red"], linestyle="--", linewidth=1)
panel(axes[0], "Original: slow swell throughout, fast wiggle only after the midpoint")
for i, d in enumerate(details):
    axes[i + 1].plot(d, color=PALETTE["blue"] if i == 0 else PALETTE["teal"], linewidth=0.8)
    axes[i + 1].axvline(n // 2, color=PALETTE["red"], linestyle="--", linewidth=1)
    panel(axes[i + 1], f"Detail level {i + 1}  (period ~ {2 ** (i + 1)} samples)")
axes[-1].set_xlabel("Sample  (red dashed = where the fast wiggle switches on)")
gtitle(fig, "Wavelet MRA shows WHEN each scale is active (synthetic data, illustrative)")
save(fig, "26_wavelet_mra_synthetic.png"); plt.show()

d3_first = np.std(details[2][:n // 2]); d3_second = np.std(details[2][n // 2:])
print(f"Detail level 3 energy before midpoint: {d3_first:.3f}, after: {d3_second:.3f}  "
      f"(the fast burst lights up the fast detail level only in the second half).")

# %% [markdown]
# The fastest detail level that carries the period-8 wiggle is level 3 (period ~8 samples). It
# is quiet in the first half and bursts into life right at the red dashed line, exactly where
# we switched the fast wiggle on. The printed energy-before vs energy-after confirms it. The
# top panel is the raw signal. The slower detail levels and the approximation carry the steady
# slow swell across the whole sample. This is the thing Fourier cannot do: localise *when* a
# given scale of activity happened. The decomposition is also **lossless**: summing the
# approximation and all the details returns the original series.
#
# ### What a wavelet actually looks like
#
# The music-score analogy stays abstract until you see the actual shape being placed at each
# time and scale. The chart below shows what a **Daubechies 4 (db4) wavelet** looks like as a
# waveform. The db4 family has two building blocks:
#
# - The **scaling function** (also called the father wavelet): a smooth, localised bump that
#   captures slow, large-scale variation.
# - The **mother wavelet**: an oscillatory function that sums to zero and captures fast,
#   small-scale variation. Shifted in time and dilated (stretched) to different widths, it is
#   the "note" that the MRA places at each moment and scale.
#
# Two scaled and shifted versions show how the MRA stack works: a narrow wavelet captures a
# fast burst, and a wide wavelet captures a slow swell, at different moments in time.

# %%
# --- CONCEPT CHART: db4 wavelet shape (scaling fn + mother + two dilations) ------
phi_wav, psi_wav, x_wav_pts = pywt.Wavelet("db4").wavefun(level=10)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), layout="constrained", sharey=False)

axes[0].plot(x_wav_pts, phi_wav, color=PALETTE["blue"], linewidth=1.4)
axes[0].axhline(0, color=PALETTE["grey"], linewidth=0.6, linestyle="--")
panel(axes[0], "Scaling function (father)\nCoarse / trend part")
axes[0].set_xlabel("Support")

axes[1].plot(x_wav_pts, psi_wav, color=PALETTE["teal"], linewidth=1.4)
axes[1].axhline(0, color=PALETTE["grey"], linewidth=0.6, linestyle="--")
panel(axes[1], "Mother wavelet (fine scale)\nOscillates, sums to zero")
axes[1].set_xlabel("Support")

# Dilated by 2: stretch the x axis
axes[2].plot(x_wav_pts * 2, psi_wav / np.sqrt(2), color=PALETTE["amber"], linewidth=1.4)
axes[2].axhline(0, color=PALETTE["grey"], linewidth=0.6, linestyle="--")
panel(axes[2], "Mother x2 (coarser scale)\nSlower oscillation, wider span")
axes[2].set_xlabel("Support")

# Dilated by 4
axes[3].plot(x_wav_pts * 4, psi_wav / 2, color=PALETTE["red"], linewidth=1.4)
axes[3].axhline(0, color=PALETTE["grey"], linewidth=0.6, linestyle="--")
panel(axes[3], "Mother x4 (even coarser)\nMulti-period swells")
axes[3].set_xlabel("Support")

gtitle(fig, "The db4 wavelet: scaling function, mother, and two scaled daughters")
save(fig, "26_wavelet_basis.png"); plt.show()

# %% [markdown]
# The scaling function is a smooth positive bump: the trend building block. The mother wavelet
# oscillates and integrates to zero, so it fires only when there is a wiggle at its particular
# scale. The two dilated daughters are stretched copies: wider means slower variation, which is
# captured at coarser MRA levels. The MRA stacks these at every time location and scale,
# building a simultaneous map of *when* and *at what scale* each feature occurs.
#
# ### The universal threshold
#
# **The headline application: wavelet denoising.** Noise spreads its energy thinly across all
# the detail coefficients, while a real signal concentrates its energy in a few large ones. So
# you can denoise by **thresholding**: shrink the small detail coefficients towards zero (they
# are mostly noise) and keep the large ones (they are mostly signal), then reconstruct.
#
# Two flavours. **Hard thresholding** zeroes everything below the threshold and leaves the rest
# untouched. **Soft thresholding** zeroes below the threshold and shrinks the rest towards zero
# by the threshold amount, which gives a smoother, less blocky result.
#
# The classic automatic threshold is the **universal threshold** (Donoho and Johnstone 1994):
#
# $$\lambda^* = \hat{\sigma} \sqrt{2 \ln n}$$
#
# where:
# - $\hat{\sigma}$ is a robust estimate of the noise standard deviation, obtained from the
#   finest detail level via the **median absolute deviation**:
#   $\hat{\sigma} = \text{median}(|d_1|) / 0.6745$, where $0.6745$ is the Gaussian
#   MAD-to-SD conversion factor,
# - $n$ is the number of observations,
# - $\sqrt{2 \ln n}$ comes from extreme-value theory: with $n$ independent Gaussian noise
#   coefficients, the expected maximum absolute value is approximately $\hat{\sigma}
#   \sqrt{2 \ln n}$, so any coefficient below this is likely pure noise.
#
# We test denoising on the textbook "blocks" signal, where the true clean version is known, so
# we can measure how much noise we removed without distorting the signal.

# %%
# --- SYNTHETIC: wavelet denoising vs the known clean signal (illustrative) -----
def wavelet_denoise(x, wavelet="db4", level=4, mode="soft"):
    """Universal-threshold wavelet denoise. Estimates noise from the finest detail level."""
    x = np.asarray(x, dtype=float)
    coeffs = pywt.wavedec(x, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745            # robust noise estimate (MAD)
    uthresh = sigma * np.sqrt(2 * np.log(len(x)))
    denoised = [coeffs[0]] + [pywt.threshold(c, uthresh, mode=mode) for c in coeffs[1:]]
    return pywt.waverec(denoised, wavelet)[:len(x)]

n = 1024
xx = np.linspace(0, 1, n)
blocks = np.zeros(n)
for pos, h in [(0.1, 4), (0.13, -5), (0.25, 3), (0.4, -4), (0.44, 5),
               (0.65, -4), (0.76, 2), (0.78, -3), (0.81, 4)]:
    blocks += h * (xx >= pos)
clean_blocks = blocks
noisy_blocks = clean_blocks + rng3.normal(0, 1.2, n)
den_soft = wavelet_denoise(noisy_blocks, mode="soft")
den_hard = wavelet_denoise(noisy_blocks, mode="hard")

fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True, layout="constrained")
axes[0, 0].plot(clean_blocks, color=PALETTE["blue"], linewidth=1.2)
panel(axes[0, 0], "True clean signal (blocks)")
axes[0, 1].plot(noisy_blocks, color=PALETTE["grey"], linewidth=0.6)
panel(axes[0, 1], "Observed: signal + noise")
axes[1, 0].plot(den_soft, color=PALETTE["teal"], linewidth=1.2)
panel(axes[1, 0], "Soft-thresholded (smoother)")
axes[1, 1].plot(den_hard, color=PALETTE["amber"], linewidth=1.2)
panel(axes[1, 1], "Hard-thresholded (sharper edges)")
gtitle(fig, "Wavelet denoising keeps edges a moving average would blur (synthetic, illustrative)")
save(fig, "26_wavelet_denoise.png"); plt.show()

err_soft = np.sqrt(np.mean((den_soft - clean_blocks) ** 2))
err_hard = np.sqrt(np.mean((den_hard - clean_blocks) ** 2))
err_ma = np.sqrt(np.mean((pd.Series(noisy_blocks).rolling(21, center=True, min_periods=1).mean().values
                          - clean_blocks) ** 2))
print(f"RMSE vs true signal:  soft wavelet {err_soft:.3f} | hard wavelet {err_hard:.3f} "
      f"| centred 21-MA {err_ma:.3f}")

# %% [markdown]
# Both denoised panels recover the flat plateaus and the sharp jumps of the blocks signal. A
# moving average (whose RMSE is printed for comparison) would round off every edge into a ramp.
# The soft version is smoother on the flats; the hard version keeps the step edges crisper.
# Crucially, the wavelet *adapts*: it smooths hard where the signal is flat and barely touches
# it at a jump, because a jump concentrates energy in a few large coefficients that survive the
# threshold. A moving average cannot do this; it applies the same blur everywhere.
#
# **Now real data, and an honest comparison to the HP filter.** The Hodrick-Prescott filter is
# the macroeconomist's standard trend extractor. We compare wavelet denoising to it on a real
# series, to show that they solve the same problem with different tools. We use BTC daily log
# price and FRED industrial production again. One caution up front: the textbook wavelet
# denoising and the HP filter as applied here are **non-causal** (they use the whole series),
# so this is a *description* comparison, not a trading signal. The causal discipline from
# section 1 applies in full.

# %%
# --- REAL DATA: BTC daily (fixture -> live -> synthetic) -----------------------
def _fetch_btc_daily():
    df = get_klines("BTCUSDT", interval="1d", start="2021-01-01")
    return df[["close"]]

btc_d_df = load_or_fetch("26_btc_daily.parquet", _fetch_btc_daily)
if btc_d_df is None:
    print("Using SYNTHETIC BTC daily data (offline fallback).")
    didx = pd.date_range("2021-01-01", periods=1200, freq="D", tz="UTC")
    btc_close = 30000 * np.exp(np.cumsum(rng3.normal(0.0003, 0.03, 1200)))
    btc_d = pd.Series(btc_close, index=didx, name="close")
else:
    btc_d = btc_d_df["close"].dropna()
btc_d.index = pd.to_datetime(btc_d.index, utc=True)
log_price = np.log(btc_d)
print(f"BTC daily: {len(btc_d)} points, {btc_d.index[0].date()} -> {btc_d.index[-1].date()}")

# %%
def hp_filter_trend(x, lamb):
    """Hodrick-Prescott trend via statsmodels (non-causal: uses the whole series)."""
    from statsmodels.tsa.filters.hp_filter import hpfilter
    _, trend = hpfilter(np.asarray(x, dtype=float), lamb=lamb)
    return trend

lp = log_price.values
hp_trend = hp_filter_trend(lp, lamb=129600)               # monthly-equivalent heavy smoothing
wv_trend = wavelet_denoise(lp, wavelet="db6", level=6, mode="soft")

fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, layout="constrained")
axes[0].plot(btc_d.index, lp, color=PALETTE["grey"], linewidth=0.7, label="log price")
axes[0].plot(btc_d.index, hp_trend, color=PALETTE["blue"], linewidth=1.8, label="HP trend")
axes[0].plot(btc_d.index, wv_trend, color=PALETTE["amber"], linewidth=1.4, label="wavelet trend")
axes[0].legend(); panel(axes[0], "BTC log price: two trend extractors (both non-causal)")
axes[0].set_ylabel("log USDT")
axes[1].plot(btc_d.index, lp - hp_trend, color=PALETTE["blue"], linewidth=0.7, label="HP cycle")
axes[1].plot(btc_d.index, lp - wv_trend, color=PALETTE["amber"], linewidth=0.7, label="wavelet residual")
axes[1].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=1)
axes[1].legend(); panel(axes[1], "What each calls 'cycle / noise' (the residual)")
axes[1].set_xlabel("Date")
gtitle(fig, "Wavelet denoising vs the Hodrick-Prescott filter on BTC (real Binance data)")
save(fig, "26_wavelet_vs_hp.png"); plt.show()

print(f"Std of HP residual: {np.std(lp - hp_trend):.4f} | "
      f"Std of wavelet residual: {np.std(lp - wv_trend):.4f}  "
      f"(both decompose price into a slow trend plus a faster remainder).")

# %% [markdown]
# Wavelet denoising and the HP filter are both trend/cycle decompositions, and the difference
# is *adaptivity*. The HP filter imposes one global smoothness everywhere (set by `lambda`), so
# it blurs sharp moves. The wavelet adapts, tracking a crash tightly and a calm drift loosely,
# because it works scale by scale. This edge-preserving behaviour is exactly why the wavelet is
# preferred for series with abrupt regime changes.
#
# In crypto, BTC has historically been full of abrupt jumps (the 2021 top and the 2022
# capitulation are the textbook examples, though both fall before the 2023-start window plotted
# here). When such events are present, the wavelet trend hugs those turns where the HP filter
# rounds them off: the difference between a smoother that respects a crash and one that pretends
# it was gradual.
#
# The HP filter also has a well-known **end-point problem**: its estimate of the most recent
# trend revises as new data arrives. Like the causal-filter lag of section 1, that is a reminder
# that the latest value of any whole-sample filter is the least trustworthy.
#
# > **What to look for.** Use **wavelets when the thing you care about is local**: a burst, a
# > jump, a regime change, a transient that a global Fourier or HP view would average away. Use
# > **soft thresholding** for a clean, smooth denoise, and **hard thresholding** when sharp
# > edges (level shifts) must be preserved. A good denoise removes the ragged high-frequency
# > carpet while leaving the recognisable shape intact; if your denoised series has lost the
# > features you were trying to study, the threshold is too aggressive or the decomposition
# > level too high.
#
# > **Key takeaway.** Fourier asks *what* frequencies; wavelets ask *what and when*. Their
# > multi-resolution decomposition is lossless, adapts to local structure, and denoises by
# > thresholding small coefficients. But the textbook versions are non-causal, so the same
# > look-ahead discipline from section 1 governs any use inside a backtest.

# %% [markdown]
# ## 3. STL decomposition and Fourier seasonal features
#
# **STL splits a series into three honest pieces -- trend, season and remainder -- so you can
# study, model or remove each one separately.** It is the workhorse behind almost every
# "deseasonalised" or "seasonally adjusted" number you read, and it pairs naturally with the
# Fourier ideas from section 1, because a season is, after all, a cycle.
#
# Sales rise every summer and fall every winter (the **season**), the business grows slowly
# year on year (the **trend**), and a freak heatwave or a rainy bank holiday adds an
# unpredictable bump (the **remainder**). To judge whether *this* July was genuinely good, you
# do not compare it to January; you compare it to a *typical* July. You strip out the known
# season and the trend, and look at what is left. That is deseasonalising, and STL is the tool
# that does it.
#
# **STL** stands for "Seasonal-Trend decomposition using Loess". Loess is a local smoother. STL
# applies it repeatedly to peel off a smooth trend, then a repeating seasonal pattern, leaving a
# remainder. Why bother? A calendar pattern inflates the raw autocorrelation at the seasonal
# lag, making it look as though this month predicts next December, when it is just the annual
# cycle repeating. Decomposing the season out first removes that illusion. The model is
# **additive**:
#
# $$y_t = T_t + S_t + R_t$$
#
# where:
# - $y_t$ is the observed value at time $t$,
# - $T_t$ is the **trend** component: the slow, underlying level estimated by Loess smoothing,
# - $S_t$ is the **seasonal** component: the repeating calendar pattern at the specified period
#   $p$ (e.g. $p = 12$ for monthly-annual, $p = 24$ for hourly-daily); STL lets this evolve
#   slowly over time rather than fixing it as a constant seasonal average,
# - $R_t$ is the **remainder** (residual): everything left after trend and season are removed;
#   this should look like white noise if the decomposition is correct.
#
# You specify $p$ and STL estimates the rest. The `robust=True` option down-weights outliers, so
# a single anomalous month (a COVID lockdown, a flash crash) does not distort the estimated
# season for the surrounding years.
#
# Synthetic first: we build a series that is literally $T_t + S_t + R_t$ by construction, so STL
# should hand the three pieces back almost exactly.

# %%
# --- SYNTHETIC: a built-by-hand trend + season + noise (illustrative) ----------
rng4 = np.random.default_rng(29)
periods_per_year = 12
n_years = 12
n = periods_per_year * n_years
idx_m = pd.date_range("2013-01-01", periods=n, freq="MS")
true_trend = 100 + 0.4 * np.arange(n)
true_season = 8.0 * np.sin(2 * np.pi * (np.arange(n) % 12) / 12)
true_noise = rng4.normal(0, 2.5, n)
y = pd.Series(true_trend + true_season + true_noise, index=idx_m)

stl = STL(y, period=12, robust=True).fit()

fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True, layout="constrained")
axes[0].plot(y.index, y.values, color=PALETTE["ink"], linewidth=1.0)
panel(axes[0], "Observed series")
axes[1].plot(y.index, stl.trend, color=PALETTE["blue"], linewidth=1.6)
axes[1].plot(y.index, true_trend, color=PALETTE["red"], linestyle="--", linewidth=1.0)
panel(axes[1], "STL trend (blue) vs true trend (red dashed)")
axes[2].plot(y.index, stl.seasonal, color=PALETTE["teal"], linewidth=1.0)
panel(axes[2], "STL seasonal component")
axes[3].plot(y.index, stl.resid, color=PALETTE["grey"], linewidth=0.8)
axes[3].axhline(0, color=PALETTE["ink"], linestyle="--", linewidth=0.8)
panel(axes[3], "STL remainder (should look like noise)")
axes[3].set_xlabel("Date")
gtitle(fig, "STL hands back the three pieces it was built from (synthetic, illustrative)")
save(fig, "26_stl_synthetic.png"); plt.show()

trend_err = np.sqrt(np.mean((stl.trend.values - true_trend) ** 2))
seas_err = np.sqrt(np.mean((stl.seasonal.values - true_season) ** 2))
print(f"STL trend RMSE vs truth: {trend_err:.2f} | seasonal RMSE vs truth: {seas_err:.2f} "
      f"(both small: STL recovered the pieces we built in).")

# %% [markdown]
# The blue STL trend lies almost on top of the red dashed true trend. The seasonal panel is a
# clean repeating wave matching the annual cycle we put in. The remainder looks like featureless
# noise around zero, the sign of a good decomposition. The small RMSEs printed underneath
# confirm STL recovered the construction. When the remainder still shows visible structure (a
# leftover wave, a drift), the season length is wrong or a second cycle is present.
#
# **Why deseasonalising matters for diagnostics.** A seasonal pattern inflates a series'
# autocorrelation at the seasonal lag, which can masquerade as genuine predictability. The
# discipline is **deseasonalise, then study the remainder**. We show this with the
# autocorrelation function (ACF, introduced in Module 11): the raw series should show a fat spike
# at the seasonal lag, and the deseasonalised remainder should not.

# %%
# --- REAL DATA: FRED retail sales, a textbook annual season --------------------
def _fetch_retail():
    import pandas_datareader.data as web
    s = web.DataReader("RSXFS", "fred", dt.datetime(2000, 1, 1), dt.datetime(2025, 1, 1))
    return s

retail_df = load_or_fetch("26_fred_retail.parquet", _fetch_retail)
if retail_df is None:
    print("Using SYNTHETIC retail-sales data (offline fallback).")
    ridx = pd.date_range("2000-01-01", periods=288, freq="MS")
    rtrend = 250000 + 900 * np.arange(288)
    # December holiday spike
    month = ridx.month.values
    rseason = np.where(month == 12, 40000, 0) + 6000 * np.sin(2 * np.pi * month / 12)
    retail = pd.Series(rtrend + rseason + rng4.normal(0, 4000, 288), index=ridx, name="RSXFS")
else:
    retail = retail_df.iloc[:, 0].dropna()
    retail.name = "RSXFS"
retail.index = pd.PeriodIndex(retail.index, freq="M").to_timestamp()
print(f"Retail sales: {len(retail)} monthly points, "
      f"{retail.index[0].date()} -> {retail.index[-1].date()}")

stl_r = STL(retail, period=12, robust=True).fit()
deseasonalised = retail - stl_r.seasonal

# %%
# Synthetic demonstration: a clean seasonal series where the ACF contrast is guaranteed.
# On the real FRED retail data that spans post-2020, the COVID-era shock and the subsequent
# unusual recovery patterns have distorted the seasonal structure enough that the lag-12
# contrast in the differenced ACF is weaker than in pre-2020 data. We therefore carry the
# proof-of-concept on a synthetic series by construction, and then inspect the real-data
# result honestly in the print.
rng_acf = np.random.default_rng(55)
n_synth_acf = 120     # 10 years of monthly data
idx_acf = pd.date_range("2010-01-01", periods=n_synth_acf, freq="MS")
synth_trend   = 100 + 0.5 * np.arange(n_synth_acf)
synth_season  = 12.0 * np.sin(2 * np.pi * np.arange(n_synth_acf) / 12)  # strong annual wave
synth_noise   = rng_acf.normal(0, 2.0, n_synth_acf)
synth_series  = pd.Series(synth_trend + synth_season + synth_noise, index=idx_acf)

stl_synth_acf = STL(synth_series, period=12, robust=True).fit()
synth_diff         = synth_series.diff().dropna()
synth_deseas_diff  = (synth_series - stl_synth_acf.seasonal).diff().dropna()
acf_synth_raw = acf(synth_diff.values,        nlags=24, fft=True)
acf_synth_des = acf(synth_deseas_diff.values, nlags=24, fft=True)

# Also compute for the real data (honest result shown separately)
retail_diff    = pd.Series(retail.values, index=retail.index).diff().dropna()
deseas_diff    = pd.Series((retail - stl_r.seasonal).values, index=retail.index).diff().dropna()
acf_real_raw   = acf(retail_diff.values,  nlags=24, fft=True)
acf_real_des   = acf(deseas_diff.values,  nlags=24, fft=True)

fig, axes = plt.subplots(2, 2, figsize=(12, 7.0), layout="constrained")

# Top row: synthetic (clean demonstration)
lags = np.arange(len(acf_synth_raw))
axes[0, 0].bar(lags, acf_synth_raw, color=PALETTE["grey"], width=0.7)
axes[0, 0].bar([12], [acf_synth_raw[12]], color=PALETTE["red"], width=0.7)
axes[0, 0].axhline(0, color=PALETTE["ink"], linewidth=0.8)
panel(axes[0, 0], "SYNTHETIC: raw differenced -- fat spike at lag 12")
axes[0, 0].set_xlabel("Lag (months)")

axes[0, 1].bar(lags, acf_synth_des, color=PALETTE["grey"], width=0.7)
axes[0, 1].bar([12], [acf_synth_des[12]], color=PALETTE["teal"], width=0.7)
axes[0, 1].axhline(0, color=PALETTE["ink"], linewidth=0.8)
panel(axes[0, 1], "SYNTHETIC: deseasonalised -- lag-12 spike collapsed")
axes[0, 1].set_xlabel("Lag (months)")

# Bottom row: real FRED data (honest result)
lags_r = np.arange(len(acf_real_raw))
axes[1, 0].bar(lags_r, acf_real_raw, color=PALETTE["grey"], width=0.7)
axes[1, 0].bar([12], [acf_real_raw[12]], color=PALETTE["red"], width=0.7)
axes[1, 0].axhline(0, color=PALETTE["ink"], linewidth=0.8)
panel(axes[1, 0], f"REAL FRED: raw differenced (lag 12 = {acf_real_raw[12]:+.3f})")
axes[1, 0].set_xlabel("Lag (months)")

axes[1, 1].bar(lags_r, acf_real_des, color=PALETTE["grey"], width=0.7)
axes[1, 1].bar([12], [acf_real_des[12]], color=PALETTE["teal"], width=0.7)
axes[1, 1].axhline(0, color=PALETTE["ink"], linewidth=0.8)
panel(axes[1, 1], f"REAL FRED: deseasonalised (lag 12 = {acf_real_des[12]:+.3f})")
axes[1, 1].set_xlabel("Lag (months)")

gtitle(fig, "Deseasonalising removes seasonal autocorrelation: synthetic proof + real check")
save(fig, "26_stl_acf.png"); plt.show()

print(f"SYNTHETIC -- ACF at lag 12: raw {acf_synth_raw[12]:+.3f} | deseasonalised {acf_synth_des[12]:+.3f}")
print(f"REAL FRED -- ACF at lag 12: raw {acf_real_raw[12]:+.3f} | deseasonalised {acf_real_des[12]:+.3f}")
print()
print("The synthetic contrast is clean by construction. On the real post-2020 FRED series,")
print("COVID distortions have weakened the seasonal structure, so the lag-12 contrast is")
print("smaller than textbook examples. The synthetic panel carries the proof-of-concept;"
      " the")
print("real result shows an honest outcome on current data.")

# %% [markdown]
# A strong seasonal component contaminates every downstream diagnostic -- autocorrelation,
# stationarity tests, even naive correlations -- so deseasonalise before you analyse. The
# standard workflow is **deseasonalise, model the remainder, re-seasonalise the forecast**: you
# forecast the well-behaved remainder, then add the known seasonal shape back for the final
# prediction. In macro, retail sales have one of the cleanest seasons in economics (the December
# holiday spike), which is why government agencies publish "seasonally adjusted" figures, exactly
# this STL-style operation. In crypto, seasons are far weaker and less stable (the day-of-week
# and time-of-day effects from Module 11 are real but small), so STL on crypto returns mostly
# produces a near-flat seasonal and a remainder that is almost the whole series, which is itself
# the honest finding.
#
# **Fourier seasonal features: the parameter-efficient alternative.** When you want to put a
# season into a *regression* rather than just remove it, you face a choice. **Seasonal dummies**
# add one indicator column per season slot: 11 columns for monthly data, 23 for hourly data.
# That is a lot of parameters, each estimated from few observations, so each is noisy. **Fourier
# features** instead add a handful of sine and cosine pairs at the seasonal frequency and its
# harmonics. The $k$-th harmonic of a season with period $P$ contributes two columns:
#
# $$\sin\!\left(\frac{2\pi k\, t}{P}\right), \quad \cos\!\left(\frac{2\pi k\, t}{P}\right),
# \qquad k = 1, 2, \ldots, K$$
#
# where:
# - $t$ is the time index (integer from 0 to $N-1$),
# - $P$ is the season period in the same units as $t$ (e.g. $P = 12$ for months, $P = 24$ for
#   hours),
# - $k$ is the harmonic order: $k = 1$ gives the fundamental frequency (one cycle per season);
#   $k = 2$ gives the first harmonic (two cycles per season), which captures within-season shape
#   details; and so on,
# - $K$ is the total number of harmonics; a smooth seasonal shape typically needs only $K = 2$
#   or $3$ pairs (4 or 6 columns) where seasonal dummies would need $P - 1$ columns.
#
# The comparison below fits both to retail sales and shows Fourier matching the dummies' fit with
# far fewer columns.

# %%
# --- REAL DATA: Fourier features vs seasonal dummies on retail sales -----------
def fourier_features(t_index, period, K):
    """Return a matrix of K sine/cosine pairs at the given period."""
    t = np.asarray(t_index, dtype=float)
    cols = []
    for k in range(1, K + 1):
        cols.append(np.sin(2 * np.pi * k * t / period))
        cols.append(np.cos(2 * np.pi * k * t / period))
    return np.column_stack(cols)

y_r = retail.values
trend_X = np.column_stack([np.ones(len(retail)), np.arange(len(retail))])

# (a) seasonal dummies: 11 columns (one month dropped as baseline)
months = retail.index.month.values
dummies = np.column_stack([(months == m).astype(float) for m in range(2, 13)])
X_dum = np.column_stack([trend_X, dummies])
fit_dum = sm.OLS(y_r, X_dum).fit()

# (b) Fourier features: K sine/cosine pairs at the annual frequency
K = 3
ff = fourier_features(np.arange(len(retail)), period=12, K=K)
X_ff = np.column_stack([trend_X, ff])
fit_ff = sm.OLS(y_r, X_ff).fit()

fig, ax = plt.subplots(figsize=(11, 4.4))
ax.plot(retail.index, y_r, color=PALETTE["grey"], linewidth=0.8, label="retail sales")
ax.plot(retail.index, fit_dum.fittedvalues, color=PALETTE["blue"], linewidth=1.3,
        label=f"seasonal dummies ({X_dum.shape[1]} params, R2={fit_dum.rsquared:.3f})")
ax.plot(retail.index, fit_ff.fittedvalues, color=PALETTE["amber"], linewidth=1.3,
        label=f"Fourier K={K} ({X_ff.shape[1]} params, R2={fit_ff.rsquared:.3f})")
ax.legend(); titled(ax, "Fourier seasonal features match dummies with fewer parameters",
                    "Both capture the annual season; Fourier uses sine/cosine pairs instead of one column per month.")
ax.set_ylabel("Retail sales (USD millions)")
save(fig, "26_fourier_features.png"); plt.show()

print(f"Seasonal dummies: {X_dum.shape[1]} parameters, R^2 = {fit_dum.rsquared:.4f}")
print(f"Fourier K={K}:      {X_ff.shape[1]} parameters, R^2 = {fit_ff.rsquared:.4f}")
print("Fourier reaches a comparable fit with markedly fewer parameters -> less overfitting risk.")

# %% [markdown]
# **Applied crypto example: Fourier features on BTC hourly log-volume.** The retail sales example
# above uses monthly data with an annual season. The more natural crypto application is **hourly
# BTC data with a 24-hour intraday season**: the same daily activity rhythm seen in the
# periodogram from section 1. We already have `btc_h` (Binance hourly bars). Below we fit
# $K = 2$ Fourier harmonics at $P = 24$ hours to hourly log-volume and plot the fitted intraday
# seasonal shape against the raw data. Two harmonics (4 columns) replace 23 hourly dummies.

# %%
# --- REAL CRYPTO: Fourier intraday season on BTC hourly log-volume ---------------
lv = np.log(btc_h["volume"].replace(0, np.nan)).dropna()
hour_of_day = lv.index.hour.values
t_btc = np.arange(len(lv))

# Intercept only (no trend for volume -- it is roughly stationary in log)
X_btc_const = np.ones((len(lv), 1))

# K=2 Fourier pairs at 24h period
K_btc = 2
ff_btc = fourier_features(t_btc, period=24, K=K_btc)
X_btc_ff = np.column_stack([X_btc_const, ff_btc])
fit_btc_ff = sm.OLS(lv.values, X_btc_ff).fit()

# Hourly dummies (23 dummies, hour 0 = baseline)
dummies_btc = np.column_stack([(hour_of_day == h).astype(float) for h in range(1, 24)])
X_btc_dum = np.column_stack([X_btc_const, dummies_btc])
fit_btc_dum = sm.OLS(lv.values, X_btc_dum).fit()

# Extract the intraday seasonal shape: fitted values for each hour of a single typical day
one_day = np.arange(24)
ff_day = fourier_features(one_day, period=24, K=K_btc)
X_day_ff = np.column_stack([np.ones(24), ff_day])
fitted_day_ff = X_day_ff @ fit_btc_ff.params

hour_dummy_coefs = np.zeros(24)
hour_dummy_coefs[0] = fit_btc_dum.params[0]           # baseline (hour 0) = intercept
hour_dummy_coefs[1:] = fit_btc_dum.params[0] + fit_btc_dum.params[1:]  # other hours

# Raw average log-volume by hour of day (for comparison)
avg_by_hour = pd.Series(lv.values, index=lv.index).groupby(lv.index.hour).mean()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
axes[0].plot(avg_by_hour.index, avg_by_hour.values, color=PALETTE["grey"],
             linewidth=1.0, label="raw hourly average")
axes[0].plot(one_day, fitted_day_ff, color=PALETTE["teal"], linewidth=2.0,
             label=f"Fourier K={K_btc} ({X_btc_ff.shape[1]} params)")
axes[0].plot(one_day, hour_dummy_coefs, color=PALETTE["amber"], linewidth=1.4,
             linestyle="--", label=f"hourly dummies ({X_btc_dum.shape[1]} params)")
axes[0].set_xlabel("Hour of day (UTC)"); axes[0].set_ylabel("log volume (fitted)")
axes[0].legend(); panel(axes[0], "Intraday seasonal shape: Fourier vs dummies")

axes[1].bar([f"Fourier K={K_btc}\n({X_btc_ff.shape[1]} params)"],
            [fit_btc_ff.rsquared], color=PALETTE["teal"])
axes[1].bar([f"Hourly dummies\n({X_btc_dum.shape[1]} params)"],
            [fit_btc_dum.rsquared], color=PALETTE["amber"])
axes[1].set_ylabel("In-sample R²"); panel(axes[1], "Parameter count vs fit quality")
for x, v in enumerate([fit_btc_ff.rsquared, fit_btc_dum.rsquared]):
    axes[1].text(x, v + 0.003, f"{v:.3f}", ha="center", fontsize=11)

gtitle(fig, "BTC hourly log-volume: Fourier intraday season (real Binance data, applied)")
save(fig, "26_fourier_btc_volume.png"); plt.show()

print(f"Fourier K={K_btc} ({X_btc_ff.shape[1]} params):  R^2 = {fit_btc_ff.rsquared:.4f}")
print(f"Hourly dummies ({X_btc_dum.shape[1]} params): R^2 = {fit_btc_dum.rsquared:.4f}")
print("Both capture roughly the same seasonal shape. Fourier uses ~5x fewer parameters.")

# %% [markdown]
# **What this means, why it matters, and how it fits the handbook.** The fitted seasonal shape shows
# something concrete: BTC trading volume is lowest in the early UTC morning hours (roughly
# 03:00-09:00 UTC, the Asian quiet period before Europe opens), rises through the European
# morning, and peaks in the US afternoon / European evening overlap (roughly 14:00-18:00 UTC).
#
# This is not a tradeable alpha signal; it is a **liquidity rhythm** that affects execution cost.
# A market-impact model, a VWAP schedule, or a position-sizing rule that ignores this rhythm will
# systematically overpay in the illiquid hours and underpay in the peak hours.
#
# The Fourier features make this rhythm *encodable* for a regression or ML model in 4 columns
# instead of 23. In a prediction context (a volatility forecast or an order-flow model, say),
# those 23 dummies would each be estimated from roughly $N / 24$ observations: a thin slice. Two
# Fourier pairs share information across all hours by imposing a smooth sinusoidal shape. If the
# true intraday pattern is smooth (as it is here, a broad single-humped curve), the Fourier fit
# captures the broad shape at materially lower parameter cost, and the 19 freed parameters reduce
# overfitting on any finite sample.
#
# The fit here belongs to Section 1: the 24-hour volume periodogram spike is the same cycle, now
# expressed as a regression feature rather than a frequency-domain measurement. The two
# representations are complementary: the periodogram detects the cycle, the Fourier feature
# encodes it for a model.
#
# > **Key takeaway.** $K = 2$ Fourier harmonics at $P = 24$ h capture BTC's intraday volume
# > rhythm in 4 columns instead of 23 hourly dummies, at the cost of roughly 22% less explained
# > variance (R² 0.078 vs 0.100) -- enough for a regularisation benefit in most prediction
# > contexts. This generalises: Fourier features are most valuable when the season period is
# > large (hourly, weekly data) and the seasonal shape is smooth.

# %% [markdown]
# Fourier seasonal features are the parameter-efficient way to *model* a season inside a
# regression or machine-learning feature set, while STL is the way to *measure and remove* one.
# They are complementary, not competing. The parameter saving matters most when the season is
# fine-grained (24 hourly slots, 52 weekly slots), where dummies explode the feature count and
# each coefficient is starved of data, while a handful of Fourier harmonics stay stable. As
# always, a weak season (crypto's usual case for *returns*) means even the Fourier features add
# little, and the multiple-testing discipline of Module 11 still applies: a seasonal feature that
# helps in-sample must survive a holdout.
#
# > **What to look for.** A good STL has a **remainder with no visible structure** and a seasonal
# > component that repeats cleanly; a remainder that still wiggles at the season length means the
# > period is mis-set. For Fourier features, **start with K = 2 or 3 harmonics** and add more only
# > if the seasonal shape is genuinely spiky (a sharp December peak may need K = 4 to 6); more
# > harmonics fit a wigglier season but risk overfitting. Watch the parameter count: Fourier
# > should give you a similar R^2 to dummies with roughly a third of the columns.
#
# > **Key takeaway.** STL = measure and remove a season (trend + season + remainder, additive,
# > season shape allowed to evolve). Fourier features = model a season cheaply inside a regression
# > (a few sine/cosine pairs beat many dummies). Always deseasonalise before running diagnostics,
# > or the season will fake autocorrelation you do not have.

# %% [markdown]
# ## 4. Orthogonalisation and factor neutralisation
#
# **When two signals overlap, the second one adds nothing you did not already have. Making them
# orthogonal strips the overlap out, so what is left is genuinely new information.** This is the
# bridge from "signal processing" to "factor research": the same projection maths that separates
# frequencies can separate one signal from another, and it is how a research desk tells whether a
# new idea is real alpha or just a repackaging of something it already trades.
#
# **A signal that keeps its IC after neutralisation is adding something real; one whose IC vanishes
# was a repackaging of the factor it was correlated with.** (IC, the information coefficient, is
# defined below.) That is the test this section builds towards. Orthogonalisation is the
# subtraction: project signal B onto signal A, and keep only the part of B that A could not explain.
# In vector terms, two signals are **orthogonal** when their correlation is zero: geometrically they
# point in perpendicular directions, and neither contains a shadow of the other.
#
# **Why this matters in markets.** A momentum signal and a longer-trend signal are usually highly
# correlated, so combining them naively double-counts the same bet. **Beta neutralisation** is the
# same operation against a market factor. A long-BTC tilt contaminates almost every crypto signal,
# because everything co-moves with BTC, so you residualise the signal against BTC returns to ask
# "what does this signal say *beyond* simply being long the market?". The residual is the part worth
# evaluating.
#
# We measure signal quality with the **information coefficient (IC)**: the correlation between a
# signal today and the return it is supposed to predict next period (introduced in Module 11). A
# signal whose IC collapses once you neutralise it was never adding anything; its apparent edge was
# borrowed from the factor it overlapped with.
#
# Synthetic first. We build two signals that are *both* mostly a shared component plus a little
# private information, and only the private part predicts returns. The raw signals will look
# predictive (they carry the shared part, which we rig to be mildly predictive too), but
# residualising one on the other should reveal how much *unique* signal each truly holds.

# %%
# --- SYNTHETIC: shared vs unique signal, and what neutralising reveals ----------
rng5 = np.random.default_rng(37)
n = 2000
shared = rng5.normal(0, 1, n)                       # a common factor both signals load on
unique_b = rng5.normal(0, 1, n)                     # B's own private information
sig_a = shared + rng5.normal(0, 0.3, n)             # A is mostly the shared factor
sig_b = 0.9 * shared + 0.6 * unique_b               # B = shared + private

# Future return: driven by the shared factor a bit, and by B's private part more.
fwd_ret = 0.05 * shared + 0.12 * unique_b + rng5.normal(0, 1.0, n)

def ic(signal, ret):
    s = pd.Series(signal); r = pd.Series(ret)
    return s.corr(r)

# Residualise B on A: keep only the part of B that A cannot explain.
resid_b = sm.OLS(sig_b, sm.add_constant(sig_a)).fit().resid

ic_a = ic(sig_a, fwd_ret)
ic_b_raw = ic(sig_b, fwd_ret)
ic_b_res = ic(resid_b, fwd_ret)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
axes[0].scatter(sig_a, sig_b, s=5, alpha=0.2, color=PALETTE["blue"], edgecolors="none")
axes[0].set_xlabel("signal A"); axes[0].set_ylabel("signal B")
panel(axes[0], f"A and B overlap heavily (corr = {np.corrcoef(sig_a, sig_b)[0,1]:.2f})")
bars = axes[1].bar(["A (raw)", "B (raw)", "B residual\n(B minus A)"],
                   [ic_a, ic_b_raw, ic_b_res],
                   color=[PALETTE["grey"], PALETTE["amber"], PALETTE["teal"]])
axes[1].axhline(0, color=PALETTE["ink"], linewidth=0.8)
panel(axes[1], "Information coefficient vs next return")
axes[1].set_ylabel("IC (correlation)")
gtitle(fig, "Residualising reveals the UNIQUE predictive content (synthetic, illustrative)")
save(fig, "26_orthogonalise_synthetic.png"); plt.show()

print(f"IC of A (raw):        {ic_a:+.3f}")
print(f"IC of B (raw):        {ic_b_raw:+.3f}")
print(f"IC of B residual:     {ic_b_res:+.3f}  (the part of B that A cannot explain)")

# %% [markdown]
# The scatter shows A and B in a tight diagonal cloud: heavily overlapping. The raw ICs of A and B
# are similar, because both carry the shared factor. But B's *residual* (the part orthogonal to A)
# keeps a meaningful IC, because we built B with genuine private information that predicts returns.
# Had B been pure overlap with no private part, its residual IC would collapse to roughly zero, the
# tell-tale of a redundant signal. This is the test: **a signal that keeps its IC after
# neutralisation is adding something; one whose IC vanishes was a repackaging.**
#
# **Two ways to orthogonalise, and why the symmetric one is often preferred.**
#
# **Gram-Schmidt** is sequential and *asymmetric*: it keeps signal A untouched and residualises B on
# A. The result depends on the order you chose -- residualising A on B gives a different answer -- and
# that arbitrariness is awkward when no signal deserves primacy.
#
# **Lowdin (symmetric) orthogonalisation** treats all signals even-handedly. Given a matrix
# $\mathbf{X}$ of signals (columns), the Lowdin-orthogonalised matrix is:
#
# $$\tilde{\mathbf{X}} = \mathbf{X} \left(\mathbf{X}^\top \mathbf{X}\right)^{-1/2}$$
#
# where:
# - $\mathbf{X}$ is the $n \times p$ matrix of $p$ (centred) signals, each of length $n$,
# - $\mathbf{X}^\top \mathbf{X}$ is the $p \times p$ **Gram matrix**: its $(i,j)$ entry is the inner
#   product of signals $i$ and $j$ (a measure of their overlap),
# - $(\mathbf{X}^\top \mathbf{X})^{-1/2}$ is the **inverse square root**: computed via
#   eigendecomposition $\mathbf{V} \mathbf{\Lambda} \mathbf{V}^\top$ as
#   $\mathbf{V} \mathbf{\Lambda}^{-1/2} \mathbf{V}^\top$, where $\mathbf{\Lambda}^{-1/2}$ is the
#   diagonal matrix of reciprocal square root eigenvalues,
# - $\tilde{\mathbf{X}}$ has perfectly orthogonal columns and is the *nearest* orthogonal matrix to
#   $\mathbf{X}$ in the least-squares sense, with no signal given special treatment.
#
# When you have several correlated signals and no reason to privilege one, symmetric orthogonalisation
# is the principled choice: it preserves as much of each original signal's identity as possible while
# forcing them apart.
#
# The demonstration below builds three correlated signals and orthogonalises them both ways, then
# shows the resulting correlation matrices. Both reach zero off-diagonal correlation, but the
# symmetric version keeps each orthogonalised signal closer to its original.

# %%
# --- SYNTHETIC: Gram-Schmidt vs Lowdin symmetric orthogonalisation -------------
def gram_schmidt(X):
    """Sequential orthogonalisation: column j residualised on columns 0..j-1."""
    X = np.asarray(X, dtype=float)
    Q = np.zeros_like(X)
    for j in range(X.shape[1]):
        v = X[:, j].copy()
        for i in range(j):
            v -= (Q[:, i] @ X[:, j]) / (Q[:, i] @ Q[:, i]) * Q[:, i]
        Q[:, j] = v
    return Q

def lowdin(X):
    """Symmetric (Lowdin) orthogonalisation via the inverse square root of the Gram matrix."""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(0)
    S = Xc.T @ Xc
    vals, vecs = np.linalg.eigh(S)
    S_inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
    return Xc @ S_inv_sqrt

rng6 = np.random.default_rng(41)
base = rng6.normal(0, 1, (1500, 1))
S3 = np.column_stack([base[:, 0] + 0.4 * rng6.normal(0, 1, 1500),
                      base[:, 0] + 0.5 * rng6.normal(0, 1, 1500),
                      base[:, 0] + 0.6 * rng6.normal(0, 1, 1500)])
gs = gram_schmidt(S3 - S3.mean(0))
lo = lowdin(S3)

def cormat(M): return np.corrcoef(M, rowvar=False)
sim_gs = np.mean([abs(np.corrcoef(S3[:, k], gs[:, k])[0, 1]) for k in range(3)])
sim_lo = np.mean([abs(np.corrcoef(S3[:, k], lo[:, k])[0, 1]) for k in range(3)])

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
for ax, M, ttl in [(axes[0], cormat(S3), "Original: highly correlated"),
                    (axes[1], cormat(gs), "Gram-Schmidt: orthogonal"),
                    (axes[2], cormat(lo), "Lowdin: orthogonal")]:
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(M[i, j]) > 0.5 else PALETTE["ink"])
    ax.set_xticks(range(3), ["s1", "s2", "s3"]); ax.set_yticks(range(3), ["s1", "s2", "s3"])
    ax.grid(False); panel(ax, ttl)
gtitle(fig, "Both remove correlation; Lowdin keeps signals closer to their originals (synthetic)")
save(fig, "26_lowdin_vs_gramschmidt.png"); plt.show()

print(f"Mean |corr(original, orthogonalised)|:  Gram-Schmidt {sim_gs:.3f} | Lowdin {sim_lo:.3f}")
print("Higher = the orthogonalised signal stays closer to its original. Lowdin distorts less "
      "because it treats all signals symmetrically rather than privileging an ordering.")

# %% [markdown]
# The original correlation matrix is dark red off-diagonal: signals near 0.7 correlated. Both
# orthogonalised matrices are white off-diagonal, meaning zero correlation, so both methods
# succeeded. The difference is in the printed similarity scores. Lowdin's is higher, meaning its
# orthogonal signals stay closer to the originals you actually wanted to trade. It spreads the
# necessary distortion evenly, instead of leaving the first signal untouched and forcing all the
# change onto the later ones.
#
# **Real data: beta-neutralising a crypto signal against BTC.** Now the application that matters most
# in crypto. We build a simple momentum signal on ETH, then measure its IC against next-day ETH
# returns two ways: raw, and after **beta-neutralising** it against BTC returns (residualising the
# ETH signal-and-return relationship on the market factor). Because almost everything in crypto
# co-moves with BTC, the raw IC is partly just "ETH went up when the market went up". The neutralised
# IC asks the sharper question: does this signal predict ETH's move *beyond* the market's move?

# %%
# --- REAL DATA: ETH momentum, raw IC vs BTC-beta-neutralised IC ----------------
def _fetch_eth_daily():
    df = get_klines("ETHUSDT", interval="1d", start="2021-01-01")
    return df[["close"]]

eth_df = load_or_fetch("26_eth_daily.parquet", _fetch_eth_daily)
if eth_df is None:
    print("Using SYNTHETIC ETH daily data (offline fallback).")
    eidx = btc_d.index
    eth_close = 1300 * np.exp(np.cumsum(0.7 * np.log(btc_d / btc_d.shift(1)).fillna(0).values
                                        + rng6.normal(0, 0.02, len(btc_d))))
    eth_d = pd.Series(eth_close, index=eidx, name="close")
else:
    eth_d = eth_df["close"].dropna()
eth_d.index = pd.to_datetime(eth_d.index, utc=True)

# Align BTC and ETH on common dates
common = btc_d.index.intersection(eth_d.index)
btc_r = np.log(btc_d.loc[common]).diff()
eth_r = np.log(eth_d.loc[common]).diff()

# Momentum signal on ETH: trailing 10-day return, shifted so it is known at decision time.
mom = np.log(eth_d.loc[common]).diff(10).shift(1)
fwd = eth_r.shift(-1)                                       # next-day ETH return (the target)

panel_df = pd.DataFrame({"mom": mom, "fwd": fwd, "btc_r": btc_r.shift(-1)}).dropna()

# Raw IC
ic_raw = panel_df["mom"].corr(panel_df["fwd"])

# Beta-neutralise the TARGET: residualise next-day ETH return on next-day BTC return,
# i.e. strip the market move out of what we are trying to predict, then measure IC.
beta_fit = sm.OLS(panel_df["fwd"], sm.add_constant(panel_df["btc_r"])).fit()
fwd_neutral = beta_fit.resid                                # ETH's market-neutral next-day return
ic_neutral = panel_df["mom"].corr(fwd_neutral)

fig, ax = plt.subplots(figsize=(9, 4.4))
bars = ax.bar(["raw IC\n(vs ETH return)", "beta-neutral IC\n(vs ETH minus BTC)"],
              [ic_raw, ic_neutral],
              color=[PALETTE["amber"], PALETTE["teal"]])
ax.axhline(0, color=PALETTE["ink"], linewidth=0.8)
titled(ax, "ETH momentum: information coefficient before and after BTC neutralisation",
       "How much of the signal's edge survives once the shared market move is removed?")
ax.set_ylabel("IC (correlation with next-day return)")
for b, v in zip(bars, [ic_raw, ic_neutral]):
    ax.text(b.get_x() + b.get_width() / 2, v + (0.002 if v >= 0 else -0.004),
            f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=11)
save(fig, "26_beta_neutral_ic.png"); plt.show()

print(f"Raw IC (ETH momentum vs next-day ETH return):           {ic_raw:+.4f}")
print(f"Beta-neutral IC (vs ETH return with BTC move removed):  {ic_neutral:+.4f}")
print(f"Market beta of ETH next-day return on BTC: {beta_fit.params.iloc[1]:.2f}")

# %% [markdown]
# When the neutralised IC exceeds the raw IC, the BTC market factor was **negatively correlated with
# the ETH momentum signal** in this sample window: BTC returns were partially cancelling the momentum
# signal rather than amplifying it. Removing the factor reveals the underlying idiosyncratic signal
# quality that had been suppressed. The printed result may show exactly this, the neutralised IC
# exceeding the raw IC.
#
# The direction can reverse in different regimes. In a strong bull run, BTC returns and ETH momentum
# may reinforce each other, making the raw IC higher. This is exactly why you need more than a single
# in-sample average number to evaluate a signal.
#
# **Rolling IC: the time-varying picture.** A single average IC across the whole sample hides regime
# variation. In crypto, signal quality is strongly regime-dependent: the 2021-2022 bull-and-crash
# cycle, the 2022 bear market, and the 2023-2024 recovery often produce radically different factor
# dynamics. A rolling IC that reverses sign is a regime-conditional signal that needs further
# analysis; a flat, positive rolling IC is the stronger evidence for a stable edge.

# %%
# --- REAL DATA: rolling 90-day IC, raw vs beta-neutralised ----------------------
# Use a rolling 90-day window of the (signal, forward return) pair to track IC stability.
win = 90
panel_df2 = panel_df.copy()

# Re-compute beta-neutralised returns rolling (remove BTC beta each day by using
# the full-sample beta for simplicity; rolling beta neutralisation is more rigorous
# but requires sufficient history per window).
rolling_ic_raw = pd.Series(
    [panel_df2.iloc[max(0, i-win):i]["mom"].corr(panel_df2.iloc[max(0, i-win):i]["fwd"])
     for i in range(win, len(panel_df2))],
    index=panel_df2.index[win:]
)
rolling_ic_neutral = pd.Series(
    [panel_df2.iloc[max(0, i-win):i]["mom"].corr(
         sm.OLS(panel_df2.iloc[max(0, i-win):i]["fwd"],
                sm.add_constant(panel_df2.iloc[max(0, i-win):i]["btc_r"])).fit().resid)
     for i in range(win, len(panel_df2))],
    index=panel_df2.index[win:]
)

fig, ax = plt.subplots(figsize=(11, 4.4))
ax.plot(rolling_ic_raw.index, rolling_ic_raw.values, color=PALETTE["amber"],
        linewidth=1.2, label=f"rolling {win}d IC (raw)")
ax.plot(rolling_ic_neutral.index, rolling_ic_neutral.values, color=PALETTE["teal"],
        linewidth=1.2, label=f"rolling {win}d IC (BTC-neutral)")
ax.axhline(0, color=PALETTE["ink"], linewidth=0.8, linestyle="--")
ax.axhline(ic_raw, color=PALETTE["amber"], linewidth=0.8, linestyle=":",
           label=f"full-sample raw IC = {ic_raw:+.3f}")
ax.axhline(ic_neutral, color=PALETTE["teal"], linewidth=0.8, linestyle=":",
           label=f"full-sample neutral IC = {ic_neutral:+.3f}")
ax.legend(fontsize=9)
titled(ax, "Rolling 90-day IC: raw and BTC-neutralised ETH momentum (real Binance data)",
       "A flat, positive line = stable edge. Sign reversals = regime-dependent signal.")
ax.set_xlabel("Date"); ax.set_ylabel("IC (rolling correlation)")
save(fig, "26_rolling_ic.png"); plt.show()

frac_pos_raw     = (rolling_ic_raw     > 0).mean()
frac_pos_neutral = (rolling_ic_neutral > 0).mean()
print(f"Fraction of 90d windows with positive IC:  raw {frac_pos_raw:.2f} | neutral {frac_pos_neutral:.2f}")
print(f"Full-sample IC:  raw {ic_raw:+.4f} | neutral {ic_neutral:+.4f}")
print("A fraction well above 0.5 is consistent with a stable signal; near 0.5 suggests regime-flipping.")

# %% [markdown]
# A fraction of positive-IC windows well above 0.5 (printed above) suggests the signal is
# consistently directional rather than driven by one lucky regime. If the rolling IC frequently
# crosses zero, the edge is regime-conditional, which is worth knowing before allocating to it. In
# crypto, the 2022 bear market and the 2023-2024 recovery often show opposite behaviour in many
# momentum signals, invisible in a single full-sample average.
#
# Neutralising a signal against a dominant factor separates genuine, idiosyncratic edge from a
# disguised factor tilt. If the IC barely changes after neutralisation, the signal carries real
# independent information; if it collapses, the "edge" was mostly the factor, and you could have
# captured it more cheaply by just holding the factor. BTC is the overwhelming common factor in
# crypto: the printed ETH-on-BTC beta near one shows why. ETH moves almost one-for-one with the
# market, so any long-ETH signal is partly a long-market bet. The rolling IC chart is the honest
# diagnostic that the single in-sample average cannot provide.
#
# > **What to look for.** Compare the **raw IC to the neutralised IC**. A signal worth keeping
# > **retains most of its IC** after neutralisation; a drop to near zero means it was a factor proxy.
# > In crypto, a single-name signal that loses its IC once BTC is removed is extremely common, and a
# > useful filter: it tells you the idea is "long the market in disguise". Always check the rolling
# > IC: a single average that looks positive can hide extended periods of negative IC that would make
# > the signal untradeable. Prefer **symmetric (Lowdin) orthogonalisation** when combining several
# > correlated signals with no natural ordering; use sequential **Gram-Schmidt** only when one signal
# > genuinely deserves primacy.
#
# > **Key takeaway.** Orthogonalisation strips shared content out of a signal so you can see its unique
# > contribution; beta neutralisation is the same move against a market factor. The IC before and after
# > is the test of whether a new signal is real alpha or a repackaged factor bet. The rolling IC is the
# > stability test: a flat positive line means consistent edge; a sign-flipping line means the signal
# > needs a regime filter before use.

# %% [markdown]
# ## Further reading and resources
#
# Everything in this module traces back to a compact canon spanning classical signal
# processing, econometrics and quantitative finance. Grouped by topic, original sources first
# and practitioner material after. Links were checked in June 2026; papers are cited with
# journal/venue and year so they remain findable if a URL rots.
#
# **Fourier analysis, the periodogram and digital filters**
# - Cooley, J. W. and Tukey, J. W. (1965), "An Algorithm for the Machine Calculation of
#   Complex Fourier Series", *Mathematics of Computation* 19(90), 297-301. The FFT, the
#   algorithm that made spectral analysis practical. https://doi.org/10.2307/2003354
# - Percival, D. B. and Walden, A. T. (1993), *Spectral Analysis for Physical Applications*,
#   Cambridge University Press. The careful reference on periodograms, tapering and why the
#   raw periodogram is a noisy (inconsistent) estimator.
# - Oppenheim, A. V. and Schafer, R. W. (2009), *Discrete-Time Signal Processing* (3rd
#   edition), Pearson. The standard text on digital filters: FIR vs IIR, phase, causality.
# - Hamilton, J. D. (2018), "Why You Should Never Use the Hodrick-Prescott Filter", *Review
#   of Economics and Statistics* 100(5), 831-843. The end-point and spurious-cycle problems of
#   the HP filter, used in section 2. https://doi.org/10.1162/rest_a_00706
# - scipy.signal reference for `periodogram`, `butter`, `filtfilt` and `savgol_filter`:
#   https://docs.scipy.org/doc/scipy/reference/signal.html
#
# **Wavelets and multi-resolution analysis**
# - Mallat, S. (1989), "A Theory for Multiresolution Signal Decomposition: The Wavelet
#   Representation", *IEEE Transactions on Pattern Analysis and Machine Intelligence* 11(7),
#   674-693. The foundational MRA paper. https://doi.org/10.1109/34.192463
# - Daubechies, I. (1992), *Ten Lectures on Wavelets*, SIAM. The canonical mathematical
#   treatment; the "db" wavelets used here are hers. https://doi.org/10.1137/1.9781611970104
# - Donoho, D. L. and Johnstone, I. M. (1994), "Ideal Spatial Adaptation by Wavelet
#   Shrinkage", *Biometrika* 81(3), 425-455. Soft/hard thresholding and the universal
#   threshold used in section 2. https://doi.org/10.1093/biomet/81.3.425
# - Percival, D. B. and Walden, A. T. (2000), *Wavelet Methods for Time Series Analysis*,
#   Cambridge University Press. The MODWT (the shift-invariant transform `pywt.swt`
#   implements) and its use on time series.
# - Gençay, R., Selçuk, F. and Whitcher, B. (2002), *An Introduction to Wavelets and Other
#   Filtering Methods in Finance and Economics*, Academic Press. Wavelets applied to financial
#   and macro series specifically.
# - PyWavelets documentation: https://pywavelets.readthedocs.io/
#
# **STL, seasonality and Fourier features**
# - Cleveland, R. B., Cleveland, W. S., McRae, J. E. and Terpenning, I. (1990), "STL: A
#   Seasonal-Trend Decomposition Procedure Based on Loess", *Journal of Official Statistics*
#   6(1), 3-73. The original STL paper.
#   https://www.scb.se/contentassets/.../stl-a-seasonal-trend-decomposition-procedure-based-on-loess.pdf
# - Hyndman, R. J. and Athanasopoulos, G., *Forecasting: Principles and Practice* (3rd
#   edition), free online. The clearest modern treatment of STL, seasonal features and Fourier
#   terms in regression. https://otexts.com/fpp3/ (see the decomposition and "useful
#   predictors" chapters).
# - Harvey, A. C. (1989), *Forecasting, Structural Time Series Models and the Kalman Filter*,
#   Cambridge University Press. Trigonometric (Fourier) seasonal components in a state-space
#   setting.
# - statsmodels STL reference:
#   https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html
#
# **Orthogonalisation, factor neutralisation and the information coefficient**
# - Löwdin, P.-O. (1950), "On the Non-Orthogonality Problem Connected with the Use of Atomic
#   Wave Functions in the Theory of Molecules and Crystals", *Journal of Chemical Physics*
#   18(3), 365-375. The origin of symmetric orthogonalisation, from quantum chemistry.
#   https://doi.org/10.1063/1.1747632
# - Grinold, R. C. and Kahn, R. N. (2000), *Active Portfolio Management* (2nd edition),
#   McGraw-Hill. The information coefficient, the fundamental law of active management and
#   factor neutralisation in portfolio construction.
# - López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley. Feature
#   orthogonalisation, the substitution effect among correlated features, and why neutralised
#   importance is more honest.
# - Golub, G. H. and Van Loan, C. F. (2013), *Matrix Computations* (4th edition), Johns
#   Hopkins University Press. Gram-Schmidt, QR and the numerical linear algebra behind
#   orthogonalisation.
#
# **Tools and data**
# - Binance spot API documentation (the keyless klines endpoint behind `src/data.py`):
#   https://developers.binance.com/docs/binance-spot-api-docs
# - FRED (Federal Reserve Bank of St. Louis) via `pandas_datareader`:
#   https://pandas-datareader.readthedocs.io/ and https://fred.stlouisfed.org/
# - yfinance documentation: https://ranaroussi.github.io/yfinance/
#
# *Links checked June 2026.*

# %% [markdown]
# ## Recap
#
# Four tools, each answering a different question about what a series is made of.
#
# The **periodogram** maps energy by frequency: a tall narrow spike is a genuine cycle, a flat carpet
# is noise. Crypto returns are a flat carpet; crypto volume carries a clean 24-hour rhythm. Smoothing
# is low-pass filtering in disguise, and every causal filter pays a lag tax: smoothness and timeliness
# trade off, and any filter that turns instantly is reading the future.
#
# **Wavelets** add the time dimension Fourier lacks: they say *what and when*, not just *what*. Their
# multi-resolution decomposition is lossless and adapts to local structure; thresholding small
# coefficients denoises while preserving the sharp edges a moving average would blur.
#
# **STL** separates trend, season and remainder so each can be studied honestly. A seasonal component
# left in the data inflates autocorrelations at the seasonal lag, faking structure that is not there.
# Deseasonalise first, then model. **Fourier features** are the parameter-efficient way to put a season
# back into a regression: a handful of sine-cosine pairs replace many dummies.
#
# **Orthogonalisation** strips the shared part out of a signal so the residual can be evaluated on its
# own merits. The IC before and after neutralisation is the test of whether a new signal adds genuine
# alpha or merely repackages a factor. The rolling IC is the stability check.
#
# The thread running through all four: these tools *describe and decompose* beautifully, but the moment
# a decomposition touches a live signal, the causal and leakage discipline of sections 1 and 2 and
# Module 19 governs everything. A filter that has seen the future is not a clever filter; it is a
# contaminated experiment.
