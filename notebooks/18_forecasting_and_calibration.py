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
# # Module 18: Forecasting and calibration
#
# **The discipline that turns a forecast into something better than an opinion: attach a probability, score it properly, track it honestly, and repeat until the numbers tell you how good you actually are.** By the end of this notebook you can produce probabilistic forecasts of crypto events, score them with proper scoring rules, check their calibration over time, keep a rolling forecast ledger that cannot be quietly revised, and use options-implied and prediction-market prices as disciplined priors. Every number printed or plotted is computed from the code you see.
#
# Each section starts with a synthetic demonstration on small, clearly labelled data, where the right answer is known. It then moves to real crypto data, then to interpretation.
#
# **What we will cover**
# 1. Point versus distributional forecasts, and mixture distributions
# 2. Proper scoring rules: Brier score, log score and CRPS
# 3. Calibration: reliability curves, PIT histograms, sharpness versus calibration
# 4. The forecast ledger: point-in-time discipline and anti-revision mechanics
# 5. Calibration of the real forecast ledger (reliability diagrams, rolling BSS, Platt scaling)
# 6. Options-implied priors: Breeden-Litzenberger density as a market prior
# 7. Prediction-market priors: Polymarket prices as probability reads
# 8. Probability-weighted scenario framework: blending model, market and judgement
#
# A **Further reading and resources** section at the end collects the canonical papers, books and documentation behind every technique used here.
#
# > **Data:** Binance public daily klines (free, no key); Polymarket public gamma API
# > (no key); a small committed fixture under `data/` for offline use.
# > Nothing here is investment advice. It is an educational walkthrough of
# > forecasting discipline.
#

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, hashlib, json
from pathlib import Path
from datetime import timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats as st
from scipy.special import expit as sigmoid

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
RNG = np.random.default_rng(42)
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA = Path.cwd().parent / "data"; DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name)
    return fig

# Multi-panel helpers (house rule: titled() only for full-width single charts)
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

print("Module 18: Forecasting and calibration -- setup complete.")

# %% [markdown]
# ## 1. Point versus distributional forecasts, and mixture distributions
#
# **A point forecast throws away the most valuable piece of information you have: how uncertain you are.** Think of a weather forecast. "It will rain 7.4 mm on Thursday" is less useful than "70% chance of rain Thursday", and that is less useful still than a full distribution of expected rainfall. The single number can be precise yet badly miscalibrated (its stated value not matching what actually happens). The distribution is what a decision-maker actually needs.
#
# Three types of forecast, in increasing richness:
#
# | Type | What you report | What you hide |
# |---|---|---|
# | **Point forecast** | a single number (mean, median) | all uncertainty |
# | **Interval forecast** | a range at a stated confidence | the shape of the tails |
# | **Distributional forecast** | a full probability distribution | nothing |
#
# Crypto adds a complication. The return distribution on any given day is not simply "fat-tailed normal". It can come from qualitatively different market regimes -- quiet trending, violent risk-off, funding squeeze, macro shock. A single parametric distribution may fit none of them well. The answer is a **mixture distribution**: a weighted sum of scenario-specific distributions, each with its own probability weight.
#
# ### Synthetic warm-up: mixtures versus unimodal fits
#
# **Synthetic, illustrative data.** Imagine two market regimes. In the calm regime, daily returns are drawn from N(+0.5%, 1.2%); in the stress regime, from N(-2%, 4%). Regime transitions are random: calm 75% of the time, stress 25%. The next chart shows a single normal fit to the pooled data alongside the true mixture. The mixture sees both modes; the unimodal fit compromises and fits neither well.
#
# The pooled histogram has a slight left shoulder. The single normal fit misses it; the mixture describes both regimes correctly. In a real setting you would estimate the regime probabilities from the data.
#

# %%
# --- SYNTHETIC: build-up chart -- how a mixture is constructed ---------------
# Three-panel chart showing: (left) calm-regime component alone,
# (middle) stress-regime component alone, (right) the weighted mixture.
# This makes the additive composition visible before showing the full result.
MU_CALM, SD_CALM, W_CALM = 0.5, 1.2, 0.75
MU_STRESS, SD_STRESS, W_STRESS = -2.0, 4.0, 0.25

n_synth = 3000
labels = (RNG.random(n_synth) > W_CALM).astype(int)   # 0=calm, 1=stress
synth_rets = np.where(
    labels == 0,
    RNG.normal(MU_CALM, SD_CALM, n_synth),
    RNG.normal(MU_STRESS, SD_STRESS, n_synth)
)

x_grid = np.linspace(-15, 10, 800)
# True mixture density
pdf_calm_component   = W_CALM   * st.norm.pdf(x_grid, MU_CALM,   SD_CALM)
pdf_stress_component = W_STRESS * st.norm.pdf(x_grid, MU_STRESS, SD_STRESS)
pdf_true             = pdf_calm_component + pdf_stress_component
# Single normal fit
mu_fit, sd_fit = synth_rets.mean(), synth_rets.std()
pdf_unimodal = st.norm.pdf(x_grid, mu_fit, sd_fit)

# --- Three-panel build-up chart: show how the mixture is assembled step by step
fig, axes_build = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)

# Panel 1: calm regime alone (unweighted, for clarity)
axes_build[0].fill_between(x_grid, 0, st.norm.pdf(x_grid, MU_CALM, SD_CALM),
                            alpha=0.35, color=PALETTE["blue"])
axes_build[0].plot(x_grid, st.norm.pdf(x_grid, MU_CALM, SD_CALM),
                   lw=2.2, color=PALETTE["blue"])
axes_build[0].set_xlabel("daily return (%)")
axes_build[0].set_ylabel("density")
panel(axes_build[0], f"Calm regime alone\nN({MU_CALM},{SD_CALM}) -- 75% weight")

# Panel 2: stress regime alone (unweighted, for clarity)
axes_build[1].fill_between(x_grid, 0, st.norm.pdf(x_grid, MU_STRESS, SD_STRESS),
                            alpha=0.35, color=PALETTE["red"])
axes_build[1].plot(x_grid, st.norm.pdf(x_grid, MU_STRESS, SD_STRESS),
                   lw=2.2, color=PALETTE["red"])
axes_build[1].set_xlabel("daily return (%)")
panel(axes_build[1], f"Stress regime alone\nN({MU_STRESS},{SD_STRESS}) -- 25% weight")

# Panel 3: weighted sum = the mixture
axes_build[2].fill_between(x_grid, 0, pdf_calm_component,
                            alpha=0.35, color=PALETTE["blue"], label="calm (weighted)")
axes_build[2].fill_between(x_grid, 0, pdf_stress_component,
                            alpha=0.35, color=PALETTE["red"], label="stress (weighted)")
axes_build[2].plot(x_grid, pdf_true,
                   lw=2.2, color=PALETTE["ink"], label="mixture = sum")
axes_build[2].set_xlabel("daily return (%)")
axes_build[2].legend(fontsize=8)
panel(axes_build[2], "Weighted mixture\n(left shoulder visible)")

gtitle(fig, "How a mixture distribution is assembled (synthetic, illustrative)")
fig.tight_layout()
save(fig, "18_mixture_buildup.png"); plt.show()

# --- Combined chart: mixture vs unimodal
fig, ax = plt.subplots()
ax.hist(synth_rets, bins=80, density=True, color=PALETTE["grid"], label="simulated data")
ax.plot(x_grid, pdf_true, color=PALETTE["blue"], lw=2.2, label="true mixture")
ax.plot(x_grid, pdf_unimodal, color=PALETTE["red"], lw=2.2, ls="--", label="single normal fit")
ax.set_xlabel("daily return (%)"); ax.set_ylabel("density"); ax.legend()
titled(ax, "Mixture vs unimodal fit on synthetic two-regime returns (illustrative)",
       "The unimodal fit compromises; the mixture correctly describes both regimes.")
save(fig, "18_mixture_vs_unimodal.png"); plt.show()

# Left tail exceedance comparison
for q in [1, 5]:
    obs = np.percentile(synth_rets, q)
    mix_p = W_CALM * st.norm.cdf(obs, MU_CALM, SD_CALM) + W_STRESS * st.norm.cdf(obs, MU_STRESS, SD_STRESS)
    uni_p = st.norm.cdf(obs, mu_fit, sd_fit)
    print(f"p(return < {obs:.1f}%):  true mix {mix_p:.4f}   unimodal {uni_p:.4f}   "
          f"  (unimodal {'understates' if uni_p < mix_p else 'overstates'} tail risk)")

# %% [markdown]
# **What we infer.** The unimodal fit overestimates the probability of small negative returns and underestimates the probability of large ones. It is trying to split the difference between two qualitatively different populations. The general lesson: any statistic computed from a misspecified distribution is wrong in ways that are hard to spot from residuals alone. In crypto, regime differences are large enough that a single-regime model can materially misprice tail risk.
#
# > **Key takeaway.** Distributional forecasts report uncertainty honestly; mixture
# > distributions handle qualitatively different regimes. The mixture weights themselves
# > are parameters to estimate or assign from judgement, and they belong in the forecast
# > record.
#

# %% [markdown]
# ## 2. Proper scoring rules: Brier score, log score and CRPS
#
# You have a probability estimate for tomorrow's event. What stops you inflating it to 90% to look confident, when you privately believe 60%? With a naive accuracy measure, nothing: you pick the answer you think most likely and report certainty. The fix is a different kind of score.
#
# **A proper scoring rule cannot be gamed. The only way to maximise your expected score is to report your true beliefs.** If you think the probability of rain is 70% but report 90%, a proper rule penalises you for it. That is the whole point.
#
# Three scoring rules cover the three tiers of forecast richness.
#
# **Brier score** (binary events): the mean squared error between your forecast probability $p_t$ and the binary outcome $y_t \in \{0,1\}$:
# $$ BS = \frac{1}{T} \sum_t (p_t - y_t)^2 $$
#
# where:
# - $p_t$ -- your forecast probability for the event at time $t$
# - $y_t \in \{0, 1\}$ -- the binary outcome (1 = event occurred, 0 = did not)
# - $T$ -- total number of forecasts
#
# Lower is better; 0 is perfect; 0.25 is the score of a constant 50% forecast. The Brier **skill score** is $1 - BS / BS_{\text{ref}}$, where the reference is the climatological base rate forecast (always predicting the long-run event frequency). Positive means better than the base rate.
#
# **Log score** (probabilistic): rewards assigning high probability to the event that actually occurred. For a binary event:
# $$ LS = -\frac{1}{T} \sum_t \left[ y_t \log p_t + (1-y_t) \log(1-p_t) \right] $$
#
# where:
# - $p_t$ -- forecast probability of the event
# - $y_t$ -- binary outcome
# - $\log$ -- natural logarithm (base $e$)
#
# This is the negative log likelihood; lower is better. Logarithmic scoring is *strictly proper*: it is uniquely maximised by your true probability.
#
# **CRPS** (continuous ranked probability score): extends Brier to full distributional forecasts. It is the integral of the squared difference between your forecast CDF $F_t$ (the cumulative probability up to each value) and the empirical step function at the observed value $y_t$:
# $$ \text{CRPS}(F_t, y_t) = \int_{-\infty}^\infty \bigl(F_t(x) - \mathbf{1}[x \ge y_t]\bigr)^2 \, dx $$
#
# where:
# - $F_t(x)$ -- your forecast CDF evaluated at $x$ (the cumulative probability up to $x$)
# - $\mathbf{1}[x \ge y_t]$ -- indicator: 1 when $x$ is at or above the observed value,
#   0 otherwise (this is the empirical CDF of a single observation)
# - $dx$ -- integration over the full real line
#
# When the forecast is Gaussian $N(\mu_t, \sigma_t)$, CRPS has a closed form (shown in the next cell). Like Brier, lower is better; a point forecast gets the mean absolute error as its CRPS.
#
# ### Synthetic: demonstrating propriety by gaming the rules
#
# **Synthetic, illustrative experiment.** The true probability of an event is 0.60. A "strategic" forecaster reports a range of probabilities from 0.10 to 0.99 to see which earns the best score. For a proper rule, the expected score is uniquely best at the true probability: minimised for Brier, maximised for log skill. An improper rule could be gamed -- some other report would score better.
#
# **What you should see:** Brier and log scores are both minimised at the true probability 0.60. The U-shaped penalty means honest reporting is optimal.
#

# %%
# --- SYNTHETIC: proper scoring rules cannot be gamed -------------------------
TRUE_P = 0.60
reported = np.linspace(0.01, 0.99, 200)

# Expected Brier score under true distribution
exp_brier = TRUE_P * (reported - 1)**2 + (1 - TRUE_P) * reported**2

# Expected log score (negative log likelihood)
eps = 1e-12
exp_log = -(TRUE_P * np.log(reported + eps) + (1 - TRUE_P) * np.log(1 - reported + eps))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(reported, exp_brier, color=PALETTE["blue"], lw=2)
ax1.axvline(TRUE_P, color=PALETTE["red"], ls="--", lw=1.5, label=f"true p = {TRUE_P}")
ax1.set_xlabel("reported probability"); ax1.set_ylabel("expected Brier score")
ax1.legend(); panel(ax1, "Brier score")

ax2.plot(reported, exp_log, color=PALETTE["teal"], lw=2)
ax2.axvline(TRUE_P, color=PALETTE["red"], ls="--", lw=1.5, label=f"true p = {TRUE_P}")
ax2.set_xlabel("reported probability"); ax2.set_ylabel("expected log score")
ax2.legend(); panel(ax2, "Log score")

gtitle(fig, "Proper scoring rules: minimum at true probability (synthetic, illustrative)")
fig.tight_layout()
save(fig, "18_proper_scoring.png"); plt.show()

for name, scores in [("Brier", exp_brier), ("Log", exp_log)]:
    best_p = reported[np.argmin(scores)]
    print(f"{name} score minimised at reported p = {best_p:.2f}  (true = {TRUE_P:.2f})")

# %% [markdown]
# **Proper scoring bottoms out at the truth, and the log score punishes false certainty harder than the Brier score does.** Report 99% on an event with true probability 60% and the expected log score explodes towards infinity. The Brier score is more forgiving of extreme miscalibration. That makes it a less discriminating signal in practice, but easier to understand and communicate.
#
# > **What to look for.** Brier skill score above 0 means your forecast beats the base
# > rate; above 0.1 is a meaningful edge; above 0.3 is good by prediction-market
# > standards. A Brier score of 0.25 is exactly what a forecaster who always says 50%
# > would achieve, regardless of outcomes.
#
# > **Key takeaway.** Proper scoring rules are the only class of scoring that cannot be
# > gamed. Use them, not accuracy or hit rate, to evaluate probabilistic forecasts.
#

# %% [markdown]
# ### Closed-form Gaussian CRPS
#
# When the forecast distribution is Gaussian $N(\mu_t, \sigma_t)$, the CRPS integral has a closed form (Jordan et al., 2019):
#
# $$
# \text{CRPS}\bigl(N(\mu_t,\sigma_t),\,y_t\bigr)
#   = \sigma_t \!\left[ z_t\bigl(2\Phi(z_t)-1\bigr) + 2\phi(z_t) - \pi^{-1/2} \right]
# $$
#
# where:
# - $z_t = (y_t - \mu_t) / \sigma_t$ -- the standardised residual (how many sigmas the
#   observation is from the forecast mean)
# - $\Phi(\cdot)$ -- the standard-normal CDF
# - $\phi(\cdot)$ -- the standard-normal PDF
# - $\pi^{-1/2} \approx 0.5642$ -- a constant that ensures a perfect-mean point forecast
#   achieves CRPS equal to the MAE
#
# Read the bracket as two competing forces. The first term $z_t(2\Phi(z_t)-1)$ grows with the distance of the observation from the forecast mean: being far off costs you. The second term $2\phi(z_t)$ is a density reward: placing high density near the observation earns a lower (better) CRPS. Multiplying by $\sigma_t$ means a wider forecast is penalised in proportion to its width, unless it earns that penalty back by covering the observation.
#

# %%
# --- CRPS on a Gaussian distributional forecast (synthetic) ------------------
# Show that a confident but wrong forecast scores worse than an honest uncertain one.
obs_vals = np.array([2.5, -1.8, 0.4, 3.2, -0.9])   # five synthetic observations
fc_honest  = {"mu": np.array([1.0, -1.0, 0.5, 2.0, -0.5]),   # honest: wide, centred near obs
               "sigma": np.array([2.0, 2.0, 2.0, 2.0, 2.0])}
fc_overconf= {"mu": np.array([0.3, 0.3, 0.3, 0.3, 0.3]),     # overconfident: same wrong mean, narrow
               "sigma": np.array([0.3, 0.3, 0.3, 0.3, 0.3])}

def crps_gaussian(obs, mu, sigma):
    """Closed-form CRPS for a Gaussian forecast. Lower is better."""
    z = (obs - mu) / sigma
    return sigma * (z * (2 * st.norm.cdf(z) - 1) + 2 * st.norm.pdf(z) - 1 / np.sqrt(np.pi))

crps_h = crps_gaussian(obs_vals, fc_honest["mu"], fc_honest["sigma"])
crps_o = crps_gaussian(obs_vals, fc_overconf["mu"], fc_overconf["sigma"])

print("CRPS per observation (lower = better):")
print(f"  honest (wide, centred):     {crps_h.round(3)}  mean={crps_h.mean():.3f}")
print(f"  overconfident (narrow, off): {crps_o.round(3)}  mean={crps_o.mean():.3f}")

fig, axes = plt.subplots(1, len(obs_vals), figsize=(12, 3.8), sharey=True)
x_plot = np.linspace(-6, 8, 300)
for i, (ax, y) in enumerate(zip(axes, obs_vals)):
    for fc, col, lbl in [(fc_honest, PALETTE["blue"], "honest"),
                         (fc_overconf, PALETTE["red"], "overconf")]:
        mu_i, sig_i = fc["mu"][i], fc["sigma"][i]
        ax.plot(x_plot, st.norm.pdf(x_plot, mu_i, sig_i), color=col, lw=1.8,
                label=lbl if i == 0 else None)
    ax.axvline(y, color=PALETTE["ink"], lw=1.5, ls="--", label="obs" if i == 0 else None)
    ax.set_title(f"t={i+1}", loc="left", fontsize=10)
    ax.annotate(f"h:{crps_h[i]:.2f}\no:{crps_o[i]:.2f}", xy=(0.98, 0.95),
                xycoords="axes fraction", ha="right", va="top", fontsize=8.5,
                color=PALETTE["grey"])
    ax.set_xlabel("value")
axes[0].set_ylabel("density"); axes[0].legend(fontsize=8)
gtitle(fig, "CRPS: honest wide forecast beats overconfident wrong one (synthetic)")
fig.tight_layout()
save(fig, "18_crps_illustration.png"); plt.show()

# %% [markdown]
# **CRPS penalises overconfidence sharply.** Assign near-zero probability to the tails, and any observation that lands there is costly. A wider, properly centred forecast scores better precisely because it does not pretend to know where the outcome will fall. In crypto, large rare moves mean the penalty for tail overconfidence is not symmetric with the reward for being right -- which is why proper scoring matters especially here.
#
# > **Key takeaway.** CRPS rewards sharpness (narrow distributions) *and* calibration
# > (covering the observed value). A narrow wrong forecast loses worse than an honest wide
# > one. This is the mathematical version of "the cost of false precision".
#

# %% [markdown]
# ## 3. Calibration: reliability curves, PIT histograms, and sharpness
#
# A forecaster says "70% chance" on 100 different events. What does it mean for them to be right? Not that 70% is the correct probability for every event individually -- that is unknowable. It means that across those 100 events, roughly 70 actually occurred.
#
# **Calibration is the match between stated and realised frequencies.** It is separate from sharpness (how far from 50% the forecasts dare to go). A forecaster who says 70% on everything is calibrated on a dataset where 70% of events occur, but useless. Calibration without sharpness is the floor, not the ceiling.
#
# Two complementary diagnostics.
#
# **Reliability diagram (for binary forecasts):** bucket forecasts by their stated probability (0-10%, 10-20%, ...). Plot each bucket's stated probability against the fraction of events that actually occurred in that bucket. A perfectly calibrated forecaster lies on the 45-degree diagonal.
#
# **PIT histogram (for distributional forecasts):** the Probability Integral Transform converts each observation to its quantile under the forecast, $u_t = F_t(y_t)$. If the forecast is calibrated, these $u_t$ values are uniformly distributed on [0,1], so the histogram should be flat. A U-shape (humps at both edges, near 0 and 1) means the forecast is too narrow: it assigns too little probability to where observations actually land. A hump in the centre (inverse-U) means the forecast is too wide.
#
# **Sharpness** is the spread of the forecast distribution, independent of calibration. A forecaster who always says exactly 50% may be calibrated on balanced events but has no sharpness. A sharp, calibrated forecaster assigns probabilities far from 50% and gets them right. The goal is always: calibrated first, then as sharp as the data support.
#

# %%
# --- SYNTHETIC: reliability diagram ------------------------------------------
# Generate 1000 synthetic forecasts from three types of forecaster:
#   1. Calibrated: stated probability matches actual hit rate
#   2. Overconfident: states probabilities too extreme (0.1 -> 0.0, 0.9 -> 1.0)
#   3. Underconfident (hedging): always reports near 0.5
n_fcast = 1200
true_probs = RNG.uniform(0.1, 0.9, n_fcast)            # true event probabilities (known for synth)
outcomes_s = (RNG.random(n_fcast) < true_probs).astype(float)

# Calibrated: report true probability
p_cal = true_probs.copy()
# Overconfident: push towards extremes
p_overconf = np.clip(2 * p_cal - 0.5, 0.02, 0.98)
# Underconfident: squash towards 0.5
p_hedge = 0.5 + 0.3 * (p_cal - 0.5)

bins = np.linspace(0, 1, 11)
bin_centres = 0.5 * (bins[:-1] + bins[1:])

def reliability_curve(probs, outcomes, bins):
    stated, actual, n = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() > 5:
            stated.append(probs[mask].mean())
            actual.append(outcomes[mask].mean())
            n.append(mask.sum())
    return np.array(stated), np.array(actual), np.array(n)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
cases = [("Calibrated", p_cal, PALETTE["blue"]),
         ("Overconfident", p_overconf, PALETTE["red"]),
         ("Underconfident", p_hedge, PALETTE["amber"])]

for ax, (label, probs, col) in zip(axes, cases):
    s, a, n = reliability_curve(probs, outcomes_s, bins)
    ax.plot([0, 1], [0, 1], color=PALETTE["grey"], lw=1.2, ls="--", label="perfect")
    ax.scatter(s, a, s=n / 4, color=col, zorder=3, label=label, alpha=0.9)
    ax.plot(s, a, color=col, lw=1.5, alpha=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("stated probability")
    panel(ax, label)
    bs = np.mean((probs - outcomes_s)**2)
    ax.annotate(f"Brier {bs:.3f}", xy=(0.03, 0.94), xycoords="axes fraction",
                fontsize=9, color=col)
axes[0].set_ylabel("observed frequency")
gtitle(fig, "Reliability diagrams: three forecasting styles on synthetic data (illustrative)")
fig.tight_layout()
save(fig, "18_reliability_diagrams.png"); plt.show()

# %% [markdown]
# **Overconfidence bows the curve outward; underconfidence squashes it flat.** The calibrated forecaster hugs the diagonal. The overconfident one curves away from it: extreme stated probabilities produce less extreme actual rates. The underconfident one compresses the range. Notice that the Brier scores punish overconfidence more than underconfidence on this data. In crypto, models trained on volatile regimes and deployed in calm ones tend towards overconfidence, because the training distribution has wider tails.
#

# %%
# --- SYNTHETIC: PIT histogram ------------------------------------------------
# Gaussian distributional forecasts for 800 observations.
# Case 1: calibrated (true sigma used). Case 2: too narrow (40% of true sigma). Case 3: biased.
n_obs = 800
mu_true = RNG.normal(0.0, 0.5, n_obs)
sigma_true = np.abs(RNG.normal(2.0, 0.3, n_obs))
y_obs = RNG.normal(mu_true, sigma_true)              # actual observations (synthetic)

def pit_values(obs, mu, sigma):
    return st.norm.cdf(obs, loc=mu, scale=sigma)

pit_cal   = pit_values(y_obs, mu_true, sigma_true)               # calibrated
pit_narrow = pit_values(y_obs, mu_true, sigma_true * 0.4)        # overconfident: too narrow
pit_biased = pit_values(y_obs, mu_true + 1.5, sigma_true)        # biased: mean shifted high

fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), sharey=False)
labels_pit = [("Calibrated\n(flat = good)", pit_cal, PALETTE["blue"]),
              ("Too narrow\n(U-shape = bad)", pit_narrow, PALETTE["red"]),
              ("Biased high\n(left skew = bad)", pit_biased, PALETTE["amber"])]
for ax, (lbl, pit, col) in zip(axes, labels_pit):
    ax.hist(pit, bins=20, color=col, alpha=0.8, density=True)
    ax.axhline(1.0, color=PALETTE["grey"], lw=1.3, ls="--", label="uniform")
    ax.set_xlim(0, 1); ax.set_xlabel("PIT value")
    panel(ax, lbl)
axes[0].set_ylabel("density")
gtitle(fig, "PIT histograms: diagnosing distributional forecast quality (synthetic)")
fig.tight_layout()
save(fig, "18_pit_histograms.png"); plt.show()

# %% [markdown]
# **A flat PIT histogram is the signature of a calibrated distributional forecast.** The U-shape (too narrow) is the most common failure mode when researchers fit in-sample and deploy out-of-sample, because in-sample variance is underestimated. A single-sided skew reveals bias: the forecast mean is consistently wrong in one direction.
#
# > **What to look for.** PIT histogram roughly flat, no strong U-shape or skew.
# > Kolmogorov-Smirnov or Anderson-Darling p-value above 0.05 for uniformity (though
# > these tests have low power with fewer than 200 observations). Reliability curve on the
# > 45-degree diagonal within two standard errors in every bucket.
#
# > **Key takeaway.** Calibration and sharpness are separable: a calibrated forecaster may
# > still be unsharp (reporting 50% on everything). The goal is calibrated-first, then
# > as sharp as the data honestly support.
#

# %% [markdown]
# ## 4. The forecast ledger: point-in-time discipline and anti-revision mechanics
#
# **Every forecast must be stamped, stored and resolved, with no quiet deletions.** The silent revision is the original sin of judgemental forecasting: a researcher announces a view, it turns out wrong, the record is quietly updated to something more defensible, and the track record looks better than it is. This is not always dishonest; memory is fallible and notebooks get edited. The solution is mechanical. Write the forecast to a file at the time it is made, sign it with a hash, and resolve it against realised data when the window closes.
#
# ### Point-in-time discipline
#
# **Look-ahead bias kills more research than bad models do.** A forecast issued today must be built *exclusively* from data available today, not from data available when you write the code. Here is how it goes wrong: you compute a rolling feature (say, 30-day average volume) and join it to the forecast date using a modern pandas `.shift()` that you forget to apply. Every "forecast" you compute has seen the future. The backtest looks brilliant. The live performance is random.
#
# Four specific leakage vectors in forecast research:
#
# 1. **Target leakage:** the outcome variable appears, in any transformed form, as a
#    feature used to produce the forecast for that same period.
# 2. **Forward-fill leakage:** a slowly updated series (e.g., a weekly report) is
#    forward-filled across the period it covers rather than being joined at the release
#    date.
# 3. **In-sample normalisation:** a z-score computed using statistics from the full
#    sample, including future data, inflates apparent predictive power.
# 4. **Training-set contamination:** test observations are included in the training set
#    because the train/test split is applied to rows rather than to the underlying
#    time-series index.
#
# The automated test below verifies vector 3 (in-sample normalisation leakage) on synthetic data before applying it to the real ledger.
#

# %%
# --- SYNTHETIC: look-ahead leakage detection ---------------------------------
# Leakage vector 3: in-sample normalisation of a SMOOTHED feature.
#
# The trick is to use a *cumulative* log-return (a running sum of returns) as the
# feature -- then normalise it with full-sample statistics.  Because the cumulative
# return at time t is correlated with ALL future returns (the random walk has a
# trend component that the full-sample mean captures), normalising with the
# full-sample mean and std embeds information about future realisations into every
# past observation.  By contrast, the expanding-window normalisation can only see
# the historical portion.
#
# Simple daily returns have almost the same full-sample and expanding-window
# statistics (means and stds converge quickly), so they do NOT demonstrate leakage
# well -- the leaky and clean z-scores are nearly identical.  Cumulative returns
# diverge strongly because the full-sample mean absorbs the eventual level of the
# random walk.
n_leak = 500
# True DGP: pure random walk with NO predictive signal in increments
rets_leak_raw = RNG.normal(0.001, 0.02, n_leak)
prices_leak = np.cumprod(1 + rets_leak_raw)
# Cumulative log-return (the smoothed/integrated feature)
cum_log_ret = np.log(prices_leak)   # grows with time; full-sample normalisation leaks

# LEAKY: z-score of cumulative return using FULL-SAMPLE statistics (sees the future)
mu_full_c, sd_full_c = cum_log_ret.mean(), cum_log_ret.std()
z_leaky = (cum_log_ret - mu_full_c) / sd_full_c

# CLEAN: expanding-window z-score (uses ONLY past data available at each step)
z_clean = np.empty_like(cum_log_ret); z_clean[:] = np.nan
for i in range(20, len(cum_log_ret)):
    hist_c = cum_log_ret[:i]
    z_clean[i] = (cum_log_ret[i] - hist_c.mean()) / hist_c.std()

# Test: correlation of z-score with forward 5-day log return
rets_leak = np.diff(np.log(prices_leak))  # daily increments
t_idx_leak = np.arange(len(rets_leak) - 5)
fwd5_leak = np.array([rets_leak[i:i+5].sum() for i in t_idx_leak])
# Use only positions where both z-scores are defined
valid_start = 20
corr_leaky = np.corrcoef(z_leaky[t_idx_leak], fwd5_leak)[0, 1]
corr_clean  = np.corrcoef(z_clean[t_idx_leak[valid_start:]],
                          fwd5_leak[valid_start:])[0, 1]

print("Leakage demo -- cumulative-return z-score vs forward 5-day return")
print(f"  (True DGP is a pure random walk; NO predictive signal by construction)")
print(f"  Leaky (full-sample z):      |corr| = {abs(corr_leaky):.4f}  (corr={corr_leaky:+.4f})  <-- spurious signal")
print(f"  Clean (expanding-window z): |corr| = {abs(corr_clean):.4f}  (corr={corr_clean:+.4f})  <-- noise level")
print(f"  Leakage inflates |corr| by: {abs(corr_leaky)/max(abs(corr_clean),1e-9):.1f}x")
print(f"  The sign of the spurious correlation can be positive OR negative depending on")
print(f"  the random walk path; the key diagnostic is the inflated absolute magnitude.")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
t_plot = np.arange(len(z_leaky))
axes[0].plot(t_plot, z_leaky,        lw=0.8, color=PALETTE["red"],  alpha=0.85, label=f"leaky z  (|r|={abs(corr_leaky):.3f})")
axes[0].plot(t_plot[valid_start:], z_clean[valid_start:],
             lw=0.8, color=PALETTE["blue"], alpha=0.85, label=f"clean z  (|r|={abs(corr_clean):.3f})")
axes[0].axhline(0, color=PALETTE["grey"], lw=0.8)
axes[0].legend(fontsize=9)
panel(axes[0], "Leaky vs clean z-score of cumulative return (synthetic)")
axes[0].set_xlabel("time step")

axes[1].scatter(z_leaky[t_idx_leak], fwd5_leak,
                s=5, alpha=0.3, color=PALETTE["red"],
                label=f"leaky  |r|={abs(corr_leaky):.3f}")
axes[1].scatter(z_clean[t_idx_leak[valid_start:]], fwd5_leak[valid_start:],
                s=5, alpha=0.3, color=PALETTE["blue"],
                label=f"clean  |r|={abs(corr_clean):.3f}")
axes[1].axhline(0, color=PALETTE["grey"], lw=0.8)
axes[1].axvline(0, color=PALETTE["grey"], lw=0.8)
axes[1].set_xlabel("z-score"); axes[1].set_ylabel("forward 5-day log return")
axes[1].legend(fontsize=9)
panel(axes[1], "Scatter: z-score vs forward return")

gtitle(fig, "Look-ahead leakage: full-sample z-score of cumulative return inflates correlation (synthetic, illustrative)")
fig.tight_layout()
save(fig, "18_leakage_detection.png"); plt.show()

# %% [markdown]
# **Full-sample normalisation of cumulative returns plants future information at every past observation.** The leaky z-score of the cumulative return produces a materially larger absolute correlation with future 5-day returns than the clean version does -- on data that has NO predictive signal by construction (a pure random walk). The sign of the spurious correlation may be positive or negative depending on the walk's path. What matters diagnostically is that the absolute magnitude is inflated well above the noise level of the expanding-window z-score.
#
# The mechanism: the full-sample mean of a random walk absorbs the eventual level of the series, which is correlated with where the walk goes next. Normalise every past observation with that contaminated mean, and you plant future information at every point in time. Simple daily returns do NOT show this property (their mean converges quickly), which is why the feature used here is the cumulative log-return -- the most common form of in-sample normalisation leakage in momentum research.
#
# > **Key takeaway.** Look-ahead bias creates the appearance of predictive power in data
# > that contains none. The canonical detection test: run the demo on null data (no
# > signal by construction) and check whether |corr| of the feature with forward returns
# > collapses toward zero when you switch to expanding-window normalisation. If |corr|
# > stays elevated, you have leakage. The ratio printed above shows how large the
# > distortion can be.
#

# %%
# --- Real data: load BTC closes and build a rolling forecast ledger ----------
print("Loading BTC daily closes...")
btc = get_klines("BTCUSDT", interval="1d", start="2022-01-01")
btc["log_ret"] = np.log(btc["close"]).diff()
btc["rv21"] = btc["log_ret"].rolling(21).std() * np.sqrt(365) * 100   # 21-day realised vol %pa

# Feature: expanding-window z-score of rv21 (strictly clean)
btc["rv21_z"] = np.nan
for i in range(63, len(btc)):
    hist_rv = btc["rv21"].iloc[:i].dropna()
    if len(hist_rv) > 10:
        btc.iloc[i, btc.columns.get_loc("rv21_z")] = (
            (btc["rv21"].iloc[i] - hist_rv.mean()) / hist_rv.std()
        )

# The three binary forecast targets (defined at forecast time, resolved 30 days later)
#   T1: price band     -- will BTC close > 10% above today in 30 calendar days?
#   T2: vol regime     -- will 21-day RV exceed 60% in 30 days?
#   T3: upside streak  -- will BTC close > 5% above today in 30 days?
btc["fwd_close_30"] = btc["close"].shift(-30)
btc["fwd_rv21_30"]  = btc["rv21"].shift(-30)

btc["y_price_band"] = (btc["fwd_close_30"] > btc["close"] * 1.10).astype(float)
btc["y_vol_regime"] = (btc["fwd_rv21_30"] > 60.0).astype(float)
btc["y_upstreak"]   = (btc["fwd_close_30"] > btc["close"] * 1.05).astype(float)

# Train/test split: train on everything before 2025-06-01, test from 2025-06-01 onwards
TRAIN_END = pd.Timestamp("2025-06-01", tz="UTC")
TEST_START = pd.Timestamp("2025-06-01", tz="UTC")

train = btc.loc[:"2025-05-31"].dropna(subset=["rv21_z", "y_price_band"])
test  = btc.loc["2025-06-01":].dropna(subset=["rv21_z", "y_price_band"])

print(f"Train: {len(train)} days ({train.index.min().date()} to {train.index.max().date()})")
print(f"Test:  {len(test)} days  ({test.index.min().date()} to {test.index.max().date()})")

# Simple model: logistic function of rv21_z
# Fit coefficients on training data only (expanding-window cross-validated in spirit)
from scipy.optimize import minimize_scalar

def neg_log_lik(beta1, X, y):
    p = sigmoid(X * beta1)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))

# Note: this model has no intercept -- sigmoid(0) = 0.5 regardless of base rate.
# The training base rates (T1 ~0.30, T2 ~0.22, T3 ~0.42) all sit below 0.5, so the
# model starts from the wrong baseline and amplifies the regime-shift miscalibration
# explored in section 5.  In production, add an intercept term or apply Platt scaling
# (section 5 below) to shift the probability baseline to match the empirical base rate.

targets = {"T1 price band": "y_price_band",
           "T2 vol regime": "y_vol_regime",
           "T3 upstreak":   "y_upstreak"}

train_base_rates = {}
test_forecasts   = {}   # store model forecasts on test set
beta_fits        = {}

for label, col in targets.items():
    y_tr = train[col].values
    X_tr = train["rv21_z"].values
    res = minimize_scalar(lambda b: neg_log_lik(b, X_tr, y_tr), bounds=(-3, 3), method="bounded")
    beta_fits[label] = res.x
    train_base_rates[label] = y_tr.mean()

    X_te = test["rv21_z"].values
    p_te = sigmoid(X_te * res.x)
    test_forecasts[label] = p_te
    print(f"{label}: beta={res.x:.3f}  train base rate={y_tr.mean():.3f}"
          f"  test mean forecast={p_te.mean():.3f}")

# %% [markdown]
# The training base rates show the unconditional event frequency; the model betas show the direction of the volatility signal. A positive beta on the vol regime target is sensible (high current vol predicts high future vol), while the sign on price band is an empirical question. Watch whether the test-set mean forecast is close to the test-set realised frequency: that gap is the miscalibration you will fix with Platt scaling.
#

# %%
# --- Forecast ledger visualisation -------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
colours_fc = [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"]]

for ax, (label, col), col_str in zip(axes, targets.items(), colours_fc):
    p_fc = test_forecasts[label]
    y_te = test[col].values
    dates = test.index

    ax.fill_between(dates, 0, p_fc, alpha=0.25, color=col_str)
    ax.plot(dates, p_fc, lw=1.2, color=col_str, label="model forecast")
    ax.scatter(dates[y_te == 1], np.ones(int(y_te.sum())) * 0.02,
               marker="|", s=60, color=PALETTE["ink"], lw=1.5, label="event occurred")
    ax.axhline(train_base_rates[label], color=PALETTE["grey"], ls="--", lw=1,
               label=f"base rate ({train_base_rates[label]:.2f})")
    ax.set_ylabel("probability"); ax.legend(loc="upper right", fontsize=9)
    ax.set_title(label, loc="left", fontsize=11)

axes[-1].set_xlabel("date")
fig.suptitle("Rolling forecast ledger: three 30-day binary targets (BTC, real data)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "18_forecast_ledger.png"); plt.show()

# %% [markdown]
# **Where event ticks cluster around periods of high forecast probability, the model is earning its calibration score.** The ledger chart shows where the model was confident and whether the events occurred at those times. Periods where the forecast sits near the base rate are low-signal intervals: the z-score of realised vol is telling you very little, which is itself information.
#

# %%
# --- Score the forecast ledger -----------------------------------------------
print("Forecast ledger scores (test period):\n")
print(f"{'Target':<20} {'Brier':>8} {'Brier SS':>10} {'Log score':>11} {'Mean p':>8} {'Hit rate':>10}")
print("-" * 72)

for label, col in targets.items():
    y_te = test[col].values
    p_te = test_forecasts[label]
    base = train_base_rates[label]
    p_clip = np.clip(p_te, 1e-6, 1 - 1e-6)

    brier = np.mean((p_te - y_te) ** 2)
    brier_ref = np.mean((base - y_te) ** 2)   # base rate as reference
    bss = 1 - brier / brier_ref                # Brier skill score

    log_score = -np.mean(y_te * np.log(p_clip) + (1 - y_te) * np.log(1 - p_clip))
    mean_p = p_te.mean()
    hit_rate = ((p_te > 0.5) == y_te).mean()

    print(f"{label:<20} {brier:>8.4f} {bss:>10.3f} {log_score:>11.4f} {mean_p:>8.3f} {hit_rate:>10.3f}")

# %% [markdown]
# **What to look for.** A positive Brier skill score means the model beats the base rate on that target. A further check: log score below the entropy of the base rate distribution, which is `-(p*log(p) + (1-p)*log(1-p))`. A negative skill score means you are better off simply forecasting the base rate for every observation. The hit rate (binary accuracy above the 0.5 threshold) is shown for completeness, but it is not a proper scoring rule and should not drive model selection.
#
# ### Murphy (1973) Brier decomposition: reliability, resolution and uncertainty
#
# Murphy (1973) showed that the Brier score splits into three terms, each diagnosing a different failure mode:
#
# $$
# BS = \underbrace{\text{REL}}_{\text{calibration error}} -
#      \underbrace{\text{RES}}_{\text{forecast information}} +
#      \underbrace{\text{UNC}}_{\text{irreducible noise}}
# $$
#
# where:
# - $\text{REL} = \frac{1}{T}\sum_k n_k (\bar{p}_k - \bar{o}_k)^2$ -- **reliability**: sum of
#   squared deviations between the mean forecast in each probability bin $k$ and the
#   observed frequency in that bin; $n_k$ = number of observations in bin $k$,
#   $\bar{p}_k$ = mean stated probability, $\bar{o}_k$ = observed event rate
# - $\text{RES} = \frac{1}{T}\sum_k n_k (\bar{o}_k - \bar{o})^2$ -- **resolution**: how
#   much the observed event rate varies across forecast bins (a constant forecast has zero
#   resolution, regardless of calibration)
# - $\text{UNC} = \bar{o}(1 - \bar{o})$ -- **uncertainty**: the irreducible Bernoulli
#   variance of the outcome; depends only on the base rate, not the forecast
#
# Lower REL is better (less miscalibration); higher RES is better (more discrimination). A negative Brier skill score can mean either that REL is large (miscalibrated) or that RES is small (no discriminative signal). The decomposition tells the two apart.
#

# %%
# --- Murphy decomposition of the Brier score ----------------------------------
# Implements the reliability/resolution/uncertainty decomposition (Murphy, 1973).
def murphy_decomposition(p_fc, y_obs, n_bins=8):
    """
    Decompose the Brier score into reliability, resolution, and uncertainty.
    Returns (BS, REL, RES, UNC) where BS = REL - RES + UNC.
    """
    T = len(y_obs)
    o_bar = y_obs.mean()
    bins_m = np.linspace(0, 1, n_bins + 1)
    REL, RES = 0.0, 0.0
    for lo, hi in zip(bins_m[:-1], bins_m[1:]):
        mask = (p_fc >= lo) & (p_fc < hi)
        n_k = mask.sum()
        if n_k == 0:
            continue
        p_bar_k = p_fc[mask].mean()
        o_bar_k = y_obs[mask].mean()
        REL += n_k * (p_bar_k - o_bar_k) ** 2
        RES += n_k * (o_bar_k - o_bar) ** 2
    REL /= T
    RES /= T
    UNC = o_bar * (1 - o_bar)
    BS = REL - RES + UNC
    return BS, REL, RES, UNC

print("Murphy (1973) Brier score decomposition: REL - RES + UNC = BS\n")
print(f"{'Target':<20} {'REL':>8} {'RES':>8} {'UNC':>8} {'BS':>8}  {'Diagnosis'}")
print("-" * 80)
decomp_rows = {}
for label, col in targets.items():
    y_te = test[col].values
    p_te = test_forecasts[label]
    bs_check, rel, res, unc = murphy_decomposition(p_te, y_te)
    decomp_rows[label] = (bs_check, rel, res, unc)
    if rel > res:
        diagnosis = "miscalibrated (REL>RES: fix with Platt scaling)"
    else:
        diagnosis = "no signal (RES~0: model not discriminating)"
    print(f"{label:<20} {rel:>8.4f} {res:>8.4f} {unc:>8.4f} {bs_check:>8.4f}  {diagnosis}")

print()
print("REL = reliability (calibration error; lower is better)")
print("RES = resolution  (discriminative power; higher is better)")
print("UNC = uncertainty (irreducible; depends only on base rate)")
print("BS  = REL - RES + UNC  (binned approx; small discrepancy vs direct Brier is expected due to within-bin probability variance)")

# %% [markdown]
# **REL >> RES is the tell for regime-shift miscalibration: the probability scale is wrong, not the mechanism.** The decomposition separates two distinct failure modes. A large REL (reliability penalty) relative to RES means the model's probability scale is wrong: it systematically over- or under-states the event frequency. This is exactly what regime-shift miscalibration looks like. The model learned one base rate in training and now outputs wrong levels in the test period. Platt scaling (below) fixes this directly by re-centring the probability output.
#
# A small RES, independent of REL, means the feature (rv21_z) gives little discriminative information about which days will see the event. The model just predicts something close to a constant regardless of the volatility signal.
#
# In crypto, base rate instability across regimes is the dominant failure mode. REL >> RES is the typical pattern when you deploy a model trained on a bull run and test it in a consolidation period.
#
# ### Why negative Brier skill scores happen, and how to fix them
#
# If all three Brier skill scores are negative, the model is doing *worse* than simply forecasting the base rate for every observation. This is not necessarily evidence that the model is wrong. It is strong evidence that **the train and test base rates diverged**. The mechanics:
#
# - The model was fitted on data where the base rate (say, P(BTC > 10% in 30 days)) was,
#   e.g., 0.29. Its sigmoid function learned to output probabilities centred near 0.29.
# - In the test period the actual event rate may be much lower -- e.g., 0.12 -- because
#   the market entered a lower-volatility, smaller-move regime after the train period.
# - The model now systematically over-forecasts the event (states ~0.25 when the true
#   rate is 0.12), producing Brier scores worse than just saying 0.12 every day.
#
# The fix is **Platt scaling** (Platt, 1999): fit a logistic regression of binary outcomes on the raw model log-odds, using only the *test* period's early observations (or a held-out calibration slice). This applies a linear re-scaling to the model's probability output that adjusts for the regime shift.
#
# In production, Platt scaling uses a held-out calibration set, separate from both train and test. Here, as a diagnostic demonstration, we fit it on the test outcomes themselves to show the *maximum achievable* improvement. This is not a valid live estimate of skill, but it shows how much room there is for recalibration.
#

# %%
# --- Platt scaling: recalibrating model forecasts to the test regime ----------
# Platt scaling fits a logistic regression: outcome ~ a * logit(p_model) + b
# The intercept b adjusts for a base-rate shift; the slope a adjusts for confidence.
# NOTE: fitting on the test set is a diagnostic only -- it shows the ceiling of
# achievable calibration improvement, not live performance.
from scipy.optimize import minimize

def logit_safe(p, eps=1e-9):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

def platt_loss(params, log_odds, y):
    a, b = params
    p_cal = sigmoid(a * log_odds + b)
    p_cal = np.clip(p_cal, 1e-9, 1 - 1e-9)
    return -np.sum(y * np.log(p_cal) + (1 - y) * np.log(1 - p_cal))

print("Platt scaling -- recalibration diagnostic (fitted on test set)\n")
print(f"{'Target':<20} {'Raw BSS':>9} {'Platt BSS':>11} {'Raw mean p':>12} {'Platt mean p':>14} {'Actual rate':>13}")
print("-" * 85)

platt_forecasts = {}
for label, col in targets.items():
    y_te = test[col].values
    p_te = test_forecasts[label]
    base = train_base_rates[label]
    actual_rate = y_te.mean()

    log_odds_te = logit_safe(p_te)
    res_pl = minimize(platt_loss, x0=[1.0, 0.0], args=(log_odds_te, y_te),
                      method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6})
    a_pl, b_pl = res_pl.x
    p_platt = sigmoid(a_pl * log_odds_te + b_pl)
    platt_forecasts[label] = p_platt

    bss_raw   = 1 - np.mean((p_te - y_te)**2) / np.mean((base - y_te)**2)
    bss_platt = 1 - np.mean((p_platt - y_te)**2) / np.mean((base - y_te)**2)

    print(f"{label:<20} {bss_raw:>9.3f} {bss_platt:>11.3f} {p_te.mean():>12.3f} {p_platt.mean():>14.3f} {actual_rate:>13.3f}")

print()
print("Interpretation:")
print("  'Raw BSS' -- model as trained (train base rates embedded in sigmoid)")
print("  'Platt BSS' -- after re-centering probability output to test regime")
print("  Improvement = base-rate shift correction; slope/confidence may also adjust")
print("  A large gap between raw and Platt BSS confirms regime-shift miscalibration")
print("  In production: fit Platt on a held-out calibration slice, not the test set.")

# %% [markdown]
# ## 5. Calibration of the real forecast ledger
#
# A model trained on 2022-2025 data may have learned the wrong base rate for the test period. If the test period has a different unconditional event frequency -- because macro conditions, market structure, or BTC adoption state shifted -- the model's forecasts will be systematically biased relative to test outcomes. The mechanism is not wrong; the input distribution shifted. This is **regime-shift miscalibration**, and it is the most common reason a well-built backtested model underperforms live.
#
# The synthetic reliability diagrams in section 3 were designed to succeed: data generated from known probabilities with balanced base rates. The real ledger differs in two important ways.
#
# First, the train and test periods may be in different market regimes, as described above.
#
# Second, the test period here is short (a few months of daily data, after 30-day look-ahead windows). With fewer than 100 test observations, individual reliability-diagram buckets may have very few data points, making the diagram noisy. Read the diagram qualitatively: look for systematic deviation from the diagonal, not precision.
#
# If the model is regime-miscalibrated, the reliability curve will bow away from the diagonal in a systematic direction. Below the diagonal means overconfident; above means underconfident. The post-mortem below identifies the direction and proposes a correction (Platt scaling).
#

# %%
# --- Reliability diagrams on real forecasts ----------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
n_bins_rel = 8
bins_rel = np.linspace(0, 1, n_bins_rel + 1)

for ax, (label, col), col_str in zip(axes, targets.items(), colours_fc):
    p_te = test_forecasts[label]
    y_te = test[col].values

    stated_lst, actual_lst, n_lst = [], [], []
    for lo, hi in zip(bins_rel[:-1], bins_rel[1:]):
        mask = (p_te >= lo) & (p_te < hi)
        if mask.sum() >= 3:
            stated_lst.append(p_te[mask].mean())
            actual_lst.append(y_te[mask].mean())
            n_lst.append(mask.sum())
    stated_arr = np.array(stated_lst)
    actual_arr = np.array(actual_lst)
    n_arr = np.array(n_lst)

    ax.plot([0, 1], [0, 1], color=PALETTE["grey"], lw=1.2, ls="--", label="perfect")
    sc = ax.scatter(stated_arr, actual_arr, s=n_arr * 3, color=col_str, zorder=3, alpha=0.9)
    ax.plot(stated_arr, actual_arr, color=col_str, lw=1.5, alpha=0.7)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("stated probability")
    panel(ax, label)

axes[0].set_ylabel("observed frequency")
gtitle(fig, "Reliability diagrams on real BTC forecast ledger (bubble size = observations)")
fig.tight_layout()
save(fig, "18_reliability_real.png"); plt.show()

# %%
# --- PIT histogram (treat model as Gaussian distributional forecast) ----------
# For illustrating PIT on continuous outcomes, treat BTC 30-day return as the quantity
# of interest and use a Gaussian forecast based on the rolling mean and vol.
test_rets30 = (test["fwd_close_30"] / test["close"] - 1).dropna() * 100

# Expanding-window Gaussian forecast for 30-day return
mu_fc_list, sigma_fc_list = [], []
all_rets30 = (btc["fwd_close_30"] / btc["close"] - 1).dropna() * 100

# For each test date, estimate forecast params from training history
for dt in test_rets30.index:
    hist = all_rets30[:dt].dropna()
    if len(hist) > 30:
        mu_fc_list.append(hist.iloc[-63:].mean())    # rolling 63-day mean
        sigma_fc_list.append(hist.iloc[-63:].std())  # rolling 63-day std
    else:
        mu_fc_list.append(0.0)
        sigma_fc_list.append(5.0)

mu_fc = np.array(mu_fc_list)
sigma_fc = np.array(sigma_fc_list)
y_obs_rets = test_rets30.values

pit_real = st.norm.cdf(y_obs_rets, loc=mu_fc, scale=sigma_fc)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].hist(pit_real, bins=15, color=PALETTE["blue"], alpha=0.8, density=True)
axes[0].axhline(1.0, color=PALETTE["grey"], lw=1.3, ls="--", label="uniform (ideal)")
axes[0].set_xlim(0, 1); axes[0].set_xlabel("PIT value"); axes[0].set_ylabel("density")
axes[0].legend()
panel(axes[0], "PIT histogram: BTC 30-day return forecast")

# Sharpness: distribution of sigma_fc values
axes[1].hist(sigma_fc, bins=20, color=PALETTE["teal"], alpha=0.8)
axes[1].set_xlabel("forecast sigma (%)"); axes[1].set_ylabel("observations")
axes[1].axvline(np.median(sigma_fc), color=PALETTE["ink"], lw=1.5, ls="--",
                label=f"median {np.median(sigma_fc):.1f}%")
axes[1].legend()
panel(axes[1], "Sharpness: distribution of forecast widths")

gtitle(fig, "Calibration and sharpness of Gaussian return forecast (real BTC data)")
fig.tight_layout()
save(fig, "18_calibration_sharpness.png"); plt.show()

print(f"PIT mean: {pit_real.mean():.3f} (ideal 0.500)")
print(f"PIT std:  {pit_real.std():.3f} (ideal 0.289 for uniform)")
ks_stat, ks_p = st.kstest(pit_real, "uniform")
print(f"KS test vs uniform: stat={ks_stat:.3f}  p={ks_p:.3f}  "
      f"({'reject uniformity' if ks_p < 0.05 else 'cannot reject uniformity'})")

# %% [markdown]
# **The PIT histogram and sharpness panel together show both calibration quality and the model's adaptivity.** A PIT mean far from 0.5 indicates a bias in the forecast mean; a PIT standard deviation far from 0.289 indicates miscalibrated width. The sharpness panel shows how much the forecast widths vary: a narrow range means the model does not adapt to changing uncertainty.
#
# > **What to look for.** PIT histogram roughly flat with no strong U-shape. KS test
# > p-value above 0.05 (though this test has low power with fewer than 300 observations).
# > The sharpness distribution centred below the historical unconditional standard
# > deviation (otherwise the model is not sharper than simply using the long-run average).
#

# %% [markdown]
# ### Rolling calibration over time
#
# A single reliability diagram computed over the whole test period hides *when* calibration broke down. A rolling Brier skill score (computed on a 90-day expanding or rolling window) shows the trajectory: did the model start well and deteriorate, or was it always negative?
#
# If regime-shift miscalibration is the cause, the BSS will tend to decline over the test period as the train-regime assumptions go stale. A sudden drop aligned with a market event (e.g., a macro shock, a spot ETF approval) is particularly diagnostic.
#

# %%
# --- Rolling Brier skill score over the test period (T1 target) ---------------
# Using T1 (price band) as the most interpretable target.
label_roll = "T1 price band"
col_roll   = targets[label_roll]
y_roll     = test[col_roll].values
p_roll     = test_forecasts[label_roll]
base_roll  = train_base_rates[label_roll]

WINDOW = 30   # minimum observations per window; expanding from there
dates_roll = test.index

bss_rolling = []
dates_valid = []
for i in range(WINDOW, len(y_roll) + 1):
    yi = y_roll[:i]
    pi = p_roll[:i]
    bi = base_roll
    bs_i   = np.mean((pi - yi) ** 2)
    bs_ref = np.mean((bi - yi) ** 2)
    bss_i  = 1 - bs_i / bs_ref if bs_ref > 0 else np.nan
    bss_rolling.append(bss_i)
    dates_valid.append(dates_roll[i - 1])

bss_rolling = np.array(bss_rolling)

fig, ax = plt.subplots(figsize=(12, 4.0))
ax.fill_between(dates_valid, 0, bss_rolling,
                where=(bss_rolling >= 0),
                alpha=0.35, color=PALETTE["blue"],
                label="skill > 0 (beats base rate)")
ax.fill_between(dates_valid, 0, bss_rolling,
                where=(bss_rolling < 0),
                alpha=0.35, color=PALETTE["red"],
                label="skill < 0 (worse than base rate)")
ax.plot(dates_valid, bss_rolling, lw=1.5, color=PALETTE["ink"])
ax.axhline(0, color=PALETTE["grey"], lw=1.2, ls="--")
ax.set_xlabel("date")
ax.set_ylabel("Brier skill score (expanding window)")
ax.legend(fontsize=9)
titled(ax, f"Rolling calibration: Brier skill score over test period ({label_roll})",
       "Expanding window from first 30 obs. Declining trend = regime-shift miscalibration.")
save(fig, "18_rolling_bss.png"); plt.show()

final_bss = bss_rolling[-1] if len(bss_rolling) > 0 else np.nan
min_bss   = bss_rolling.min() if len(bss_rolling) > 0 else np.nan
print(f"Final expanding-window BSS ({label_roll}): {final_bss:.3f}")
print(f"Minimum BSS over test period:              {min_bss:.3f}")
print(f"Base rate (train): {base_roll:.3f}  |  Actual rate (test): {y_roll.mean():.3f}")

# %% [markdown]
# ## 6. Options-implied priors: the market's distributional forecast
#
# **The options market is a distributional forecast that is continuously updated, publicly available, and backed by real money.** Where a liquid options market exists, the implied probability density extracted from option prices is one of the most information-rich priors available to a researcher, because it reflects the aggregated views of participants with genuine skin in the game.
#
# **The intuition in three steps.** (1) The call price $C(K)$ declines as the strike $K$ increases: a higher strike makes the option less valuable. (2) Its first derivative $\partial C / \partial K$ is the negative of the risk-neutral probability that the asset finishes above $K$ -- the "digital option" price. (3) The second derivative $\partial^2 C / \partial K^2$ is the rate at which that digital probability changes with strike, which is exactly the risk-neutral probability *density* at strike $K$.
#
# The technique for extracting this density is the **Breeden-Litzenberger equation** (Breeden and Litzenberger, 1978). The risk-neutral probability density $q(S_T)$ of the underlying price at expiry is proportional to the second derivative of the call price surface with respect to strike:
#
# $$ q(S_T) = e^{rT} \frac{\partial^2 C}{\partial K^2} \bigg|_{K = S_T} $$
#
# where:
# - $q(S_T)$ -- the risk-neutral probability density of the asset price $S_T$ at expiry
# - $e^{rT}$ -- the capitalisation factor (present-value-to-expiry); discounts the forward
#   measure back to spot
# - $C(K)$ -- the market call option price as a function of strike $K$, at fixed maturity $T$
# - $K$ -- option strike price (the price at which the buyer has the right to purchase)
# - $T$ -- time to expiry in years
# - $r$ -- continuous risk-free interest rate
# - $\partial^2 C / \partial K^2$ -- second partial derivative of the call price with
#   respect to strike (the curvature of the call price curve)
#
# The chart below makes this three-step construction visible. In practice, options are only quoted at discrete strikes, so the second derivative is approximated with finite differences and the resulting density is smoothed.
#
# **The crucial caveat: risk-neutral versus physical.** The density extracted this way is the *risk-neutral* (pricing-measure) density $q$, not the *physical* (real-world) probability density $p$. The two differ by the market's risk premium.
#
# In equity markets, that difference (the **variance risk premium**) is large and well-documented: option markets consistently over-price tail risk relative to physical realisation, because investors pay a premium for downside protection. In crypto, the premium is even larger and more variable. Any use of options-implied probabilities as physical priors must account for this adjustment. An honest researcher states the adjustment explicitly or acknowledges it as a known limitation.
#
# ### Synthetic warm-up: extracting a density from a call price surface
#
# **Synthetic, illustrative data.** We construct a Black-Scholes call price surface with a known log-normal density, then recover the density using finite differences of the second derivative. This shows the technique works before we apply it to real data.
#
# The recovered density (dashed) should closely match the true log-normal density (solid). Any mismatch near the edges is a boundary-condition artefact of finite differencing.
#

# %%
# --- CONCEPT CHART: call price -> first derivative -> second derivative -------
# This three-panel chart makes the Breeden-Litzenberger intuition visible:
#   Left:   call price curve C(K) -- declines as strike rises
#   Middle: -dC/dK  = risk-neutral CDF of S_T (probability price > K)
#   Right:  d^2C/dK^2 = risk-neutral PDF of S_T (the density)
from scipy.stats import norm as sp_norm

def bs_call(S, K, T, r, sigma):
    """Black-Scholes call price."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * sp_norm.cdf(d1) - K * np.exp(-r * T) * sp_norm.cdf(d2)

S0_bl, T_bl, r_bl, sig_bl = 100.0, 0.25, 0.05, 0.40
K_bl = np.linspace(60, 155, 400)
C_bl = bs_call(S0_bl, K_bl, T_bl, r_bl, sig_bl)
dK_bl = K_bl[1] - K_bl[0]
dC_bl   = np.gradient(C_bl, dK_bl)           # first derivative  (negative of digital)
d2C_bl  = np.gradient(dC_bl, dK_bl)          # second derivative (density up to e^rT)
rn_pdf_bl = np.exp(r_bl * T_bl) * d2C_bl     # risk-neutral density

fig_bl, axes_bl = plt.subplots(1, 3, figsize=(14, 4.2))

# Panel 1: call price curve
axes_bl[0].plot(K_bl, C_bl, lw=2.2, color=PALETTE["blue"])
axes_bl[0].axvline(S0_bl, color=PALETTE["grey"], lw=1.2, ls="--", label=f"spot {S0_bl}")
axes_bl[0].set_xlabel("strike K");  axes_bl[0].set_ylabel("call price C(K)")
axes_bl[0].legend(fontsize=9)
panel(axes_bl[0], "Call price C(K)\n(declines as K rises)")

# Panel 2: first derivative (negative = risk-neutral CDF of price > K)
axes_bl[1].plot(K_bl, -dC_bl, lw=2.2, color=PALETTE["amber"])
axes_bl[1].axvline(S0_bl, color=PALETTE["grey"], lw=1.2, ls="--", label=f"spot {S0_bl}")
axes_bl[1].axhline(0.5, color=PALETTE["grey"], lw=0.8, ls=":")
axes_bl[1].set_xlabel("strike K");  axes_bl[1].set_ylabel("-dC/dK = P(S_T > K)")
axes_bl[1].legend(fontsize=9)
panel(axes_bl[1], "First deriv: -dC/dK\n= risk-neutral CDF")

# Panel 3: second derivative = density
axes_bl[2].plot(K_bl, np.clip(rn_pdf_bl, 0, None), lw=2.2, color=PALETTE["red"])
axes_bl[2].axvline(S0_bl, color=PALETTE["grey"], lw=1.2, ls="--", label=f"spot {S0_bl}")
axes_bl[2].set_xlabel("strike K");  axes_bl[2].set_ylabel("d²C/dK²  = risk-neutral PDF")
axes_bl[2].legend(fontsize=9)
panel(axes_bl[2], "Second deriv: d²C/dK²\n= risk-neutral density")

gtitle(fig_bl, "Breeden-Litzenberger: call price -> CDF -> PDF (synthetic BS surface, illustrative)")
fig_bl.tight_layout()
save(fig_bl, "18_bl_concept.png"); plt.show()

# %%
# --- SYNTHETIC: Breeden-Litzenberger density recovery (accuracy check) -------
S0, T_exp, r_rf, sigma_bs = 100.0, 0.25, 0.05, 0.40

strikes = np.linspace(60, 160, 400)
calls = bs_call(S0, strikes, T_exp, r_rf, sigma_bs)

# Second derivative via finite differences
dK = strikes[1] - strikes[0]
d2C_dK2 = np.gradient(np.gradient(calls, dK), dK)
rn_density = np.exp(r_rf * T_exp) * d2C_dK2          # risk-neutral density

# True log-normal density
F = S0 * np.exp(r_rf * T_exp)                         # forward price
sigma_lognorm = sigma_bs * np.sqrt(T_exp)
true_density = sp_norm.pdf(np.log(strikes / F), loc=-0.5 * sigma_lognorm**2,
                           scale=sigma_lognorm) / strikes

fig, ax = plt.subplots()
ax.plot(strikes, true_density / true_density.max(), color=PALETTE["blue"], lw=2.2,
        label="true log-normal density (normalised)")
ax.plot(strikes, np.clip(rn_density / rn_density[50:-50].max(), 0, 1.5),
        color=PALETTE["amber"], lw=2.0, ls="--", label="Breeden-Litzenberger recovered density")
ax.axvline(S0, color=PALETTE["grey"], lw=1.2, ls=":", label=f"spot S = {S0}")
ax.set_xlabel("price at expiry"); ax.set_ylabel("density (normalised)")
ax.legend()
titled(ax, "Breeden-Litzenberger density extraction on synthetic BS surface (illustrative)",
       "Edge artefacts from finite differencing; interior recovery is accurate.")
save(fig, "18_breeden_litzenberger.png"); plt.show()

print(f"Synthetic: BS vol = {sigma_bs:.0%}, T = {T_exp:.2f}yr, S0 = {S0:.0f}, F = {F:.1f}")
print(f"Recovered density integrates to {np.trapezoid(np.clip(rn_density, 0, None), strikes):.3f}"
      f" (should be ~1 for a proper density)")

# %% [markdown]
# **The interior density recovers cleanly; edge artefacts are a finite-differencing limitation at the strike extremes.** Those boundary artefacts are a known limitation at the extreme strikes, where there are few or no market quotes. Practitioners typically use a smoothing spline or a parametric smile model (SABR, SVI) before differentiating, to avoid this.
#
# In general, the Breeden-Litzenberger technique is the principled way to read a distributional forecast from option prices. In crypto specifically, Deribit is the primary options venue; its public API returns implied volatilities by strike, from which calls can be reconstructed.
#
# ### Real data: using options-implied volatility as a forward uncertainty estimate
#
# Deribit's public options data requires no API key for current market data. For a committed fixture representing a stable snapshot, we use the implied volatilities embedded in the fixture and reconstruct the density.
#

# %%
# --- Fixture: Deribit-like snapshot (committed parquet) ----------------------
FIXTURE_PATH = DATA / "18_deribit_snapshot.parquet"

if FIXTURE_PATH.exists():
    snap = pd.read_parquet(FIXTURE_PATH)
    snap_src = snap.get("expiry_date", pd.Series(["UNKNOWN"])).iloc[0]
    if snap_src == "SYNTHETIC":
        print(f"Using committed synthetic Deribit fixture ({len(snap)} strikes).")
        print("  -> This is a point-in-time synthetic smile (BTC ~63,500); NOT live data.")
        print("  -> Delete data/18_deribit_snapshot.parquet to attempt a live fetch.")
    else:
        print(f"Using committed Deribit fixture: expiry={snap_src}, {len(snap)} strikes.")
        print("  -> This is a point-in-time snapshot; NOT live market data.")
else:
    # Fetch from Deribit public REST (no key required)
    import requests as rq
    try:
        # Get BTC options instruments for the nearest quarterly expiry
        resp = rq.get("https://www.deribit.com/api/v2/public/get_instruments",
                      params={"currency": "BTC", "kind": "option", "expired": False},
                      timeout=15)
        instruments = resp.json()["result"]
        # Find the nearest expiry by days
        from datetime import datetime
        now_ts = datetime.utcnow().timestamp() * 1000
        expiries = sorted(set(i["expiration_timestamp"] for i in instruments))
        # Pick the first expiry that is at least 14 days out
        target_exp = next((e for e in expiries if (e - now_ts) / 86400000 > 14), expiries[0])
        target_date = pd.Timestamp(target_exp, unit="ms").strftime("%d%b%y").upper()
        target_days = (target_exp - now_ts) / 86400000

        # Fetch all options at that expiry
        instrs_at_exp = [i for i in instruments
                         if i["expiration_timestamp"] == target_exp and
                            i["option_type"] in ("call", "put")]
        # Get ticker for each (one call per unique strike)
        rows = []
        for inst in instrs_at_exp[:30]:   # limit API calls
            try:
                r2 = rq.get("https://www.deribit.com/api/v2/public/ticker",
                             params={"instrument_name": inst["instrument_name"]},
                             timeout=10)
                tk = r2.json()["result"]
                rows.append({
                    "instrument": inst["instrument_name"],
                    "strike": inst["strike"],
                    "option_type": inst["option_type"],
                    "iv": tk.get("mark_iv", np.nan),
                    "bid_iv": tk.get("bid_iv", np.nan),
                    "ask_iv": tk.get("ask_iv", np.nan),
                    "underlying_price": tk.get("underlying_price", np.nan),
                    "expiry_date": target_date,
                    "days_to_expiry": round(target_days, 1),
                })
            except Exception:
                continue
        snap = pd.DataFrame(rows).dropna(subset=["iv"])
        snap = snap[snap["iv"] > 0].sort_values("strike")
        snap.to_parquet(FIXTURE_PATH)
        print(f"Fetched {len(snap)} options, saved fixture.")
    except Exception as exc:
        print(f"Deribit fetch failed ({exc}); generating synthetic fixture.")
        # Build a realistic synthetic smile fixture
        spot = 63500.0
        days = 35.0
        # Typical Deribit smile: higher IV for OTM puts (negative skew)
        strikes_fix = np.array([40000, 45000, 50000, 55000, 60000, 65000, 70000,
                                 75000, 80000, 90000, 100000], dtype=float)
        # Quadratic smile: base 55% IV, skew and smile terms
        moneyness = np.log(strikes_fix / spot)
        iv_smile = 0.55 - 0.08 * moneyness + 0.12 * moneyness**2  # synthetic smile
        snap = pd.DataFrame({
            "strike": strikes_fix,
            "option_type": "call",
            "iv": iv_smile,
            "underlying_price": spot,
            "expiry_date": "SYNTHETIC",
            "days_to_expiry": days,
        })
        snap.to_parquet(FIXTURE_PATH)
        print(f"Saved synthetic fixture: {len(snap)} rows.")

snap = snap.sort_values("strike")
print(snap[["strike", "option_type", "iv", "underlying_price", "days_to_expiry"]].head(10).to_string())

# %%
# --- Build implied density from smile ----------------------------------------
# Use ATM-strike calls for density extraction; smooth the smile first.
calls_snap = snap[snap["option_type"] == "call"].copy()
if len(calls_snap) < 5:
    # Fall back to all option types if only calls are sparse
    calls_snap = snap.copy()

spot_now = calls_snap["underlying_price"].iloc[0]
T_days = calls_snap["days_to_expiry"].iloc[0]
T_yr = T_days / 365.0
r_rate = 0.05   # risk-free rate (approximation)

# Reconstruct call prices from IV using Black-Scholes
def bs_call_v(S, K, T, r, iv):
    if T <= 0 or iv <= 0:
        return np.maximum(S - K, 0)
    d1 = (np.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    return S * sp_norm.cdf(d1) - K * np.exp(-r * T) * sp_norm.cdf(d2)

calls_snap["C"] = calls_snap.apply(
    lambda row: bs_call_v(spot_now, row["strike"], T_yr, r_rate, row["iv"]),
    axis=1
)

# Interpolate onto a fine strike grid and compute second derivative
Kmin = calls_snap["strike"].min() * 0.95
Kmax = calls_snap["strike"].max() * 1.05
K_fine = np.linspace(Kmin, Kmax, 300)
C_interp = np.interp(K_fine, calls_snap["strike"].values, calls_snap["C"].values)
dK_fine = K_fine[1] - K_fine[0]
d2C = np.gradient(np.gradient(C_interp, dK_fine), dK_fine)
rn_dens = np.clip(np.exp(r_rate * T_yr) * d2C, 0, None)
rn_dens /= (np.trapezoid(rn_dens, K_fine) + 1e-12)   # normalise

# Reference: log-normal with ATM IV
iv_atm = calls_snap.loc[(calls_snap["strike"] - spot_now).abs().idxmin(), "iv"]
F_fwd = spot_now * np.exp(r_rate * T_yr)
sig_lnorm = iv_atm * np.sqrt(T_yr)
lognorm_ref = sp_norm.pdf(np.log(K_fine / F_fwd), loc=-0.5 * sig_lnorm**2,
                          scale=sig_lnorm) / K_fine
lognorm_ref /= (np.trapezoid(lognorm_ref, K_fine) + 1e-12)

fig, ax = plt.subplots()
ax.plot(K_fine, rn_dens, color=PALETTE["blue"], lw=2.2, label="options-implied density")
ax.plot(K_fine, lognorm_ref, color=PALETTE["grey"], lw=1.8, ls="--",
        label=f"log-normal ref (ATM IV = {iv_atm:.0%})")
ax.axvline(spot_now, color=PALETTE["amber"], lw=1.5, ls=":", label=f"spot {spot_now:,.0f}")
ax.axvline(F_fwd, color=PALETTE["red"], lw=1.2, ls=":", label=f"forward {F_fwd:,.0f}")
ax.set_xlabel("BTC price at expiry"); ax.set_ylabel("risk-neutral density")
ax.legend(fontsize=9)
titled(ax, f"BTC options-implied risk-neutral density (T = {T_days:.0f} days)",
       "Risk-neutral measure: adjusts for risk premium before use as physical prior.")
save(fig, "18_options_implied_density.png"); plt.show()

# Implied probabilities for a few price targets
for pct in [-20, -10, 0, 10, 20]:
    target = spot_now * (1 + pct / 100)
    if target < K_fine[0] or target > K_fine[-1]:
        continue
    prob_above = np.trapezoid(rn_dens[K_fine >= target], K_fine[K_fine >= target])
    print(f"P(BTC > {target:,.0f} in {T_days:.0f}d) = {prob_above:.3f}  "
          f"({spot_now*(1+pct/100)/1000:.0f}k, {pct:+d}%)")

# %% [markdown]
# **Where the implied density sits above the log-normal, the market is pricing in more probability than ATM vol alone implies. This is the skew effect.** The implied density integrates to 1 and spans the plausible range of BTC prices at expiry. In crypto, put options are typically more expensive than the symmetric log-normal predicts, reflecting demand for downside protection and the historical tendency for large left-tail moves.
#
# The risk-neutral caveat is critical: the extracted probabilities are under the pricing measure, not the physical measure. Using them as physical priors over-states tail probabilities by the variance risk premium (estimated at 10-20 vol points in BTC).
#
# > **Key takeaway.** Options-implied densities are the market's distributional forecast,
# > updated continuously, with real money behind them. They are risk-neutral, not physical;
# > state that adjustment whenever you use them as priors for physical events.
#

# %% [markdown]
# ## 7. Prediction-market priors: Polymarket prices as probability reads
#
# **Prediction markets are aggregated probabilistic beliefs, updated in real time, with financial incentives for accuracy.** A market where you can buy "Yes" at 0.45 and sell at 0.46 implies a consensus probability of roughly 45-46% for the event. The mechanism is simple: anyone who knows something others do not can profit by buying the underpriced outcome, pushing the price towards the truth. The resulting price is not one expert's opinion. It is the market-clearing consensus across everyone willing to stake money on it.
#
# This makes prediction markets a different information source from a model or an options chain. They aggregate the judgement of many participants, some of whom may have private information the model cannot see.
#
# Polymarket is the largest binary prediction market platform with a public API that needs no authentication to read current market probabilities. That makes it a genuinely free, live data source for probabilistic priors.
#
# **Biases and resolution mechanics to state honestly:**
# - **Favourite-longshot bias:** in sports betting and prediction markets, low-probability
#   events are often overpriced (the longshot) and high-probability events underpriced
#   (the favourite). The magnitude varies by domain and market depth.
# - **Liquidity risk:** thin markets can be manipulated cheaply and the bid-ask spread
#   can be wide; thicker markets are more trustworthy.
# - **Resolution ambiguity:** the market's resolve criteria may differ from the event
#   definition you care about; check the resolution source.
# - **Tail risks unpriced:** Polymarket markets rarely price very long-horizon tail events
#   correctly, because participants discount uncertainty over long time horizons.
#

# %%
# --- CONCEPT CHART: how prediction markets aggregate information ---------------
# Illustrative supply-demand diagram showing how prices move toward true probability.
# Scenario: true probability = 0.62.  Market starts at 0.40 (under-priced).
# As informed traders buy Yes, supply shifts, price rises toward true prob.

fig_pm, axes_pm = plt.subplots(1, 2, figsize=(13, 4.5))

# Left panel: supply-demand diagram
q_grid = np.linspace(0, 1, 200)
# Demand curves: early market (uninformed, low) vs informed market (shifted right)
demand_early    = 0.35 + 0.55 * np.exp(-3 * q_grid)     # uninformed demand
demand_informed = 0.55 + 0.55 * np.exp(-3 * q_grid)     # informed demand (shifted up)
supply = 1 - q_grid                                       # supply of Yes shares

# Find equilibria
eq_early = q_grid[np.argmin(np.abs(demand_early - supply))]
eq_infor = q_grid[np.argmin(np.abs(demand_informed - supply))]

axes_pm[0].plot(q_grid, demand_early,    color=PALETTE["grey"],  lw=1.8, ls="--", label="uninformed demand")
axes_pm[0].plot(q_grid, demand_informed, color=PALETTE["blue"],  lw=2.2, label="informed demand")
axes_pm[0].plot(q_grid, supply,          color=PALETTE["ink"],   lw=1.8, label="supply")
axes_pm[0].axhline(0.62, color=PALETTE["amber"], lw=1.2, ls=":", label="true probability = 0.62")
axes_pm[0].axvline(eq_early, color=PALETTE["grey"], lw=1.0, ls="--")
axes_pm[0].axvline(eq_infor, color=PALETTE["blue"], lw=1.0, ls="--")
axes_pm[0].annotate(f"early\nprice\n{supply[np.argmin(np.abs(demand_early-supply))]:.2f}",
                    xy=(eq_early, supply[np.argmin(np.abs(demand_early-supply))]),
                    xytext=(eq_early - 0.18, 0.55), arrowprops=dict(arrowstyle="->", color=PALETTE["grey"]),
                    fontsize=9, color=PALETTE["grey"])
axes_pm[0].annotate(f"informed\nprice\n{supply[np.argmin(np.abs(demand_informed-supply))]:.2f}",
                    xy=(eq_infor, supply[np.argmin(np.abs(demand_informed-supply))]),
                    xytext=(eq_infor + 0.05, 0.45), arrowprops=dict(arrowstyle="->", color=PALETTE["blue"]),
                    fontsize=9, color=PALETTE["blue"])
axes_pm[0].set_xlabel("quantity of Yes shares traded"); axes_pm[0].set_ylabel("price (= probability)")
axes_pm[0].legend(fontsize=8)
panel(axes_pm[0], "Information aggregation mechanism\n(price moves toward truth as informed traders buy)")

# Right panel: favourite-longshot bias illustration
true_probs_pm  = np.linspace(0.02, 0.98, 50)
# Favourite-longshot bias: low-prob events overpriced, high-prob underpriced
market_probs   = 0.5 + 0.75 * (true_probs_pm - 0.5) + 0.12 * np.sin(np.pi * true_probs_pm)
axes_pm[1].plot([0, 1], [0, 1], color=PALETTE["grey"], lw=1.2, ls="--", label="perfect (price = truth)")
axes_pm[1].plot(true_probs_pm, market_probs, color=PALETTE["red"], lw=2.2, label="typical market price")
axes_pm[1].fill_between(true_probs_pm[:20],   market_probs[:20],   true_probs_pm[:20],   alpha=0.2,
                        color=PALETTE["red"],  label="overpriced longshots")
axes_pm[1].fill_between(true_probs_pm[-20:],  market_probs[-20:],  true_probs_pm[-20:],  alpha=0.2,
                        color=PALETTE["blue"], label="underpriced favourites")
axes_pm[1].set_xlabel("true probability"); axes_pm[1].set_ylabel("market price")
axes_pm[1].legend(fontsize=8)
panel(axes_pm[1], "Favourite-longshot bias\n(low-p events overpriced, high-p underpriced)")

gtitle(fig_pm, "Prediction market mechanics: information aggregation and biases (illustrative)")
fig_pm.tight_layout()
save(fig_pm, "18_prediction_market_concept.png"); plt.show()

# %%
# --- Polymarket: fetch current BTC-related market probabilities ---------------
POLY_FIXTURE = DATA / "18_polymarket_snapshot.parquet"

if POLY_FIXTURE.exists():
    poly_df = pd.read_parquet(POLY_FIXTURE)
    # Detect synthetic vs live fixture by checking question content
    is_synthetic = poly_df["question"].str.contains("SYNTHETIC|synthetic", na=False).any() or len(poly_df) <= 5
    if is_synthetic:
        print(f"Using committed synthetic Polymarket fixture ({len(poly_df)} markets).")
        print("  -> This is a point-in-time synthetic snapshot; NOT live Polymarket data.")
        print("  -> Delete data/18_polymarket_snapshot.parquet to attempt a live fetch.")
    else:
        print(f"Using committed Polymarket fixture: {len(poly_df)} markets (point-in-time snapshot).")
else:
    import requests as rq
    try:
        resp = rq.get("https://gamma-api.polymarket.com/markets?closed=false&limit=200",
                      timeout=15)
        markets = resp.json()
        rows_poly = []
        for m in markets:
            outcomes = m.get("outcomes", [])
            prices = m.get("outcomePrices", [])
            if len(outcomes) >= 2 and len(prices) >= 2:
                try:
                    p_yes = float(prices[0])
                    rows_poly.append({
                        "question": m["question"][:120],
                        "liquidity": float(m.get("liquidity", 0)),
                        "p_yes": p_yes,
                        "end_date": m.get("endDate", "")[:10],
                        "category": m.get("category", ""),
                    })
                except (ValueError, TypeError):
                    continue
        poly_df = pd.DataFrame(rows_poly).sort_values("liquidity", ascending=False)
        poly_df.to_parquet(POLY_FIXTURE)
        print(f"Fetched {len(poly_df)} markets, saved fixture.")
    except Exception as exc:
        print(f"Polymarket fetch failed ({exc}); using synthetic fixture.")
        # Synthetic stand-in
        poly_df = pd.DataFrame({
            "question": ["Will BTC exceed $100k by end 2026?",
                         "Will ETH exceed $5k by end 2026?",
                         "Will BTC dominate altcoins in Q3 2026?"],
            "liquidity": [250000, 80000, 45000],
            "p_yes": [0.52, 0.31, 0.68],
            "end_date": ["2026-12-31", "2026-12-31", "2026-09-30"],
            "category": ["Crypto", "Crypto", "Crypto"],
        })
        poly_df.to_parquet(POLY_FIXTURE)
        print("Saved synthetic Polymarket fixture.")

# Filter for crypto-relevant and liquid markets to display
crypto_kws = ["btc", "bitcoin", "eth", "ethereum", "crypto", "sol", "price"]
mask_crypto = poly_df["question"].str.lower().str.contains("|".join(crypto_kws), na=False)
liquid_mask = poly_df["liquidity"] >= 10000

# Show top crypto markets + top 10 most liquid overall as a sample
display_df = pd.concat([
    poly_df[mask_crypto].head(5),
    poly_df[liquid_mask].head(10)
]).drop_duplicates().head(12)

print("\nPolymarket snapshot (selected markets):")
for _, row in display_df.iterrows():
    bar_len = int(row["p_yes"] * 20)
    bar = "#" * bar_len + "-" * (20 - bar_len)
    print(f"  [{bar}] {row['p_yes']:.2f}  liq={row['liquidity']/1e3:.0f}k  {row['question'][:60]}")

# %% [markdown]
# **Each probability is a capital-weighted market consensus, and the liquidity figure is the first thing to check before trusting it.** A $10k market can be moved by a single participant; a $500k+ market needs substantial capital to manipulate and is more informative. The question text defines the resolution condition; always read it before using the probability as a prior.
#

# %%
# --- Visualise top liquid markets as a probability bar chart -----------------
top_n = min(12, len(poly_df[liquid_mask]))
top_mkts = poly_df[liquid_mask].head(top_n).copy()
top_mkts["label"] = top_mkts["question"].str[:55]

fig, ax = plt.subplots(figsize=(11, 0.55 * top_n + 1.5))
ys = np.arange(len(top_mkts))
colours_bar = [PALETTE["blue"] if p > 0.5 else PALETTE["red"] for p in top_mkts["p_yes"]]
bars = ax.barh(ys, top_mkts["p_yes"], color=colours_bar, alpha=0.85, height=0.6)
ax.axvline(0.5, color=PALETTE["grey"], lw=1.2, ls="--")
ax.set_yticks(ys)
ax.set_yticklabels(top_mkts["label"].values, fontsize=9)
ax.set_xlabel("implied probability (Yes)")
ax.set_xlim(0, 1)
for i, (bar, liq) in enumerate(zip(bars, top_mkts["liquidity"])):
    ax.annotate(f"{liq/1e3:.0f}k", xy=(bar.get_width() + 0.02, i),
                va="center", fontsize=8, color=PALETTE["grey"])
titled(ax, "Polymarket: top liquid open markets",
       "Blue = Yes favoured (>50%); red = No favoured. Annotation = liquidity (USD k).")
fig.tight_layout()
save(fig, "18_polymarket_priors.png"); plt.show()

# %% [markdown]
# > **Key takeaway.** Prediction-market prices are fast, incentive-aligned, continuously
# > updated probability reads. Use them as one input into a blended forecast, not as
# > ground truth; state the liquidity, the resolution condition and the known biases
# > (favourite-longshot, thin-market manipulation risk) every time.
#

# %% [markdown]
# ## 8. Probability-weighted scenario framework
#
# **A framework without triggers is just a list of stories.** A scenario framework trades precision for clarity. Instead of one distribution over all outcomes, you name the qualitatively different worlds you see as plausible, assign a probability to each, and compute expected values and key sensitivities explicitly. What makes it a forecast rather than a narrative is the trigger rules: explicit conditions that would cause you to shift weights, stated before the data arrive.
#
# The structure is deliberate:
# - **Named scenarios** with explicit trigger conditions and early signals
# - **Probability weights** that sum to 1 (these are your prior; state where they come from)
# - **Key assumptions** per scenario (what must be true for this scenario to hold)
# - **Expected-value arithmetic** across scenarios (the model output, not a narrative)
# - **Trigger rules**: what evidence would cause you to shift weights, and in which direction
#
# ### A worked example: BTC 30-day outlook framework
#
# The three scenarios below use the existing BTC model outputs (options-implied density, model forecasts, Polymarket priors) as input. The weights are illustrative but consistent with the data computed above.
#

# %%
# --- Scenario framework: BTC 30-day outlook ----------------------------------
# Scenario 1: Continuation / Consolidation
# Scenario 2: Breakout (>10% upside)
# Scenario 3: Stress / Drawdown (>15% downside)

# Extract implied quantiles from options density for context
if "rn_dens" in dir() and len(rn_dens) > 10:
    cdf_rn = np.cumsum(rn_dens) * (K_fine[1] - K_fine[0])
    cdf_rn /= cdf_rn[-1]
    q05_impl  = K_fine[np.searchsorted(cdf_rn, 0.05)]
    q25_impl  = K_fine[np.searchsorted(cdf_rn, 0.25)]
    q75_impl  = K_fine[np.searchsorted(cdf_rn, 0.75)]
    q95_impl  = K_fine[np.searchsorted(cdf_rn, 0.95)]
    p_gt10    = 1 - cdf_rn[np.searchsorted(K_fine, spot_now * 1.10)]
    p_lt15dn  = cdf_rn[np.searchsorted(K_fine, spot_now * 0.85)]
else:
    # Fallback if density step was skipped
    spot_now = 63500.0
    q05_impl, q25_impl, q75_impl, q95_impl = 44000, 55000, 73000, 85000
    p_gt10, p_lt15dn = 0.28, 0.12

# Scenario definitions
scenarios = {
    "Consolidation": {
        "weight": 0.50,
        "return_mean_%": 2.0,
        "return_sd_%": 8.0,
        "assumptions": [
            "Macro risk appetite stable; no major Fed surprise",
            "Crypto regulatory environment unchanged",
            "BTC realised vol stays below 60% annualised",
        ],
        "early_signals": [
            "RV21 trending below 40%",
            "ETF flows neutral (net zero over rolling 5 days)",
        ],
        "trigger_up": "Two consecutive weeks with RV21 > 70% AND positive trend -- shift 10pp to Breakout",
        "trigger_dn": "BTC closes below 55k on high volume -- shift 15pp to Stress",
    },
    "Breakout": {
        "weight": 0.30,
        "return_mean_%": 14.0,
        "return_sd_%": 7.0,
        "assumptions": [
            "Institutional ETF inflows resume at Q1 2024 pace",
            "No new sovereign ban or exchange insolvency event",
            "Options market implied vol falls (vol-crush into trend)",
        ],
        "early_signals": [
            "ETF net inflows > $500m per week for 2+ weeks",
            "BTC dominance rising, alt-coins lagging",
        ],
        "trigger_up": "BTC closes above 75k on volume > 30-day average -- shift 10pp from Consolidation",
        "trigger_dn": "Breakout stalls below 70k for 5 days after initial move -- shift 10pp to Consolidation",
    },
    "Stress": {
        "weight": 0.20,
        "return_mean_%": -18.0,
        "return_sd_%": 10.0,
        "assumptions": [
            "Risk-off macro event (CPI surprise, credit spread widening)",
            "Funding rates go deeply negative (forced long unwind)",
            "On-chain large-holder distribution visible in mempool data",
        ],
        "early_signals": [
            "Funding rates below -0.05% per 8h for 3+ consecutive periods",
            "Open interest drops > 20% in 48h (liquidation cascade starting)",
        ],
        "trigger_up": "BTC recovers above current price within 72h -- shift 10pp from Stress to Consolidation",
        "trigger_dn": "BTC closes below 50k -- shift 10pp from Consolidation to Stress",
    },
}

# Sanity: weights sum to 1
total_w = sum(s["weight"] for s in scenarios.values())
assert abs(total_w - 1.0) < 0.001, f"Weights sum to {total_w}, not 1"

# Expected value
ev_return = sum(s["weight"] * s["return_mean_%"] for s in scenarios.values())
ev_var = sum(s["weight"] * (s["return_sd_%"]**2 + s["return_mean_%"]**2)
             for s in scenarios.values()) - ev_return**2
ev_sd = np.sqrt(ev_var)

print("=== BTC 30-Day Scenario Framework ===\n")
print(f"{'Scenario':<18} {'Weight':>8} {'Mean return':>14} {'Std dev':>10}")
print("-" * 55)
for name, s in scenarios.items():
    print(f"{name:<18} {s['weight']:>8.0%} {s['return_mean_%']:>13.1f}% {s['return_sd_%']:>9.1f}%")
print("-" * 55)
print(f"{'Expected value':<18} {total_w:>8.0%} {ev_return:>13.1f}% {ev_sd:>9.1f}%")
print()
print(f"Spot: {spot_now:,.0f}   Horizon: 30 calendar days")
print(f"Options-implied P(>10% up) = {p_gt10:.1%}   P(>15% dn) = {p_lt15dn:.1%}")
print(f"  cf Breakout weight {scenarios['Breakout']['weight']:.0%}  Stress weight {scenarios['Stress']['weight']:.0%}")

# %%
# --- Scenario framework: visual summary chart --------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 5.0))

# Left panel: scenario weights (pie-like but as horizontal bars for readability)
ax_w = axes[0]
names_sc = list(scenarios.keys())
weights_sc = [scenarios[n]["weight"] for n in names_sc]
colours_sc = [PALETTE["teal"], PALETTE["blue"], PALETTE["red"]]
bars_sc = ax_w.barh(names_sc, weights_sc, color=colours_sc, alpha=0.85, height=0.55)
ax_w.set_xlim(0, 0.8)
ax_w.set_xlabel("probability weight")
for bar, w in zip(bars_sc, weights_sc):
    ax_w.annotate(f"{w:.0%}", xy=(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2),
                  va="center", fontsize=11, fontweight="bold")
panel(ax_w, "Scenario weights")

# Middle panel: return distributions per scenario
ax_r = axes[1]
x_ret = np.linspace(-55, 45, 500)
for name, col in zip(names_sc, colours_sc):
    s = scenarios[name]
    pdf_s = st.norm.pdf(x_ret, s["return_mean_%"], s["return_sd_%"])
    ax_r.fill_between(x_ret, 0, pdf_s * s["weight"], alpha=0.35, color=col)
    ax_r.plot(x_ret, pdf_s * s["weight"], color=col, lw=1.8, label=name)
# Mixture density
mixture_pdf = sum(st.norm.pdf(x_ret, s["return_mean_%"], s["return_sd_%"]) * s["weight"]
                  for s in scenarios.values())
ax_r.plot(x_ret, mixture_pdf, color=PALETTE["ink"], lw=2.2, ls="--", label="mixture")
ax_r.axvline(ev_return, color=PALETTE["amber"], lw=1.5, ls=":",
             label=f"EV {ev_return:.1f}%")
ax_r.set_xlabel("30-day return (%)"); ax_r.set_ylabel("weighted density")
ax_r.legend(fontsize=8)
panel(ax_r, "Return distributions (weighted)")

# Right panel: expected price at various quantiles from mixture
mix_q = [0.05, 0.25, 0.50, 0.75, 0.95]
mix_quantiles = [spot_now * (1 + np.percentile(
    np.concatenate([RNG.normal(s["return_mean_%"], s["return_sd_%"],
                               int(s["weight"] * 10000)) for s in scenarios.values()]),
    100 * q) / 100)
    for q in mix_q]

ax_q = axes[2]
ax_q.barh([f"q{int(q*100)}" for q in mix_q], mix_quantiles,
          color=[PALETTE["red"], PALETTE["amber"], PALETTE["teal"], PALETTE["blue"], PALETTE["ink"]],
          alpha=0.8, height=0.55)
ax_q.axvline(spot_now, color=PALETTE["grey"], lw=1.5, ls="--",
             label=f"spot {spot_now/1e3:.0f}k")
ax_q.set_xlabel("BTC price (USD)"); ax_q.legend(fontsize=9)
ax_q.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}k"))
panel(ax_q, "Mixture quantiles at 30d")

gtitle(fig, "BTC 30-day scenario framework (illustrative; weights are model-informed)")
fig.tight_layout()
save(fig, "18_scenario_framework.png"); plt.show()

# %% [markdown]
# **The mixture is wider than any single scenario -- correctly so, because you are also uncertain which world you are in.** The three-scenario structure forces explicit probability assignments and combines them into a mixture forecast that is wider than any single scenario's distribution. The EV return and the mixture quantiles are the honest summary of this framework, not the modal scenario.
#
# The trigger rules turn this from a one-time snapshot into a living discipline. As new data arrive, the weights update according to pre-announced rules rather than post-hoc rationalisation. That is the forecasting version of pre-registration.
#
# > **Key takeaway.** A scenario framework is useful precisely because it forces you to
# > be explicit about the conditions under which each world holds, and to state the
# > triggers that would move you from one world to another before the data arrive. A
# > framework without trigger rules is a narrative, not a forecast.
#

# %% [markdown]
# ### Blending model, options and prediction-market probabilities into an ensemble
#
# The three sources disagree by measure and by information type. The logistic model is calibrated to historical frequencies; the options density is risk-neutral; the prediction market aggregates dispersed judgement. A weighted average is how you hold all three without discarding any.
#
# You now have three independently computed probability estimates for the same BTC event (price > +10% in 30 days):
#
# | Source | Probability | Basis | Caveat |
# |---|---|---|---|
# | Logistic model | $p_{\text{model}}$ | rv21 z-score signal on training data | regime-shift miscalibration |
# | Options-implied | $p_{\text{options}}$ | Breeden-Litzenberger density | risk-neutral measure (not physical) |
# | Prediction market | $p_{\text{poly}}$ | Polymarket consensus | favourite-longshot bias, thin liquidity |
#
# A **probability ensemble** takes a weighted average. The weights should reflect your confidence in each source's reliability for the specific question. A simple equal-weight average is a sensible prior when you have no strong reason to prefer one source over another.
#
# The ensemble probability, with weights $w_1, w_2, w_3$ (summing to 1), is:
#
# $$
# p_{\text{ensemble}} = w_1 \, p_{\text{model}} + w_2 \, p_{\text{options}} + w_3 \, p_{\text{poly}}
# $$
#
# where:
# - $w_i \geq 0$ and $\sum_i w_i = 1$ -- convexity constraint ensures $p_{\text{ensemble}}$ is a valid probability
# - Each $p_i$ is the independently estimated probability from source $i$
# - The optimal weights, if you have a validation set, minimise the Brier score of the ensemble over that set
#
# The ensemble probability lies between the three sources, with its position set by the weights. Comparing the ensemble to each individual source on a fan chart shows the agreement or disagreement across sources.
#
# > **Note on the synthetic fixture.** When the notebook runs against the committed
# > Polymarket fixture, the highest-liquidity BTC market resolves to a fixed-dollar,
# > end-of-year event (e.g. "Will BTC exceed $100k by end 2026?"), not a 30-day
# > relative-return event. The ensemble is therefore blending heterogeneous questions;
# > in live use, search for a market whose resolution condition matches the 30-day
# > price-band target exactly before treating $p_{\text{poly}}$ as a comparable estimate.
#

# %%
# --- Ensemble probability: blend model, options and prediction-market ---------
# Extract the current model probability for T1 (price band, i.e., P(BTC >+10% in 30d))
# on the most recent test observation.
label_ens = "T1 price band"
col_ens   = targets[label_ens]

# Model: most recent Platt-scaled forecast (adjusted for regime shift)
p_model_latest = float(platt_forecasts[label_ens][-1]) if len(platt_forecasts.get(label_ens, [])) > 0 \
                 else float(test_forecasts[label_ens][-1])

# Options-implied: P(BTC > spot * 1.10) from the risk-neutral density
# (already computed as p_gt10 in section 6)
try:
    p_options = float(p_gt10)
except NameError:
    p_options = 0.28   # fallback if section 6 was not run
# Note: the risk-neutral p_options overstates physical probability due to variance risk
# premium; we apply a rough 3pp downward correction as a physical-measure adjustment
p_options_adjusted = max(0.0, p_options - 0.03)

# Polymarket: pick the nearest BTC price target from the snapshot
poly_btc = poly_df[poly_df["question"].str.lower().str.contains("btc|bitcoin", na=False)]
if len(poly_btc) > 0:
    p_poly = float(poly_btc.sort_values("liquidity", ascending=False)["p_yes"].iloc[0])
else:
    p_poly = 0.52  # fallback

# Ensemble weights: equal-weight (sensible prior with no validation data)
w_model, w_options, w_poly = 1/3, 1/3, 1/3
p_ensemble = w_model * p_model_latest + w_options * p_options_adjusted + w_poly * p_poly

# Higher-conviction weight: if the options market is more liquid, weight it higher
w2_model, w2_options, w2_poly = 0.25, 0.50, 0.25
p_ensemble_optfocus = w2_model * p_model_latest + w2_options * p_options_adjusted + w2_poly * p_poly

print("=== Ensemble probability: P(BTC > +10% in 30 days) ===\n")
print(f"  Logistic model (Platt-scaled):        p = {p_model_latest:.3f}")
print(f"  Options-implied (risk-neutral):       p = {p_options:.3f}")
print(f"  Options-implied (physical adj. -3pp): p = {p_options_adjusted:.3f}")
print(f"  Polymarket consensus:                 p = {p_poly:.3f}")
print()
print(f"  Equal-weight ensemble (1/3 each):     p = {p_ensemble:.3f}")
print(f"  Options-focused (25/50/25):           p = {p_ensemble_optfocus:.3f}")
print()
print("Interpretation:")
max_spread = max(p_model_latest, p_options_adjusted, p_poly) - min(p_model_latest, p_options_adjusted, p_poly)
print(f"  Max source spread = {max_spread:.2f}")
if max_spread > 0.15:
    print("  Sources diverge by more than 15pp -- investigate before trading on the ensemble.")
else:
    print("  Sources broadly agree (spread <= 15pp) -- ensemble is reliable.")
if abs(p_model_latest - p_options_adjusted) > 0.15:
    print("  Model and options diverge > 15pp: investigate before trading on the ensemble.")
if abs(p_model_latest - p_poly) > 0.15:
    print("  Model and Polymarket diverge > 15pp: investigate before trading on the ensemble.")

# Visualise: fan chart of the three sources + two ensembles
fig_ens, ax_ens = plt.subplots(figsize=(9, 4.5))
sources = {
    "Logistic model\n(Platt-scaled)": p_model_latest,
    "Options-implied\n(physical adj.)": p_options_adjusted,
    "Polymarket\nconsensus": p_poly,
    "Equal-weight\nensemble": p_ensemble,
    "Options-focused\nensemble": p_ensemble_optfocus,
}
colours_ens = [PALETTE["teal"], PALETTE["blue"], PALETTE["amber"],
               PALETTE["ink"], PALETTE["red"]]
xs = np.arange(len(sources))
vals = list(sources.values())
bars_ens = ax_ens.bar(xs, vals, color=colours_ens, alpha=0.82, width=0.55)
ax_ens.set_xticks(xs)
ax_ens.set_xticklabels(list(sources.keys()), fontsize=9)
ax_ens.set_ylabel("probability")
ax_ens.set_ylim(0, max(vals) * 1.35)
ax_ens.axhline(0.5, color=PALETTE["grey"], lw=1.0, ls="--", label="50% (coin flip)")
for bar, val in zip(bars_ens, vals):
    ax_ens.annotate(f"{val:.2f}", xy=(bar.get_x() + bar.get_width() / 2, val + 0.01),
                    ha="center", fontsize=10, fontweight="bold")
ax_ens.legend(fontsize=9)
titled(ax_ens, f"Ensemble: P(BTC >+10% in 30 days) -- three sources + two blends",
       "Sources differ in measure (risk-neutral vs physical) and information type.")
save(fig_ens, "18_ensemble_blend.png"); plt.show()

# %% [markdown]
# **For short-dated events, lean on options; for long-dated structural questions, prediction markets tend to be more informative.** Liquid options markets carry the most up-to-date signal for events under 30 days. For longer-dated structural questions (will BTC dominate crypto in 2026?), prediction markets aggregate a broader set of analysts. The logistic model provides a stable anchor that is less susceptible to short-term market noise.
#
# The ensemble chart makes source agreement visible at a glance. When model, options and prediction market probabilities cluster tightly, the ensemble inherits high confidence.
#
# When they diverge -- for example the model says 30% while options say 45% -- it signals a disagreement worth investigating. Either the market has information the model lacks, or the options market's risk-neutral premium is inflating the reading. The disciplined response: state the disagreement, name the most likely cause, and note which source you weight most for this specific question.
#
# > **Key takeaway.** An ensemble probability is more than the average of its components:
# > it forces you to elicit and document three independent readings before you have a
# > position, which is a discipline in itself. State the weights, the sources, and the
# > adjustment (physical vs risk-neutral) every time you report an ensemble probability.
#

# %% [markdown]
# ### Forecast ledger anti-revision: signing a ledger entry with a hash
#
# The prose in section 4 explained the mechanic; here is the code. A hash signature makes a ledger entry tamper-evident: change the probability and the hash changes, so the mismatch is detectable. In practice, you write the entry to a JSONL file (one JSON object per line) and sign the whole file's content with SHA-256. Anyone can re-compute the hash to verify nothing was altered.
#
# The implementation below shows the full cycle: create an entry, write it to disk, sign it, and verify the signature. In a live research workflow you would append one entry per forecast date, never overwrite.
#

# %%
# --- Ledger anti-revision: write, sign and verify a forecast entry -----------
import hashlib, json
from pathlib import Path

ledger_path = DATA / "18_forecast_ledger.jsonl"

# Build the ledger entry for today's ensemble forecast
entry = {
    "forecast_date":   "2026-06-13",
    "target":          "BTC > +10% in 30 calendar days",
    "horizon_end":     "2026-07-13",
    "p_model":         round(p_model_latest, 4),
    "p_options":       round(p_options_adjusted, 4),
    "p_poly":          round(p_poly, 4),
    "p_ensemble":      round(p_ensemble, 4),
    "weights":         {"model": w_model, "options": w_options, "poly": w_poly},
    "model_version":   "logistic_rv21z_v1_platt",
    "resolved":        False,
    "outcome":         None,
}

# Append the entry to the JSONL file (one entry per line, never overwrite)
with open(ledger_path, "a") as f:
    f.write(json.dumps(entry) + "\n")

# Sign the entire ledger file content with SHA-256
ledger_text = ledger_path.read_text()
digest = hashlib.sha256(ledger_text.encode()).hexdigest()
sig_path = DATA / "18_forecast_ledger.sha256"
sig_path.write_text(digest + "\n")

print("Ledger entry written and signed.")
print(f"  File:   {ledger_path}")
print(f"  Lines:  {ledger_text.count(chr(10))}")
print(f"  SHA-256: {digest}")
print()

# Verify: re-compute hash from file and compare to stored signature
stored_digest = sig_path.read_text().strip()
verify_digest = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
match = stored_digest == verify_digest
print(f"Verification: {'PASS -- ledger unmodified' if match else 'FAIL -- ledger was altered!'}")
print()
print("Latest ledger entry:")
latest_entry = json.loads(ledger_text.strip().split("\n")[-1])
for k, v in latest_entry.items():
    print(f"  {k:<18}: {v}")

# %% [markdown]
# **The SHA-256 digest is a one-way fingerprint of the ledger file's contents. Any change to any character -- including a retroactively revised probability -- produces a completely different hash, and the verification check fails.** This is not cryptographic security (anyone can delete the .sha256 file too), but it is a strong practical discipline. The file timestamp, combined with version control history, makes post-hoc revision visible.
#
# In a production workflow: commit both the JSONL ledger and the .sha256 signature file to git. The git commit hash then independently timestamps the forecast. To resolve an entry, add a new line with `"resolved": true` and `"outcome": 1` or `0`; never edit past lines.
#
# > **Key takeaway.** A probabilistic forecast that can be quietly revised is not a
# > forecast -- it is a post-hoc rationalisation. The hash-and-append mechanic costs
# > one line of code but closes the silent-revision loophole permanently.
#

# %% [markdown]
# ## Calibration post-mortem
#
# A calibration post-mortem is a written review of the forecast ledger at the end of the horizon, following a fixed template. It is the discipline that closes the loop.
#
# **Template (for the real ledger above):**
# 1. For each target, state the base rate, the mean forecast, and the Brier skill score.
# 2. Identify whether the forecaster was systematically over- or under-confident, using
#    the reliability diagram.
# 3. State the most common failure mode (wrong direction, poorly timed, right direction
#    wrong magnitude).
# 4. State the proposed fix (e.g., recalibrate with Platt scaling, widen the distribution,
#    adjust the prior).
# 5. Sign and date the post-mortem. Do not revise past forecasts.
#

# %%
# --- Calibration post-mortem summary -----------------------------------------
print("=== Calibration Post-Mortem: BTC 30-day binary targets ===\n")
print(f"Ledger period: {test.index.min().date()} to {test.index.max().date()}")
print(f"Observations: {len(test)}\n")

for label, col in targets.items():
    y_te = test[col].values
    p_te = test_forecasts[label]
    p_clip = np.clip(p_te, 1e-6, 1 - 1e-6)
    base = train_base_rates[label]

    brier = np.mean((p_te - y_te) ** 2)
    brier_ref = np.mean((base - y_te) ** 2)
    bss = 1 - brier / brier_ref
    mean_p_te = p_te.mean()
    actual_rate = y_te.mean()

    # Calibration direction
    diff = mean_p_te - actual_rate
    cal_note = ("overconfident (states too high)" if diff > 0.05
                else "underconfident (states too low)" if diff < -0.05
                else "roughly calibrated")

    print(f"Target: {label}")
    print(f"  Base rate (train):       {base:.3f}")
    print(f"  Mean forecast (test):    {mean_p_te:.3f}")
    print(f"  Actual rate (test):      {actual_rate:.3f}")
    print(f"  Brier skill score:       {bss:.3f}  "
          f"({'beats' if bss > 0 else 'below'} base rate)")
    print(f"  Calibration direction:   {cal_note}")
    print()

print("Post-mortem signed: model version 1.0, run date 2026-06-13")
print("Next review: 90 days from run date or after next major regime change.")

# %% [markdown]
# **A positive Brier skill score means the model's signal is adding value over the base rate; a negative one means the historical average beats it.** The post-mortem turns the scoring numbers into actionable diagnostics. The calibration direction note tells you which way to adjust the model's probability scale in the next version.
#

# %% [markdown]
# ## Further reading and resources
#
# The references below point to primary sources for every technique covered in this
# module. Where a URL is given, it was verified as live in June 2026.
#
# **Proper scoring rules and calibration**
#
# - Gneiting, T. and Raftery, A.E. (2007). "Strictly proper scoring rules, prediction,
#   and estimation." *Journal of the American Statistical Association*, 102(477), 359-378.
#   DOI: 10.1198/016214506000001437. The foundational paper defining propriety and
#   covering Brier score, log score and CRPS in a unified framework.
#
# - Brier, G.W. (1950). "Verification of forecasts expressed in terms of probability."
#   *Monthly Weather Review*, 78(1), 1-3. The original Brier score paper.
#
# - Gneiting, T. and Katzfuss, M. (2014). "Probabilistic Forecasting."
#   *Annual Review of Statistics and Its Application*, 1, 125-151.
#   DOI: 10.1146/annurev-statistics-062713-085831.
#
# - Murphy, A.H. (1973). "A new vector partition of the probability score."
#   *Journal of Applied Meteorology*, 12(4), 595-600.
#   Introduces the resolution/reliability/uncertainty decomposition of the Brier score.
#
# **Calibration and reliability**
#
# - DeGroot, M.H. and Fienberg, S.E. (1983). "The comparison and evaluation of
#   forecasters." *Journal of the Royal Statistical Society Series D (The Statistician)*,
#   32(1-2), 12-22. The reliability diagram as a calibration tool.
#
# - Diebold, F.X., Gunther, T.A. and Tay, A.S. (1998). "Evaluating density forecasts
#   with applications to financial risk management." *International Economic Review*,
#   39(4), 863-883. The PIT histogram for distributional forecast evaluation.
#
# **CRPS and ensemble forecasting**
#
# - Matheson, J.E. and Winkler, R.L. (1976). "Scoring rules for continuous probability
#   distributions." *Management Science*, 22(10), 1087-1096.
#
# - Jordan, A., Kruger, F. and Lerch, S. (2019). "Evaluating probabilistic forecasts
#   with scoringRules." *Journal of Statistical Software*, 90(12).
#   DOI: 10.18637/jss.v090.i12. The paper behind the R scoringRules package, which
#   also covers the closed-form Gaussian CRPS.
#
# **Options-implied densities**
#
# - Breeden, D.T. and Litzenberger, R.H. (1978). "Prices of state-contingent claims
#   implicit in option prices." *Journal of Business*, 51(4), 621-651.
#   The original derivation of the risk-neutral density from option prices.
#
# - Jackwerth, J.C. (1999). "Option-implied risk-neutral distributions and implied
#   binomial trees: A literature review." *Journal of Derivatives*, 7(2), 66-82.
#
# - Ait-Sahalia, Y. and Lo, A.W. (1998). "Nonparametric estimation of state-price
#   densities implicit in financial asset prices." *Journal of Finance*, 53(2), 499-547.
#   DOI: 10.1111/0022-1082.215228.
#
# **Prediction markets**
#
# - Prediction Market Association. Handbook at https://www.predictionmarkets.org/
#   (accessed June 2026).
#
# - Wolfers, J. and Zitzewitz, E. (2004). "Prediction markets." *Journal of Economic
#   Perspectives*, 18(2), 107-126. DOI: 10.1257/0895330041371277.
#
# - Pennock, D.M. et al. (2001). "The real power of artificial markets." *Science*,
#   291(5506), 987-988. DOI: 10.1126/science.1062002.
#
# **Scenario frameworks and judgement**
#
# - Tetlock, P.E. and Gardner, D. (2015). *Superforecasting: The Art and Science of
#   Prediction*. Crown Publishers. The empirical basis for judgemental forecasting best
#   practices and the Good Judgment Project.
#
# - Kahneman, D. and Tversky, A. (1979). "Prospect theory: An analysis of decision
#   under risk." *Econometrica*, 47(2), 263-291. The cognitive biases that prediction
#   market design and proper scoring rules are designed to counteract.
#
# **Point-in-time data and leakage**
#
# - Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
#   Chapter 4 covers look-ahead bias, combinatorial purged cross-validation, and the
#   multiple-testing correction (deflated Sharpe ratio).
#
# - Kapoor, S. and Narayanan, A. (2022). "Leakage and the reproducibility crisis in
#   machine learning-based science." arXiv:2207.07048.
#
# *Links verified June 2026. DOI links resolve via https://doi.org/.*
