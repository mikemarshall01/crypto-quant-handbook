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
# # Module 17: Bayesian Inference
#
# **The whole idea in one sentence:** instead of a single best-guess estimate, Bayesian inference gives you a probability distribution over every unknown. So you can say "the half-life is probably between 8 and 22 days" rather than "the half-life is 14 days" -- and mean it.
#
# Classical statistics asks: given these data, what is the most likely parameter value? Bayesian statistics asks a wider question: given these data *and* my prior knowledge, what is the full distribution of plausible parameter values? The two approaches often give similar point estimates. But the Bayesian answer also tells you how certain to be, how that certainty depends on the amount of data, and how to share information coherently across related groups.
#
# **What we cover**
# 1. Bayes' theorem from first principles
# 2. Priors and prior predictive checks
# 3. MCMC sampling with PyMC: HMC/NUTS and diagnostics (R-hat, ESS, divergences)
# 4. Robust models: Student-T noise for fat-tailed returns
# 5. Hierarchical models and partial pooling: pooling volatility across assets
# 6. Variational inference (ADVI) as the fast approximation -- and its trade-offs
# 7. Posterior predictive checks
# 8. Model comparison: WAIC and LOO-CV
# 9. Bayesian credible intervals on mean-reversion half-life
# 10. Point-in-time discipline and look-ahead in Bayesian forecasts
#
# A **Further reading and resources** section at the end collects the canonical papers, books and documentation behind every technique.
#
# > **Data:** Binance public daily klines (free, no key; fixture Parquets committed
# > under `data/` so the notebook runs offline).
# > Sampling parameters throughout: `draws=500, tune=500, chains=2, cores=1`.
# > These are kept small for notebook execution time; in a production study you
# > would use more draws and verify that results are stable.
# >
# > **Nothing here is investment advice.** It is an educational walkthrough.
# >
# > **Worked-example companion:** `pymc-predictive` (the depth companion version of the
# > hierarchical volatility build with walk-forward calibration). This module is the
# > breadth version; see that repo for the full depth treatment.
#

# %%
# --- Setup -------------------------------------------------------------------
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az
import pytensor
import pytensor.tensor as pt
from scipy import stats
from statsmodels.tsa.stattools import adfuller

sys.path.append(str(Path.cwd().parent))
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()

ASSETS = Path.cwd().parent / "assets"
ASSETS.mkdir(exist_ok=True)
DATA = Path.cwd().parent / "data"

rng_global = np.random.default_rng(17)


def save(fig, name):
    fig.savefig(ASSETS / name)
    return fig


def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)


def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")


COLORS3 = [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"]]
ASSET_NAMES = ["BTC", "ETH", "SOL"]

# --- Data loader: fixture-first, live-fetch fallback -------------------------
_KLINES_COLS = ["open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades",
                "taker_base", "taker_quote", "ignore"]
_START = "2021-01-01"
_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def _fetch_klines(symbol: str, start: str = _START) -> pd.DataFrame:
    """Paginating Binance klines fetch (keyless). Writes fixture to data/."""
    import time, requests
    BINANCE = "https://api.binance.com"
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        r = requests.get(f"{BINANCE}/api/v3/klines",
                         params=dict(symbol=symbol, interval="1d",
                                     startTime=cursor, limit=1000),
                         timeout=15)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += batch
        cursor = batch[-1][6] + 1
        if len(batch) < 1000:
            break
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=_KLINES_COLS)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df.set_index("date")[["open", "high", "low", "close", "volume"]]


def _load_closes(symbols=_SYMBOLS, start=_START) -> pd.DataFrame:
    """Load closes from cached fixture, fetching and writing if absent."""
    series = {}
    for sym in symbols:
        fpath = DATA / f"{sym}_1d_{start}.parquet"
        if fpath.exists():
            df = pd.read_parquet(fpath)
        else:
            print(f"  Fetching {sym} from Binance (no fixture found)...")
            df = _fetch_klines(sym, start)
            df.to_parquet(fpath)
        series[sym.replace("USDT", "")] = df["close"]
    return pd.DataFrame(series).dropna()


print("Loading price data...")
px = _load_closes()
log_ret = np.log(px / px.shift(1)).dropna()
print(f"  Panel: {len(px)} daily closes, "
      f"{px.index[0].date()} to {px.index[-1].date()}")

# %% [markdown]
# ## 1. Bayes' theorem from first principles
#
# You test positive for a disease that affects 1 in 1,000 people. The test is 99% accurate: it returns positive 99% of the time when you have the disease, and only 1% of the time when you do not. How worried should you be?
#
# Most people say very worried. The correct answer is: roughly a 9% chance you actually have the disease.
#
# To see why, work through a 1,000-person cohort. Suppose you test everyone. On average 1 person has the disease and tests positive. The other 999 are healthy, but 1% of them -- about 10 people -- also test positive. So out of the roughly 11 positive results, only 1 is genuine. That is roughly a 9% posterior probability.
#
# Bayes' theorem does this arithmetic formally. Let D = you have the disease, T+ = you tested positive. We want P(D | T+):
#
# $$P(D \mid T+) = \frac{P(T+ \mid D)\,P(D)}{P(T+)}$$
#
# where $P(T+) = P(T+ \mid D)\,P(D) + P(T+ \mid \neg D)\,P(\neg D)$.
#
# With P(D) = 0.001, P(T+ | D) = 0.99, P(T+ | not-D) = 0.01:
#
# $$P(T+) = 0.99 \times 0.001 + 0.01 \times 0.999 = 0.01098$$
# $$P(D \mid T+) = \frac{0.99 \times 0.001}{0.01098} \approx 0.090$$
#
# The **prior** (the 1-in-1,000 base rate) dominates when the event is rare. The positive test shifts the probability up from 0.1% to 9%, a ninety-fold increase, but still far from certain.
#
# **The market parallel.** On financial data, the prior is your belief before seeing today's data (say, "crypto vol is typically between 40% and 120% annualised"). The likelihood is how probable the observed returns are under different parameter values. The posterior is your updated belief after combining the two. All the machinery below automates this update.
#

# %%
# --- Illustrative: the medical test in numbers --------------------------------
p_disease = 0.001
p_pos_given_disease = 0.99
p_pos_given_no_disease = 0.01

p_pos = p_pos_given_disease * p_disease + p_pos_given_no_disease * (1 - p_disease)
p_disease_given_pos = (p_pos_given_disease * p_disease) / p_pos

print("=== Medical-test example (illustrative, not real data) ===")
print(f"  Prior P(disease)        : {p_disease:.3f}  (1 in 1,000)")
print(f"  P(positive | disease)   : {p_pos_given_disease:.2f}")
print(f"  P(positive | no disease): {p_pos_given_no_disease:.2f}")
print(f"  P(positive overall)     : {p_pos:.5f}")
print(f"  Posterior P(disease | +): {p_disease_given_pos:.3f}  (roughly 9%)")
print()
print("Intuition: the rare prior dominates. The update is real but incomplete.")

# Vary the prior to show how it controls the posterior
priors = np.linspace(0.0001, 0.1, 300)
posteriors = (p_pos_given_disease * priors) / (
    p_pos_given_disease * priors + p_pos_given_no_disease * (1 - priors))

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(priors * 100, posteriors * 100, color=PALETTE["blue"], linewidth=2)
ax.axvline(p_disease * 100, color=PALETTE["grey"], linestyle="--",
           label=f"Our prior: {p_disease*100:.1f}%")
ax.axhline(p_disease_given_pos * 100, color=PALETTE["amber"], linestyle="--",
           label=f"Posterior: {p_disease_given_pos*100:.1f}%")
ax.set_xlabel("Prior probability of disease (%)")
ax.set_ylabel("Posterior after a positive test (%)")
ax.legend()
titled(ax, "How the prior shapes the posterior (Bayes' theorem, illustrative)",
       "Same test accuracy; only the prior changes. Rare events stay rare even after a positive signal.")
save(fig, "17_bayes_prior_posterior.png")
plt.show()

# %% [markdown]
# When the prior probability is low (left side of the chart), even a highly accurate positive test leaves the posterior well below 50%. As the prior rises, the posterior rises steeply. The lesson for modelling: the prior matters, especially when data are scarce. Encoding "volatility below 5% is implausible for crypto" is not subjective bias -- it is information, and Bayesian inference turns it into a regulariser.
#
# > **Key takeaway.** The posterior is a compromise between your prior beliefs and
# > the evidence in the data. With abundant data the posterior concentrates on the
# > data. With scarce or noisy data the prior pulls the estimate towards what you
# > already believed, which is exactly what you want from a regulariser.
#

# %% [markdown]
# ### Credible intervals vs confidence intervals -- the distinction that matters
#
# A 90% Bayesian credible interval and a 90% frequentist confidence interval sound alike but mean different things. Only one answers the question a practitioner actually asks.
#
# * A **90% Bayesian credible interval** means: given the data and the model, there is a 90% probability that the true parameter lies in this interval. This is the natural, intuitive interpretation most people already have in mind.
#
# * A **90% frequentist confidence interval** means: if you repeated the entire experiment many times and computed the interval each time, 90% of those intervals would contain the true parameter. The true parameter is fixed, not random, so the single interval you computed either does or does not contain it -- you cannot say with what probability.
#
# In every section below, "90% credible interval" means the Bayesian version: a probability statement about the parameter, conditional on our data and model. This is why Bayesian uncertainty intervals are often more directly useful for financial decisions than frequentist ones.
#
# > **Key takeaway.** Credible intervals are probability statements about parameters.
# > Confidence intervals are probability statements about the procedure. For practical
# > questions like "how likely is it that the half-life is below 10 days?", only
# > the Bayesian credible interval gives a direct answer.
#

# %% [markdown]
# ## 2. Priors and prior predictive checks
#
# Before fitting, sample from the prior alone and ask whether the implied outputs are plausible. If the model implies daily returns could be plus or minus 5,000% with non-negligible probability, the prior is wrong, and the sampler will waste draws in nonsense regions of parameter space.
#
# ### What is a prior?
#
# How do you encode the fact that crypto vol below 5% is essentially impossible, or that a probability must sit between 0 and 1, before seeing any data? The answer is the **prior**: a probability distribution over a parameter that formalises your beliefs before fitting. It can come from:
#
# - physical constraints (volatility must be positive; a probability must be in [0,1]),
# - domain knowledge (crypto daily vol is almost never below 20% annualised),
# - historical data from a related period (an "empirical prior").
#
# A **weakly informative prior** is deliberately broad, but not so broad that it places probability mass on physically impossible values. It is the default recommendation for most applied Bayesian work. It is not flat (a flat prior implies implausibly large values are as probable as small ones), but not so tight that it overrides the data.
#
# ### Synthetic illustration: two priors, same data, different posteriors
#

# %%
rng_s2 = np.random.default_rng(42)
n_obs = 30
true_mu = 0.02          # true daily mean log-return (illustrative)
true_sigma = 0.03       # true daily vol (illustrative)

# Synthetic "data": 30 daily log-returns drawn from N(0.02, 0.03)
y_syn = rng_s2.normal(true_mu, true_sigma, n_obs)
y_mean = y_syn.mean()
y_se = y_syn.std(ddof=1) / np.sqrt(n_obs)

# Prior 1: weakly informative -- N(0, 0.10) on the mean
# Prior 2: very flat -- N(0, 5.0) on the mean
# Posterior of mean: N(m_post, s_post)  (analytic conjugate update for known sigma)
def conjugate_normal_update(prior_mu, prior_sigma, data_mean, data_sigma, n):
    """Analytic posterior for a Normal mean with known variance."""
    tau_prior = 1 / prior_sigma**2
    tau_data  = n / data_sigma**2   # correct: n / sigma^2
    post_var  = 1 / (tau_prior + tau_data)
    post_mu   = post_var * (tau_prior * prior_mu + tau_data * data_mean)
    return post_mu, np.sqrt(post_var)

prior1_mu, prior1_sigma = 0.0, 0.10
prior2_mu, prior2_sigma = 0.0, 5.00
post1_mu, post1_sigma = conjugate_normal_update(prior1_mu, prior1_sigma,
                                                y_mean, y_syn.std(ddof=1),
                                                n_obs)
post2_mu, post2_sigma = conjugate_normal_update(prior2_mu, prior2_sigma,
                                                y_mean, y_syn.std(ddof=1),
                                                n_obs)

xs = np.linspace(-0.25, 0.25, 500)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

for ax, pm_mu, pm_sig, pp_mu, pp_sig, label in [
    (axes[0], prior1_mu, prior1_sigma, post1_mu, post1_sigma, "Weakly informative N(0,0.10)"),
    (axes[1], prior2_mu, prior2_sigma, post2_mu, post2_sigma, "Flat N(0,5.00)"),
]:
    ax.plot(xs, stats.norm.pdf(xs, pm_mu, pm_sig),
            color=PALETTE["grey"],  lw=2, label="Prior")
    ax.plot(xs, stats.norm.pdf(xs, pp_mu, pp_sig),
            color=PALETTE["blue"],  lw=2, label=f"Posterior\nN({pp_mu:.4f},{pp_sig:.4f})")
    ax.axvline(y_mean, color=PALETTE["amber"], ls="--", lw=1.5,
               label=f"Data mean: {y_mean:.4f}")
    ax.axvline(true_mu, color=PALETTE["teal"], ls=":", lw=1.5,
               label=f"True mean: {true_mu:.4f}")
    ax.set_xlabel("Daily log-return mean")
    ax.legend(fontsize=8.5)
    panel(ax, label)

gtitle(fig, "Prior vs posterior with n=30 (synthetic data, illustrative)")
save(fig, "17_prior_vs_posterior.png")
plt.show()

print(f"Data mean: {y_mean:.5f}  (true: {true_mu:.5f})")
print(f"Posterior 1 (weak prior): mu={post1_mu:.5f}, sigma={post1_sigma:.5f}")
print(f"Posterior 2 (flat prior): mu={post2_mu:.5f}, sigma={post2_sigma:.5f}")

# %% [markdown]
# The two posteriors have nearly identical widths; the difference is in their location. With only 30 observations and a prior_sigma of 0.10, the data (SE ~ 0.005) overwhelm both priors equally. The weakly informative prior (left panel) pulls the posterior mean very slightly towards zero, acting as a mild regulariser. The flat prior (right panel) concentrates almost entirely on the data mean, with negligible pull. With 10 observations or a noisier series, the weakly informative prior would show its width advantage more clearly, by preventing extreme posterior tails.
#
# > **Key takeaway.** A weakly informative prior is not a strong claim about the
# > truth. It is a statement that "implausibly extreme values are unlikely", which is
# > almost always justified and prevents the posterior from straying into nonsense.
#

# %% [markdown]
# ### Prior predictive check in PyMC
#
# A prior predictive check generates synthetic data by sampling from the prior and the likelihood *before* conditioning on observations. If the resulting distribution of the observable does not resemble possible real data, the model is misspecified -- no matter how clever the sampler is.
#

# %%
# Use the most recent 250 daily BTC log-returns for this section
btc_ret = log_ret["BTC"].iloc[-250:].values.copy()
T_btc = len(btc_ret)

# Simple location-scale model: r_t ~ StudentT(nu, mu, sigma)
# We will reuse this model class throughout, making it progressively more complex.
with pm.Model() as student_t_model:
    # Priors
    mu_ret   = pm.Normal("mu_ret",   mu=0.0, sigma=0.01)      # daily mean ~0
    log_sigma = pm.Normal("log_sigma", mu=-3.5, sigma=0.5)    # log(daily vol)
    sigma_ret = pm.Deterministic("sigma_ret", pm.math.exp(log_sigma))
    nu        = pm.Exponential("nu", lam=1.0 / 8.0) + 2.0    # dof > 2

    obs = pm.StudentT("obs", nu=nu, mu=mu_ret, sigma=sigma_ret,
                      observed=btc_ret)

# Sample from the prior predictive (before seeing any data)
with student_t_model:
    prior_pred = pm.sample_prior_predictive(draws=200, random_seed=17)

prior_sim = az.extract(prior_pred, group="prior_predictive",
                       var_names=["obs"]).values.ravel()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

bins = np.linspace(-0.25, 0.25, 80)
axes[0].hist(np.clip(prior_sim, -0.25, 0.25), bins=bins,
             density=True, color=PALETTE["grey"], alpha=0.6, label="Prior predictive")
axes[0].hist(np.clip(btc_ret, -0.25, 0.25), bins=bins,
             density=True, color=PALETTE["blue"], alpha=0.7, label="Actual BTC returns")
axes[0].set_xlabel("Daily log-return (clipped ±25%)")
axes[0].legend()
panel(axes[0], "Prior predictive vs actual BTC returns")

# Show the implied vol distribution from the prior
sigma_draws = np.exp(
    az.extract(prior_pred, group="prior",
               var_names=["log_sigma"]).values.ravel()
)
axes[1].hist(sigma_draws * np.sqrt(365) * 100, bins=60,
             color=PALETTE["teal"], alpha=0.8, density=True)
axes[1].axvline(btc_ret.std() * np.sqrt(365) * 100,
                color=PALETTE["amber"], lw=2, label="Empirical BTC vol")
axes[1].set_xlabel("Annualised vol implied by prior (%)")
axes[1].legend()
panel(axes[1], "Prior predictive: annualised vol distribution")

gtitle(fig, "Prior predictive check: are the priors sensible?")
save(fig, "17_prior_predictive_check.png")
plt.show()

# %% [markdown]
# **What to look for.** The prior predictive (grey) should be *wider* than the actual returns (blue). The prior is deliberately vague so the data can update it, but it should not put most of its mass outside the plausible range for crypto. The vol distribution on the right should peak somewhere in the 40--120% annualised range (a reasonable domain-knowledge range for BTC) rather than at 1% or 10,000%.
#
# If the grey distribution extends enormously beyond +/-50% with substantial mass, the prior is too flat and will slow sampling. Tighten the prior on `log_sigma`.
#
# > **Key takeaway.** Always run a prior predictive check before fitting. It costs
# > nothing (no data is used) and can save hours of debugging posterior pathologies.
#

# %% [markdown]
# ## 3. MCMC sampling with PyMC: HMC/NUTS and diagnostics
#
# A Metropolis random-walk sampler takes tiny random steps. **HMC (Hamiltonian Monte Carlo) instead uses gradient information to take long, purposeful trajectories through the posterior**, which means far fewer wasted draws on a correlated or high-dimensional target. **NUTS** (No-U-Turn Sampler, Hoffman and Gelman 2014) adds an automatic step-size tuner and trajectory-length selector on top of HMC. That makes it the standard workhorse for modern Bayesian modelling.
#
# ### The diagnostics that matter
#
# A run can look converged and still be wrong. Three numbers tell you whether it is.
#
# * **R-hat (potential scale reduction factor):** compares the variance within each Markov chain to the variance across chains. **R-hat < 1.01** means the chains have mixed well. Values above 1.05 are a warning; above 1.1 is a failure.
# * **Effective sample size (ESS):** the number of independent samples the chains are equivalent to (autocorrelation reduces this below the raw draw count). **ESS > 200 per chain** for bulk and tail estimates is a working threshold.
# * **Divergences:** a divergence signals that the sampler hit a region of very high curvature and had to abort a trajectory. **Zero divergences** is the goal. Any divergence count above zero means the posterior geometry is problematic, and results may be biased in hard-to-detect ways. Common fixes: reparameterise (non-centred form), raise `target_accept`, add regularising priors.
#

# %% [markdown]
# ### Concept chart: Metropolis random-walk vs NUTS on a correlated 2D posterior
#
# The diagnostic list above is abstract. A synthetic example shows *why* NUTS beats a naive sampler before we fit the real model. We draw a 2D correlated Normal posterior (correlation = 0.95) and sample it two ways: (a) a Metropolis random-walk with a fixed small step size, and (b) NUTS via PyMC. Plotting them side by side makes the contrast visible without any financial complexity.
#
# **What to look for:** the Metropolis chain (left) should show a slow, worm-like crawl -- many steps in the same region, long intervals of near-zero movement, and chains that take forever to explore the correlation axis. The NUTS chain (right) should jump freely across the whole posterior in far fewer steps.
#

# %%
# Synthetic 2D correlated posterior: compare Metropolis vs NUTS (illustrative)
rng_s3 = np.random.default_rng(303)

# True posterior: bivariate Normal, rho=0.95
cov_2d = np.array([[1.0, 0.95], [0.95, 1.0]])
mu_2d  = np.array([0.0, 0.0])

# Metropolis random-walk (hand-rolled, small step to show poor mixing)
def metropolis_2d(n_draws, step_size, rng, cov, mu):
    L = np.linalg.cholesky(cov)
    draws = np.zeros((n_draws, 2))
    x_curr = rng.multivariate_normal(mu, cov)
    for i in range(n_draws):
        x_prop = x_curr + step_size * rng.standard_normal(2)
        log_r = (stats.multivariate_normal.logpdf(x_prop, mu, cov)
                 - stats.multivariate_normal.logpdf(x_curr, mu, cov))
        if np.log(rng.uniform()) < log_r:
            x_curr = x_prop
        draws[i] = x_curr
    return draws

metro_draws = metropolis_2d(n_draws=1000, step_size=0.08,
                             rng=rng_s3, cov=cov_2d, mu=mu_2d)

# NUTS via PyMC on the same target
with pm.Model():
    xy = pm.MvNormal("xy", mu=mu_2d, cov=cov_2d, shape=2)
    idata_2d = pm.sample(draws=500, tune=500, chains=1, cores=1,
                         target_accept=0.90, progressbar=False, random_seed=303)

nuts_draws = idata_2d.posterior["xy"].values[0]  # (draws, 2)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")

# True posterior contours for reference
x_g = np.linspace(-3.5, 3.5, 200)
y_g = np.linspace(-3.5, 3.5, 200)
X_g, Y_g = np.meshgrid(x_g, y_g)
pos = np.dstack((X_g, Y_g))
Z_g = stats.multivariate_normal.pdf(pos, mu_2d, cov_2d)

for ax, draws, label in [
    (axes[0], metro_draws[:500], "Metropolis random-walk (step=0.08, n=500)"),
    (axes[1], nuts_draws,        "NUTS via PyMC (n=500 post-warmup)"),
]:
    ax.contour(X_g, Y_g, Z_g, levels=6, colors=PALETTE["grey"], linewidths=0.8, alpha=0.6)
    ax.plot(draws[:, 0], draws[:, 1], "o-", markersize=1.5, linewidth=0.4,
            color=PALETTE["blue"], alpha=0.5)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    panel(ax, label)

gtitle(fig, "MCMC mixing: Metropolis crawl vs NUTS leap (synthetic 2D correlated Normal)")
save(fig, "17_mcmc_mixing_comparison.png")
plt.show()

print("Metropolis: correlation of chain = "
      f"{np.corrcoef(metro_draws[1:, 0], metro_draws[:-1, 0])[0,1]:.3f} (lag-1 autocorr)")
print("NUTS:       correlation of chain = "
      f"{np.corrcoef(nuts_draws[1:, 0], nuts_draws[:-1, 0])[0,1]:.3f} (lag-1 autocorr)")
print("(Lower absolute value = better mixing and more independent samples)")

# %% [markdown]
# On this rho=0.95 target, NUTS achieves lag-1 autocorrelation of around 0.62, while Metropolis sits at 0.99. Metropolis barely moves; NUTS explores the full posterior. The lag-1 figure is not the whole story: the Metropolis chain traces a slow, correlated worm along the high-density ridge, so 1,000 draws give far fewer than 1,000 independent pieces of information. The NUTS chain jumps freely across the full extent of the posterior in far fewer steps. On lower-correlation targets NUTS routinely achieves autocorrelation close to zero. This translates directly into ESS: the Metropolis run might give an effective sample size of around 2 from 500 draws here, while NUTS delivers roughly 115 (the exact figures appear in the printed output above).
#

# %%
with student_t_model:
    idata_st = pm.sample(draws=500, tune=500, chains=2, cores=1,
                         target_accept=0.90, progressbar=True, random_seed=17)

# %%
summary_vars = ["mu_ret", "sigma_ret", "nu"]
diag = az.summary(idata_st, var_names=summary_vars, round_to=4)
print("Posterior summary -- Student-T location-scale model on BTC returns:\n")
print(diag.to_string())

n_div = int(idata_st.sample_stats["diverging"].sum())
print(f"\nDivergences : {n_div}")
rhat_vals = diag["r_hat"].dropna()
print(f"R-hat range : {rhat_vals.min():.4f} -- {rhat_vals.max():.4f}")
print(f"ESS bulk min: {diag['ess_bulk'].min():.0f}")
print(f"\nNote: 'nu' in the trace is the raw Exponential draw; actual dof = nu + 2.0")
print(f"      Posterior mean dof = {diag.loc['nu', 'mean'] + 2:.2f}")

# %% [markdown]
# In the committed output above, `mu_ret` R-hat = 1.0106 -- marginally above the 1.01 threshold (cell 16 also prints the PyMC convergence warning). The posterior is used in the remaining sections for illustration only; in production you would increase `draws`, use at least 4 chains, or reparameterise the Student-T model before drawing any inference.
#
# R-hat should be below 1.01, ESS bulk should be well above 200, and divergences should be zero. If any of these fail, do not interpret the posterior as reliable -- fix the sampler first.
#
# The `sigma_ret` posterior mean (in daily log-return units) times sqrt(365) gives the annualised vol estimate. The `nu` column in the summary is the raw Exponential draw; add 2 to get the actual degrees of freedom (the printed line above shows the posterior mean dof). Actual dof will typically be in the range 3--15 for crypto daily returns, confirming the fat-tail character the Student-T was chosen to capture.
#

# %%
# Manual trace plots: marginal density + chain trace per parameter
trace_vars = ["mu_ret", "log_sigma", "nu"]
fig, axes = plt.subplots(len(trace_vars), 2, figsize=(12, 9), layout="constrained")

for i, vname in enumerate(trace_vars):
    samples_flat = az.extract(idata_st, group="posterior",
                              var_names=[vname]).values.ravel()
    # Chain-level draws for trace
    n_chains = idata_st.posterior.dims["chain"]
    n_draws  = idata_st.posterior.dims["draw"]

    axes[i, 0].hist(samples_flat, bins=40, density=True,
                    color=PALETTE["blue"], alpha=0.75)
    panel(axes[i, 0], f"{vname}: marginal posterior")
    axes[i, 0].set_xlabel(vname)

    for c in range(n_chains):
        chain_draws = idata_st.posterior[vname].values[c]
        axes[i, 1].plot(chain_draws, alpha=0.7, linewidth=0.7,
                        color=COLORS3[c % len(COLORS3)])
    panel(axes[i, 1], f"{vname}: chain trace (mixing check)")
    axes[i, 1].set_xlabel("draw")

gtitle(fig, "Posterior distributions and chain traces -- Student-T model (BTC)")
save(fig, "17_trace_plots.png")
plt.show()

# %% [markdown]
# A well-mixed chain looks like a hairy caterpillar: both chains interleaved, with no systematic drift. The marginal posterior (left column) should be smooth and roughly bell-shaped -- no sharp kinks, no multimodality, no heavy skew towards extreme values. The chain trace (right column) should show no regions where one chain is stuck far from the other.
#
# > **Key takeaway.** Convergent R-hat, sufficient ESS, zero divergences, and the
# > visual hairy-caterpillar trace -- all four checks together, not any one alone.
#

# %% [markdown]
# ## 4. Robust modelling: why Student-T noise for financial returns
#
# Crypto daily log-returns have excess kurtosis (weight in the tails) well above 3, the Normal benchmark. A Normal likelihood assigns near-zero probability to events that happen several times a year. The Student-T generalises the Normal: as degrees of freedom nu approaches infinity it recovers the Normal; at nu = 3 to 5 it models the fat tails seen in practice. One extra parameter buys substantially better tail coverage and more honest uncertainty estimates.
#
# We compare the Normal and Student-T likelihoods first on synthetic data where we know the ground truth, then on real BTC returns.
#

# %% [markdown]
# ### What does nu actually mean? A visual guide
#
# The degrees-of-freedom parameter $\nu$ controls how heavy the tails are:
#
# * $\nu = 3$: extremely fat tails, variance barely finite; models severe crashes. Expect one-sided exceedances of 2 *scale* units roughly every 14 days, rather than the Normal's every 44 days at the same 2-scale-unit threshold. Note: for $t(3)$, 2 scale units corresponds to ~1.15 sigma. (Since $\operatorname{Var}[t(3)]=3$, we have $\sigma_{t(3)}=\sqrt{3}$, so 2 scale units $= 2/\sqrt{3}\approx 1.15\,\sigma$.) For the Normal, 2 scale units equals 2 sigma. So this is *not* a like-for-like 2-sigma comparison; it compares equal scale-unit thresholds.
# * $\nu = 5$: the conventional "fat but manageable" benchmark used in many financial risk models. Gives a 5-day VaR roughly 30% wider than Normal.
# * $\nu = 10$: moderately fat tails; BTC-like regimes after major stress events subside.
# * $\nu \to \infty$: recovers the Normal distribution exactly.
#
# The chart below overlays the Student-T density for $\nu \in \{3, 5, 10, \infty\}$ on the actual BTC return histogram, making the choice of $\nu$ concrete.
#

# %%
# Chart: Student-T density for nu=3,5,10,Normal vs BTC return histogram
xs_nu = np.linspace(-0.15, 0.15, 600)
btc_std = log_ret["BTC"].iloc[-250:].std()   # approximate scale for display

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.hist(np.clip(log_ret["BTC"].iloc[-250:].values, -0.15, 0.15),
        bins=60, density=True, color=PALETTE["grey"], alpha=0.45,
        label="Actual BTC daily log-returns")
nu_configs = [
    (3,   PALETTE["red"],   "nu=3  (extreme tails, barely finite variance)"),
    (5,   PALETTE["amber"], "nu=5  (standard fat-tail benchmark)"),
    (10,  PALETTE["teal"],  "nu=10 (moderately fat)"),
    (500, PALETTE["blue"],  "nu=inf (Normal)"),
]
for nu_v, col, lbl in nu_configs:
    scale_v = btc_std * np.sqrt((nu_v - 2) / nu_v) if nu_v < 500 else btc_std
    ax.plot(xs_nu, stats.t.pdf(xs_nu, df=nu_v, loc=0, scale=scale_v),
            color=col, lw=2, label=lbl)
ax.set_xlabel("Daily log-return")
ax.legend(fontsize=9)
titled(ax, "Student-T degrees of freedom: what nu controls (BTC returns, illustrative)",
       "Lower nu = heavier tails. nu=3 assigns far more weight to rare large moves than Normal.")
save(fig, "17_student_t_nu_comparison.png")
plt.show()

# %% [markdown]
# **What to look for.** The BTC return histogram will have a taller, sharper central peak and heavier tails than any of the theoretical curves; this is excess kurtosis in action. The nu=3 and nu=5 curves should match the tails of the BTC histogram far better than the Normal (nu=inf) curve. When the Bayesian model later estimates nu for BTC, the posterior will concentrate in the range that best explains this tail mass.
#

# %%
rng_s4 = np.random.default_rng(99)
n_fat = 200
true_dof = 4.0
fat_data = rng_s4.standard_t(df=true_dof, size=n_fat) * 0.025  # synthetic fat-tail returns

fig, ax = plt.subplots(figsize=(9, 4))
xs_fat = np.linspace(-0.20, 0.20, 500)
ax.hist(fat_data, bins=50, density=True, color=PALETTE["grey"], alpha=0.5,
        label=f"Synthetic t-distributed data (nu={true_dof})")
ax.plot(xs_fat, stats.norm.pdf(xs_fat, fat_data.mean(), fat_data.std()),
        color=PALETTE["red"], lw=2, label="Normal fit")
ax.plot(xs_fat, stats.t.pdf(xs_fat, df=true_dof, loc=fat_data.mean(),
                             scale=fat_data.std() * np.sqrt((true_dof-2)/true_dof)),
        color=PALETTE["teal"], lw=2, label=f"Student-T fit (nu={true_dof})")
ax.set_xlabel("Synthetic daily return")
ax.legend()
titled(ax, "Normal vs Student-T on fat-tailed data (synthetic, illustrative)",
       "Normal underestimates the tails; Student-T matches them.")
save(fig, "17_fat_tails_model_comparison.png")
plt.show()

# %%
# Quantify the difference: log-likelihood on held-out tail observations
tail_mask = np.abs(fat_data - fat_data.mean()) > 2.5 * fat_data.std()
n_tail = tail_mask.sum()

ll_normal = stats.norm.logpdf(fat_data[tail_mask], fat_data.mean(), fat_data.std()).sum()
scale_t = fat_data.std() * np.sqrt((true_dof-2)/true_dof)
ll_student = stats.t.logpdf(fat_data[tail_mask], df=true_dof,
                             loc=fat_data.mean(), scale=scale_t).sum()

print(f"Tail observations (>2.5 sigma from mean): {n_tail} of {n_fat}")
print(f"Log-likelihood on tail observations:")
print(f"  Normal   : {ll_normal:.2f}")
print(f"  Student-T: {ll_student:.2f}  (higher is better)")
print(f"  Difference per tail obs: {(ll_student - ll_normal)/n_tail:.3f} nats")

# %%
# Empirical excess kurtosis for our three assets
print("\nEmpirical kurtosis of daily log-returns (Normal benchmark = 3.0):")
for asset in ASSET_NAMES:
    k = log_ret[asset].kurtosis()  # pandas returns excess kurtosis
    print(f"  {asset}: excess kurtosis = {k:.2f}  (total = {k+3:.2f})")
print("\nAll three are substantially leptokurtic -- Student-T is appropriate.")

# %% [markdown]
# > **Key takeaway.** Financial returns have fat tails. A Normal likelihood assigns
# > near-zero probability to events that happen several times a year. Student-T is
# > the minimal robust upgrade: one extra parameter (degrees of freedom) buys
# > substantially better tail coverage and more honest uncertainty estimates.
#

# %% [markdown]
# ## 5. Hierarchical models and partial pooling
#
# Consider estimating the average exam score for each class in a school, where some classes are small (five students) and some are large (thirty students). Three approaches:
#
# * **No pooling:** estimate each class independently. Small classes get noisy, unreliable estimates dominated by whoever happened to sit the exam that day.
# * **Complete pooling:** treat all classes as one school-wide average. This misses real differences between classes.
# * **Partial pooling:** classes share a common hyperprior ("what do class means look like at this school?"). Small classes borrow strength from the pool; large classes stand mostly on their own. This is the theoretically optimal estimator, and the one Bayesian hierarchical models implement.
#
# In our setting, BTC, ETH and SOL each have a daily volatility time series. They share a common crypto market cycle (the hyperprior), but SOL genuinely has higher vol than BTC. Partial pooling lets the data reveal the difference while sharing structural information about "what crypto vol looks like in general".
#
# ### The model
#
# For each asset $a$ on day $t$:
# $$r_{a,t} \sim \text{StudentT}(\nu_a,\; 0,\; \exp(h_{a,t}))$$
# where the latent log-volatility follows a non-centred AR(1):
# $$h_{a,0} = \mu_a, \quad h_{a,t} = \mu_a + \rho_a(h_{a,t-1} - \mu_a) + \sigma_h z_{a,t}, \quad z_{a,t} \sim \mathcal{N}(0,1)$$
# Hierarchical structure: $\mu_a \sim \mathcal{N}(\mu_\text{global}, \sigma_\mu)$,
# so the three assets share information about the typical crypto log-vol level.
#

# %% [markdown]
# **What each symbol means:**
#
# * $h_{a,t}$ -- the **log-volatility** of asset $a$ on day $t$; $\exp(h_{a,t})$ is the instantaneous daily vol. Working in log space keeps vol positive by construction, with no constraint needed.
# * $\rho_a$ -- the **AR(1) persistence** for asset $a$: how fast log-vol mean-reverts. $\rho_a$ close to 1 means vol is very sticky (a high-vol day is almost always followed by another). $\rho_a$ close to 0 means vol is essentially iid noise.
# * $\sigma_h$ -- the **vol-of-vol** (innovation size): how much log-vol can jump from one day to the next. A larger $\sigma_h$ means more erratic volatility paths.
# * $z_{a,t}$ -- the **standardised innovation** (drawn iid $\mathcal{N}(0,1)$): the source of randomness that drives vol up or down each day.
# * $\mu_\text{global}$ -- the **grand mean** of log-vol across all assets; the hyperprior location that pools information about "typical crypto vol level".
# * $\sigma_\mu$ -- the **heterogeneity** of log-vol means across assets: how differently BTC, ETH, and SOL are allowed to behave relative to the grand mean.
#

# %% [markdown]
# **Non-centred parameterisation.** We write $\mu_a = \mu_\text{global} + \sigma_\mu \cdot \delta_a$ where $\delta_a \sim \mathcal{N}(0,1)$. This separates the scale ($\sigma_\mu$) from the offset ($\delta_a$). That helps the sampler navigate the funnel geometry that arises in hierarchical models, and dramatically reduces divergences.
#
# **`pytensor.scan` for AR(1).** A Python for-loop over time steps builds a huge computation graph at model-definition time. `pytensor.scan` compiles the recurrence into a single efficient C loop; for a 400-step time series this is the correct tool.
#

# %%
# Use 300 days for the main modelling (keeps sampling time manageable)
WINDOW = 300
ret_model = log_ret[ASSET_NAMES].iloc[-WINDOW:].copy()
returns_np = ret_model.values   # shape (T, 3)
T, N_A = returns_np.shape
print(f"Modelling window: {T} days, "
      f"{ret_model.index[0].date()} to {ret_model.index[-1].date()}")

# %%
def build_hierarchical_model(obs: np.ndarray) -> pm.Model:
    """Hierarchical AR(1) log-vol model with partial pooling across assets.
    Uses pytensor.scan for the AR(1) recurrence (efficient C-loop compilation).
    obs: shape (T, N_ASSETS)."""
    T_m, N = obs.shape
    with pm.Model() as model:
        # --- Global hyperpriors ---
        mu_h_global = pm.Normal("mu_h_global", mu=-3.2, sigma=0.5)
        sigma_mu_h  = pm.HalfNormal("sigma_mu_h", sigma=0.3)
        sigma_h     = pm.HalfNormal("sigma_h", sigma=0.2)

        # --- Asset-level log-vol means (non-centred) ---
        delta = pm.Normal("delta", mu=0.0, sigma=1.0, shape=N)
        mu_h  = pm.Deterministic("mu_h", mu_h_global + sigma_mu_h * delta)

        # --- AR(1) persistence (per asset) and degrees of freedom ---
        rho_raw = pm.Beta("rho_raw", alpha=9, beta=1, shape=N)
        nu      = pm.Exponential("nu", lam=1.0 / 8.0) + 2.0

        # --- Standardised AR innovations (non-centred): shape (T, N) ---
        z = pm.Normal("z", mu=0.0, sigma=1.0, shape=(T_m, N))

        # --- AR(1) via pytensor.scan ---
        def ar1_step(z_t, h_prev, mu_, rho_, sig_h_):
            return mu_ + rho_ * (h_prev - mu_) + sig_h_ * z_t

        h_seq, _ = pytensor.scan(
            fn=ar1_step,
            sequences=[z[1:]],
            outputs_info=[mu_h],        # h_0 = mu_h (stationary initialisation)
            non_sequences=[mu_h, rho_raw, sigma_h],
        )
        h = pm.Deterministic(
            "h", pt.concatenate([mu_h[None, :], h_seq], axis=0)
        )  # shape (T, N)

        sigma_t = pm.math.exp(h)

        _ = pm.StudentT("obs", nu=nu, mu=0.0, sigma=sigma_t, observed=obs)
    return model


hier_model = build_hierarchical_model(returns_np)

# Prior predictive
with hier_model:
    prior_h = pm.sample_prior_predictive(draws=100, random_seed=17)

# %%
prior_obs_h = az.extract(prior_h, group="prior_predictive",
                         var_names=["obs"]).values  # (T, N, draws)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
bins_h = np.linspace(-0.30, 0.30, 70)

for i, (asset, color) in enumerate(zip(ASSET_NAMES, COLORS3)):
    r_real  = returns_np[:, i]
    r_prior = prior_obs_h[:, i, :].ravel()
    axes[i].hist(np.clip(r_prior, -0.30, 0.30), bins=bins_h,
                 density=True, color=PALETTE["grey"], alpha=0.5,
                 label="Prior predictive")
    axes[i].hist(np.clip(r_real, -0.30, 0.30), bins=bins_h,
                 density=True, color=color, alpha=0.7, label="Actual returns")
    panel(axes[i], f"{asset}")
    axes[i].set_xlabel("daily log-return (clipped)")
    axes[i].legend(fontsize=8)

gtitle(fig, "Hierarchical model: prior predictive check across three assets")
save(fig, "17_hier_prior_predictive.png")
plt.show()

# %% [markdown]
# **What to look for.** The prior predictive (grey) should be wider than the actual returns (coloured) for all three assets, and the actual returns should sit comfortably within the prior predictive envelope. If the prior predictive is too narrow (actual returns spill outside it), the priors are over-constraining and should be relaxed.
#

# %%
with hier_model:
    idata_h = pm.sample(draws=500, tune=500, chains=2, cores=1,
                        target_accept=0.90, progressbar=True, random_seed=17)

# %%
h_diag_vars = ["mu_h_global", "sigma_mu_h", "rho_raw", "sigma_h", "nu"]
diag_h = az.summary(idata_h, var_names=h_diag_vars, round_to=4)
print("Posterior summary -- hierarchical model:\n")
print(diag_h.to_string())

n_div_h = int(idata_h.sample_stats["diverging"].sum())
rhat_h = diag_h["r_hat"].dropna()
print(f"\nDivergences : {n_div_h}")
print(f"R-hat range : {rhat_h.min():.4f} -- {rhat_h.max():.4f}")
print(f"ESS bulk min: {diag_h['ess_bulk'].min():.0f}")

# %%
# Partial pooling visualisation: per-asset posterior vs no-pooling estimate
mu_h_post = az.extract(idata_h, group="posterior",
                       var_names=["mu_h"]).values   # (N_assets, draws*chains)
mu_global_post = az.extract(idata_h, group="posterior",
                            var_names=["mu_h_global"]).values.ravel()

fig, axes = plt.subplots(1, N_A, figsize=(13, 4.5), layout="constrained")

for i, (ax, asset, color) in enumerate(zip(axes, ASSET_NAMES, COLORS3)):
    post_samples = mu_h_post[i]
    no_pool = np.log(np.abs(returns_np[:, i])).mean()  # naive no-pooling estimate
    grand_mean = mu_global_post.mean()

    bins_m = np.linspace(-4.5, -2.0, 50)
    ax.hist(post_samples, bins=bins_m, density=True, color=color,
            alpha=0.75, label=f"Pooled posterior\n(mean={post_samples.mean():.3f})")
    ax.axvline(no_pool, color=PALETTE["red"], lw=2, ls="--",
               label=f"No pooling: {no_pool:.3f}")
    ax.axvline(grand_mean, color=PALETTE["grey"], lw=1.5, ls=":",
               label=f"Grand mean: {grand_mean:.3f}")
    panel(ax, f"{asset}: log-vol mean")
    ax.set_xlabel("log-vol mean (h units)")
    ax.legend(fontsize=8)

gtitle(fig, "Partial pooling: per-asset log-vol mean posterior vs no-pooling estimate")
save(fig, "17_partial_pooling.png")
plt.show()

# %% [markdown]
# SOL's posterior shifts right relative to BTC; that is the most informative observation from this chart. The no-pooling estimate (red dashed line) sits at the raw average of the log-vol series for that asset. The pooled posterior (coloured histogram) is pulled slightly towards the grand mean (grey dotted line), more so for assets with fewer or noisier observations.
#
# > **Key takeaway.** Partial pooling shrinks per-group estimates towards the group
# > mean. The amount of shrinkage is data-driven: groups with sparse data shrink more,
# > groups with abundant data shrink less. This is optimal Bayes, not an assumption.
#

# %%
# Posterior latent vol paths for each asset
h_post_mean = idata_h.posterior["h"].mean(dim=("chain", "draw")).values  # (T, N)
h_post_lo   = np.percentile(idata_h.posterior["h"].values.reshape(-1, T, N_A), 5, axis=0)
h_post_hi   = np.percentile(idata_h.posterior["h"].values.reshape(-1, T, N_A), 95, axis=0)

fig, axes = plt.subplots(N_A, 1, figsize=(12, 9), sharex=True, layout="constrained")
dates = ret_model.index

# Mark known high-vol events within any plausible 300-day window post-2021
# These are added only when the event falls within the data window
_EVENTS = {
    "Terra/LUNA collapse\n(May 2022)":    pd.Timestamp("2022-05-12", tz="UTC"),
    "FTX bankruptcy\n(Nov 2022)":         pd.Timestamp("2022-11-11", tz="UTC"),
    "BTC ETF approval\n(Jan 2024)":       pd.Timestamp("2024-01-11", tz="UTC"),
}

for i, (ax, asset, color) in enumerate(zip(axes, ASSET_NAMES, COLORS3)):
    ann_vol = np.exp(h_post_mean[:, i]) * np.sqrt(365) * 100
    ann_lo  = np.exp(h_post_lo[:, i])  * np.sqrt(365) * 100
    ann_hi  = np.exp(h_post_hi[:, i])  * np.sqrt(365) * 100
    ax.plot(dates, ann_vol, color=color, lw=1.5, label=f"{asset} posterior mean vol")
    ax.fill_between(dates, ann_lo, ann_hi, color=color, alpha=0.25, label="5--95% CI")
    ax.set_ylabel("Annualised vol (%)")
    ax.legend(fontsize=9, loc="upper right")
    panel(ax, asset)

    # Annotate known events that fall inside the data window
    for evt_label, evt_date in _EVENTS.items():
        if dates[0] <= evt_date <= dates[-1]:
            ax.axvline(evt_date, color=PALETTE["red"], lw=1.2, ls="--", alpha=0.7)
            if i == 0:   # label only on the top panel to avoid clutter
                ax.text(evt_date, ax.get_ylim()[1] * 0.92, evt_label,
                        fontsize=7.5, color=PALETTE["red"], ha="center", va="top",
                        rotation=0, style="italic")

gtitle(fig, "Latent annualised volatility paths with 90% credible intervals")
save(fig, "17_latent_vol_paths.png")
plt.show()

# %% [markdown]
# **What to look for.** The credible intervals (shaded bands) should be wider when data are more dispersed or when the AR(1) has higher uncertainty, and narrower during calmer periods with consistent behaviour. The three paths will share common surges (the common crypto market factor) but keep distinct levels, reflecting the partial pooling structure.
#
# If the modelling window covers May 2022, you should see a sharp vol spike coinciding with the Terra/LUNA collapse (which wiped out roughly $40 billion in market capitalisation in a week). The FTX bankruptcy in November 2022 produced a similarly acute spike, confirming the model captures systemic crypto stress rather than idiosyncratic noise.
#
# The January 2024 BTC spot ETF approval, by contrast, was associated with a vol surge on the upside -- a reminder that vol is symmetric about direction.
#
# > **Key takeaway.** The latent volatility path with credible intervals is the
# > Bayesian upgrade over a point estimate: you know not just "what vol is" but
# > "how sure we are". During turbulent periods the intervals widen honestly.
# > Validating that the model spikes at known events (LUNA, FTX, ETF) is a
# > qualitative posterior predictive check: if the model were capturing noise
# > rather than signal, the spikes would be randomly timed.
#

# %% [markdown]
# ## 6. Variational inference (ADVI): the fast approximation
#
# ADVI approximates the posterior as a multivariate Normal and optimises it rather than sampling. It is 10--100x faster than NUTS, but it systematically underestimates posterior width and misses correlations. Use it for rapid model development; confirm conclusions with NUTS.
#
# More precisely, ADVI fits a variational distribution (typically a product of Normals) to minimise the KL divergence from the true posterior. Two systematic biases result:
#
# - **Underestimates posterior variance** (the fitted Normal is usually too narrow).
# - **Misses non-Gaussian features** (correlations, skew, multimodality).
#
# Rule of thumb: use ADVI for rapid iteration during model development, then confirm conclusions with NUTS before publishing.
#

# %%
with hier_model:
    approx = pm.fit(n=15000, method="advi", progressbar=True, random_seed=17)
    idata_vi = approx.sample(1000)

# %% [markdown]
# ### ELBO convergence: did the optimisation converge?
#
# ADVI minimises the KL divergence between the variational distribution and the true posterior by maximising the **ELBO** (evidence lower bound). The ELBO is to ADVI what R-hat and ESS are to MCMC: the primary diagnostic for whether the fit is trustworthy. If the ELBO is still rising at the end of the optimisation, more iterations are needed. A flat plateau means convergence.
#

# %%
# Plot the ELBO loss curve (negative ELBO, so decreasing = improving fit)
# approx.hist is a 1D numpy array of per-iteration loss values (negative ELBO)
elbo_hist = approx.hist   # stored by PyMC during pm.fit

fig, ax = plt.subplots(figsize=(10, 4))
# Smooth with a 200-step rolling average for readability
smooth_window = 200
elbo_smooth = pd.Series(elbo_hist).rolling(smooth_window, min_periods=1).mean()
ax.plot(np.arange(len(elbo_hist)), elbo_hist, color=PALETTE["grey"],
        alpha=0.3, linewidth=0.5, label="Raw ELBO loss (negative)")
ax.plot(np.arange(len(elbo_smooth)), elbo_smooth, color=PALETTE["blue"],
        linewidth=2, label=f"{smooth_window}-step rolling mean")
ax.set_xlabel("ADVI iteration")
ax.set_ylabel("Negative ELBO (lower = better variational fit)")
ax.legend()
titled(ax, "ADVI ELBO convergence curve",
       "A plateau at the right indicates convergence. Still falling at the end = more iterations needed.")
save(fig, "17_advi_elbo_convergence.png")
plt.show()

print(f"Final 500-iteration mean ELBO loss: {np.mean(elbo_hist[-500:]):.1f}")
print(f"Change from iteration 12500 to 15000: "
      f"{np.mean(elbo_hist[-500:]) - np.mean(elbo_hist[-2500:-2000]):.1f}  "
      f"(near zero = converged)")

# %% [markdown]
# **What to look for.** The raw ELBO loss (grey) is noisy; the rolling mean (blue) should show a clear downward trend that flattens out in the final few thousand iterations. If the curve is still declining steeply at 15,000 iterations, re-run with `n=30000`. A flat plateau is the sign that the variational approximation has settled and more iterations are not improving it.
#

# %%
# Pull mu_h_global from NUTS and ADVI and compare
nuts_samples = az.extract(idata_h,  group="posterior",
                          var_names=["mu_h_global"]).values.ravel()
vi_samples   = az.extract(idata_vi, group="posterior",
                          var_names=["mu_h_global"]).values.ravel()

fig, ax = plt.subplots(figsize=(9, 4))
xs_v = np.linspace(-4.0, -2.5, 300)
ax.hist(nuts_samples, bins=50, density=True, color=PALETTE["blue"],
        alpha=0.65, label=f"NUTS  (std={nuts_samples.std():.4f})")
ax.hist(vi_samples,   bins=50, density=True, color=PALETTE["amber"],
        alpha=0.65, label=f"ADVI  (std={vi_samples.std():.4f})")
ax.set_xlabel("mu_h_global (global log-vol mean)")
ax.legend()
titled(ax, "NUTS vs ADVI: posterior for mu_h_global",
       "ADVI is faster but typically underestimates posterior width.")
save(fig, "17_advi_vs_nuts.png")
plt.show()

print("Posterior comparison: mu_h_global")
print(f"  NUTS: mean={nuts_samples.mean():.4f}, std={nuts_samples.std():.4f}")
print(f"  ADVI: mean={vi_samples.mean():.4f}, std={vi_samples.std():.4f}")
ratio = vi_samples.std() / nuts_samples.std()
print(f"  ADVI std / NUTS std: {ratio:.3f}  "
      f"({'narrower' if ratio < 1 else 'wider'} than NUTS)")

# %% [markdown]
# **What to look for.** The ADVI distribution (amber) should be centred near the NUTS distribution (blue), but typically narrower (smaller standard deviation). This is the variance-underestimation bias of mean-field VI. If ADVI is substantially off-centre as well as narrower, the mean-field approximation is a poor fit to the true posterior, and the NUTS results should be trusted over ADVI.
#
# > **Key takeaway.** ADVI is the "fast sketch" mode of Bayesian inference: 10--100x
# > faster than NUTS but systematically overconfident (narrower posteriors). Use it
# > to explore model structure quickly, then confirm with NUTS.
#

# %% [markdown]
# ## 7. Posterior predictive checks
#
# A well-calibrated model that says 10% chance of rain should be right roughly 10% of the time, not 50%. Posterior predictive checks apply the same logic to the fitted Bayesian model: draw simulated data from the fitted model, then ask whether it looks like the real data. If the model consistently generates data too tame (missing the tails) or too wild (far outside the actual range), the model is misspecified -- even if the sampler converged perfectly.
#
# We check three properties: the histogram shape, the tail quantiles, and the autocorrelation of squared returns (a measure of volatility clustering).
#

# %%
with hier_model:
    post_pred = pm.sample_posterior_predictive(idata_h, random_seed=17)

pp_obs = az.extract(post_pred, group="posterior_predictive",
                    var_names=["obs"]).values   # (T, N, n_samples)

fig, axes = plt.subplots(2, 3, figsize=(14, 9), layout="constrained")

for i, (asset, color) in enumerate(zip(ASSET_NAMES, COLORS3)):
    r_real = returns_np[:, i]
    r_sim  = pp_obs[:, i, :].ravel()

    # Row 0: histogram overlay
    bins_pp = np.linspace(-0.20, 0.20, 60)
    axes[0, i].hist(np.clip(r_sim, -0.20, 0.20), bins=bins_pp,
                    density=True, color=PALETTE["grey"], alpha=0.5,
                    label="Post. predictive")
    axes[0, i].hist(np.clip(r_real, -0.20, 0.20), bins=bins_pp,
                    density=True, color=color, alpha=0.7, label="Actual")
    axes[0, i].set_xlabel("daily log-return")
    axes[0, i].legend(fontsize=8)
    panel(axes[0, i], f"{asset}: distribution")

    # Row 1: QQ-plot of tails (5th and 95th percentiles, rolling 20-day windows)
    n_w = 20
    actual_q05 = pd.Series(r_real).rolling(n_w).quantile(0.05).dropna().values
    sim_q05_all = np.percentile(pp_obs[:, i, :], 5, axis=0)  # (n_samples,)
    # Just compare distributions of these rolling quantiles
    axes[1, i].scatter(np.sort(actual_q05),
                       np.sort(np.random.choice(sim_q05_all, len(actual_q05),
                                                replace=False)),
                       s=8, alpha=0.6, color=color)
    lo = min(actual_q05.min(), np.sort(sim_q05_all)[:len(actual_q05)].min())
    hi = max(actual_q05.max(), np.sort(sim_q05_all)[:len(actual_q05)].max())
    axes[1, i].plot([lo, hi], [lo, hi], color=PALETTE["grey"], lw=1.5, ls="--")
    axes[1, i].set_xlabel("actual rolling 5th pct")
    axes[1, i].set_ylabel("simulated rolling 5th pct")
    panel(axes[1, i], f"{asset}: tail QQ (5th pct)")

gtitle(fig, "Posterior predictive check: distribution and tail quantiles")
save(fig, "17_posterior_predictive_check.png")
plt.show()

# %% [markdown]
# Check whether the posterior predictive (grey) and the actual returns (coloured) overlap well at the centre and the tails. The histogram panels (row 0) show the distribution shape: a gap in the tails means the model is underestimating extreme events (too few fat-tail draws); a gap at the centre means the model is over-dispersed.
#
# In the QQ plots (row 1): points close to the 45-degree line mean the simulated extreme quantiles match the actual ones. Systematic deviation below the line means the model generates less extreme tails than reality; above the line means it generates more extreme tails.
#

# %% [markdown]
# ### PPC check 3: ACF of squared returns -- does the model capture volatility clustering?
#
# **Why squared returns?** Raw log-returns $r_t$ are nearly uncorrelated (you cannot predict tomorrow's direction from today's). But $r_t^2$, the proxy for realised variance, is *strongly* correlated: a day with a 5% move is typically followed by another large-move day. This is **volatility clustering** (Mandelbrot 1963; Fama 1965), one of the most robust stylised facts in all of financial economics.
#
# If the AR(1) log-vol model captures this clustering, simulated $r_{sim}^2$ should have ACF at lags 1--10 similar to the ACF of actual $r_{actual}^2$. If the model misses it, simulated $r_{sim}^2$ will look like white noise. This check is therefore the most demanding test of model adequacy for a stochastic-vol specification.
#
# > **A note on the ARCH/GARCH comparison.** The AR(1) log-vol model is a continuous
# > Bayesian stochastic volatility (SV) model. GARCH models the conditional variance
# > directly as a function of past squared innovations. In theory, both can capture
# > volatility clustering; in practice:
# > * GARCH tends to be faster to estimate and gives a better point estimate of
# >   conditional variance in stable regimes.
# > * Bayesian SV provides a full posterior over the volatility path, propagates
# >   uncertainty honestly, and handles structural breaks more gracefully because
# >   the AR(1) persistence can be estimated with uncertainty.
# >
# > The ACF-of-$r^2$ PPC here lets you judge whether the Bayesian SV model's
# > clustering capability matches the data -- if it does not, a heavier-tailed or
# > richer vol process may be warranted.
#

# %%
from statsmodels.tsa.stattools import acf as sm_acf

MAX_LAG_ACF = 15
N_SIM_FOR_ACF = 50   # use 50 posterior draws to keep compute tractable

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")

for i, (asset, color) in enumerate(zip(ASSET_NAMES, COLORS3)):
    r_real = returns_np[:, i]
    r2_real = r_real ** 2

    # ACF of actual r^2
    acf_real = sm_acf(r2_real, nlags=MAX_LAG_ACF, fft=True, alpha=None)

    # ACF of simulated r^2 -- draw N_SIM_FOR_ACF posterior predictive paths
    n_total_draws = pp_obs.shape[2]
    draw_idx = np.random.default_rng(17 + i).choice(n_total_draws,
                                                      size=N_SIM_FOR_ACF,
                                                      replace=False)
    acf_sims = []
    for d in draw_idx:
        r_sim_d = pp_obs[:, i, d]
        acf_sims.append(sm_acf(r_sim_d ** 2, nlags=MAX_LAG_ACF, fft=True, alpha=None))
    acf_sims = np.array(acf_sims)   # (N_SIM_FOR_ACF, MAX_LAG_ACF+1)

    lags = np.arange(1, MAX_LAG_ACF + 1)
    # Simulated envelope: median and 90% band
    acf_sim_med = np.median(acf_sims[:, 1:], axis=0)
    acf_sim_lo  = np.percentile(acf_sims[:, 1:], 5, axis=0)
    acf_sim_hi  = np.percentile(acf_sims[:, 1:], 95, axis=0)

    axes[i].bar(lags, acf_real[1:], color=color, alpha=0.7,
                label="Actual ACF of $r^2$", width=0.35, align="center")
    axes[i].plot(lags, acf_sim_med, color=PALETTE["grey"], lw=2,
                 marker="o", ms=4, label="Simulated median")
    axes[i].fill_between(lags, acf_sim_lo, acf_sim_hi,
                          color=PALETTE["grey"], alpha=0.3, label="Simulated 90% band")
    # Bartlett 95% CI for reference (white noise band)
    ci_bound = 1.96 / np.sqrt(T)
    axes[i].axhline(ci_bound,  color=PALETTE["amber"], lw=1, ls="--", alpha=0.7)
    axes[i].axhline(-ci_bound, color=PALETTE["amber"], lw=1, ls="--", alpha=0.7)
    axes[i].set_xlabel("Lag (days)")
    axes[i].set_ylabel("ACF of $r^2$")
    axes[i].legend(fontsize=7.5)
    panel(axes[i], f"{asset}: ACF of squared returns")

gtitle(fig, "PPC: ACF of r^2 -- does the model reproduce volatility clustering?")
save(fig, "17_ppc_acf_squared_returns.png")
plt.show()

# %% [markdown]
# The coloured bars (actual ACF of $r^2$) should ideally fall inside the grey simulated envelope. If the actual ACF bars extend well above the envelope, the model is generating too little volatility clustering -- the AR(1) log-vol innovations are too close to iid. If the bars sit within or below the envelope, the model captures the clustering structure adequately.
#
# The amber dashed lines mark the Bartlett 95% white-noise confidence band: any actual ACF bar above these lines represents statistically significant clustering. Crypto assets almost always show significant ACF of $r^2$ at lags 1--5, the signature of ARCH effects in their most basic form. A good stochastic-vol model should replicate these significant lags in its simulated output. A model that passes the histogram and QQ checks but fails the ACF-of-$r^2$ check is reproducing the marginal distribution of returns but not their temporal dependence structure -- which matters enormously for path-dependent strategies like delta hedging and VaR at multi-day horizons.
#
# > **Key takeaway.** A converged sampler does not mean a well-specified model.
# > Always run posterior predictive checks to confirm that the data-generating
# > process implied by the model resembles the real data. If it does not, refine
# > the model -- not the sampler.
#

# %% [markdown]
# ## 8. Model comparison: WAIC and LOO-CV
#
# Fitting well in-sample is not the same as predicting well out-of-sample. LOO-CV and WAIC measure the latter.
#
# Two information criteria dominate modern Bayesian model comparison:
#
# * **LOO-CV (leave-one-out cross-validation via Pareto-smoothed importance sampling, PSIS-LOO):** the gold standard for Bayesian model comparison. ArviZ reports the **ELPD** (expected log predictive density), the sum of point-wise log predictive densities. A **higher ELPD** means better expected out-of-sample fit. It also gives point-wise scores and flags influential observations (high Pareto-k values) where the importance-sampling approximation is unreliable.
# * **WAIC (widely applicable information criterion):** closely related to LOO-CV. In its traditional form WAIC is a *penalised deviance* (lower = better), but ArviZ reports it on the ELPD scale, so **higher ELPD is better** in ArviZ's output regardless of whether the function is called `loo` or `waic`. The two criteria typically give identical model rankings on well-behaved models.
#
# > **Important note on direction.** In ArviZ, both LOO and WAIC are reported as
# > ELPD (expected log predictive density). A **higher** ELPD means the model
# > generalises better. If you see "ELPD = -450" vs "ELPD = -430", the second model
# > is better. This is the opposite of the traditional WAIC formulation in textbooks
# > (where lower = better), because textbooks define WAIC = -2 * ELPD. ArviZ uses
# > the ELPD scale throughout; the code and charts below follow this convention.
#
# Neither WAIC nor LOO is a "leaderboard": a model with slightly higher ELPD is not necessarily better if the difference is smaller than its standard error. They quantify *expected predictive performance*, and that is their purpose.
#
# We compare the Student-T location-scale model (simpler, one asset) against a Normal location-scale model on the same BTC data.
#

# %%
# Build the simpler Normal baseline on BTC for model comparison
btc_fit = log_ret["BTC"].iloc[-WINDOW:].values.copy()

with pm.Model() as normal_model:
    mu_n   = pm.Normal("mu_n",   mu=0.0,  sigma=0.01)
    log_s  = pm.Normal("log_s",  mu=-3.5, sigma=0.5)
    sigma_n = pm.Deterministic("sigma_n", pm.math.exp(log_s))
    _obs_n = pm.Normal("obs", mu=mu_n, sigma=sigma_n, observed=btc_fit)

with normal_model:
    idata_n = pm.sample(draws=500, tune=500, chains=2, cores=1,
                        target_accept=0.90, progressbar=False, random_seed=17)
    pm.compute_log_likelihood(idata_n)

# Re-sample the Student-T model on the same window and compute log-likelihood
with pm.Model() as st_model_cmp:
    mu_s   = pm.Normal("mu_s",    mu=0.0,  sigma=0.01)
    log_ss = pm.Normal("log_ss",  mu=-3.5, sigma=0.5)
    sigma_s = pm.Deterministic("sigma_s", pm.math.exp(log_ss))
    nu_s   = pm.Exponential("nu_s", lam=1.0/8.0) + 2.0
    _obs_s = pm.StudentT("obs", nu=nu_s, mu=mu_s, sigma=sigma_s, observed=btc_fit)

with st_model_cmp:
    idata_s = pm.sample(draws=500, tune=500, chains=2, cores=1,
                        target_accept=0.90, progressbar=False, random_seed=17)
    pm.compute_log_likelihood(idata_s)

# %%
cmp = az.compare({"Normal": idata_n, "StudentT": idata_s})
print("LOO-CV model comparison (higher ELPD = better expected predictive fit):\n")
# ArviZ 1.2 uses columns: rank, elpd_diff, dse, p_worse, p, elpd, se, weight
avail_cols = [c for c in ["rank", "elpd", "elpd_diff", "dse", "p", "se", "weight"]
              if c in cmp.columns]
print(cmp[avail_cols].to_string())

# %%
fig, ax = plt.subplots(figsize=(8, 3.5))
# Manual LOO comparison bar chart (az.plot_compare API changed in 1.2)
model_names = cmp.index.tolist()
elpd_vals   = cmp["elpd"].values
colors_bar  = [PALETTE["blue"] if i == 0 else PALETTE["amber"]
               for i in range(len(model_names))]
ax.barh(model_names, elpd_vals, color=colors_bar, alpha=0.8)
ax.set_xlabel("ELPD (LOO, higher = better predictive fit)")
titled(ax, "LOO-CV: Normal vs Student-T on BTC daily log-returns",
       "Higher ELPD = better expected out-of-sample fit.")
save(fig, "17_model_comparison_loo.png")
plt.show()

# %% [markdown]
# **What to look for.** The Student-T model should have a higher ELPD (better LOO-CV score) than the Normal model on crypto returns. The `elpd_diff` column shows the gap in expected log predictive density; if its absolute value is larger than `dse` (the standard error of the difference), the difference is meaningful rather than noise.
#
# A large `p` value (effective number of parameters) relative to model complexity can indicate overfitting. Pareto-k values above 0.7 (reported separately by `az.loo`) indicate influential observations worth inspecting.
#
# > **Key takeaway.** LOO-CV is not a single-number leaderboard.
# > A model wins when its ELPD advantage exceeds the standard error of the
# > difference, meaning the advantage is reliably positive, not just lucky.
# > Always check `elpd_diff` against `dse`.
#

# %% [markdown]
# ## 9. Bayesian credible interval on mean-reversion half-life
#
# A thermostat set to 20 degrees switches the heating on when the temperature drifts to 22, and off when it drops to 18. The half-life is how long, on average, the room takes to return halfway to target. A fast-reacting thermostat has a short half-life; a sluggish one has a long half-life.
#
# In a mean-reverting financial spread (say, the log-price ratio of two cointegrated assets), the half-life measures how long a deviation from equilibrium typically lasts. For a trading strategy this is critical: if the half-life is 2 days you need high-frequency execution; if it is 60 days the opportunity is slow and capital sits idle.
#
# The classical approach fits an AR(1) to the spread, estimates $\rho$, and computes the half-life. The Bayesian upgrade gives a full posterior over the half-life, capturing the estimation uncertainty honestly.
#
# ### The half-life formula
#
# For an AR(1) mean-reverting process $s_t = \rho s_{t-1} + \varepsilon_t$ with $|\rho| < 1$, the autocorrelation at lag $k$ decays as $\rho^k$. The half-life is the lag at which the autocorrelation has fallen to half its initial value, i.e. we solve $\rho^k = 0.5$ for $k$:
#
# $$\text{half-life} = \frac{\ln 0.5}{\ln \rho}$$
#
# **What each term means:**
#
# * $\rho$ -- the AR(1) coefficient (persistence): how much of today's deviation from the mean carries over to tomorrow. Closer to 1 means slower mean reversion.
# * $\ln 0.5 \approx -0.693$ -- the natural log of 0.5; it appears because we want the autocorrelation to halve, so we solve $\rho^k = \frac{1}{2}$ for $k$.
# * $\ln \rho$ -- the per-step decay rate of the autocorrelation. Taking logs of both sides of $\rho^k = 0.5$ gives $k \ln \rho = \ln 0.5$, so $k = \ln 0.5 / \ln \rho$. Since $0 < \rho < 1$ we have $\ln \rho < 0$, and the ratio of two negative numbers is positive -- so the half-life is positive, as required.
#

# %% [markdown]
# **Rule of thumb:** $\rho = 0.95$ gives a half-life of $\approx 14$ days; $\rho = 0.99$ gives $\approx 69$ days; $\rho = 0.90$ gives $\approx 7$ days. A practitioner wants $\rho$ close to 1 for a slow-moving spread (more holding time, lower turnover), but not so close to 1 that reversion never happens.
#
# We construct a synthetic spread from BTC and ETH, then fit the Bayesian AR(1).
#

# %%
# Construct a log-price spread: log(BTC/ETH) normalised to zero mean
log_px = np.log(px[ASSET_NAMES[:2]])
spread = log_px["BTC"] - log_px["ETH"]
spread = spread.iloc[-WINDOW:]
spread_z = (spread - spread.mean()) / spread.std()
spread_np = spread_z.values

# ADF test as a sanity check
adf_stat, adf_p, *_ = adfuller(spread_np, maxlag=5)
print(f"ADF test on BTC/ETH log-price spread:")
print(f"  ADF statistic: {adf_stat:.4f}")
print(f"  p-value      : {adf_p:.4f}")
print(f"  {'Stationary (mean-reverting) -- half-life is meaningful.' if adf_p < 0.10 else 'Non-stationary -- half-life is unreliable; treat as illustrative.'}")

# %%
# Bayesian AR(1) for mean reversion: spread_t = phi * spread_{t-1} + epsilon
with pm.Model() as ar1_model:
    phi    = pm.Beta("phi", alpha=9, beta=1)   # prior: rho is typically high (>0.5)
    sigma_e = pm.HalfNormal("sigma_e", sigma=0.2)
    mu_s   = pm.Normal("mu_s", mu=0.0, sigma=0.2)

    y_prev = pm.Data("y_prev", spread_np[:-1])
    y_obs  = pm.Data("y_obs",  spread_np[1:])

    nu_ar  = pm.Exponential("nu_ar", lam=1.0/8.0) + 2.0
    mu_loc = mu_s + phi * (y_prev - mu_s)
    _obs = pm.StudentT("obs", nu=nu_ar, mu=mu_loc, sigma=sigma_e, observed=y_obs)

with ar1_model:
    idata_ar1 = pm.sample(draws=500, tune=500, chains=2, cores=1,
                          target_accept=0.90, progressbar=False, random_seed=17)

# %%
phi_post = az.extract(idata_ar1, group="posterior",
                      var_names=["phi"]).values.ravel()
half_life_post = np.log(0.5) / np.log(phi_post + 1e-8)
half_life_post = half_life_post[half_life_post > 0]   # discard non-positive (phi > 1 edge)

hl_mean = np.mean(half_life_post)
hl_lo, hl_hi = np.percentile(half_life_post, [5, 95])
hl_classical = np.log(0.5) / np.log(phi_post.mean())
hl_ci_width = hl_hi - hl_lo

print(f"\nAR(1) phi posterior: mean={phi_post.mean():.4f}, "
      f"std={phi_post.std():.4f}")
print(f"\nHalf-life posterior (days):")
print(f"  Point estimate (classical): {hl_classical:.1f} days")
print(f"  Bayesian mean             : {hl_mean:.1f} days")
print(f"  90% credible interval     : [{hl_lo:.1f}, {hl_hi:.1f}] days")
print(f"  CI width                  : {hl_ci_width:.1f} days")
print()
# Contextual interpretation based on actual numbers
if hl_ci_width > 30:
    print("  INTERPRETATION: Wide CI -- the half-life is genuinely uncertain.")
    print("  A stat-arb strategy built on this spread faces significant timing risk.")
elif hl_ci_width > 10:
    print("  INTERPRETATION: Moderate CI -- usable half-life estimate, but size positions")
    print("  conservatively to account for parameter uncertainty.")
else:
    print("  INTERPRETATION: Tight CI -- high-confidence mean-reversion speed estimate.")

if adf_p < 0.05:
    print(f"  ADF p={adf_p:.3f}: stationary at 5% level; half-life is meaningful.")
elif adf_p < 0.10:
    print(f"  ADF p={adf_p:.3f}: stationary at 10% level; treat half-life with caution.")
else:
    print(f"  ADF p={adf_p:.3f}: non-stationary -- half-life estimate is unreliable.")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

# Left: phi posterior
axes[0].hist(phi_post, bins=50, density=True, color=PALETTE["blue"], alpha=0.75)
axes[0].axvline(phi_post.mean(), color=PALETTE["amber"], lw=2,
                label=f"Mean: {phi_post.mean():.4f}")
axes[0].set_xlabel("AR(1) persistence (phi)")
axes[0].legend()
panel(axes[0], "Posterior of AR(1) persistence")

# Right: half-life posterior
clip_hl = np.clip(half_life_post, 0, 200)
axes[1].hist(clip_hl, bins=60, density=True, color=PALETTE["teal"], alpha=0.75)
axes[1].axvline(hl_mean, color=PALETTE["amber"], lw=2,
                label=f"Mean: {hl_mean:.1f} d")
axes[1].axvline(hl_lo, color=PALETTE["grey"], lw=1.5, ls="--",
                label=f"90% CI: [{hl_lo:.1f}, {hl_hi:.1f}] d")
axes[1].axvline(hl_hi, color=PALETTE["grey"], lw=1.5, ls="--")
axes[1].set_xlabel("Half-life (days)")
axes[1].legend()
panel(axes[1], "Posterior of mean-reversion half-life")

gtitle(fig, "Bayesian AR(1): BTC/ETH log-spread persistence and half-life with credible intervals")
save(fig, "17_halflife_posterior.png")
plt.show()

# %% [markdown]
# **The Bayesian CI is more useful than a point estimate when the CI is wide.** A CI of [8, 22] days (width 14) is workable: the strategy has a plausible timing window. A CI of [5, 80] days (width 75) means the data do not distinguish a 1-week from a 3-month reversion time, and any position sizing based on the half-life will be unreliable. Lead with this practical test when reading the output.
#
# The code above prints the actual mean and 90% CI; the full interpretation:
#
# * **Half-life mean** is the expected number of days for a deviation to halve. A mean of 10--15 days suits a weekly-rebalanced stat-arb strategy. A mean of 50+ days implies capital sits idle for months, and the opportunity cost may outweigh the expected edge.
# * **Width of the 90% CI** is the key position-sizing input (see above).
# * **Bayesian CI vs classical point estimate:** the classical half-life uses $\hat{\rho}$ (the posterior mean), which ignores the uncertainty in $\rho$ itself. The half-life formula is nonlinear in $\rho$ (it is $\ln 0.5 / \ln \rho$, which becomes very sensitive as $\rho \to 1$), so the classical point estimate systematically underestimates the right tail of the half-life distribution. The Bayesian posterior captures this asymmetry; the CI is typically right-skewed for high-persistence spreads.
# * **ADF p-value:** if the spread is non-stationary (high p-value), the half-life concept breaks down entirely -- there is no guaranteed reversion. The code above prints an interpretation conditioned on the actual ADF result.
#
# > **Key takeaway.** The classical half-life is a single number; the Bayesian
# > half-life is a distribution. When the distribution is wide, the half-life is
# > genuinely uncertain and should not be used as a precise timing rule. The
# > credible interval is information, not a failed precision target.
#

# %% [markdown]
# ### 9b. Prior sensitivity: does the posterior depend on the prior choice?
#
# A good robustness check: re-run with a different but still reasonable prior. If the posterior barely moves, the data are driving the result. If it shifts substantially, the prior is load-bearing and should be justified explicitly. Concretely: if the posterior changes dramatically when you double the prior standard deviation, the data are providing little information relative to the prior. If it is stable across a range of priors, the data are dominating and the choice of prior is not load-bearing.
#
# For the hierarchical SV model, the key prior choice is `sigma_h` (the vol-of-vol, how much log-volatility can jump from day to day). We test two plausible priors:
#
# - **Tight:** `HalfNormal(sigma=0.10)` -- says daily vol moves are small
# - **Wide:** `HalfNormal(sigma=0.40)` -- allows larger daily vol jumps
#
# A robust model will show similar posteriors for the key quantities of interest (e.g. `sigma_h` itself, and the latent vol level) under both priors. If the posteriors diverge, it signals a small-data or high-autocorrelation regime where the prior matters.
#
# **When priors dominate (a practitioner's checklist):**
#
# - Short data windows (< 60 observations) -- the likelihood surface is too flat.
# - High AR(1) persistence ($\rho$ near 1) -- vol changes slowly, so few "effective samples" of the vol process exist even in 300 days of data.
# - Very heavy tails (low $\nu$) -- extreme events dominate the likelihood but are rare, leaving little information for the vol parameters.
#

# %%
# Prior sensitivity check: tight vs wide sigma_h prior on the BTC slice only
# Use a quick ADVI fit (much faster than NUTS for a sensitivity check)

btc_only_np = returns_np[:, [0]]   # BTC only, shape (T, 1)

def build_sensitivity_model(obs_np: np.ndarray, sigma_h_scale: float) -> pm.Model:
    """Single-asset simplified version of the hierarchical model for sensitivity."""
    T_s, _ = obs_np.shape
    with pm.Model() as m:
        mu_h_s   = pm.Normal("mu_h_s", mu=-3.2, sigma=0.5)
        sigma_h_s = pm.HalfNormal("sigma_h_s", sigma=sigma_h_scale)
        rho_s    = pm.Beta("rho_s", alpha=9, beta=1)
        nu_s     = pm.Exponential("nu_s", lam=1.0 / 8.0) + 2.0
        z_s      = pm.Normal("z_s", mu=0.0, sigma=1.0, shape=(T_s, 1))

        def ar1_step_s(z_t, h_prev, mu_, rho_, sig_):
            return mu_ + rho_ * (h_prev - mu_) + sig_ * z_t

        h_seq_s, _ = pytensor.scan(
            fn=ar1_step_s,
            sequences=[z_s[1:]],
            outputs_info=[mu_h_s[None]],
            non_sequences=[mu_h_s[None], rho_s[None], sigma_h_s],
        )
        h_s = pm.Deterministic(
            "h_s", pt.concatenate([mu_h_s[None][None, :], h_seq_s], axis=0)
        )
        _ = pm.StudentT("obs", nu=nu_s, mu=0.0, sigma=pm.math.exp(h_s),
                        observed=obs_np)
    return m

sens_results = {}
for label, scale in [("Tight (sigma_h=0.10)", 0.10), ("Wide (sigma_h=0.40)", 0.40)]:
    with build_sensitivity_model(btc_only_np, scale):
        approx_s = pm.fit(n=8000, method="advi", progressbar=False, random_seed=17)
        idata_s  = approx_s.sample(500)
    sens_results[label] = {
        "sigma_h": az.extract(idata_s, group="posterior",
                               var_names=["sigma_h_s"]).values.ravel(),
        "rho":     az.extract(idata_s, group="posterior",
                               var_names=["rho_s"]).values.ravel(),
    }

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
colors_sens = [PALETTE["blue"], PALETTE["amber"]]

for j, param_key in enumerate(["sigma_h", "rho"]):
    for k, (label, d) in enumerate(sens_results.items()):
        axes[j].hist(d[param_key], bins=50, density=True,
                     color=colors_sens[k], alpha=0.6, label=label)
    axes[j].set_xlabel(param_key)
    axes[j].legend(fontsize=8.5)
    panel(axes[j], f"Posterior of {param_key} under two sigma_h priors (BTC, ADVI)")

gtitle(fig, "Prior sensitivity: tight vs wide HalfNormal prior on sigma_h")
save(fig, "17_prior_sensitivity.png")
plt.show()

for param_key in ["sigma_h", "rho"]:
    print(f"\n{param_key}:")
    for label, d in sens_results.items():
        m, lo, hi = (np.mean(d[param_key]),
                     np.percentile(d[param_key], 5),
                     np.percentile(d[param_key], 95))
        print(f"  {label}: mean={m:.4f}, 90% CI=[{lo:.4f}, {hi:.4f}]")

# %% [markdown]
# **What to look for.** If the posteriors for `sigma_h` and `rho` are similar under both priors, the data are informative about these parameters: the choice of prior is not load-bearing and the conclusions are robust. If the `sigma_h` posterior under the tight prior (blue) is pulled strongly towards zero while the wide prior (amber) gives a clearly different distribution, the data are not sufficient to overwhelm the prior for this parameter. In that regime, be explicit about the prior choice in any report, and consider gathering more data or using a more informative prior derived from a longer data history.
#
# > **Key takeaway.** Prior sensitivity is not a bug; it is information. When the
# > posterior is insensitive to reasonable prior variation, the data are driving the
# > result. When it is sensitive, the prior matters and should be justified explicitly
# > from domain knowledge, not chosen for convenience.
#

# %% [markdown]
# ### 9c. From posterior to decision: Bayesian 5-day VaR
#
# **The Bayesian VaR is wider than the classical one -- and that is the point.** The whole reason to estimate a posterior over volatility is to make better decisions under uncertainty. Student-T tails plus parameter uncertainty together produce a risk estimate that is more conservative and more honest than the classical Normal VaR.
#
# **Classical approach:** estimate $\hat{\sigma}$ (a point estimate of daily vol), then compute the 5-day 95% VaR as $\hat{\sigma} \sqrt{5} \times z_{0.05}$. This ignores uncertainty in $\sigma$ itself.
#
# **Bayesian approach:** integrate over the posterior distribution of $\sigma$ (and $\nu$, the tail parameter). The result is a distribution over the 5-day VaR, not a single number. This is more honest: when vol is poorly estimated (during a regime shift, say), the VaR estimate should be wide, not artificially precise.
#
# We use the BTC Student-T model posterior to compute the posterior predictive distribution of the 5-day cumulative return, then read off the 5th percentile as the Bayesian VaR.
#

# %%
# Bayesian 5-day VaR for BTC using the posterior of the Student-T model
mu_ret_post  = az.extract(idata_st, group="posterior",
                           var_names=["mu_ret"]).values.ravel()
sigma_ret_post = az.extract(idata_st, group="posterior",
                             var_names=["sigma_ret"]).values.ravel()
nu_post = az.extract(idata_st, group="posterior",
                      var_names=["nu"]).values.ravel()

rng_var = np.random.default_rng(42)
N_SIM_VAR = 5000
HORIZON = 5  # 5-day VaR

# Draw from the posterior predictive distribution of the 5-day cumulative return
cum_returns_5d = np.zeros(N_SIM_VAR)
for sim_i in range(N_SIM_VAR):
    # Pick a random posterior draw (each gives a different (mu, sigma, nu))
    idx_v = rng_var.integers(0, len(mu_ret_post))
    mu_v   = mu_ret_post[idx_v]
    sig_v  = sigma_ret_post[idx_v]
    nu_v   = nu_post[idx_v]
    # Simulate HORIZON daily returns from this posterior draw
    # nu_post stores the raw Exponential draw; actual dof = nu_v + 2.0 (see cell 17 note)
    daily_rets = mu_v + sig_v * rng_var.standard_t(df=nu_v + 2.0, size=HORIZON)
    cum_returns_5d[sim_i] = daily_rets.sum()

var_95_bayes   = np.percentile(cum_returns_5d, 5)   # 5% left tail = 95% VaR
var_99_bayes   = np.percentile(cum_returns_5d, 1)   # 1% left tail = 99% VaR

# Classical point estimate for comparison
sigma_classical = np.mean(sigma_ret_post)   # use posterior mean as point est
var_95_classical = -stats.norm.ppf(0.05) * sigma_classical * np.sqrt(HORIZON)

print(f"5-day BTC Value-at-Risk (95% confidence level, posterior predictive):")
print(f"  Bayesian 95% VaR   : {var_95_bayes*100:.2f}%  (5th pct of 5d return distribution)")
print(f"  Bayesian 99% VaR   : {var_99_bayes*100:.2f}%")
print(f"  Classical 95% VaR  : {-var_95_classical*100:.2f}%  (Normal, sigma=posterior mean)")
print(f"  Bayesian wider by  : {(abs(var_95_bayes) - var_95_classical)/var_95_classical*100:.1f}%")
print(f"\nInterpretation: in 5% of 5-day periods, BTC is expected to lose more than")
print(f"  {abs(var_95_bayes)*100:.1f}% (Bayesian) vs {var_95_classical*100:.1f}% (classical Normal).")
print(f"  The Bayesian estimate is wider because it accounts for fat tails (Student-T)")
print(f"  and uncertainty in the vol parameter itself.")

# %%
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.hist(cum_returns_5d * 100, bins=80, density=True,
        color=PALETTE["blue"], alpha=0.7, label="Posterior predictive 5-day return")
ax.axvline(var_95_bayes * 100, color=PALETTE["red"], lw=2,
           label=f"Bayesian 95% VaR: {var_95_bayes*100:.1f}%")
ax.axvline(var_99_bayes * 100, color=PALETTE["red"], lw=2, ls=":",
           label=f"Bayesian 99% VaR: {var_99_bayes*100:.1f}%")
ax.axvline(-var_95_classical * 100, color=PALETTE["amber"], lw=2, ls="--",
           label=f"Classical Normal 95% VaR: {var_95_classical*100:.1f}%")
ax.set_xlabel("5-day cumulative log-return (%)")
ax.legend(fontsize=9)
titled(ax, "Bayesian posterior predictive 5-day VaR vs classical Normal VaR (BTC)",
       "Bayesian VaR integrates over posterior uncertainty in sigma and nu -- it is wider and more honest.")
save(fig, "17_bayesian_var.png")
plt.show()

# %% [markdown]
# **A risk manager using the classical VaR may be systematically underreserving capital for BTC positions.** The Bayesian VaR is the more conservative and more honest estimate. The Bayesian VaR (red solid line) should be more negative than the classical Normal VaR (amber dashed line) for two reasons:
#
# 1. The Student-T likelihood assigns more weight to large moves than the Normal.
# 2. The Bayesian approach integrates over uncertainty in $\sigma$ and $\nu$, which adds further spread to the predictive distribution.
#
# Position sizing based on the Bayesian VaR will be smaller (more conservative) and will avoid the "model overconfidence" trap that contributed to many risk management failures.
#
# > **Key takeaway.** The Bayesian posterior is not just an academic exercise.
# > Integrating over parameter uncertainty in the VaR calculation produces a wider,
# > more honest risk estimate -- exactly what a risk manager needs during regime
# > shifts when classical estimates are most unreliable.
#

# %% [markdown]
# ## 10. Point-in-time discipline and look-ahead in Bayesian forecasts
#
# Imagine scoring a football tipster by letting them see the final scores before they submit their predictions. Their accuracy looks outstanding -- because it was not a prediction, it was a post-match review. Look-ahead bias does exactly this to financial models: it leaks future information into the past, making performance appear far better than it ever was in real time.
#
# Bayesian models are not exempt from look-ahead bias. Specific failure modes:
#
# - **Training-window leakage:** if the model is fitted on all data up to T, then used to "forecast" at some earlier date t < T, the forecast is contaminated by information that did not exist at t. The posterior at t should be computed from data up to t only.
# - **Prior leakage:** if you choose or tune the prior by inspecting the test data, you have encoded future information into the prior. Priors must be set before seeing the test period, or derived from a strictly separate dataset.
# - **Posterior predictive leakage:** sampling the posterior predictive for period t using a posterior fitted on data through T > t gives you "predictions" conditional on the future. This is the most common mistake in published Bayesian backtests.
#
# ### Walk-forward Bayesian validation (concept)
#
# The correct structure is an expanding-window validation:
#
# - Fit the model on data up to t_0 (the initial training window).
# - Forecast one or more steps ahead; record the prediction and the outcome.
# - Expand the training window to t_0 + 1 and refit.
# - Repeat until the end of the test window.
#
# This is computationally expensive for MCMC (each refitting takes minutes), which is why ADVI is used for rapid walk-forward scanning and MCMC for the final validation run. The key rule: **the posterior used at any forecast origin must contain only data that was available at that origin.**
#

# %%
# Illustrative walk-forward: two-step expanding-window validation on BTC returns
# We use 150 steps of training, then step forward 5 origins at weekly intervals.
# This is illustrative -- full walk-forward would use every origin in the test set.

btc_full = log_ret["BTC"].values
n_total  = len(btc_full)

TRAIN_INIT = 150       # initial training length
ORIGINS    = [155, 170, 185, 200, 215]  # forecast origin indices

results = []
for origin in ORIGINS:
    y_train = btc_full[:origin]
    y_actual_next = btc_full[origin]   # one-step-ahead actual

    # Fit a simple Student-T model on training data only (point-in-time)
    with pm.Model():
        mu_wf    = pm.Normal("mu_wf",   mu=0.0,  sigma=0.01)
        log_s_wf = pm.Normal("log_s_wf", mu=-3.5, sigma=0.5)
        sig_wf   = pm.Deterministic("sig_wf", pm.math.exp(log_s_wf))
        nu_wf    = pm.Exponential("nu_wf", lam=1.0/8.0) + 2.0
        _obs_wf  = pm.StudentT("obs", nu=nu_wf, mu=mu_wf,
                               sigma=sig_wf, observed=y_train)
        idata_wf = pm.sample(draws=300, tune=300, chains=2, cores=1,
                             progressbar=False, random_seed=origin)

    mu_wf_post  = az.extract(idata_wf, group="posterior",
                             var_names=["mu_wf"]).values.ravel()
    sig_wf_post = az.extract(idata_wf, group="posterior",
                             var_names=["sig_wf"]).values.ravel()

    # One-step-ahead predictive: median and 90% PI from posterior
    # df=5 is fixed here for illustration; production code should draw nu_wf_post + 2.0
    # from the posterior to propagate full tail-parameter uncertainty.
    ppc_samples = (mu_wf_post
                   + sig_wf_post * np.random.standard_t(df=5, size=len(mu_wf_post)))
    pred_median = np.median(ppc_samples)
    pred_lo     = np.percentile(ppc_samples, 5)
    pred_hi     = np.percentile(ppc_samples, 95)
    in_interval = float(pred_lo <= y_actual_next <= pred_hi)
    results.append({
        "origin": origin,
        "n_train": origin,
        "actual": y_actual_next,
        "pred_median": pred_median,
        "pred_lo": pred_lo,
        "pred_hi": pred_hi,
        "in_90pct_PI": in_interval,
    })

df_wf = pd.DataFrame(results)
print("Walk-forward one-step-ahead validation (illustrative, 5 origins):\n")
print(df_wf[["origin", "n_train", "actual", "pred_median",
             "pred_lo", "pred_hi", "in_90pct_PI"]].to_string(index=False, float_format="{:.5f}".format))
print(f"\nEmpirical coverage of 90% PI: "
      f"{df_wf['in_90pct_PI'].mean()*100:.0f}% "
      f"({int(df_wf['in_90pct_PI'].sum())} of {len(df_wf)} -- small sample, illustrative only)")

# %%
fig, ax = plt.subplots(figsize=(11, 4.5))
origins_arr = df_wf["origin"].values
ax.bar(range(len(origins_arr)), df_wf["pred_hi"] - df_wf["pred_lo"],
       bottom=df_wf["pred_lo"], color=PALETTE["grey"], alpha=0.45,
       label="90% predictive interval")
ax.scatter(range(len(origins_arr)), df_wf["pred_median"],
           color=PALETTE["blue"], zorder=5, s=60, label="Predictive median")
ax.scatter(range(len(origins_arr)), df_wf["actual"],
           color=PALETTE["amber"], zorder=6, s=60, marker="D", label="Actual")
ax.set_xticks(range(len(origins_arr)))
ax.set_xticklabels([f"t={o}" for o in origins_arr])
ax.set_ylabel("Daily log-return")
ax.legend()
titled(ax, "Walk-forward one-step-ahead predictive intervals (illustrative)",
       "Model fitted only on data up to each origin. No future data used.")
save(fig, "17_walkforward_validation.png")
plt.show()

# %% [markdown]
# Check whether the actual outcomes (amber diamonds) fall inside the grey intervals. For a well-calibrated model, the actual outcome falls inside the 90% interval roughly 90% of the time. With only five origins this is an illustrative sketch; the full walk-forward in the `pymc-predictive` companion repo uses every origin in the test window and reports a statistically robust coverage rate.
#
# > **Key takeaway.** Point-in-time discipline is the rule: every forecast must use
# > only data available at the forecast origin. The walk-forward structure enforces
# > this mechanically; any shortcut will produce flattering but meaningless coverage
# > statistics.
#

# %% [markdown]
# ## Summary: key figures and thresholds
#
# This module introduced Bayesian inference from first principles and applied it to crypto volatility. Here are the numbers and thresholds that matter:
#
# | Diagnostic | Healthy threshold | What to do if violated |
# |---|---|---|
# | R-hat | < 1.01 | Reparameterise, raise `target_accept`, more tuning steps |
# | ESS bulk | > 200 per chain | Longer chains, more chains |
# | Divergences | 0 | Non-centred parameterisation, raise `target_accept` |
# | Pareto-k (LOO) | < 0.7 | Inspect flagged observations; consider robust likelihood |
# | ADVI vs NUTS std ratio | Close to 1 | If << 1, ADVI is underconfident; use NUTS for final results |
# | Walk-forward coverage | Near the stated level (90% interval should cover 90%) | Recalibrate; model may be over/underconfident |
#
# ### The Bayesian workflow in five steps
#
# 1. **Specify the model** (likelihood + priors), with priors informed by domain
#    knowledge, not by peeking at the test data.
# 2. **Run a prior predictive check** to confirm the priors produce plausible data.
# 3. **Sample the posterior** (NUTS for final results; ADVI for rapid iteration).
# 4. **Check diagnostics** (R-hat, ESS, divergences; trace plots; LOO/WAIC for
#    comparison).
# 5. **Run a posterior predictive check** to confirm the fitted model reproduces
#    the data it was fitted on, then **walk-forward validate** before using for
#    forecasting.
#
# Skipping step 2 finds prior pathologies late. Skipping step 4 misses non-convergence. Skipping step 5 hides model misspecification. Skipping walk-forward validation produces look-ahead inflation.
#

# %% [markdown]
# ## Further reading and resources
#
# These are the canonical references behind every technique in this module.
# Links checked June 2026; where no stable URL exists, the author/title/year/venue
# is given so the paper is uniquely findable.
#
# **Foundational texts**
#
# - Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., and
#   Rubin, D. B. (2013). *Bayesian Data Analysis*, 3rd edition. CRC Press.
#   The reference text for applied Bayesian inference. Chapters 5 (hierarchical)
#   and 11 (MCMC) are directly relevant.
# - McElreath, R. (2020). *Statistical Rethinking: A Bayesian Course with Examples
#   in R and Stan*, 2nd edition. CRC Press. The most accessible introduction to
#   Bayesian modelling for practitioners; highly recommended before the Gelman text.
# - Martin, O. A., Kumar, R., and Lao, J. (2021). *Bayesian Modeling and Computation
#   in Python*. CRC Press. The PyMC companion book; free online at
#   https://bayesiancomputationbook.com
#
# **MCMC and HMC/NUTS**
#
# - Hoffman, M. D., and Gelman, A. (2014). The No-U-Turn Sampler: Adaptively
#   setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning
#   Research*, 15(1), 1593--1623. arXiv:1111.4246. The NUTS paper.
# - Neal, R. M. (2011). MCMC using Hamiltonian dynamics. In *Handbook of Markov
#   Chain Monte Carlo*, eds. Brooks, S. et al. Chapman and Hall/CRC. arXiv:1206.1901.
#   The HMC chapter by its originator; explains the physics analogy in depth.
# - Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., and Burkner, P. C. (2021).
#   Rank-normalization, folding, and localization: An improved R-hat for assessing
#   convergence of MCMC. *Bayesian Analysis*, 16(2), 667--718. The modern R-hat paper.
#
# **Variational inference**
#
# - Kucukelbir, A., Tran, D., Ranganath, R., Gelman, A., and Blei, D. M. (2017).
#   Automatic differentiation variational inference. *Journal of Machine Learning
#   Research*, 18(14), 1--45. arXiv:1603.00788. The ADVI paper.
# - Blei, D. M., Kucukelbir, A., and McAuliffe, J. D. (2017). Variational inference:
#   A review for statisticians. *Journal of the American Statistical Association*,
#   112(518), 859--877. arXiv:1601.00670.
#
# **Model comparison**
#
# - Vehtari, A., Gelman, A., and Gabry, J. (2017). Practical Bayesian model
#   evaluation using leave-one-out cross-validation and WAIC. *Statistics and
#   Computing*, 27(5), 1413--1432. arXiv:1507.04544. The LOO-CV and PSIS paper.
# - Watanabe, S. (2010). Asymptotic equivalence of Bayes cross validation and
#   widely applicable information criterion in singular learning theory.
#   *Journal of Machine Learning Research*, 11, 3571--3594. The WAIC paper.
#
# **Hierarchical models**
#
# - Gelman, A., and Hill, J. (2007). *Data Analysis Using Regression and
#   Multilevel/Hierarchical Models*. Cambridge University Press. The reference text
#   for multilevel modelling.
# - Betancourt, M., and Girolami, M. (2015). Hamiltonian Monte Carlo for hierarchical
#   models. In *Current Trends in Bayesian Methodology with Applications*, eds.
#   Upadhyay, S. K., Singh, U., Dey, D. K., and Loganathan, A. Explains why
#   non-centred parameterisation matters for the funnel geometry of hierarchical
#   posteriors. arXiv:1312.0906.
#
# **PyMC documentation and tutorials**
#
# - PyMC project: https://www.pymc.io (official docs and example notebooks)
# - ArviZ project: https://python.arviz.org (posterior analysis and diagnostics)
# - PyMC examples gallery: https://www.pymc.io/projects/examples/en/latest/
#
# **Financial applications**
#
# - Jacquier, E., Polson, N. G., and Rossi, P. E. (1994). Bayesian analysis of
#   stochastic volatility models. *Journal of Business and Economic Statistics*,
#   12(4), 371--389. The foundational Bayesian stochastic volatility paper.
# - Kim, S., Shephard, N., and Chib, S. (1998). Stochastic volatility: Likelihood
#   inference and comparison with ARCH models. *Review of Economic Studies*,
#   65(3), 361--393. Comparison of Bayesian SV with GARCH.
# - Prado, R., and West, M. (2010). *Time Series: Modeling, Computation, and
#   Inference*. CRC Press. Covers Bayesian state-space and AR models in depth.
#
# **Companion portfolio repo**
#
# - `pymc-predictive` (Mike Marshall, 2024): the depth companion version of the
#   hierarchical vol model with full walk-forward calibration, PIT analysis and
#   CRPS scoring. This module is the breadth version; `pymc-predictive`
#   is the depth version.
