# The Crypto-Quant and ML Handbook

**From tick to thesis.** A free, open-source set of notes on quantitative research and machine
learning for markets: the skills I have found genuinely helpful, arranged so anyone who can
write Python can learn the whole field, from raw data to a live, monitored strategy.

Every lesson is an executable notebook that explains the **why** before the **how**: a plain
everyday analogy, then the idea demonstrated on synthetic data you can see through, then
applied to **real, free data** across three asset classes (crypto, equities, and macro), with
an honest read of what good, bad and borderline results look like. Everything runs **keyless**
on free public sources. Teaching comes first; this is meant to be a genuinely useful public
resource, not a showcase.

> **The whole handbook is built, executed and committed.** Every notebook is committed *already
> run*, so its charts and outputs render inline on GitHub with nothing to install. This
> repository is the **breadth track** (the end-to-end arc); alongside it sit standalone
> **deep-dive guides** and a **capstone strategy track**, listed below.

## About

These notebooks began as my own notes while I taught myself quantitative research and
machine learning for markets, from raw data through to a monitored strategy. I have tidied
and organised them and put them online freely, in the hope that they are useful to others
working through the same concepts. The emphasis is on explaining the ideas clearly, on free
and public data. This is educational and illustrative work rather than production code or
formal research, and any figures are there to illustrate the method rather than to report
results. It is freely available under the MIT licence. Feedback and corrections are welcome.
Provided as is, for educational use, with no warranty.

---

## What is here

**This handbook -- the breadth track.** 37 executable modules (00 to 36) across twelve parts,
from the data pipeline to a full worked research report. The complete learner path, module by
module with its techniques and data, is in **[`CURRICULUM.md`](CURRICULUM.md)**.

**The deep-dive guides (standalone repos).** Each goes one level deeper than its handbook
module, with its own data-engineering story: `cointegration-stat-arb`,
`crypto-orderbook-analytics`, `wallet-intelligence`, `sybil-detect`,
`crypto-market-integrity`, `bayesian-forecasting`, `pymc-predictive`, `eval-framework`,
`alignment-probes`, `llm-market-data-agent`.

**The capstone strategy track (`crypto-quant-strategies`).** Ten full worked strategy builds
(carry, arbitrage, flow and vol): motivation and economic rationale, a synthetic warm-up, a
real keyless build, an honest after-cost backtest, and a caveats section. Attempt these after
the lessons.

---

## A taste

Headline figures from a clean run on free Binance daily data (the foundation modules 00 to 02):

| | |
|---|---|
| ![The gold store at a glance](assets/00_pipeline_store.png) | ![Price and daily log returns](assets/01_price_returns.png) |
| ![Rolling realised volatility](assets/01_rolling_vol.png) | ![The data-quality scorecard](assets/02_quality_scorecard.png) |

> Every pipeline is built to be re-run safely: idempotent (a re-run never duplicates a row)
> and incremental (a re-run fetches only what is new, via a stored watermark). Every quality
> and evaluation check is demonstrated catching a deliberately injected defect, not just
> returning "all clear". And where a worked example's verdict is "this popular signal does not
> survive costs", that verdict ships -- publishing negative results is the point.

---

## The twelve parts

The order is pedagogical: each module assumes only what came before it. Full module list,
techniques and per-module data are in **[`CURRICULUM.md`](CURRICULUM.md)**.

- **I -- Foundations:** the medallion data pipeline; data quality and integrity.
- **II -- Market data and the raw series:** returns, volatility, indicators; transforms,
  stationarity and diagnostics.
- **III -- The methods toolbox:** statistics and signals; signal processing and spectral
  methods; feature and factor research.
- **IV -- Machine learning for markets:** ML for signals; clustering and sequences; anomaly
  detection; sequence and deep learning.
- **V -- Regimes, Bayesian inference and forecasting:** regime detection; Bayesian inference;
  forecasting and calibration; probabilistic forecasting and monitoring.
- **VI -- Validation, sizing and the overfitting firewall:** backtesting and walk-forward;
  advanced validation; portfolio construction and risk.
- **VII -- Finding edge:** the alpha-discovery workflow.
- **VIII -- Microstructure and execution:** order-book microstructure; execution and TCA;
  execution and arbitrage.
- **IX -- Derivatives, options and volatility:** funding, basis and carry; the vol stack;
  advanced derivatives and volatility.
- **X -- Causal inference and event studies:** event studies and crash forensics; causal
  inference and natural experiments.
- **XI -- The crypto domain:** on-chain valuation; on-chain data engineering; ETF flows;
  stablecoins and DeFi; crypto domain deep dives.
- **XII -- Integrity, safety and communication:** market integrity; the AI research layer;
  narrative regimes; report assembly; the full worked report.

---

## Run it

```bash
git clone <this-repo> && cd crypto-quant-handbook
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# If `python -m venv` reports "ensurepip is not available" (some minimal Ubuntu/WSL setups),
# either install the venv package once:   sudo apt install -y python3-venv python3-pip
# or bootstrap pip into the venv:          curl -sS https://bootstrap.pypa.io/get-pip.py | .venv/bin/python

# Option A: open the notebooks (they are committed already-executed, so they read without running)
jupyter lab notebooks/

# Option B: re-run everything headless
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

No API key is needed for any core module. The first run of a notebook fetches free public data
and caches it to `data/`; every run after that is fast and works offline. The only optional key
is `ANTHROPIC_API_KEY` for the LLM modules (22, plus the `eval-framework` and
`llm-market-data-agent` guides): without it they run the keyless path against a committed,
clearly-labelled illustrative fixture, so the notebook still executes end to end.

---

## The data: free, public, keyless

Hard rule, stated here and enforced in review: **nothing proprietary is used.** No employer
data, no employer code, no paid API for any module.

| Class | Sources | Cost |
|---|---|---|
| **Crypto** | Binance public REST (`klines`, `aggTrades`, `depth`), Deribit options, DeFiLlama, public Ethereum RPC, Farside (ETF flows), mempool.space, Snapshot, Flashbots MEV-Explore | Free, mostly keyless |
| **Equities** | yfinance, Stooq | Free |
| **Macro** | FRED | Free |
| **LLM (optional)** | Anthropic API | Pennies per run; cached illustrative outputs committed so the notebooks read and run without a key |

Notebooks cache fetched data to `data/` and ship small committed fixtures so they run offline.

---

## Structure

```
crypto-quant-handbook/
├── notebooks/                       # 00..36, each committed already-executed (charts inline)
├── src/                             # reusable logic that graduated out of the notebooks
│   ├── data.py                      # free keyless data fetchers + Parquet cache
│   ├── pipeline.py                  # the mini medallion pipeline (bronze/silver/gold)
│   └── style.py                     # shared house chart style
├── assets/                          # rendered charts (committed, so they show on GitHub)
├── data/                            # cached + medallion Parquet (gitignored, re-fetched on first run)
├── CURRICULUM.md                    # the full module-by-module learner path
├── requirements.txt
└── .env.example
```

`notebooks/` are for narrative; reusable logic graduates into `src/`, so the reader sees the
notebook-to-library discipline by repetition.

---

## Honest scope

This is a substantial body of work and the breadth is the proof. It is honest about what it is
and is not.

### What it does not claim

No alpha, no signals service, no trade recommendations, and no implication that any demonstrated
composite score was validated out of sample in production. Where a worked example's verdict is
"this popular signal does not survive costs", that verdict ships. For the audience this is
written for, publishing negative results is more credible than promising edges.

### Deliberately out of scope

Live trading and order placement; HFT and low-latency engineering; LLM pretraining and
fine-tuning (the AI modules are the applied evals-and-guardrails layer, not training); paid data
vendors; and any employer methodology.

---

## Provenance and intellectual property

> This repository re-implements widely known, publicly documented quantitative finance and
> data-engineering techniques from first principles, exclusively on free public data sources
> listed in the documentation. It contains no code, data, configuration, thresholds or
> documentation from any employer, past or present, and no commercial data is used or
> redistributed. Where the author's published research is referenced, only the published,
> public material is cited. The aim is education: how this kind of work is done, not a
> disclosure of how any company does it.

---

## Caveats

This is an **educational** resource, not investment advice and not a production trading system.
Each notebook states explicitly where a simplified version ends and the fuller treatment in a
later module or deep-dive guide begins. Assets here are datasets, not recommendations.

## Licence

MIT for code. Documentation and prose are CC BY 4.0. See [`LICENSE`](LICENSE).
