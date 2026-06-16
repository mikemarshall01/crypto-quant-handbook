# The Crypto-Quant and ML Handbook

A free, open-source set of notes on quantitative research and machine learning for markets: the skills I have found genuinely helpful, arranged so anyone can learn the whole field from raw data to a live, monitored strategy.

Every lesson is an executable notebook that explains the **why** before the **how**: it opens with a plain everyday analogy, demonstrates the idea on synthetic data you can see through, then applies it to **real, free data** across three asset classes -- crypto, stocks and equities, and economics and macro -- and tells you what good, bad and borderline results look like. Everything runs keyless on free public sources. Teaching comes first; this is meant to be a genuinely useful public resource.

This handbook is the **breadth track** -- the end-to-end arc. Alongside it sit standalone **deep-dive guides**, each going one level further on a single topic.

How to use it: read top to bottom to learn the field as one arc, or jump to a module and follow its "assumes" links back. Status tags: **built** = notebook is live and executed; **building** = in the current build pass.

---

## The learner path

The order is pedagogical: each module assumes only what came before it.

### Part I -- Foundations: data and the pipeline
- **00 Environment and the medallion pipeline** -- built
- **01 Data quality and integrity** -- built

### Part II -- Market data, returns and the raw series
- **02 Market data, returns, volatility and indicators** -- built
- **25 Transforms, stationarity and diagnostics (deep dive)** -- built
  - alternative sampling clocks (dollar and imbalance bars); fractional differentiation; spurious regression and why price regressions lie; the six stylised facts across BTC/ETH/SPY; Newey-West and block bootstrap; DCC-GARCH time-varying correlations

### Part III -- The methods toolbox: statistics and signals
- **11 Statistics and signals** -- built
- **26 Signal processing and spectral methods** -- built
  - Fourier/FFT, periodogram and low-pass filtering; wavelets and multi-resolution analysis; STL and Fourier seasonal features; orthogonalisation and factor neutralisation
- **27 Feature and factor research** -- built
  - covariance denoising and Marchenko-Pastur; the cross-sectional factor tearsheet (IC, ICIR, quantiles, decay); meta-labelling; regime-conditional deployment; bias-variance-noise decomposition; BH-FDR feature screening; automated feature generation with honest deflation

### Part IV -- Machine learning for markets
- **12 Machine learning for signals** -- built
- **13 Clustering and sequence methods** -- built
- **14 Anomaly detection** -- built
- **31 Sequence and deep learning for markets** -- built
  - MLPs, LSTMs and TCNs (and why an AR(1) often wins); Transformers and the TFT for multi-horizon vol; time-series foundation models; graph neural networks for on-chain entity classification

### Part V -- Regimes, Bayesian inference and forecasting
- **15 Regime detection (statistical)** -- built
- **17 Bayesian inference** -- built
- **18 Forecasting and calibration** -- built
- **30 Probabilistic forecasting and monitoring** -- built
  - conformal prediction intervals; quantile regression; time-series foundation-model benchmarking; concept-drift detection and PSI monitoring

### Part VI -- Validation, sizing and the overfitting firewall
- **19 Backtesting and walk-forward validation** -- built
- **29 Advanced validation and the overfitting firewall** -- built
  - deflated Sharpe, PSR and PBO via CSCV; leakage-proof scaling; training-serving skew; the multiple-testing battery
- **28 Portfolio construction and risk** -- built
  - mean-variance, HRP and risk parity; VaR, CVaR and extreme value theory; the Kelly criterion and fractional Kelly

### Part VII -- Finding edge: the discovery process
- **32 Alpha discovery workflow** -- built
  - the six-axis coordinate space; the pre-registered alpha thesis; the research-to-production lifecycle and retirement

### Part VIII -- Microstructure and execution
- **03 Order-book microstructure** -- built
- **04 Execution and transaction-cost analysis** -- built
- **34 Execution and arbitrage (deep dive)** -- built
  - reinforcement learning for optimal execution (Almgren-Chriss); cross-exchange and latency arbitrage; Dagster/Airflow orchestration and idempotent reruns

### Part IX -- Derivatives, options and volatility
- **05 Derivatives: funding, basis, term structure, carry** -- built
- **06 Options volatility: the vol stack** -- built
- **35 Advanced derivatives and volatility** -- built
  - gamma scalping simulation; SVI surface calibration; the Heston model; variance swaps and the variance risk premium via log-contract replication

### Part X -- Causal inference and event studies
- **20 Event studies and crash forensics** -- built
- **33 Causal inference and natural experiments** -- built
  - DAGs and the backdoor criterion; the halving as a regression discontinuity; the crypto regulatory event study; the token-unlock event study

### Part XI -- The crypto domain
- **07 On-chain valuation** -- built
- **08 On-chain data engineering** -- built
- **09 ETF flows and cost basis** -- built
- **10 Stablecoins and DeFi** -- built
- **36 Crypto domain deep dives** -- built
  - Uniswap v3 impermanent loss and concentrated liquidity; MEV analytics; MSTR mNAV and crypto-equity proxies; Ordinals and the fee market; DAO governance analytics; OFAC sanctions screening and hop-distance

### Part XII -- Integrity, safety and communication
- **16 On-chain abuse and market integrity** -- built
- **22 The AI research layer (LLM generation with evals and guardrails)** -- built
- **21 Regime classification (narrative)** -- built
- **23 Report assembly and research communication** -- built
- **24 The full worked report (end-to-end synthesis)** -- built

---

## The deep-dive guides (standalone repos)

Each goes deeper than its handbook module, with its own data-engineering story.

| Guide | Goes deeper on | Part |
|---|---|---|
| `cointegration-stat-arb` | Engle-Granger, Johansen, OU half-life, Kalman hedge ratio | III, VII |
| `crypto-orderbook-analytics` | live L2 capture, OFI, VPIN, depth and slippage | VIII |
| `bayesian-forecasting` | PyMC hierarchical models, posterior checks | V |
| `pymc-predictive` | distributional forecasting, CRPS/Brier, options-implied priors | V, VI |
| `wallet-intelligence` | on-chain data engineering from raw logs, entity concentration | XI |
| `sybil-detect` | Sybil and abuse detection on-chain | XI, XII |
| `crypto-market-integrity` | wash trading, spoofing, pump-and-dump surveillance | XII |
| `eval-framework` | LLM evaluation, golden sets, drift grading | IV, XII |
| `alignment-probes` | AI-safety probes: safeguarding classifier, debate, jailbreak eval | XII |
| `llm-market-data-agent` | tool-use agents over live market data | VII, VIII |
| `crypto-quant-strategies` | the capstone applied track: 10 full worked strategy builds (carry, arbitrage, flow and vol) with honest backtests | after the lessons |

---

## Data sources (all free, mostly keyless)

- **Crypto:** Binance public REST (klines, aggTrades, depth), Deribit options, DeFiLlama, public Ethereum RPC, Farside (ETF), mempool.space, Snapshot, Flashbots MEV-Explore.
- **Stocks and equities:** yfinance, Stooq.
- **Economics and macro:** FRED.

Notebooks cache fetched data to `data/` and ship small committed fixtures so they run offline.

UK English throughout. Educational only: not investment advice.
