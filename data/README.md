# Data fixtures

Cached public data committed so the 37 modules run offline with no API key (Binance returns HTTP
451 from many cloud/CI IP ranges, so a live fetch is not always reproducible).

What is here:

- Per-module fixtures prefixed by their module number (for example `03_btcusdt_fixture.parquet`,
  `05_btc_funding.parquet`, `06_deribit_chain_snapshot.parquet`).
- The mini medallion pipeline layers under `data/bronze/`, `data/silver/`, `data/gold/` and the
  module-34 pipeline state under `data/34_pipeline/`.
- A few small ledgers used by the forecasting and reporting modules (for example
  `18_forecast_ledger.jsonl` and its `.sha256`).

Sources are Binance public REST, Deribit, DeFiLlama, public Ethereum RPC, FRED and similar, all
free and mostly keyless. The loaders are cache-first and only fetch if a file is missing.
Public and derived data only; nothing proprietary.
