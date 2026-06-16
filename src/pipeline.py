"""A miniature medallion pipeline on local Parquet (the laptop-scale version of the
bronze/silver/gold pattern used on real data platforms).

The big-data version of this idea uses Delta Lake MERGE, partition pruning and a Spark
cluster. None of that is needed to learn the discipline, and a learner should not have to
stand up a cluster to see why it matters. So this module rebuilds the *shape* of the pattern
on plain Parquet files:

    data/bronze/<symbol>_<interval>.parquet   raw rows as fetched, append-only
    data/silver/<symbol>_<interval>.parquet   typed, de-duplicated, one row per timestamp
    data/gold/<symbol>_<interval>.parquet      analysis-ready close panel + derived fields

The two properties we actually care about, and which this module guarantees, are:

* **Idempotence.** Running the build twice produces the same table. A re-run never
  duplicates a row, because the silver step de-duplicates on the timestamp key and keeps
  the last version of each row (a poor-man's MERGE).
* **Incrementality.** A re-run only fetches data *after* the latest timestamp already
  stored (a watermark), so the second run is cheap. Backfill (older data) and incremental
  (newer data) coexist without fighting each other.

Everything here is deliberately small and readable; it is teaching code, not a framework.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

from .data import get_klines

_ROOT = Path(__file__).resolve().parent.parent / "data"
BRONZE = _ROOT / "bronze"
SILVER = _ROOT / "silver"
GOLD = _ROOT / "gold"
for _d in (BRONZE, SILVER, GOLD):
    _d.mkdir(parents=True, exist_ok=True)

# The single timestamp key every layer is keyed on. Idempotence hangs off this column.
_KEY = "date"


def _path(layer: Path, symbol: str, interval: str) -> Path:
    return layer / f"{symbol}_{interval}.parquet"


def _watermark(layer: Path, symbol: str, interval: str) -> pd.Timestamp | None:
    """The latest timestamp already stored in a layer, or None if the table is empty.

    This is what makes the load *incremental*: on a re-run we fetch only rows newer than
    the watermark, instead of re-pulling the whole history every time.
    """
    p = _path(layer, symbol, interval)
    if not p.exists():
        return None
    idx = pd.read_parquet(p, columns=[]).index
    return None if len(idx) == 0 else pd.Timestamp(idx.max())


def _merge(existing: pd.DataFrame | None, incoming: pd.DataFrame) -> pd.DataFrame:
    """Upsert ``incoming`` into ``existing`` on the timestamp key, last-write-wins.

    This is the idempotent core: concatenate, then drop duplicate keys keeping the last
    occurrence. Re-running with overlapping data leaves the table unchanged. It mirrors a
    Delta ``MERGE ... WHEN MATCHED THEN UPDATE WHEN NOT MATCHED THEN INSERT`` at toy scale.
    """
    if existing is None or existing.empty:
        out = incoming.copy()
    else:
        out = pd.concat([existing, incoming])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.index.name = _KEY
    return out


def build_bronze(symbol: str, interval: str = "1d", start: str = "2021-01-01") -> pd.DataFrame:
    """Ingest raw OHLCV into the bronze layer, incrementally and idempotently.

    Bronze is "as fetched": we keep the raw OHLCV columns exactly as the source returns
    them and do no cleaning beyond what the fetcher already does. On a re-run we read the
    existing watermark and ask the source only for newer rows, then MERGE them in.
    """
    p = _path(BRONZE, symbol, interval)
    existing = pd.read_parquet(p) if p.exists() else None
    wm = _watermark(BRONZE, symbol, interval)
    # Fetch from one bar before the watermark so the boundary row is refreshed, not skipped.
    fetch_start = (wm - pd.Timedelta(days=1)).strftime("%Y-%m-%d") if wm is not None else start
    incoming = get_klines(symbol, interval=interval, start=fetch_start, use_cache=False)
    out = _merge(existing, incoming)
    out.to_parquet(p)
    return out


def build_silver(symbol: str, interval: str = "1d") -> pd.DataFrame:
    """Type and de-duplicate bronze into a clean, one-row-per-timestamp silver table.

    Silver is the "trusted" layer: correct dtypes, a sorted unique timestamp index, and
    obviously-broken rows (non-positive prices) dropped. Analysis should read silver or
    gold, never bronze.
    """
    bronze = pd.read_parquet(_path(BRONZE, symbol, interval))
    s = bronze.copy()
    for c in ("open", "high", "low", "close", "volume"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
    s = s[(s[["open", "high", "low", "close"]] > 0).all(axis=1)]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index.name = _KEY
    s.to_parquet(_path(SILVER, symbol, interval))
    return s


def build_gold(symbol: str, interval: str = "1d") -> pd.DataFrame:
    """Derive an analysis-ready gold table: close, log return, and a 30-period realised vol.

    Gold is what notebooks consume. Keeping the derived columns here (rather than recomputing
    them in every notebook) is the point of the layer: one definition, reused everywhere.
    """
    import numpy as np
    silver = pd.read_parquet(_path(SILVER, symbol, interval))
    g = pd.DataFrame(index=silver.index)
    g["close"] = silver["close"]
    g["volume"] = silver["volume"]
    g["log_return"] = np.log(g["close"]).diff()
    # 30-period realised volatility, annualised assuming 365 trading days (crypto never sleeps).
    g["rv_30"] = g["log_return"].rolling(30).std() * np.sqrt(365)
    g.index.name = _KEY
    g.to_parquet(_path(GOLD, symbol, interval))
    return g


def run_pipeline(symbol: str, interval: str = "1d", start: str = "2021-01-01") -> pd.DataFrame:
    """Build bronze, silver and gold end to end for one symbol. Safe to re-run."""
    build_bronze(symbol, interval=interval, start=start)
    build_silver(symbol, interval=interval)
    return build_gold(symbol, interval=interval)
