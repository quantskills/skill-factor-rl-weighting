from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build(source: str, output: str, min_history: int = 120) -> pd.DataFrame:
    path = Path(source)
    data = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    required = {"date", "symbol", "close"}
    if not required <= set(data):
        raise ValueError(f"缺少字段: {sorted(required - set(data))}")
    data = data[["date", "symbol", "close"]].copy()
    data["date"] = pd.to_datetime(data["date"].astype(str))
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = data.dropna().sort_values(["symbol", "date"])
    g = data.groupby("symbol", group_keys=False)["close"]
    ret1 = g.pct_change(fill_method=None)
    raw = pd.DataFrame({"date": data.date, "symbol": data.symbol})
    # All signals are shifted one full trading day to make the execution boundary conservative.
    raw["momentum_20"] = g.pct_change(20, fill_method=None).groupby(data.symbol).shift(1)
    raw["momentum_60"] = g.pct_change(60, fill_method=None).groupby(data.symbol).shift(1)
    raw["reversal_5"] = -g.pct_change(5, fill_method=None).groupby(data.symbol).shift(1)
    vol20 = ret1.groupby(data.symbol).rolling(20).std().reset_index(level=0, drop=True)
    raw["lowvol_20"] = -vol20.groupby(data.symbol).shift(1)
    rolling_high = g.rolling(60).max().reset_index(level=0, drop=True)
    drawdown = data.close / rolling_high - 1
    raw["drawdown_60"] = drawdown.groupby(data.symbol).shift(1)
    raw["next_return"] = g.pct_change(fill_method=None).groupby(data.symbol).shift(-1)
    raw = raw.replace([np.inf, -np.inf], np.nan).dropna()
    counts = raw.groupby("symbol").size()
    raw = raw[raw.symbol.isin(counts[counts >= min_history].index)]
    factors = [c for c in raw if c not in {"date", "symbol", "next_return"}]
    panel = raw.melt(id_vars=["date", "symbol", "next_return"], value_vars=factors,
                     var_name="factor", value_name="value")
    out = Path(output); out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
    return panel


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="从复权收盘价构造保守滞后的传统因子面板")
    p.add_argument("--source", required=True); p.add_argument("--output", required=True)
    a = p.parse_args(); result = build(a.source, a.output)
    print({"rows": len(result), "symbols": result.symbol.nunique(), "factors": result.factor.nunique(),
           "start": str(result.date.min().date()), "end": str(result.date.max().date()), "signal_lag_days": 1})
