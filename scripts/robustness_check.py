from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from rl_weighting import Config, features, infer, load_panel, metrics, static_weights, train


def net_returns(weights: np.ndarray, returns: np.ndarray, cost: float) -> np.ndarray:
    prev = np.vstack([np.full(weights.shape[1], 1 / weights.shape[1]), weights[:-1]])
    return (weights * returns).sum(1) - cost * np.abs(weights - prev).sum(1)


def run(panel: str, output: str, returns_path: str | None = None) -> dict:
    factor_ret, ics = load_panel(panel, returns_path)
    x = features(factor_ret, ics)
    n = len(x); train_end, val_end = int(n * .6), int(n * .8)
    if train_end < 120 or n - val_end < 40:
        raise ValueError("稳健性验收至少需要约 200 个有效交易日；正式使用建议三年以上")
    train_ret, train_ic = factor_ret.iloc[:train_end], ics.iloc[:train_end]
    baseline = static_weights(train_ret, train_ic)
    rows = []
    candidates = []
    for seed in (7, 21, 42):
        for epochs in (20, 50, 100):
            for penalty in (.001, .002, .005):
                cfg = Config(seed=seed, epochs=epochs, turnover_penalty=penalty, ic_reward=.02)
                model, _ = train(x[:train_end], train_ret.to_numpy(np.float32), train_ic.to_numpy(np.float32), cfg)
                wv = infer(model, x[train_end:val_end])
                val_raw = factor_ret.iloc[train_end:val_end].to_numpy()
                rl_val = metrics(net_returns(wv, val_raw, .001))["sharpe"]
                base_val = max(metrics(val_raw @ w)["sharpe"] for w in baseline.values())
                score = rl_val - base_val
                candidates.append((score, cfg, model))
                rows.append({"seed": seed, "epochs": epochs, "turnover_penalty": penalty,
                             "validation_sharpe_delta": score})
    _, selected, model = max(candidates, key=lambda z: z[0])
    test_raw = factor_ret.iloc[val_end:].to_numpy()
    wt = infer(model, x[val_end:])
    cost_rows = []
    for cost in (0.0, .0005, .001, .002):
        rl = metrics(net_returns(wt, test_raw, cost))["sharpe"]
        best = max(metrics(test_raw @ w)["sharpe"] for w in baseline.values())
        cost_rows.append({"cost": cost, "rl_sharpe": rl, "best_static_sharpe": best,
                          "improvement": (rl - best) / max(abs(best), 1e-8)})
    seed_deltas = [r["validation_sharpe_delta"] for r in rows if r["epochs"] == selected.epochs and r["turnover_penalty"] == selected.turnover_penalty]
    robust = bool(min(x["improvement"] for x in cost_rows) > 0 and min(seed_deltas) > 0)
    result = {
        "selection_uses_validation_only": True,
        "test_evaluated_after_selection": True,
        "selected_config": selected.__dict__,
        "robust_improvement": robust,
        "deployment_decision": "RL" if robust else "STATIC_FALLBACK",
        "cost_stress": cost_rows,
        "seed_validation_deltas": seed_deltas,
        "note": "15% improvement is an evaluation target, not a guaranteed outcome.",
    }
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(out / "cost_stress.csv", index=False)
    (out / "robustness.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="RL 权重稳健性与部署门槛")
    p.add_argument("--panel", required=True); p.add_argument("--returns")
    p.add_argument("--output", default="outputs/robustness")
    a = p.parse_args(); print(json.dumps(run(a.panel, a.output, a.returns), indent=2))
