# 多因子强化学习权重优化

这个项目研究一件事：当不同因子的有效性随市场变化时，能否让权重跟着变，而不是一直沿用固定配比。

程序使用小型 PPO Actor–Critic 网络。每天读取各因子近期 IC、稳定性、相关性和市场概况，输出一组非负且总和为 1 的权重。奖励由组合收益、组合 IC 和换手惩罚组成。最终结果会与等权、ICIR 加权和 score 加权同时比较。

## 输入

最简单的是一张长表：

```text
date,symbol,factor,value,next_return
2024-01-02,000001.SZ,momentum,0.34,0.012
```

也兼容 `skill-factor-blend` 常见目录：每个因子一个 `[date,symbol,factor_value]` CSV/Parquet，另传一张 `[date,symbol,next_return]` 收益表。

## 运行

需要 Python 3.11 或更高版本。

```powershell
python -m pip install -r requirements.txt
python scripts\make_demo_data.py --output data\demo.csv
python scripts\rl_weighting.py train --panel data\demo.csv --epochs 80 --output outputs\rl
```

输出包括 `daily_weights.csv`、`training_log.csv`、`model.pt`、`report.json`、`report.md` 和 `comparison.png`。

正式使用前必须再运行稳健性检查：

```powershell
python scripts\robustness_check.py --panel data\factor_panel.parquet --output outputs\robustness
```

它会用验证段选参数，再对未参与选择的测试段做成本压力测试，并检查不同随机种子的稳定性。若结果为 `STATIC_FALLBACK`，说明动态权重尚不足以替代静态方案。

只有复权收盘价时，可先构造五个基础因子：

```powershell
python scripts\prepare_traditional_factors.py --source data\adjusted_close.parquet --output data\traditional_factors.parquet
```

真实传统因子验收结果见[真实验收记录](references/real-validation.md)。

有新一期真实收益后，可以更新一次模型并生成下一期权重：

```powershell
python scripts\rl_weighting.py online `
  --panel data\updated_panel.csv `
  --checkpoint outputs\rl\model.pt `
  --update-model `
  --output outputs\online
```

## 怎样看 15% 目标

报告字段 `sharpe_improvement_vs_best_static` 使用完全隔离的测试段计算。`passes_15pct_target` 只表示本次数据是否达到目标。它不会被写死为通过，也不能通过反复换随机种子挑出最好结果。

当前随仓库提供的合成样例未达到 15% 目标，且验证集最优配置在测试集上不稳定。该样例用于展示失败保护和自动回退，不作为效果宣传。

仓库附带的 `assets/demo_pretrained.pt` 是合成数据模型，只用于检查模型能否加载和推理。正式使用必须在自己的训练数据上重新训练。

## 验证

```powershell
python -m pytest -q
python -m compileall -q scripts tests
```

方法细节见[方法说明](references/methodology.md)，数据字段见[数据协议](references/data-contract.md)。历史结果不代表未来表现，也不构成投资建议。
