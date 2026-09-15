---
name: factor-rl-weighting
description: Train, validate, and evaluate dynamic long-only factor blend weights with a reproducible PPO actor-critic, then compare them with equal, ICIR, and score-style static blends. Use for historical factor panels and daily factor-weight research; do not use for direct capital allocation or trade execution.
---

# 多因子强化学习权重优化

把因子合成建模为按日决策：状态包含近期 IC、稳定性、因子收益相关性和市场概况，动作是和为 1 的非负因子权重，奖励同时考虑收益、IC 和换手。

## 工作流程

1. 校验因子、标签、日期和股票池口径；同一天的 `next_return` 必须是下一交易期收益。
2. 按时间顺序切成训练 60%、验证 20%、测试 20%，禁止随机打乱或用测试集调参。
3. 在训练段拟合 PPO；权重由 softmax 产生。
4. 静态等权、ICIR 和 score 权重只用训练段估计。
5. 先用验证段选参数，测试段在选定后只评价一次；比较时计入换手成本。
6. 运行多随机种子、参数扰动和成本压力测试。任何一项不稳健时，将静态方案作为默认回退。
7. 如实报告相对最佳静态方案的变化；未达到 15% 时保留失败结论，不重复试验直到偶然通过。

```powershell
python scripts\rl_weighting.py train --panel data\factor_panel.parquet --epochs 80 --output outputs\rl
python scripts\robustness_check.py --panel data\factor_panel.parquet --output outputs\robustness
```

也可直接读取 `skill-factor-blend` 风格的因子目录：

```powershell
python scripts\rl_weighting.py train --panel data\factors --returns data\next_returns.parquet
```

输入格式和时间切分见 [数据协议](references/data-contract.md)，PPO 与奖励定义见 [方法说明](references/methodology.md)。需要从收盘价构造基础因子时运行 `scripts/prepare_traditional_factors.py`；实测结论见 [真实传统因子验收](references/real-validation.md)。

## 边界

- 输出是因子信号的合成权重，不是股票仓位或资金分配。
- `assets/demo_pretrained.pt` 只用合成数据验证加载流程，不能用于真实研究结论。
- 三年回测和 15% 提升是验收目标，不是算法保证；只有用户数据跑出的测试期结果才可用于验收。
- `robustness.json` 给出 `RL` 或 `STATIC_FALLBACK`；生产流程必须服从该门槛。
- 在线更新前先归档旧模型、数据指纹与随机种子；不得用未来收益更新当日动作。
