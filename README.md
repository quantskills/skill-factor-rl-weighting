<!-- LIANGSHUYUAN:BADGE:START -->
<div align="center">

[![量枢院](https://img.shields.io/static/v1?label=%E9%87%8F%E6%9E%A2%E9%99%A2&message=Quant+Pivot+Academy&color=0f172a&style=for-the-badge)](https://lsy.quant789.com/)
[![期次](https://img.shields.io/static/v1?label=%E6%9C%9F%E6%AC%A1&message=%E9%87%8F%E6%9E%A2%E9%99%A2%E4%B8%89%E6%9C%9F&color=0e6ba8&style=for-the-badge)](https://github.com/quantskills/LiangShuYuan)
[![成员](https://img.shields.io/static/v1?label=%E9%87%8F%E6%9E%A2%E9%99%A2%E6%88%90%E5%91%98&message=Duzey&color=d97706&style=for-the-badge)](https://lsy.quant789.com/honors)

**🏛️ 量枢院（Quant Pivot Academy）共创成果** · **量枢院三期（2026年8月）** · 编号 `TS-LSY03-009` · 作者：**Duzey**

量枢院是 PandaAI 生态中的 AI 量化研究共建社区 · [🏛️ 量枢院官网](https://lsy.quant789.com/) · [🏆 公开荣誉榜](https://lsy.quant789.com/honors) · [📚 全部往期成果](https://github.com/quantskills/LiangShuYuan) · [🌐 三平台策略展厅](https://quantskills.github.io/LiangShuYuan/)

</div>

---
<!-- LIANGSHUYUAN:BADGE:END -->

# 多因子强化学习权重优化

因子的表现会随市场变化。这个项目用 PPO Actor Critic 模型，根据近期 IC、稳定性、因子相关性和市场概况，逐日生成一组动态权重。权重保持非负，总和为一。

程序会同时计算等权、ICIR 加权和收益质量加权三种静态方案。动态模型只有通过时间外验证、随机种子检查和成本压力测试后才会被推荐。结果不稳定时，报告会明确回退到静态方案。

这里输出的是因子信号的合成权重，不是股票仓位，也不会直接执行交易。

## 输入格式

最简单的输入是一张长表。

```text
date,symbol,factor,value,next_return
2024-01-02,000001.SZ,momentum,0.34,0.012
```

也可以传入因子目录。每个 CSV 或 Parquet 文件包含 `date`、`symbol` 和 `factor_value`，收益文件包含 `date`、`symbol` 和 `next_return`。详细约定见[数据协议](references/data-contract.md)。

`next_return` 必须对应下一交易期收益。程序按时间顺序切分训练、验证和测试区间，不会随机打乱日期。

## 安装

需要 Python 3.11 或更高版本。

```powershell
python -m pip install -r requirements.txt
```

## 训练与比较

```powershell
python scripts\rl_weighting.py train `
  --panel data\factor_panel.parquet `
  --epochs 80 `
  --output outputs\rl
```

运行结束后会生成每日权重、训练日志、模型文件、对比报告和净值图。

正式使用前再运行稳健性检查。

```powershell
python scripts\robustness_check.py `
  --panel data\factor_panel.parquet `
  --output outputs\robustness
```

检查会在验证区间选择配置，再用独立测试区间评价，并改变随机种子、换手惩罚和交易成本。`deployment_decision` 为 `RL` 时可以继续研究动态权重，为 `STATIC_FALLBACK` 时应使用报告中的静态方案。

## 从收盘价生成基础因子

手里只有复权收盘价时，可以先生成 20 日动量、60 日动量、5 日反转、20 日低波动和 60 日回撤五个基础因子。

```powershell
python scripts\prepare_traditional_factors.py `
  --source data\adjusted_close.parquet `
  --output data\traditional_factors.parquet
```

输入至少包含 `date`、`symbol` 和 `close`。生成器会把因子整体滞后一交易日，避免信号与执行时间重叠。

## 每日推理

历史训练完成后，可用最新面板生成下一期权重。

```powershell
python scripts\rl_weighting.py online `
  --panel data\updated_panel.parquet `
  --checkpoint outputs\rl\model.pt `
  --output outputs\online
```

只有新一期真实收益已经落库时，才使用 `--update-model` 更新模型。当前模型和数据应先归档，方便回溯。

## 输出文件

- `daily_weights.csv` 保存测试期每日因子权重
- `report.md` 和 `report.json` 保存方案对比
- `training_log.csv` 保存训练过程
- `model.pt` 保存本次训练模型
- `robustness.json` 给出稳健性结论和使用建议

仓库中的演示模型只用于检查加载和推理流程。正式研究应使用自己的数据重新训练。真实传统因子测试记录见[验收记录](references/real-validation.md)。

## 开发检查

```powershell
python -m pytest -q
python -m compileall -q scripts tests
```

本项目采用 GPL-3.0 许可证。历史结果不代表未来表现。
