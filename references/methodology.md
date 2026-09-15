# 方法说明

状态向量由过去 20 日各因子的 IC 均值、IC 标准差、因子收益相关矩阵，以及因子收益横截面均值与波动组成。Actor 输出 logits，经 softmax 得到非负、和为 1 的权重；Critic 估计折扣回报。

单日奖励为：

```text
reward = weighted_factor_return + ic_reward × weighted_ic - turnover_penalty × L1_weight_change
```

PPO 使用裁剪目标和价值损失，训练时固定 Python、NumPy 和 PyTorch 随机种子。若底层硬件没有确定性实现，PyTorch 会给出警告，报告中应保留运行环境。

静态方案只在训练段估计：等权直接均分；ICIR 使用正向 ICIR 归一化；score 方案使用训练段因子收益夏普的正部归一化。验证段用于配置选择，测试段只运行一次最终比较。
