# 数据协议

## 合并长表

必需字段：`date / symbol / factor / value / next_return`。`value` 是当日可用的截面因子值，`next_return` 是下一交易期收益。每个日期、因子至少要有五只股票，因子日度覆盖率至少 80%。

## 因子目录

每个 CSV/Parquet 文件对应一个因子，字段为 `date / symbol / factor_value`，文件名作为因子名。收益表字段为 `date / symbol / next_return`。这与 `skill-factor-blend` 使用的单因子长表兼容。

输入也可以是宽表：`date / symbol / next_return` 之外的数值列会被视为因子。

所有日期应在收益发生前形成。拆分按日期顺序完成，不随机打乱。
