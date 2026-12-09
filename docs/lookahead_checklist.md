# 未来函数检查清单（S1-2 验收用）

列出本项目里"不小心就会用到未来数据"的地方、代码在哪一行处理的、哪个测试守着它。行号和函数名以 2026-12-08 晚上的代码为准，改代码后要更新。

| # | 容易出错的地方 | 错了会怎样 | 代码位置 | 测试 |
|---|---|---|---|---|
| 1 | 下期收益从 t 日收盘开始算 | t 日因子和 t 日收益共用 P(t)，因子在 t 日收盘后才知道，却拿来预测已经包含 t 日收盘的收益 | src/momentum/returns.py:31，`price.shift(-end_lag) / price.shift(-start_lag)`，start_lag = 1，起点是 t+1；两版收益 forward_return_raw / forward_return_exec 的起点同样是 t+1 | tests/test_alignment.py:test_forward_return_does_not_use_t_or_earlier、test_factor_and_return_windows_do_not_overlap；tests/test_rules.py:test_returns_do_not_use_t_or_earlier |
| 2 | 按单只股票自己的行数往前数 20 天 | 停牌日没有成交，跳过它会让窗口实际跨度变长，而且每只股票的窗口不一样 | src/momentum/factors.py:20 用 `shift(window)`；它按全市场交易日计数，靠 src/momentum/panel.py:to_wide 把行索引对齐到完整交易日历、require_full_calendar 检查 | tests/test_alignment.py:test_mom20_counts_market_trading_days、test_mom20_rejects_panel_not_on_full_calendar |
| 3 | 用"现在还在上市"的股票做全部样本（幸存者偏差） | 漏掉 81 只期间退市的股票；它们最后 20 个交易日涨跌的中位数是 −62.7% | 股票列表用含退市股的 query_stock_basic，按上市日、退市日逐日判断：src/momentum/universe.py:61-62（S1-03）；不用 query_all_stock（只返回当前列表）：src/momentum/universe.py:3 的说明 | tests/test_universe.py:test_listed_mask_no_lookahead、test_stock_pool |
| 4 | 用股票名称判断 ST | 名称是 2026-12 的，拿来判断 2024~2025 年的 ST 状态 | src/momentum/sample.py:59 用日线逐日的 isST 字段（S1-12） | tests/test_rules.py:test_st_uses_daily_field_and_build_sample |
| 5 | 后复权断点修正用到断点之后的信息 | 修正乘数 M(i,d) 用了 d 之后的断点；如果因子用的是价格水平而不是比值，就会泄露未来 | src/momentum/cleaning.py:fix_hfq_breaks；MOM20 和 R 只用两天价格之比，比值里多出的 k 只来自两端之间的断点，后一端不早于它（S1-06） | tests/test_rules.py:test_fix_hfq_breaks_no_lookahead（截掉 t 日之后的数据再修正，t 日及以前的 MOM 不变） |
| 6 | 停牌、新股规则用到 t 日之后的状态 | 例如用"之后会不会停牌"来决定今天的因子 | src/momentum/factors.py:39-43（S1-07、S1-08 只看 [t−19, t]）；src/momentum/universe.py:141（S1-11 只用上市日） | tests/test_rules.py:test_mom_rules_no_lookahead、test_new_stock_mask_boundary |
| 7 | 退市整理期剔除用到 outDate（S1-18，取代 S1-16） | outDate 是将来的日子；如果规则是"outDate 前 N 天一律剔除"，t 日并不知道它会退市 | src/momentum/universe.py:delisting_periods 只在 isST 由 1 变 0、且 pos(outDate) − pos(1→0) ≤ 25 时才剔除，区间从 1→0 那天开始；同一规则识别的首日不判断涨跌停（S1-19）。作者的理由：交易所在整理期开始前已经公告终止上市，t 日这个信息已经公开。没有整理期的退市（面值退市、吸收合并）不剔除 | tests/test_rules.py:test_delisting_period_rule、test_delisting_period_gap_boundary、test_delisting_period_earliest_qualifying_flip、test_first_day_of_delisting_period_not_limit |
| 8 | 分组只用 R_exec 非空的股票（S3-01） | 如果 R_exec 为空的原因要到 t 日之后才知道，用它筛样本就等于提前知道了谁会被剔除 | R_exec 为空只有三种原因：t+1 停牌、t+1 涨停（买不进）、到数据截止都卖不出且未退市（实测 0 个）。前两种在 t+1 收盘买入时就知道，属于"买得进才持有"的执行规则，不是用未来收益挑股票。src/momentum/backtest.py:group_period_returns | tests/test_backtest.py:test_group_period_returns_no_lookahead、test_group_period_returns_equal_weight |

说明：收益本来就用 t+1~t+6 及以后的数据（可实现版的顺延卖出还会更晚），这是预测目标，不算未来函数；要守住的是它不能用到 t 日及以前的数据（第 1 条），以及因子不能用到 t 日之后的数据（第 2、5、6、7 条）。第 8 条是回测样本的筛法。第 7 条依赖"终止上市公告在整理期首日之前已发布"这一事实，代码本身用到了 outDate，这是需要在面试里讲清楚的一点。
