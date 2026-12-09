"""研究口径常量。每个常量注明来源决策编号。

改这里的任何值都会改变结果，等于改决策：先在 docs/decisions/ 新建决策文件，再改代码。
"""

import pandas as pd

# 决策 S0-03：因子日 t 的范围（含两端，只取其中的交易日）
SAMPLE_START = pd.Timestamp("2024-01-01")
SAMPLE_END = pd.Timestamp("2025-12-31")

# 决策 S0-03：原始数据拉取范围（前后留余量，由代码按交易日历截取）
FETCH_START = pd.Timestamp("2023-10-01")
FETCH_END = pd.Timestamp("2026-02-28")

# 决策 S0-01：MOM20(i,t) = P(i,t)/P(i,t-20) - 1，按全市场交易日计数
MOM_WINDOW = 20

# 决策 S0-04：h = 5，R(i,t) = P(i,t+6)/P(i,t+1) - 1，按全市场交易日计数
HORIZON = 5
RET_START_LAG = 1
RET_END_LAG = RET_START_LAG + HORIZON  # = 6

# 决策 S1-01：数据源 Baostock；股票列表取 query_stock_basic 中 type = "1"（股票）
STOCK_TYPE = "1"

# 决策 S0-02：剔除 B 股（沪市 900 开头、深市 200 开头）
B_SHARE_PREFIXES = ("sh.900", "sz.200")

# 决策 S1-04：剔除存托凭证（科创板 CDR 代码段 689）
CDR_PREFIXES = ("sh.689",)

# 决策 S1-05：改代码造成的重复，删掉旧代码（sz.300114 → sz.302132）
DROPPED_OLD_CODES = ("sz.300114",)

# 决策 S1-02（已被 S1-14 取代）/ S1-14：后复权日线（adjustflag = "1"），另补拉不复权日线（"3"），字段相同
ADJUSTFLAG_HFQ = "1"
ADJUSTFLAG_RAW = "3"
DAILY_FIELDS = (
    "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"
)

# 决策 S1-06：|preclose(b)/close(b-1) - 1| > HFQ_BREAK_TOL 算后复权断点，断点前价格整体缩放
HFQ_BREAK_TOL = 1e-4

# 决策 S1-08：[t-19, t] 这 20 个交易日里 tradestatus=1 的天数 < 15 时因子记为 NaN（N = 5）
SUSPEND_WINDOW = 20
MIN_TRADE_DAYS = 15

# 决策 S1-15（已被 S1-19 取代，内容沿用）/ S1-19：涨跌停精确判断。阈值 L（百分数，整数），isST 取判断日当天
# 主板非 ST 10%、主板 ST 5%（样本期早于 2026-07-06 新规）；创业板、科创板一律 20%（含 ST）
MAIN_BOARD_PREFIXES = ("sh.600", "sh.601", "sh.603", "sh.605", "sz.000", "sz.001", "sz.002", "sz.003")
GEM_STAR_PREFIXES = ("sz.300", "sz.301", "sz.302", "sh.688")
LIMIT_PCT_MAIN = 10
LIMIT_PCT_MAIN_ST = 5
LIMIT_PCT_GEM_STAR = 20

# 决策 S1-10（已被 S1-15 取代）：后复权 pctChg 近似判断。只留给 S1-15 要求的新旧对比表用
APPROX_LIMIT_PCT_MAIN = 10.0
APPROX_LIMIT_PCT_GEM_STAR = 20.0
APPROX_LIMIT_PCT_ST = 5.0
APPROX_LIMIT_TOL_PCT = 0.5
APPROX_GEM_STAR_PREFIXES = ("sz.300", "sz.301", "sh.688", "sh.689")

# 决策 S1-18（取代 S1-16 的 20）：isST 由 1 变 0 后 pos(outDate) − pos(1→0) ≤ 25，视为退市整理期
# 实测全部 27 次 1→0 的差值在 15~19 之间，没有超过 25 的
DELIST_PERIOD_MAX_GAP = 25

# 决策 S1-11：t 日距上市日不足 60 个交易日（pos(t) - pos(ipoDate) < 60）的当天剔除
MIN_LISTING_AGE = 60

# 决策 S2-03：t 日 MOM20 和 R_raw 都非空的股票数 < 100 时，当天不算 IC
IC_MIN_N = 100

# 决策 S2-02：t 检验和 IR 用每 5 个因子日取一个点的子序列（= 预测期 h，相邻收益区间不重叠）
IC_SUBSAMPLE_STEP = HORIZON

# 决策 S3-01：每个调仓日按 MOM20 分 5 组，第 1 组最低
N_GROUPS = 5
# 决策 S3-02：每 5 个因子日调仓一次，从 d_0 开始（与 S2-02 取点一致）
REBALANCE_STEP = HORIZON
# 决策 S3-04：年化用 242 个交易日；无风险利率记 0
ANNUAL_DAYS = 242
RISK_FREE = 0.0
