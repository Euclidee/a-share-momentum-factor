"""下期收益。输入输出都是日期 × 股票宽面板，行索引为完整交易日历。

forward_return：S0-04 的基本公式，不考虑可交易性。
forward_return_raw / forward_return_exec：S1-17（取代 S1-09）的原始版和可实现版。
"""

import numpy as np
import pandas as pd

from .config import RET_END_LAG, RET_START_LAG
from .panel import require_full_calendar


def forward_return(
    price: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    start_lag: int = RET_START_LAG,
    end_lag: int = RET_END_LAG,
) -> pd.DataFrame:
    """t 日的下期收益 R(i,t) = P(i,t+end_lag) / P(i,t+start_lag) - 1。

    price：后复权收盘价面板。t+k 按全市场交易日计数。
    结果挂在 t 日这一行，用于和 t 日因子对齐；它只用 t+start_lag 和 t+end_lag
    两天的价格，不用 t 日及以前的价格。
    任一端价格缺失则结果为 NaN，不填充。
    """
    require_full_calendar(price, calendar)
    if not 0 < start_lag < end_lag:
        raise ValueError("需要 0 < start_lag < end_lag")
    # 决策 S0-04：R(i,t) = P(i,t+6)/P(i,t+1) - 1，h = 5，按全市场交易日计数
    return price.shift(-end_lag) / price.shift(-start_lag) - 1


def _check(panels, calendar, start_lag, end_lag):
    first = panels[0]
    for p in panels:
        require_full_calendar(p, calendar)
        if not p.columns.equals(first.columns):
            raise ValueError("各面板的列（股票）不一致")
    if not 0 < start_lag < end_lag:
        raise ValueError("需要 0 < start_lag < end_lag")


def delist_end_price(
    close: pd.DataFrame, trading: pd.DataFrame, out_date: pd.Series, calendar: pd.DatetimeIndex
) -> pd.DataFrame:
    """每只股票退市前最后一个 tradestatus = 1 那天的位置和收盘价（决策 S1-13）。

    L_i = max{ d < outDate(i) : tradestatus(i,d) = 1 }。
    只对 outDate <= 日历最后一天的股票有值；未退市或在日历之后退市的为 NaN。
    返回 DataFrame，index = 股票，列 pos（L_i 在日历中的下标）、price（P(i, L_i)）。
    """
    _check([close, trading], calendar, 1, 2)
    od = pd.DatetimeIndex(out_date.reindex(close.columns))
    in_data = ~od.isna() & (od <= calendar[-1])
    # 决策 S1-13：只看退市日之前（d < outDate）的行；NaT 比较结果为 False
    before = calendar.values[:, None] < od.values[None, :]
    valid = trading.to_numpy(bool) & before
    has = valid.any(axis=0) & in_data
    T = len(calendar)
    pos = T - 1 - np.argmax(valid[::-1], axis=0)
    price = close.to_numpy(float)[pos, np.arange(close.shape[1])]
    return pd.DataFrame(
        {"pos": np.where(has, pos, np.nan), "price": np.where(has, price, np.nan)},
        index=close.columns,
    )


def forward_return_raw(
    close: pd.DataFrame,
    trading: pd.DataFrame,
    listed: pd.DataFrame,
    delist_px: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    start_lag: int = RET_START_LAG,
    end_lag: int = RET_END_LAG,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """原始版 R_raw(i,t)（决策 S1-17，阶段 2 算 IC 用）。

    - t+1 日 tradestatus != 1 时为 NaN；
    - t+6 日在上市期且 tradestatus = 1：终点为 P(t+6)；
    - t+6 日在上市期且停牌：若之后到退市再没成交（且在日历内退市），终点为 delist_px，否则 NaN；
    - t+6 日已退市：终点为 delist_px（决策 S1-13）；
    - 涨跌停不管。
    close、trading、listed：已只保留上市期内行情的宽面板（trading = tradestatus == "1"）。
    返回 (R_raw, 是否用了退市终点价)。
    """
    _check([close, trading, listed], calendar, start_lag, end_lag)
    T, N = close.shape
    C = close.to_numpy(float)
    TR = trading.to_numpy(bool)
    LS = listed.to_numpy(bool)
    t = np.arange(T)
    s, e = t + start_lag, t + end_lag
    s_in, e_in = (s < T)[:, None], (e < T)[:, None]
    s_c, e_c = np.minimum(s, T - 1), np.minimum(e, T - 1)

    # 决策 S1-17：t+1 停牌（或已不在上市期）时买不进，R 记为 NaN
    buy_ok = s_in & TR[s_c]
    p_start = C[s_c]
    dp = delist_px["price"].to_numpy(float)[None, :]
    dpos = delist_px["pos"].to_numpy(float)[None, :]
    # 决策 S1-13：t+6 已不在上市期（t+1 在上市期，所以只可能是已退市）时用退市前最后成交价
    gone = ~e_in | ~LS[e_c]
    # 决策 S1-17：t+6 停牌且之后到退市再没成交（退市前最后成交日 L_i 早于 t+6），也用退市前最后成交价
    susp_to_delist = e_in & LS[e_c] & ~TR[e_c] & (dpos < e[:, None])
    end_delisted = buy_ok & (gone | susp_to_delist) & np.isfinite(dp)
    # 决策 S1-17：t+6 在上市期且 tradestatus = 1 时终点为 P(t+6)；其余停牌情形记为 NaN；涨跌停不管
    end_normal = buy_ok & e_in & LS[e_c] & TR[e_c]
    if np.any(end_delisted & (dpos < s[:, None])):
        raise AssertionError("退市终点日早于起点日，数据与上市期不一致")
    p_end = np.where(end_delisted, dp, np.where(end_normal, C[e_c], np.nan))
    r = np.where(buy_ok, p_end / p_start - 1, np.nan)
    idx, cols = close.index, close.columns
    return pd.DataFrame(r, index=idx, columns=cols), pd.DataFrame(end_delisted, index=idx, columns=cols)


def _next_true_pos(mask: np.ndarray) -> np.ndarray:
    """nxt[p, j] = min{ q >= p : mask[q, j] }；没有这样的 q 时为行数 T。"""
    T = mask.shape[0]
    pos = np.where(mask, np.arange(T)[:, None], T)
    return np.minimum.accumulate(pos[::-1], axis=0)[::-1]


def forward_return_exec(
    close: pd.DataFrame,
    trading: pd.DataFrame,
    listed: pd.DataFrame,
    up: pd.DataFrame,
    down: pd.DataFrame,
    delist_px: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    start_lag: int = RET_START_LAG,
    end_lag: int = RET_END_LAG,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """可实现版 R_exec(i,t)（决策 S1-17，与 S1-09 相同；阶段 3 分组回测用）。

    - t+1 日停牌或涨停（up，决策 S1-15）时买不进，为 NaN；
    - 终点 E' = 从 t+6 起（含）第一个"在上市期、tradestatus = 1、非跌停（down）"的交易日；
    - 找不到且该股在日历内退市：终点为 delist_px（决策 S1-13）；找不到且没退市：NaN。
    返回 (R_exec, 终点距 t 的交易日数 E' - t（用退市价或 NaN 时为 NaN）, 是否用了退市终点价)。
    """
    _check([close, trading, listed, up, down], calendar, start_lag, end_lag)
    T, N = close.shape
    C = close.to_numpy(float)
    TR = trading.to_numpy(bool)
    LS = listed.to_numpy(bool)
    t = np.arange(T)
    s, e = t + start_lag, t + end_lag
    s_in, e_in = (s < T)[:, None], (e < T)[:, None]
    s_c, e_c = np.minimum(s, T - 1), np.minimum(e, T - 1)

    # 决策 S1-17：t+1 停牌或涨停时买不进，R 记为 NaN
    buy_ok = s_in & TR[s_c] & ~up.to_numpy(bool)[s_c]
    # 决策 S1-17：卖出顺延到 t+6 起第一个非停牌且非跌停的交易日（且仍在上市期）
    sellable = LS & TR & ~down.to_numpy(bool)
    nxt = _next_true_pos(sellable)
    E = np.where(e_in, nxt[e_c], T)
    found = buy_ok & (E < T)
    p_found = C[np.minimum(E, T - 1), np.arange(N)[None, :]]
    dp = delist_px["price"].to_numpy(float)[None, :]
    # 决策 S1-13：退市前一直没有可卖的日子，用退市前最后成交价
    end_delisted = buy_ok & ~found & np.isfinite(dp)
    p_end = np.where(found, p_found, np.where(end_delisted, dp, np.nan))
    r = np.where(buy_ok, p_end / C[s_c] - 1, np.nan)
    lag = np.where(found, E - t[:, None], np.nan)
    idx, cols = close.index, close.columns
    return (
        pd.DataFrame(r, index=idx, columns=cols),
        pd.DataFrame(lag, index=idx, columns=cols),
        pd.DataFrame(end_delisted, index=idx, columns=cols),
    )
