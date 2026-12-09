"""因子计算。输入输出都是日期 × 股票宽面板，行索引为完整交易日历。"""

import pandas as pd

from .config import MIN_TRADE_DAYS, MOM_WINDOW, SUSPEND_WINDOW
from .panel import require_full_calendar
from .tradability import n_trading_days


def mom(price: pd.DataFrame, calendar: pd.DatetimeIndex, window: int = MOM_WINDOW) -> pd.DataFrame:
    """动量因子 MOM(i,t) = P(i,t) / P(i,t-window) - 1。

    price：后复权收盘价面板。t-window 按全市场交易日计数（行索引是完整日历，
    shift(window) 就是往前 window 个交易日）。
    t 日的值只用 t 日和 t-window 日的价格，t 日收盘后可得。
    任一端价格缺失则结果为 NaN，不填充。停牌规则见 mom_with_rules。
    """
    require_full_calendar(price, calendar)
    # 决策 S0-01：MOM20(i,t) = P(i,t)/P(i,t-20) - 1，t-20 按全市场交易日计数
    return price / price.shift(window) - 1


def mom_with_rules(
    price: pd.DataFrame,
    trading: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    window: int = MOM_WINDOW,
    susp_window: int = SUSPEND_WINDOW,
    min_trade_days: int = MIN_TRADE_DAYS,
) -> pd.DataFrame:
    """MOM20 加上停牌规则。trading：tradestatus == "1" 的布尔面板，没有行情的日子为 False。

    只用 <= t 日的 price 和 trading，t 日收盘后可得。
    """
    require_full_calendar(trading, calendar)
    if not trading.columns.equals(price.columns):
        raise ValueError("price 与 trading 的列不一致")
    f = mom(price, calendar, window)
    # 决策 S1-07：t 日 tradestatus != 1 时因子记为 NaN
    f = f.where(trading)
    # 决策 S1-08：[t-19, t] 这 20 个交易日里 tradestatus = 1 的天数 < 15 时记为 NaN
    n = n_trading_days(trading, susp_window)
    return f.where(n >= min_trade_days)
