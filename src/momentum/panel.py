"""日期 × 股票宽面板的构造和检查。

约定：宽面板的行索引必须恰好等于全市场交易日历（升序、无重复、一天不缺）。
这样 shift(k) 移动 k 行就是移动 k 个全市场交易日；某只股票没有行情的日子是 NaN，
不会被跳过。决策 S0-01、S0-04 的"按全市场交易日计数"靠这条约定实现。
"""

import pandas as pd


def check_calendar(calendar: pd.DatetimeIndex) -> None:
    """交易日历必须是升序、无重复的 DatetimeIndex。"""
    if not isinstance(calendar, pd.DatetimeIndex):
        raise TypeError("calendar 必须是 pd.DatetimeIndex")
    if not calendar.is_monotonic_increasing or not calendar.is_unique:
        raise ValueError("calendar 必须升序且无重复")


def to_wide(
    long_df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    value_col: str,
    date_col: str = "date",
    code_col: str = "code",
) -> pd.DataFrame:
    """长表（每行一只股票一天）转成宽面板，行索引对齐到完整交易日历。

    长表里缺的 (日期, 股票) 在宽面板中为 NaN，不做任何填充。
    长表里出现交易日历之外的日期，或同一 (日期, 股票) 出现多行，直接报错。
    """
    check_calendar(calendar)
    dates = pd.DatetimeIndex(pd.to_datetime(long_df[date_col]))
    outside = dates.difference(calendar)
    if len(outside):
        raise ValueError(f"有 {len(outside)} 个日期不在交易日历内，例如 {outside[:3].tolist()}")
    if long_df.duplicated([date_col, code_col]).any():
        raise ValueError("同一 (日期, 股票) 出现多行")
    wide = (
        long_df.assign(**{date_col: dates})
        .pivot(index=date_col, columns=code_col, values=value_col)
        .reindex(calendar)
        .sort_index(axis=1)
    )
    wide.index.name = date_col
    wide.columns.name = code_col
    return wide


def require_full_calendar(panel: pd.DataFrame, calendar: pd.DatetimeIndex) -> None:
    """面板行索引必须恰好等于交易日历，否则按行 shift 就不是按全市场交易日计数。"""
    check_calendar(calendar)
    if not panel.index.equals(calendar):
        raise ValueError("面板行索引与交易日历不一致；先用 to_wide 对齐到完整交易日历")


def factor_dates(
    calendar: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DatetimeIndex:
    """[start, end] 内的交易日，即因子日 t 的集合（决策 S0-03）。"""
    check_calendar(calendar)
    return calendar[(calendar >= start) & (calendar <= end)]


def require_margin(
    calendar: pd.DatetimeIndex, dates: pd.DatetimeIndex, before: int, after: int
) -> None:
    """交易日历在 dates 之前至少有 before 天、之后至少有 after 天。

    不够时，样本两端的因子或下期收益会全是 NaN，而且不报错，所以这里显式检查。
    """
    check_calendar(calendar)
    first = calendar.get_loc(dates[0])
    last = calendar.get_loc(dates[-1])
    if first < before:
        raise ValueError(f"首个因子日之前只有 {first} 个交易日，需要 {before}")
    if len(calendar) - 1 - last < after:
        raise ValueError(f"末个因子日之后只有 {len(calendar) - 1 - last} 个交易日，需要 {after}")
