"""股票池：从含退市股的股票列表出发，按上市日、退市日推出每天谁在上市。

不使用"某天的股票列表"类接口（Baostock 的 query_all_stock 返回当前列表，会引入幸存者偏差，
见决策 S1-01）。
"""

import numpy as np
import pandas as pd

from .config import (
    B_SHARE_PREFIXES,
    CDR_PREFIXES,
    DELIST_PERIOD_MAX_GAP,
    DROPPED_OLD_CODES,
    MIN_LISTING_AGE,
    SAMPLE_END,
    SAMPLE_START,
    STOCK_TYPE,
)
from .panel import check_calendar


def a_share_stocks(basic: pd.DataFrame) -> pd.DataFrame:
    """从 query_stock_basic 的原始结果中取出沪深 A 股，返回 code, code_name, ipoDate, outDate。

    ipoDate、outDate 转成 Timestamp；outDate 为空（未退市）时是 NaT。
    """
    df = basic.copy()
    # 决策 S1-01：只要 type = "1"（股票）；指数、可转债、ETF 都不要
    df = df[df["type"] == STOCK_TYPE]
    # 决策 S0-02：剔除 B 股；沪深 A 股只有 sh./sz. 两个前缀
    df = df[df["code"].str.match(r"^(sh|sz)\.\d{6}$")]
    df = df[~df["code"].str.startswith(B_SHARE_PREFIXES)]
    # 决策 S1-04：剔除存托凭证
    df = df[~df["code"].str.startswith(CDR_PREFIXES)]
    # 决策 S1-05：改代码造成的重复，删掉旧代码
    df = df[~df["code"].isin(DROPPED_OLD_CODES)]

    if df["code"].duplicated().any():
        raise ValueError("股票列表中有重复代码")
    out = df[["code", "code_name"]].copy()
    out["ipoDate"] = pd.to_datetime(df["ipoDate"], errors="raise")
    out["outDate"] = pd.to_datetime(df["outDate"].replace("", None), errors="raise")
    if out["ipoDate"].isna().any():
        raise ValueError("有股票缺上市日 ipoDate")
    bad = out[out["outDate"].notna() & (out["outDate"] <= out["ipoDate"])]
    if len(bad):
        raise ValueError(f"退市日不晚于上市日：{bad['code'].tolist()[:5]}")
    return out.sort_values("code").reset_index(drop=True)


def listed_mask(stocks: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """日期 × 股票的布尔面板：listed(i,d) = ipoDate(i) <= d 且 (outDate(i) 为空 或 d < outDate(i))。

    只用股票列表里的上市日和退市日，不看行情。
    """
    check_calendar(calendar)
    d = calendar.values[:, None]
    ipo = stocks["ipoDate"].values[None, :]
    out = stocks["outDate"].values[None, :]
    # 决策 S1-03：ipoDate <= d < outDate，退市日当天算已退市
    mask = (ipo <= d) & (pd.isna(out) | (d < out))
    return pd.DataFrame(mask, index=calendar, columns=stocks["code"].values)


def stock_pool(
    stocks: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    start: pd.Timestamp = SAMPLE_START,
    end: pd.Timestamp = SAMPLE_END,
) -> pd.DataFrame:
    """股票池：[start, end] 内至少有一个交易日处于上市状态的股票（决策 S0-02、S1-03）。"""
    m = listed_mask(stocks, calendar)
    in_sample = m[(m.index >= start) & (m.index <= end)]
    keep = in_sample.any(axis=0)
    return stocks[stocks["code"].isin(keep[keep].index)].reset_index(drop=True)


def listing_age(stocks: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """age(i,d) = pos(d) - pos(ipoDate(i))，pos 为交易日历下标，上市日当天为 0。

    上市日早于日历第一天的股票，age 记为很大的数（足够老，不受新股规则影响）。
    上市日不在日历内但落在日历范围里时报错（本数据实测没有这种情况）。
    """
    check_calendar(calendar)
    ipo = pd.DatetimeIndex(stocks["ipoDate"])
    inside = ipo >= calendar[0]
    if not ipo[inside].isin(calendar).all():
        raise ValueError("有上市日不是交易日，需要先定怎么数")
    ipo_pos = np.where(inside, calendar.searchsorted(ipo), -(10**6))
    age = np.arange(len(calendar))[:, None] - ipo_pos[None, :]
    return pd.DataFrame(age, index=calendar, columns=stocks["code"].values)


def st_flips(long: pd.DataFrame) -> pd.DataFrame:
    """isST 由 1 变 0 的日子：isST(前一个有行情的交易日) = 1 且 isST(d) = 0。

    long：已只保留上市期内的行（cleaning.listed_rows）。返回 code, date 两列。
    """
    df = long[["code", "date", "isST"]].sort_values(["code", "date"])
    prev = df.groupby("code", sort=False)["isST"].shift(1)
    return df.loc[(prev == "1") & (df["isST"] == "0"), ["code", "date"]].reset_index(drop=True)


def delisting_periods(
    long: pd.DataFrame, stocks: pd.DataFrame, calendar: pd.DatetimeIndex, max_gap: int = DELIST_PERIOD_MAX_GAP
) -> pd.DataFrame:
    """退市整理期（决策 S1-18）：每只股票一行，列 code, start（isST 1→0 那天）, outDate, gap。

    gap = pos(outDate) − pos(start)；pos 为交易日历下标，outDate 不是交易日时取其后第一个交易日。
    只看 outDate <= 日历最后一天的股票；先只保留 0 <= gap <= max_gap 的 1→0，再在其中取最早的一次
    （整个历史上最早的 1→0 可能是早年真实的摘帽，不能直接取它）。
    """
    check_calendar(calendar)
    flips = st_flips(long)
    od = stocks.set_index("code")["outDate"]
    flips["outDate"] = flips["code"].map(od)
    flips = flips[flips["outDate"].notna() & (flips["outDate"] <= calendar[-1])].copy()
    flips["gap"] = calendar.searchsorted(pd.DatetimeIndex(flips["outDate"])) - calendar.get_indexer(
        pd.DatetimeIndex(flips["date"])
    )
    # 决策 S1-18：只在满足 0 <= gap <= 25 的 1→0 里取最早的一次
    hit = flips[(flips["gap"] >= 0) & (flips["gap"] <= max_gap)]
    first = hit.sort_values("date").groupby("code", as_index=False).first()
    return first.rename(columns={"date": "start"})[["code", "start", "outDate", "gap"]]


def delisting_period_mask(periods: pd.DataFrame, codes, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """日期 × 股票布尔面板：t ∈ [start, outDate) 时为真（决策 S1-18）。

    用到 outDate：t 日在整理期内时，交易所已公告终止上市，这个信息 t 日可得（作者的理由，见 S1-18）。
    """
    m = pd.DataFrame(False, index=calendar, columns=pd.Index(codes))
    for code, start, out in zip(periods["code"], periods["start"], periods["outDate"]):
        if code in m.columns:
            m.loc[(calendar >= start) & (calendar < out), code] = True
    return m


def new_stock_mask(stocks: pd.DataFrame, calendar: pd.DatetimeIndex, min_age: int = MIN_LISTING_AGE) -> pd.DataFrame:
    """要剔除的新股样本：age(i,t) < min_age（决策 S1-11）。只用 t 日已知的上市日。"""
    # 决策 S1-11：t 日距 ipoDate 不足 60 个交易日的当天剔除
    return listing_age(stocks, calendar) < min_age
