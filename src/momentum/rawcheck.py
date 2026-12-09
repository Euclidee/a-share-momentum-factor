"""原始日线的质量检查。只统计、只报告，不改数据，不改变任何研究口径。"""

import numpy as np
import pandas as pd

from .universe import listed_mask

NUMERIC_COLS = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg"]


def to_typed(raw: pd.DataFrame) -> pd.DataFrame:
    """原始字符串表转类型：date 转 Timestamp，数值列空字符串转 NaN；标记列保持字符串。"""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    for c in NUMERIC_COLS:
        if c in df:
            df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="raise")
    return df


def coverage(long: pd.DataFrame, stocks: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """每只股票：行数、上市日（按 S1-03 判定）里缺几行、非上市日有几行、日历外日期、重复行。"""
    listed = listed_mask(stocks, calendar)
    n_listed = listed.sum(axis=0)
    in_cal = long["date"].isin(calendar)
    out = pd.DataFrame(index=stocks["code"].values)
    out["n_rows"] = long.groupby("code").size().reindex(out.index, fill_value=0)
    out["n_listed_days"] = n_listed.reindex(out.index)
    out["n_off_calendar"] = (~in_cal).groupby(long["code"]).sum().reindex(out.index, fill_value=0)
    out["n_dup"] = long.duplicated(["code", "date"]).groupby(long["code"]).sum().reindex(out.index, fill_value=0)

    on_cal = long[in_cal]
    stacked = listed.stack()
    is_listed = pd.Series(
        stacked.reindex(pd.MultiIndex.from_arrays([on_cal["date"], on_cal["code"]])).values,
        index=on_cal.index,
    ).fillna(False).astype(bool)
    rows_on_listed = is_listed.groupby(on_cal["code"]).sum().reindex(out.index, fill_value=0)
    out["n_missing_on_listed"] = out["n_listed_days"] - rows_on_listed
    out["n_rows_not_listed"] = (~is_listed).groupby(on_cal["code"]).sum().reindex(out.index, fill_value=0)
    out.index.name = "code"
    return out


def hfq_consistency(long: pd.DataFrame, tol: float = 1e-6) -> pd.DataFrame:
    """后复权一致性：同一只股票相邻两行，preclose(t) 应等于前一行 close；close/preclose-1 应等于 pctChg/100。

    只看 close、preclose 都非空的行。返回不满足的行（相对误差 > tol）。
    """
    df = long.sort_values(["code", "date"]).copy()
    df["prev_close"] = df.groupby("code")["close"].shift(1)
    ok = df["close"].notna() & df["preclose"].notna()
    a = df[ok & df["prev_close"].notna()]
    rel1 = (a["preclose"] / a["prev_close"] - 1).abs()
    b = df[ok & df["pctChg"].notna()]
    rel2 = (b["close"] / b["preclose"] - 1 - b["pctChg"] / 100).abs()
    bad1 = a.loc[rel1 > tol, ["code", "date", "prev_close", "preclose"]].assign(check="preclose≠前一行close", err=rel1[rel1 > tol])
    bad2 = b.loc[rel2 > tol, ["code", "date", "close", "preclose", "pctChg"]].assign(check="close/preclose-1≠pctChg", err=rel2[rel2 > tol])
    return pd.concat([bad1, bad2], ignore_index=True)


def duplicate_pairs(long: pd.DataFrame) -> pd.DataFrame:
    """按价格序列找疑似同一家公司的两个代码：同一天 close、volume、amount 完全相同算一次匹配。

    只用有成交（volume > 0）的行，停牌行收盘价沿用前一天，容易巧合相同，不算。
    返回 code_a < code_b 的每一对：匹配天数、各自有成交天数、首末匹配日。
    """
    t = long[(long["volume"] > 0) & long["close"].notna() & long["amount"].notna()]
    t = t[["date", "code", "close", "volume", "amount"]]
    n_trade = t.groupby("code").size()
    g = t.groupby(["date", "close", "volume", "amount"])["code"].transform("size")
    t = t[g > 1]
    if t.empty:
        return pd.DataFrame(columns=["code_a", "code_b", "n_match", "n_trade_a", "n_trade_b", "first_match", "last_match"])
    m = t.merge(t, on=["date", "close", "volume", "amount"], suffixes=("_a", "_b"))
    m = m[m["code_a"] < m["code_b"]]
    res = (
        m.groupby(["code_a", "code_b"])["date"]
        .agg(n_match="size", first_match="min", last_match="max")
        .reset_index()
    )
    res["n_trade_a"] = res["code_a"].map(n_trade)
    res["n_trade_b"] = res["code_b"].map(n_trade)
    cols = ["code_a", "code_b", "n_match", "n_trade_a", "n_trade_b", "first_match", "last_match"]
    return res[cols].sort_values("n_match", ascending=False).reset_index(drop=True)
