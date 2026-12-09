"""清洗：只保留上市期内的行；修正后复权价断点。输入输出都是长表（每行一只股票一天）。"""

import numpy as np
import pandas as pd

from .config import HFQ_BREAK_TOL

PRICE_COLS = ["open", "high", "low", "close", "preclose"]


def listed_rows(long: pd.DataFrame, stocks: pd.DataFrame) -> pd.DataFrame:
    """只保留 listed(i,d) 为真的行。股票列表之外的代码也去掉。"""
    s = stocks.set_index("code")
    ipo = long["code"].map(s["ipoDate"])
    out = long["code"].map(s["outDate"])
    # 决策 S1-03：ipoDate <= d < outDate；退市日当天及之后的行不用（也落实 S1-13）
    keep = ipo.notna() & (long["date"] >= ipo) & (out.isna() | (long["date"] < out))
    return long[keep].reset_index(drop=True)


def _break_factor(df: pd.DataFrame, tol: float) -> tuple[pd.Series, pd.Series]:
    """df 已按 (code, date) 排序。返回每行的 k = preclose / 前一行 close，以及是否断点。"""
    prev = df.groupby("code", sort=False)["close"].shift(1)
    k = df["preclose"] / prev
    # 决策 S1-06：相对误差超过阈值才算断点；k 为 NaN（每只股票第一行）时比较结果为 False
    is_break = (k - 1).abs() > tol
    return k, is_break


def hfq_breaks(long: pd.DataFrame, tol: float = HFQ_BREAK_TOL) -> pd.DataFrame:
    """列出后复权断点：code, date（断点 b 当天）, prev_close, preclose, k。"""
    df = long.sort_values(["code", "date"]).reset_index(drop=True)
    k, is_break = _break_factor(df, tol)
    out = df.loc[is_break, ["code", "date", "preclose"]].copy()
    out.insert(2, "prev_close", df["preclose"][is_break] / k[is_break])
    out["k"] = k[is_break]
    return out.reset_index(drop=True)


def fix_hfq_breaks(long: pd.DataFrame, tol: float = HFQ_BREAK_TOL) -> tuple[pd.DataFrame, pd.DataFrame]:
    """把每个断点之前的价格整体缩放，使序列在断点处接上（决策 S1-06）。

    M(i,d) = 断点 b > d 的 k_b 之积；修正价 = 原价 × M(i,d)。断点当天及之后的价格不变。
    价格水平用到了 d 之后的断点信息，但任意两天价格之比 P(a)/P(b)（a > b）只多出
    (b, a] 内断点的 k，b、a 都不早于这些断点出现的日子，所以因子和收益不会用到未来数据。
    返回 (修正后的长表, 断点清单)。
    """
    df = long.sort_values(["code", "date"]).reset_index(drop=True)
    k, is_break = _break_factor(df, tol)
    f = pd.Series(np.where(is_break, k, 1.0), index=df.index)
    # 组内倒序累乘得到 prod_{r >= d} f_r，再上移一行得到 prod_{r > d} f_r
    rev = f.iloc[::-1].groupby(df["code"].iloc[::-1], sort=False).cumprod().iloc[::-1]
    m = rev.groupby(df["code"], sort=False).shift(-1).fillna(1.0)
    breaks = df.loc[is_break, ["code", "date"]].assign(k=k[is_break]).reset_index(drop=True)
    for c in PRICE_COLS:
        df[c] = df[c] * m
    return df, breaks
