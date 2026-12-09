"""因子评估：每日横截面 IC、IC 序列的统计量。

输入是样本长表（每行一个 (因子日 t, 股票 i)），不依赖宽面板。
"""

import numpy as np
import pandas as pd
from scipy import stats

from .config import IC_MIN_N, IC_SUBSAMPLE_STEP


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else np.nan


def daily_ic(
    sample: pd.DataFrame,
    factor: str = "mom20",
    ret: str = "ret_raw",
    min_n: int = IC_MIN_N,
) -> pd.DataFrame:
    """每个因子日一行：n（当天 factor 与 ret 都非空的股票数）、rank_ic、ic。

    决策 S2-01：RankIC = 当天横截面排名（并列取平均名次）的 Pearson 相关，即 Spearman；
    普通 IC = 原始数值的 Pearson 相关，不去极值、不标准化。
    决策 S2-03：n < min_n 的日子 rank_ic、ic 记为 NaN，skipped = True。
    t 日的 IC 只用 t 日这一行的 factor 和 ret（ret 本身只用 t+1 之后的价格，见 S1-17）。
    """
    d = sample.loc[sample[factor].notna() & sample[ret].notna(), ["date", factor, ret]]
    rows = []
    for t, g in d.groupby("date", sort=True):
        n = len(g)
        if n < min_n:  # 决策 S2-03
            rows.append((t, n, np.nan, np.nan, True))
            continue
        f, r = g[factor].to_numpy(float), g[ret].to_numpy(float)
        # 决策 S2-01：并列取平均名次（rankdata 的 method="average"）
        rank_ic = _pearson(stats.rankdata(f), stats.rankdata(r))
        rows.append((t, n, rank_ic, _pearson(f, r), False))
    out = pd.DataFrame(rows, columns=["date", "n", "rank_ic", "ic", "skipped"])
    # 样本里有、但当天一个可用样本都没有的因子日，也列出来（n = 0，跳过）
    all_days = pd.DatetimeIndex(sorted(sample["date"].unique()))
    out = out.set_index("date").reindex(all_days)
    out["n"] = out["n"].fillna(0).astype(int)
    out["skipped"] = out["skipped"].fillna(True).astype(bool)
    out.index.name = "date"
    return out.reset_index()


def subsample(daily: pd.DataFrame, step: int = IC_SUBSAMPLE_STEP, offset: int = 0) -> pd.DataFrame:
    """按因子日顺序，取下标 j ≡ offset (mod step) 的行（决策 S2-02）。

    daily 须包含全部因子日（含被跳过的日子），这样下标就是交易日历里的因子日序号；
    被跳过的日子留在子序列里、值为 NaN，不顺延到下一天。
    """
    d = daily.sort_values("date").reset_index(drop=True)
    return d.iloc[offset::step].reset_index(drop=True)


def ic_summary(x: pd.Series) -> dict:
    """一条 IC 序列的统计量（决策 S2-02），NaN 不计入。

    mean、std（样本标准差，ddof = 1）、n、IR = mean / std（不年化）、
    t = mean / (std / sqrt(n))、双侧 p 值（自由度 n − 1 的 t 分布）、IC > 0 的比例。
    """
    v = pd.Series(x, dtype=float).dropna().to_numpy()
    n = len(v)
    if n < 2:
        return {"n": n, "mean": np.nan, "std": np.nan, "ir": np.nan, "t": np.nan, "p": np.nan, "pos_ratio": np.nan}
    m, s = v.mean(), v.std(ddof=1)
    t = m / (s / np.sqrt(n))
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    return {"n": n, "mean": m, "std": s, "ir": m / s, "t": t, "p": p, "pos_ratio": float((v > 0).mean())}
