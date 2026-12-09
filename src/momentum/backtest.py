"""分组回测：分组、每期组收益、净值和绩效指标（决策 S3-01~S3-04）。

输入是样本长表（每行一个 (因子日 t, 股票 i)），不依赖宽面板。
"""

import numpy as np
import pandas as pd
from scipy import stats

from .config import ANNUAL_DAYS, HORIZON, N_GROUPS, REBALANCE_STEP, RISK_FREE


def assign_groups(f: pd.Series, n_groups: int = N_GROUPS) -> pd.Series:
    """一个横截面的组号 1..n_groups（决策 S3-01）。

    r = 升序名次（并列取平均名次），g = ceil(n_groups × r / N)。第 1 组因子最低。
    并列的股票名次相同，因此一定在同一组。
    """
    v = f.to_numpy(float)
    if np.isnan(v).any():
        raise ValueError("分组输入不能有 NaN，先筛掉")
    n = len(v)
    r = stats.rankdata(v)  # 决策 S3-01：并列取平均名次
    g = np.ceil(n_groups * r / n).astype(int)
    return pd.Series(np.clip(g, 1, n_groups), index=f.index)


def rebalance_dates(factor_days: pd.DatetimeIndex, step: int = REBALANCE_STEP, offset: int = 0) -> pd.DatetimeIndex:
    """调仓日：因子日按顺序取下标 j ≡ offset (mod step)（决策 S3-02）。"""
    d = pd.DatetimeIndex(sorted(factor_days))
    return d[offset::step]


def group_period_returns(
    sample: pd.DataFrame,
    dates: pd.DatetimeIndex,
    factor: str = "mom20",
    ret: str = "ret_exec",
    n_groups: int = N_GROUPS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """每个调仓日各组的等权平均收益（决策 S3-01~S3-03）。

    返回 (组收益：index = 调仓日，列 1..n_groups；明细：每个 (调仓日, 股票) 的组号和标记)。
    只用 factor 和 ret 都非空的样本（S3-01）。
    """
    d = sample[sample["date"].isin(dates) & sample[factor].notna() & sample[ret].notna()].copy()
    d["group"] = d.groupby("date")[factor].transform(lambda s: assign_groups(s, n_groups))
    # 决策 S3-03：组内等权
    gr = d.groupby(["date", "group"])[ret].mean().unstack("group").reindex(index=dates, columns=range(1, n_groups + 1))
    gr.index.name = "date"
    return gr, d


def nav(r: pd.Series) -> pd.Series:
    """净值 V_0 = 1，V_j = V_{j−1}(1 + r_j)（决策 S3-04）。返回含起点的序列，长度 P + 1。"""
    r = pd.Series(r, dtype=float)
    if r.isna().any():
        raise ValueError("每期收益不能有 NaN")
    v = np.concatenate([[1.0], np.cumprod(1 + r.to_numpy())])
    return pd.Series(v)


def perf_stats(r: pd.Series, period_days: int = HORIZON, annual_days: int = ANNUAL_DAYS, rf: float = RISK_FREE) -> dict:
    """一条每期收益序列的绩效指标（决策 S3-04）。

    年化收益 = V_P^(242/D) − 1，D = period_days × P；
    年化波动 = std(r, ddof=1) × sqrt(242/period_days)；
    夏普 = (年化收益 − rf) / 年化波动，rf = 0；
    最大回撤 = max_j (1 − V_j / max_{u<=j} V_u)，含起点 V_0 = 1。
    """
    r = pd.Series(r, dtype=float)
    v = nav(r)
    P = len(r)
    D = period_days * P
    ann_ret = v.iloc[-1] ** (annual_days / D) - 1
    ann_vol = r.std(ddof=1) * np.sqrt(annual_days / period_days)
    peak = v.cummax()
    mdd = float((1 - v / peak).max())
    return {
        "periods": P,
        "days": D,
        "final_nav": float(v.iloc[-1]),
        "ann_ret": float(ann_ret),
        "ann_vol": float(ann_vol),
        "sharpe": float((ann_ret - rf) / ann_vol) if ann_vol > 0 else np.nan,
        "max_dd": mdd,
        "mean_period_ret": float(r.mean()),
        "win_ratio": float((r > 0).mean()),
    }
