"""分组回测的测试：手工构造的小样本（决策 S3-01~S3-04）。"""

import numpy as np
import pandas as pd
import pytest

from momentum import config
from momentum.backtest import assign_groups, group_period_returns, nav, perf_stats, rebalance_dates


def test_config_matches_decisions():
    assert config.N_GROUPS == 5  # S3-01
    assert config.REBALANCE_STEP == 5  # S3-02
    assert (config.ANNUAL_DAYS, config.RISK_FREE) == (242, 0.0)  # S3-04


def test_assign_groups_equal_split():
    f = pd.Series(np.arange(10.0))
    assert assign_groups(f).tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    g = assign_groups(pd.Series(np.arange(12.0)))  # 12 只：每组 2~3 只，相差不超过 1
    counts = g.value_counts().sort_index()
    assert counts.max() - counts.min() <= 1 and counts.sum() == 12
    assert g.is_monotonic_increasing


def test_assign_groups_ties_same_group():
    f = pd.Series([1.0, 2, 2, 2, 2, 3, 4, 5, 6, 7])  # 4 个 2 并列，平均名次 3.5 → 组 ceil(5×3.5/10)=2
    g = assign_groups(f)
    assert g.iloc[1:5].nunique() == 1 and g.iloc[1] == 2
    assert g.iloc[0] == 1 and g.iloc[-1] == 5


def test_assign_groups_rejects_nan():
    with pytest.raises(ValueError):
        assign_groups(pd.Series([1.0, np.nan]))


def test_rebalance_dates_every_5th():
    d = pd.bdate_range("2024-01-02", periods=12)
    assert rebalance_dates(d).tolist() == [d[0], d[5], d[10]]
    assert rebalance_dates(d, 5, 3).tolist() == [d[3], d[8]]


def test_group_period_returns_equal_weight():
    d = pd.bdate_range("2024-01-02", periods=6)
    rows = []
    for k in range(10):
        rows.append((d[0], f"s{k}", float(k), 0.01 * k))  # 第 0 天：组 g 收益 = 两只的平均
        rows.append((d[1], f"s{k}", float(k), 9.9))  # 第 1 天不是调仓日，不进结果
    rows.append((d[0], "nanf", np.nan, 0.5))  # 因子为空：不参与
    rows.append((d[0], "nanr", 100.0, np.nan))  # 收益为空：不参与（否则会进第 5 组）
    s = pd.DataFrame(rows, columns=["date", "code", "mom20", "ret_exec"])
    gr, detail = group_period_returns(s, rebalance_dates(d))
    assert list(gr.index) == [d[0], d[5]]
    np.testing.assert_allclose(gr.loc[d[0]].values, [0.005, 0.025, 0.045, 0.065, 0.085])
    assert gr.loc[d[5]].isna().all()  # 那天没有样本
    assert len(detail) == 10 and "nanf" not in set(detail["code"]) and "nanr" not in set(detail["code"])


def test_group_period_returns_no_lookahead():
    # 调仓日 t 的分组只用 t 日的因子：改动其他日子的因子，t 日组收益不变
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2024-01-02", periods=10)
    s = pd.DataFrame(
        [(dd, f"s{k}", rng.normal(), rng.normal(0, 0.05)) for dd in d for k in range(50)],
        columns=["date", "code", "mom20", "ret_exec"],
    )
    a, _ = group_period_returns(s, rebalance_dates(d))
    s2 = s.copy()
    s2.loc[s2["date"] != d[5], "mom20"] = rng.normal(size=(s2["date"] != d[5]).sum())
    b, _ = group_period_returns(s2, rebalance_dates(d))
    pd.testing.assert_series_equal(a.loc[d[5]], b.loc[d[5]])


def test_nav_and_perf_stats_by_hand():
    r = pd.Series([0.10, -0.20, 0.05, 0.10])
    v = nav(r)
    np.testing.assert_allclose(v.values, [1, 1.1, 0.88, 0.924, 1.0164])
    st = perf_stats(r, period_days=5, annual_days=242)
    assert st["days"] == 20
    assert st["ann_ret"] == pytest.approx(1.0164 ** (242 / 20) - 1)
    assert st["ann_vol"] == pytest.approx(r.std(ddof=1) * np.sqrt(242 / 5))
    assert st["sharpe"] == pytest.approx(st["ann_ret"] / st["ann_vol"])
    assert st["max_dd"] == pytest.approx(1 - 0.88 / 1.1)  # 从 1.1 跌到 0.88


def test_max_dd_includes_start():
    # 第一期就亏：回撤从起点 V_0 = 1 算
    st = perf_stats(pd.Series([-0.1, 0.05]))
    assert st["max_dd"] == pytest.approx(0.1)
    assert perf_stats(pd.Series([0.1, 0.1]))["max_dd"] == 0


def test_nav_rejects_nan():
    with pytest.raises(ValueError):
        nav(pd.Series([0.1, np.nan]))
