"""IC 计算的测试：手工构造的小样本表（决策 S2-01、S2-02、S2-03）。"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from momentum import config
from momentum.evaluation import daily_ic, ic_summary, subsample


def _sample(days, n, rng, rho=0.0):
    rows = []
    for d in days:
        f = rng.normal(size=n)
        r = rho * f + rng.normal(size=n)
        rows += [(d, f"s{k:04d}", f[k], r[k]) for k in range(n)]
    return pd.DataFrame(rows, columns=["date", "code", "mom20", "ret_raw"])


def test_config_matches_decisions():
    assert config.IC_MIN_N == 100  # S2-03
    assert config.IC_SUBSAMPLE_STEP == 5  # S2-02


def test_daily_ic_matches_scipy_and_handles_ties():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2024-01-02", periods=3)
    s = _sample(days, 300, rng, rho=0.3)
    # 制造并列：收益四舍五入到 0.5，第 1 天的因子也有并列
    s["ret_raw"] = (s["ret_raw"] * 2).round() / 2
    s.loc[s["date"] == days[0], "mom20"] = s.loc[s["date"] == days[0], "mom20"].round(1)
    ic = daily_ic(s).set_index("date")
    for d in days:
        g = s[s["date"] == d]
        assert ic.loc[d, "rank_ic"] == pytest.approx(stats.spearmanr(g["mom20"], g["ret_raw"]).statistic, abs=1e-12)
        assert ic.loc[d, "ic"] == pytest.approx(stats.pearsonr(g["mom20"], g["ret_raw"]).statistic, abs=1e-12)
        assert ic.loc[d, "n"] == 300


def test_daily_ic_uses_only_rows_with_both_values():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2024-01-02", periods=1)
    s = _sample(days, 200, rng, rho=0.5)
    s.loc[:9, "mom20"] = np.nan
    s.loc[10:14, "ret_raw"] = np.nan
    ic = daily_ic(s)
    assert ic["n"].iloc[0] == 185
    g = s.dropna()
    assert ic["rank_ic"].iloc[0] == pytest.approx(stats.spearmanr(g["mom20"], g["ret_raw"]).statistic)


def test_daily_ic_skips_small_cross_section():
    rng = np.random.default_rng(2)
    days = pd.bdate_range("2024-01-02", periods=3)
    s = _sample(days, 120, rng)
    s = s[~((s["date"] == days[1]) & (s["code"] >= "s0099"))]  # 第 2 天只剩 99 只
    s.loc[s["date"] == days[2], "ret_raw"] = np.nan  # 第 3 天一个可用样本都没有
    ic = daily_ic(s).set_index("date")
    assert ic.loc[days[1], "n"] == 99 and ic.loc[days[1], "skipped"] and np.isnan(ic.loc[days[1], "rank_ic"])
    assert ic.loc[days[2], "n"] == 0 and ic.loc[days[2], "skipped"]
    assert not ic.loc[days[0], "skipped"] and ic.loc[days[0], "n"] == 120
    # 正好 100 只不跳过
    s2 = _sample(days[:1], 100, rng)
    assert not daily_ic(s2)["skipped"].iloc[0]


def test_daily_ic_no_lookahead_across_days():
    # t 日的 IC 只依赖 t 日那一行：改别的日子的数据，t 日 IC 不变
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2024-01-02", periods=4)
    s = _sample(days, 150, rng, rho=0.2)
    base = daily_ic(s).set_index("date")
    s2 = s.copy()
    other = s2["date"] != days[1]
    s2.loc[other, "ret_raw"] = -s2.loc[other, "ret_raw"]
    assert daily_ic(s2).set_index("date").loc[days[1], "rank_ic"] == base.loc[days[1], "rank_ic"]


def test_subsample_every_5th_no_carry_over():
    days = pd.bdate_range("2024-01-02", periods=12)
    d = pd.DataFrame({"date": days, "rank_ic": np.arange(12.0)})
    d.loc[5, "rank_ic"] = np.nan  # 第 5 个被跳过：子序列里留空，不顺延到第 6 个
    sub = subsample(d, 5, 0)
    assert sub["date"].tolist() == [days[0], days[5], days[10]]
    assert np.isnan(sub["rank_ic"].iloc[1])
    assert subsample(d, 5, 2)["date"].tolist() == [days[2], days[7]]


def test_ic_summary_values():
    x = pd.Series([0.02, -0.01, 0.05, np.nan, 0.03])
    r = ic_summary(x)
    v = np.array([0.02, -0.01, 0.05, 0.03])
    assert r["n"] == 4
    assert r["mean"] == pytest.approx(v.mean())
    assert r["std"] == pytest.approx(v.std(ddof=1))
    assert r["ir"] == pytest.approx(v.mean() / v.std(ddof=1))
    assert r["t"] == pytest.approx(v.mean() / (v.std(ddof=1) / 2))
    assert r["p"] == pytest.approx(stats.ttest_1samp(v, 0).pvalue)
    assert r["pos_ratio"] == pytest.approx(0.75)
