"""时间对齐测试：用手工构造的小面板检查因子、下期收益、面板对齐。

核心断言：
- 因子 MOM20 在 t 日的值只依赖 <= t 日的价格（改动 t 日之后的价格，t 日及以前的因子不变）。
- 下期收益 R 在 t 日的值只依赖 t+1 日和 t+6 日的价格（改动 <= t 日的价格不影响它）。
- "按全市场交易日计数"：某只股票缺一天行情时，不会跳过那天去取更早的价格。
"""

import numpy as np
import pandas as pd
import pytest

from momentum import config
from momentum.factors import mom
from momentum.panel import factor_dates, require_full_calendar, require_margin, to_wide
from momentum.returns import forward_return

N_DAYS = 40


@pytest.fixture
def calendar() -> pd.DatetimeIndex:
    # 工作日当交易日历即可，测试不关心具体哪天开市
    return pd.bdate_range("2024-01-01", periods=N_DAYS)


@pytest.fixture
def price(calendar) -> pd.DataFrame:
    # A：第 k 天价格 100+k，便于手算；B：随机游走
    rng = np.random.default_rng(0)
    a = 100.0 + np.arange(N_DAYS)
    b = 50.0 * np.exp(np.cumsum(rng.normal(0, 0.02, N_DAYS)))
    return pd.DataFrame({"A": a, "B": b}, index=calendar)


# ---------- 配置和决策一致 ----------


def test_config_matches_decisions():
    assert config.MOM_WINDOW == 20  # S0-01
    assert (config.RET_START_LAG, config.RET_END_LAG, config.HORIZON) == (1, 6, 5)  # S0-04
    assert config.SAMPLE_START == pd.Timestamp("2024-01-01")  # S0-03
    assert config.SAMPLE_END == pd.Timestamp("2025-12-31")
    assert config.FETCH_START == pd.Timestamp("2023-10-01")
    assert config.FETCH_END == pd.Timestamp("2026-02-28")
    assert config.HFQ_BREAK_TOL == 1e-4  # S1-06
    assert (config.SUSPEND_WINDOW, config.MIN_TRADE_DAYS) == (20, 15)  # S1-08
    assert (config.ADJUSTFLAG_HFQ, config.ADJUSTFLAG_RAW) == ("1", "3")  # S1-14
    assert (config.LIMIT_PCT_MAIN, config.LIMIT_PCT_MAIN_ST, config.LIMIT_PCT_GEM_STAR) == (10, 5, 20)  # S1-15
    assert config.GEM_STAR_PREFIXES == ("sz.300", "sz.301", "sz.302", "sh.688")  # S1-15
    assert config.MAIN_BOARD_PREFIXES == ("sh.600", "sh.601", "sh.603", "sh.605", "sz.000", "sz.001", "sz.002", "sz.003")  # S1-15
    assert config.DELIST_PERIOD_MAX_GAP == 25  # S1-18
    assert config.MIN_LISTING_AGE == 60  # S1-11


# ---------- MOM20 ----------


def test_mom20_matches_hand_computation(price, calendar):
    f = mom(price, calendar, window=20)
    # A 在第 25 天：P=125，第 5 天 P=105
    assert f["A"].iloc[25] == pytest.approx(125 / 105 - 1)
    # 前 20 天没有 t-20，必须是 NaN
    assert f.iloc[:20].isna().all().all()
    assert f.iloc[20:].notna().all().all()


def test_mom20_no_lookahead(price, calendar):
    f = mom(price, calendar, window=20)
    for t in [20, 27, 33]:
        perturbed = price.copy()
        perturbed.iloc[t + 1 :] *= 3.0  # 只改 t 日之后的价格
        g = mom(perturbed, calendar, window=20)
        pd.testing.assert_frame_equal(f.iloc[: t + 1], g.iloc[: t + 1])


def test_mom20_depends_only_on_t_and_t_minus_20(price, calendar):
    t = 30
    perturbed = price.copy()
    middle = [i for i in range(N_DAYS) if i not in (t, t - 20)]
    perturbed.iloc[middle] *= 7.0  # 改 t 和 t-20 以外的所有天
    assert mom(perturbed, calendar, 20).iloc[t].equals(mom(price, calendar, 20).iloc[t])


def test_mom20_counts_market_trading_days(price, calendar):
    # B 在第 5 天没有行情（例如停牌没有数据）：第 25 天的 MOM20 应为 NaN，
    # 不能往前跳一天用第 4 天的价格
    p = price.copy()
    p.iloc[5, p.columns.get_loc("B")] = np.nan
    f = mom(p, calendar, 20)
    assert np.isnan(f["B"].iloc[25])
    assert f["B"].iloc[26] == pytest.approx(p["B"].iloc[26] / p["B"].iloc[6] - 1)


def test_mom20_rejects_panel_not_on_full_calendar(price, calendar):
    # 删掉一行后按行 shift 就不再是按全市场交易日计数，必须报错
    with pytest.raises(ValueError):
        mom(price.drop(calendar[10]), calendar, 20)


# ---------- 下期收益 R(t) = P(t+6)/P(t+1) - 1 ----------


def test_forward_return_matches_hand_computation(price, calendar):
    r = forward_return(price, calendar, start_lag=1, end_lag=6)
    # A 在第 10 天：P(16)=116，P(11)=111
    assert r["A"].iloc[10] == pytest.approx(116 / 111 - 1)
    # 最后 6 天没有 t+6，必须是 NaN
    assert r.iloc[-6:].isna().all().all()
    assert r.iloc[:-6].notna().all().all()


def test_forward_return_does_not_use_t_or_earlier(price, calendar):
    r = forward_return(price, calendar, 1, 6)
    for t in [5, 12, 30]:
        perturbed = price.copy()
        perturbed.iloc[: t + 1] *= 5.0  # 只改 <= t 日的价格，含 t 日收盘价
        s = forward_return(perturbed, calendar, 1, 6)
        pd.testing.assert_series_equal(r.iloc[t], s.iloc[t])


def test_forward_return_depends_only_on_t_plus_1_and_t_plus_6(price, calendar):
    t = 12
    perturbed = price.copy()
    others = [i for i in range(N_DAYS) if i not in (t + 1, t + 6)]
    perturbed.iloc[others] *= 9.0
    assert forward_return(perturbed, calendar, 1, 6).iloc[t].equals(
        forward_return(price, calendar, 1, 6).iloc[t]
    )


def test_factor_and_return_windows_do_not_overlap(price, calendar):
    # t 日因子用到的最晚价格是 t 日，t 日收益用到的最早价格是 t+1 日
    t = 25
    f = mom(price, calendar, 20)
    r = forward_return(price, calendar, 1, 6)
    p_late = price.copy()
    p_late.iloc[t + 1 :] *= 2.0
    p_early = price.copy()
    p_early.iloc[: t + 1] *= 2.0
    assert mom(p_late, calendar, 20).iloc[t].equals(f.iloc[t])
    assert forward_return(p_early, calendar, 1, 6).iloc[t].equals(r.iloc[t])


# ---------- 面板对齐 ----------


def test_to_wide_reindexes_to_full_calendar(calendar):
    long_df = pd.DataFrame(
        {
            "date": [calendar[0], calendar[1], calendar[3], calendar[0]],
            "code": ["A", "A", "A", "B"],
            "close": [1.0, 2.0, 4.0, 10.0],
        }
    )
    w = to_wide(long_df, calendar, "close")
    assert w.index.equals(calendar)
    assert list(w.columns) == ["A", "B"]
    assert np.isnan(w.loc[calendar[2], "A"])  # 缺的那天是 NaN，没有被填充
    assert w["B"].notna().sum() == 1
    require_full_calendar(w, calendar)


def test_to_wide_rejects_dates_outside_calendar(calendar):
    long_df = pd.DataFrame(
        {"date": [calendar[0], pd.Timestamp("2024-01-06")], "code": ["A", "A"], "close": [1.0, 2.0]}
    )  # 2024-01-06 是周六，不在日历里
    with pytest.raises(ValueError):
        to_wide(long_df, calendar, "close")


def test_to_wide_rejects_duplicates(calendar):
    long_df = pd.DataFrame(
        {"date": [calendar[0], calendar[0]], "code": ["A", "A"], "close": [1.0, 2.0]}
    )
    with pytest.raises(ValueError):
        to_wide(long_df, calendar, "close")


def test_factor_dates_only_trading_days_in_sample():
    cal = pd.bdate_range("2023-12-25", "2026-01-09")
    d = factor_dates(cal, config.SAMPLE_START, config.SAMPLE_END)
    assert d[0] == pd.Timestamp("2024-01-01")
    assert d[-1] == pd.Timestamp("2025-12-31")
    assert d.isin(cal).all()


def test_require_margin(calendar):
    d = calendar[20:34]  # 之前 20 天，之后 6 天
    require_margin(calendar, d, before=20, after=6)
    with pytest.raises(ValueError):
        require_margin(calendar, d, before=21, after=6)
    with pytest.raises(ValueError):
        require_margin(calendar, d, before=20, after=7)
