"""S1-2 规则的测试：手工构造的小面板。

每条规则测两件事：边界上的取值对不对；t 日的值只依赖 t 日能拿到的数据
（因子：只依赖 <= t 日；收益：只依赖 >= t+1 日，且不依赖 t 日及以前）。
"""

import numpy as np
import pandas as pd
import pytest

from momentum.cleaning import fix_hfq_breaks, hfq_breaks, listed_rows
from momentum.factors import mom, mom_with_rules
from momentum.returns import delist_end_price, forward_return_exec, forward_return_raw
from momentum.sample import build_sample
from momentum.tradability import board_of, limit_down, limit_pct, limit_prices_cents, limit_up, n_trading_days
from momentum.universe import delisting_period_mask, delisting_periods, listing_age, new_stock_mask

T = 40


@pytest.fixture
def cal():
    return pd.bdate_range("2024-01-01", periods=T)


def panel(cal, data: dict, dtype=float):
    return pd.DataFrame({k: np.asarray(v, dtype=dtype) for k, v in data.items()}, index=cal)


def ones(cal, codes, val=True):
    return pd.DataFrame(val, index=cal, columns=codes)


# ---------- S1-06 后复权断点 ----------


def _long(dates, close, preclose, code="A"):
    return pd.DataFrame(
        {
            "date": dates,
            "code": code,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "preclose": preclose,
        }
    )


def test_fix_hfq_breaks_rescale(cal):
    d = cal[:5]
    # 第 3 行（下标 3）之前是"不复权价"，断点处 preclose / 前一行 close = 6
    a = _long(d, [1.0, 1.1, 1.2, 7.0, 7.7], [np.nan, 1.0, 1.1, 7.2, 7.0], "A")
    # B：只有 1e-6 的舍入误差，不算断点
    b = _long(d, [5.0, 5.5, 6.0, 6.6, 7.26], [np.nan, 5.0, 5.5 * (1 + 1e-6), 6.0, 6.6], "B")
    fixed, breaks = fix_hfq_breaks(pd.concat([a, b]))
    assert list(zip(breaks["code"], breaks["date"])) == [("A", d[3])]
    assert breaks["k"].iloc[0] == pytest.approx(6.0)
    fa = fixed[fixed["code"] == "A"]
    np.testing.assert_allclose(fa["close"], [6.0, 6.6, 7.2, 7.0, 7.7])
    # 修正后序列接上：preclose(b) == close(b-1)
    np.testing.assert_allclose(fa["preclose"].iloc[1:].values, fa["close"].iloc[:-1].values)
    pd.testing.assert_frame_equal(
        fixed[fixed["code"] == "B"].reset_index(drop=True), b.reset_index(drop=True), check_dtype=False
    )
    assert len(hfq_breaks(pd.concat([a, b]))) == 1


def test_fix_hfq_breaks_no_lookahead(cal):
    # 两个断点。截断在 t 日之后的数据再修正，t 日及以前的 MOM 不变
    rng = np.random.default_rng(1)
    r = np.exp(rng.normal(0, 0.02, T))
    c = 10 * np.cumprod(r)
    pre = np.r_[np.nan, c[:-1]]
    c2 = c.copy()
    c2[:15] /= 3.0  # 第 15 行之前缩小 3 倍，断点在 15
    c2[:30] /= 2.0  # 第 30 行之前再缩小 2 倍，断点在 30
    pre2 = pre.copy()
    pre2[1:] = np.r_[c[:-1]]
    pre2[1:30] /= 2.0
    pre2[1:15] /= 3.0
    pre2[15] = c[14] / 2.0  # 断点当天的 preclose 用断点之后的口径
    pre2[30] = c[29]
    full = _long(cal, c2, pre2)
    f_full = mom(fixed_close(full, cal), cal, 5)
    for t in [10, 20, 32]:
        part = full[full["date"] <= cal[t]]
        f_part = mom(fixed_close(part, cal), cal, 5)
        pd.testing.assert_series_equal(f_full["A"].iloc[: t + 1], f_part["A"].iloc[: t + 1])
    # 修正后与真实序列只差一个常数倍
    np.testing.assert_allclose(fixed_close(full, cal)["A"].values / c, 1.0)


def fixed_close(long, cal):
    fixed, _ = fix_hfq_breaks(long)
    return fixed.pivot(index="date", columns="code", values="close").reindex(cal)


# ---------- S1-07 / S1-08 因子停牌规则 ----------


def test_mom_rules_t_suspended(cal):
    p = panel(cal, {"A": 100 + np.arange(T)})
    tr = ones(cal, ["A"])
    tr.iloc[30, 0] = False
    f = mom_with_rules(p, tr, cal)
    assert np.isnan(f["A"].iloc[30])
    assert f["A"].iloc[31] == pytest.approx(131 / 111 - 1)


def test_mom_rules_window_counts_t_minus_19_to_t(cal):
    p = panel(cal, {"A": 100 + np.arange(T), "B": 100 + np.arange(T), "C": 100 + np.arange(T)})
    tr = ones(cal, ["A", "B", "C"])
    t = 35
    tr.iloc[t - 19 : t - 14, 0] = False  # A：[t-19, t] 里停 5 天，交易 15 天，保留
    tr.iloc[t - 19 : t - 13, 1] = False  # B：停 6 天，交易 14 天，剔除
    tr.iloc[t - 20, 2] = False  # C：只有 t-20 停牌，不在 [t-19, t] 里，保留
    f = mom_with_rules(p, tr, cal)
    n = n_trading_days(tr, 20)
    assert n.iloc[t].tolist() == [15, 14, 20]
    assert f["A"].iloc[t] == pytest.approx(p["A"].iloc[t] / p["A"].iloc[t - 20] - 1)
    assert np.isnan(f["B"].iloc[t])
    assert f["C"].iloc[t] == pytest.approx(p["C"].iloc[t] / p["C"].iloc[t - 20] - 1)
    # 前 19 行凑不满 20 天，记为 NaN
    assert f.iloc[:20].isna().all().all()


def test_mom_rules_no_lookahead(cal):
    rng = np.random.default_rng(2)
    p = panel(cal, {"A": 50 * np.exp(np.cumsum(rng.normal(0, 0.02, T))), "B": 30 + np.arange(T)})
    tr = ones(cal, ["A", "B"])
    tr.iloc[[22, 23, 27], 0] = False
    f = mom_with_rules(p, tr, cal)
    for t in [24, 29, 33]:
        p2, tr2 = p.copy(), tr.copy()
        p2.iloc[t + 1 :] *= 4.0
        tr2.iloc[t + 1 :] = False
        pd.testing.assert_frame_equal(f.iloc[: t + 1], mom_with_rules(p2, tr2, cal).iloc[: t + 1])


# ---------- S1-15 涨跌停精确判断 ----------


def test_limit_pct_by_board_and_st(cal):
    codes = ["sh.600000", "sz.000001", "sz.002001", "sz.300001", "sz.301001", "sz.302132", "sh.688001"]
    st = ones(cal[:2], codes, False)
    st.iloc[1, :] = True  # 第 2 天全部为 ST
    L = limit_pct(st)
    assert L.iloc[0].tolist() == [10, 10, 10, 20, 20, 20, 20]  # sz.302 是创业板
    assert L.iloc[1].tolist() == [5, 5, 5, 20, 20, 20, 20]  # 主板 ST 5%，创业板/科创板 ST 仍 20%


def test_limit_pct_unknown_prefix_raises(cal):
    # 不认识的前缀（这里是 CDR sh.689、北交所 bj.、B 股 sh.900）必须报错，不能默认按主板处理
    for code in ["sh.689009", "bj.830799", "sh.900901", "sz.200002"]:
        with pytest.raises(ValueError):
            limit_pct(ones(cal[:1], ["sh.600000", code], False))
    with pytest.raises(ValueError):
        board_of("sh.604000")  # 沪市 604 号段不在主板前缀表里


def test_limit_price_rounding_half_up(cal):
    d = cal[:6]
    # 前收盘（元）与阈值：涨停价 = pre × (1+L)，跌停价 = pre × (1−L)，四舍五入到分
    pre = panel(d, {"A": [10.05, 10.15, 3.33, 7.25, 11.11, 0.85]})
    L = pd.DataFrame({"A": [10, 10, 10, 5, 20, 5]}, index=d)
    up, down = limit_prices_cents(pre, L)
    # 10.05×1.1 = 11.055 → 11.06（Python round(11.055, 2) 会得到 11.05 或 11.06，不可靠）
    # 10.15×0.9 = 9.135 → 9.14；3.33×1.1 = 3.663 → 3.66；3.33×0.9 = 2.997 → 3.00
    # 7.25×1.05 = 7.6125 → 7.61；7.25×0.95 = 6.8875 → 6.89
    # 11.11×1.2 = 13.332 → 13.33；11.11×0.8 = 8.888 → 8.89；0.85×1.05 = 0.8925 → 0.89；0.85×0.95 = 0.8075 → 0.81
    assert up["A"].tolist() == [1106, 1117, 366, 761, 1333, 89]
    assert down["A"].tolist() == [905, 914, 300, 689, 889, 81]
    # 与 Decimal 的 ROUND_HALF_UP 逐个对照
    from decimal import ROUND_HALF_UP, Decimal

    for p_, l_, u_, d_ in zip(pre["A"], L["A"], up["A"], down["A"]):
        pd_ = Decimal(f"{p_:.4f}")
        assert int((pd_ * (100 + l_) / 100).quantize(Decimal("0.01"), ROUND_HALF_UP) * 100) == u_
        assert int((pd_ * (100 - l_) / 100).quantize(Decimal("0.01"), ROUND_HALF_UP) * 100) == d_


def test_limit_up_down_exact(cal):
    d = cal[:5]
    pre = panel(d, {"A": [10.00, 10.00, 10.00, 10.00, 10.00]})
    close = panel(d, {"A": [11.00, 10.99, 9.00, 9.01, 11.00]})
    tr = ones(d, ["A"])
    tr.iloc[4, 0] = False  # 停牌日：收盘价沿用，不算涨停
    L = pd.DataFrame({"A": [10] * 5}, index=d)
    up_c, down_c = limit_prices_cents(pre, L)
    assert limit_up(close, up_c, tr)["A"].tolist() == [True, False, False, False, False]
    assert limit_down(close, down_c, tr)["A"].tolist() == [False, False, True, False, False]
    # 价格小数位异常（不是分的整数倍）时报错，不静默舍入
    with pytest.raises(ValueError):
        limit_up(panel(d, {"A": [11.005] * 5}), up_c, tr)


# ---------- S1-17（取代 S1-09）/ S1-13 下期收益 ----------


def _ret_setup(cal):
    codes = ["A", "B", "C", "D"]
    close = panel(cal, {c: 100 + np.arange(T) + 10 * k for k, c in enumerate(codes)})
    tr = ones(cal, codes)
    listed = ones(cal, codes)
    up = ones(cal, codes, False)
    down = ones(cal, codes, False)
    out = pd.Series(pd.NaT, index=codes, dtype="datetime64[ns]")
    return close, tr, listed, up, down, out


def test_ret_raw_rules(cal):
    close, tr, listed, up, down, out = _ret_setup(cal)
    t = 10
    tr.iloc[t + 1, 0] = False  # A：t+1 停牌 → NaN
    tr.iloc[t + 6, 1] = False  # B：t+6 停牌 → NaN
    up.iloc[t + 1, 2] = True  # C：t+1 涨停，原始版保留
    down.iloc[t + 6, 3] = True  # D：t+6 跌停，原始版保留
    dpx = delist_end_price(close, tr, out, cal)
    r, used = forward_return_raw(close, tr, listed, dpx, cal)
    assert np.isnan(r["A"].iloc[t]) and np.isnan(r["B"].iloc[t])
    assert r["C"].iloc[t] == pytest.approx(close["C"].iloc[t + 6] / close["C"].iloc[t + 1] - 1)
    assert r["D"].iloc[t] == pytest.approx(close["D"].iloc[t + 6] / close["D"].iloc[t + 1] - 1)
    assert not used.values.any()
    assert r.iloc[-6:].isna().all().all()  # 日历末尾没有 t+6


def test_ret_raw_delist(cal):
    close, tr, listed, up, down, out = _ret_setup(cal)
    # A 在第 20 个交易日退市：第 20 行起不在上市期；第 18、19 行停牌，最后成交在第 17 行
    out["A"] = cal[20]
    listed.iloc[20:, 0] = False
    tr.iloc[18:, 0] = False
    close.iloc[20:, 0] = np.nan
    dpx = delist_end_price(close, tr, out, cal)
    assert dpx.loc["A", "pos"] == 17
    r, used = forward_return_raw(close, tr, listed, dpx, cal)
    t = 14  # t+6 = 20 已退市，t+1 = 15 在交易
    assert used["A"].iloc[t]
    assert r["A"].iloc[t] == pytest.approx(close["A"].iloc[17] / close["A"].iloc[15] - 1)
    # S1-17：t = 13 时 t+6 = 19 停牌，之后到退市（20）再没成交 → 用退市前最后成交价（第 17 行）
    assert used["A"].iloc[13]
    assert r["A"].iloc[13] == pytest.approx(close["A"].iloc[17] / close["A"].iloc[14] - 1)
    assert np.isnan(r["A"].iloc[18])  # t+1 = 19 停牌 → NaN
    assert np.isnan(r["A"].iloc[19])  # t+1 = 20 已退市 → NaN


def test_ret_raw_suspended_until_delist(cal):
    # S1-17 的边界：t+6 停牌后又复牌 → 仍是 NaN；t+6 停牌后一直到退市不再成交 → 退市终点价；
    # 没有退市的股票 t+6 停牌 → NaN
    close, tr, listed, up, down, out = _ret_setup(cal)
    out["A"] = cal[30]
    listed.iloc[30:, 0] = False
    tr.iloc[30:, 0] = False
    close.iloc[30:, 0] = np.nan
    tr.iloc[16:18, 0] = False  # A：16、17 停牌，18 复牌
    tr.iloc[25:30, 0] = False  # A：25~29 停牌直到退市，最后成交在 24
    tr.iloc[16, 1] = False  # B：不退市，t+6 = 16 停牌
    dpx = delist_end_price(close, tr, out, cal)
    assert dpx.loc["A", "pos"] == 24
    r, used = forward_return_raw(close, tr, listed, dpx, cal)
    assert np.isnan(r["A"].iloc[10]) and not used["A"].iloc[10]  # t+6 = 16 停牌，18 复牌 → NaN
    assert used["A"].iloc[19]  # t+6 = 25 停牌直到退市
    assert r["A"].iloc[19] == pytest.approx(close["A"].iloc[24] / close["A"].iloc[20] - 1)
    assert np.isnan(r["B"].iloc[10]) and not used["B"].iloc[10]


def test_delist_price_ignores_rows_on_or_after_outdate(cal):
    close, tr, listed, up, down, out = _ret_setup(cal)
    out["A"] = cal[20]
    tr.iloc[18:20, 0] = False  # 18、19 停牌；20 及以后 tradestatus 仍为真，但已退市，不能用
    dpx = delist_end_price(close, tr, out, cal)
    assert dpx.loc["A", "pos"] == 17
    assert dpx.loc["A", "price"] == close["A"].iloc[17]
    assert dpx.loc[["B", "C", "D"], "pos"].isna().all()


def test_ret_exec_rules(cal):
    close, tr, listed, up, down, out = _ret_setup(cal)
    t = 10
    up.iloc[t + 1, 0] = True  # A：t+1 涨停 → 买不进 → NaN
    down.iloc[t + 6, 1] = True  # B：t+6 跌停 → 顺延到 t+7
    tr.iloc[t + 6, 2] = False  # C：t+6 停牌、t+7 跌停 → 顺延到 t+8
    down.iloc[t + 7, 2] = True
    down.iloc[t + 6 :, 3] = True  # D：之后一直跌停，又没退市 → NaN
    dpx = delist_end_price(close, tr, out, cal)
    r, lag, used = forward_return_exec(close, tr, listed, up, down, dpx, cal)
    assert np.isnan(r["A"].iloc[t])
    assert lag["B"].iloc[t] == 7
    assert r["B"].iloc[t] == pytest.approx(close["B"].iloc[t + 7] / close["B"].iloc[t + 1] - 1)
    assert lag["C"].iloc[t] == 8
    assert r["C"].iloc[t] == pytest.approx(close["C"].iloc[t + 8] / close["C"].iloc[t + 1] - 1)
    assert np.isnan(r["D"].iloc[t]) and not used["D"].iloc[t]
    # 正常样本：终点就是 t+6
    assert lag["B"].iloc[t + 2] == 6


def test_ret_exec_delist_fallback(cal):
    close, tr, listed, up, down, out = _ret_setup(cal)
    out["A"] = cal[20]
    listed.iloc[20:, 0] = False
    tr.iloc[20:, 0] = False
    close.iloc[20:, 0] = np.nan
    down.iloc[16:20, 0] = True  # 16~19 连续跌停，到退市都卖不出
    dpx = delist_end_price(close, tr, out, cal)
    assert dpx.loc["A", "pos"] == 19  # 跌停日也有成交，最后成交日是 19
    r, lag, used = forward_return_exec(close, tr, listed, up, down, dpx, cal)
    t = 12  # t+6 = 18 跌停，之后到退市都没有可卖的日子
    assert used["A"].iloc[t] and np.isnan(lag["A"].iloc[t])
    assert r["A"].iloc[t] == pytest.approx(close["A"].iloc[19] / close["A"].iloc[13] - 1)
    t = 8  # t+6 = 14 可卖
    assert lag["A"].iloc[t] == 6 and not used["A"].iloc[t]


def test_returns_do_not_use_t_or_earlier(cal):
    close, tr, listed, up, down, out = _ret_setup(cal)
    rng = np.random.default_rng(3)
    close *= np.exp(rng.normal(0, 0.03, close.shape))
    tr.iloc[[5, 12, 17], 1] = False
    down.iloc[[16, 17, 18], 2] = True
    up.iloc[[9, 11], 3] = True
    dpx = delist_end_price(close, tr, out, cal)
    raw, _ = forward_return_raw(close, tr, listed, dpx, cal)
    ex, lag, _ = forward_return_exec(close, tr, listed, up, down, dpx, cal)
    for t in [6, 10, 15]:
        c2, tr2, up2, dn2 = close.copy(), tr.copy(), up.copy(), down.copy()
        c2.iloc[: t + 1] *= 5.0
        tr2.iloc[: t + 1] = ~tr2.iloc[: t + 1]
        up2.iloc[: t + 1] = True
        dn2.iloc[: t + 1] = True
        raw2, _ = forward_return_raw(c2, tr2, listed, dpx, cal)
        ex2, lag2, _ = forward_return_exec(c2, tr2, listed, up2, dn2, dpx, cal)
        pd.testing.assert_series_equal(raw.iloc[t], raw2.iloc[t])
        pd.testing.assert_series_equal(ex.iloc[t], ex2.iloc[t])
        pd.testing.assert_series_equal(lag.iloc[t], lag2.iloc[t])


# ---------- S1-16 退市整理期 ----------


def _period_long(cal, code, st, n=None):
    n = n or len(st)
    return pd.DataFrame({"date": cal[:n], "code": code, "isST": st[:n]})


def test_delisting_period_rule(cal):
    # A：第 10 天 isST 1→0，第 30 天退市（gap 20）→ 整理期 [10, 30)
    # B：第 4 天 1→0，第 30 天退市（gap 26 > 25）→ 不算
    # C：第 12 天 1→0 又在 14 天戴回、第 25 天再 1→0，第 40 天之后才退市（不在日历内）→ 不算
    # D：从不戴帽，第 30 天退市（面值退市、吸收合并这类）→ 不算
    st_a = ["1"] * 10 + ["0"] * 20
    st_b = ["1"] * 4 + ["0"] * 26
    st_c = ["1"] * 12 + ["0"] * 2 + ["1"] * 11 + ["0"] * 15
    st_d = ["0"] * 30
    long = pd.concat([_period_long(cal, "A", st_a), _period_long(cal, "B", st_b), _period_long(cal, "C", st_c), _period_long(cal, "D", st_d)])
    stocks = pd.DataFrame(
        {
            "code": ["A", "B", "C", "D"],
            "ipoDate": [pd.Timestamp("2000-01-04")] * 4,
            "outDate": [cal[30], cal[30], pd.Timestamp("2030-01-02"), cal[30]],
        }
    )
    periods = delisting_periods(long, stocks, cal)
    assert periods["code"].tolist() == ["A"]
    assert periods["start"].iloc[0] == cal[10] and periods["gap"].iloc[0] == 20
    m = delisting_period_mask(periods, stocks["code"], cal)
    assert not m["A"].iloc[9] and m["A"].iloc[10] and m["A"].iloc[29] and not m["A"].iloc[30]
    assert not m[["B", "C", "D"]].values.any()


def test_delisting_period_gap_boundary():
    # S1-18：gap = 25 算，gap = 26 不算
    cal = pd.bdate_range("2024-01-01", periods=60)
    e = ["1"] * 4 + ["0"] * 36  # 4 → 30，gap 26
    f = ["1"] * 5 + ["0"] * 35  # 5 → 30，gap 25
    long = pd.concat([_period_long(cal, "E", e), _period_long(cal, "F", f)])
    stocks = pd.DataFrame({"code": ["E", "F"], "ipoDate": [pd.Timestamp("2000-01-04")] * 2, "outDate": [cal[30], cal[30]]})
    p = delisting_periods(long, stocks, cal).set_index("code")
    assert "E" not in p.index
    assert p.loc["F", "gap"] == 25


def test_delisting_period_earliest_qualifying_flip():
    # S1-18：早年真实摘帽（1→0 后很久才退市）不能被选中，只在 gap <= 25 的 1→0 里取最早
    cal = pd.bdate_range("2024-01-01", periods=80)
    # 第 3 天摘帽（1→0），第 20 天又戴帽，第 52 天 1→0 进入整理期，第 70 天退市
    st = ["1"] * 3 + ["0"] * 17 + ["1"] * 32 + ["0"] * 18
    long = _period_long(cal, "G", st)
    stocks = pd.DataFrame({"code": ["G"], "ipoDate": [pd.Timestamp("2000-01-04")], "outDate": [cal[70]]})
    p = delisting_periods(long, stocks, cal)
    assert p["start"].tolist() == [cal[52]] and p["gap"].tolist() == [18]
    m = delisting_period_mask(p, ["G"], cal)
    assert not m["G"].iloc[3:52].any() and m["G"].iloc[52:70].all() and not m["G"].iloc[70:].any()


# ---------- S1-11 新股 ----------


def test_new_stock_mask_boundary():
    cal = pd.bdate_range("2024-01-01", periods=80)
    stocks = pd.DataFrame(
        {
            "code": ["NEW", "OLD"],
            "ipoDate": [cal[3], pd.Timestamp("2010-01-04")],
            "outDate": [pd.NaT, pd.NaT],
        }
    )
    age = listing_age(stocks, cal)
    assert age["NEW"].iloc[3] == 0  # 上市日当天 age = 0
    m = new_stock_mask(stocks, cal, 60)
    assert m["NEW"].iloc[3 + 59]  # age 59：剔除
    assert not m["NEW"].iloc[3 + 60]  # age 60：保留
    assert not m["OLD"].any()


# ---------- 整体：build_sample ----------


def _raw_long(cal, code, close, status=None, st=None, high=None, low=None, pct=None):
    n = len(close)
    close = np.asarray(close, float)
    pre = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "date": cal[:n],
            "code": code,
            "open": close,
            "high": close if high is None else high,
            "low": close if low is None else low,
            "close": close,
            "preclose": pre,
            "pctChg": (close / pre - 1) * 100 if pct is None else pct,
            "tradestatus": ["1"] * n if status is None else status,
            "isST": ["0"] * n if st is None else st,
        }
    )


def test_st_uses_daily_field_and_build_sample(cal):
    n = T
    st = ["0"] * n
    st[30] = "1"  # 只有第 30 天是 ST
    a = _raw_long(cal, "sh.600001", 100 + np.arange(n), st=st)
    b = _raw_long(cal, "sz.000002", 50 + 0.5 * np.arange(n))
    stocks = pd.DataFrame(
        {
            "code": ["sh.600001", "sz.000002"],
            "code_name": ["ST甲", "乙"],  # 名称里有 ST，但只看日线 isST
            "ipoDate": [pd.Timestamp("2000-01-04")] * 2,
            "outDate": [pd.NaT, pd.NaT],
        }
    )
    fd = cal[25:34]
    long = pd.concat([a, b])
    sample, extra = build_sample(long, stocks, cal, fd, long)  # 测试数据的价格都是整分，后复权=不复权
    assert len(extra["breaks"]) == 0
    s = sample.set_index(["date", "code"])
    assert s.loc[(cal[30], "sh.600001"), "excluded_st"]
    assert np.isnan(s.loc[(cal[30], "sh.600001"), "mom20"])
    assert s.loc[(cal[29], "sh.600001"), "mom20"] == pytest.approx(129 / 109 - 1)
    assert not s["excluded_st"].xs("sz.000002", level="code").any()
    assert s.loc[(cal[27], "sz.000002"), "ret_raw"] == pytest.approx((50 + 0.5 * 33) / (50 + 0.5 * 28) - 1)
    assert len(sample) == 2 * len(fd)


def test_build_sample_limit_and_delist_period(cal):
    # 主板股：第 30 天按不复权前收盘 10.00 涨停到 11.00；后复权价是它的 3 倍（涨停判断只看不复权）
    raw_close = np.full(T, 10.0)
    raw_close[30:] = 11.0
    a_raw = _raw_long(cal, "sh.600001", raw_close)
    a_hfq = _raw_long(cal, "sh.600001", raw_close * 3)
    # 退市股：第 36 天 isST 1→0，第 38 天退市 → [36, 38) 剔除
    st = ["1"] * 36 + ["0"] * 4
    b_raw = _raw_long(cal, "sz.000002", 5 + 0.01 * np.arange(T), st=st)
    stocks = pd.DataFrame(
        {
            "code": ["sh.600001", "sz.000002"],
            "code_name": ["甲", "乙"],
            "ipoDate": [pd.Timestamp("2000-01-04")] * 2,
            "outDate": [pd.NaT, cal[38]],
        }
    )
    fd = cal[25:38]
    sample, extra = build_sample(pd.concat([a_hfq, b_raw]), stocks, cal, fd, pd.concat([a_raw, b_raw]))
    s = sample.set_index(["date", "code"])
    assert s.loc[(cal[29], "sh.600001"), "buy_limit_up"]  # t+1 = 30 涨停
    assert np.isnan(s.loc[(cal[29], "sh.600001"), "ret_exec"])
    assert s.loc[(cal[29], "sh.600001"), "ret_raw"] == pytest.approx(0.0)  # 原始版保留：11×3 / (11×3) − 1
    assert extra["delist_periods"]["code"].tolist() == ["sz.000002"]
    assert s.loc[(cal[36], "sz.000002"), "excluded_delist_period"]
    assert np.isnan(s.loc[(cal[36], "sz.000002"), "mom20"])
    assert not s.loc[(cal[35], "sz.000002"), "excluded_delist_period"]
    # S1-19：整理期首日（第 36 天）不判断涨跌停
    assert extra["limit_panels"]["first_day"].at[cal[36], "sz.000002"]
    assert not extra["limit_panels"]["up"].loc[cal[36]].any() and not extra["limit_panels"]["down"].loc[cal[36]].any()
    # 后复权与不复权的行对不上时报错
    with pytest.raises(ValueError):
        build_sample(pd.concat([a_hfq, b_raw]), stocks, cal, fd, a_raw)


def test_listed_rows_drops_outdate_rows(cal):
    a = _raw_long(cal, "A", 10 + np.arange(T))
    stocks = pd.DataFrame({"code": ["A"], "ipoDate": [cal[2]], "outDate": [cal[30]]})
    kept = listed_rows(a, stocks)
    assert kept["date"].min() == cal[2] and kept["date"].max() == cal[29]

def test_first_day_of_delisting_period_not_limit(cal):
    # S1-19：整理期首日收盘价恰好等于按 10% 算的跌停价，仍不算跌停，可以卖出
    n = T
    raw_close = np.full(n, 10.0)
    raw_close[30] = 9.0  # 第 30 天：前收 10.00，收盘 9.00 = 按 10% 算的跌停价
    raw_close[31:] = 9.0
    st = ["1"] * 30 + ["0"] * 10  # 第 30 天 isST 1→0（进入整理期）
    a = _raw_long(cal, "sz.000003", raw_close, st=st)
    # 第 30 天 isST = 0，主板 L = 10%，跌停价 9.00
    stocks = pd.DataFrame({"code": ["sz.000003"], "code_name": ["丙"], "ipoDate": [pd.Timestamp("2000-01-04")], "outDate": [cal[39]]})
    fd = cal[22:30]
    sample, extra = build_sample(a, stocks, cal, fd, a)
    lp = extra["limit_panels"]
    assert lp["down_before_first_day_rule"].at[cal[30], "sz.000003"]  # 不加这条时会判成跌停
    assert not lp["down"].at[cal[30], "sz.000003"]
    s = sample.set_index(["date", "code"])
    t = cal[24]  # t+6 = 30 是整理期首日，可以卖出，不顺延
    assert s.loc[(t, "sz.000003"), "exec_lag"] == 6
